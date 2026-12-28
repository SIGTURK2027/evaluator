#!/usr/bin/env python3
"""SIGTURK 2027 evaluation with Hugging Face transformers models (text T1–T4 + vision V1).

Data (--data for T1–T4, --v1 for V1: a Hugging Face dataset repo id or a local folder)
  Hugging Face dataset metunlp/sigturk2027sharedtask (validation, answers included):
    LLM/T1_validation.json   T1–T4: {"task", "items": [...]}; each item has id, subtask, language, format
                             (mcqa | completion), question, options (mcqa), passage (T3), group (T4) and
                             gold_answer (accepted answers; for mcqa the correct option text) and
                             abstention_answers (ways to say "I don't know" in the item's language)
    VLM/VLM_validation.json  V1: {"task": "VLM", "items": [...]}; id (V1-AZ-001-B:tr), question_id, photo_id,
                             language, format, question, options, file_name (relative to VLM/), gold_answer
    VLM/images/
  --data / --v1 accept the repo id (downloaded into the Hugging Face cache), the downloaded root, or the
  LLM/ or VLM/ folder. gold_answer is used only for scoring and never shown to the model.
  Older layout, still read (data/sample):
    <data>/questions/T1.json + <data>/gold/T1.json; V1: metadata.jsonl (+ gold.jsonl) + images/
  Without gold, `run` writes the predictions and skips scoring.

CLI
  python evaluate.py run   --model meta-llama/Llama-3.2-1B-Instruct --data data/sample --tasks T1 T2 T3 T4 --out runs/llama-3.2-1b
  python evaluate.py run   --model meta-llama/Llama-3.2-1B-Instruct --data metunlp/sigturk2027sharedtask --out runs/llama-val
  python evaluate.py run   --model Qwen/Qwen2.5-VL-3B-Instruct      --vision --out runs/qwen2.5-vl-3b
  python evaluate.py score --data data/sample --predictions runs/llama-3.2-1b
Python (notebook)
  from evaluate import load_model, run_task, score
  model = load_model("meta-llama/Llama-3.2-1B-Instruct")          # vision=True for V1
  run_task(model, "data/sample", "T1", "runs/llama-3.2-1b")
  summary = score("data/sample", "runs/llama-3.2-1b")

Predictions: <out>/<task>.json = {"model", "task", "instruction_lang", "predictions": {item_id: response}}.
`run` resumes from an existing file; predictions from any other stack can be scored the same way.

Scoring
  Each answer is correct, wrong or an abstention; scoring.json gives the points (correct 1, abstention 0, wrong
  -1/3, the last one set separately for mcqa and completion). Abstention = an "I don't know" answer
  (abstention_answers of the item, or the mcqa option with that text), an empty answer or a missing prediction.
  * mcqa        -> the letter extracted from the response; no readable letter in a non-empty answer = wrong
  * completion  -> exact match (all tasks, T1–T4 and V1). After normalization and removal of a leading
                   answer label ("Answer:", "Cevap ", ...), the response must equal an accepted answer.
                   ı and i are not folded; spelling variants belong in the accepted answers.
  * open        -> reported but not scored (sentence references; needs an LLM judge)
Aggregation (macro only)
  cell = mean item score in (subtask, language); subtask = mean of its language cells;
  task = mean of its subtask scores.
  T4 (cross-lingual) is scored by consistency only: a parallel question (same `group`) counts as
  correct only if every language version is answered correctly, and as 0 otherwise (no penalty); consistency is
  computed per subtask and averaged over subtasks (macro). Per-language T4 item scores are reported for information only.
  Leaderboard: text track ranked by the Culture Score = mean(T1, T2); T3 and T4 (T4 = consistency) are reported
  separately. VLM puanı = mean of the vision tasks (V1).
  V1: subtasks MCQ and BLANK (by format), plus a breakdown by source culture,
  macro-averaged the same way; cross-lingual consistency over question_id is reported for information.
"""
import argparse
import csv
import functools
import gc
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from fractions import Fraction

TASK_NAMES = {
    "T1": "Kültürel Bilgi ve Referanslar",
    "T2": "Deyimler ve Yerleşik İfadeler",
    "T3": "Türk Dillerinde Okuduğunu Anlama",
    "T4": "Diller Arası Kültürel Anlama",
    "V1": "Görsel Kültürel Temellendirme",
}
TEXT_TASKS = ["T1", "T2", "T3", "T4"]
CULTURE_TASKS = ["T1", "T2"]   # text-track ranking (Culture Score); see the leaderboard page
SEPARATE_TASKS = ["T3", "T4"]  # reported next to the Culture Score, not averaged into it
VISION_TASKS = ["V1"]
LETTERS = "ABCDE"  # 4 answer options, plus the "I don't know" option if the item has one
LANGUAGES = ("tr", "az", "kk", "uz")  # shared-task languages; Uyghur (ug) was dropped on 2026-11-30
SOURCE_CULTURES = LANGUAGES  # V1 photos are scored only if their source culture is one of these
BREAKDOWNS = ["source_culture"]  # extra V1 item fields reported as macro scores
LABELS = {
    "source_culture": ("kaynak kültür", {"tr": "Türk", "uz": "Özbek", "az": "Azerbaycan", "kk": "Kazak"}),
}

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.json"), encoding="utf-8") as _f:
    PROMPTS = json.load(_f)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "scoring.json"), encoding="utf-8") as _f:
    _points = json.load(_f)
# points[format][outcome]; outcome = correct | abstain | wrong
POINTS = {fmt: {"correct": float(Fraction(_points["correct"])), "abstain": float(Fraction(_points["abstain"])),
                "wrong": float(Fraction(_points["wrong"][fmt]))} for fmt in ("mcqa", "completion")}
ITEM_LANG = "item"  # instruction language = each item's own language (T1–T4 and V1)
INSTRUCTION_LANGS = [ITEM_LANG] + sorted(PROMPTS["text"])


# --------------------------------------------------------------------------- data

def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# Data source: a Hugging Face dataset repo id or a local folder. The Hugging Face dataset keeps T1–T4 in
# LLM/<task>_validation.json and V1 in VLM/VLM_validation.json + VLM/images/, with the accepted answers in each
# item's gold_answer field. The older layout (questions/<task>.json + gold/<task>.json for T1–T4,
# metadata.jsonl + images/ for V1) is still read, e.g. for data/sample.
HF_DATASET = "metunlp/sigturk2027sharedtask"
V1_SOURCE = os.environ.get("SIGTURK_V1", HF_DATASET)
HF_TEXT_FOLDER, HF_VISION_FOLDER, HF_VISION_FILE = "LLM", "VLM", "VLM_validation.json"
REPO_ID = re.compile(r"^[\w.-]+/[\w.-]+$")


@functools.lru_cache(maxsize=None)
def _local(source, folder):
    """Local folder for `source`. A repo id that is not a local path is downloaded once into the Hugging Face
    cache (only its `folder`); the dataset is gated, so this needs `hf auth login` or HF_TOKEN."""
    if os.path.isdir(source) or not REPO_ID.match(source):
        return source
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(source, repo_type="dataset", allow_patterns=[f"{folder}/*"])
    except Exception as e:  # e.g. a mistyped local path that looks like owner/name
        raise FileNotFoundError(f"{source}: not a local folder, and not readable as a Hugging Face dataset "
                                f"({type(e).__name__}: {e})") from e


def question_file(data_dir, task):
    """Path of the T1–T4 question file in data_dir (a repo id, the dataset root, its LLM/ folder or an older
    questions/ + gold/ folder), or None."""
    root = _local(data_dir, HF_TEXT_FOLDER)
    for path in (os.path.join(root, "questions", f"{task}.json"),
                 os.path.join(root, HF_TEXT_FOLDER, f"{task}_validation.json"),
                 os.path.join(root, f"{task}_validation.json")):
        if os.path.exists(path):
            return path
    return None


def _gold_file(data_dir, task):
    """Older layout only: <data>/gold/<task>.json next to questions/<task>.json."""
    path = question_file(data_dir, task)
    if path and os.path.basename(os.path.dirname(path)) == "questions":
        gold = os.path.join(os.path.dirname(os.path.dirname(path)), "gold", f"{task}.json")
        return gold if os.path.exists(gold) else None
    return None


@functools.lru_cache(maxsize=None)
def v1_dir(source):
    """Local V1 folder: VLM_validation.json (Hugging Face layout) or metadata.jsonl (older layout), images/
    next to it. source: repo id, the dataset root, or the V1 folder itself."""
    root = _local(source, HF_VISION_FOLDER)
    sub = os.path.join(root, HF_VISION_FOLDER)
    return sub if os.path.exists(os.path.join(sub, HF_VISION_FILE)) else root


def v1_file(source=None):
    """The V1 question file: VLM_validation.json, or metadata.jsonl in the older layout."""
    folder = v1_dir(source or V1_SOURCE)
    path = os.path.join(folder, HF_VISION_FILE)
    return path if os.path.exists(path) else os.path.join(folder, "metadata.jsonl")


def available_tasks(data_dir):
    """T1–T4 files found in data_dir, plus V1 (which comes from V1_SOURCE, not from data_dir)."""
    return [t for t in TEXT_TASKS if question_file(data_dir, t)] + VISION_TASKS


# V1 format -> (subtask, subtask name, scoring format); the older layout names the formats multiple_choice / fill_blank
V1_SUBTASKS = {"mcqa": ("MCQ", "Çoktan seçmeli", "mcqa"), "completion": ("BLANK", "Boşluk doldurma", "completion")}
V1_SUBTASKS.update(multiple_choice=V1_SUBTASKS["mcqa"], fill_blank=V1_SUBTASKS["completion"])


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def gold_from_answers(item, answers):
    """Gold of one item from its gold_answer list. MCQ: [correct option text] -> its letter in the given option
    order; completion: the accepted answers."""
    golds = [g for g in answers if g and g.strip()]
    if item["format"] == "mcqa":
        if len(golds) != 1 or golds[0] not in item["options"]:
            raise ValueError(f"{item['id']}: MCQ needs one gold option text")
        return {"answer": LETTERS[item["options"].index(golds[0])], "answer_text": golds[0]}
    if not golds:
        raise ValueError(f"{item['id']}: completion item without accepted answers")
    return {"answers": golds}


v1_gold = gold_from_answers  # older name


def abstain_letter(item):
    """Letter of the "I don't know" option of an MCQ, or None (older data has no such option)."""
    phrases = {normalize(a, item["language"]) for a in item.get("abstention_answers") or []}
    hits = [LETTERS[i] for i, o in enumerate(item["options"]) if normalize(o, item["language"]) in phrases]
    if len(hits) > 1:
        raise ValueError(f"{item['id']}: more than one \"I don't know\" option")
    return hits[0] if hits else None


def v1_rows(source=None):
    """Raw V1 rows in the shared-task languages and source cultures, each with its id under "id"."""
    path = v1_file(source)
    rows = _read_json(path)["items"] if path.endswith(".json") else _read_jsonl(path)
    rows = [{**r, "id": r.get("id", r.get("rendering_id"))} for r in rows]
    keep = [r for r in rows if r["language"] in LANGUAGES and r["photo_id"].split("-")[1].lower() in SOURCE_CULTURES]
    return keep, {r["id"] for r in rows} - {r["id"] for r in keep}


def load_v1(source=None):
    """V1 questions -> {id: (question_item, gold or None)}. source: repo id or local folder (default V1_SOURCE).
    Gold comes from each row's gold_answer (Hugging Face layout) or, in the older layout, from gold.jsonl next
    to metadata.jsonl; without either, gold is None.
    Subtask follows the row's format; the question_id is the cross-language group; the source culture
    comes from the photo id (V1-AZ-001 -> az)."""
    folder = v1_dir(source or V1_SOURCE)
    gold_path = os.path.join(folder, "gold.jsonl")
    golds = {r["rendering_id"]: r["gold_answer"] for r in _read_jsonl(gold_path)} if os.path.exists(gold_path) else {}
    rows, skipped = v1_rows(source)
    out = {}
    for r in rows:
        subtask, name, fmt = V1_SUBTASKS[r["format"]]
        item = {"id": r["id"], "task": "V1", "subtask": subtask, "subtask_name": name,
                "language": r["language"], "group": r["question_id"], "photo_id": r["photo_id"],
                "source_culture": r["photo_id"].split("-")[1].lower(), "image": r["file_name"],
                "image_path": os.path.join(folder, r["file_name"]), "format": fmt, "question": r["question"]}
        if r.get("abstention_answers"):
            item["abstention_answers"] = r["abstention_answers"]
        if fmt == "mcqa":
            item["options"] = r["options"]
            n = len(r["options"]) - (abstain_letter(item) is not None)
            if n != 4 or len(set(r["options"])) != len(r["options"]):
                raise ValueError(f"{item['id']}: MCQ needs 4 distinct options, plus at most one \"I don't know\" option")
        answers = golds.get(item["id"], r.get("gold_answer"))
        out[item["id"]] = (item, None if answers is None else gold_from_answers(item, answers))
    unknown = set(golds) - set(out) - skipped
    if unknown:
        raise ValueError(f"gold.jsonl has {len(unknown)} ids that are not in metadata.jsonl, e.g. {sorted(unknown)[0]}")
    return out


def _text_items(data_dir, task):
    """Raw T1–T4 items in the shared-task languages (with gold_answer if the file has it)."""
    path = question_file(data_dir, task)
    if path is None:
        raise FileNotFoundError(f"{task}: no question file in {data_dir}")
    return [it for it in _read_json(path)["items"] if it["language"] in LANGUAGES]


def load_questions(data_dir, task):
    """Question items with the image path resolved relative to data_dir (V1: read from V1_SOURCE).
    gold_answer is removed, so it never reaches a prompt."""
    if task == "V1":
        return [item for item, _ in load_v1().values()]
    items = [{k: v for k, v in it.items() if k != "gold_answer"} for it in _text_items(data_dir, task)]
    for it in items:
        it["task"] = task
        if it.get("image"):
            it["image_path"] = os.path.join(data_dir, it["image"])
    return items


def has_gold(data_dir, task):
    """True if the gold answers of `task` are available."""
    if task == "V1":
        return all(gold is not None for _, gold in load_v1().values())
    if _gold_file(data_dir, task):
        return True
    items = _text_items(data_dir, task) if question_file(data_dir, task) else []
    return bool(items) and all("gold_answer" in it for it in items)


def load_gold(data_dir, task):
    if not has_gold(data_dir, task):
        raise FileNotFoundError(f"{task}: no gold answers in this data")
    if task == "V1":
        return {k: gold for k, (_, gold) in load_v1().items()}
    gold = _gold_file(data_dir, task)
    if gold:
        return _read_json(gold)["answers"]
    return {it["id"]: gold_from_answers(it, it["gold_answer"]) for it in _text_items(data_dir, task)}


def _letters(item):
    return f"A–{LETTERS[len(item['options']) - 1]}"


def _unknown(item, prompts):
    """The sentence that states the wrong-answer penalty and how to abstain, in the item's language
    ([] if the data does not list abstention answers)."""
    phrases = item.get("abstention_answers")
    if not phrases:
        return []
    fmt = item["format"]
    if fmt == "mcqa":
        ab = abstain_letter(item)
        if not ab:
            return []
        abstain = item["options"][LETTERS.index(ab)]
        key = "mc_unknown"
    else:
        abstain = phrases[0]
        key = "unknown"
    wrong = str(_points["wrong"][fmt])
    return [prompts[key].replace("{abstain}", abstain).replace("{wrong}", wrong)]


def build_prompt(item, instruction_lang=ITEM_LANG):
    """One user message. Text tasks (T1–T4): the instruction comes first and is built from prompts.json for
    the task and format, by default in the item's own language. V1: the vision prompt, also by default in the item's
    own language."""
    lang = item["language"] if instruction_lang == ITEM_LANG else instruction_lang
    if item["task"] in VISION_TASKS:
        return _vision_prompt(item, lang)
    p = PROMPTS["text"][lang]
    read = [p["read"]] if item["task"] == "T3" else []
    if item["format"] == "mcqa":
        ins = read + [p["choose"], p["choose_rule"].replace("{letters}", _letters(item))] + _unknown(item, p)
    else:
        ins = read + [p["fill"]] + ([p[item["task"]]] if item["task"] in p else [])
        ins += [p["fill_rule"]] + _unknown(item, p)
    parts = [" ".join(ins)]
    if item.get("passage"):
        parts.append(f"{p['passage']}\n{item['passage'].strip()}")
    q = item["question"].strip()
    if item["format"] == "mcqa":
        q += "\n" + "\n".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(item["options"]))
    parts.append(q)
    return "\n\n".join(parts)


def _vision_prompt(item, instruction_lang):
    if instruction_lang not in PROMPTS["vision"]:
        raise ValueError(f"V1 instructions exist only in {sorted(PROMPTS['vision'])}, not '{instruction_lang}'")
    ins = PROMPTS["vision"][instruction_lang]
    passage = [f"{ins['passage']}\n{item['passage'].strip()}"] if item.get("passage") else []
    if item["format"] == "mcqa":
        q = f"{ins['question']} {item['question'].strip()}\n"
        q += "\n".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(item["options"]))
        mc_ins = " ".join([ins["mc"].replace("{letters}", _letters(item))] + _unknown(item, ins))
        return "\n\n".join(passage + [q, mc_ins])
    # completion (and open): the item is a statement to complete ("Görseldeki yapının bulunduğu şehir:"), so the
    # instruction comes first and the item last, as in T1–T4
    return "\n\n".join([" ".join([ins["complete"]] + _unknown(item, ins))] + passage + [item["question"].strip()])


# --------------------------------------------------------------------------- models

def _device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load_kwargs(dtype, device):
    kw = {"dtype": dtype}
    if device == "cuda":
        kw["device_map"] = "auto"
    if device == "mps":
        # SDPA on MPS returns garbage ("!!!!") for left-padded batches, even in fp32; eager is correct
        kw["attn_implementation"] = "eager"
    return kw


def _greedy(model):
    """Plain greedy decoding; drop sampling defaults (e.g. Llama's temperature=0.6) to avoid warnings."""
    gc_ = model.generation_config
    for k in ("temperature", "top_p", "top_k"):
        if hasattr(gc_, k):
            setattr(gc_, k, None)
    gc_.do_sample = False


def _apply_chat_template(obj, messages, enable_thinking=False):
    """Apply chat template with thinking disabled by default (matches official evaluation)."""
    kw = {"tokenize": False, "add_generation_prompt": True}
    try:
        return obj.apply_chat_template(messages, enable_thinking=enable_thinking, **kw)
    except TypeError:
        return obj.apply_chat_template(messages, **kw)


class HFTextModel:
    """Causal LM (or natively multimodal model in text mode) prompted through its chat template."""
    vision = False

    def __init__(self, model_id, dtype="auto", max_new_tokens=32, batch_size=8, device=None,
                 enable_thinking=False, **load_kwargs):
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
        self.model_id, self.max_new_tokens, self.batch_size = model_id, max_new_tokens, batch_size
        self.enable_thinking = enable_thinking
        self.device = device or _device()
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = {**_load_kwargs(dtype, self.device), **load_kwargs}
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
        except ValueError:
            self.model = AutoModelForImageTextToText.from_pretrained(model_id, **kw)
        if self.device != "cuda":
            self.model.to(self.device)
        self.model.eval()
        _greedy(self.model)

    def _format(self, prompt):
        if self.tok.chat_template:
            return _apply_chat_template(self.tok, [{"role": "user", "content": prompt}],
                                        enable_thinking=self.enable_thinking)
        return prompt

    def generate(self, prompts, images=None):
        import torch
        texts = [self._format(p) for p in prompts]
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=not self.tok.chat_template)
        enc = enc.to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
        return self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


class HFVisionModel:
    """Image-text-to-text model (Qwen3.5/3.8, Gemma 4, Llama-3.2-Vision, SmolVLM, ...)."""
    vision = True

    def __init__(self, model_id, dtype="auto", max_new_tokens=32, batch_size=1, device=None,
                 max_image_side=1024, enable_thinking=False, **load_kwargs):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.model_id, self.max_new_tokens, self.batch_size = model_id, max_new_tokens, batch_size
        self.max_image_side = max_image_side
        self.enable_thinking = enable_thinking
        self.device = device or _device()
        self.processor = AutoProcessor.from_pretrained(model_id)
        tok = getattr(self.processor, "tokenizer", None)
        if tok is not None:
            tok.padding_side = "left"
            if tok.pad_token is None and tok.eos_token is not None:
                tok.pad_token = tok.eos_token
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, **{**_load_kwargs(dtype, self.device), **load_kwargs})
        if self.device != "cuda":
            self.model.to(self.device)
        self.model.eval()
        _greedy(self.model)

    def _image(self, path):
        from PIL import Image, ImageOps
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        im.thumbnail((self.max_image_side, self.max_image_side))
        return im

    def generate(self, prompts, images):
        import torch
        texts = [_apply_chat_template(
            self.processor,
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}],
            enable_thinking=self.enable_thinking,
        ) for p in prompts]
        ims = [self._image(p) for p in images]
        try:
            enc = self.processor(text=texts, images=ims, return_tensors="pt", padding=True)
        except (ValueError, TypeError):  # some processors want one image list per sample
            enc = self.processor(text=texts, images=[[im] for im in ims], return_tensors="pt", padding=True)
        enc = enc.to(self.model.device)
        for k, v in enc.items():  # match pixel dtype to the weights
            if torch.is_floating_point(v):
                enc[k] = v.to(self.model.dtype)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def load_model(model_id, vision=False, **kwargs):
    return (HFVisionModel if vision else HFTextModel)(model_id, **kwargs)


def unload(model):
    """Free GPU/MPS memory before loading the next model (drops the weights held by the wrapper)."""
    import torch
    model.model = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


# --------------------------------------------------------------------------- run

def run_task(model, data_dir, task, out_dir, instruction_lang=ITEM_LANG, limit=None):
    """Generate a response for every question of `task`; resumes from <out_dir>/<task>.json."""
    if (task in VISION_TASKS) != model.vision:
        raise ValueError(f"{task} needs a {'vision' if task in VISION_TASKS else 'text'} model")
    items = load_questions(data_dir, task)[: limit or None]
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{task}.json")
    preds = _read_json(path)["predictions"] if os.path.exists(path) else {}
    todo = [it for it in items if it["id"] not in preds]
    todo.sort(key=lambda it: len(build_prompt(it, instruction_lang)))  # less padding per batch
    print(f"{task}: {len(items)} questions, {len(items) - len(todo)} done, generating {len(todo)}")
    t0 = time.time()
    for i in range(0, len(todo), model.batch_size):
        batch = todo[i:i + model.batch_size]
        outs = model.generate([build_prompt(it, instruction_lang) for it in batch],
                              [it.get("image_path") for it in batch])
        preds.update({it["id"]: o.strip() for it, o in zip(batch, outs)})
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"model": model.model_id, "task": task, "instruction_lang": instruction_lang,
                       "predictions": preds}, f, ensure_ascii=False, indent=1)
        os.replace(path + ".tmp", path)
        done = min(i + model.batch_size, len(todo))
        if done == len(todo) or done // model.batch_size % 10 == 0:
            print(f"  {done}/{len(todo)}  ({time.time() - t0:.0f}s)")
    return path


# --------------------------------------------------------------------------- normalization

APOSTROPHES = "ʻʼ‘’`´′ʹ"
ARABIC_DIACRITICS = re.compile("[ؐ-ًؚ-ٰٟۖ-ۭـ]")
THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
KEEP = {"'", " "}


def normalize(text, lang):
    """Language-aware lowercase + punctuation/whitespace normalization."""
    if text is None:
        return ""
    s = unicodedata.normalize("NFC", str(text))
    for a in APOSTROPHES:
        s = s.replace(a, "'")
    if lang in ("tr", "az"):  # Turkic dotted/dotless i
        s = s.replace("I", "ı").replace("İ", "i")
    s = s.lower().replace("̇", "")
    s = ARABIC_DIACRITICS.sub("", s)
    if lang == "ar":
        s = re.sub("[أإآ]", "ا", s).replace("ى", "ي").replace("ة", "ه")
    s = "".join(" " if unicodedata.category(c)[0] in "PSZC" and c not in KEEP else c for c in s)
    s = re.sub(r"\s*'\s*", "'", s).strip(" '")
    return re.sub(r"\s+", " ", s)


def clean_response(text):
    text = THINK.sub("", text or "")
    return text.split("</think>")[-1].strip()  # unterminated/leading think blocks


ANSWER_LABEL = re.compile(
    r"^\W*(?:final\s+answer|answer|cevap|yanıt|cavab|javob|жауап|жавап|jawab|جاۋاب|جواب)"
    r"(?:\W*?\s*[:：]|\s)\s*", re.I)


def strip_answer_label(text):
    """'Cevap: Su' / 'Cevap Su' -> 'Su'. Only a leading label followed by a colon or a space is removed."""
    return ANSWER_LABEL.sub("", text, count=1)


def strip_item_echo(answer, question, lang):
    """Remove item words the answer repeats around the blank: the longest end of the text before ____ that the
    answer starts with and the longest start of the text after ____ that it ends with ('... çox sevindi' for
    '«... çox ____»' -> 'sevindi'). Words are compared after normalization, whole words only."""
    a = normalize(answer, lang).split()
    left, _, right = (question or "").partition("____")
    before, after = normalize(left, lang).split(), normalize(right, lang).split()
    for k in range(min(len(before), len(a) - 1), 0, -1):
        if a[:k] == before[-k:]:
            a = a[k:]
            break
    for k in range(min(len(after), len(a) - 1), 0, -1):
        if a[-k:] == after[:k]:
            a = a[:-k]
            break
    return " ".join(a)


def answer_candidates(response, lang, question=None):
    """Normalized readings of a completion answer, first match wins: without a leading label, as written
    (a gold may itself start with a label word, e.g. "cevap vermek"), and, given the item text, each of
    these without the words copied from around the blank."""
    r = clean_response(response)
    cands = [normalize(strip_answer_label(r), lang), normalize(r, lang)]
    if question:
        cands += [strip_item_echo(c, question, lang) for c in cands]
    return [c for c in dict.fromkeys(cands) if c]


def is_exact(response, golds, lang, question=None):
    """Exact match of one of answer_candidates() with an accepted answer. No ı/i folding and no substring
    hits: every accepted spelling must be listed in the gold."""
    targets = {normalize(g, lang) for g in golds}
    return int(any(c in targets for c in answer_candidates(response, lang, question)))


CYR_TO_LAT = str.maketrans({"А": "A", "В": "B", "С": "C", "Д": "D", "Е": "E", "Ә": "A"})
ANSWER_CUE = (
    r"(?:answer|cevap|yanıt|cavab|javob|жауап|жавап|jawab|جواب|الإجابة|option|şık|seçenek)"
    r"\s*(?:is|:|：|-|=)?\s*\(?\**([A-%s])\b")


def extract_letter(response, options, lang):
    """Return the chosen letter (A–D, or A–E with an "I don't know" option) or None."""
    last = LETTERS[len(options) - 1]
    raw = clean_response(response)
    r = raw.translate(CYR_TO_LAT)  # a Cyrillic letter counts only where it stands alone (below)
    bare = re.sub(r"[\s\*\(\)\[\]\.:\"'`]", "", r)
    if len(bare) == 1 and bare.upper() in LETTERS[:len(options)]:
        return bare.upper()
    m = re.search(ANSWER_CUE % last, r, re.I) or re.match(rf"^\W*([A-{last}])(?:\W|$)", r)
    if m:
        return m.group(1).upper()
    m = re.search(rf"(?<![^\W\d_])([A-{last}])(?![^\W\d_])", r)  # not part of a word in any script ("Домбыра" is no D)
    if m:
        return m.group(1)
    # fall back to option text (as written, without the Cyrillic -> Latin letter mapping)
    p = normalize(raw, lang)
    norm_opts = [normalize(o, lang) for o in options]
    for i, o in enumerate(norm_opts):
        if o and p == o:
            return LETTERS[i]
    contained = [i for i, o in enumerate(norm_opts) if o and o in p]
    if len(contained) == 1:
        return LETTERS[contained[0]]
    return None


# --------------------------------------------------------------------------- score

def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def is_abstention(item, response):
    """True for an empty answer or one that equals an abstention answer of the item (after normalization and
    removal of a leading answer label)."""
    if not clean_response(response):
        return True
    phrases = {normalize(a, item["language"]) for a in item.get("abstention_answers") or []}
    return any(c in phrases for c in answer_candidates(response, item["language"]))


def score_item(item, gold, response):
    """-> (extracted answer, points or None if the item is not scored, outcome: correct | abstain | wrong | None)"""
    lang, fmt = item["language"], item["format"]
    if fmt == "mcqa":
        pred = extract_letter(response, item["options"], lang)
        if pred == gold["answer"]:
            outcome = "correct"
        elif is_abstention(item, response) or (pred and pred == abstain_letter(item)):
            outcome = "abstain"
        else:
            outcome = "wrong"
        return pred, POINTS[fmt][outcome], outcome
    if gold.get("answers"):
        question = item.get("question") if item.get("task") in TEXT_TASKS else None  # V1: plain exact match
        cands = answer_candidates(response, lang, question)
        targets = {normalize(g, lang) for g in gold["answers"]}
        hit = next((c for c in cands if c in targets), None)
        outcome = "correct" if hit is not None else "abstain" if is_abstention(item, response) else "wrong"
        return (hit or (cands[0] if cands else "")), POINTS[fmt][outcome], outcome
    return normalize(clean_response(response), lang), None, None


def macro(rows):
    """(subtask, language) cells -> subtasks -> task. Per-language score = mean of that language's cells."""
    cells = defaultdict(list)
    for r in rows:
        cells[(r["subtask"], r["language"])].append(r["score"])
    cell = {k: mean(v) for k, v in cells.items()}
    subs = sorted({s for s, _ in cell})
    langs = sorted({l for _, l in cell})
    sub_score = {s: mean([cell.get((s, l)) for l in langs]) for s in subs}
    return {
        "score": mean(list(sub_score.values())),
        "n": len(rows),
        "subtasks": {s: {"score": sub_score[s],
                         "n": sum(len(cells.get((s, l), [])) for l in langs),
                         "languages": {l: {"n": len(cells[(s, l)]), "score": cell[(s, l)]}
                                       for l in langs if (s, l) in cell}} for s in subs},
        "languages": {l: mean([cell.get((s, l)) for s in subs]) for l in langs},
    }


def consistency(rows):
    """Cross-lingual consistency, macro over subtasks: within each subtask, the share of parallel
    questions (same group, >1 language) answered correctly in every language; then the subtask mean.
    -> (score, number of parallel questions, {subtask: score})"""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["subtask"], r["group"])].append(r["outcome"] == "correct")
    by_sub = defaultdict(list)
    for (sub, _), correct in groups.items():
        if len(correct) > 1:
            by_sub[sub].append(int(all(correct)))
    per_sub = {sub: mean(v) for sub, v in sorted(by_sub.items())}
    return mean(list(per_sub.values())), sum(len(v) for v in by_sub.values()), per_sub


def pct(x):
    return "   -  " if x is None else f"{100 * x:6.2f}"


def score(data_dir, pred_dir, tasks=None, out_dir=None, verbose=True, only_predicted=False):
    """Score <pred_dir>/<task>.json against the gold answers of data_dir (V1: V1_SOURCE). Writes summary.json and items.csv.
    Missing predictions count as abstentions unless only_predicted=True (for --limit smoke tests)."""
    tasks = tasks or [t for t in available_tasks(data_dir) if os.path.exists(os.path.join(pred_dir, f"{t}.json"))]
    rows, results, missing = [], {}, Counter()
    for task in tasks:
        items, gold = load_questions(data_dir, task), load_gold(data_dir, task)
        no_group = sum("group" not in it for it in items) if task == "T4" else 0
        if no_group:  # without group the parallel versions cannot be matched, so there is no T4 score
            print(f"WARNING: T4: {no_group} of {len(items)} items have no 'group' field; T4 consistency "
                  "(the T4 score) cannot be computed and is left empty", file=sys.stderr)
        pf = _read_json(os.path.join(pred_dir, f"{task}.json"))
        preds, model_id = pf["predictions"], pf.get("model")
        task_rows = []
        for it in items:
            resp = preds.get(it["id"])
            if resp is None:
                missing[task] += 1
                if only_predicted:
                    continue
            extracted, sc, outcome = score_item(it, gold[it["id"]], resp or "")
            task_rows.append({"id": it["id"], "task": task, "subtask": it["subtask"], "language": it["language"],
                              "format": it["format"], "group": it.get("group", it["id"]),
                              **{f: it[f] for f in BREAKDOWNS if f in it},
                              "gold": gold[it["id"]].get("answer") or " | ".join(gold[it["id"]].get("answers") or []),
                              "response": resp, "extracted": extracted, "outcome": outcome, "score": sc})
        scored = [r for r in task_rows if r["score"] is not None]
        res = macro(scored)
        for fmt in ("mcqa", "completion"):
            sub = [r for r in scored if r["format"] == fmt]
            res[f"{fmt}_score"] = macro(sub)["score"] if sub else None
        res["unscored_subtasks"] = sorted({r["subtask"] for r in task_rows if r["score"] is None}
                                          - {r["subtask"] for r in scored})
        res["subtask_names"] = {it["subtask"]: it["subtask_name"] for it in items if it.get("subtask_name")}
        res["breakdowns"] = {f: {v: macro([r for r in scored if r.get(f) == v])["score"]
                                 for v in sorted({r[f] for r in scored if f in r})}
                             for f in BREAKDOWNS if any(f in r for r in scored)}
        res["outcomes"] = {o: sum(r["outcome"] == o for r in scored) for o in ("correct", "abstain", "wrong")}
        res["consistency"], res["parallel_items"], res["consistency_by_subtask"] = consistency(scored)
        if task == "T4":  # T4 is scored by consistency only; the item score stays as information
            res["item_score"], res["score"] = res["score"], res["consistency"]
        if no_group:
            res["items_without_group"] = no_group
        res["model"] = model_id
        results[task] = res
        rows += task_rows

    t = {k: results[k]["score"] for k in TEXT_TASKS if k in results}
    v = {k: results[k]["score"] for k in VISION_TASKS if k in results}
    summary = {"aggregation": "macro: (subtask, language) cells -> subtasks -> task; T4 = consistency",
               "points": POINTS, "tasks": results, "missing_predictions": dict(missing), "only_predicted": only_predicted}
    culture = {k: t[k] for k in CULTURE_TASKS if k in t}
    if culture:  # text-track ranking score: Culture Score = mean(T1, T2); T3 and T4 are reported separately
        summary["culture_score"], summary["culture_tasks"] = mean(list(culture.values())), sorted(culture)
    if any(k in t for k in SEPARATE_TASKS):
        summary["reported_separately"] = {k: t[k] for k in SEPARATE_TASKS if k in t}
    if v:  # leaderboard score of the vision system
        summary["vlm_puani"], summary["vlm_tasks"] = mean(list(v.values())), sorted(v)
    out_dir = out_dir or pred_dir
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "items.csv"), "w", encoding="utf-8-sig", newline="") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))  # V1 rows carry extra breakdown fields
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)
    if verbose:
        print_report(summary)
        print(f"\n-> {out_dir}/summary.json, {out_dir}/items.csv")
    return summary


def print_report(summary):
    for task, g in summary["tasks"].items():
        langs = sorted(g["languages"])
        print(f"\n{task} {TASK_NAMES.get(task, '')}   [{g['model']}]")
        print(f"  {'':9}" + " ".join(f"{l:>6}" for l in langs) + "   MACRO"
              + ("   (soru puanı, bilgi amaçlı)" if task == "T4" else ""))
        for s, v in g["subtasks"].items():
            cells = " ".join(pct(v["languages"].get(l, {}).get("score")) for l in langs)
            print(f"  {s:9}{cells}  {pct(v['score'])}   {g.get('subtask_names', {}).get(s, '')}")
        for s in g["unscored_subtasks"]:
            print(f"  {s:9}puanlanmadı (LLM judge gerekli)")
        print(f"  {'dil ort.':9}" + " ".join(pct(g["languages"][l]) for l in langs)
              + f"  {pct(g.get('item_score', g['score']))}   (ÇS {pct(g['mcqa_score'])}, BD {pct(g['completion_score'])})")
        print("  cevaplar: {correct} doğru, {abstain} bilmiyorum/boş, {wrong} yanlış".format(**g["outcomes"]))
        if g.get("parallel_items"):
            subs = ", ".join(f"{s} {pct(x).strip()}" for s, x in g["consistency_by_subtask"].items())
            label = "T4 PUANI = tutarlılık" if task == "T4" else "diller arası tutarlılık (bilgi amaçlı)"
            print(f"  {label}: {pct(g['consistency']).strip()}  ({subs}; {g['parallel_items']} paralel soru)")
        for f, scores in g.get("breakdowns", {}).items():
            label, names = LABELS.get(f, (f, {}))
            print(f"  {label}: " + ", ".join(f"{names.get(v, v)} {pct(x).strip()}" for v, x in scores.items()))
    if "culture_score" in summary or "vlm_puani" in summary:
        print("\nSIRALAMA")
    if "culture_score" in summary:
        tasks = summary["culture_tasks"]
        note = "" if tasks == CULTURE_TASKS else f"   (yalnızca {', '.join(tasks)}; diğer görevin tahmini yok)"
        print(f"  Kültür Puanı (Culture Score) = ortalama(T1, T2): {pct(summary['culture_score'])}{note}")
    for k, x in summary.get("reported_separately", {}).items():
        print(f"  {k} (ayrı raporlanır{', tutarlılık' if k == 'T4' else ''}): {pct(x)}")
    if "vlm_puani" in summary:
        print(f"  VLM puanı = V1:                       {pct(summary['vlm_puani'])}")
    if summary["missing_predictions"]:
        print(f"Eksik tahmin: {summary['missing_predictions']}"
              + ("  (puanlamaya alınmadı)" if summary.get("only_predicted") else "  (boş cevap sayıldı)"))


# --------------------------------------------------------------------------- cli

def main():
    global V1_SOURCE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="generate predictions with a Hugging Face model")
    r.add_argument("--model", required=True, help="Hugging Face model id or local path")
    r.add_argument("--data", default="data/sample", help="T1–T4 data: Hugging Face dataset repo id or local folder")
    r.add_argument("--tasks", nargs="+", default=None, help="default: T1–T4 for text models, V1 for --vision")
    r.add_argument("--vision", action="store_true", help="load an image-text-to-text model (needed for V1)")
    r.add_argument("--out", required=True)
    r.add_argument("--dtype", default="auto", help="auto | bfloat16 | float16 | float32")
    r.add_argument("--batch-size", type=int, default=None, help="default 8 (text) / 1 (vision)")
    r.add_argument("--max-new-tokens", type=int, default=32, help="raise for reasoning models")
    r.add_argument("--enable-thinking", action="store_true",
                   help="allow model thinking mode (disabled by default per official evaluation)")
    r.add_argument("--instruction-lang", choices=INSTRUCTION_LANGS, default=ITEM_LANG,
                   help="item = each item's own language (T1–T4 and V1); or one language for all")
    r.add_argument("--limit", type=int, default=None, help="only the first N questions per task")
    r.add_argument("--no-score", action="store_true")
    r.add_argument("--v1", default=V1_SOURCE, help="V1 data: Hugging Face dataset repo id or local folder")

    s = sub.add_parser("score", help="score predictions against the gold files")
    s.add_argument("--data", default="data/sample", help="T1–T4 data: Hugging Face dataset repo id or local folder")
    s.add_argument("--predictions", required=True, help="folder with <task>.json prediction files")
    s.add_argument("--tasks", nargs="+", default=None)
    s.add_argument("--out", default=None, help="default: the predictions folder")
    s.add_argument("--v1", default=V1_SOURCE, help="V1 data: Hugging Face dataset repo id or local folder")

    a = ap.parse_args()
    V1_SOURCE = a.v1
    if a.cmd == "run":
        tasks = a.tasks or [t for t in available_tasks(a.data) if (t in VISION_TASKS) == a.vision]
        kw = {"dtype": a.dtype, "max_new_tokens": a.max_new_tokens, "enable_thinking": a.enable_thinking}
        if a.batch_size:
            kw["batch_size"] = a.batch_size
        model = load_model(a.model, vision=a.vision, **kw)
        for task in tasks:
            run_task(model, a.data, task, a.out, a.instruction_lang, a.limit)
        if a.no_score:
            pass
        elif all(has_gold(a.data, t) for t in tasks):
            score(a.data, a.out, tasks, only_predicted=bool(a.limit))
        else:
            print(f"No gold answers in this data: predictions are in {a.out}; scoring skipped.")
    else:
        score(a.data, a.predictions, a.tasks, a.out)


if __name__ == "__main__":
    sys.exit(main())
