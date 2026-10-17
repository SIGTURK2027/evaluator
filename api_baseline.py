#!/usr/bin/env python3
"""Baseline predictions from hosted APIs (OpenRouter or the Gemini API) for the text tasks T1–T4 and V1.

Prompts come from evaluate.build_prompt, so they match a local `evaluate.py run`. Decoding is greedy
(temperature 0), no tools and no web search. --reasoning sets the level: off (the default), on (the model's
own default, for models without effort levels) or an effort name the API accepts (minimal … max). A model that
cannot switch reasoning off (some OpenRouter models, Gemini 3.x) needs a level and a larger --max-tokens.
run_meta.json records the level, the tokens, the cost, the SHA-256 of each task's question file and the
evaluator commit. The output has the evaluate.py prediction format, so
`evaluate.py score` scores it. V1 (--tasks V1) sends each image with its question; the image is resized like the
local evaluator does (longest side 1024 px) and sent as JPEG.

  OPENROUTER_API_KEY=... python api_baseline.py --provider openrouter --model meta-llama/llama-3.1-8b-instruct \
      --data data/sample --out runs/llama-3.1-8b
  METU_GEMINI_API_KEY=... python api_baseline.py --provider gemini --model gemini-3.5-flash-lite \
      --data data/sample --out runs/gemini-3.5-flash-lite --reasoning minimal --max-tokens 1024
  python evaluate.py score --data data/sample --predictions runs/llama-3.1-8b
Without gold answers (the public validation data) the predictions are written and scoring is skipped.

Needs: pip install httpx (and pillow for V1)
"""
import argparse
import asyncio
import base64
import functools
import hashlib
import io
import json
import os
import subprocess
import sys
import time

import httpx

import evaluate as ev

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
KEY_ENV = {"openrouter": "OPENROUTER_API_KEY", "gemini": "METU_GEMINI_API_KEY"}
RETRY_STATUS = {408, 429, 500, 502, 503, 504}


@functools.lru_cache(maxsize=256)
def image_b64(path, max_side=1024):
    """JPEG bytes (base64) of the image, EXIF-rotated, RGB, longest side at most max_side (as in evaluate.py)."""
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def request(provider, model, prompt, max_tokens, reasoning="off", route=None, image=None):
    """-> (url, json body) for one greedy, tool-free completion. route: OpenRouter hosts to use, in order, no fallback.
    image: base64 JPEG sent before the prompt (V1), or None."""
    if provider == "openrouter":
        effort = {"enabled": reasoning == "on"} if reasoning in ("off", "on") else {"effort": reasoning}
        content = prompt if image is None else [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}},
            {"type": "text", "text": prompt}]
        body = {"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0,
                "max_tokens": max_tokens, "reasoning": effort, "usage": {"include": True}}
        if route:
            body["provider"] = {"order": route, "allow_fallbacks": False}
        return OPENROUTER_URL, body
    # Gemini 2.x switches thinking off with a zero budget; Gemini 3.x only accepts a level and cannot switch it off
    if reasoning == "off" and not model.startswith("gemini-2."):
        raise ValueError(f"{model} cannot switch thinking off; use --reasoning minimal or low")
    if reasoning == "on":
        raise ValueError("Gemini takes a thinking level (minimal, low, medium, high), not 'on'")
    thinking = {"thinkingBudget": 0} if reasoning == "off" else {"thinkingLevel": reasoning}
    parts = [{"text": prompt}] if image is None else [{"inline_data": {"mime_type": "image/jpeg", "data": image}},
                                                       {"text": prompt}]
    return GEMINI_URL.format(model=model), {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"temperature": 0, "maxOutputTokens": max_tokens, "thinkingConfig": thinking}}


def reasoning_tokens(provider, data):
    """Reasoning/thinking tokens the API reports for one response (0 when none are reported)."""
    if provider == "openrouter":
        details = (data.get("usage") or {}).get("completion_tokens_details") or {}
        return details.get("reasoning_tokens") or 0
    return (data.get("usageMetadata") or {}).get("thoughtsTokenCount") or 0


def usage(provider, data):
    """-> (prompt tokens, output tokens incl. reasoning, cost in USD or None, serving provider or None)."""
    if provider == "openrouter":
        u = data.get("usage") or {}
        return u.get("prompt_tokens") or 0, u.get("completion_tokens") or 0, u.get("cost"), data.get("provider")
    u = data.get("usageMetadata") or {}
    return (u.get("promptTokenCount") or 0, (u.get("candidatesTokenCount") or 0) + (u.get("thoughtsTokenCount") or 0),
            None, None)


def answer_text(provider, data):
    """Response text, or raise ValueError when the API returned no answer."""
    if provider == "openrouter":
        content = data["choices"][0]["message"].get("content")
    else:
        parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        content = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if content is None:
        raise ValueError(f"no content: {json.dumps(data)[:300]}")
    return content


async def complete(client, provider, model, prompt, max_tokens, reasoning="off", route=None, retries=6, image=None):
    url, body = request(provider, model, prompt, max_tokens, reasoning, route, image)
    for attempt in range(retries):
        try:
            r = await client.post(url, json=body)
            if r.status_code in RETRY_STATUS:
                raise httpx.HTTPStatusError(f"HTTP {r.status_code}", request=r.request, response=r)
            if r.status_code >= 400:
                raise ValueError(f"HTTP {r.status_code}: {r.text[:300]}")
            data = r.json()
            if "error" in data:
                raise ValueError(f"API error: {json.dumps(data['error'])[:300]}")
            return answer_text(provider, data), reasoning_tokens(provider, data), usage(provider, data)
        except (httpx.TransportError, httpx.HTTPStatusError) as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status is not None and status not in RETRY_STATUS:
                raise
            if attempt == retries - 1:
                raise
            await asyncio.sleep(min(60, 2 ** attempt))


async def run_task(provider, model, data_dir, task, out_dir, max_tokens, concurrency, limit=None,
                   reasoning="off", instruction_lang=ev.ITEM_LANG, route=None, timeout=120):
    items = ev.load_questions(data_dir, task)[: limit or None]
    path = os.path.join(out_dir, f"{task}.json")
    preds = ev._read_json(path)["predictions"] if os.path.exists(path) else {}
    todo = [it for it in items if it["id"] not in preds]
    print(f"{task}: {len(items)} questions, {len(items) - len(todo)} done, requesting {len(todo)}")
    headers = {"Authorization": f"Bearer {os.environ[KEY_ENV[provider]]}"} if provider == "openrouter" \
        else {"x-goog-api-key": os.environ[KEY_ENV[provider]]}
    sem = asyncio.Semaphore(concurrency)
    errors, thinking, used = {}, [], []

    async def one(client, it):
        async with sem:
            try:
                image = image_b64(it["image_path"]) if it.get("image_path") else None
                text, n_think, u = await complete(client, provider, model, ev.build_prompt(it, instruction_lang),
                                                  max_tokens, reasoning, route, image=image)
                preds[it["id"]] = text.strip()
                thinking.append(n_think)
                used.append(u)
            except Exception as e:  # recorded and reported; the item stays unanswered and can be retried
                errors[it["id"]] = str(e)[:300]

    t0 = time.time()
    async with httpx.AsyncClient(headers=headers, timeout=timeout) as client:
        await asyncio.gather(*(one(client, it) for it in todo))
    os.makedirs(out_dir, exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"model": f"{provider}:{model}", "task": task, "instruction_lang": instruction_lang, "predictions": preds},
                  f, ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)
    print(f"  {len(todo) - len(errors)}/{len(todo)} answered in {time.time() - t0:.0f}s; errors: {len(errors)}; "
          f"responses with reasoning tokens: {sum(1 for n in thinking if n)} (total {sum(thinking)})")
    for k, v in list(errors.items())[:5]:
        print(f"    {k}: {v}")
    return errors, thinking, used


def provenance(data_dir, tasks):
    """Question-file checksums and the evaluator commit (None outside a git checkout), for run_meta.json."""
    files = {t: os.path.join(ev.v1_dir(ev.V1_SOURCE), "metadata.jsonl") if t in ev.VISION_TASKS
             else os.path.join(data_dir, "questions", f"{t}.json") for t in tasks}
    sums = {}
    for t, path in files.items():
        with open(path, "rb") as f:
            sums[t] = hashlib.sha256(f.read()).hexdigest()
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", here, "status", "--porcelain"], capture_output=True, text=True,
                                    check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return {"question_sha256": sums, "evaluator_commit": commit, "evaluator_dirty": dirty}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", choices=sorted(KEY_ENV), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/sample")
    ap.add_argument("--tasks", nargs="+", default=ev.TEXT_TASKS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--reasoning", choices=("off", "on", "minimal", "low", "medium", "high", "xhigh", "max"),
                    default="off", help="reasoning level; use one the model accepts (see its OpenRouter metadata)")
    ap.add_argument("--timeout", type=float, default=120, help="seconds per request; raise it for long reasoning")
    ap.add_argument("--instruction-lang", choices=ev.INSTRUCTION_LANGS, default=ev.ITEM_LANG)
    ap.add_argument("--route", type=lambda v: [h.strip() for h in v.split(",") if h.strip()], default=None,
                    help="OpenRouter only: comma-separated hosts to use in order, without fallback (e.g. 'DeepInfra,Novita')")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions per task")
    ap.add_argument("--no-score", action="store_true")
    a = ap.parse_args()
    if not os.environ.get(KEY_ENV[a.provider]):
        sys.exit(f"{KEY_ENV[a.provider]} is not set")
    errors, thinking, used = {}, [], []
    for task in a.tasks:
        e, t, u = asyncio.run(run_task(a.provider, a.model, a.data, task, a.out, a.max_tokens, a.concurrency, a.limit,
                                       a.reasoning, a.instruction_lang, a.route, a.timeout))
        errors.update(e)
        thinking += t
        used += u
    costs = [c for _, _, c, _ in used if c is not None]
    meta = {"provider": a.provider, "model": a.model, "max_tokens": a.max_tokens, "temperature": 0,
            "tools": "none", "reasoning": a.reasoning, "instruction_lang": a.instruction_lang, "route": a.route,
            "responses_with_reasoning_tokens": sum(1 for n in thinking if n), "reasoning_tokens": sum(thinking),
            "prompt_tokens": sum(p for p, _, _, _ in used), "output_tokens": sum(o for _, o, _, _ in used),
            "cost_usd": round(sum(costs), 4) if costs else None,
            "serving_providers": sorted({s for _, _, _, s in used if s}),
            "errors": errors,
            **provenance(a.data, a.tasks),
            "run_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    meta_path = os.path.join(a.out, "run_meta.json")
    if os.path.exists(meta_path):  # a resumed run keeps the earlier passes' counts (tokens, cost) for the record
        prev = ev._read_json(meta_path)
        meta["previous_runs"] = prev.pop("previous_runs", []) + [
            {k: prev.get(k) for k in ("run_at", "prompt_tokens", "output_tokens", "reasoning_tokens", "cost_usd")}]
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    if errors:
        sys.exit(f"{len(errors)} items without an answer; rerun the same command to retry them before scoring")
    if a.no_score:
        pass
    elif all(ev.has_gold(a.data, t) for t in a.tasks):
        ev.score(a.data, a.out, a.tasks, only_predicted=bool(a.limit))
    else:
        print(f"No gold answers in this data: predictions are in {a.out}; scoring skipped.")


if __name__ == "__main__":
    main()
