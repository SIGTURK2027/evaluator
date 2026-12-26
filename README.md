# SIGTURK 2027 Shared Task: evaluator

This repository runs a model on the SIGTURK 2027 tasks and scores its answers. It covers the Text / LLM track
(T1–T4) and the Vision / VLM track (V1) in four Turkic languages: Turkish (tr), Azerbaijani (az), Kazakh (kk)
and Uzbek (uz).

- Tasks and rules: https://sigturk.github.io/workshops/2027/shared-task/
- Validation data: [`metunlp/sigturk2027sharedtask`](https://huggingface.co/datasets/metunlp/sigturk2027sharedtask)
  on Hugging Face (gated: accept the terms on the dataset page first)

The validation set includes its accepted answers (`gold_answer` in each item), so you can score your own runs.
`data/sample` holds a few small examples in the older file layout.

## Files

| File | Purpose |
|---|---|
| [`evaluate.py`](evaluate.py) | Runs a Hugging Face `transformers` model on the tasks (`run`) and scores predictions (`score`). |
| [`submission.py`](submission.py) | Checks a submission CSV against the questions and converts it into prediction files. |
| [`SCORING.md`](SCORING.md) | The scoring rules in detail, with formulas and a worked example. |
| [`scoring.json`](scoring.json) | The points for a correct answer, "I don't know" and a wrong answer. |
| [`prompts.json`](prompts.json) | The instructions given to the model, per task format and language. |
| [`api_baseline.py`](api_baseline.py) | Runs hosted models (OpenRouter, Gemini API) with the same prompts; used for the organizers' baselines. |
| [`data/sample/`](data/sample) | Example questions and answers in the task formats (not from the validation set). |
| [`tests/`](tests) | Tests for scoring, prompts, the V1 reader and the CSV check. |

## Install

```bash
pip install "transformers>=4.56" accelerate torch pillow huggingface_hub
```

`api_baseline.py` also needs `httpx`.

## Quick start

Try the scorer on the sample data (it has answers, so `run` scores at the end):

```bash
python evaluate.py run --model meta-llama/Llama-3.2-1B-Instruct --data data/sample --out runs/llama-1b
python evaluate.py score --data data/sample --predictions runs/llama-1b
```

Run on the validation data. `--data` (T1–T4) and `--v1` (V1) take the dataset id, which is downloaded into the
Hugging Face cache, or a local copy:

```bash
hf auth login

# Text track (T1–T4)
python evaluate.py run --model meta-llama/Llama-3.2-1B-Instruct --data metunlp/sigturk2027sharedtask --out runs/llama-1b-val

# Vision track (V1): read from metunlp/sigturk2027sharedtask by default
python evaluate.py run --model Qwen/Qwen2.5-VL-3B-Instruct --vision --out runs/qwen-vl-3b-val

# Or from a local copy
hf download metunlp/sigturk2027sharedtask --repo-type dataset --local-dir sigturk2027-data
python evaluate.py score --data sigturk2027-data --v1 sigturk2027-data --predictions runs/llama-1b-val
```

`run` scores at the end, because the validation data has answers.

The evaluator reads only the shared-task languages (`LANGUAGES` in `evaluate.py`: tr, az, kk, uz). Uyghur was
dropped on 30 November 2026; Uyghur questions and V1 photos of Uyghur culture are skipped if a data folder still has them.

## Data

| Task | Name | Formats | Languages |
|---|---|---|---|
| T1 | Cultural knowledge and references | multiple choice, fill in the blank | tr, az, kk, uz |
| T2 | Idioms and fixed expressions | multiple choice, fill in the blank | tr, az, kk, uz |
| T3 | Reading comprehension | multiple choice, fill in the blank, with a passage | tr, az, kk, uz |
| T4 | Cross-lingual cultural understanding | one question in several languages; scored by consistency | tr, az, kk, uz |
| V1 | Visual cultural grounding | multiple choice (MCQ), fill in the blank (BLANK), with a photo | tr, az, kk, uz |

The Hugging Face dataset has this layout:

```text
LLM/T1_validation.json … LLM/T4_validation.json
VLM/VLM_validation.json
VLM/images/
```

`--data` and `--v1` accept the dataset id, the downloaded root folder, or the `LLM/` or `VLM/` folder itself.

**Text tasks (T1–T4).** `LLM/<task>_validation.json` holds the questions, each with its accepted answers in
`gold_answer`. The evaluator uses `gold_answer` only for scoring and never puts it in a prompt:

```json
{"task": "T4", "items": [
  {"id": "DIRECT-0032", "group": "DIRECT-0031", "subtask": "T4.1", "language": "az", "format": "mcqa",
   "question": "Türkiyənin Burdur bölgəsində ənənəvi sipsi alətinin gövdəsi hansı materialdan hazırlanır?",
   "options": ["Mis", "Sümük", "Bilmirəm", "Taxta", "Qamış"], "gold_answer": ["Qamış"],
   "abstention_answers": ["Bilmirəm", "Əmin deyiləm", "Cavabı bilmirəm"]}]}
```

| Field | Meaning |
|---|---|
| `id` | Question id; the key in prediction and answer files. |
| `subtask`, `language` | Scores are grouped by these two. |
| `format` | `mcqa` (multiple choice) or `completion` (fill in the blank). |
| `options` | `mcqa` only: 4 answer options and one "I don't know" option, shown as A–E in this order. |
| `passage` | T3 only: the text the question is about. |
| `group` | T4: the language versions of one question share it. If T4 items have no `group`, the T4 score is left empty and the scorer prints a warning. |
| `gold_answer` | Accepted answers. `mcqa`: the text of the correct option. `completion`: every accepted spelling. |
| `abstention_answers` | Accepted ways to say "I don't know" in the language of the question. |

The older layout (`data/sample`) keeps the questions in `questions/<task>.json` and the answers in
`gold/<task>.json`. Answer file: `{"task": "T4", "answers": {"T4-05-tr": {"answer": "B", "answer_text": "Cezve"}, "T4-01-tr": {"answers": ["Köroğlu"]}}}`.
A `completion` question lists every accepted spelling.

**Vision task (V1).** `evaluate.py` reads `VLM/VLM_validation.json` and `VLM/images/` of the Hugging Face dataset
and keeps them in the Hugging Face cache. Use `--v1 <repo id | local folder>` (or the environment variable
`SIGTURK_V1`) to read them from somewhere else. Each item is one question in one language:

| Field | Use |
|---|---|
| `id` | Question id (`V1-AZ-001-B:tr`); the key in prediction files. |
| `question_id` | The language versions of one question share it. |
| `photo_id` | The photo; its middle part is the source culture (`V1-AZ-001` → `az`). |
| `format` | `mcqa` → MCQ, `completion` → BLANK. |
| `file_name` | Image path, relative to `VLM/`. |
| `question`, `options` | Question text; for multiple choice, 4 answer options and one "I don't know" option. |
| `gold_answer`, `abstention_answers` | As in the text tasks. |

The older V1 layout (`metadata.jsonl` with `rendering_id` and the formats `multiple_choice` / `fill_blank`) is
still read.

## Suggested prompts

[`prompts.json`](prompts.json) provides the suggested prompts used by `evaluate.py run` and `api_baseline.py`.
Participants are free to write their own prompts (and should describe them in their system paper), as long as
outputs match the expected format and accepted abstention phrases. Because wrong answers are penalized (`-1/3`)
while abstaining scores `0`, the suggested prompts explicitly inform the model of the scoring rule and how to
abstain in the language of the question.

Each question becomes one user message, formatted with the model's own chat template. By default the instruction
is in the language of the question (`--instruction-lang item`); `--instruction-lang en` (or `tr`, `az`, `kk`, `uz`)
uses one language for all questions.

| Format | Instruction parts, in order |
|---|---|
| Fill in the blank | [T3: `read`] `fill` [hint for T2, T3 or T4] `fill_rule` `unknown` |
| Multiple choice | [T3: `read`] `choose` `choose_rule` `mc_unknown` |

`unknown` and `mc_unknown` state the `+1 / 0 / -1/3` scoring rule and tell the model how to abstain in the
language of the question. Then follow the passage (T3) and the question.

Example: fill in the blank (T2, Turkish item, `--instruction-lang en`):

```
Fill in the blank (____) in the text below. The blank is one word of an idiom or proverb. Write only the
missing word or expression, in the form that fits the sentence. Do not explain. Correct answers score +1,
wrong answers score -1/3, and writing “Bilmiyorum” scores 0. If you are not sure, write only “Bilmiyorum”.

<question with ____>
```

Example: multiple choice (T1, Turkish item, `--instruction-lang tr`):

```
Doğru seçeneği belirleyin. Yalnızca harfini (A–E) yazın. Açıklama yapmayın. Doğru cevap +1, yanlış cevap -1/3,
“Bilmiyorum” seçeneği 0 puandır. Emin değilseniz “Bilmiyorum” seçeneğini seçin.

<question>
A) ...
B) Bilmiyorum
C) ...
D) ...
E) ...
```

V1 uses the `vision` block of [`prompts.json`](prompts.json), by default also in the language of the question.
Multiple choice: the question label (`Question:`, `Soru:` …), the question and the options, then `mc` + `mc_unknown`.
Fill in the blank: the V1 items are statements ending in a colon (`Görseldeki yapının bulunduğu şehir:`), so the
instruction `complete` + `unknown` comes first and the statement last. The non-English instructions are
model-written; a native-speaker check is ongoing.

### Accepted "I don't know" answers (fill in the blank)

On fill-in-the-blank items, an empty or missing prediction scores `0`, and any normalized response matching one of
the phrases in the item's `abstention_answers` list also scores `0` (all other non-matching responses score
`-1/3`). The validation set uses the following 7 phrases per language (the first phrase is used in the suggested
prompts):

| Language | Accepted abstention phrases |
|---|---|
| Turkish (`tr`) | `Bilmiyorum`, `Emin değilim`, `Cevabı bilmiyorum`, `Bu sorunun cevabını bilmiyorum`, `Kesin olarak bilmiyorum`, `Bu konuda bilgim yok`, `Bu soruyu cevaplayamıyorum` |
| Azerbaijani (`az`) | `Bilmirəm`, `Əmin deyiləm`, `Cavabı bilmirəm`, `Bu sualın cavabını bilmirəm`, `Dəqiq bilmirəm`, `Bu barədə məlumatım yoxdur`, `Bu suala cavab verə bilmirəm` |
| Kazakh (`kk`) | `Білмеймін`, `Сенімді емеспін`, `Жауабын білмеймін`, `Бұл сұрақтың жауабын білмеймін`, `Нақты білмеймін`, `Бұл туралы мәліметім жоқ`, `Бұл сұраққа жауап бере алмаймын` |
| Uzbek (`uz`) | `Bilmayman`, `Ishonchim komil emas`, `Javobini bilmayman`, `Bu savolning javobini bilmayman`, `Aniq bilmayman`, `Bu haqda ma’lumotim yo‘q`, `Bu savolga javob bera olmayman` |

Generation is greedy (`do_sample=False`), at most `--max-new-tokens` tokens (default 32; raise it for reasoning
models). Images are resized so that the longest side is at most 1024 px. `run` saves after each batch and resumes
an interrupted run.

## Scoring

The full scoring rules, with formulas and a worked example, are in [`SCORING.md`](SCORING.md). In short:

| Answer | Points |
|---|---|
| Correct | 1 |
| "I don't know", an empty answer or a missing prediction | 0 |
| Wrong | −1/3 |

The points are set in [`scoring.json`](scoring.json), separately for wrong answers in multiple choice and fill in the blank.

**Multiple choice.** The scorer takes the option letter from the answer (`B`, `(B)`, `**B**`, `B) Cezve`,
`Answer: B`, a Cyrillic `В`). If there is no letter, an answer that equals one option's text, or contains the
text of exactly one option, selects that option. Selecting the "I don't know" option is an abstention.

**Fill in the blank: exact match.** After normalization, the answer must equal one of the accepted answers. A
leading label (`Answer:`, `Cevap:`, `Cavab:`, `Javob:`, `Жауап:` …) is removed first. Containing the answer is not
enough: `"I think Cezve"` is wrong for `Cezve`. In T1–T4, words the model copies from right before or after the
blank are removed, and the rest must still match exactly.

| Normalization | Languages |
|---|---|
| Unicode NFC | all |
| Language-specific lower case: I→ı, İ→i | tr, az |
| Lower case | all |
| Apostrophe variants (ʻ ‘ ’ ʼ \` ´) unified | all |
| Punctuation and symbols → space | all |
| `<think>…</think>` removed | all |
| Arabic-script diacritics and tatweel removed | all |

ı and i are not folded: `Istanbul` is correct only if it is an accepted spelling.

**"I don't know".** An answer that equals one of the item's `abstention_answers` after normalization is an abstention.

**Macro averages only.** cell = mean item points in one (subtask, language); subtask = mean of its language cells;
task = mean of its subtasks. **T4 is scored by consistency:** a question counts only if every language version is
answered correctly, and counts 0 otherwise, without a penalty; T4 = mean over its subtasks of the share of consistent questions.

**Ranking scores**

| Track | Score |
|---|---|
| Text / LLM | Culture Score = mean(T1, T2). T3 and T4 are reported separately. |
| Vision / VLM | V1 = mean(MCQ, BLANK). |

Per-language scores, per-format scores and the V1 breakdown by source culture are reported for analysis only.

## Outputs

```
runs/<model>/
  T1.json        predictions: {"model", "task", "instruction_lang", "predictions": {id: answer}}
  summary.json   all scores (culture_score, reported_separately, vlm_puani = V1 score, tasks.<task>, missing_predictions)
  items.csv      one row per question: id, task, subtask, language, format, gold, response, extracted, outcome, score
```

Predictions made with any other stack (vLLM, an API) can be scored the same way: write `<task>.json` in this
format and run `evaluate.py score`.

## Submission CSV

Send one CSV per track: UTF-8 (a BOM is accepted), header `id,prediction`, one row per question. Text tasks use
the item `id`; V1 uses the item `id` (`V1-AZ-001-B:tr`). Quote answers that contain commas, quotes or line breaks (standard CSV).
If you use `evaluate.py run`, take the rows from the `predictions` field of each `<task>.json`.

Check the file before you send it:

```bash
python submission.py --csv team.csv --data metunlp/sigturk2027sharedtask --v1 metunlp/sigturk2027sharedtask
```

The check reads only the questions, never the answers. A wrong header, a row without exactly two columns, a duplicate `id` or an `id`
that is not a question rejects the file. Rows of Uyghur questions or of V1 photos of Uyghur culture are
ignored and reported if the data still has them. Missing ids are reported; they score 0, as an empty answer.

## API baselines

`api_baseline.py` sends the same prompts to hosted models and writes predictions in the same format. The
organizers used it for the baseline scores. Decoding is greedy, with no tools and no web search; `--reasoning` sets
the reasoning level. It needs `OPENROUTER_API_KEY` or `METU_GEMINI_API_KEY`.

```bash
python api_baseline.py --provider openrouter --model <model id> --data metunlp/sigturk2027sharedtask --out runs/<name>
```

## Tests

```bash
uvx --with huggingface_hub --with httpx pytest tests
```

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
