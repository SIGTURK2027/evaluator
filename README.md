# SIGTURK 2027 Shared Task: Evaluator

Evaluation runner and scorer for the SIGTURK 2027 Shared Task across four Turkic languages: Turkish (`tr`),
Azerbaijani (`az`), Kazakh (`kk`), and Uzbek (`uz`).

- Task website: https://sigturk.github.io/workshops/2027/shared-task/
- Validation data: [`metunlp/sigturk2027sharedtask`](https://huggingface.co/datasets/metunlp/sigturk2027sharedtask)
  (gated on Hugging Face; includes `gold_answer` and `abstention_answers` for local validation)

## Files

| File | Purpose |
|---|---|
| [`evaluate.py`](evaluate.py) | Runs a Hugging Face `transformers` model (`run`) and scores predictions (`score`). |
| [`submission.py`](submission.py) | Validates a submission CSV (`id,prediction`) and converts it to prediction JSON files. |
| [`SCORING.md`](SCORING.md) | Complete scoring specification. |
| [`scoring.json`](scoring.json) | Point values (`+1` correct, `0` abstention, `-1/3` wrong). |
| [`prompts.json`](prompts.json) | Suggested prompt templates per task, format, and language. |
| [`api_baseline.py`](api_baseline.py) | Hosted API runner (OpenRouter, Gemini) using the same prompts. |
| [`tests/`](tests) | Unit tests for scoring, prompts, data loading, and CSV validation. |

## Install

```bash
pip install "transformers>=4.56" accelerate torch pillow huggingface_hub
```

`api_baseline.py` also requires `httpx`.

## Quick start

`--data` (Text: T1–T4) and `--v1` (Vision: V1) accept either the Hugging Face dataset ID or a local download directory:

```bash
hf auth login

# Text / LLM track (T1–T4)
python evaluate.py run --model meta-llama/Llama-3.2-1B-Instruct --data metunlp/sigturk2027sharedtask --out runs/llama-1b-val

# Vision / VLM track (V1)
python evaluate.py run --model Qwen/Qwen2.5-VL-3B-Instruct --vision --out runs/qwen-vl-3b-val

# Score existing predictions from a local copy
hf download metunlp/sigturk2027sharedtask --repo-type dataset --local-dir sigturk2027-data
python evaluate.py score --data sigturk2027-data --v1 sigturk2027-data --predictions runs/llama-1b-val
```

`run` uses greedy decoding (`do_sample=False`, `--max-new-tokens 32` by default, thinking mode disabled via
`enable_thinking=False` unless `--enable-thinking` is passed; images capped at 1024 px on the longest side),
saves after each batch, resumes interrupted runs, and scores automatically when `gold_answer` is present.

## Data format

| Track | Tasks | Files | Formats |
|---|---|---|---|
| Text / LLM | T1 Cultural knowledge, T2 Idioms, T3 Reading comprehension, T4 Cross-lingual | `LLM/T1_validation.json` … `LLM/T4_validation.json` | `mcqa`, `completion` |
| Vision / VLM | V1 Visual cultural grounding | `VLM/VLM_validation.json` + `VLM/images/` | `mcqa` (MCQ), `completion` (BLANK) |

Each file is a JSON object with an `items` list. Common item fields:

- `id`, `language` (`tr`, `az`, `kk`, `uz`), `format` (`mcqa` or `completion`), `question`
- `options` (`mcqa` only): 5 options — 4 answer choices and 1 `"I don't know"` option shuffled across A–E
- `subtask` (T1–T4), `passage` (T3), `group` (T4 parallel question ID)
- `question_id`, `photo_id`, `file_name` relative to `VLM/` (V1)
- `gold_answer`: list of accepted answers (correct option text for `mcqa`; accepted spellings for `completion`)
- `abstention_answers`: list of accepted `"I don't know"` phrases in the question's language

`evaluate.py` never passes `gold_answer` into prompts.

## Suggested prompts

[`prompts.json`](prompts.json) defines the suggested prompts used by `evaluate.py run` (by default in each item's
own language via `--instruction-lang item`, or fixed with `--instruction-lang en|tr|az|kk|uz`). Participants may
use their own prompts and should document them in their system description paper.

Because wrong answers receive `-1/3` while abstaining receives `0`, the suggested prompts state the scoring rule
and tell the model how to abstain in the question's language.

Example (fill in the blank, T2 Turkish item with `--instruction-lang en`):

```text
Fill in the blank (____) in the text below. The blank is one word of an idiom or proverb. Write only the
missing word or expression, in the form that fits the sentence. Do not explain. Correct answers score +1,
wrong answers score -1/3, and writing “Bilmiyorum” scores 0. If you are not sure, write only “Bilmiyorum”.

<question with ____>
```

Example (multiple choice, T1 Turkish item with `--instruction-lang tr`):

```text
Doğru seçeneği belirleyin. Yalnızca harfini (A–E) yazın. Açıklama yapmayın. Doğru cevap +1, yanlış cevap -1/3,
“Bilmiyorum” seçeneği 0 puandır. Emin değilseniz “Bilmiyorum” seçeneğini seçin.

<question>
A) ...
B) Bilmiyorum
C) ...
D) ...
E) ...
```

### Accepted abstention phrases (fill in the blank)

An empty/missing prediction or a normalized exact match to any of the 7 phrases below in the question's language
scores `0` (all other non-matching responses score `-1/3`). The first phrase in each language is used in `prompts.json`.

| Language | Accepted `abstention_answers` |
|---|---|
| Turkish (`tr`) | `Bilmiyorum`, `Emin değilim`, `Cevabı bilmiyorum`, `Bu sorunun cevabını bilmiyorum`, `Kesin olarak bilmiyorum`, `Bu konuda bilgim yok`, `Bu soruyu cevaplayamıyorum` |
| Azerbaijani (`az`) | `Bilmirəm`, `Əmin deyiləm`, `Cavabı bilmirəm`, `Bu sualın cavabını bilmirəm`, `Dəqiq bilmirəm`, `Bu barədə məlumatım yoxdur`, `Bu suala cavab verə bilmirəm` |
| Kazakh (`kk`) | `Білмеймін`, `Сенімді емеспін`, `Жауабын білмеймін`, `Бұл сұрақтың жауабын білмеймін`, `Нақты білмеймін`, `Бұл туралы мәліметім жоқ`, `Бұл сұраққа жауап бере алмаймын` |
| Uzbek (`uz`) | `Bilmayman`, `Ishonchim komil emas`, `Javobini bilmayman`, `Bu savolning javobini bilmayman`, `Aniq bilmayman`, `Bu haqda ma’lumotim yo‘q`, `Bu savolga javob bera olmayman` |

## Scoring summary

Full rules and normalization details are in [`SCORING.md`](SCORING.md).

| Answer | Multiple choice | Fill in the blank |
|---|---|---|
| Correct | `+1` | `+1` |
| Abstention ("I don't know", empty, or missing) | `0` | `0` |
| Wrong | `-1/3` | `-1/3` |

All task scores use macro averaging: `(subtask, language)` cells → subtasks → task.

| Track | Ranking score | Reported separately |
|---|---|---|
| Text / LLM | **Culture Score = `(T1 + T2) / 2`** | `T3`, `T4` (cross-lingual consistency, no penalty) |
| Vision / VLM | **V1 = `(MCQ + BLANK) / 2`** | per-language and per-source-culture V1 scores |

## Outputs and submission CSV

`evaluate.py` writes `<task>.json` predictions, `summary.json`, and `items.csv` (one row per item with `gold`,
`response`, `extracted`, `outcome`, and `score`). Predictions generated by any other stack (vLLM, custom inference)
can be scored directly via `evaluate.py score` or converted from a submission CSV.

Submit one UTF-8 CSV per track with header `id,prediction` (quote answers containing commas, quotes, or newlines).
Validate a CSV before submitting:

```bash
python submission.py --csv team.csv --data metunlp/sigturk2027sharedtask --v1 metunlp/sigturk2027sharedtask
```

Add `--out runs/team --score` to score the CSV against validation gold answers. Duplicate or unknown IDs reject
the file; missing IDs are reported and score `0` (abstention).

## Tests

```bash
uvx --with huggingface_hub --with httpx pytest tests
```

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
