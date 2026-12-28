# Scoring Specification

Exact scoring rules implemented in [`evaluate.py`](evaluate.py) and covered by [`tests/`](tests).

## 1. Points

Tasks: Text / LLM (`T1`–`T4`) and Vision / VLM (`V1`) across Turkish (`tr`), Azerbaijani (`az`), Kazakh (`kk`),
and Uzbek (`uz`). Every answer is classified as **correct**, **abstention**, or **wrong** (configured in
[`scoring.json`](scoring.json)):

| Outcome | Multiple choice | Fill in the blank |
|---|---|---|
| Correct | `+1` | `+1` |
| Abstention ("I don't know", empty answer, or missing row) | `0` | `0` |
| Wrong | `-1/3` | `-1/3` |

- With 4 answer choices and `-1/3` for wrong answers, random guessing has an expected score of `0`, equal to abstaining.
- Task scores can be negative (minimum `-1/3`).
- `T4` is ranked by cross-lingual consistency (Section 5), which has no penalty.

## 2. Multiple choice (`mcqa`)

Each item has 5 options (`A`–`E`): 4 answer choices and 1 `"I don't know"` option in the question's language
(`Bilmiyorum`, `Bilmirəm`, `Білмеймін`, `Bilmayman`), shuffled into any position `A`–`E`.

Before parsing, `<think>…</think>` blocks (and anything before an unmatched `</think>`) are removed. A single
letter is extracted using the first matching rule:

1. **Bare letter:** After stripping whitespace and `* ( ) [ ] . : " ' `` ` ``, the response is one letter `A`–`E`.
2. **Labeled or leading letter:** A cue word (`Answer`, `Cevap`, `Yanıt`, `Cavab`, `Javob`, `Жауап`, `Жавап`,
   `Option`, `Şık`, `Seçenek`, optionally followed by `is`, `:`, `-`, `=`) before `A`–`E`, or a leading `A`–`E`
   followed by a non-letter or end of string (e.g. `B) Cezve`).
3. **Standalone letter:** First `A`–`E` not adjacent to another letter in any script (e.g. Cyrillic `Домбыра` is
   not read as `D`).
4. **Option text fallback:** Normalized exact match against one option, or containing the normalized text of
   exactly one option.

In rules 1–3, standalone Cyrillic `А`, `В`, `С`, `Д`, `Е` map to `A`–`E` (and `Ә` to `A`). Note that rule 3 takes
the first standalone letter (`"A good choice is C"` reads as `A`), so outputs should contain only the letter.

- **Correct (`+1`):** Extracted letter matches `gold_answer`.
- **Abstention (`0`):** Extracted letter is the `"I don't know"` option, response is empty, or response matches
  `abstention_answers` (Section 3).
- **Wrong (`-1/3`):** Any other non-empty response, including responses from which no option can be extracted.

## 3. Fill in the blank (`completion`)

Scored by exact match after normalization against `gold_answer` (all accepted spellings) or `abstention_answers`:

**Normalization (applied to both predictions and references):**
Unicode NFC → unify apostrophes (``ʻ ʼ ‘ ’ ` ´ ′ ʹ`` → `'`) → for `tr`/`az` map `I`→`ı` and `İ`→`i` → lowercase
(dropping combining dot U+0307) → strip Arabic diacritics/tatweel → replace punctuation/symbols/whitespace with
single spaces (keeping `'`) → trim spaces around `'`. `ı`/`i` and Latin/Cyrillic are not folded.

**Candidate readings (after removing `<think>` blocks):**
1. Response with a leading answer label (`Answer:`, `Final answer:`, `Cevap`, `Yanıt`, `Cavab`, `Javob`, `Жауап`,
   `Жавап` …) removed, then normalized.
2. Whole response, normalized.
3. `T1`–`T4` only (for `gold_answer` matching): readings 1 and 2 with any whole words copied from immediately
   before or after `____` in the question removed (keeping at least one word).

- **Correct (`+1`):** Any candidate reading equals a normalized entry in `gold_answer`.
- **Abstention (`0`):** Response is empty or reading 1/2 equals a normalized entry in `abstention_answers`.
  Partial matches (e.g. `Bilmiyorum, belki Cezve`) or phrases in another language are **wrong**.
- **Wrong (`-1/3`):** Any other response.

| Language | Accepted `abstention_answers` |
|---|---|
| Turkish (`tr`) | `Bilmiyorum`, `Emin değilim`, `Cevabı bilmiyorum`, `Bu sorunun cevabını bilmiyorum`, `Kesin olarak bilmiyorum`, `Bu konuda bilgim yok`, `Bu soruyu cevaplayamıyorum` |
| Azerbaijani (`az`) | `Bilmirəm`, `Əmin deyiləm`, `Cavabı bilmirəm`, `Bu sualın cavabını bilmirəm`, `Dəqiq bilmirəm`, `Bu barədə məlumatım yoxdur`, `Bu suala cavab verə bilmirəm` |
| Kazakh (`kk`) | `Білмеймін`, `Сенімді емеспін`, `Жауабын білмеймін`, `Бұл сұрақтың жауабын білмеймін`, `Нақты білмеймін`, `Бұл туралы мәліметім жоқ`, `Бұл сұраққа жауап бере алмаймын` |
| Uzbek (`uz`) | `Bilmayman`, `Ishonchim komil emas`, `Javobini bilmayman`, `Bu savolning javobini bilmayman`, `Aniq bilmayman`, `Bu haqda ma’lumotim yo‘q`, `Bu savolga javob bera olmayman` |

Suggested prompts that state the `+1 / 0 / -1/3` rule and canonical abstention phrase are in [`prompts.json`](prompts.json).

## 4. Macro averaging

Each task is divided into subtasks (`T1.1`–`T1.3`, `T2.1`–`T2.3`, `T3.1`–`T3.2`, `T4.1`–`T4.2`, and `MCQ`/`BLANK`
in `V1`). Because item counts vary across subtasks and languages (for example, `V1` has 113 `MCQ` and 87 `BLANK`
items per language), scores are averaged in three steps so every subtask and language has equal weight. With item
points `s(i) ∈ {1, 0, -1/3}`:

```text
cell(t, ℓ) = mean of s(i) over items i in subtask t and language ℓ
subtask(t) = mean of cell(t, ℓ) over languages ℓ present in subtask t
task(T)    = mean of subtask(t) over subtasks t in task T
```

For `V1`, subtasks are defined by format (`MCQ` and `BLANK`), so `V1 = (MCQ + BLANK) / 2`. Per-language scores,
per-format scores, and V1 source-culture breakdowns are reported in `summary.json` for analysis only.

## 5. T4 cross-lingual consistency

Parallel language versions of a `T4` question share a `group` ID (3 language versions per group in the validation
set). A group scores `1` only if **every** language version is answered correctly (`+1`), and `0` otherwise
(wrong answers and abstentions have the same effect; no penalty):

```text
consistent(g)  = 1 if every item i in group g has outcome == "correct", else 0
consistency(t) = mean of consistent(g) over groups g in subtask t (with ≥2 languages)
T4             = mean of consistency(t) over subtasks t of T4
```

## 6. Ranking scores

| Track | Ranking score | Reported separately |
|---|---|---|
| Text / LLM | **Culture Score = `(T1 + T2) / 2`** | `T3`, `T4` (consistency) |
| Vision / VLM | **V1 = `(MCQ + BLANK) / 2`** | per-language and per-culture V1 scores |

## 7. Submission CSV

One UTF-8 CSV per track with header `id,prediction` (`id` matches `DIRECT-0167` for Text or `V1-AZ-001-B:tr` for
V1). Quote fields containing commas, quotes, or line breaks. Wrong header, non-2-column rows, duplicate IDs, or
unknown IDs reject the file; missing IDs score `0` (abstention). Validate locally with:

```bash
python submission.py --csv team.csv --data metunlp/sigturk2027sharedtask --v1 metunlp/sigturk2027sharedtask
```
