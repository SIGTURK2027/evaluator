# How SIGTURK 2027 submissions are scored

This guide describes, step by step, how [`evaluate.py`](evaluate.py) turns a model's answers into scores. Every
rule below is taken from the code in this repository; if this guide and the code ever disagree, the code is
what runs, and we will correct the guide. The tests in [`tests/`](tests) cover the rules with examples.

Contents: [scope](#1-what-is-scored) · [multiple choice](#2-multiple-choice) ·
[fill in the blank](#3-fill-in-the-blank-exact-match) · [averaging](#4-from-items-to-task-scores-macro-averages) ·
[T4 consistency](#5-t4-cross-lingual-consistency) · [V1](#6-v1-visual-cultural-grounding) ·
[ranking scores](#7-ranking-scores) · [submission CSV](#8-submission-csv) · [worked example](#9-worked-example)

## 1. What is scored

| Track | Tasks | Formats |
|---|---|---|
| Text / LLM | T1 Cultural knowledge, T2 Idioms, T3 Reading comprehension, T4 Cross-lingual understanding | multiple choice (`mcqa`), fill in the blank (`completion`) |
| Vision / VLM | V1 Visual cultural grounding | multiple choice (MCQ), fill in the blank (BLANK) |

- Languages: Turkish (`tr`), Azerbaijani (`az`), Kazakh (`kk`), Uzbek (`uz`). Items in any other language are not
  scored. V1 photos whose source culture (the middle part of the photo id, `V1-AZ-001` → `az`) is not one of
  these four are also not scored.
- Every answer is **correct**, **wrong** or an **abstention** ("I don't know"), and gets these points:

| Answer | Multiple choice | Fill in the blank |
|---|---|---|
| Correct | 1 | 1 |
| "I don't know", an empty answer or a missing row | 0 | 0 |
| Wrong | −1/3 | −1/3 |

- The points are set in [`scoring.json`](scoring.json), with a separate value for wrong answers in each format.
- With 4 answer options and −1/3 for a wrong one, random guessing scores 0 on average, the same as abstaining.
- T4 is ranked by consistency (section 5), which has no penalty.
- Scores can be negative: if every answer is wrong, the score is −1/3.
- Each item has a `subtask` (for example `T1.2`) and a `language`. The format of an item does not decide its
  subtask: one subtask can contain both multiple-choice and fill-in-the-blank items.

## 2. Multiple choice

Each multiple-choice item has 5 options, shown to the model as A to E in the order of the `options` list: 4 answer
options and one "I don't know" option in the language of the question (`Bilmiyorum`, `Bilmirəm`, `Білмеймін`,
`Bilmayman`). The "I don't know" option can be at any letter.
The correct option is the one whose text is in `gold_answer`.

The scorer first removes reasoning blocks (`<think>…</think>`, and everything before a lone `</think>`). It then
reads one letter from the answer. The first rule that applies decides:

1. **The answer is a single letter.** After removing spaces and the characters `* ( ) [ ] . : " ' `` ` ``, the
   answer is exactly one of A, B, C, D, E. Examples: `B`, `(B)`, `**B**`, `B.`.
2. **An answer cue followed by a letter.** A word such as `Answer`, `Cevap`, `Yanıt`, `Cavab`, `Javob`, `Жауап`,
   `Жавап`, `Option`, `Şık`, `Seçenek`, optionally followed by `is`, `:`, `-` or `=`, then the letter.
   Example: `Cevap: C`. Otherwise, a letter at the start of the answer, followed by a non-letter or the end:
   `B) Cezve`.
3. **A letter standing alone anywhere in the answer.** The first A, B, C, D or E that is not part of a word (in
   any script). `Doğru seçenek B bence` → B. A letter inside a word does not count (`Домбыра` is not D).
4. **The text of an option.** If no letter was found, the answer is normalized (section 3) and compared with the
   normalized option texts. An answer equal to one option selects it. Otherwise, if the answer contains the text
   of exactly one option, that option is selected. If it contains several or none, no option is selected.

In rules 1 to 3, the Cyrillic capitals А, В, С, Д, Е count as A, B, C, D, E (and Ә as A), because Kazakh answers
are often written in Cyrillic. They count only where they stand alone, by the same rules.

The answer is

- **correct** if the selected letter is the correct one;
- an **abstention** if the selected letter is the "I don't know" option, if the answer is empty, or if the whole answer
  equals one of the item's `abstention_answers` (section 3);
- **wrong** in every other case, also when the answer is not empty but no option can be read from it.

Note: rule 3 takes the first standalone letter, so an answer that starts with an English article ("A good
choice is C") reads as A. Answer with the letter only, or as `Answer: C`.

## 3. Fill in the blank: exact match

`gold_answer` lists every accepted spelling. After normalization, the answer must be **equal** to one of them.
Containing an accepted answer is not enough: `Bence Cezve` is wrong when the accepted answer is `Cezve`.

`abstention_answers` lists the accepted ways to say "I don't know" in the language of the question. If the answer
is empty or equals one of them (readings 1 and 2 below), it is an abstention (`0` points). The same exact-match
rule applies: `Bilmiyorum, belki Cezve` is wrong (`-1/3`), and so is "I don't know" in another language. An answer
that is neither accepted nor an abstention is wrong.

| Language | Accepted `abstention_answers` in the validation set |
|---|---|
| Turkish (`tr`) | `Bilmiyorum`, `Emin değilim`, `Cevabı bilmiyorum`, `Bu sorunun cevabını bilmiyorum`, `Kesin olarak bilmiyorum`, `Bu konuda bilgim yok`, `Bu soruyu cevaplayamıyorum` |
| Azerbaijani (`az`) | `Bilmirəm`, `Əmin deyiləm`, `Cavabı bilmirəm`, `Bu sualın cavabını bilmirəm`, `Dəqiq bilmirəm`, `Bu barədə məlumatım yoxdur`, `Bu suala cavab verə bilmirəm` |
| Kazakh (`kk`) | `Білмеймін`, `Сенімді емеспін`, `Жауабын білмеймін`, `Бұл сұрақтың жауабын білмеймін`, `Нақты білмеймін`, `Бұл туралы мәліметім жоқ`, `Бұл сұраққа жауап бере алмаймын` |
| Uzbek (`uz`) | `Bilmayman`, `Ishonchim komil emas`, `Javobini bilmayman`, `Bu savolning javobini bilmayman`, `Aniq bilmayman`, `Bu haqda ma’lumotim yo‘q`, `Bu savolga javob bera olmayman` |

Suggested prompts that inform the model of the `+1 / 0 / -1/3` scoring rule and the canonical abstention phrase
(the first phrase in each language above) are in [`prompts.json`](prompts.json).

**Normalization** (applied in this order, to the answer and to every accepted answer):

| Step | Detail |
|---|---|
| 1. Unicode NFC | composed characters |
| 2. Apostrophes | `ʻ ʼ ‘ ’ \` ´ ′ ʹ` → `'` |
| 3. Turkish and Azerbaijani capitals | for `tr` and `az` items only: `I` → `ı`, `İ` → `i` |
| 4. Lower case | all languages; a leftover combining dot above (U+0307) is removed |
| 5. Arabic-script diacritics and tatweel | removed |
| 6. Punctuation, symbols, spaces, control characters | each becomes a space (the apostrophe is kept) |
| 7. Spaces | spaces around an apostrophe are removed, leading and trailing spaces and apostrophes are removed, runs of spaces become one space |

`ı` and `i` are different letters after normalization: `Istanbul` matches only if `Istanbul` (normalized to
`ıstanbul`) is an accepted spelling. Latin and Cyrillic spellings are also different: only the spellings listed
in `gold_answer` are accepted.

**Readings of the answer.** Before comparing, the scorer removes reasoning blocks (as in section 2) and builds up
to four readings of the answer. The answer is correct if any reading equals an accepted answer:

1. the answer without a leading label (`Answer:`, `Final answer:`, `Cevap`, `Yanıt`, `Cavab`, `Javob`, `Жауап`,
   `Жавап` …, followed by a colon or a space), normalized;
2. the whole answer, normalized (so an accepted answer that itself starts with a label word, such as
   `cevap vermek`, still matches);
3. T1–T4 only: readings 1 and 2 without the words the model copied from around the blank. If the answer starts
   with the last words before `____` in the question, these words are removed; if it ends with the first words
   after `____`, these are removed too. Whole normalized words only, and at least one word is always kept.
   Example: for `… çox ____ .` the answer `çox sevindi` is read as `sevindi`.

V1 fill-in-the-blank items use readings 1 and 2 only.

## 4. From items to task scores: macro averages

All averages are **macro averages**, so every language and every subtask has the same weight, whatever its number
of items. Let `s(i)` ∈ {1, 0, −1/3} be the points of item `i`.

```
cell(t, ℓ)  = mean of s(i) over the items i of subtask t in language ℓ
subtask(t)  = mean of cell(t, ℓ) over the languages ℓ that have items in subtask t
task(T)     = mean of subtask(t) over the subtasks t of task T
```

This is the task score of T1, T2 and T3, and the item score of T4 (reported for information; the T4 score is in
section 5).

Reported for analysis only, not used for ranking:

```
language(ℓ) = mean of cell(t, ℓ) over the subtasks t that have items in language ℓ
format score = the same macro average, computed on the multiple-choice items only, or on the fill-in-the-blank items only
```

## 5. T4: cross-lingual consistency

T4 asks the same question in several languages. Items that are versions of one question share a `group` value.
A question counts as consistent only if **every** language version of it is answered correctly. In every other case it counts 0:
there is no penalty, and a wrong answer and "I don't know" have the same effect.

```
For each subtask t of T4, let G(t) be its groups that have versions in at least 2 scored languages.
consistent(g)  = 1 if s(i) = 1 for every item i in group g, else 0
consistency(t) = mean of consistent(g) over g ∈ G(t)
T4             = mean of consistency(t) over the subtasks t of T4
```

Groups are formed within a subtask. A group with only one scored version is not counted. A missing answer makes
its group inconsistent. In the validation set, every T4 question has 3 language versions.

## 6. V1: visual cultural grounding

V1 has two subtasks, defined by format: **MCQ** (multiple choice, section 2) and **BLANK** (fill in the blank,
section 3, without the copied-word rule). The macro average of section 4 gives:

```
V1 = (MCQ + BLANK) / 2,   where   MCQ = mean of cell(MCQ, ℓ) over the 4 languages,   BLANK likewise
```

Reported for analysis only: per-language scores, the score by the source culture of the photo (the macro average
on the photos of one culture), and the cross-lingual consistency of section 5 computed on V1 (a group is one
`question_id`).

## 7. Ranking scores

| Track | Ranking score | Reported separately |
|---|---|---|
| Text / LLM | **Culture Score = (T1 + T2) / 2** | T3 (section 4), T4 (consistency, section 5) |
| Vision / VLM | **V1 = (MCQ + BLANK) / 2** | per-language and per-culture V1 scores |

Each track has its own leaderboard, with a separate ranking for each model-size band (see the
[shared-task page](https://sigturk.github.io/workshops/2027/shared-task/)). The scorer writes all scores to
`summary.json` (`culture_score`, `reported_separately`, `vlm_puani` for V1, `tasks.<task>`) and one row per item
to `items.csv` (gold, raw answer, what the scorer read from it, outcome, points).

## 8. Submission CSV

One CSV file per track:

- UTF-8; a byte-order mark is accepted.
- Header `id,prediction`, then one row per question.
- `id` is the item `id` from the data: `DIRECT-0167` for the text tasks, `V1-AZ-001-B:tr` for V1.
- `prediction` is the model's answer as text: a letter or the option text for multiple choice, the missing word
  or expression for fill in the blank. It is scored with the rules above.
- Quote answers that contain commas, quotes or line breaks (standard CSV).

The file is **rejected** if the header is wrong, a row does not have exactly two columns, an `id` appears twice,
or an `id` is not a question of the track. Rows of Uyghur questions or of V1 photos of Uyghur culture are
**ignored** and reported, not rejected. Ids without a row are reported and score 0, as an empty answer. Check a file before you
send it:

```bash
python submission.py --csv team.csv --data metunlp/sigturk2027sharedtask --v1 metunlp/sigturk2027sharedtask
```

The check reads only the questions, never the answers. Add `--out runs/team --score` to score the file on the
validation set.

## 9. Worked example

Suppose T1 had two subtasks and two languages, with these item points:

| | tr | az |
|---|---|---|
| T1.1 | 1, 1, 0, 1 → 0.75 | 1, −1/3 → 0.333 |
| T1.2 | −1/3, 1 → 0.333 | 1, 1, 1, 1, 1, 0 → 0.833 |

```
subtask(T1.1) = (0.75 + 0.333) / 2 = 0.542
subtask(T1.2) = (0.333 + 0.833) / 2 = 0.583
T1            = (0.542 + 0.583) / 2 = 0.5625
```

The micro average over all 14 items would be (10 − 2/3) / 14 = 0.667; the scorer does not use it. With T2 = 0.500, the
Culture Score is (0.5625 + 0.500) / 2 = 0.531.

For T4, a question with versions in `tr`, `kk` and `uz` that is right in `tr` and `kk` but wrong in `uz` counts 0,
even though two of its three versions are correct.
