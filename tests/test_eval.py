"""Regression tests for completion and MCQA scoring, prompts and the V1 metadata.jsonl reader.

Run: uvx --with huggingface_hub pytest tests
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluate as ev  # noqa: E402


WRONG = -1 / 3  # scoring.json
IDK = {"tr": ["Bilmiyorum", "Emin değilim"], "az": ["Bilmirəm", "Cavabı bilmirəm"], "kk": ["Білмеймін"]}


def completion(task, lang="tr"):
    return {"id": "x", "task": task, "language": lang, "format": "completion", "question": "q ____."}


# --------------------------------------------------------------------------- text tasks: exact match

@pytest.mark.parametrize("task", ["T1", "V1"])
@pytest.mark.parametrize("response", ["Daş", "daş", " Daş. ", "Cevap: Daş", "**Cevap:** Daş", "Answer: Daş", "Cavab: daş",
                                      "Cevap Daş", "Answer Daş", "Cavab daş", "<think>bilmiyorum</think>Daş"])
def test_completion_accepts_answer_and_label(task, response):
    assert ev.score_item(completion(task, "az"), {"answers": ["Daş"]}, response)[1] == 1


@pytest.mark.parametrize("task", ["T1", "V1"])
@pytest.mark.parametrize("response", ["Daş bazarı", "Bence Daş", "Cevap Daş olmalı", "Daşlar", "Cevaplar Daş"])
def test_completion_rejects_anything_but_an_accepted_answer(task, response):
    assert ev.score_item(completion(task, "az"), {"answers": ["Daş"]}, response)[1] == WRONG


def test_completion_gold_starting_with_a_label_word():
    assert ev.score_item(completion("T2"), {"answers": ["cevap vermek"]}, "Cevap vermek")[1] == 1
    assert ev.score_item(completion("T2"), {"answers": ["cevap vermek"]}, "Cevap: cevap vermek")[1] == 1


def test_text_completion_does_not_fold_dotless_i():
    gold = {"answers": ["İstanbul"]}
    assert ev.score_item(completion("T2"), gold, "İstanbul")[1] == 1
    assert ev.score_item(completion("T2"), gold, "Istanbul")[1] == WRONG  # needs its own accepted spelling
    assert ev.score_item(completion("T2"), {"answers": ["İstanbul", "Istanbul"]}, "Istanbul")[1] == 1


def test_text_completion_normalizes_case_apostrophes_and_punctuation():
    assert ev.score_item(completion("T3", "uz"), {"answers": ["Bog‘bon O‘g‘li"]}, "bog'bon o'g'li")[1] == 1
    assert ev.score_item(completion("T4", "kk"), {"answers": ["Тасқала"]}, "«тасқала»")[1] == 1


def test_extracted_answer_has_label_removed():
    assert ev.score_item(completion("T1"), {"answers": ["Daş"]}, "Cevap: Daş")[0] == "daş"
    assert ev.score_item(completion("V1"), {"answers": ["Daş"]}, "Cevap Daş")[0] == "daş"


def test_text_completion_removes_words_copied_from_around_the_blank():
    item = {**completion("T4", "az"), "question": "Onlar «Bu işə çox ____» deyirlər."}
    assert ev.score_item(item, {"answers": ["sevindi"]}, "çox sevindi")[1] == 1
    assert ev.score_item(item, {"answers": ["sevindi"]}, "Bu işə çox sevindi")[1] == 1
    assert ev.score_item(item, {"answers": ["sevindi"]}, "çox sevindi")[0] == "sevindi"
    full = {**completion("T1", "az"), "question": "Bu şəhərin ən qədim ____ bazarıdır."}
    assert ev.score_item(full, {"answers": ["Daş"]}, "Bu şəhərin ən qədim Daş bazarıdır.")[1] == 1


def test_text_completion_echo_removal_needs_whole_words_and_an_exact_remainder():
    item = {**completion("T1", "az"), "question": "Bu şəhərin ən qədim ____ bazarıdır."}
    assert ev.score_item(item, {"answers": ["Daş"]}, "Daş bazarı")[1] == WRONG        # different word form, not a copy
    assert ev.score_item(item, {"answers": ["Daş"]}, "qədim Od")[1] == WRONG          # copy removed, remainder wrong
    assert ev.score_item(item, {"answers": ["Daş"]}, "qədim")[1] == WRONG             # nothing left after the copy


def test_v1_completion_is_exact_match_like_text_tasks():
    item = completion("V1")
    assert ev.score_item(item, {"answers": ["Taşkent"]}, "Bu yapı Taşkent şehrindedir")[1] == WRONG
    assert ev.score_item(item, {"answers": ["Taşkent"]}, "Cevap: Taşkent şehri")[1] == WRONG
    assert ev.score_item(item, {"answers": ["İstanbul"]}, "Istanbul")[1] == WRONG
    assert ev.score_item(item, {"answers": ["İstanbul", "Istanbul"]}, "Istanbul")[1] == 1


@pytest.mark.parametrize("task", ["T1", "V1"])
def test_mcqa_same_for_text_and_v1(task):
    item = {"id": "x", "task": task, "language": "tr", "format": "mcqa", "question": "q",
            "options": ["Güveç", "Cezve", "Semaver", "Sahan"]}
    assert ev.score_item(item, {"answer": "B"}, "B")[1] == 1
    assert ev.score_item(item, {"answer": "B"}, "Cevap: B")[1] == 1
    assert ev.score_item(item, {"answer": "B"}, "A")[1] == WRONG


@pytest.mark.parametrize("response,letter", [
    ("Домбыра", "B"), ("Адалбақан", "C"), ("Сақ", "A"), ("Ахмет Байтұрсынұлы", "D"),  # option text starting with А/В/С/Д
    ("Жауап: Домбыра", "B"), ("В", "B"), ("В) Домбыра", "B"), ("(С)", "C"), ("Жауап: Д", "D"), ("**А**", "A"),
])
def test_mcqa_cyrillic_letters_only_count_when_they_stand_alone(response, letter):
    options = ["Сақ", "Домбыра", "Адалбақан", "Ахмет Байтұрсынұлы"]
    assert ev.extract_letter(response, options, "kk") == letter


# --------------------------------------------------------------------------- "I don't know"

def test_points_come_from_scoring_json():
    assert ev.POINTS == {f: {"correct": 1.0, "abstain": 0.0, "wrong": WRONG} for f in ("mcqa", "completion")}


def test_wrong_points_are_separate_for_mcqa_and_completion(monkeypatch):
    monkeypatch.setitem(ev.POINTS["completion"], "wrong", 0.0)
    assert ev.score_item(completion("T1"), {"answers": ["Daş"]}, "x")[1:] == (0.0, "wrong")
    assert ev.score_item(IDK_MCQA, {"answer": "E"}, "A")[1:] == (WRONG, "wrong")


@pytest.mark.parametrize("task", ["T1", "V1"])
@pytest.mark.parametrize("response,outcome", [
    ("Bilmirəm", "abstain"), ("bilmirəm.", "abstain"), ("Cavab: Bilmirəm", "abstain"), ("Cavabı bilmirəm", "abstain"),
    ("", "abstain"), ("  ", "abstain"), ("<think>Daş?</think>", "abstain"), ("<think>Daş</think>Bilmirəm", "abstain"),
    ("Bilmirəm, bəlkə Daş", "wrong"), ("Bilmiyorum", "wrong"),  # not in the item's list (another language)
    ("Daş", "correct"),
])
def test_completion_abstention(task, response, outcome):
    item = {**completion(task, "az"), "abstention_answers": IDK["az"]}
    points = {"correct": 1, "abstain": 0, "wrong": WRONG}[outcome]
    assert ev.score_item(item, {"answers": ["Daş"]}, response)[1:] == (points, outcome)


def test_gold_answer_wins_over_an_equal_abstention_answer():
    item = {**completion("T2"), "abstention_answers": IDK["tr"]}
    assert ev.score_item(item, {"answers": ["bilmiyorum"]}, "Bilmiyorum")[2] == "correct"


IDK_MCQA = {"id": "x", "task": "T1", "language": "tr", "format": "mcqa", "question": "q",
            "options": ["Güveç", "Cezve", "Bilmiyorum", "Semaver", "Sahan"], "abstention_answers": IDK["tr"]}


@pytest.mark.parametrize("response,letter,outcome", [
    ("E", "E", "correct"), ("Cevap: E", "E", "correct"), ("E) Sahan", "E", "correct"), ("Е", "E", "correct"),  # Cyrillic Е
    ("Sahan", "E", "correct"), ("C", "C", "abstain"), ("C) Bilmiyorum", "C", "abstain"), ("Bilmiyorum", "C", "abstain"),
    ("Emin değilim", None, "abstain"), ("", None, "abstain"), ("B", "B", "wrong"), ("F", None, "wrong"),
    ("hiçbiri", None, "wrong"),
])
def test_mcqa_with_an_i_dont_know_option(response, letter, outcome):
    points = {"correct": 1, "abstain": 0, "wrong": WRONG}[outcome]
    assert ev.score_item(IDK_MCQA, {"answer": "E"}, response) == (letter, points, outcome)


def test_e_is_no_answer_when_there_are_four_options():
    assert ev.extract_letter("E", ["a1", "b1", "c1", "d1"], "tr") is None


def test_two_i_dont_know_options_are_rejected():
    with pytest.raises(ValueError, match="more than one"):
        ev.abstain_letter({**IDK_MCQA, "options": ["Bilmiyorum", "Emin değilim", "a", "b", "c"]})


def test_prompts_name_the_letters_and_how_to_abstain():
    p = ev.PROMPTS["text"]["en"]
    mc_text = ev.build_prompt(IDK_MCQA)
    mc_vision = ev.build_prompt({**IDK_MCQA, "task": "V1"})
    assert "(A–E)" in mc_text and "-1/3" in mc_text and "“Bilmiyorum”" in mc_text
    assert "(A–E)" in mc_vision and "-1/3" in mc_vision and "“Bilmiyorum”" in mc_vision
    item = {**completion("T1", "az"), "abstention_answers": IDK["az"]}
    expected_en = (f"{p['fill']} {p['fill_rule']} Correct answers score +1, wrong answers score -1/3, "
                   "and writing “Bilmirəm” scores 0. If you are not sure, write only “Bilmirəm”.\n\nq ____.")
    assert ev.build_prompt(item, "en") == expected_en
    v_comp = ev.build_prompt({**item, "task": "V1"})
    assert "“Bilmirəm”" in v_comp and "-1/3" in v_comp
    for block in ev.PROMPTS.values():
        if isinstance(block, dict):
            for key in ("unknown", "mc_unknown"):
                assert all("{abstain}" in lang_p[key] and "{wrong}" in lang_p[key] for lang_p in block.values())


# --------------------------------------------------------------------------- prompts

def mcqa(task, lang="tr", **kw):
    return {"id": "x", "task": task, "language": lang, "format": "mcqa", "question": "q?",
            "options": ["a", "b", "c", "d"], **kw}


def test_every_text_prompt_language_has_every_part():
    keys = set(ev.PROMPTS["text"]["en"])
    assert {"fill", "fill_rule", "choose", "choose_rule", "read", "passage", "T2", "T3", "T4", "unknown", "mc_unknown"} <= keys
    for lang, p in ev.PROMPTS["text"].items():
        assert set(p) == keys, lang
        assert "(____)" in p["fill"], lang


def test_text_prompt_uses_item_language_by_default():
    p = ev.PROMPTS["text"]
    assert ev.build_prompt(completion("T1", "kk")).startswith(p["kk"]["fill"])
    assert ev.build_prompt(completion("T1", "kk"), "en").startswith(p["en"]["fill"])
    assert ev.build_prompt(mcqa("T1", "uz")).startswith(p["uz"]["choose"])


def test_text_prompt_adds_task_hint_in_order_and_item_last():
    p = ev.PROMPTS["text"]["en"]
    assert ev.build_prompt(completion("T1"), "en") == f"{p['fill']} {p['fill_rule']}\n\nq ____."
    assert ev.build_prompt(completion("T2"), "en").startswith(f"{p['fill']} {p['T2']} {p['fill_rule']}")
    assert ev.build_prompt(completion("T4"), "en").startswith(f"{p['fill']} {p['T4']} {p['fill_rule']}")
    t3 = ev.build_prompt({**completion("T3"), "passage": "metin"}, "en")
    assert t3 == f"{p['read']} {p['fill']} {p['T3']} {p['fill_rule']}\n\n{p['passage']}\nmetin\n\nq ____."
    assert ev.build_prompt(mcqa("T3", passage="metin"), "en").startswith(f"{p['read']} {p['choose']} " + p["choose_rule"].replace("{letters}", "A–D"))
    assert ev.build_prompt(mcqa("T2"), "en").endswith("q?\nA) a\nB) b\nC) c\nD) d")


def test_every_vision_prompt_language_has_every_part():
    assert set(ev.PROMPTS["vision"]) == set(ev.PROMPTS["text"])
    for lang, p in ev.PROMPTS["vision"].items():
        assert set(p) == {"passage", "question", "mc", "mc_unknown", "complete", "unknown"}, lang


def test_vision_prompt_uses_item_language_by_default():
    item = {"id": "v", "task": "V1", "language": "kk", "format": "mcqa", "question": "q?", "options": ["a", "b", "c", "d"]}
    p = ev.PROMPTS["vision"]
    assert ev.build_prompt(item) == f"{p['kk']['question']} q?\nA) a\nB) b\nC) c\nD) d\n\n" + p["kk"]["mc"].replace("{letters}", "A–D")
    assert ev.build_prompt(item, "en") == ("Question: q?\nA) a\nB) b\nC) c\nD) d\n\n"
                                           "Answer with only the letter (A–D) of the correct option. Do not explain.")
    blank = {**item, "language": "uz", "format": "completion", "question": "Görseldeki yapının bulunduğu şehir: "}
    assert ev.build_prompt(blank) == f"{p['uz']['complete']}\n\nGörseldeki yapının bulunduğu şehir:"  # item last
    with pytest.raises(ValueError):
        ev.build_prompt({**item, "language": "xx"})


# --------------------------------------------------------------------------- leaderboard score

def test_culture_score_is_mean_of_t1_t2_and_t3_t4_are_separate(tmp_path):
    data, pred = tmp_path / "data", tmp_path / "pred"
    for sub in ("questions", "gold"):
        (data / sub).mkdir(parents=True)
    pred.mkdir()
    answers = {"T1": "Daş", "T2": "Ağac", "T3": "Qum", "T4": "Dəmir"}
    responses = {"T1": "Daş", "T2": "yanlış", "T3": "Qum", "T4": "Dəmir"}
    for task, gold in answers.items():
        langs = ("az", "kk") if task == "T4" else ("az",)  # T4 is scored by consistency: one question in two languages
        items = [{"id": f"{task}-{l}", "subtask": f"{task}.1", "language": l, "format": "completion", "question": "q ____.",
                  **({"group": "G1"} if task == "T4" else {})} for l in langs]
        (data / "questions" / f"{task}.json").write_text(json.dumps({"task": task, "items": items}), encoding="utf-8")
        (data / "gold" / f"{task}.json").write_text(
            json.dumps({"task": task, "answers": {it["id"]: {"answers": [gold]} for it in items}}), encoding="utf-8")
        (pred / f"{task}.json").write_text(json.dumps({"predictions": {it["id"]: responses[task] for it in items}}),
                                           encoding="utf-8")
    s = ev.score(str(data), str(pred), verbose=False)
    assert s["culture_score"] == pytest.approx((1 + WRONG) / 2) and s["culture_tasks"] == ["T1", "T2"]
    assert s["reported_separately"] == {"T3": 1.0, "T4": 1.0}
    assert "llm_puani" not in s


# --------------------------------------------------------------------------- V1 metadata.jsonl

def v1_row(rid, fmt, options, gold, lang="tr"):
    qid, _ = rid.split(":")
    return {"file_name": f"images/{qid[:-2]}.jpg", "rendering_id": rid, "question_id": qid, "photo_id": qid[:-2],
            "language": lang, "format": fmt, "question": "q", "options": options, "gold_answer": gold}


def v1_data(tmp_path, rows):
    """A local V1 folder (metadata.jsonl + images/), as in the vlm/ folder of the Hugging Face dataset."""
    with open(tmp_path / "metadata.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    return str(tmp_path)


def test_v1_metadata_loader(tmp_path, monkeypatch):
    data = v1_data(tmp_path, [
        v1_row("V1-AZ-901-M:tr", "multiple_choice", ["a", "b", "c", "d"], ["c"]),
        v1_row("V1-AZ-901-B:kk", "fill_blank", [], ["Testkent", "Test-kent"], "kk"),
        v1_row("V1-AZ-907-B:tr", "multiple_choice", ["a", "b", "c", "d"], ["a"]),
    ])
    monkeypatch.setattr(ev, "V1_SOURCE", data)
    assert ev.available_tasks(str(tmp_path / "no-text-data")) == ["V1"]
    items = {it["id"]: it for it in ev.load_questions(data, "V1")}
    gold = ev.load_gold(data, "V1")
    mc, blank = items["V1-AZ-901-M:tr"], items["V1-AZ-901-B:kk"]
    assert (mc["subtask"], mc["format"], mc["group"], mc["source_culture"]) == ("MCQ", "mcqa", "V1-AZ-901-M", "az")
    assert mc["image_path"] == os.path.join(data, "images", "V1-AZ-901.jpg")
    assert gold["V1-AZ-901-M:tr"] == {"answer": "C", "answer_text": "c"}
    assert (blank["subtask"], blank["format"], blank["language"]) == ("BLANK", "completion", "kk")
    assert gold["V1-AZ-901-B:kk"] == {"answers": ["Testkent", "Test-kent"]}
    assert items["V1-AZ-907-B:tr"]["subtask"] == "MCQ"  # subtask follows the format, not the id suffix
    assert "gold_answer" not in mc


@pytest.mark.parametrize("row", [
    v1_row("V1-AZ-901-M:tr", "multiple_choice", ["a", "b", "c", "d"], ["e"]),
    v1_row("V1-AZ-901-M:tr", "multiple_choice", ["a", "b", "c"], ["a"]),
    v1_row("V1-AZ-901-B:tr", "fill_blank", [], []),
])
def test_v1_metadata_rejects_malformed_rows(tmp_path, row):
    with pytest.raises(ValueError):
        ev.load_v1(v1_data(tmp_path, [row]))


def public_v1(tmp_path, rows, gold_file=False):
    """metadata.jsonl without gold_answer (public layout); gold_file=True adds gold.jsonl (private layout)."""
    with open(tmp_path / "metadata.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps({k: v for k, v in r.items() if k != "gold_answer"}, ensure_ascii=False) + "\n" for r in rows)
    if gold_file:
        with open(tmp_path / "gold.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps({"rendering_id": r["rendering_id"], "gold_answer": r["gold_answer"]}, ensure_ascii=False) + "\n"
                         for r in rows)
    return str(tmp_path)


V1_ROWS = [v1_row("V1-AZ-901-M:tr", "multiple_choice", ["a", "b", "c", "d"], ["c"]),
           v1_row("V1-AZ-901-B:kk", "fill_blank", [], ["Testkent", "Test-kent"], "kk")]


def test_v1_gold_from_separate_gold_file(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "V1_SOURCE", public_v1(tmp_path, V1_ROWS, gold_file=True))
    assert ev.has_gold("unused", "V1")
    assert ev.load_gold("unused", "V1") == {"V1-AZ-901-M:tr": {"answer": "C", "answer_text": "c"},
                                            "V1-AZ-901-B:kk": {"answers": ["Testkent", "Test-kent"]}}


def test_v1_public_data_loads_questions_without_gold(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "V1_SOURCE", public_v1(tmp_path, V1_ROWS))
    items = {it["id"]: it for it in ev.load_questions("unused", "V1")}
    assert items["V1-AZ-901-M:tr"]["options"] == ["a", "b", "c", "d"]
    assert not ev.has_gold("unused", "V1")
    with pytest.raises(FileNotFoundError):
        ev.load_gold("unused", "V1")


def test_v1_gold_file_with_unknown_id_is_rejected(tmp_path):
    data = public_v1(tmp_path, V1_ROWS, gold_file=True)
    with open(tmp_path / "gold.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"rendering_id": "V1-XX-999-B:tr", "gold_answer": ["x"]}) + "\n")
    with pytest.raises(ValueError, match="not in metadata.jsonl"):
        ev.load_v1(data)


def test_v1_skips_languages_and_cultures_outside_the_shared_task(tmp_path, monkeypatch):
    rows = V1_ROWS + [v1_row("V1-AZ-901-M:ug", "multiple_choice", ["a", "b", "c", "d"], ["c"], "ug"),
                      v1_row("V1-UG-901-M:tr", "multiple_choice", ["a", "b", "c", "d"], ["c"])]
    monkeypatch.setattr(ev, "V1_SOURCE", public_v1(tmp_path, rows, gold_file=True))
    assert set(ev.load_gold("unused", "V1")) == {"V1-AZ-901-M:tr", "V1-AZ-901-B:kk"}


def test_text_questions_outside_the_shared_task_languages_are_skipped(tmp_path):
    (tmp_path / "questions").mkdir()
    items = [{**completion("T1", lang), "id": lang} for lang in ("tr", "ug")]
    (tmp_path / "questions" / "T1.json").write_text(json.dumps({"task": "T1", "items": items}), encoding="utf-8")
    assert [it["id"] for it in ev.load_questions(str(tmp_path), "T1")] == ["tr"]


def test_v1_mcq_options_are_checked_without_gold(tmp_path):
    with pytest.raises(ValueError, match="4 distinct options"):
        ev.load_v1(public_v1(tmp_path, [v1_row("V1-AZ-901-M:tr", "multiple_choice", ["a", "b", "c"], ["a"])]))


def test_v1_mcq_may_have_one_i_dont_know_option(tmp_path):
    row = {**v1_row("V1-AZ-901-M:tr", "multiple_choice", ["a", "b", "Bilmiyorum", "c", "d"], ["d"]),
           "abstention_answers": IDK["tr"]}
    item, gold = ev.load_v1(v1_data(tmp_path, [row]))["V1-AZ-901-M:tr"]
    assert gold["answer"] == "E" and ev.abstain_letter(item) == "C"
    row["abstention_answers"] = []  # five options, none of them "I don't know"
    with pytest.raises(ValueError, match="4 distinct options"):
        ev.load_v1(v1_data(tmp_path, [row]))


def test_text_data_without_gold_files(tmp_path):
    (tmp_path / "questions").mkdir()
    (tmp_path / "questions" / "T1.json").write_text(json.dumps({"task": "T1", "items": []}), encoding="utf-8")
    assert not ev.has_gold(str(tmp_path), "T1")
    with pytest.raises(FileNotFoundError):
        ev.load_gold(str(tmp_path), "T1")


# --------------------------------------------------------------------------- Hugging Face dataset layout

HF_T4 = [
    {"id": "D-1", "group": "D-0", "subtask": "T4.1", "language": "az", "format": "mcqa", "question": "q?",
     "options": ["Sümük", "Mis", "Qamış", "Taxta"], "gold_answer": ["Qamış"]},
    {"id": "D-2", "group": "D-0", "subtask": "T4.1", "language": "kk", "format": "completion", "question": "q ____.",
     "gold_answer": ["Қамыс", "қамыс"]},
    {"id": "D-3", "group": "D-9", "subtask": "T4.1", "language": "ug", "format": "completion", "question": "q ____.",
     "gold_answer": ["x"]},
]


def hf_text(root, task="T4", items=HF_T4):
    """<root>/LLM/<task>_validation.json as in the Hugging Face dataset (gold_answer inside each item)."""
    (root / "LLM").mkdir(parents=True, exist_ok=True)
    (root / "LLM" / f"{task}_validation.json").write_text(
        json.dumps({"canary": "c", "task": task, "split": "validation", "items": items}, ensure_ascii=False),
        encoding="utf-8")
    return str(root)


@pytest.mark.parametrize("sub", ["", "LLM"])
def test_hf_text_layout_reads_questions_and_gold_from_root_or_llm_folder(tmp_path, sub):
    data = os.path.join(hf_text(tmp_path), sub)
    assert ev.available_tasks(data) == ["T4", "V1"]
    items = ev.load_questions(data, "T4")
    assert [it["id"] for it in items] == ["D-1", "D-2"]  # Uyghur skipped
    assert all("gold_answer" not in it for it in items)
    assert "Qamış" not in ev.build_prompt(items[1]) and "gold" not in json.dumps(items)
    assert ev.has_gold(data, "T4")
    assert ev.load_gold(data, "T4") == {"D-1": {"answer": "C", "answer_text": "Qamış"},
                                        "D-2": {"answers": ["Қамыс", "қамыс"]}}


def test_hf_text_layout_scores_t4_by_consistency(tmp_path):
    data, pred = hf_text(tmp_path / "data"), tmp_path / "pred"
    pred.mkdir()
    (pred / "T4.json").write_text(json.dumps({"predictions": {"D-1": "C", "D-2": "қамыс"}}), encoding="utf-8")
    s = ev.score(data, str(pred), verbose=False)
    assert s["tasks"]["T4"]["score"] == 1.0 and s["tasks"]["T4"]["parallel_items"] == 1
    (pred / "T4.json").write_text(json.dumps({"predictions": {"D-1": "C", "D-2": "yanlış"}}), encoding="utf-8")
    assert ev.score(data, str(pred), verbose=False)["tasks"]["T4"]["score"] == 0.0


@pytest.mark.parametrize("response,outcomes", [("yanlış", (1, 0, 1)), ("", (1, 1, 0)), ("Білмеймін", (1, 1, 0))])
def test_t4_group_with_a_wrong_or_abstained_version_scores_zero_without_penalty(tmp_path, response, outcomes):
    items = [HF_T4[0], {**HF_T4[1], "abstention_answers": IDK["kk"]}]
    data, pred = hf_text(tmp_path / "data", items=items), tmp_path / "pred"
    pred.mkdir()
    (pred / "T4.json").write_text(json.dumps({"predictions": {"D-1": "C", "D-2": response}}), encoding="utf-8")
    t4 = ev.score(data, str(pred), verbose=False)["tasks"]["T4"]
    assert t4["score"] == 0 and tuple(t4["outcomes"].values()) == outcomes


def test_missing_predictions_score_as_empty_answers(tmp_path):
    data, pred = hf_text(tmp_path / "data"), tmp_path / "pred"
    pred.mkdir()
    (pred / "T4.json").write_text(json.dumps({"predictions": {}}), encoding="utf-8")
    s = ev.score(data, str(pred), verbose=False)
    assert s["missing_predictions"] == {"T4": 2} and s["tasks"]["T4"]["item_score"] == 0


def test_t4_without_group_warns_and_leaves_the_t4_score_empty(tmp_path, capsys):
    items = [{k: v for k, v in it.items() if k != "group"} for it in HF_T4]
    data, pred = hf_text(tmp_path / "data", items=items), tmp_path / "pred"
    pred.mkdir()
    (pred / "T4.json").write_text(json.dumps({"predictions": {"D-1": "C", "D-2": "қамыс"}}), encoding="utf-8")
    s = ev.score(data, str(pred), verbose=False)
    assert s["tasks"]["T4"]["score"] is None and s["tasks"]["T4"]["items_without_group"] == 2
    assert s["tasks"]["T4"]["item_score"] == 1.0
    assert "no 'group' field" in capsys.readouterr().err


def test_hf_text_item_without_gold_answer_means_no_gold(tmp_path):
    items = [{k: v for k, v in it.items() if k != "gold_answer"} for it in HF_T4]
    data = hf_text(tmp_path, items=items)
    assert not ev.has_gold(data, "T4")
    with pytest.raises(FileNotFoundError):
        ev.load_gold(data, "T4")


def hf_vlm(root, rows):
    """<root>/VLM/VLM_validation.json (a JSON object with items, not JSONL) as in the Hugging Face dataset."""
    (root / "VLM").mkdir(parents=True)
    hf = [{"id": r["rendering_id"], **{k: v for k, v in r.items() if k != "rendering_id"},
           "format": {"multiple_choice": "mcqa", "fill_blank": "completion"}[r["format"]]} for r in rows]
    (root / "VLM" / "VLM_validation.json").write_text(json.dumps({"task": "VLM", "items": hf}, ensure_ascii=False),
                                                     encoding="utf-8")
    return str(root)


@pytest.mark.parametrize("sub", ["", "VLM"])
def test_hf_vlm_layout(tmp_path, monkeypatch, sub):
    rows = V1_ROWS + [v1_row("V1-UG-901-M:tr", "multiple_choice", ["a", "b", "c", "d"], ["c"])]
    root = hf_vlm(tmp_path, rows)
    monkeypatch.setattr(ev, "V1_SOURCE", os.path.join(root, sub))
    items = {it["id"]: it for it in ev.load_questions("unused", "V1")}
    assert set(items) == {"V1-AZ-901-M:tr", "V1-AZ-901-B:kk"}
    mc, blank = items["V1-AZ-901-M:tr"], items["V1-AZ-901-B:kk"]
    assert (mc["subtask"], mc["format"], blank["subtask"], blank["format"]) == ("MCQ", "mcqa", "BLANK", "completion")
    assert mc["image_path"] == os.path.join(root, "VLM", "images", "V1-AZ-901.jpg")
    assert ev.load_gold("unused", "V1") == {"V1-AZ-901-M:tr": {"answer": "C", "answer_text": "c"},
                                            "V1-AZ-901-B:kk": {"answers": ["Testkent", "Test-kent"]}}
    assert ev.v1_file() == os.path.join(root, "VLM", "VLM_validation.json")


def test_apply_chat_template_disables_thinking():
    seen = []

    class ModernTok:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True):
            seen.append((messages, enable_thinking))
            return "OFF" if not enable_thinking else "ON"

    class LegacyTok:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return "LEGACY"

    assert ev._apply_chat_template(ModernTok(), [{"role": "user", "content": "hi"}]) == "OFF"
    assert ev._apply_chat_template(ModernTok(), [{"role": "user", "content": "hi"}], enable_thinking=True) == "ON"
    assert seen == [([{"role": "user", "content": "hi"}], False), ([{"role": "user", "content": "hi"}], True)]
    assert ev._apply_chat_template(LegacyTok(), [{"role": "user", "content": "hi"}]) == "LEGACY"
