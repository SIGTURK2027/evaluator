"""Tests for the submission CSV check and converter.

Run: uvx --with huggingface_hub pytest tests
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import submission  # noqa: E402


def text_data(tmp_path, items):
    """<tmp>/text/questions/<task>.json from {task: [ids]} (questions only, no gold)."""
    q = tmp_path / "text" / "questions"
    q.mkdir(parents=True)
    for task, ids in items.items():
        (q / f"{task}.json").write_text(json.dumps({"task": task, "items": [{"id": i, "language": "tr"} for i in ids]}), encoding="utf-8")
    return str(tmp_path / "text")


def v1_public(tmp_path, rids):
    """A V1 folder whose metadata.jsonl has no gold_answer, like the public release."""
    d = tmp_path / "vlm"
    d.mkdir()
    rows = [{"file_name": "images/x.jpg", "rendering_id": r, "question_id": r.split(":")[0], "photo_id": r[:9],
             "language": r.split(":")[1], "format": "fill_blank", "question": "q", "options": []} for r in rids]
    (d / "metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(d)


def write_csv(tmp_path, text, name="team.csv", encoding="utf-8"):
    p = tmp_path / name
    p.write_bytes(text.encode(encoding))
    return str(p)


TEXT = {"T1": ["T1-a", "T1-b"], "T2": ["T2-a"], "T3": ["T3-a"], "T4": ["T4-a"]}


def test_converts_text_rows_and_writes_every_text_task(tmp_path):
    data = text_data(tmp_path, TEXT)
    csv_path = write_csv(tmp_path, 'id,prediction\nT1-a,Su\nT1-b,"Bakı, Şəki"\nT2-a,"de ""deyim"""\n')
    out = str(tmp_path / "out")
    r = submission.convert(csv_path, data, out)
    assert r["errors"] == [] and r["tasks"] == ["T1", "T2", "T3", "T4"]
    assert r["missing"] == {"T1": 0, "T2": 0, "T3": 1, "T4": 1}
    t1 = json.load(open(os.path.join(out, "T1.json"), encoding="utf-8"))
    assert t1["predictions"] == {"T1-a": "Su", "T1-b": "Bakı, Şəki"} and t1["model"] == "team"
    assert json.load(open(os.path.join(out, "T2.json"), encoding="utf-8"))["predictions"] == {"T2-a": 'de "deyim"'}
    assert json.load(open(os.path.join(out, "T3.json"), encoding="utf-8"))["predictions"] == {}


def test_accepts_bom_and_crlf_and_keeps_unicode(tmp_path):
    data = text_data(tmp_path, TEXT)
    csv_path = write_csv(tmp_path, "﻿id,prediction\r\nT1-a,تېستكەنت\r\nT2-a,Қашғар\r\n")
    out = str(tmp_path / "out")
    assert submission.convert(csv_path, data, out)["errors"] == []
    assert json.load(open(os.path.join(out, "T1.json"), encoding="utf-8"))["predictions"]["T1-a"] == "تېستكەنت"


@pytest.mark.parametrize("text", ["id;prediction\nT1-a;Su\n", "prediction,id\nSu,T1-a\n", ""])
def test_rejects_wrong_header(tmp_path, text):
    with pytest.raises(ValueError):
        submission.convert(write_csv(tmp_path, text), text_data(tmp_path, TEXT))


def test_rejects_unquoted_comma(tmp_path):
    with pytest.raises(ValueError, match="row 2"):
        submission.convert(write_csv(tmp_path, "id,prediction\nT1-a,Bakı, Şəki\n"), text_data(tmp_path, TEXT))


def test_duplicate_and_unknown_ids_are_errors_and_nothing_is_written(tmp_path):
    data = text_data(tmp_path, TEXT)
    out = tmp_path / "out"
    r = submission.convert(write_csv(tmp_path, "id,prediction\nT1-a,Su\nT1-a,Su\nT9-z,x\n"), data, str(out))
    assert r["errors"] == ["duplicate id: T1-a (2 rows)", "unknown id: T9-z"]
    assert not out.exists()


def test_v1_ids_come_from_metadata_without_gold(tmp_path):
    data = text_data(tmp_path, TEXT)
    v1 = v1_public(tmp_path, ["V1-AZ-901-B:tr", "V1-AZ-901-B:kk"])
    out = str(tmp_path / "out")
    r = submission.convert(write_csv(tmp_path, "id,prediction\nV1-AZ-901-B:tr,Testkent\n"), data, out, v1)
    assert r["errors"] == [] and r["tasks"] == ["V1"] and r["missing"] == {"V1": 1}
    assert not os.path.exists(os.path.join(out, "T1.json"))  # text track not entered
    assert json.load(open(os.path.join(out, "V1.json"), encoding="utf-8"))["predictions"] == {"V1-AZ-901-B:tr": "Testkent"}


def test_v1_ids_outside_the_shared_task_are_not_questions(tmp_path):
    data = text_data(tmp_path, TEXT)
    v1 = v1_public(tmp_path, ["V1-AZ-901-B:tr", "V1-AZ-901-B:ug", "V1-UG-901-B:tr"])
    r = submission.convert(write_csv(tmp_path, "id,prediction\nV1-AZ-901-B:tr,Testkent\n"), data, None, v1)
    assert r["errors"] == [] and r["missing"] == {"V1": 0}


def test_out_of_scope_ids_in_a_submission_are_ignored_not_rejected(tmp_path):
    data = text_data(tmp_path, TEXT)
    v1 = v1_public(tmp_path, ["V1-AZ-901-B:tr", "V1-AZ-901-B:ug", "V1-UG-901-B:tr"])
    out = tmp_path / "out"
    csv_path = write_csv(tmp_path, "id,prediction\nV1-AZ-901-B:tr,Testkent\nV1-UG-901-B:tr,x\nV1-AZ-901-B:ug,y\n")
    r = submission.convert(csv_path, data, str(out), v1)
    assert r["errors"] == [] and r["ignored"] == ["V1-AZ-901-B:ug", "V1-UG-901-B:tr"]
    assert json.loads((out / "V1.json").read_text(encoding="utf-8"))["predictions"] == {"V1-AZ-901-B:tr": "Testkent"}
    r = submission.convert(write_csv(tmp_path, "id,prediction\nV1-AZ-901-B:tr,a\nV1-XX-999-B:tr,b\n"), data, None, v1)
    assert r["errors"] == ["unknown id: V1-XX-999-B:tr"]  # ids that are not in the data at all are still errors


def test_check_only_writes_nothing(tmp_path):
    data = text_data(tmp_path, TEXT)
    r = submission.convert(write_csv(tmp_path, "id,prediction\nT1-a,Su\n"), data)
    assert r["errors"] == [] and r["answered"]["T1"] == 1
    assert sorted(os.listdir(tmp_path)) == ["team.csv", "text"]


def test_hf_layout_ids(tmp_path):
    (tmp_path / "hf" / "LLM").mkdir(parents=True)
    (tmp_path / "hf" / "LLM" / "T1_validation.json").write_text(json.dumps({"task": "T1", "items": [
        {"id": "DIRECT-0001", "language": "tr", "gold_answer": ["x"]},
        {"id": "DIRECT-0002", "language": "ug", "gold_answer": ["x"]}]}), encoding="utf-8")
    (tmp_path / "hf" / "VLM").mkdir()
    (tmp_path / "hf" / "VLM" / "VLM_validation.json").write_text(json.dumps({"task": "VLM", "items": [
        {"id": "V1-AZ-901-B:tr", "question_id": "V1-AZ-901-B", "photo_id": "V1-AZ-901", "language": "tr",
         "format": "completion", "question": "q", "file_name": "images/x.jpg", "gold_answer": ["x"]}]}), encoding="utf-8")
    data = str(tmp_path / "hf")
    r = submission.convert(write_csv(tmp_path, "id,prediction\nDIRECT-0001,Su\nV1-AZ-901-B:tr,Testkent\nDIRECT-0002,x\nDIRECT-9999,y\n"),
                           data, None, data)
    assert r["errors"] == ["unknown id: DIRECT-9999"] and r["ignored"] == ["DIRECT-0002"]  # DIRECT-0002 is Uyghur
    assert r["answered"] == {"T1": 1, "V1": 1} and r["missing"] == {"T1": 0, "V1": 0}
