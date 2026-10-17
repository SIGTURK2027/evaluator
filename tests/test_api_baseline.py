"""Tests for the run metadata of the API runner (no requests are sent).

Run: uvx --with huggingface_hub --with httpx pytest tests
"""
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import api_baseline  # noqa: E402
import evaluate as ev  # noqa: E402


def test_provenance_has_question_checksums_and_commit(tmp_path, monkeypatch):
    (tmp_path / "questions").mkdir()
    text = json.dumps({"task": "T1", "items": []}).encode()
    (tmp_path / "questions" / "T1.json").write_bytes(text)
    v1 = tmp_path / "vlm"
    v1.mkdir()
    (v1 / "metadata.jsonl").write_bytes(b"{}\n")
    monkeypatch.setattr(ev, "V1_SOURCE", str(v1))
    p = api_baseline.provenance(str(tmp_path), ["T1", "V1"])
    assert p["question_sha256"] == {"T1": hashlib.sha256(text).hexdigest(), "V1": hashlib.sha256(b"{}\n").hexdigest()}
    assert p["evaluator_commit"] is None or re.fullmatch(r"[0-9a-f]{40}", p["evaluator_commit"])
