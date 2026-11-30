"""Check a submission CSV and convert it into the evaluator's prediction files.

  python submission.py --csv team.csv --data <data> --out runs/team [--v1 <repo id or folder>] [--score]

CSV: UTF-8 (a BOM is accepted), header `id,prediction`, one row per question. Text tasks: id = item id
(DIRECT-0167); V1: id = rendering id (V1-AZ-001-B:tr). Answers that contain commas, quotes or line breaks must be
quoted (standard CSV). The check needs only the questions, not the gold, so it runs on the public data too.

Errors (nothing is written): wrong header, a row without exactly 2 columns, a duplicate id, an id that is not a
question. Missing ids are reported and count as wrong when scored. A track the CSV takes part in (text = any T1–T4
id, vision = any V1 id) gets a prediction file for each of its tasks.
Writes <out>/<task>.json = {"model", "task", "predictions": {id: prediction}}; --score then runs evaluate.score
(needs the gold).
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter

import evaluate as ev

HEADER = ["id", "prediction"]


def question_ids(data_dir, v1_source=None):
    """{id: task}: T1–T4 from <data_dir>/questions; V1 from metadata.jsonl when v1_source is given (no gold read)."""
    ids = {}
    for task in ev.TEXT_TASKS:
        path = os.path.join(data_dir, "questions", f"{task}.json")
        if os.path.exists(path):
            ids.update((it["id"], task) for it in ev._read_json(path)["items"] if it["language"] in ev.LANGUAGES)
    if v1_source:
        with open(os.path.join(ev.v1_dir(v1_source), "metadata.jsonl"), encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        ids.update((r["rendering_id"], "V1") for r in rows if r["language"] in ev.LANGUAGES
                   and r["photo_id"].split("-")[1].lower() in ev.SOURCE_CULTURES)
    return ids


def read_submission(path):
    """[(id, prediction)] from the CSV; raises ValueError for a wrong header or a row without 2 columns."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    if not rows or [h.strip().lower() for h in rows[0]] != HEADER:
        raise ValueError(f"the header must be '{','.join(HEADER)}', found {rows[0] if rows else 'an empty file'}")
    out = []
    for n, row in enumerate(rows[1:], start=2):
        if not any(cell.strip() for cell in row):
            continue
        if len(row) != 2:
            raise ValueError(f"row {n}: {len(row)} columns instead of 2 (quote answers that contain commas)")
        out.append((row[0].strip(), row[1]))
    return out


def convert(csv_path, data_dir, out_dir=None, v1_source=None, name=None):
    """Check the CSV; if it has no errors and out_dir is given, write the prediction files.
    Returns {"errors": [...], "missing": {task: n}, "answered": {task: n}, "tasks": [...]}."""
    rows = read_submission(csv_path)
    wants_v1 = any(i.startswith("V1-") for i, _ in rows)
    ids = question_ids(data_dir, (v1_source or ev.V1_SOURCE) if wants_v1 else None)
    counts = Counter(i for i, _ in rows)
    errors = [f"duplicate id: {i} ({n} rows)" for i, n in sorted(counts.items()) if n > 1]
    errors += [f"unknown id: {i}" for i in sorted(counts) if i not in ids]
    preds = {}
    for i, p in rows:
        if i in ids:
            preds.setdefault(ids[i], {})[i] = p
    tracks = {"text" if t in ev.TEXT_TASKS else "vision" for t in preds}
    tasks = [t for t in ev.TEXT_TASKS + ev.VISION_TASKS if ("text" if t in ev.TEXT_TASKS else "vision") in tracks
             and t in set(ids.values())]
    task_ids = Counter(ids.values())
    report = {"errors": errors, "tasks": tasks,
              "answered": {t: len(preds.get(t, {})) for t in tasks},
              "missing": {t: task_ids[t] - len(preds.get(t, {})) for t in tasks}}
    if out_dir and not errors:
        os.makedirs(out_dir, exist_ok=True)
        model = name or os.path.splitext(os.path.basename(csv_path))[0]
        for t in tasks:
            with open(os.path.join(out_dir, f"{t}.json"), "w", encoding="utf-8") as f:
                json.dump({"model": model, "task": t, "predictions": preds.get(t, {})}, f, ensure_ascii=False, indent=1)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="submission CSV (id,prediction)")
    ap.add_argument("--data", required=True, help="text data folder with questions/T1–T4.json")
    ap.add_argument("--out", default=None, help="write prediction files here (omit to only check the CSV)")
    ap.add_argument("--v1", default=None, help="V1 data: Hugging Face dataset repo id or local folder")
    ap.add_argument("--name", default=None, help="model name in the prediction files (default: CSV file name)")
    ap.add_argument("--score", action="store_true", help="score the written files (needs the gold)")
    a = ap.parse_args()
    try:
        r = convert(a.csv, a.data, a.out, a.v1, a.name)
    except ValueError as e:
        print(f"ERROR: {e}")
        return 1
    for t in r["tasks"]:
        print(f"{t}: {r['answered'][t]} answered, {r['missing'][t]} missing (missing count as wrong)")
    for e in r["errors"]:
        print(f"ERROR: {e}")
    if r["errors"]:
        print(f"{len(r['errors'])} errors; nothing written. Fix the CSV and run again.")
        return 1
    if a.score and a.out:
        if a.v1:
            ev.V1_SOURCE = a.v1
        ev.score(a.data, a.out, r["tasks"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
