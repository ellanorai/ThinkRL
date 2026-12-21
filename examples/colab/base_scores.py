"""Store only evaluation settings and scores. Each run trains a fresh policy."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def evaluation_key(report):
    return {
        "version": 1,
        "model": report["model"],
        "model_revision": report["model_revision"],
        "dataset": report["dataset"],
        "data_revision": report["data_revision"],
        "rows": report["rows"]["test"],
        "prompt_sha256": report["prompt_sha256"],
        "protocol": report["protocol"],
        "dtype": "float16",
        "scoring": report["scoring"],
        "eval_batch_size": report["eval_batch_size"],
        "transformers": report["versions"]["transformers"],
        "lm_eval": report["versions"]["lm_eval"],
    }


def score_path(folder, key):
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    return folder / (digest + ".json")


def make_record(report):
    return {
        "key": evaluation_key(report),
        "base": report["base"],
        "gpu": report["gpu"],
        "torch": report["versions"]["torch"],
    }


def valid(record, key):
    try:
        base = record["base"]
        hits = base["correct_rows"]
        return (
            record["key"] == key
            and bool(record["gpu"])
            and bool(record["torch"])
            and base["total"] == len(key["rows"]) > 0
            and set(hits) <= set(key["rows"])
            and len(set(hits)) == len(hits) == base["correct"]
            and base["accuracy"] == len(hits) / base["total"]
            and 0 <= base["format_rate"] <= 1
            and base["avg_chars"] >= 0
            and base["eval_seconds"] >= 0
        )
    except (TypeError, KeyError, ValueError):
        return False


def save_record(folder, report):
    record = make_record(report)
    if not valid(record, record["key"]):
        raise ValueError("Invalid base evaluation")
    folder.mkdir(parents=True, exist_ok=True)
    target = score_path(folder, record["key"])
    with NamedTemporaryFile(mode="w", encoding="utf8", dir=folder, delete=False) as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    Path(f.name).replace(target)


def resolve_base(report, evaluate, session, bundled, mode):
    """Prefer a fresh runtime result over a bundled cross-device baseline."""
    key = evaluation_key(report)
    if not key["model_revision"]:
        mode = "fresh"
    if mode != "fresh":
        for source, folder in (("session", session), ("bundled", bundled)):
            if source == "bundled" and mode != "auto":
                continue
            try:
                record = json.loads(score_path(folder, key).read_text(encoding="utf8"))
            except (OSError, ValueError):
                continue
            if valid(record, key):
                print(f"Reusing {source} base score from {record['gpu']} (torch {record['torch']})", flush=True)
                report["base_source"] = dict(source=source, gpu=record["gpu"], torch=record["torch"])
                report["base"] = record["base"]
                return
    report["base_source"] = dict(source="fresh", gpu=report["gpu"], torch=report["versions"]["torch"])
    report["base"] = evaluate()
    if key["model_revision"]:
        save_record(session, report)
