"""
Grounded Theory Framework - Data I/O
Handles loading corpus (JSON/JSONL/CSV) and saving results.
"""
import csv
import json
from pathlib import Path


def load_corpus(filepath: str, text_fields: list[str], id_field: str = "id") -> list[dict]:
    """Load a corpus file and return list of dicts with 'id' and 'text' keys."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {filepath}")

    ext = path.suffix.lower()
    if ext == ".jsonl":
        raw = _load_jsonl(filepath)
    elif ext == ".json":
        with open(filepath, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            raw = [raw]
    elif ext == ".csv":
        raw = _load_csv(filepath)
    else:
        raise ValueError(f"Unsupported file format: {ext} (use .json, .jsonl, or .csv)")

    if not raw:
        raise ValueError("Input file is empty")

    # Validate text_fields exist
    available = set(raw[0].keys())
    missing = [f for f in text_fields if f not in available]
    if missing:
        raise ValueError(
            f"text_fields {missing} not found. Available columns: {sorted(available)}"
        )

    # Build normalized records
    records = []
    for i, item in enumerate(raw):
        doc_id = item.get(id_field, f"doc_{i+1:05d}")
        parts = []
        for tf in text_fields:
            val = item.get(tf, "")
            if val:
                parts.append(str(val).strip())
        text = "\n\n".join(parts)
        rec = {"id": str(doc_id), "text": text, "_raw": item}
        records.append(rec)

    return records


def _load_jsonl(filepath: str) -> list[dict]:
    records = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _load_csv(filepath: str) -> list[dict]:
    records = []
    with open(filepath, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(dict(row))
    return records


def load_jsonl(filepath: str) -> list[dict]:
    """Load a JSONL file (for intermediate results)."""
    return _load_jsonl(filepath)


def save_jsonl(records: list[dict], filepath: str, append: bool = False):
    mode = "a" if append else "w"
    with open(filepath, mode, encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def append_jsonl(record: dict, filepath: str):
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_json(data, filepath: str):
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(filepath: str):
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def load_progress(filepath: str) -> dict:
    if Path(filepath).exists():
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"completed": [], "failed": []}


def save_progress(progress: dict, filepath: str):
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(progress, f, ensure_ascii=False, indent=2)
