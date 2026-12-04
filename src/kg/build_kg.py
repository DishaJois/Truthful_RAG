import argparse
import csv
import json
import os
from pathlib import Path

SRC = "data/processed/openfda_triples_p1_9.jsonl"
OUT = "data/kg/triples.csv"
FALLBACK_SOURCES = (
    "data/processed/ganavi_clean_triples.csv",
    "data/processed/test_ganavi_clean_triples.csv",
)
CHUNK_SOURCES = (
    "data/processed/chunks.jsonl",
    "data/processed/ganavi_clean_chunks.jsonl",
    "data/processed/test_ganavi_clean_chunks.jsonl",
)


def load_chunks():
    for path in CHUNK_SOURCES:
        if not os.path.exists(path):
            continue
        chunks = {}
        with open(path, encoding="utf-8-sig") as handle:
            for line in handle:
                if line.strip():
                    chunk = json.loads(line)
                    chunks[chunk["chunk_id"]] = chunk.get("text", "")
        return chunks
    return None


def _normalize_triple(row):
    return {
        "subject": str(row.get("subject") or row.get("head") or "").lower().strip(),
        "relation": str(row.get("relation") or row.get("predicate") or "").lower().strip(),
        "object": str(row.get("object") or row.get("tail") or "").lower().strip(),
        "chunk_id": str(row.get("chunk_id") or "").strip(),
        "source": str(row.get("source") or "openFDA").strip(),
    }


def _severity_for_relation(relation):
    prefix = "interacts_with_"
    if relation.startswith(prefix):
        severity = relation[len(prefix):]
        if severity in {"major", "moderate", "minor", "unknown"}:
            return severity
    return "unspecified"


def _load_triple_file(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        first_line = next((line for line in handle if line.strip()), "")
        handle.seek(0)
        if first_line.lstrip().startswith("{"):
            return [_normalize_triple(json.loads(line)) for line in handle if line.strip()]
        return [_normalize_triple(row) for row in csv.DictReader(handle)]


def load_triples(source_path=None):
    candidates = (
        [Path(source_path)]
        if source_path
        else [Path(SRC), *(Path(p) for p in FALLBACK_SOURCES)]
    )
    for path in candidates:
        if path.exists():
            return _load_triple_file(path), str(path)
    if source_path:
        raise FileNotFoundError(f"Triple source {source_path} does not exist")
    raise FileNotFoundError(
        f"Missing {SRC} and fallback sources {', '.join(FALLBACK_SOURCES)}. "
        "Run the Ganavi OpenFDA processing pipeline first."
    )


def build_kg(source_path=None, output=OUT, additional_sources=()):
    rows, source = load_triples(source_path)
    sources = [source]
    for additional_source in additional_sources:
        path = Path(additional_source)
        if not path.exists():
            raise FileNotFoundError(f"Triple source {path} does not exist")
        rows.extend(_load_triple_file(path))
        sources.append(str(path))

    chunks = load_chunks()
    seen = set()
    cleaned = []
    for row in rows:
        key = (
            row["subject"],
            row["object"],
            row["source"].casefold(),
            row["chunk_id"],
        )
        if not row["subject"] or not row["relation"] or not row["object"] or key in seen:
            continue
        if chunks is not None and row["chunk_id"] not in chunks:
            continue
        seen.add(key)
        cleaned.append({
            **row,
            "severity": _severity_for_relation(row["relation"]),
        })

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["subject", "relation", "object", "chunk_id", "source", "severity"],
        )
        writer.writeheader()
        writer.writerows(cleaned)
    print(f"Built {output_path}: {len(cleaned)} triples from {', '.join(sources)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Ganavi's chunk-grounded OpenFDA knowledge graph.")
    parser.add_argument("--source", help="Triple input path (JSONL or CSV; content format is detected).")
    parser.add_argument(
        "--additional-source",
        action="append",
        default=[],
        help="Additional triple input to merge (repeat for multiple sources).",
    )
    parser.add_argument("--output", default=OUT, help=f"CSV output path (default: {OUT}).")
    args = parser.parse_args()
    build_kg(
        source_path=args.source,
        output=args.output,
        additional_sources=args.additional_source,
    )
