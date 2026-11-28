import argparse
import csv
import json
import os
from pathlib import Path

from src.data.openfda_process import build_term_trie, load_heldout, match_trie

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


def build_kg(source_path=None, output=OUT):
    rows, source = load_triples(source_path)
    chunks = load_chunks()
    heldout = load_heldout("docs/heldout_drugs.txt", "docs/heldout_drug_aliases.txt")
    heldout_trie = build_term_trie(heldout)
    seen = set()
    cleaned = []
    for row in rows:
        key = (row["subject"], row["relation"], row["object"], row["chunk_id"])
        if not all(key[:3]) or key in seen:
            continue
        if chunks is not None and row["chunk_id"] not in chunks:
            continue
        if match_trie(row["subject"], heldout_trie) or match_trie(row["object"], heldout_trie):
            continue
        if chunks is not None and match_trie(chunks[row["chunk_id"]], heldout_trie):
            continue
        seen.add(key)
        cleaned.append(row)

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["subject", "relation", "object", "chunk_id", "source"])
        writer.writeheader()
        writer.writerows(cleaned)
    print(f"Built {output_path}: {len(cleaned)} triples from {source}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Ganavi's chunk-grounded OpenFDA knowledge graph.")
    parser.add_argument("--source", help="Triple input path (JSONL or CSV; content format is detected).")
    parser.add_argument("--output", default=OUT, help=f"CSV output path (default: {OUT}).")
    args = parser.parse_args()
    build_kg(source_path=args.source, output=args.output)
