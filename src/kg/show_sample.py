import argparse
import csv
import random
from pathlib import Path

from src.kg.build_kg import load_chunks


def show_sample(
    path="data/kg/triples.csv",
    count=50,
    seed=42,
    output="data/kg/sample_to_label_unified.csv",
):
    source_path = Path(path)
    if not source_path.exists():
        raise FileNotFoundError(
            f"{source_path} does not exist. Build the unified KG first."
        )
    with source_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No triples available in {source_path}")
    if count < 1:
        raise ValueError("Sample count must be at least one")

    sample = random.Random(seed).sample(rows, k=min(count, len(rows)))
    chunks = load_chunks()
    if chunks is None:
        raise FileNotFoundError("No processed chunk corpus is available for audit evidence")

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "subject",
        "relation",
        "object",
        "chunk_id",
        "source",
        "severity",
        "evidence",
        "supported",
        "rationale",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in sample:
            chunk_id = row["chunk_id"]
            if chunk_id not in chunks:
                raise ValueError(f"Audit triple references missing chunk {chunk_id}")
            writer.writerow({
                **row,
                "severity": row.get("severity") or "unspecified",
                "evidence": chunks[chunk_id],
                "supported": "",
                "rationale": "",
            })
    print(f"Wrote {len(sample)} audit rows to {output_path} (seed={seed})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create a source-grounded KG audit sample.")
    parser.add_argument("--source", default="data/kg/triples.csv")
    parser.add_argument("--output", default="data/kg/sample_to_label_unified.csv")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    show_sample(
        path=args.source,
        output=args.output,
        count=args.count,
        seed=args.seed,
    )
