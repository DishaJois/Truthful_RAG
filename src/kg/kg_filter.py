import csv
import json
from collections import Counter
from pathlib import Path

from src.kg.build_kg import CHUNK_SOURCES, _severity_for_relation

BAD_TERMS = {
    "serum", "lead", "metabolism", "health", "diarrhea", "headache",
    "water", "treat", "prevention", "thyroid", "alcohol", "sodium",
    "calcium", "potassium", "norepinephrine", "serotonin", "anxiety",
    "advanced", "allergy", "ammonia", "urea", "circulation", "nicotine",
    "a-30", "arthritis",
}
ALLOWED_RELATIONS = {
    "increases_effect_of",
    "decreases_effect_of",
    "contraindicated_with",
}
DRUG_DICTIONARY = "data/processed/drugs_ganavi.json"


def _load_chunk_sections():
    for path in CHUNK_SOURCES:
        chunk_path = Path(path)
        if not chunk_path.exists():
            continue
        sections = {}
        with chunk_path.open(encoding="utf-8-sig") as handle:
            for line in handle:
                if line.strip():
                    chunk = json.loads(line)
                    sections[chunk["chunk_id"]] = str(chunk.get("doc_id", "")).rsplit(":", 1)[-1]
        return sections
    raise FileNotFoundError(
        f"Missing chunk metadata. Expected one of: {', '.join(CHUNK_SOURCES)}"
    )


def _load_drug_terms(path=None):
    if path is None:
        path = DRUG_DICTIONARY
    dictionary_path = Path(path)
    if not dictionary_path.exists():
        raise FileNotFoundError(f"OpenFDA drug dictionary {dictionary_path} does not exist")
    with dictionary_path.open(encoding="utf-8-sig") as handle:
        return {
            str(term).lower().strip()
            for term in json.load(handle)
            if str(term).strip()
        }


def _severity_for_row(row):
    severity = str(row.get("severity") or "").lower().strip()
    if severity in {"major", "moderate", "minor", "unknown", "unspecified"}:
        return severity
    return _severity_for_relation(str(row.get("relation") or "").lower().strip())


def kg_filter(source="data/kg/triples.csv", output="data/kg/triples.csv", max_rows=None):
    source_path = Path(source)
    if not source_path.exists():
        raise FileNotFoundError(f"{source_path} does not exist")

    sections = _load_chunk_sections()
    drug_terms = _load_drug_terms()
    kept = []
    counts = Counter()
    seen = set()
    with source_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            relation = str(row.get("relation") or "").lower().strip()
            subject = str(row.get("subject") or "").lower().strip()
            object_name = str(row.get("object") or "").lower().strip()
            chunk_id = str(row.get("chunk_id") or "").strip()
            source_name = str(row.get("source") or "").strip()
            is_interaction = relation.startswith("interacts_with")
            if not (is_interaction or relation in ALLOWED_RELATIONS):
                continue
            if not subject or not object_name or not chunk_id or not source_name:
                continue

            key = (subject, object_name, source_name.casefold(), chunk_id)
            if key in seen:
                continue

            if source_name.casefold() == "openfda":
                if is_interaction and sections.get(chunk_id) != "drug_interactions":
                    continue
                if subject not in drug_terms or object_name not in drug_terms:
                    continue
                if subject in BAD_TERMS or object_name in BAD_TERMS:
                    continue
                if subject == object_name or subject in object_name or object_name in subject:
                    continue
                if len(subject) < 3 or len(object_name) < 3:
                    continue

            output_row = {
                **row,
                "subject": subject,
                "relation": relation,
                "object": object_name,
                "chunk_id": chunk_id,
                "source": source_name,
                "severity": _severity_for_row(row),
            }
            kept.append(output_row)
            seen.add(key)
            counts[(source_name, relation)] += 1
            if max_rows is not None and len(kept) >= max_rows:
                break

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["subject", "relation", "object", "chunk_id", "source", "severity"]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fieldnames} for row in kept)

    print(f"Wrote {len(kept)} filtered triples to {output_path}")
    print(dict(counts))


if __name__ == "__main__":
    kg_filter()
