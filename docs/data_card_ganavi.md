# Ganavi Data Card: Knowledge Graph

## Scope

The knowledge graph is built from drug-interaction triples for the TruthfulRAG prototype.
The canonical chunk and triple files are stored in `data/processed/`; the filtered graph
input is `data/kg/triples.csv`.

## Current build artifact

The canonical OpenFDA triple source supplied by Disha is available locally at
`D:\disk C\truthful_rag_kg_triples\openfda_triples_p1_9.jsonl`. Its contents are
CSV (header: `subject,relation,object,chunk_id,source`) despite the `.jsonl` suffix.
It contains 461,655 rows across 119,141 chunk IDs. Each of those IDs resolves to
`data/processed/chunks.jsonl`; no ID remapping was needed. Disha's second copy is
byte-identical.

The current Ganavi KG was rebuilt from this OpenFDA source. The build produced
337,313 deduplicated triples after chunk and held-out filtering; `kg_filter` retained
100,000 `interacts_with` rows due to its configured cap. All 100,000 retained rows
resolve to the canonical chunk corpus.

The separate Disha `triples_dd.csv` contains 160,235 DDInter rows whose chunk IDs
also resolve to the canonical corpus. It uses severity-coded relations
(`interacts_with_major`, `interacts_with_moderate`, `interacts_with_minor`, and
`interacts_with_unknown`), which are not in Ganavi's current KG relation allowlist;
it was therefore not merged into this OpenFDA graph.

Rebuild commands (using Disha's local source path):

```powershell
python -m src.kg.build_kg --source "D:\disk C\truthful_rag_kg_triples\openfda_triples_p1_9.jsonl"
python -m src.kg.kg_filter
```

## Processing

1. Load triples and normalize entity and relation text.
2. Deduplicate `(subject, relation, object, chunk_id)` rows.
3. Remove rows whose chunk ID is absent from the available chunk corpus.
4. Apply the relation allowlist and remove low-quality dictionary terms.
5. Retain at most 100,000 rows for GitHub and memory constraints.

The committed KG export contains 100,000 rows due to the configured cap after stricter
quality filtering. It was
generated after excluding held-out entities and passages; a source triple can only be
included if its chunk ID resolves to a processed passage.

## Measurements

- Triple counts: record the command output in `docs/weekly_log.md`.
- KG precision: not yet measured for the canonical rebuild. The previous 32% result
  (16/50) audited the older Ganavi fallback artifact and must not be attributed to
  this rebuilt graph.
- Recall@5: not yet measurable because the final merged 80-question file is not
  present. Disha's retriever is present; this is not an inferred number.
- KG coverage: not yet measurable in this branch because the final merged
  80-question file is not present; this is not an inferred number.

## Current merge status

- Disha's 286,233-chunk corpus and FAISS index are present and their index/ID
  parity check passes.
- The canonical question file currently contains only the two placeholder rows
  in `data/eval/questions.jsonl`.
- Sudarshan's `q_sudarshan.jsonl` and the merged 80-question file are still
  required before Recall@5, tuning Recall@5, and held-out Recall@5 can be measured.
- The rebuilt Ganavi KG uses canonical `None_*` IDs and has no dangling chunk
  references against the canonical chunk file.

## Aliases

`docs/heldout_drugs.txt`, `docs/heldout_drug_aliases.txt`, and
`data/processed/aliases.json` contain the finalized 20-entity set supplied by Sudarshan.
Both canonical generic names and aliases are filtered using whole-phrase matching, so
multi-word names and punctuation variants (for example `Toprol-XL`) are detected.
