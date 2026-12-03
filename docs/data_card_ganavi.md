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
- Recall@5 with the FAISS/BM25 hybrid at the default `w_dense=0.6`: 1.00 on
  54 scorable tune questions and 1.00 on 18 scorable held-out questions.
  Unanswerable rows have no gold chunks and are excluded.
- KG coverage: 25/26 (96.2%) tune and 12/14 (85.7%) held-out rows where the entity
  detector finds at least two drugs. These denominators include unanswerable
  questions and measure whether `kg_lookup` returns any edge, not whether the
  gold interaction is present; interpret as diagnostic coverage only.
- The retriever now blends FAISS dense similarity and BM25 scores. A tune-only
  sweep returned Recall@5 = 1.00 at every tested dense weight
  (0.0, 0.2, 0.4, 0.6, 0.8, 1.0; 54 questions each). The configured default remains
  `w_dense=0.6`; held-out Recall@5 at that setting is 1.00 (18 scorable questions).

## Current merge status

- Disha's 286,233-chunk corpus and FAISS index are present and their index/ID
  parity check passes.
- Sudarshan's validated 80-row file is merged in `data/eval/questions.jsonl`:
  60 tune and 20 held-out, with 72 answerable/tricky rows and 8 unanswerable
  rows. All 72 evidence IDs were mapped from the supplied DDInter pair/severity
  references to canonical `dd_*` chunk IDs and checked against their passages.
  The tune and held-out splits have 54 and 18 distinct answerable/tricky pairs,
  respectively, with no pair overlap.
- Retrieval and pair-lookup diagnostics are recorded above. Recall@5 measures
  passage retrieval, not answer quality; KG coverage does not test whether an
  edge supports the expected severity.
- Gold answers now state only the source-recorded drug pair and severity; they
  no longer add management instructions that are absent from the synthetic
  DDInter evidence passage.
- The rebuilt Ganavi KG uses canonical `None_*` IDs and has no dangling chunk
  references against the canonical chunk file.

## Aliases

`docs/heldout_drugs.txt`, `docs/heldout_drug_aliases.txt`, and
`data/processed/aliases.json` contain the finalized 20-entity set supplied by Sudarshan.
Both canonical generic names and aliases are filtered using whole-phrase matching, so
multi-word names and punctuation variants (for example `Toprol-XL`) are detected.
