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
- KG precision: not yet measured for the current 100,000-row export. Disha's
  supplied 50-row audit reports 24/50 supported overall (15/15 DDInter and
  9/35 OpenFDA), but only 9 sampled triple keys occur in the current export
  (2 supported, 7 unsupported). This overlap is not a random sample and cannot
  be used as the current export's precision estimate. See
  `docs/reviews/ganavi_triple_audit_review.md`.
- Recall@5 with the FAISS/BM25 hybrid at the default `w_dense=0.6`: 1.00 on
  54 scorable tune questions and 62 scorable held-out questions. Unanswerable
  questions have no gold chunks and are excluded.
- KG coverage: 25/26 (96.2%) tune and 32/35 (91.4%) held-out rows where the entity
  detector finds at least two drugs. These denominators include unanswerable
  questions and measure whether `kg_lookup` returns any edge, not whether the
  gold interaction is present; interpret as diagnostic coverage only.
- The retriever now blends FAISS dense similarity and BM25 scores. A tune-only
  sweep returned Recall@5 = 1.00 at every tested dense weight
  (0.0, 0.2, 0.4, 0.6, 0.8, 1.0; 54 questions each). The configured default remains
  `w_dense=0.6`; held-out Recall@5 at that setting is also 1.00 (62 scorable
  questions).

## Current merge status

- Disha's 286,233-chunk corpus and FAISS index are present and their index/ID
  parity check passes.
- The evaluation file contains 130 validated questions: 60 tune and 70 held-out,
  with 116 answerable/tricky rows and 14 unanswerable rows. All 116 answerable/
  tricky evidence IDs map to canonical `dd_*` passages and were checked against
  their drug pairs and severity labels. The tune and held-out sets have 54 and
  62 scorable questions, respectively, and their drug pairs do not overlap.
- Sudarshan's latest 50-row addition was source-reviewed. Two unanswerable rows
  (q088 and q096) repeat earlier held-out question wording (q070 and q080); these
  have no gold chunks and do not affect Recall@5 but can duplicate coverage counts.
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
