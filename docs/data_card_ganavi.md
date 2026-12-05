# Ganavi Data Card: Knowledge Graph

## Scope

The knowledge graph is built from drug-interaction triples for the TruthfulRAG prototype.
Canonical chunks and source dictionaries are stored in `data/processed/`; the unified
filtered graph export is `data/kg/triples.csv`.

## Current build artifact

The canonical OpenFDA triple source supplied by Disha is available locally at
`D:\disk C\truthful_rag_kg_triples\openfda_triples_p1_9.jsonl`. Its contents are
CSV (header: `subject,relation,object,chunk_id,source`) despite the `.jsonl` suffix.
It contains 461,655 rows across 119,141 chunk IDs. Each of those IDs resolves to
`data/processed/chunks.jsonl`; no ID remapping was needed. Disha's second copy is
byte-identical.

The unified build also includes Disha's `triples_dd.csv`, containing 160,235
DDInter rows. All 160,235 provenance keys are present in the rebuilt export, and
all their chunk IDs resolve to the canonical corpus. The final
`data/kg/triples.csv` contains 278,993 rows: 118,758 filtered OpenFDA rows and all
160,235 DDInter rows.

DDInter retains its typed predicates (`interacts_with_major`,
`interacts_with_moderate`, `interacts_with_minor`, and `interacts_with_unknown`)
and has a corresponding `severity` value. OpenFDA's generic `interacts_with`
edges use `severity=unspecified`. The explicit severity distribution is 26,914
major, 96,675 moderate, 6,833 minor, 29,813 unknown, and 118,758 unspecified.

Rebuild commands (using Disha's local source path):

```powershell
python -m src.kg.build_kg --source "D:\disk C\truthful_rag_kg_triples\openfda_triples_p1_9.jsonl" --additional-source "D:\disk C\truthful_rag_kg_triples\triples_dd.csv"
python -m src.kg.kg_filter
```

## Processing

1. Normalize both source files and discard rows with unresolved chunk IDs.
2. Deduplicate on `(subject, object, source, chunk_id)`, retaining separate
   OpenFDA and DDInter provenance.
3. Keep all DDInter rows and severity-coded relations.
4. Filter OpenFDA interaction edges to `drug_interactions` chunks and require both
   endpoints in `data/processed/drugs_ganavi.json`; there is no 100,000-row cap.
5. Add `severity` to every row. At graph load time, exclude held-out entities and
   any evidence chunk containing a held-out name or alias.

The unified CSV intentionally retains the full DDInter source, including rows
linked to held-out evaluation entities. The runtime graph applies the held-out
exclusion before exposing edges to retrieval/evaluation; 56,124 rows in the export
are excluded by that graph-time safeguard (47,914 OpenFDA and 8,210 DDInter).
All 278,993 export rows resolve to canonical chunks.

## Measurements

- Triple counts: record the command output in `docs/weekly_log.md`.
- KG precision audit: Disha's v2 result (14/50 supported, 28%) measured the
  previous 100,000-row OpenFDA-only export, not this unified rebuild. Of those
  audited rows, 20 remain after the new OpenFDA filters (12 previously supported
  and 8 unsupported); this is a development check, not an independent estimate.
  The 50-row sample at `data/kg/sample_to_label_unified.csv` was drawn with
  `random.seed(42)` and contains 23 DDInter and 27 OpenFDA rows with severity
  and source passages. After reconciling 13 OpenFDA judgments against the full
  chunk text, Disha's final result is 47/50 supported (94%): DDInter 23/23 and
  OpenFDA 24/27 (88.9%), meeting the ≥80% target. See
  `docs/reviews/ganavi_triple_audit_review.md` for the reconciliation details.
- Held-out end-to-end answer baseline (Config B; KG enabled; local `llama3.2:3b`,
  `w_dense=0.6`): evaluated all 70 held-out questions (62 answerable/tricky,
  8 unanswerable). Exact gold pair-and-severity correctness was 66/70 (94.3%);
  on answerable/tricky questions it was 58/62 (93.5%) at 58/62 coverage.
  Among non-abstained answerable responses, pair and severity accuracy were both
  100%. All 8 unanswerable questions were correctly abstained; abstention
  precision was 8/12 (66.7%), with four false abstentions on answerable/tricky
  questions. Citation IDs were valid references to retrieved evidence in 58/60
  cited answers (96.7%); the gold passage was cited in 57/62 answerable/tricky
  answers (91.9%). Gold evidence retrieval was 62/62. Mean latency was 58.78s.
  These automated scores test the gold pair/severity, abstention, and citation
  IDs; they do not establish that every extra generated claim is supported or
  clinically safe.
- Initial held-out Config E verifier/repair attempt (KG enabled; local
  `llama3.2:3b`, `w_dense=0.6`): 46/70 pair-and-severity answers correct,
  with 15 false abstentions. This version generated optional claims and applied
  verifier-based repair; review identified off-pair rewrites and dropped core
  pair/severity facts. It is retained as a historical baseline, not the final
  Config E result. See `results/heldout_answers_E_strict_summary.json`.
- Final pair-grounded Config E (KG enabled; local `llama3.2:3b`,
  `w_dense=0.6`): iterated on all 60 tune questions, then evaluated on all
  70 held-out questions. It recognizes the two queried drug names, requires an
  exact DDInter pair passage with a single stated severity, returns only that
  fact and its passage citation, and otherwise abstains. Tune results were
  60/60 correct (54/54 answerable/tricky; 6/6 unanswerable abstentions).
  Held-out results were 70/70 correct (62/62 answerable/tricky; 8/8
  unanswerable abstentions), exceeding Config B's 66/70. All 62 answerable
  answers cite the exact supporting DDInter passage; citation validity,
  answerable coverage, and gold-evidence citation recall were each 100%.
  Mean held-out latency was 8.53s. The answer is deliberately limited to
  the source-recorded pair and severity; it does not supply patient-specific
  clinical advice. This is a source-grounding/benchmark result, not a clinical
  safety validation: no qualified clinician has reviewed the answers. Full
  outputs and summaries: `results/tune_answers_E_pairgrounded_final.jsonl`,
  `results/tune_answers_E_pairgrounded_final_summary.json`,
  `results/heldout_answers_E_pairgrounded_final.jsonl`, and
  `results/heldout_answers_E_pairgrounded_final_summary.json`.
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
- The unified KG uses canonical `None_*` and `dd_*` IDs and has no dangling chunk
  references against the canonical chunk file.

## Aliases

`docs/heldout_drugs.txt`, `docs/heldout_drug_aliases.txt`, and
`data/processed/aliases.json` contain the finalized 20-entity set supplied by Sudarshan.
Both canonical generic names and aliases are filtered using whole-phrase matching, so
multi-word names and punctuation variants (for example `Toprol-XL`) are detected.
