# Review Record: Ganavi Triple Precision Audit

- **Artifact**: `data/kg/triples.csv`
- **Labeling sample**: `data/kg/sample_to_label.csv`
- **Status**: Disha's v2 audit at `D:\disk C\kg_50_triple_audit_v2.csv`
  measured the previous 100,000-row OpenFDA-only export. It does not measure the
  unified rebuild documented below. Disha confirmed a simple random sample
  without replacement using `random.seed(42)` and `random.sample(triples, 50)`.
- **Producer**: Ganavi
- **Reviewer**: Disha
- **Sample size**: 50 triples
- **Sampling method**: Seeded sample across the available built CSV

## Audit status

The 50-row sample is labeled against its source passage:

- Correct: 16 triples
- Incorrect: 34 triples
- Overall precision: 32%
- Per-relation precision: `interacts_with` = 32% (16/50)

The low precision is attributable mainly to the broad extraction fallback treating
class names, symptoms, generic nouns, and duplicate drug-name variants as interaction
entities. These rows should not be presented as direct, clinically specific edges.

## Disha's supplied 50-row audit

- Disha-reported labels: 24 supported / 50 (48.0%) and 26 unsupported / 50.
- DDInter: 15/15 supported. OpenFDA: 9/35 supported (25.7%).
- Cross-check against the current `data/kg/triples.csv` by normalized
  `(subject, relation, object, chunk_id)` found only 9 exact matches: 2 supported
  and 7 unsupported. The other 41 audited rows are not in the current export.
- Do not report 48% as precision for the current export. The 9-row overlap is
  not a fresh random sample of the exported KG; request a new seeded sample
  directly from the current `data/kg/triples.csv` for that measurement.

The unsupported OpenFDA rationales identify recurring extraction errors:
non-drug terms and symptoms used as entities, self/brand-name matches,
co-occurring drugs not supported as an interaction by the passage, and
clinical-trial comparator arms mistaken for co-administration.

## Disha's v2 audit of the previous export

- Disha-reported labels: 14 supported / 50 (28.0%) and 36 unsupported / 50.
- All 50 rows are OpenFDA triples, have distinct normalized keys, and match
  `(subject, relation, object, chunk_id)` rows in the previous 100,000-row export.
- Sampling: Python `random.sample(triples, 50)` with `random.seed(42)`, after
  reading all 100,000 exported rows in file order via `csv.DictReader`. This is
  a uniform simple random sample without replacement.
- Estimated previous-export precision: 28.0% (14/50), an unbiased point estimate
  under this sampling design. Disha reports an approximate 95% margin of error
  of ±12.4 percentage points (approximately 15.6%–40.4%); interpret this as a
  broad estimate due to the small sample.
- The rationales again identify unsupported co-occurrence, class/symptom/general
  terms, brand-name self-matches, and unrelated passage sections as error modes.

## Unified KG rebuild

The rebuilt export contains 278,993 rows: 118,758 filtered OpenFDA triples and
all 160,235 DDInter triples. The OpenFDA filter requires the `drug_interactions`
section and both endpoints in `data/processed/drugs_ganavi.json`. DDInter keeps
the four severity-coded predicates and all source provenance. Every row has an
explicit `severity` value, and deduplication uses
`(subject, object, source, chunk_id)`.

The previous v2 sample is useful only as a development diagnostic: 20 of its 50
rows remain after the new OpenFDA filter (12 supported and 8 unsupported).
Because the filter was informed by that audit, this subset is not an independent
precision estimate.

## Disha's seed-42 audit of the unified export

- Disha's initial review recorded 34/50 supported (68.0%): DDInter 23/23 and
  OpenFDA 11/27. On reconciliation against the complete cited chunk text,
  13 OpenFDA rows previously marked unsupported were correctly changed to
  supported; the sample rows and chunk IDs were retained.
- Reconciled result: 47/50 supported (94.0%), meeting the ≥80% target.
  DDInter: 23/23 supported (100%). OpenFDA: 24/27 supported (88.9%).
- Three OpenFDA rows remain unsupported: ziprasidone hydrochloride/cimetidine,
  aripiprazole/warfarin, and tasimelteon/melatonin. Their cited passages are
  incomplete, explicitly non-supportive, or mention an endogenous substance
  rather than a co-administered interacting drug.
- The initial discrepancy came from rationales that described only part of the
  chunk or a different interaction in the same chunk. The reconciled judgments
  use the full text tied to each `chunk_id`; the audit file below preserves
  those corrected rationales.

The reconciled labeled review is preserved at
`data/kg/audit_seed42_unified.csv`. The reproducible unlabeled sample remains at
`data/kg/sample_to_label_unified.csv`.

The unified CSV intentionally retains held-out-linked rows to preserve all
DDInter provenance. The retrieval graph excludes rows whose endpoints or
evidence chunks match the held-out list, preventing their use during evaluation.

## Commands

```powershell
python -m src.kg.build_kg --source "D:\disk C\truthful_rag_kg_triples\openfda_triples_p1_9.jsonl" --additional-source "D:\disk C\truthful_rag_kg_triples\triples_dd.csv"
python -m src.kg.kg_filter
python -m src.kg.show_sample
python -m src.kg.audit_precision
```

## Results

- **Correct**: 16
- **Incorrect**: 34
- **Per-relation precision**: `interacts_with` = 32%
- **Overall precision**: 32%

## Remaining work

The unified KG precision target is met on the reconciled seed-42 sample. Do not
relabel this same sample as a new independent audit; obtain a fresh sample if
OpenFDA extraction or filtering changes. End-to-end answer correctness remains
to be evaluated. The finalized held-out names and aliases are recorded in
`docs/heldout_drugs.txt` and `docs/heldout_drug_aliases.txt`.
