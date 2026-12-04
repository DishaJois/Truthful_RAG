# Review Record: Ganavi Triple Precision Audit

- **Artifact**: `data/kg/triples.csv`
- **Labeling sample**: `data/kg/sample_to_label.csv`
- **Status**: The original audit below is historical. Disha later supplied a new
  50-row audit at `D:\disk C\kg_50_triple_audit.csv`; its reported aggregate is
  useful for diagnosing extraction quality, but it does not estimate precision
  of the current exported KG because only 9 of its 50 triple keys appear in
  `data/kg/triples.csv`.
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

Re-run the sampling and source-passage review against the current `data/kg/triples.csv`
before reporting precision for the canonical rebuild.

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

## Commands

```powershell
python -m src.kg.build_kg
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

The finalized held-out names and aliases are recorded in
`docs/heldout_drugs.txt` and `docs/heldout_drug_aliases.txt`.
