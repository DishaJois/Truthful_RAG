# Response to the reviewer: DCAR-RAG (revision v9)

We thank the reviewer for a careful and fair report. We agree with the main criticisms. This revision makes changes that need no new experiments: it reframes the paper honestly, adds statistics, and fixes inconsistencies. It does not yet include the new experiments the reviewer asked for, which are listed under "Still open" below.

Statistics were computed from the per-question logs (`results/runs/final_ablation/*.jsonl`) with `src/evaluation/review_stats.py`.

## Major concerns

**M1. The evaluation is circular and the main result is negative.**
*Agreed.*
- We now say in the abstract, results, Table VI footnote and discussion that faithfulness for D and E holds by construction.
- The paper is reframed around the trade-off. The abstract now ends: "strict claim filtering thus trades accuracy for verifiable output; an independent judge and a harder benchmark are needed to show a net safety gain."
- We added exact McNemar tests on the 62 scorable questions:

| Comparison | Discordant questions | Exact p |
|---|---|---|
| A vs D | 21 / 0 | ≈ 1×10⁻⁶ |
| A vs C | 6 / 0 | 0.03 |
| A vs B | 2 / 0 | 0.5 |
| D vs E | — | 1 |
| D vs D-NLI | — | 1 |

*Still open:* an independent judge of delivered claims (see below).

**M2. The benchmark is saturated.**
*Agreed.*
- The discussion now says the benchmark cannot test retrieval, the KG check, conflict handling or abstention.
- It also says declining the unanswerable questions is trivial, because those drugs are absent from retrieval.

*Still open:* a harder benchmark with text–KG disagreements, plausible pairs with no evidence, multi-drug questions and openFDA-grounded questions.

**M3. Contributions are not isolated.**
- On the held-out set, the KG stance check flagged **no** claim and the conflict detector fired **once**. We now report this, and the paper states that this benchmark does not exercise them. A with/without ablation of the KG check would therefore show no difference here.
- "Repair" is gone from the title, contributions, objectives and section headings. Section IV-G is now "Strict Retention", and the paper describes filtering.
- The new title is *DCAR-RAG: Dual-Source Claim Adjudication with Risk-Gated Filtering for Drug-Interaction Question Answering*. "Dual" now means the two sources, text and KG.
- The discussion states that, as built, the nine states serve explanation more than action.
- The introduction no longer promises to report disagreeing sources.

**M4. Verifier evaluation.**
- The four-claim gain (34 vs 30 of 40) is now reported as not significant. Exact McNemar p ≥ 0.125 for any split of discordant claims, because the hybrid differs from the LLM-only verifier only on overridden claims.
- We state that only τ and the NLI threshold were cross-validated, not the combination rule.
- We state that the drug restriction on NLI premises was prompted by one held-out question, so that choice is not blind.
- The full confusion matrix and per-class F1 are in `results/verifier_cv_2026.txt`; they did not fit in six pages.

*Still open:* the annotation protocol and inter-annotator agreement. The authors must supply who labelled the 40 claims and how.

**M5. Safety analysis is one-sided.**
*Agreed.*
- The problem statement now says that a withheld real interaction can also harm a patient.
- Results now report that 9 of D's 23 misses involve **major** interactions (4 abstentions and 5 with the severity lost), while plain RAG misses none.
- The small high-risk lexicon is now flagged where it is defined and listed as a limitation, as is the unevaluated fuzzy drug matching.

*Still open:* a larger high-risk lexicon, an evaluation of entity detection, and a pharmacist review.

**M6. Inconsistent descriptions.**
- Section IV-H now states each configuration's components. C is A (no KG) plus verification, and the 198 KG-grounded claims are B's drafts verified in D.
- Objective 5 now names the 68 held-out questions.
- The Fig. 1 caption now says the figure abbreviates the verifier and points to Section IV-E. The figure image itself is unchanged.

## Minor comments

1. **E-PG:** removed from Table VI. It is described as a post-hoc reference only.
2. **θ = 0.49:** now described as a post-hoc rounding of the tuned 0.50. The tuning precision of 0.50 is reported.
3. **Confidence scores:** now called "a heuristic, uncalibrated score". Calibration (ECE) is still open.
4. **KG audit:**
   - The note about a single annotator and the Wilson interval is kept.
   - A second annotator and Cohen's κ are still open.
   - The 32% / 28% note about earlier builds is still in the text; it can be cut if space is needed.
5. **Latency:** the "suits privacy-sensitive settings" sentence was removed, and a latency limitation was added. A per-stage breakdown is still open.
6. **Statistics:** McNemar tests were added (see M1).
7. **Multi-hop demo:** now labelled "Qualitative example".
8. **Table I:**
   - TruthfulRAG's Action column is now ✓.
   - The column key now says "by our reading".
   - Self-RAG's Claim column is still "–", because it critiques segments, not atomic claims.
9. **Related work:** we added RARR, Chain-of-Verification, selective QA and MIRAGE (refs [25]–[28]). FacTool, MedHallu and Decagon were left out for space.
10. **References:** the 2026 preprints and the venue of ref. [11] still need manual checking by the authors. The new refs [25]–[28] should also be checked against their final versions.
11. **Licensing:** the paper now states that the derived passages and KG carry DDInter's CC BY-NC-SA 4.0 licence.
12. **Typos and formatting:**
    - "goes in front of to" is fixed, and "Prof." is removed from the author block.
    - The abstract now has fewer numbers.
    - The hyphenation artifacts ("StateConditioned", "KGgrounded") are not in our source file, which uses ordinary hyphens. They come from text extraction of the reviewer's PDF.

## Still open

These items need new experiments or people:

1. **An independent judge of delivered claims (M1, the most important).** Pharmacists or team annotators label about 100 claims from A and D, blind to configuration. A stronger model could serve as an extra judge, checked against those labels.
2. **A harder benchmark (M2).** It should include text–KG disagreement pairs, plausible pairs with no evidence, multi-drug questions and openFDA-grounded questions. The evaluation then needs re-running.
3. **Component ablations on that benchmark (M3).** Run with and without the KG check, the conflict detector and risk gating.
4. **Annotation details for the 40 gold claims.** Report the protocol, a second annotator and κ (M4). A second annotator for the KG audit is also needed (minor 4).
5. **Further safety and system work.** A larger high-risk lexicon, an evaluation of entity detection, a per-stage latency breakdown, and calibration of the scores.
6. **Claim extraction that keeps drug names and severities.** This is the main cause of D's lost severities. A fix exists in the demo code but is not in Table VI.
