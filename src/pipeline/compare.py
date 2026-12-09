"""Answer one question with every configuration, sharing work between them.

All configurations share one retrieval. A and C share the draft written without
KG evidence; B, D, E, D-NLI and E-NLI share the draft written with it and its
extracted claims. E and E-NLI apply strict retention to D's and D-NLI's verdicts
(no extra model calls). Every step calls the same functions as
src.pipeline.pipeline.run_pipeline, so each result matches what that config
would produce on its own.

compare_question() is a generator: it yields one result dict per configuration
as soon as that configuration is ready, so a UI can show results progressively.
"""
import time

from src.adjudication.adjudicator import ABSTAIN_MSG, THETA, adjudicate
from src.generation.generate import generate
from src.kg.graph import kg_lookup
from src.pipeline.pipeline import _cite_repaired_claims, _pair_grounded, merge_kg
from src.repair.repair import must_abstain, repair_all
from src.retrieval.entities import detect_entities
from src.retrieval.retriever import retrieve
from src.verification.claims import extract_claims
from src.verification.verifier import verify_claim

ALL_CONFIGS = ('A', 'B', 'C', 'D', 'E', 'D-NLI', 'E-NLI', 'E-PG')
INFO = {
    'A': ('Baseline RAG', 'Retrieve, then generate. No KG, no verification.'),
    'B': ('RAG + knowledge graph', 'A plus one-hop KG facts in the evidence.'),
    'C': ('Verify (label only)', 'A, then every claim is verified and labelled; nothing is removed.'),
    'D': ('Verify + filter', 'B, then keep Supported / Partially supported claims; abstain when too many fail.'),
    'E': ('Strict retention', 'D, but keep only Supported claims.'),
    'D-NLI': ('Verify + filter (NLI only)', 'D with the NLI cross-encoder alone as verifier.'),
    'E-NLI': ('Strict retention (NLI only)', 'E with the NLI cross-encoder alone as verifier.'),
    'E-PG': ('Pair-grounded', 'Templated answer from an exact drug-pair DDInter record, else abstain.'),
}
# Component ablations of D (compare_question(..., ablations=True)); not shown in the app.
ABLATIONS = ('D-noKG', 'D-noRisk', 'D-noCD', 'D+CR')
INFO.update({
    'D-noKG': ('D without KG check', 'D with the stance- and severity-gated KG check switched off.'),
    'D-noRisk': ('D without risk gating', 'D without relabelling uncertain high-risk claims UNSAFE_TO_ANSWER.'),
    'D-noCD': ('D without conflict detector', 'D with verifier stage (ii) switched off.'),
    'D+CR': ('D reporting conflicts', 'D, but CONFLICTING_EVIDENCE claims are delivered as a sources-disagree note.'),
})
DETECTOR_REASON = 'evidence passages naming the claim drugs disagree on interaction risk'


def _result(config, answer, abstained, evidence, claims, repairs, latency, generated=''):
    return {'config': config, 'name': INFO[config][0], 'description': INFO[config][1],
            'answer': answer, 'abstained': abstained, 'evidence': evidence, 'claims': claims,
            'repairs': repairs, 'generated_answer': generated, 'latency_s': round(latency, 1)}


def _strict(states, evidence):
    """Config E's post-adjudication step (same functions as run_pipeline)."""
    if must_abstain(states):
        return ABSTAIN_MSG + ' Reason: high-risk contradicted or unsafe claim.', True, []
    text, repairs = repair_all(states, evidence)
    if text.strip():
        return _cite_repaired_claims(text, states, repairs, evidence), False, repairs
    return ABSTAIN_MSG, True, repairs


def compare_question(question, configs=ALL_CONFIGS, w_dense=0.6, top_k=5, max_kg_edges=5, theta=THETA,
                     ablations=False):
    configs = [c for c in ALL_CONFIGS if c in configs]
    if ablations and 'D' not in configs:
        configs.append('D')
    t0 = time.perf_counter()
    evidence0 = retrieve(question, k=top_k, w_dense=w_dense)
    t_ret = time.perf_counter() - t0

    if 'E-PG' in configs:
        t = time.perf_counter()
        r = _pair_grounded(question, [dict(e) for e in evidence0], w_dense, t)
        yield _result('E-PG', r['answer'], r['abstained'], r['evidence'], r['claims'], r['repairs'],
                      t_ret + time.perf_counter() - t, r['generated_answer'])

    entities = detect_entities(question)

    # --- branch without KG: A and C ------------------------------------------
    if {'A', 'C'} & set(configs):
        t = time.perf_counter()
        ev_a = [dict(e) for e in evidence0]
        draft_a = generate(question, ev_a)
        t_gen_a = time.perf_counter() - t
        if 'A' in configs:
            yield _result('A', draft_a, False, ev_a, [], [], t_ret + t_gen_a, draft_a)
        if 'C' in configs:
            t = time.perf_counter()
            ver = [verify_claim(c, ev_a, backend='hybrid', context_drugs=entities) for c in extract_claims(draft_a)]
            res = adjudicate(ver, question=question, entities=entities, answer=draft_a, kg_edges=[],
                             retrieved_ids={e['chunk_id'] for e in ev_a}, filter_claims=False,
                             use_abstention=False, threshold=theta)
            yield _result('C', res['final_answer'], res['abstain'], ev_a, res['claim_states'], [],
                          t_ret + t_gen_a + time.perf_counter() - t, draft_a)

    # --- branch with KG: B, D, E, D-NLI, E-NLI ---------------------------------
    kg_cfgs = {'B', 'D', 'E', 'D-NLI', 'E-NLI'} & set(configs)
    if not kg_cfgs:
        return
    t = time.perf_counter()
    kg_edges = kg_lookup(entities, max_edges=max_kg_edges)
    ev_b = merge_kg([dict(e) for e in evidence0], kg_edges, max_total=top_k)
    draft_b = generate(question, ev_b)
    t_gen_b = time.perf_counter() - t
    if 'B' in configs:
        yield _result('B', draft_b, False, ev_b, [], [], t_ret + t_gen_b, draft_b)
    if not ({'D', 'E', 'D-NLI', 'E-NLI'} & kg_cfgs):
        return
    t = time.perf_counter()
    claims_b = extract_claims(draft_b)
    t_ext = time.perf_counter() - t
    retrieved = {e['chunk_id'] for e in ev_b}
    for backend, d_cfg, e_cfg in (('hybrid', 'D', 'E'), ('nli', 'D-NLI', 'E-NLI')):
        if not ({d_cfg, e_cfg} & kg_cfgs):
            continue
        t = time.perf_counter()
        ver = [verify_claim(c, ev_b, backend=backend, context_drugs=entities) for c in claims_b]
        res = adjudicate(ver, question=question, entities=entities, answer=draft_b, kg_edges=kg_edges,
                         retrieved_ids=retrieved, filter_claims=True, use_abstention=True, threshold=theta)
        lat = t_ret + t_gen_b + t_ext + time.perf_counter() - t
        if d_cfg in configs:
            yield _result(d_cfg, res['final_answer'], res['abstain'], ev_b, res['claim_states'], [], lat, draft_b)
        if ablations and backend == 'hybrid':
            common = dict(question=question, entities=entities, answer=draft_b, kg_edges=kg_edges,
                          retrieved_ids=retrieved, filter_claims=True, use_abstention=True, threshold=theta)
            for name, kw in (('D-noKG', {'use_kg_check': False}), ('D-noRisk', {'use_risk_gate': False}),
                             ('D+CR', {'report_conflicts': True})):
                r2 = adjudicate([dict(v) for v in ver], **common, **kw)
                yield _result(name, r2['final_answer'], r2['abstain'], ev_b, r2['claim_states'], [], lat, draft_b)
            t2 = time.perf_counter()
            ver_nocd = [verify_claim(v['claim'], ev_b, backend='hybrid', context_drugs=entities, use_conflict=False)
                        if v.get('reason') == DETECTOR_REASON else dict(v) for v in ver]
            r2 = adjudicate(ver_nocd, **common)
            yield _result('D-noCD', r2['final_answer'], r2['abstain'], ev_b, r2['claim_states'], [],
                          lat + time.perf_counter() - t2, draft_b)
        if e_cfg in configs:
            states = res['claim_states']
            if res['abstain'] or not states:
                answer, abstained, repairs = res['final_answer'], res['abstain'], []
            else:
                answer, abstained, repairs = _strict(states, ev_b)
            yield _result(e_cfg, answer, abstained, ev_b, states, repairs, lat, draft_b)
