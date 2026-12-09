"""Three-stage claim verifier (paper Sec. IV-E).

(i)   MiniLM similarity gate: no evidence or best similarity < tau -> UNSUPPORTED.
(ii)  Claim-conditioned conflict detector: the top passages are split into
      two-sentence windows; only windows naming the claim's drugs (both, if two)
      are kept. A risk-raising window in one passage plus a risk-negating window
      in a different passage -> CONFLICTING_EVIDENCE.
(iii) Label stage, by backend:
      'hybrid' (default): the Llama verifier labels the claim; if Llama says
          SUPPORTED, PARTIALLY_SUPPORTED or INSUFFICIENT_EVIDENCE but the NLI
          cross-encoder gives contradiction probability >= NLI_CONTRA on any
          top passage, the claim is CONTRADICTED. (5-fold CV 35/40 = 0.875.)
      'llm': Llama verifier alone (5-fold CV 30/40 = 0.750).
      'nli': NLI cross-encoder alone (see src/verification/nli_verifier.py).
"""
import json
import re

import numpy as np
from sentence_transformers import SentenceTransformer

from src.generation.llm import chat
from src.retrieval.entities import detect_entities

_emb = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
SIM_THRESHOLD = 0.30
HIGH_RISK = ('contraindicated', 'fatal', 'overdose', 'life-threatening')
LABELS = {'SUPPORTED', 'PARTIALLY_SUPPORTED', 'CONTRADICTED', 'CONFLICTING_EVIDENCE', 'INSUFFICIENT_EVIDENCE'}
BASE_CONF = {
    'SUPPORTED': 0.85,
    'CONTRADICTED': 0.85,
    'CONFLICTING_EVIDENCE': 0.75,
    'PARTIALLY_SUPPORTED': 0.70,
    'INSUFFICIENT_EVIDENCE': 0.60,
}
GATE_CONF = 0.90
NLI_CONTRA = 0.80          # selected in every CV training fold
OVERRIDABLE = ('SUPPORTED', 'PARTIALLY_SUPPORTED', 'INSUFFICIENT_EVIDENCE')
DEFAULT_BACKEND = 'hybrid'

_RISK_POS = ('increase', 'risk', 'severe', 'avoid', 'contraindicated', 'hypertension', 'hypoglycemia', 'bleeding', 'toxicity')
_RISK_NEG = ('no clinically significant', 'well tolerated', 'no effect', 'no adverse', 'unaffected', 'safe')
_SENT_RE = re.compile(r'(?<=[.!?])\s+')
_KG_PREFIX_RE = re.compile(r'^KG fact:[^.]*\.\s*')


def risk_level(claim):
    c = claim.lower()
    return 'high' if any(k in c for k in HIGH_RISK) else 'low'


def _similarities(claim, evidence):
    vecs = _emb.encode([claim] + [e['text'] for e in evidence], normalize_embeddings=True, batch_size=32)
    return (vecs[1:] @ vecs[0]).tolist()


# ---------------------------------------------------------------- conflict detector
def _has_term(text, term):
    return re.search(r'\b' + re.escape(term), text) is not None


def _window_polarity(window):
    """+1 risk-raising, -1 risk-negating, 0 neither. A negating cue wins, so
    'no clinically significant increase in risk' counts as negating."""
    w = window.lower()
    if any(_has_term(w, t) for t in _RISK_NEG):
        return -1
    if any(_has_term(w, t) for t in _RISK_POS):
        return 1
    return 0


def _windows(text):
    text = _KG_PREFIX_RE.sub('', text or '')
    sents = [s.strip() for s in _SENT_RE.split(text) if s.strip()]
    if len(sents) <= 1:
        return sents
    return [sents[i] + ' ' + sents[i + 1] for i in range(len(sents) - 1)]


def claim_drugs(claim):
    return [d for d in detect_entities(claim) if d]


def _names_drugs(window, drugs):
    w = window.lower()
    hits = sum(1 for d in drugs if re.search(r'\b' + re.escape(d.lower()) + r'\b', w))
    return hits >= min(2, len(drugs))


def passages_conflict(claim, top, drugs=None):
    """Claim-conditioned conflict check over the top passages."""
    if len(top) < 2:
        return False
    drugs = claim_drugs(claim) if drugs is None else drugs
    if not drugs:
        return False
    pos, neg = set(), set()
    for i, e in enumerate(top):
        for win in _windows(e['text']):
            if not _names_drugs(win, drugs):
                continue
            p = _window_polarity(win)
            if p > 0:
                pos.add(i)
            elif p < 0:
                neg.add(i)
    return any(i != j for i in pos for j in neg)


# ---------------------------------------------------------------- LLM label stage
def _prompt(claim, top):
    ev = '\n\n'.join(f"[{e['chunk_id']}] {e['text'][:1200]}" for e in top)
    return (
        "You verify claims about drug interactions against evidence. Choose exactly one label:\n"
        "- SUPPORTED: the evidence directly states or confirms the claim\n"
        "- PARTIALLY_SUPPORTED: the evidence confirms part of the claim, but the claim adds an extra unverified part\n"
        "- CONTRADICTED: the evidence states the opposite of the claim\n"
        "- CONFLICTING_EVIDENCE: different evidence passages disagree with each other\n"
        "- INSUFFICIENT_EVIDENCE: the evidence is related but does not settle the claim\n\n"
        f"Evidence:\n{ev}\n\n"
        f"Claim: {claim}\n\n"
        'Reply with JSON only: {"label": "SUPPORTED", "reason": "one short sentence"}'
    )


def _parse(raw):
    raw_str = raw.strip()
    start, end = raw_str.find('{'), raw_str.rfind('}')
    if start != -1 and end > start:
        try:
            d = json.loads(raw_str[start:end + 1])
            label = str(d.get('label', '')).strip().upper().replace(' ', '_')
            if label in LABELS:
                return label, str(d.get('reason', ''))
        except Exception:
            pass
    up = raw_str.upper()
    for label in ('CONFLICTING_EVIDENCE', 'PARTIALLY_SUPPORTED', 'CONTRADICTED', 'INSUFFICIENT_EVIDENCE', 'SUPPORTED'):
        if label in up:
            return label, 'parsed from free text'
    return None, ''


def llm_label(claim, top):
    prompt = _prompt(claim, top)
    label, reason = None, ''
    for _ in range(2):
        label, reason = _parse(chat(prompt))
        if label:
            break
        prompt += '\nReply with JSON only: {"label": "SUPPORTED", "reason": "one short sentence"}'
    if not label:
        label, reason = 'INSUFFICIENT_EVIDENCE', 'unparseable verifier output'
    return label, reason


_ALIAS_OF = None


def _alias_names(drug):
    """The drug plus every alias that maps to it (e.g. albuterol -> salbutamol)."""
    global _ALIAS_OF
    if _ALIAS_OF is None:
        from src.retrieval.entities import ALIASES
        _ALIAS_OF = {}
        for alias, generic in ALIASES.items():
            for g in (generic if isinstance(generic, list) else [generic]):
                _ALIAS_OF.setdefault(str(g).lower(), set()).add(str(alias).lower())
    d = drug.lower()
    return {d} | _ALIAS_OF.get(d, set())


def _names(text, drug):
    t = text.lower()
    return any(re.search(r'\b' + re.escape(n) + r'\b', t) for n in _alias_names(drug))


def override_premises(claim, top, context_drugs=None):
    """Passages allowed to override the LLM must be about the drugs in question:
    the queried pair when the question's drugs are known (both, if two), otherwise
    the claim's own drugs (two of them, or the only one). Aliases count. A passage
    about another drug pair cannot veto a claim, mirroring the claim-conditioned
    conflict detector."""
    drugs = [d for d in (context_drugs or []) if d] or claim_drugs(claim)
    if not drugs:
        return []
    need = min(2, len(drugs))
    out = []
    for e in top:
        text = _KG_PREFIX_RE.sub('', e['text'])
        if sum(_names(text, d) for d in drugs) >= need:
            out.append(e)
    return out


def hybrid_label(claim, top, nli_contra=NLI_CONTRA, context_drugs=None):
    from src.verification.nli_verifier import nli_probs
    label, reason = llm_label(claim, top)
    if label in OVERRIDABLE:
        prem = override_premises(claim, top, context_drugs)
        if prem:
            probs = nli_probs(claim, prem)
            i = max(range(len(probs)), key=lambda k: probs[k]['contradiction'])
            if probs[i]['contradiction'] >= nli_contra:
                return 'CONTRADICTED', (f"NLI contradiction p={probs[i]['contradiction']:.2f} on "
                                        f"{prem[i]['chunk_id']} overrides LLM {label}")
    return label, reason


def label_stage(claim, top, backend=DEFAULT_BACKEND, context_drugs=None):
    if backend == 'nli':
        from src.verification.nli_verifier import nli_label
        return nli_label(claim, top)
    if backend == 'hybrid':
        return hybrid_label(claim, top, context_drugs=context_drugs)
    return llm_label(claim, top)


# ---------------------------------------------------------------- cascade
def _result(claim, state, conf, ids, reason, risk):
    return {
        'claim': claim,
        'state': state,
        'confidence': conf,
        'evidence_ids': ids,
        'reason': reason,
        'risk_level': risk,
    }


def _conf(label, best, tau):
    return round(min(1.0, BASE_CONF.get(label, 0.6) + 0.15 * (best - tau)), 2)


def verify_claim(claim, evidence, top_n=3, tau=None, backend=DEFAULT_BACKEND, use_conflict=True,
                 context_drugs=None):
    tau = SIM_THRESHOLD if tau is None else tau
    risk = risk_level(claim)
    if not evidence:
        return _result(claim, 'UNSUPPORTED', 0.95, [], 'no evidence retrieved', risk)

    sims = _similarities(claim, evidence)
    order = list(np.argsort(sims)[::-1][:top_n])
    best = float(sims[order[0]])

    if best < tau:
        return _result(claim, 'UNSUPPORTED', GATE_CONF, [], f'max similarity {round(best, 2)} is below threshold', risk)

    top = [evidence[i] for i in order]
    ids = [e['chunk_id'] for e in top]

    if use_conflict and passages_conflict(claim, top):
        return _result(claim, 'CONFLICTING_EVIDENCE', _conf('CONFLICTING_EVIDENCE', best, tau),
                       ids, 'evidence passages naming the claim drugs disagree on interaction risk', risk)

    label, reason = label_stage(claim, top, backend, context_drugs)
    return _result(claim, label, _conf(label, best, tau), ids, reason, risk)


def claim_features(claim, evidence, top_n=3, backends=('llm',), context_drugs=None):
    """Per-claim quantities that let callers re-apply the cascade at any tau
    (and, for 'hybrid', any NLI threshold) without re-querying the models."""
    if not evidence:
        return {'best_sim': None, 'conflict': False, 'labels': {}, 'nli_max_contra': 0.0}
    sims = _similarities(claim, evidence)
    order = list(np.argsort(sims)[::-1][:top_n])
    top = [evidence[i] for i in order]
    feat = {'best_sim': float(sims[order[0]]), 'conflict': passages_conflict(claim, top), 'labels': {}}
    need = set(backends)
    if 'hybrid' in need:
        need |= {'llm'}
    for b in sorted(need - {'hybrid'}):
        feat['labels'][b] = label_stage(claim, top, b)[0]
    if 'hybrid' in backends:
        from src.verification.nli_verifier import nli_probs
        prem = override_premises(claim, top, context_drugs)
        feat['nli_max_contra'] = max((p['contradiction'] for p in nli_probs(claim, prem)), default=0.0)
    return feat


def cascade_from_features(feat, tau, backend=DEFAULT_BACKEND, use_conflict=True, nli_contra=NLI_CONTRA):
    if feat['best_sim'] is None or feat['best_sim'] < tau:
        return 'UNSUPPORTED'
    if use_conflict and feat['conflict']:
        return 'CONFLICTING_EVIDENCE'
    if backend == 'hybrid':
        label = feat['labels']['llm']
        if label in OVERRIDABLE and feat['nli_max_contra'] >= nli_contra:
            return 'CONTRADICTED'
        return label
    return feat['labels'][backend]
