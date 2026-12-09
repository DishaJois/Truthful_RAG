"""Stance- and severity-gated KG channel (paper Sec. IV-F).

Only Supported / Partially_Supported claims are checked, and only against KG
edges whose two endpoints are both named in the claim. The KG can
  * flag a disagreement -> CONFLICTING_EVIDENCE, when the claim
      - denies an interaction that DDInter records as major or moderate, or
      - names a severity that differs from the DDInter severity, or
      - runs opposite to a directional relation;
  * raise confidence by KG_BOOST, when it agrees and the edge's passage was retrieved.
It never makes a claim CONTRADICTED, and a missing edge changes nothing, so
gaps in the graph cannot create false contradictions.
"""
import re

KEEP = ('SUPPORTED', 'PARTIALLY_SUPPORTED')
KG_BOOST = 0.15
POS = ('increas', 'enhanc', 'potentiat', 'elevat', 'rais', 'higher', 'greater')
NEG = ('decreas', 'reduc', 'lower', 'diminish', 'weaken')
SEVERITIES = ('major', 'moderate', 'minor')
STRONG = ('major', 'moderate')
_DENIAL = re.compile(
    r"\b(no|not any|without)\s+(known\s+|clinically\s+(significant|relevant)\s+|significant\s+|documented\s+)?"
    r"(drug[- ])?interactions?\b"
    r"|\b(does|do|did)\s+not\s+interact\b"
    r"|\bdoesn't\s+interact\b"
    r"|\b(can|may)\s+be\s+(safely\s+)?(co-?administered|combined|taken|used)\b(?!.*\b(caution|monitor))"
    r"|\bsafe(ly)?\s+(to\s+)?(take|use|combine|co-?administer)\b"
    r"|\bis\s+safe\s+with\b"
)


def polarity(text):
    t = text.lower()
    p = sum(w in t for w in POS)
    n = sum(w in t for w in NEG)
    return (p > n) - (p < n)


def _named(name, text):
    return re.search(r'(?<![a-z0-9])' + re.escape(name) + r'(?![a-z0-9])', text) is not None


def claim_edges(claim, kg_edges):
    c = claim.lower()
    return [e for e in kg_edges or [] if _named(e['subject'], c) and _named(e['object'], c)]


def claim_denies(claim):
    return _DENIAL.search(claim.lower()) is not None


def claim_severity(claim):
    found = {s for s in SEVERITIES if re.search(r'\b' + s + r'\b', claim.lower())}
    return found.pop() if len(found) == 1 else None


def _edge_severity(e):
    sev = str(e.get('severity') or '').lower()
    if sev in SEVERITIES:
        return sev
    rel = str(e.get('relation') or '').lower()
    for s in SEVERITIES:
        if rel.endswith('_' + s):
            return s
    return None


def kg_stance(claim, edges):
    """Return ('disagree', edge, why), ('agree', [edges], '') or (None, None, '')."""
    if not edges:
        return None, None, ''
    graded = [(e, _edge_severity(e)) for e in edges]
    if claim_denies(claim):
        for e, sev in graded:
            if sev in STRONG:
                return 'disagree', e, f'claim denies an interaction DDInter grades {sev}'
        return None, None, ''
    c_sev = claim_severity(claim)
    known = [(e, sev) for e, sev in graded if sev]
    if c_sev and known and c_sev not in {sev for _, sev in known}:
        e, sev = known[0]
        return 'disagree', e, f'claim says {c_sev}, DDInter records {sev}'
    c_pol = polarity(claim)
    directional = [(e, polarity(e['relation'].replace('_', ' '))) for e in edges]
    votes = sum(p for _, p in directional)
    kg_pol = (votes > 0) - (votes < 0)
    if c_pol and kg_pol and c_pol != kg_pol:
        e = next(e for e, p in directional if p == kg_pol)
        return 'disagree', e, 'claim direction is opposite to the KG relation'
    agreeing = [e for e, sev in graded if not c_sev or sev == c_sev]
    return ('agree', agreeing, '') if agreeing else (None, None, '')


def apply_channels(s, kg_edges, retrieved_ids, boost=KG_BOOST):
    if s['state'] not in KEEP or not kg_edges:
        return s
    edges = claim_edges(s.get('claim', ''), kg_edges)
    stance, payload, why = kg_stance(s.get('claim', ''), edges)
    if stance is None:
        return s
    s = dict(s)
    if stance == 'disagree':
        e = payload
        s['state'] = 'CONFLICTING_EVIDENCE'
        s['reason'] = f"text-KG disagreement ({why}): {e['subject']} {e['relation']} {e['object']}"
        s['channel'] = 'disagree'
    elif any(e['chunk_id'] in (retrieved_ids or set()) for e in payload):
        s['confidence'] = min(1.0, round(s['confidence'] + boost, 2))
        s['channel'] = 'agree'
    return s
