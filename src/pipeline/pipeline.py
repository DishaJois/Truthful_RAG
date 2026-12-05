import re
import time
from src.retrieval.retriever import retrieve, get_chunk
from src.retrieval.entities import ALIASES, detect_entities
from src.kg.graph import G, kg_lookup
from src.generation.generate import generate
from src.verification.claims import extract_claims
from src.verification.verifier import verify_claim
from src.adjudication.adjudicator import adjudicate, ABSTAIN_MSG


_WORD_RE = re.compile(r"[a-z0-9]+")
_SEVERITY_RE = re.compile(
    r"\bseverity rating of\s+(major|moderate|minor|unknown)\b",
    re.IGNORECASE,
)
_GRAPH_DRUG_NAMES = tuple(str(name).lower() for name in G.nodes)


def _tokens(text):
    return _WORD_RE.findall(str(text).lower())


def _spans(tokens, phrase):
    target = _tokens(phrase)
    if not target:
        return []
    return [
        (start, start + len(target))
        for start in range(len(tokens) - len(target) + 1)
        if tokens[start:start + len(target)] == target
    ]


def _alias_values(value):
    if isinstance(value, list):
        return [str(item).lower() for item in value]
    if isinstance(value, str):
        return [value.lower()]
    return []


def _resolve_entities(question, evidence):
    query_tokens = _tokens(question)
    matches = []
    candidates = {name: 1 for name in _GRAPH_DRUG_NAMES}
    for item in evidence:
        candidates.update({
            str(name).lower(): 2
            for name in item.get("drugs", [])
            if name
        })

    for name, priority in candidates.items():
        for start, end in _spans(query_tokens, name):
            matches.append((start, end, name, priority))

    for alias, generic in ALIASES.items():
        alias_tokens = _tokens(alias)
        if not alias_tokens:
            continue
        for start, end in _spans(query_tokens, alias):
            for name in _alias_values(generic):
                matches.append((start, end, name, 0))

    selected = []
    for match in sorted(
        matches,
        key=lambda item: (item[0], -(item[1] - item[0]), -item[3], item[2]),
    ):
        start, end, name, _ = match
        if any(start < current_end and current_start < end
               for current_start, current_end, _ in selected):
            continue
        selected.append((start, end, name))
    return list(dict.fromkeys(name for _, _, name in sorted(selected)))


def _supported_core_fact(entities, evidence):
    if len(entities) != 2:
        return None
    expected_pair = set(entities)
    matching = []
    for item in evidence:
        drugs = [str(name).lower() for name in item.get("drugs", [])]
        if (
            str(item.get("source", "")).lower() != "ddinter"
            or len(drugs) != 2
            or set(drugs) != expected_pair
        ):
            continue
        severity = _SEVERITY_RE.search(item.get("text", ""))
        if severity:
            matching.append((severity.group(1).lower(), item))
    severities = {severity for severity, _ in matching}
    if len(severities) != 1:
        return None

    severity = next(iter(severities))
    evidence_item = next(item for value, item in matching if value == severity)
    claim = (
        f"The source DDInter record reports a {severity} interaction "
        f"between {entities[0]} and {entities[1]}."
    )
    return {
        "claim": claim,
        "answer": f"{claim} [{evidence_item['chunk_id']}]",
        "evidence_id": evidence_item["chunk_id"],
    }


def merge_kg(evidence, edges, max_total=5):
    out = [dict(e) for e in evidence]
    for e in edges:
        fact = e['subject'] + ' ' + e['relation'].replace('_', ' ') + ' ' + e['object']
        hit = next((x for x in out if x['chunk_id'] == e['chunk_id']), None)
        if hit is not None:
            if not hit['text'].startswith('KG fact'):
                hit['text'] = 'KG fact: ' + fact + '. ' + hit['text']
            continue
        c = get_chunk(e['chunk_id'])
        if c and len(out) < max_total:
            out.append({
                'chunk_id': e['chunk_id'],
                'text': 'KG fact: ' + fact + '. ' + c['text'],
                'score': 1.0,
                'source': c.get('source', e.get('source', 'KG')),
                'drugs': c.get('drugs', []),
            })
    return out


def run_pipeline(question, config, w_dense=0.6):
    t0 = time.perf_counter()
    config = config.upper()
    evidence = retrieve(question, k=5, w_dense=w_dense)
    entities = (
        _resolve_entities(question, evidence)
        if config == 'E'
        else detect_entities(question)
    )
    kg_edges = []
    if config in ('B', 'D', 'E'):
        max_edges = 20 if config == 'E' else 5
        max_total = 8 if config == 'E' else 5
        kg_edges = kg_lookup(entities, max_edges=max_edges)
        evidence = merge_kg(evidence, kg_edges, max_total=max_total)
    if config == 'E':
        core_fact = _supported_core_fact(entities, evidence)
        if core_fact:
            claim_state = {
                'claim': core_fact['claim'],
                'state': 'SUPPORTED',
                'confidence': 1.0,
                'evidence_ids': [core_fact['evidence_id']],
                'reason': 'exact drug pair and severity in a DDInter passage',
                'risk_level': 'low',
            }
            repair = {
                'original': core_fact['claim'],
                'repaired': core_fact['claim'],
                'action': 'keep',
                'state': 'SUPPORTED',
            }
            return {
                'question': question,
                'config': config,
                'answer': core_fact['answer'],
                'generated_answer': core_fact['answer'],
                'abstained': False,
                'evidence': evidence,
                'claims': [claim_state],
                'repairs': [repair],
                'w_dense': w_dense,
                'latency_s': round(time.perf_counter() - t0, 2),
            }
        return {
            'question': question,
            'config': config,
            'answer': ABSTAIN_MSG + ' No exact pair-and-severity DDInter passage was found.',
            'generated_answer': '',
            'abstained': True,
            'evidence': evidence,
            'claims': [],
            'repairs': [],
            'w_dense': w_dense,
            'latency_s': round(time.perf_counter() - t0, 2),
        }
    answer = generate(question, evidence)
    claims, repairs, final, abstained = [], [], answer, False
    if config in ('C', 'D'):
        verifications = [verify_claim(c, evidence) for c in extract_claims(answer)]
        res = adjudicate(verifications, question=question, entities=entities, answer=answer,
                         kg_edges=kg_edges, retrieved_ids={e['chunk_id'] for e in evidence},
                         filter_claims=(config == 'D'), use_abstention=(config == 'D'))
        claims, final, abstained = res['claim_states'], res['final_answer'], res['abstain']
    return {'question': question, 'config': config, 'answer': final,
            'generated_answer': answer, 'abstained': abstained,
            'evidence': evidence, 'claims': claims, 'repairs': repairs,
            'w_dense': w_dense, 'latency_s': round(time.perf_counter() - t0, 2)}
