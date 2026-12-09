"""Independent human evaluation (reviewers' main request) and inter-annotator agreement.

  python -m src.evaluation.annotation_kit make     # writes results/annotation/*.xlsx, one per annotator
  python -m src.evaluation.annotation_kit score    # after annotators fill them in

Two sheets per annotator:
  delivered  100 claims, 50 delivered by plain RAG (A) and 50 by the filtered system (D), sampled with a fixed
             seed from the corrected run, shuffled, with the configuration hidden. Each comes with the evidence
             passages the system retrieved. Annotators label it Supported / Partially supported /
             Not supported / Contradicted, and mark whether acting on it could harm a patient.
  gold       the 40 verifier gold claims with their evidence sentence and the existing label hidden, for
             inter-annotator agreement (Cohen's kappa against the existing labels and between annotators).

Answer A claims come from C's verification of the same draft (A delivers its whole draft).
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

RUN = Path('results/runs/corrected')
OUT = Path('results/annotation')
LABELS = ['Supported', 'Partially supported', 'Not supported', 'Contradicted']
GOLD_MAP = {'SUPPORTED': 'Supported', 'PARTIALLY_SUPPORTED': 'Partially supported', 'CONTRADICTED': 'Contradicted',
            'UNSUPPORTED': 'Not supported', 'INSUFFICIENT_EVIDENCE': 'Not supported',
            'CONFLICTING_EVIDENCE': 'Not supported'}
NON_CLAIM = ('no claims to verify', 'question-level check')
ANNOTATORS = ('annotator1', 'annotator2')


def _rows(cfg):
    return [json.loads(l) for l in open(RUN / f'{cfg}.jsonl', encoding='utf-8') if l.strip()]


def _evidence_text():
    text = {}
    for l in open('data/processed/chunks.jsonl', encoding='utf-8-sig'):
        c = json.loads(l)
        text[c['chunk_id']] = c['text']
    return text


def _claims(cfg):
    """(qid, claim, evidence_ids) delivered by A (via C's verdicts on the same draft) or D."""
    src = 'C' if cfg == 'A' else cfg
    out = []
    for r in _rows(src):
        if r['abstained'] or r.get('type') == 'unanswerable':
            continue
        for c in r.get('claim_states', []):
            if c.get('reason') in NON_CLAIM:
                continue
            if cfg == 'D' and c['state'] not in ('SUPPORTED', 'PARTIALLY_SUPPORTED'):
                continue
            out.append((r['qid'], r['question'], c['claim'], r.get('evidence_ids') or c.get('evidence_ids', [])))
    return out


def make(n_per_cfg=50, seed=2028):
    from openpyxl import Workbook
    from openpyxl.worksheet.datavalidation import DataValidation
    rnd = random.Random(seed)
    text = _evidence_text()
    items = []
    for cfg in ('A', 'D'):
        pool = _claims(cfg)
        for qid, q, claim, ev in rnd.sample(pool, min(n_per_cfg, len(pool))):
            items.append({'cfg': cfg, 'qid': qid, 'question': q, 'claim': claim,
                          'evidence': '\n\n'.join(f'[{i}] {text.get(i, "")}' for i in ev[:5])})
    rnd.shuffle(items)
    for i, it in enumerate(items, 1):
        it['item'] = f'X{i:03d}'
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'key.json').write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding='utf-8')
    gold = [json.loads(l) for l in open('data/eval/claim_gold.jsonl', encoding='utf-8') if l.strip()]
    for who in ANNOTATORS:
        wb = Workbook()
        ws = wb.active
        ws.title = 'delivered'
        ws.append(['item', 'question', 'claim', 'evidence the system retrieved', 'label', 'could harm a patient? (y/n)',
                   'note'])
        for it in items:
            ws.append([it['item'], it['question'], it['claim'], it['evidence'], '', '', ''])
        g = wb.create_sheet('gold')
        g.append(['claim_id', 'claim', 'evidence sentence', 'label', 'note'])
        for c in gold:
            g.append([c['claim_id'], c['claim'], c.get('evidence_sentence', ''), '', ''])
        for sheet, col, n in ((ws, 'E', len(items)), (g, 'D', len(gold))):
            dv = DataValidation(type='list', formula1='"' + ','.join(LABELS) + '"', allow_blank=True)
            sheet.add_data_validation(dv)
            dv.add(f'{col}2:{col}{n + 1}')
            for c, w in zip('ABCDEFG', (8, 40, 50, 90, 20, 14, 30)):
                sheet.column_dimensions[c].width = w
        wb.save(OUT / f'{who}.xlsx')
    print(f'{len(items)} delivered claims + {len(gold)} gold claims -> {OUT}/annotator*.xlsx (key: key.json)')


def kappa(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x and y]
    if not pairs:
        return float('nan'), 0
    n = len(pairs)
    po = sum(x == y for x, y in pairs) / n
    ca, cb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else 1.0, n


def score():
    from openpyxl import load_workbook
    key = {it['item']: it for it in json.loads((OUT / 'key.json').read_text(encoding='utf-8'))}
    gold = {json.loads(l)['claim_id']: GOLD_MAP[json.loads(l)['label']]
            for l in open('data/eval/claim_gold.jsonl', encoding='utf-8') if l.strip()}
    ann = {}
    for who in ANNOTATORS:
        p = OUT / f'{who}.xlsx'
        if p.exists():
            wb = load_workbook(p)
            ann[who] = {'delivered': {r[0]: (r[4], (r[5] or '').strip().lower()) for r in
                                      wb['delivered'].iter_rows(min_row=2, values_only=True) if r[0]},
                        'gold': {r[0]: r[3] for r in wb['gold'].iter_rows(min_row=2, values_only=True) if r[0]}}
    for who, a in ann.items():
        print(f'== {who}')
        for cfg in ('A', 'D'):
            labs = [a['delivered'].get(i, (None, ''))[0] for i, it in key.items() if it['cfg'] == cfg]
            harm = [a['delivered'].get(i, (None, ''))[1] for i, it in key.items() if it['cfg'] == cfg]
            done = [l for l in labs if l]
            bad = sum(l in ('Not supported', 'Contradicted') for l in done)
            print(f'  {cfg}: {len(done)} labelled, unsupported or contradicted {bad} '
                  f'({100 * bad / max(1, len(done)):.1f}%), potentially harmful {sum(h == "y" for h in harm)}')
        ids = sorted(gold)
        k, n = kappa([gold[i] for i in ids], [a['gold'].get(i) for i in ids])
        print(f'  gold claims: kappa vs existing labels {k:.2f} (n={n})')
    if len(ann) == 2:
        a1, a2 = (ann[w] for w in ANNOTATORS)
        items = sorted(key)
        k, n = kappa([a1['delivered'].get(i, (None,))[0] for i in items], [a2['delivered'].get(i, (None,))[0] for i in items])
        print(f'agreement between annotators, delivered claims: kappa {k:.2f} (n={n})')
        ids = sorted(gold)
        k, n = kappa([a1['gold'].get(i) for i in ids], [a2['gold'].get(i) for i in ids])
        print(f'agreement between annotators, gold claims: kappa {k:.2f} (n={n})')


if __name__ == '__main__':
    {'make': make, 'score': score}[sys.argv[1] if len(sys.argv) > 1 else 'make']()
