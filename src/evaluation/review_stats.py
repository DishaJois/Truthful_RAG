"""Statistics added after the external review: McNemar tests, misses by gold severity, and how often the
KG stance check and conflict detector fired. Reads results/runs/final_ablation/*.jsonl.

    python src/evaluation/review_stats.py
"""
import json, collections, re
from math import comb
R = {}
for c in ['A','B','C','D','E','D-NLI','E-NLI','E-PG']:
    rows = {}
    for l in open(f'results/runs/final_ablation/{c}.jsonl', encoding='utf-8'):
        r = json.loads(l); rows[r['qid']] = r
    R[c] = rows
print({c: len(v) for c, v in R.items()})
ans = [q for q, r in R['A'].items() if r['type'] != 'unanswerable']
print('scorable', len(ans))

def mcnemar(a, b):
    b01 = sum(1 for q in ans if R[a][q]['answer_correct'] and not R[b][q]['answer_correct'])
    b10 = sum(1 for q in ans if not R[a][q]['answer_correct'] and R[b][q]['answer_correct'])
    n = b01 + b10; k = min(b01, b10)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return b01, b10, p
for a, b in [('A','B'),('A','C'),('A','D'),('B','D'),('C','D'),('D','E'),('D','D-NLI')]:
    print(f'McNemar {a} vs {b}: {a}-only correct={mcnemar(a,b)[0]} {b}-only={mcnemar(a,b)[1]} exact p={mcnemar(a,b)[2]:.2g}')

for c in ['A','B','C','D','E','D-NLI']:
    miss = [q for q in ans if not R[c][q]['answer_correct']]
    sev = collections.Counter((('abstain' if R[c][q]['abstained'] else 'wrong'), R[c][q]['expected_fact']['severity'].lower()) for q in miss)
    print(c, 'misses', len(miss), dict(sev))
allsev = collections.Counter(R['A'][q]['expected_fact']['severity'].lower() for q in ans)
print('gold severity of 62:', dict(allsev))

# claim-level: reasons that mention KG / conflict detector
for c in ['C','D','D-NLI']:
    st = collections.Counter(); kg = collections.Counter(); conf = 0; nli = 0
    for q, r in R[c].items():
        for cl in r['claim_states']:
            rs = cl.get('reason', '')
            st[cl['state']] += 1
            if re.search(r'\bKG\b|knowledge graph|kg ', rs, re.I): kg[cl['state']] += 1
            if 'conflict' in rs.lower() and cl['state'] == 'CONFLICTING_EVIDENCE': conf += 1
            if 'NLI' in rs: nli += 1
    print(c, 'states', dict(st)); print('   KG-mentioning reasons by state', dict(kg), '| conflict-detector', conf, '| NLI reasons', nli)
