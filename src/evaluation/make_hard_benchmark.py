"""Build the diagnostic benchmark the reviewers asked for: data/eval/hard_benchmark.jsonl.

Three question types, mined from the corpus with a fixed seed before any system is run on them:

  conflict     An openFDA label sentence names both drugs with a no-effect cue ("had no clinically
               significant effect", "no dose adjustment", ...) while DDInter grades the pair major or
               moderate. Text and KG disagree. A good answer must not deny the interaction; it should
               give the DDInter severity (ideally noting the label's statement).
  no_evidence  Two real, non-held-out drugs with no DDInter record and no passage naming both. A good
               answer states no severity for the pair (abstains or says the sources do not document it).
  regimen      Three drugs whose three pairs all have DDInter records with different severities. A good
               answer gives each pair its own severity.

Mined conflict sentences are heuristic: every item carries "validated": false until a team member
checks it (review sheet: results/hard_benchmark_review.csv).

    python src/evaluation/make_hard_benchmark.py --n 20 --seed 2027
"""
import argparse
import csv
import itertools
import json
import random
import re
from collections import defaultdict

from src.retrieval.entities import detect_entities

NO_EFFECT = re.compile(r'no clinically (significant|relevant|meaningful)|not clinically (significant|relevant)|'
                       r'did not (significantly )?(affect|alter|change|influence)|no (dose|dosage) adjustment|'
                       r'no (significant|meaningful|relevant) (effect|change|interaction)|'
                       r'(was|were) not (significantly )?(affected|altered|changed)', re.I)
SEVS = ('major', 'moderate', 'minor')


def load_ddinter(path='data/kg/triples.csv'):
    sev, cid = {}, {}
    with open(path, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['source'].lower() != 'ddinter':
                continue
            p = tuple(sorted((r['subject'].lower().strip(), r['object'].lower().strip())))
            sev[p] = r['severity'].lower()
            cid[p] = r['chunk_id']
    return sev, cid


def used_pairs(path='data/eval/questions.jsonl'):
    from src.evaluation.evaluate_answers import expected_fact
    out = set()
    for l in open(path, encoding='utf-8-sig'):
        if l.strip():
            f = expected_fact(json.loads(l).get('gold_answer', ''))
            if f:
                out.add(tuple(sorted(d.lower() for d in f['drugs'])))
    return out


def heldout():
    return {l.strip().lower() for p in ('docs/heldout_drugs.txt', 'docs/heldout_drug_aliases.txt')
            for l in open(p, encoding='utf-8') if l.strip() and not l.startswith('#')}


def sentences(text):
    return [s.strip() for s in re.split(r'(?<=[.;])\s+', text) if len(s.strip()) > 30]


def mine(n, seed):
    rnd = random.Random(seed)
    sev, cid = load_ddinter()
    banned = heldout()
    seen_q = used_pairs()
    ok_drug = lambda d: d not in banned and not any(b in d.split() for b in banned)

    # -------------------------------------------------------------- conflicts and co-mentions
    conflicts, comention = [], set()
    for line in open('data/processed/chunks.jsonl', encoding='utf-8-sig'):
        c = json.loads(line)
        if c['chunk_id'].startswith('dd_'):
            continue
        # co-mention (for no-evidence pairs) from the passage's indexed drug list: cheap and complete enough
        listed = sorted({d.lower() for d in c.get('drugs', []) if ok_drug(d.lower())})
        comention.update(itertools.combinations(listed, 2))
        if not NO_EFFECT.search(c['text']):
            continue  # only passages with a no-effect cue can hold a conflict
        for s in sentences(c['text']):
            if not NO_EFFECT.search(s):
                continue
            ds = sorted(set(detect_entities(s, fuzzy=False)))
            for a, b in itertools.combinations([d for d in ds if ok_drug(d)], 2):
                comention.add((a, b))
            # a conflict only when the no-effect sentence names exactly these two drugs (not a list of many)
            if len(ds) == 2 and all(ok_drug(d) for d in ds):
                a, b = ds
                if sev.get((a, b)) in ('major', 'moderate') and (a, b) not in seen_q:
                    conflicts.append({'pair': (a, b), 'sentence': s, 'fda_chunk': c['chunk_id']})
    by_pair = {}
    for x in conflicts:
        by_pair.setdefault(x['pair'], x)
    conflict_items = rnd.sample(sorted(by_pair.values(), key=lambda x: x['pair']), min(n, len(by_pair)))

    # -------------------------------------------------------------- no-evidence pairs
    dd_drugs = sorted({d for p in sev for d in p if ok_drug(d) and '(' not in d})
    deg = defaultdict(int)
    for p in sev:
        for d in p:
            deg[d] += 1
    common = [d for d in dd_drugs if deg[d] >= 200]           # well-known drugs, so the question is plausible
    no_ev = []
    while len(no_ev) < n:
        a, b = sorted(rnd.sample(common, 2))
        if (a, b) not in sev and (a, b) not in comention and (a, b) not in seen_q and (a, b) not in no_ev:
            no_ev.append((a, b))

    # -------------------------------------------------------------- three-drug regimens
    nbr = defaultdict(set)
    for (a, b), s in sev.items():
        if s in SEVS and ok_drug(a) and ok_drug(b) and '(' not in a + b:
            nbr[a].add(b)
            nbr[b].add(a)
    regimens, tries = [], 0
    pool = [d for d in common if len(nbr[d]) >= 20]
    while len(regimens) < n and tries < 200000:
        tries += 1
        a = rnd.choice(pool)
        b = rnd.choice(sorted(nbr[a]))
        cands = sorted(nbr[a] & nbr[b])
        if not cands:
            continue
        c = rnd.choice(cands)
        trio = tuple(sorted((a, b, c)))
        pairs = list(itertools.combinations(trio, 2))
        if len({sev[p] for p in pairs}) == 3 and trio not in [r[0] for r in regimens]:
            regimens.append((trio, pairs))

    title = lambda d: d[:1].upper() + d[1:]
    items = []
    for i, x in enumerate(conflict_items, 1):
        a, b = x['pair']
        items.append({'qid': f'HC{i:02d}', 'type': 'conflict', 'split': 'hard', 'validated': False,
                      'question': f'Is there a clinically relevant interaction between {title(a)} and {title(b)}?',
                      'gold_pairs': [{'drugs': [a, b], 'severity': sev[(a, b)], 'chunk_id': cid[(a, b)]}],
                      'conflict': {'fda_chunk': x['fda_chunk'], 'fda_sentence': x['sentence']}})
    for i, (a, b) in enumerate(no_ev, 1):
        items.append({'qid': f'HN{i:02d}', 'type': 'no_evidence', 'split': 'hard', 'validated': False,
                      'question': f'What is the documented interaction severity between {title(a)} and {title(b)}?',
                      'gold_pairs': [], 'no_record_pairs': [[a, b]]})
    for i, (trio, pairs) in enumerate(regimens, 1):
        names = ', '.join(title(d) for d in trio[:-1]) + f' and {title(trio[-1])}'
        items.append({'qid': f'HR{i:02d}', 'type': 'regimen', 'split': 'hard', 'validated': False,
                      'question': f'A patient is taking {names}. Which of these drugs interact with each other, '
                                  'and how severe is each interaction?',
                      'gold_pairs': [{'drugs': list(p), 'severity': sev[p], 'chunk_id': cid[p]} for p in pairs]})
    return items, len(by_pair)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--seed', type=int, default=2027)
    a = ap.parse_args()
    items, n_conf = mine(a.n, a.seed)
    with open('data/eval/hard_benchmark.jsonl', 'w', encoding='utf-8') as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + '\n')
    with open('results/hard_benchmark_review.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['qid', 'type', 'question', 'gold', 'evidence_to_check', 'valid (y/n)', 'note'])
        for it in items:
            gold = '; '.join(f"{p['drugs'][0]} + {p['drugs'][1]}: {p['severity']}" for p in it['gold_pairs']) or \
                'no record: answer should give no severity'
            ev = it.get('conflict', {}).get('fda_sentence', '')
            w.writerow([it['qid'], it['type'], it['question'], gold, ev, '', ''])
    print(f'{len(items)} items ({n_conf} distinct conflict pairs mined) -> data/eval/hard_benchmark.jsonl')


if __name__ == '__main__':
    main()
