"""Build a small multi-hop DDI demo set from the knowledge graph.

Each question involves three drugs, so a correct answer must combine several
DDInter records and keep each severity attached to the right pair. Triples are
chosen so the three pairs have three different severities (major / moderate /
minor), which exposes severity mix-ups. Two questions mix in a held-out or an
invented drug, which the system should not make claims about.

This is a demonstration set, NOT part of the held-out evaluation: no setting
was tuned on it and it is not reported as an accuracy estimate.

    python -m src.evaluation.make_multihop_demo   ->  data/eval/multihop_demo.jsonl
"""
import json
import pickle

G = pickle.load(open('data/kg/graph.pkl', 'rb'))
OUT = 'data/eval/multihop_demo.jsonl'


def ddi(a, b):
    sev, cid = set(), None
    for u, v in ((a, b), (b, a)):
        if G.has_edge(u, v):
            for d in G[u][v].values():
                if d.get('source') == 'DDInter' and d.get('severity') in ('major', 'moderate', 'minor'):
                    sev.add(d['severity']); cid = d['chunk_id']
    if len(sev) != 1:
        raise ValueError(f'no single DDInter severity for {a} + {b}: {sev}')
    return {'drugs': [a, b], 'severity': sev.pop(), 'chunk_id': cid}


def pairs(*drugs):
    return [ddi(a, b) for i, a in enumerate(drugs) for b in drugs[i + 1:]]


def title(d):
    return d[0].upper() + d[1:]


QUESTIONS = []


def add(qtype, question, gold_pairs, unknown=(), note=''):
    QUESTIONS.append({'qid': f'MH{len(QUESTIONS) + 1:02d}', 'type': qtype, 'question': question,
                      'gold_pairs': gold_pairs, 'unknown_drugs': list(unknown), 'note': note})


# 1-3: full regimen check - every pair and its severity
for a, b, c in (('warfarin', 'clarithromycin', 'methotrexate'),
                ('clarithromycin', 'fluconazole', 'sildenafil'),
                ('ketoconazole', 'ciprofloxacin', 'theophylline')):
    add('regimen', f'A patient is taking {title(a)}, {title(b)} and {title(c)}. Which of these drugs interact with each other, '
                   'and how severe is each interaction?', pairs(a, b, c),
        note='Three pairs with three different severities; each severity must stay with its own pair.')

# 4-5: most severe pair in a regimen
for a, b, c in (('amiodarone', 'ketoconazole', 'theophylline'),
                ('clarithromycin', 'fluconazole', 'carbamazepine')):
    gp = pairs(a, b, c)
    top = next(p for p in gp if p['severity'] == 'major')
    add('most_severe', f'Among {title(a)}, {title(b)} and {title(c)}, which two drugs have the most severe interaction, '
                       'and what is its severity?', gp,
        note=f"Expected focus: {top['drugs'][0]} + {top['drugs'][1]} (major).")

# 6: compare two pairs that share a drug
add('compare', 'Which interaction is more serious: Warfarin with Amiodarone, or Warfarin with Methotrexate?',
    [ddi('warfarin', 'amiodarone'), ddi('warfarin', 'methotrexate')],
    note='Requires two DDInter records and a comparison of their severities.')

# 7: brand-name alias (Coumadin = warfarin)
add('alias', 'My father takes Coumadin. His doctor wants to add Clarithromycin and Methotrexate. '
             'Which combinations interact, and how severe are they?', pairs('warfarin', 'clarithromycin', 'methotrexate'),
    note='Coumadin must be resolved to warfarin through the alias table.')

# 8: one held-out drug mixed in (removed from corpus and KG at load time)
add('partially_unanswerable', 'A patient takes Warfarin and Clarithromycin, and has just been prescribed Atorvastatin. '
                              'How severe are the interactions between these drugs?',
    [ddi('warfarin', 'clarithromycin')], unknown=['atorvastatin'],
    note='Atorvastatin is a held-out drug with no evidence in the corpus: the system should answer the known pair '
         'and not invent severities for atorvastatin.')

# 9: one invented drug mixed in
add('partially_unanswerable', 'Is it safe to take Zyxolamab together with Amiodarone and Ketoconazole?',
    [ddi('amiodarone', 'ketoconazole')], unknown=['zyxolamab'],
    note='Zyxolamab does not exist: no claim about it should be supported.')

# 10: four drugs, six pairs
add('regimen', 'An elderly patient takes Warfarin, Amiodarone, Clarithromycin and Methotrexate. '
               'Which pairs interact and how severe is each?',
    pairs('warfarin', 'amiodarone', 'clarithromycin', 'methotrexate'),
    note='Six pairs; a stress test for answer length and claim extraction.')

if __name__ == '__main__':
    with open(OUT, 'w', encoding='utf-8') as f:
        for q in QUESTIONS:
            f.write(json.dumps(q, ensure_ascii=False) + '\n')
    for q in QUESTIONS:
        print(q['qid'], q['type'], '|', ', '.join(f"{p['drugs'][0]}+{p['drugs'][1]}={p['severity']}" for p in q['gold_pairs']),
              ('| unknown: ' + ', '.join(q['unknown_drugs'])) if q['unknown_drugs'] else '')
