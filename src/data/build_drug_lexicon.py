"""Build the drug lexicon used for entity detection: data/processed/drug_lexicon.json.

The old dictionary (drugs_of.json) was the union of openFDA product names: ~37k of its 39,836
entries were products such as "skin cleanser" that never occur as KG nodes, and it lacked 936 of
DDInter's 1,939 drug names (amiodarone, tamoxifen, ...). Entity detection therefore missed at least
one gold drug in 40 of 62 held-out questions, which starved the KG lookup and the NLI drug filter.

The lexicon is instead:
  KG node names (openFDA generics/brands and every DDInter drug, including held-out ones, which are
  removed from the KG only at load time) + alias keys and targets + the held-out names and aliases
  + a few interacting agents that are not KG nodes, minus non-drug words found among the nodes.

    python src/data/build_drug_lexicon.py
"""
import csv
import json
import os

TRIPLES = 'data/kg/triples.csv'
ALIASES = 'data/processed/aliases.json'
HELDOUT = ('docs/heldout_drugs.txt', 'docs/heldout_drug_aliases.txt')
OUT = 'data/processed/drug_lexicon.json'

# Real interacting agents that appear in questions but are not KG nodes.
EXTRA = {'alcohol', 'calcium', 'potassium', 'sodium bicarbonate', 'insulin', 'magnesium', 'grapefruit juice'}

# Non-drug words that slipped into the KG as nodes (openFDA label parsing); matching them would
# make ordinary question words look like drugs.
STOP = {'acne', 'antacid', 'barrier', 'candida', 'chicken', 'cream', 'daytime', 'degree', 'diamond', 'fire',
        'fungal', 'infants', 'lotion', 'mili', 'nasal', 'orange', 'powder', 'relief', 'saline', 'sinus', 'sleep',
        'stasis', 'stress', 'throat', 'tooth', 'viral', 'oxygen', 'water', 'food', 'gold', 'clove', 'papaya',
        'soybean', 'garlic', 'ginger'}


def _lines(path):
    if not os.path.exists(path):
        return set()
    with open(path, encoding='utf-8') as f:
        return {l.strip().lower() for l in f if l.strip() and not l.startswith('#')}


def build():
    names = set(EXTRA)
    with open(TRIPLES, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            for n in (r['subject'], r['object']):
                n = n.lower().strip()
                # skip comma lists and very long product strings; real drug names are short
                if n and ',' not in n and len(n.split()) <= 5:
                    names.add(n)
    if os.path.exists(ALIASES):
        for k, v in json.load(open(ALIASES, encoding='utf-8-sig')).items():
            names.add(k.lower())
            names.update(x.lower() for x in (v if isinstance(v, list) else [v]))
    for p in HELDOUT:
        names |= _lines(p)
    names = sorted(n for n in names if n not in STOP and len(n) >= 3)
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(names, f, indent=0)
    return names


if __name__ == '__main__':
    print(f'{OUT}: {len(build())} names')
