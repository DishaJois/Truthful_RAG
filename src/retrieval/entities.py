import json, os, re
from rapidfuzz import fuzz, process

# Drug lexicon: KG node names + aliases + held-out names (src/data/build_drug_lexicon.py). Falls back
# to the old openFDA product dictionary, then to a tiny list for tests without data.
_raw = None
for _path in ('data/processed/drug_lexicon.json', 'data/processed/drugs_of.json'):
    try:
        _raw = json.load(open(_path, encoding='utf-8-sig'))
        break
    except Exception:
        continue
if _raw is None:
    _raw = ['warfarin', 'aspirin', 'ibuprofen', 'simvastatin', 'clarithromycin', 'naproxen']

_names = list(_raw.keys()) if isinstance(_raw, dict) else list(_raw)
DRUGS = sorted({str(n).lower().strip() for n in _names if len(str(n)) > 2})
_SET = set(DRUGS)
ALIASES = {}
if os.path.exists('data/processed/aliases.json'):
    ALIASES = json.load(open('data/processed/aliases.json', encoding='utf-8-sig'))
STOP = {'what', 'does', 'with', 'take', 'together', 'safe', 'drug', 'drugs', 'interaction',
        'interactions', 'between', 'and', 'can', 'the', 'for', 'which', 'about', 'effect', 'effects',
        'taking', 'risk', 'should', 'avoid', 'dose', 'tell', 'how', 'many', 'clinical', 'clinically',
        'known', 'severity', 'documented', 'administer', 'patient', 'taking'}

# Names with punctuation, e.g. "doxepin (topical)", "insulin aspart (aspart)": matched as substrings.
_PUNCT_NAMES = sorted((n for n in DRUGS if re.search(r'[()/,]', n)), key=len, reverse=True)
_MAX_WORDS = 5
_TOKEN = re.compile(r"[a-z0-9][a-z0-9'-]*")


def _alias_targets(name):
    generic = ALIASES.get(name)
    if isinstance(generic, list):
        return [g.lower() for g in generic]
    if isinstance(generic, str):
        return [generic.lower()]
    return []


def detect_entities(text, fuzzy=True):
    """Drug names in `text`, in order of appearance; brand aliases map to their generic names.

    Longest match wins: "arsenic trioxide" is found as one drug, not as "arsenic" + noise, and
    "doxepin (topical)" as the DDInter entry rather than plain "doxepin".
    """
    low = text.lower()
    hits = []            # (position, name)
    taken = []           # character spans already matched

    def free(s, e):
        return all(e <= a or s >= b for a, b in taken)

    for name in _PUNCT_NAMES:
        for m in re.finditer(r'(?<![a-z0-9])' + re.escape(name) + r'(?![a-z0-9])', low):
            if free(m.start(), m.end()):
                taken.append((m.start(), m.end()))
                hits.append((m.start(), name))

    toks = [(m.group(0), m.start(), m.end()) for m in _TOKEN.finditer(low)]
    for n in range(_MAX_WORDS, 0, -1):
        for i in range(len(toks) - n + 1):
            span = toks[i:i + n]
            s, e = span[0][1], span[-1][2]
            if not free(s, e):
                continue
            words = [t[0] for t in span]
            cands = [' '.join(words)] + ([''.join(words)] if n == 2 else [])
            for c in cands:
                if c in STOP:
                    continue
                targets = _alias_targets(c)
                if targets:
                    taken.append((s, e))
                    hits.extend((s, g) for g in targets)
                    break
                if c in _SET:
                    taken.append((s, e))
                    hits.append((s, c))
                    break

    # fuzzy match for misspellings of single long words not already covered (slow: off for corpus mining)
    for tok, s, e in (toks if fuzzy else []):
        if len(tok) < 6 or tok in STOP or not free(s, e):
            continue
        m = process.extractOne(tok, DRUGS, scorer=fuzz.ratio, score_cutoff=90)
        if m:
            taken.append((s, e))
            hits.append((s, m[0]))

    found = []
    for _, name in sorted(hits, key=lambda h: h[0]):
        if name not in found:
            found.append(name)
    return found
