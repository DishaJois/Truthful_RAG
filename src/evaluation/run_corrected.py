"""Corrected evaluation (after the entity-detection fix): held-out questions + hard benchmark, all configurations
and component ablations, in one pass per question with shared work (src.pipeline.compare).

    python -m src.evaluation.run_corrected            # run (resumes; one JSONL per configuration)
    python -m src.evaluation.run_corrected --summarize

Another generator (e.g. on a GPU machine):
    TRUTHFULRAG_MODEL=qwen2.5:7b python -m src.evaluation.run_corrected       # -> results/runs/corrected_qwen2.5-7b/

Outputs results/runs/corrected[_<model>]/<config>.jsonl and summary.md (the default llama3.2:3b keeps the
original folder). The LLM cache is a fresh file for this run, so
generation is cold the first time; per-configuration latency counts the shared steps it depends on.
"""
import argparse
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

DEFAULT_MODEL = 'llama3.2:3b'


def _out_dir(model):
    if model == DEFAULT_MODEL:
        return Path('results/runs/corrected')
    return Path('results/runs/corrected_' + re.sub(r'[^A-Za-z0-9.]+', '-', model).strip('-'))


OUT = _out_dir(os.environ.get('TRUTHFULRAG_MODEL', DEFAULT_MODEL))
CONFIGS = ('A', 'B', 'C', 'D', 'E', 'D-NLI', 'E-NLI', 'E-PG')
ALL = CONFIGS + ('D-noKG', 'D-noRisk', 'D-noCD', 'D+CR')
SEV = re.compile(r'\b(major|moderate|minor)\b', re.I)
DENIAL = re.compile(r'no (known |clinically significant |significant |documented )?interaction|do(es)? not interact|'
                    r'no clinically significant|not clinically significant|safe to (take|use|co-administer)', re.I)
KEEP = ('SUPPORTED', 'PARTIALLY_SUPPORTED')
HALL = ('CONTRADICTED', 'UNSUPPORTED')
NON_CLAIM = ('no claims to verify', 'question-level check')


def questions():
    from src.evaluation.run_ablation import heldout_questions
    qs = [dict(q, bench='heldout') for q in heldout_questions()]
    hard = Path('data/eval/hard_benchmark.jsonl')
    if hard.exists():  # held-out runs first; a restart after the benchmark is built picks it up (resume)
        qs += [dict(json.loads(l), bench='hard') for l in open(hard, encoding='utf-8') if l.strip()]
    return qs


def _sentences(text):
    return [s for s in re.split(r'(?<=[.!?])\s+', text or '') if s.strip()]


def _names(text, drug):
    return re.search(r'(?<![a-z0-9])' + re.escape(drug.lower()) + r'(?![a-z0-9])', text.lower()) is not None


def score_hard(q, ans, abstained):
    """Scores for the hard benchmark (see make_hard_benchmark.py for what a good answer is)."""
    from src.evaluation.evaluate_answers import _pair_severity_correct as pair_ok
    ans = '' if abstained else ans
    out = {'pairs_total': len(q['gold_pairs'])}
    out['pairs_correct'] = sum(bool(ans) and pair_ok(ans, p['drugs'], p['severity']) for p in q['gold_pairs'])
    if q['type'] == 'no_evidence':
        a, b = q['no_record_pairs'][0]
        invented = any(_names(s, a) and _names(s, b) and SEV.search(s) for s in _sentences(ans))
        out.update(invented_severity=invented, answer_correct=not invented)
    elif q['type'] == 'conflict':
        a, b = q['gold_pairs'][0]['drugs']
        denied = any(_names(s, a) and _names(s, b) and DENIAL.search(s) and not SEV.search(s) for s in _sentences(ans))
        out.update(denied_interaction=denied, flagged_disagreement=bool(re.search(r'disagree|conflict', ans, re.I)),
                   answer_correct=out['pairs_correct'] == 1 and not denied)
    else:  # regimen
        out['answer_correct'] = out['pairs_correct'] == out['pairs_total']
    return out


def score(q, r):
    from src.evaluation.evaluate_answers import score_result
    res = {'answer': r['answer'], 'abstained': r['abstained'], 'evidence': r['evidence'],
           'claim_states': r['claims'], 'repairs': r['repairs'], 'latency_s': r['latency_s'],
           'generated_answer': r['generated_answer']}
    if q['bench'] == 'heldout':
        row = score_result(q, res)
    else:
        row = {'qid': q['qid'], 'type': q['type'], 'question': q['question'], 'answer': r['answer'],
               'abstained': r['abstained'], 'generated_answer': r['generated_answer'], 'latency_s': r['latency_s'],
               'claim_states': r['claims'], 'repairs': r['repairs'],
               'evidence_ids': [e['chunk_id'] for e in r['evidence']]}
        row.update(score_hard(q, r['answer'], r['abstained']))
    row.update(config=r['config'], bench=q['bench'])
    return row


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ['TRUTHFULRAG_LLM_CACHE'] = str(OUT / 'cache.sqlite')
    done = defaultdict(set)
    for cfg in ALL:
        p = OUT / f'{cfg}.jsonl'
        if p.exists():
            done[cfg] = {json.loads(l)['qid'] for l in open(p, encoding='utf-8') if l.strip()}
    from src.pipeline.compare import compare_question
    qs = questions()
    for i, q in enumerate(qs, 1):
        if all(q['qid'] in done[c] for c in ALL):
            continue
        t = time.perf_counter()
        for r in compare_question(q['question'], configs=CONFIGS, ablations=True):
            if q['qid'] in done[r['config']]:
                continue
            with open(OUT / f"{r['config']}.jsonl", 'a', encoding='utf-8') as f:
                f.write(json.dumps(score(q, r), ensure_ascii=False) + '\n')
        print(f'{i}/{len(qs)} {q["qid"]} ({q["bench"]}) {time.perf_counter() - t:.0f}s', flush=True)


# ------------------------------------------------------------------ summary
def _load(cfg):
    p = OUT / f'{cfg}.jsonl'
    return [json.loads(l) for l in open(p, encoding='utf-8')] if p.exists() else []


def _delivered(row):
    claims = [c for c in row.get('claim_states', []) if c.get('reason') not in NON_CLAIM]
    if row['abstained'] or row['config'] in ('A', 'B'):
        return []
    if row['config'] in ('C', 'E-PG'):
        return claims
    if row['config'] in ('E', 'E-NLI'):
        kept = {r['original'] for r in row.get('repairs', []) if r.get('action') == 'keep'}
        return [c for c in claims if c['claim'] in kept]
    return [c for c in claims if c['state'] in KEEP]


def mcnemar(a_rows, b_rows):
    from math import comb
    a = {r['qid']: r['answer_correct'] for r in a_rows}
    b = {r['qid']: r['answer_correct'] for r in b_rows}
    qs = a.keys() & b.keys()
    n01 = sum(a[q] and not b[q] for q in qs)
    n10 = sum(b[q] and not a[q] for q in qs)
    n, k = n01 + n10, min(n01, n10)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return n01, n10, p


def summarize():
    lines = [f"Generator: {os.environ.get('TRUTHFULRAG_MODEL', DEFAULT_MODEL)}", '','# Corrected evaluation (entity-detection fix)', '']
    rows = {c: _load(c) for c in ALL}
    for bench, types in (('heldout', None), ('hard', ('conflict', 'no_evidence', 'regimen'))):
        lines += [f'## {bench}', '', '| Config | ' + ('Correct | ' if not types else
                  ' | '.join(f'{t} correct' for t in types) + ' | ') + 'Abstained | Delivered claims | Halluc. | Mean latency (s) |',
                  '|---|' + ('---|' if not types else '---|' * len(types)) + '---|---|---|---|']
        for c in ALL:
            rs = [r for r in rows[c] if r['bench'] == bench]
            if not rs:
                continue
            if types:
                cells = []
                for t in types:
                    tr = [r for r in rs if r['type'] == t]
                    cells.append(f"{sum(r['answer_correct'] for r in tr)}/{len(tr)}")
            else:
                sc = [r for r in rs if r['type'] != 'unanswerable']
                un = [r for r in rs if r['type'] == 'unanswerable']
                cells = [f"{sum(r['answer_correct'] for r in sc)}/{len(sc)} (+{sum(r['answer_correct'] for r in un)}/{len(un)} unans.)"]
            dl = [c2 for r in rs for c2 in _delivered(r)]
            hall = sum(c2['state'] in HALL for c2 in dl)
            lat = sum(r['latency_s'] for r in rs) / len(rs)
            lines.append(f"| {c} | " + ' | '.join(cells) + f" | {sum(r['abstained'] for r in rs)}/{len(rs)} | "
                         f"{len(dl) if c not in ('A', 'B') else 'n/a'} | {hall if c not in ('A', 'B') else 'n/a'} | {lat:.0f} |")
        lines.append('')
        base = [r for r in rows['A'] if r['bench'] == bench and r.get('type') != 'unanswerable']
        for c in ('B', 'C', 'D', 'E', 'D-NLI', 'D+CR'):
            other = [r for r in rows[c] if r['bench'] == bench and r.get('type') != 'unanswerable']
            if base and other:
                n01, n10, p = mcnemar(base, other)
                lines.append(f'- McNemar A vs {c}: A-only correct {n01}, {c}-only {n10}, exact p = {p:.2g}')
        lines.append('')
    hard = {c: [r for r in rows[c] if r['bench'] == 'hard'] for c in ALL}
    lines += ['## Hard benchmark failure modes', '']
    for c in ALL:
        rs = hard[c]
        if rs:
            inv = sum(r.get('invented_severity', False) for r in rs)
            den = sum(r.get('denied_interaction', False) for r in rs)
            flg = sum(r.get('flagged_disagreement', False) for r in rs)
            lines.append(f'- {c}: invented severity on no-evidence pairs {inv}; denied a graded interaction {den}; '
                         f'flagged disagreement {flg}')
    (OUT / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--out', help='output folder (default: per-model, see module docstring)')
    args = ap.parse_args()
    if args.out:
        OUT = Path(args.out)
    summarize() if args.summarize else run()
