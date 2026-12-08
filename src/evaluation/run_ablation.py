"""Cold-cache held-out ablation: A, B, C, D, E, D-NLI, E-NLI, E-PG.

Each configuration runs in its own Python process with its own empty LLM cache
(results/runs/final_ablation/cache/<cfg>.sqlite is deleted first), so every
generation / claim-extraction / verification call reaches Ollama. One-time
loads (Ollama model, FAISS + BM25 index, KG, NLI model) are warmed up before
the first question and are excluded from per-question latency, which is
wall-clock time from question to final answer.

    python -m src.evaluation.run_ablation                 # all configs, then summary
    python -m src.evaluation.run_ablation --configs A B   # subset
    python -m src.evaluation.run_ablation --summarize     # summary from saved logs only
"""
import argparse
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

OUT_DIR = Path('results/runs/final_ablation')
ORDER = ['A', 'B', 'C', 'D', 'E', 'D-NLI', 'E-NLI', 'E-PG']
SEED, N_BOOT = 2026, 2000
KEEP = {'SUPPORTED', 'PARTIALLY_SUPPORTED'}
HALLUCINATED = {'CONTRADICTED', 'UNSUPPORTED'}
NON_CLAIM = {'no claims to verify', 'question-level check'}


def heldout_questions(path='data/eval/questions.jsonl'):
    """Held-out split with duplicate prompts removed (first occurrence kept): 68 = 62 scorable + 6 unanswerable."""
    rows, seen = [], set()
    for line in open(path, encoding='utf-8-sig'):
        if not line.strip():
            continue
        q = json.loads(line)
        if q.get('split') != 'heldout':
            continue
        key = ' '.join(q['question'].lower().split())
        if key in seen:
            continue
        seen.add(key)
        rows.append(q)
    return rows


# ------------------------------------------------------------------ worker
def run_config(config):
    cache = OUT_DIR / 'cache' / f'{config}.sqlite'
    out = OUT_DIR / f'{config}.jsonl'
    os.environ['TRUTHFULRAG_LLM_CACHE'] = str(cache)
    done = {}
    if out.exists():
        done = {json.loads(l)['qid']: 1 for l in open(out, encoding='utf-8') if l.strip()}
    if not done and cache.exists():
        cache.unlink()  # cold start
    cache.parent.mkdir(parents=True, exist_ok=True)

    t_load = time.perf_counter()
    import ollama
    from src.pipeline.pipeline import run_pipeline
    from src.evaluation.evaluate_answers import score_result
    import src.retrieval.retriever as retriever
    ollama.chat(model=os.environ.get('TRUTHFULRAG_MODEL', 'llama3.2:3b'),
                messages=[{'role': 'user', 'content': 'Reply with OK.'}])  # load model, not cached
    retriever.retrieve('warm-up query about drug interactions', k=5, w_dense=0.6)
    retriever._retrieval_cache.clear()
    if config.split('-')[0] in ('C', 'D', 'E') and config != 'E-PG':
        from src.verification.nli_verifier import _load
        _load()  # hybrid (C/D/E) and NLI-only variants both use the NLI model
    warmup_s = round(time.perf_counter() - t_load, 1)
    print(f'[{config}] warm-up (excluded from latency): {warmup_s}s', flush=True)

    questions = heldout_questions()
    for i, q in enumerate(questions, 1):
        if q['qid'] in done:
            continue
        res = run_pipeline(q['question'], config, w_dense=0.6)
        row = score_result(q, res)
        row.update({'config': config, 'w_dense': 0.6, 'verifier_backend': res.get('verifier_backend'),
                    'cold_cache': True, 'warmup_s': warmup_s})
        with out.open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(f'[{config}] {i}/{len(questions)} {q["qid"]} correct={row["answer_correct"]} '
              f'abstained={row["abstained"]} latency={row["latency_s"]}s', flush=True)


# ------------------------------------------------------------------ derived strict-retention configs
# E differs from D only after adjudication (pipeline.run_pipeline, base_cfg 'E'):
# a high-risk abstain check, then keep only SUPPORTED claims and abstain if none
# remain. These steps make no model calls, so E is computed exactly from D's
# logged claim states instead of repeating every LLM call; latency equals D's.
DERIVED = {'D': 'E', 'D-NLI': 'E-NLI'}
ABSTAIN_MSG = 'I cannot answer this reliably from the available evidence.'


def _strict_from_row(row):
    claims = row.get('claim_states', [])
    if row['abstained'] or not claims:
        return row['answer'], row['abstained'], []
    if any(c.get('risk_level') == 'high' and c['state'] in ('CONTRADICTED', 'UNSAFE_TO_ANSWER') for c in claims):
        return ABSTAIN_MSG + ' Reason: high-risk contradicted or unsafe claim.', True, []
    repairs = [{'original': c['claim'], 'repaired': c['claim'] if c['state'] == 'SUPPORTED' else '',
                'action': 'keep' if c['state'] == 'SUPPORTED' else 'drop', 'state': c['state']} for c in claims]
    kept = []
    ev = set(row.get('evidence_ids', []))
    for c, r in zip(claims, repairs):
        if not r['repaired']:
            continue
        cites = [cid for cid in c.get('evidence_ids', []) if cid in ev]
        kept.append(r['repaired'] + ((' ' + ' '.join(f'[{cid}]' for cid in cites)) if cites else ''))
    if not kept:
        return ABSTAIN_MSG, True, repairs
    return ' '.join(kept), False, repairs


def derive_strict(src_cfg):
    from src.evaluation.evaluate_answers import score_result
    dst_cfg = DERIVED[src_cfg]
    qs = {q['qid']: q for q in heldout_questions()}
    rows = [json.loads(l) for l in open(OUT_DIR / f'{src_cfg}.jsonl', encoding='utf-8') if l.strip()]
    with open(OUT_DIR / f'{dst_cfg}.jsonl', 'w', encoding='utf-8') as f:
        for row in rows:
            answer, abstained, repairs = _strict_from_row(row)
            new = score_result(qs[row['qid']], {
                'answer': answer, 'generated_answer': row.get('generated_answer', ''), 'abstained': abstained,
                'evidence': [{'chunk_id': cid} for cid in row.get('evidence_ids', [])],
                'claims': row.get('claim_states', []), 'repairs': repairs, 'latency_s': row['latency_s']})
            new.update({'config': dst_cfg, 'w_dense': row.get('w_dense'), 'verifier_backend': row.get('verifier_backend'),
                        'cold_cache': True, 'warmup_s': row.get('warmup_s'), 'derived_from': src_cfg})
            f.write(json.dumps(new, ensure_ascii=False) + chr(10))
    print(f'[{dst_cfg}] derived from {src_cfg}: {len(rows)} questions', flush=True)


# ------------------------------------------------------------------ summary
def _boot(values_fn, n, rng):
    stats = []
    for _ in range(N_BOOT):
        idx = [rng.randrange(n) for _ in range(n)]
        v = values_fn(idx)
        if v is not None:
            stats.append(v)
    stats.sort()
    if not stats:
        return None, None
    return stats[int(0.025 * len(stats))], stats[min(len(stats) - 1, int(0.975 * len(stats)))]


def _delivered_claims(row, config):
    """Claims delivered to the user: all verified claims for C; kept ones for D/E (none if abstained)."""
    base = config.split('-')[0]
    claims = [c for c in row.get('claim_states', []) if c.get('reason') not in NON_CLAIM]
    if base == 'C':
        return claims
    if row['abstained']:
        return []
    if config == 'E-PG':
        return claims
    if base == 'E':
        kept = {r['original'] for r in row.get('repairs', []) if r.get('action') == 'keep'}
        return [c for c in claims if c['claim'] in kept]
    return [c for c in claims if c['state'] in KEEP]


def summarize(configs):
    lines_out, table = [], []
    for cfg in configs:
        path = OUT_DIR / f'{cfg}.jsonl'
        if not path.exists():
            continue
        rows = [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]
        n = len(rows)
        rng = random.Random(SEED)
        ans = [r for r in rows if r['type'] in ('answerable', 'tricky')]
        una = [r for r in rows if r['type'] == 'unanswerable']
        correct = sum(r['answer_correct'] for r in ans)
        ci_c = _boot(lambda idx: (lambda s: sum(r['answer_correct'] for r in s) / len(s) if s else None)(
            [ans[i] for i in idx]), len(ans), rng)
        abst = [r for r in rows if r['abstained']]
        tp = sum(r['type'] == 'unanswerable' for r in abst)

        def prec(idx):
            s = [rows[i] for i in idx if rows[i]['abstained']]
            return sum(r['type'] == 'unanswerable' for r in s) / len(s) if s else None
        ci_p = _boot(prec, n, rng)
        delivered = [c for r in rows for c in _delivered_claims(r, cfg)]
        verified = cfg.split('-')[0] in ('C', 'D', 'E')
        nd = len(delivered)
        faith = sum(c['state'] in KEEP for c in delivered)
        hall = sum(c['state'] in HALLUCINATED for c in delivered)
        unres = nd - faith - hall
        all_claims = [c for r in rows for c in r.get('claim_states', []) if c.get('reason') not in NON_CLAIM]
        lat = [r['latency_s'] for r in rows]
        table.append({
            'config': cfg, 'n': n, 'answerable': len(ans), 'correct': correct, 'ci_correct': ci_c,
            'unans': len(una), 'abst_recall': sum(r['abstained'] for r in una),
            'abstentions': len(abst), 'abst_tp': tp, 'ci_prec': ci_p,
            'verified': verified, 'delivered': nd, 'faith': faith, 'hall': hall, 'unres': unres,
            'claims_verified': len(all_claims),
            'pre_faith': sum(c['state'] in KEEP for c in all_claims),
            'pre_hall': sum(c['state'] in HALLUCINATED for c in all_claims),
            'mean_latency': sum(lat) / len(lat), 'median_latency': sorted(lat)[len(lat) // 2],
            'warmup_s': rows[0].get('warmup_s'),
        })

    def pct(a, b):
        return f'{100 * a / b:.1f}%' if b else 'n/a'

    def ci(c):
        return f'[{100 * c[0]:.1f}, {100 * c[1]:.1f}]' if c and c[0] is not None else '[n/a]'

    hdr = ('| Config | Answer correct (x/62) [95% CI] | Abst. recall (x/6) | Abst. precision (x/n) [95% CI] '
           '| Faithful | Halluc. | Unresolved | Mean cold-cache latency (s) |')
    lines_out += [hdr, '|' + '---|' * 8]
    for t in table:
        if t['verified'] or t['config'] == 'E-PG':
            d, mark = t['delivered'], ('‡' if t['config'] == 'E-PG' else '')
            fr = f"{pct(t['faith'], d)} ({t['faith']}/{d}){mark}"
            hr = f"{pct(t['hall'], d)} ({t['hall']}/{d}){mark}"
            ur = f"{pct(t['unres'], d)} ({t['unres']}/{d}){mark}"
        else:
            fr = hr = ur = 'n/a'
        prec = (f"{t['abst_tp']}/{t['abstentions']} = {pct(t['abst_tp'], t['abstentions'])} {ci(t['ci_prec'])}"
                if t['abstentions'] else '0/0 (no abstentions)')
        lines_out.append(
            f"| {t['config']} | {t['correct']}/{t['answerable']} = {pct(t['correct'], t['answerable'])} "
            f"{ci(t['ci_correct'])} | {t['abst_recall']}/{t['unans']} | {prec} | {fr} | {hr} | {ur} "
            f"| {t['mean_latency']:.1f} (median {t['median_latency']:.1f}) |")
    lines_out += ['', 'n/a: A and B do not verify claims. ‡E-PG delivers one templated claim built from an '
                  'exact-pair DDInter passage, so it is Supported by construction (not verified by the cascade).']
    lines_out += ['', 'Pre-filter claim states (all verified claims, before D/E filtering):', '',
                  '| Config | Claims verified | Supported+Partial | Contradicted+Unsupported | Other (unresolved) |',
                  '|---|---|---|---|---|']
    for t in table:
        if t['verified']:
            c = t['claims_verified']
            lines_out.append(f"| {t['config']} | {c} | {pct(t['pre_faith'], c)} | {pct(t['pre_hall'], c)} | "
                             f"{pct(c - t['pre_faith'] - t['pre_hall'], c)} |")
    lines_out += ['', 'One-time warm-up per process (model/index loads, excluded from latency): ' +
                  ', '.join(f"{t['config']} {t['warmup_s']}s" for t in table)]
    return lines_out


def _machine():
    try:
        ov = subprocess.run(['ollama', '--version'], capture_output=True, text=True).stdout.strip()
    except Exception:
        ov = 'unknown'
    return f'{platform.platform()} | {platform.processor()} | {os.cpu_count()} logical CPUs | Python {platform.python_version()} | {ov}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--configs', nargs='+', default=ORDER)
    ap.add_argument('--worker', help=argparse.SUPPRESS)
    ap.add_argument('--summarize', action='store_true')
    args = ap.parse_args()
    if args.worker:
        run_config(args.worker)
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not args.summarize:
        n_q = len(heldout_questions())
        for cfg in args.configs:
            out = OUT_DIR / f'{cfg}.jsonl'
            if out.exists() and sum(1 for l in open(out, encoding='utf-8') if l.strip()) >= n_q:
                print(f'[{cfg}] already complete, skipping', flush=True)
                if cfg in DERIVED:
                    derive_strict(cfg)
                continue
            subprocess.run([sys.executable, '-m', 'src.evaluation.run_ablation', '--worker', cfg], check=True)
            if cfg in DERIVED:
                derive_strict(cfg)
    qs = heldout_questions()
    n_ans = sum(q['type'] in ('answerable', 'tricky') for q in qs)
    cfg = json.load(open('results/final/config.json', encoding='utf-8-sig'))
    head = [f'# Held-out ablation ({len(qs)} questions: {n_ans} scorable + {len(qs) - n_ans} unanswerable)', '',
            f'Machine: {_machine()}',
            f'Locked config: {json.dumps(cfg)}',
            f'Bootstrap: 95% percentile CIs, {N_BOOT} resamples over questions, seed {SEED}.',
            'Faithfulness / hallucination / unresolved use claims delivered to the user '
            '(all claims for C; kept claims for D/E; none when the system abstains).', '']
    text = '\n'.join(head + summarize(ORDER if args.summarize else args.configs)) + '\n'
    (OUT_DIR / 'summary.md').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
