"""5-fold stratified cross-validation of the claim verifier on the 40-claim gold set.

tau (grid 0.15..0.40) and, for the hybrid backend, the NLI contradiction
threshold (grid 0.50..0.95) are selected on the training folds only (ties go to
tau closest to the locked 0.30 and threshold closest to 0.80) and applied to the
held-out fold. Because the label stage does not depend on tau, it is queried
once per claim and the cascade is re-applied per tau (verifier.cascade_from_features).

Outputs the out-of-fold 6x6 confusion matrix and per-class precision / recall /
F1, plus the fixed-tau (0.30) in-sample numbers for reference.

    python -m src.verification.cv_verifier                       # hybrid (default) + Llama-only baseline
    python -m src.verification.cv_verifier --backend nli --out results/verifier_nli_2026.txt
"""
import argparse
import datetime
import os

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold

from src.verification.gold import load_gold
from src.verification.verifier import NLI_CONTRA, SIM_THRESHOLD, cascade_from_features, claim_features

CLASSES = ['SUPPORTED', 'PARTIALLY_SUPPORTED', 'CONTRADICTED',
           'CONFLICTING_EVIDENCE', 'INSUFFICIENT_EVIDENCE', 'UNSUPPORTED']
SHORT = {'SUPPORTED': 'SUP', 'PARTIALLY_SUPPORTED': 'PART', 'CONTRADICTED': 'CONTRA',
         'CONFLICTING_EVIDENCE': 'CONFL', 'INSUFFICIENT_EVIDENCE': 'INSUF', 'UNSUPPORTED': 'UNSUP'}
TAU_GRID = [round(0.15 + 0.05 * i, 2) for i in range(6)]
TC_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
SEED = 2026


def _acc(feats, golds, tau, tc, backend, use_conflict):
    return np.mean([cascade_from_features(f, tau, backend, use_conflict, tc) == g for f, g in zip(feats, golds)])


def select_params(feats, golds, backend, use_conflict):
    tcs = TC_GRID if backend == 'hybrid' else [NLI_CONTRA]
    scored = [(_acc(feats, golds, t, c, backend, use_conflict), -abs(t - SIM_THRESHOLD), -abs(c - NLI_CONTRA), -t, t, c)
              for t in TAU_GRID for c in tcs]
    best = max(scored)
    return best[4], best[5]


def cross_validate(feats, golds, backend='llm', use_conflict=True, seed=SEED, folds=5):
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof = [None] * len(golds)
    fold_info = []
    for k, (tr, te) in enumerate(skf.split(np.zeros(len(golds)), golds), 1):
        tau, tc = select_params([feats[i] for i in tr], [golds[i] for i in tr], backend, use_conflict)
        for i in te:
            oof[i] = cascade_from_features(feats[i], tau, backend, use_conflict, tc)
        fold_acc = np.mean([oof[i] == golds[i] for i in te])
        fold_info.append((k, len(tr), len(te), tau, tc, fold_acc))
    return oof, fold_info


def report_block(title, golds, preds):
    n = len(golds)
    ok = sum(g == p for g, p in zip(golds, preds))
    cm = confusion_matrix(golds, preds, labels=CLASSES)
    p, r, f, s = precision_recall_fscore_support(golds, preds, labels=CLASSES, zero_division=0)
    out = [title, '=' * len(title), f'accuracy: {ok} / {n} = {ok / n:.3f}', '',
           'confusion matrix (rows = gold, cols = predicted)']
    w = 7
    out.append(' ' * 8 + ''.join(f'{SHORT[c]:>{w}}' for c in CLASSES) + f'{"total":>{w}}')
    for c, row in zip(CLASSES, cm):
        out.append(f'{SHORT[c]:<8}' + ''.join(f'{v:>{w}}' for v in row) + f'{row.sum():>{w}}')
    out.append(f'{"total":<8}' + ''.join(f'{v:>{w}}' for v in cm.sum(axis=0)) + f'{cm.sum():>{w}}')
    out += ['', f'{"class":<24}{"precision":>10}{"recall":>8}{"f1":>8}{"support":>9}']
    for c, pi, ri, fi, si in zip(CLASSES, p, r, f, s):
        out.append(f'{c:<24}{pi:>10.3f}{ri:>8.3f}{fi:>8.3f}{si:>9d}')
    out.append(f'{"macro avg":<24}{np.mean(p):>10.3f}{np.mean(r):>8.3f}{np.mean(f):>8.3f}{int(s.sum()):>9d}')
    wp, wr, wf, _ = precision_recall_fscore_support(golds, preds, labels=CLASSES, average='weighted', zero_division=0)
    out.append(f'{"weighted avg":<24}{wp:>10.3f}{wr:>8.3f}{wf:>8.3f}{int(s.sum()):>9d}')
    return out, ok


def run(backend='llm', use_conflict=True, rows=None, feats=None):
    rows = rows if rows is not None else load_gold()
    golds = [r['label'] for r in rows]
    if feats is None:
        feats = [claim_features(r['claim'], r['evidence'], backends=(backend,)) for r in rows]
    oof, fold_info = cross_validate(feats, golds, backend, use_conflict)
    fixed = [cascade_from_features(f, SIM_THRESHOLD, backend, use_conflict, NLI_CONTRA) for f in feats]
    return rows, golds, feats, oof, fold_info, fixed


def format_report(backend, use_conflict, rows, golds, oof, fold_info, fixed, header=True):
    name = {'llm': 'Llama 3.2 3B verifier alone (baseline)', 'nli': 'NLI cross-encoder verifier alone',
            'hybrid': 'Hybrid: Llama 3.2 3B + NLI contradiction override'}[backend]
    detector = 'claim-conditioned conflict detector ON' if use_conflict else 'conflict detector OFF'
    lines = []
    if header:
        lines += [f'Verifier evaluation on data/eval/claim_gold.jsonl ({len(rows)} claims)',
                  f'date: {datetime.date.today().isoformat()}',
                  'labels: ' + ', '.join(f'{c}={golds.count(c)}' for c in CLASSES), '']
    lines += [f'### {name} | MiniLM gate | {detector}', '',
              f'5-fold stratified CV (seed={SEED}); tau grid {TAU_GRID}'
              + (f', NLI threshold grid {TC_GRID}' if backend == 'hybrid' else '') + ' selected on training folds', '',
              f'{"fold":<6}{"train":>6}{"test":>6}{"tau":>7}{"nli_thr":>9}{"acc":>8}']
    for k, ntr, nte, tau, tc, acc in fold_info:
        thr = f'{tc:>9.2f}' if backend == 'hybrid' else f'{"-":>9}'
        lines.append(f'{k:<6}{ntr:>6}{nte:>6}{tau:>7.2f}{thr}{acc:>8.3f}')
    lines.append('')
    block, _ = report_block('Out-of-fold (5-fold CV) results', golds, oof)
    lines += block + ['']
    block, _ = report_block(f'Reference: fixed tau = {SIM_THRESHOLD:.2f}'
                            + (f', NLI threshold = {NLI_CONTRA:.2f}' if backend == 'hybrid' else '')
                            + ', in-sample (no tuning)', golds, fixed)
    lines += block + ['', 'Out-of-fold errors (gold -> predicted | claim)']
    for r, g, p in zip(rows, golds, oof):
        if g != p:
            lines.append(f'  {SHORT[g]:>6} -> {SHORT[p]:<6} | {r["claim"][:90]}')
    lines.append('')
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--backend', choices=['hybrid', 'llm', 'nli'], default='hybrid')
    ap.add_argument('--out', default=None)
    args = ap.parse_args(argv)
    out = args.out or ('results/verifier_nli_2026.txt' if args.backend == 'nli' else 'results/verifier_cv_2026.txt')

    rows, golds, feats, oof, folds, fixed = run(args.backend, True)
    lines = format_report(args.backend, True, rows, golds, oof, folds, fixed)
    if args.backend == 'hybrid':
        # Llama-only baseline on the same features (the hybrid features include the Llama label).
        _, _, _, oof_b, folds_b, fixed_b = run('llm', True, rows=rows, feats=feats)
        lines += format_report('llm', True, rows, golds, oof_b, folds_b, fixed_b, header=False)
    if args.backend == 'nli':
        # Same claims and features, label stage only (no conflict detector):
        # the 4-label mapping entailment/contradiction/neutral + gate.
        _, _, _, oof2, folds2, fixed2 = run('nli', False, rows=rows, feats=feats)
        lines += format_report('nli', False, rows, golds, oof2, folds2, fixed2, header=False)

    text = '\n'.join(lines)
    print(text)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        f.write(text + '\n')
    ok = sum(g == p for g, p in zip(golds, oof))
    with open('results/verifier_accuracy.txt', 'a', encoding='utf-8') as f:
        f.write(f'{datetime.date.today().isoformat()} | {args.backend} verifier 5-fold CV (seed {SEED}) | '
                f'accuracy: {ok} / {len(golds)} = {ok / len(golds):.3f}\n')


if __name__ == '__main__':
    main()
