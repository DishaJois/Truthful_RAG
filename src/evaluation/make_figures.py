"""Evaluation figures for the report (static PNG, light theme).

    python -m src.evaluation.make_figures

Reads the held-out logs in results/runs/final_ablation/ and writes
report/figures/eval/fig*.png. Verifier numbers are the 5-fold CV results in
results/verifier_cv_2026.txt / verifier_nli*_2026.txt.
"""
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

RUNS = Path('results/runs/final_ablation')
OUT = Path('report/figures/eval')
BLUE, ORANGE, GRAY = '#257de0', '#f47230', '#b4b4b4'
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
KEEP, BAD = ('SUPPORTED', 'PARTIALLY_SUPPORTED'), ('CONTRADICTED', 'UNSUPPORTED')
NON_CLAIM = ('no claims to verify', 'question-level check')

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': TEXT,
    'axes.edgecolor': GRID, 'axes.labelcolor': TEXT2, 'axes.titlesize': 12,
    'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
    'xtick.color': TEXT2, 'ytick.color': TEXT2, 'figure.dpi': 200, 'savefig.bbox': 'tight',
})


def load(c):
    return [json.loads(l) for l in open(RUNS / f'{c}.jsonl', encoding='utf-8') if l.strip()]


def boot_ci(vals, seed=2026, n=2000):
    rng = random.Random(seed)
    s = sorted(sum(vals[rng.randrange(len(vals))] for _ in vals) / len(vals) for _ in range(n))
    return s[int(0.025 * n)], s[int(0.975 * n) - 1]


def _bar_ends(ax, bars):
    for b in bars:
        b.set_linewidth(0)


def fig_accuracy(cfgs):
    names, acc, lo, hi, notes = [], [], [], [], []
    for c, label in cfgs:
        a = [r for r in load(c) if r['type'] != 'unanswerable']
        v = [1 if r['answer_correct'] else 0 for r in a]
        m = sum(v) / len(v); l, h = boot_ci(v)
        names.append(label); acc.append(100 * m); lo.append(100 * (m - l)); hi.append(100 * (h - m))
        notes.append(f'{sum(v)}/{len(v)}')
    fig, ax = plt.subplots(figsize=(9.6, 3.9))
    x = np.arange(len(names))
    bars = ax.bar(x, acc, width=0.6, color=BLUE, zorder=2)
    bars[-1].set_hatch('////'); bars[-1].set_facecolor('#a9cbf2'); bars[-1].set_edgecolor(BLUE)
    ax.errorbar(x, acc, yerr=[lo, hi], fmt='none', ecolor=TEXT2, elinewidth=1.2, capsize=4, zorder=3)
    for i, (a, n) in enumerate(zip(acc, notes)):
        ax.text(i, min(a + hi[i], 100) + 2.5, f'{a:.1f}%\n({n})', ha='center', va='bottom', fontsize=8.5, color=TEXT)
    ax.set_xticks(x, names, fontsize=9); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel('Answer correct (%, of 62 answerable)'); ax.grid(axis='x', visible=False)
    ax.set_title('Held-out answer accuracy by configuration')
    fig.text(0.01, -0.06, '68 held-out questions, cold cache; error bars = 95% bootstrap CI (2,000 resamples, seed 2026).\n'
             'Hatched E-PG was designed after earlier held-out failures, so it is not a clean estimate.',
             fontsize=8, color=TEXT2)
    fig.savefig(OUT / 'fig1_answer_accuracy.png'); plt.close(fig)


def _shares(claims):
    n = len(claims)
    f = sum(c['state'] in KEEP for c in claims); h = sum(c['state'] in BAD for c in claims)
    return n, 100 * f / n, 100 * h / n, 100 * (n - f - h) / n


def _delivered(rows, strict):
    out = []
    for r in rows:
        if r['abstained']:
            continue
        if strict:
            kept = {rep['original'] for rep in r.get('repairs', []) if rep['action'] == 'keep'}
            out += [c for c in r['claim_states'] if c['claim'] in kept and c['state'] == 'SUPPORTED']
        else:
            out += [c for c in r['claim_states'] if c['state'] in KEEP]
    return out


def fig_hallucination():
    C = load('C')
    before = [c for r in C for c in r['claim_states'] if c.get('reason') not in NON_CLAIM]
    rows = [('C: verified, not filtered\n(all claims delivered)', _shares(before)),
            ('D: filtered', _shares(_delivered(load('D'), False))),
            ('E: strict retention', _shares(_delivered(load('E'), True))),
            ('D-NLI: filtered (NLI verifier)', _shares(_delivered(load('D-NLI'), False))),
            ('E-NLI: strict (NLI verifier)', _shares(_delivered(load('E-NLI'), True)))]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    y = np.arange(len(rows))[::-1]
    for yi, (label, (n, f, h, u)) in zip(y, rows):
        left = 0
        for val, col in ((f, BLUE), (h, ORANGE), (u, GRAY)):
            if val > 0:
                ax.barh(yi, val, left=left, height=0.55, color=col, edgecolor='white', linewidth=2, zorder=2)
            left += val
        ax.text(102, yi, f'n = {n}', va='center', fontsize=9, color=TEXT2)
        if h > 0:
            ax.text(f / 2, yi, f'{f:.1f}% faithful', va='center', ha='center', fontsize=9, color='white', fontweight='bold')
            ax.text(f, yi + 0.36, f'{h:.1f}% hallucinated  ·  {u:.1f}% unresolved', va='bottom', ha='center',
                    fontsize=9, color=TEXT, fontweight='bold')
        else:
            ax.text(50, yi, '100% faithful, 0% hallucinated', va='center', ha='center', fontsize=9,
                    color='white', fontweight='bold')
    ax.set_yticks(y, [r[0] for r in rows], fontsize=9); ax.set_xlim(0, 114); ax.set_ylim(-0.5, len(rows) - 0.2)
    ax.set_xticks(range(0, 101, 20)); ax.set_xlabel('Share of claims delivered to the user (%)'); ax.grid(axis='y', visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE, GRAY)]
    ax.legend(handles, ['Faithful (Supported / Partially supported)', 'Hallucinated (Contradicted / Unsupported)',
                        'Unresolved'], loc='upper center', bbox_to_anchor=(0.4, -0.15), ncol=3, frameon=False, fontsize=8)
    ax.set_title('Hallucination in delivered answers: 21.3% without filtering, 0% with it')
    ax.text(-0.34, -0.3, 'Claim states assigned by the verifier (hybrid: 5-fold CV accuracy 0.850); 0% delivered holds by construction.',
            fontsize=8, color=TEXT2, transform=ax.transAxes)
    fig.savefig(OUT / 'fig2_hallucination_reduction.png'); plt.close(fig)


def fig_verifier():
    names = ['NLI only\n(small)', 'NLI only\n(base)', 'LLM only\n(Llama 3B)', 'Hybrid\n(ours)']
    acc = [26, 30, 30, 34]
    contra = [8, 8, 3, 7]; sup = [6, 9, 11, 11]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={'width_ratios': [1, 1.25]})
    x = np.arange(len(names))
    b = a1.bar(x, [100 * v / 40 for v in acc], width=0.56, color=BLUE, zorder=2)
    for i, v in enumerate(acc):
        a1.text(i, 100 * v / 40 + 2, f'{100 * v / 40:.1f}%\n({v}/40)', ha='center', fontsize=9)
    a1.set_xticks(x, names, fontsize=8); a1.set_ylim(0, 110); a1.set_ylabel('Accuracy (%)'); a1.grid(axis='x', visible=False)
    a1.set_title('Verifier accuracy, 40 gold claims (5-fold CV)')
    w = 0.36
    b1 = a2.bar(x - w / 2 - 0.01, [100 * v / 9 for v in contra], width=w, color=ORANGE, zorder=2, label='Contradicted recall (of 9)')
    b2 = a2.bar(x + w / 2 + 0.01, [100 * v / 11 for v in sup], width=w, color=BLUE, zorder=2, label='Supported recall (of 11)')
    for i in range(len(names)):
        a2.text(x[i] - w / 2, 100 * contra[i] / 9 + 2, f'{contra[i]}/9', ha='center', fontsize=8)
        a2.text(x[i] + w / 2, 100 * sup[i] / 11 + 2, f'{sup[i]}/11', ha='center', fontsize=8)
    a2.set_xticks(x, names, fontsize=8); a2.set_ylim(0, 115); a2.set_ylabel('Recall (%)'); a2.grid(axis='x', visible=False)
    a2.legend(frameon=False, fontsize=8, loc='upper left', ncol=2)
    a2.set_title('Where each verifier fails')
    fig.text(0.01, -0.09, 'All verifiers share the MiniLM similarity gate and claim-conditioned conflict detector; '
             'thresholds chosen on training folds only (seed 2026).\nNLI = DeBERTa-v3-small / -base cross-encoders; hybrid = Llama label, overridden by a confident NLI contradiction on a passage naming the queried drugs.', fontsize=8, color=TEXT2)
    fig.tight_layout(); fig.savefig(OUT / 'fig3_verifier_comparison.png'); plt.close(fig)


def fig_confusion():
    labels = ['Supported', 'Partially\nsupported', 'Contradicted', 'Conflicting', 'Insufficient', 'Unsupported']
    cm = np.array([[11, 0, 0, 0, 0, 0], [1, 3, 0, 0, 0, 0], [1, 1, 7, 0, 0, 0],
                   [0, 0, 0, 4, 0, 0], [0, 1, 1, 0, 4, 0], [0, 0, 0, 0, 1, 5]])
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('blue', ['#ffffff', '#cfe3fa', '#86b7ee', '#257de0', '#0b4a96'])
    ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
    for i in range(6):
        for j in range(6):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=11,
                        color='white' if norm[i, j] > 0.55 else TEXT, fontweight='bold' if i == j else 'normal')
    ax.set_xticks(range(6), labels, fontsize=8, rotation=30, ha='right'); ax.set_yticks(range(6), labels, fontsize=8)
    ax.set_xlabel('Predicted'); ax.set_ylabel('Gold'); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title('Hybrid verifier confusion matrix (out-of-fold, 34/40)')
    fig.savefig(OUT / 'fig4_verifier_confusion.png'); plt.close(fig)


def fig_abstention(cfgs):
    names, good, bad = [], [], []
    for c, label in cfgs:
        rows = load(c)
        names.append(label)
        good.append(sum(r['abstained'] and r['type'] == 'unanswerable' for r in rows))
        bad.append(sum(r['abstained'] and r['type'] != 'unanswerable' for r in rows))
    fig, ax = plt.subplots(figsize=(9.6, 3.8))
    x = np.arange(len(names))
    ax.bar(x, good, width=0.56, color=BLUE, zorder=2, label='Correct abstention (unanswerable, of 6)')
    ax.bar(x, bad, bottom=good, width=0.56, color=ORANGE, edgecolor='white', linewidth=2, zorder=2,
           label='False abstention (answerable question declined)')
    for i in range(len(names)):
        ax.text(i, good[i] / 2, str(good[i]), ha='center', va='center', color='white', fontsize=9, fontweight='bold')
        if bad[i]:
            ax.text(i, good[i] + bad[i] / 2, str(bad[i]), ha='center', va='center', color=TEXT, fontsize=9, fontweight='bold')
        tot = good[i] + bad[i]
        ax.text(i, tot + 0.6, f'precision {good[i]}/{tot}', ha='center', fontsize=8, color=TEXT2)
    ax.set_xticks(x, names, fontsize=9); ax.set_ylabel('Abstentions (of 68 questions)'); ax.grid(axis='x', visible=False)
    ax.set_ylim(0, max(g + b for g, b in zip(good, bad)) + 4)
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    ax.set_title('Abstentions: all unanswerable questions declined, at a cost in coverage')
    fig.savefig(OUT / 'fig5_abstention.png'); plt.close(fig)


def fig_tradeoff(cfgs):
    pts = {}
    for c, label in cfgs:
        rows = load(c)
        a = [r for r in rows if r['type'] != 'unanswerable']
        acc = round(100 * sum(r['answer_correct'] for r in a) / len(a), 1)
        lat = [r['latency_s'] for r in rows if r['latency_s'] < 1200]
        pts.setdefault((acc, round(sum(lat) / len(lat))), []).append(label.split(':')[0])
    offsets = {'E-PG': (8, -3), 'A': (8, 2), 'B': (8, -10), 'C': (8, -3), 'D': (8, 6), 'E': (8, -12),
               'D-NLI': (-10, 8)}
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for (acc, m), labels in pts.items():
        ax.scatter(m, acc, s=70, color=BLUE, edgecolor='white', linewidth=2, zorder=3)
        name = ' = '.join(labels)
        dx, dy = offsets.get(labels[0], (8, -3))
        ax.annotate(f'{name}  ({acc:.1f}%, {m} s)', (m, acc), textcoords='offset points', xytext=(dx, dy),
                    ha='right' if dx < 0 else 'left', fontsize=9)
    ax.set_xscale('log'); ax.set_xlim(5, 1000); ax.set_ylim(50, 105)
    ax.set_xticks([5, 10, 30, 100, 300, 1000], ['5', '10', '30', '100', '300', '1000'])
    ax.set_xlabel('Mean cold-cache latency per question (s, log scale)'); ax.set_ylabel('Answer correct (%)')
    ax.set_title('Accuracy vs. latency on a 2-core laptop CPU')
    fig.text(0.01, -0.06, 'Intel Core i5-6300U, no GPU; latency excludes one-time model loading and questions interrupted by system sleep.',
             fontsize=8, color=TEXT2)
    fig.savefig(OUT / 'fig6_accuracy_vs_latency.png'); plt.close(fig)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    cfgs = [('A', 'A: RAG'), ('B', 'B: +KG'), ('C', 'C: +verify\n(label only)'), ('D', 'D: +filter'), ('E', 'E: strict'),
            ('D-NLI', 'D-NLI'), ('E-NLI', 'E-NLI'), ('E-PG', 'E-PG')]
    fig_accuracy(cfgs); fig_hallucination(); fig_verifier(); fig_confusion(); fig_abstention(cfgs); fig_tradeoff(cfgs)
    print('\n'.join(sorted(str(p) for p in OUT.glob('*.png'))))
