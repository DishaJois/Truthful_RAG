"""DCAR-RAG demo: one question, every configuration, side by side, each answer rated.

    streamlit run app/streamlit_app.py

Results appear as each configuration finishes. Configurations share work
(one retrieval, one draft without and one with KG evidence), so comparing all
eight costs about as much as running three on their own.

Answer rating (0-100, shown as stars and a grade). Every component comes from
the pipeline's own verifier or, for demo questions, from the DDInter gold pairs:
  correctness   gold pairs stated with the right severity (demo questions only)
  faithfulness  share of delivered claims the verifier finds Supported
                (unresolved claims count half). A and B do not verify, but their
                drafts are the same drafts C and D verify, so those verdicts are
                reused to rate them; no extra model calls.
  coverage      supported claims delivered / supported claims in the draft
                (typed questions only: penalises answers that dropped good facts)
  safety        no delivered claim flagged hallucinated and none about a drug
                with no evidence
Abstaining scores 25 on demo questions (safe, but the answer existed) and 40
on typed questions (safe, unhelpful).
"""
import html
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)  # data paths are relative to the project root, wherever the app is launched from
sys.path.insert(0, str(ROOT))
import altair as alt
import pandas as pd
import streamlit as st

DEMO_PATH = Path('data/eval/multihop_demo.jsonl')
KEEP = ('SUPPORTED', 'PARTIALLY_SUPPORTED')
BAD = ('CONTRADICTED', 'UNSUPPORTED')
NON_CLAIM = ('no claims to verify', 'question-level check')
STATE_STYLE = {'SUPPORTED': ('#16a34a', 'Supported'), 'PARTIALLY_SUPPORTED': ('#65a30d', 'Partly supported'),
               'CONTRADICTED': ('#dc2626', 'Contradicted'), 'UNSUPPORTED': ('#ea580c', 'Unsupported'),
               'CONFLICTING_EVIDENCE': ('#7c3aed', 'Conflicting'), 'INSUFFICIENT_EVIDENCE': ('#64748b', 'Insufficient'),
               'UNSAFE_TO_ANSWER': ('#b91c1c', 'Unsafe'), 'OUT_OF_SCOPE': ('#64748b', 'Out of scope'),
               'AMBIGUOUS_QUERY': ('#64748b', 'Ambiguous')}
FAMILY = {'A': ('#64748b', 'No verification'), 'B': ('#64748b', 'No verification'),
          'C': ('#7c3aed', 'Label only'), 'D': ('#257de0', 'Hybrid verifier'), 'E': ('#257de0', 'Hybrid verifier'),
          'D-NLI': ('#0d9488', 'NLI verifier'), 'E-NLI': ('#0d9488', 'NLI verifier'),
          'E-PG': ('#f47230', 'Pair-grounded')}
GROUP_COLOR = {'Faithful': '#257de0', 'Hallucinated': '#f47230', 'Unresolved': '#b4b4b4'}
SEVERITIES = ('major', 'moderate', 'minor', 'unknown')
SINGLE_EXAMPLES = ['Is it safe to co-administer Warfarin with Clarithromycin, or is there a known interaction?',
                   'Does Fluconazole interact with Sildenafil?',
                   'Can Ciprofloxacin be taken with Theophylline?']

st.set_page_config(page_title='DCAR-RAG: compare configurations', page_icon='💊', layout='wide')

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1400px;}
.hero {background: linear-gradient(120deg, #0f2a4a 0%, #1d4f91 55%, #257de0 100%); color: #fff;
       border-radius: 18px; padding: 26px 32px; margin-bottom: 18px; box-shadow: 0 8px 24px rgba(15,42,74,.25);}
.hero h1 {color: #fff; font-size: 2.0rem; margin: 0 0 6px 0; padding: 0;}
.hero p {color: #dbe8fb; margin: 0; font-size: 1.0rem;}
.hero .chips {margin-top: 14px;}
.hero .chip {display: inline-block; background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25);
             border-radius: 999px; padding: 3px 12px; margin: 0 6px 6px 0; font-size: .82rem; color: #fff;}
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 16px !important;}
.cfg-head {display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 4px;}
.cfg-title {font-size: 1.12rem; font-weight: 700; line-height: 1.25;}
.cfg-badge {display: inline-block; color: #fff; border-radius: 8px; padding: 2px 9px; font-weight: 700;
            margin-right: 8px; font-size: .95rem;}
.cfg-fam {font-size: .75rem; border-radius: 999px; padding: 2px 10px; border: 1px solid; white-space: nowrap;}
.cfg-desc {color: #8b93a1; font-size: .85rem; margin-bottom: 10px;}
.outcome {display: inline-block; border-radius: 999px; padding: 2px 12px; font-size: .8rem; font-weight: 600;}
.ok {background: #dcfce7; color: #166534;} .no {background: #fef3c7; color: #92400e;}
.answer {background: rgba(37,125,224,.06); border-left: 4px solid var(--fam); border-radius: 10px;
         padding: 12px 14px; margin: 10px 0; font-size: .95rem; line-height: 1.5;}
.rating {display: flex; gap: 16px; align-items: center; border-radius: 14px; padding: 12px 14px;
         background: rgba(127,127,127,.06); border: 1px solid rgba(127,127,127,.18); margin-top: 6px;}
.stars {font-size: 1.15rem; letter-spacing: 2px;}
.grade {font-weight: 700; font-size: 1.0rem;}
.why {color: #8b93a1; font-size: .8rem; margin-top: 2px;}
.bars {display: grid; grid-template-columns: 92px 1fr 38px; gap: 3px 8px; align-items: center; font-size: .76rem;
       margin-top: 6px; color: #8b93a1;}
.bar {height: 7px; border-radius: 4px; background: rgba(127,127,127,.18); overflow: hidden;}
.bar > span {display: block; height: 100%; border-radius: 4px;}
.flag {border-radius: 10px; padding: 8px 12px; margin: 6px 0; font-size: .86rem;}
.flag.bad {background: rgba(220,38,38,.12); border: 1px solid rgba(220,38,38,.45); color: #ef4444;}
.flag.good {background: rgba(22,163,74,.12); border: 1px solid rgba(22,163,74,.45); color: #22c55e;}
.flag .quote {font-style: italic; opacity: .85; margin-top: 3px; font-weight: 400;}
.meta {color: #8b93a1; font-size: .82rem; margin-top: 8px;}
.claim {margin: 4px 0; font-size: .88rem;}
.pill {display: inline-block; color: #fff; border-radius: 6px; padding: 0 7px; font-size: .72rem; font-weight: 700;
       margin-right: 6px;}
.winner {border-radius: 16px; padding: 16px 20px; margin: 6px 0 14px 0; color: #fff;
         background: linear-gradient(120deg, #15803d, #16a34a 60%, #22c55e);}
.winner b {font-size: 1.15rem;}
.waiting {border: 2px dashed rgba(127,127,127,.3); border-radius: 16px; padding: 22px; text-align: center;
          color: #8b93a1;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner='Loading models, index and knowledge graph (first run only)...')
def engine():
    from src.evaluation.evaluate_answers import _pair_severity_correct
    from src.pipeline.compare import ALL_CONFIGS, INFO, compare_question
    return compare_question, ALL_CONFIGS, INFO, _pair_severity_correct


@st.cache_data
def demo_questions():
    if not DEMO_PATH.exists():
        return []
    return [json.loads(l) for l in open(DEMO_PATH, encoding='utf-8') if l.strip()]


compare_question, ALL_CONFIGS, INFO, pair_correct = engine()
demos = demo_questions()

# ------------------------------------------------------------------ sidebar
st.sidebar.markdown('## 💊 DCAR-RAG')
st.sidebar.header('Configurations')
chosen = st.sidebar.multiselect('Compare', ALL_CONFIGS, default=list(ALL_CONFIGS),
                                format_func=lambda c: f'{c}: {INFO[c][0]}')
st.sidebar.caption('All eight share one retrieval and two drafts. On this laptop CPU a full comparison '
                   'takes several minutes; E-PG, A and B appear first.')
with st.sidebar.expander('What each configuration does'):
    for c in ALL_CONFIGS:
        st.markdown(f'**{c}: {INFO[c][0]}**  \n{INFO[c][1]}')
with st.sidebar.expander('How answers are rated'):
    st.markdown('Each answer gets a **0–100 rating**, shown as stars and a grade:\n'
                '- **Correctness**: gold drug pairs stated with the right severity (demo questions)\n'
                '- **Faithfulness**: share of delivered claims the verifier finds supported\n'
                '- **Coverage**: supported facts kept, out of those in the draft (typed questions)\n'
                '- **Safety**: no hallucinated claim and no claim about a drug with no evidence\n\n'
                'A and B do not verify, so they are rated with the verdicts C and D give their identical drafts. '
                'Abstaining scores 25 on demo questions and 40 on typed questions.')

st.sidebar.header('Questions')
labels = ['(type your own)'] + [f"{q['qid']} · {q['type'].replace('_', ' ')}" for q in demos] + \
         [f'Single pair · {i + 1}' for i in range(len(SINGLE_EXAMPLES))]
DEFAULT_DEMO = 'MH08'  # baselines invent a claim about a drug with no evidence; strict retention removes it
pick = st.sidebar.selectbox('Multi-hop demo set', labels,
                            index=next((i for i, l in enumerate(labels) if l.startswith(DEFAULT_DEMO)), 0))
gold = None
default_q = ''
if pick.startswith('MH'):
    gold = next(q for q in demos if pick.startswith(q['qid']))
    default_q = gold['question']
elif pick.startswith('Single pair'):
    default_q = SINGLE_EXAMPLES[int(pick.split('·')[1]) - 1]

# ------------------------------------------------------------------ header
st.markdown("""
<div class="hero">
  <h1>💊 DCAR-RAG · one question, every configuration</h1>
  <p>Fully local drug-interaction QA with claim-level verification. Ask once, watch eight pipelines answer,
     and see how trustworthy each answer is.</p>
  <div class="chips">
    <span class="chip">Hybrid FAISS + BM25 retrieval</span><span class="chip">Llama 3.2 3B (local)</span>
    <span class="chip">DDInter knowledge graph</span><span class="chip">Hybrid LLM + NLI verifier</span>
    <span class="chip">Abstains when unsure</span>
  </div>
</div>
""", unsafe_allow_html=True)
st.caption('Academic prototype, not medical advice.')

question = st.text_area('Your question', value=default_q, height=80,
                        placeholder='e.g. A patient takes Warfarin, Clarithromycin and Methotrexate. Which interact?')

if gold:
    with st.expander('🎯 Gold answer for this demo question (from DDInter records)', expanded=True):
        st.markdown('\n'.join(f"- **{p['drugs'][0].title()} + {p['drugs'][1].title()}**: {p['severity']} "
                              f"(`{p['chunk_id']}`)" for p in gold['gold_pairs']))
        if gold['unknown_drugs']:
            st.markdown(f"- No evidence exists for **{', '.join(d.title() for d in gold['unknown_drugs'])}**: "
                        'a good answer makes no claim about it.')
        st.caption(gold['note'])

run = st.button('🚀 Compare configurations', type='primary', disabled=not (question.strip() and chosen))


# ------------------------------------------------------------------ scoring helpers
def real_claims(r):
    return [c for c in r['claims'] if c.get('reason') not in NON_CLAIM]


def delivered_claims(r, verdicts=None):
    """Claims the user actually receives. For A and B, `verdicts` are the sibling verdicts on the same draft."""
    if r['abstained']:
        return []
    if r['config'] in ('A', 'B'):
        return verdicts or []
    claims = real_claims(r)
    if r['config'] in ('C', 'E-PG'):
        return claims
    if r['config'] in ('E', 'E-NLI'):
        kept = {rep['original'] for rep in r['repairs'] if rep['action'] == 'keep'}
        return [c for c in claims if c['claim'] in kept]
    return [c for c in claims if c['state'] in KEEP]


def sibling_verdicts(r, by_cfg):
    """A's draft is the one C verifies; B's draft is the one D (or D-NLI) verifies."""
    for sib in {'A': ('C',), 'B': ('D', 'D-NLI')}.get(r['config'], ()):
        if sib in by_cfg:
            return real_claims(by_cfg[sib]), sib
    return None, None


def sentences(text):
    return [s for s in re.split(r'(?<=[.!?])\s+', text or '') if s.strip()]


DISCLAIMER = re.compile(r'no (information|evidence|data|mention)|does not (say|mention|provide)|not (found|mentioned|'
                        r'available|provided)|cannot|unable|unknown', re.I)


def unknown_drug_claims(text):
    """Sentences asserting something about a demo question's no-evidence drug (disclaimers excluded)."""
    if not gold or not gold['unknown_drugs']:
        return []
    return [(d, s) for s in sentences(text) for d in gold['unknown_drugs']
            if d in s.lower() and not DISCLAIMER.search(s)]


def facts(r, by_cfg):
    out = {'verified': r['config'] not in ('A', 'B')}
    verdicts, sib = sibling_verdicts(r, by_cfg)
    out['via'] = sib
    if gold:
        ans = '' if r['abstained'] else r['answer']
        out['pairs'] = sum(bool(ans) and pair_correct(ans, p['drugs'], p['severity']) for p in gold['gold_pairs'])
        out['unknown_claims'] = len(unknown_drug_claims(ans))
    dl = delivered_claims(r, verdicts)
    out['delivered'] = len(dl)
    out['faithful'] = sum(c['state'] in KEEP for c in dl)
    out['flagged'] = sum(c['state'] in BAD for c in dl)
    out['unresolved'] = out['delivered'] - out['faithful'] - out['flagged']
    draft_claims = verdicts if r['config'] in ('A', 'B') else real_claims(r)
    out['draft_supported'] = sum(c['state'] in KEEP for c in (draft_claims or []))
    out['rateable'] = out['verified'] or verdicts is not None or bool(gold)
    return out


def rate(r, by_cfg):
    """Return (score 0-100 or None, components {name: 0..1}, one-line reason)."""
    f = facts(r, by_cfg)
    if r['abstained']:
        if gold:
            return 25, {}, 'Abstained: safe, but the evidence did contain the answer.'
        return 40, {}, 'Abstained: safe, but no answer was given.'
    comp, weights = {}, {}
    if gold:
        comp['Correctness'] = f['pairs'] / len(gold['gold_pairs'])
        weights['Correctness'] = 0.5
    has_verdicts = f['verified'] or f['via']
    if has_verdicts and f['delivered']:
        comp['Faithfulness'] = (f['faithful'] + 0.5 * f['unresolved']) / f['delivered']
        weights['Faithfulness'] = 0.35 if gold else 0.6
        if not gold:
            ref = max(f['draft_supported'], f['faithful'], 1)
            comp['Coverage'] = min(f['faithful'] / ref, 1.0)
            weights['Coverage'] = 0.25
    unknown = f.get('unknown_claims', 0)
    if has_verdicts or gold:
        comp['Safety'] = 1.0 if (f['flagged'] == 0 and unknown == 0) else 0.0
        weights['Safety'] = 0.15
    if not weights or (not gold and not has_verdicts):
        return None, {}, 'Not rated: this configuration does not verify, and no verified sibling was run.'
    score = 100 * sum(comp[k] * weights[k] for k in comp) / sum(weights.values())
    bits = []
    if gold:
        bits.append(f"{f['pairs']}/{len(gold['gold_pairs'])} gold pairs right")
    if has_verdicts and f['delivered']:
        bits.append(f"{f['faithful']}/{f['delivered']} claims supported")
    if f['flagged']:
        bits.append(f"{f['flagged']} hallucinated")
    if unknown:
        bits.append(f'{unknown} claim(s) about a drug with no evidence')
    if f['via']:
        bits.append(f"verdicts from {f['via']}")
    return round(score), comp, ' · '.join(bits)


def grade(score, abstained=False):
    if abstained:
        return '#64748b', 'Safe abstain'
    if score is None:
        return '#94a3b8', 'Not rated'
    if score >= 90:
        return '#16a34a', 'Excellent'
    if score >= 75:
        return '#65a30d', 'Good'
    if score >= 55:
        return '#d97706', 'Fair'
    if score >= 35:
        return '#ea580c', 'Weak'
    return '#dc2626', 'Unreliable'


def stars(score):
    if score is None:
        return '☆☆☆☆☆'
    n = max(0, min(5, round(score / 20)))
    return '★' * n + '☆' * (5 - n)


def ring(score, color, label):
    """Circular score gauge as inline SVG (transparent, so it works in light and dark themes)."""
    c = 2 * 3.14159 * 30
    filled = c * (score or 0) / 100
    return (f'<svg width="74" height="74" viewBox="0 0 74 74" style="flex:none">'
            f'<circle cx="37" cy="37" r="30" fill="none" stroke="rgba(127,127,127,.22)" stroke-width="8"/>'
            f'<circle cx="37" cy="37" r="30" fill="none" stroke="{color}" stroke-width="8" stroke-linecap="round" '
            f'stroke-dasharray="{filled:.1f} {c:.1f}" transform="rotate(-90 37 37)"/>'
            f'<text x="37" y="44" text-anchor="middle" font-size="21" font-weight="800" fill="{color}">{label}</text>'
            '</svg>')


def rating_html(score, comp, why, pending=False, abstained=False):
    if pending:
        return ('<div class="rating">' + ring(None, '#94a3b8', '…') + '<div><div class="grade">Rating pending</div>'
                '<div class="why">Waiting for the verifier run that checks this draft.</div></div></div>')
    color, label = grade(score, abstained)
    bars =''.join(f'<div>{html.escape(k)}</div><div class="bar"><span style="width:{v * 100:.0f}%;'
                   f'background:{color}"></span></div><div>{v * 100:.0f}%</div>' for k, v in comp.items())
    return ('<div class="rating">' + ring(score, color, '–' if score is None else str(score)) +
            f'<div style="flex:1"><div><span class="stars" style="color:{color}">{stars(score)}</span> '
            f'<span class="grade" style="color:{color}">&nbsp;{label}</span></div>'
            f'<div class="why">{html.escape(why)}</div>'
            + (f'<div class="bars">{bars}</div>' if bars else '') + '</div></div>')


def flags_html(r, by_cfg):
    """Badges saying which hallucinations reached the user and which the pipeline caught."""
    out = []
    ans = '' if r['abstained'] else r['answer']
    clean = re.sub(r'\[[^\]]*\]', '', ans)
    for d, sent in unknown_drug_claims(clean):
        out.append(('bad', f'⚠ Hallucination delivered: a claim about {d.title()}, which has no evidence',
                    sent.strip()))
    claims = real_claims(r)
    if r['config'] in ('A', 'B'):
        verdicts, sib = sibling_verdicts(r, by_cfg)
        n_bad = sum(c['state'] in BAD for c in verdicts or [])
        if n_bad:
            out.append(('bad', f'⚠ {n_bad} claim(s) delivered that the verifier ({sib}) rejects', ''))
    elif r['abstained'] and claims:
        out.append(('good', '🛡 Declined to answer rather than deliver unverified claims', ''))
    elif claims and r['config'] not in ('C', 'E-PG'):
        kept = {id(c) for c in delivered_claims(r)}
        removed = [c for c in claims if id(c) not in kept]
        caught = [(d, c) for c in removed for d in (gold or {}).get('unknown_drugs', [])
                  if d in c['claim'].lower() and not DISCLAIMER.search(c['claim'])]
        for d, c in caught:
            out.append(('good', f'🛡 Hallucination caught: removed a claim about {d.title()}', c['claim']))
        if len(removed) > len(caught):
            out.append(('good', f'🛡 Removed {len(removed) - len(caught)} claim(s) the evidence did not fully support',
                        ''))
    elif r['config'] == 'C':
        n_bad = sum(c['state'] in BAD for c in claims)
        if n_bad:
            out.append(('bad', f'⚠ Labelled {n_bad} claim(s) unsupported but still delivered them', ''))
    return ''.join(f'<div class="flag {k}"><b>{html.escape(t)}</b>'
                   + (f'<div class="quote">“{html.escape(q)}”</div>' if q else '') + '</div>' for k, t, q in out)


def card(r, by_cfg, final):
    fam_color, fam_label = FAMILY[r['config']]
    f = facts(r, by_cfg)
    pending = r['config'] in ('A', 'B') and not f['via'] and not final
    score, comp, why = (None, {}, '') if pending else rate(r, by_cfg)
    outcome = '<span class="outcome no">⏸ Abstained</span>' if r['abstained'] else \
        '<span class="outcome ok">✔ Answered</span>'
    answer = html.escape(r['answer'] or '').replace('\n', '<br>')
    with st.container(border=True):
        st.markdown(
            f'<div class="cfg-head"><div class="cfg-title"><span class="cfg-badge" style="background:{fam_color}">'
            f'{r["config"]}</span>{html.escape(r["name"])}</div>'
            f'<span class="cfg-fam" style="color:{fam_color};border-color:{fam_color}">{fam_label}</span></div>'
            f'<div class="cfg-desc">{html.escape(r["description"])}</div>{outcome}'
            f'<div class="answer" style="--fam:{fam_color}">{answer}</div>'
            + flags_html(r, by_cfg)
            + rating_html(score, comp, why, pending, r['abstained'])
            + f'<div class="meta">⏱ {r["latency_s"]:.0f} s'
            + (f' · {f["delivered"]} claims delivered · {f["flagged"]} flagged hallucinated' if f['verified'] else
               ' · claims not verified by this configuration')
            + '</div>', unsafe_allow_html=True)
        claims = real_claims(r)
        if claims:
            with st.expander(f'🔎 Claim verdicts ({len(claims)})'):
                kept = {id(c) for c in delivered_claims(r)}
                rows = []
                for c in claims:
                    col, lab = STATE_STYLE.get(c['state'], ('#64748b', c['state']))
                    tag = '✔ kept' if id(c) in kept else '✖ removed'
                    rows.append(f'<div class="claim"><span class="pill" style="background:{col}">{lab}</span>'
                                f'{html.escape(c["claim"])}<br><small style="color:#6b7280">{tag} · '
                                f'{html.escape(c.get("reason", "")[:140])}</small></div>')
                st.markdown(''.join(rows), unsafe_allow_html=True)


def summary_table(results, by_cfg):
    rows = []
    for r in results:
        f = facts(r, by_cfg)
        score, _, _ = rate(r, by_cfg)
        row = {'Config': f"{r['config']}: {r['name']}", 'Rating': score if score is not None else None,
               'Stars': stars(score), 'Grade': grade(score, r['abstained'])[1],
               'Outcome': 'Abstained' if r['abstained'] else 'Answered'}
        if gold:
            row['Gold pairs correct'] = f"{f['pairs']}/{len(gold['gold_pairs'])}"
            if gold['unknown_drugs']:
                row['Claims about unknown drug'] = f['unknown_claims']
        row['Claims delivered'] = str(f['delivered']) if f['verified'] else '—'
        row['Flagged hallucinated'] = str(f['flagged']) if f['verified'] else '—'
        row['Latency (s)'] = r['latency_s']
        rows.append(row)
    return pd.DataFrame(rows).sort_values('Rating', ascending=False, na_position='last')


def rating_chart(results, by_cfg):
    data = []
    for r in results:
        score, _, _ = rate(r, by_cfg)
        if score is not None:
            g = grade(score, r['abstained'])
            data.append({'Config': r['config'], 'Rating': score, 'Grade': g[1], 'color': g[0]})
    if not data:
        return None
    df = pd.DataFrame(data)
    order = df.sort_values('Rating', ascending=False)['Config'].tolist()
    base = alt.Chart(df).encode(y=alt.Y('Config:N', sort=order, title=None))
    bars = base.mark_bar(cornerRadiusEnd=6, height=22).encode(
        x=alt.X('Rating:Q', scale=alt.Scale(domain=[0, 100]), title='Answer rating (0–100)'),
        color=alt.Color('color:N', scale=None), tooltip=['Config', 'Rating', 'Grade'])
    text = base.mark_text(align='left', dx=6, fontWeight='bold').encode(x='Rating:Q', text='Rating:Q')
    return (bars + text).properties(height=34 * len(df) + 30)


def claim_chart(results):
    data = []
    for r in results:
        if r['config'] in ('A', 'B'):
            continue
        for c in delivered_claims(r):
            g = 'Faithful' if c['state'] in KEEP else 'Hallucinated' if c['state'] in BAD else 'Unresolved'
            data.append({'Config': r['config'], 'Group': g})
    if not data:
        return None
    df = pd.DataFrame(data).value_counts().reset_index(name='Claims')
    return alt.Chart(df).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y('Config:N', sort=[c for c in ALL_CONFIGS], title=None),
        x=alt.X('Claims:Q', title='Claims delivered to the user'),
        color=alt.Color('Group:N', scale=alt.Scale(domain=list(GROUP_COLOR), range=list(GROUP_COLOR.values())),
                        legend=alt.Legend(orient='bottom', title=None)),
        tooltip=['Config', 'Group', 'Claims']).properties(height=40 * len({d['Config'] for d in data}) + 40)


# ------------------------------------------------------------------ run
if run:
    results, by_cfg = [], {}
    summary_slot = st.empty()
    progress = st.progress(0.0, text='Retrieving evidence...')
    order = [c for c in ALL_CONFIGS if c in chosen]
    slots = {}
    for i in range(0, len(order), 2):
        cols = st.columns(2)
        for col, cfg in zip(cols, order[i:i + 2]):
            with col:
                slots[cfg] = st.empty()
                slots[cfg].markdown(f'<div class="waiting">⏳ <b>{cfg}</b> · {INFO[cfg][0]}<br>'
                                    '<small>waiting for its turn...</small></div>', unsafe_allow_html=True)

    def draw(cfg, final=False):
        with slots[cfg].container():
            card(by_cfg[cfg], by_cfg, final)

    try:
        for r in compare_question(question, configs=chosen):
            results.append(r)
            by_cfg[r['config']] = r
            progress.progress(len(results) / len(chosen),
                              text=f"Done: {', '.join(x['config'] for x in results)} ({len(results)}/{len(chosen)})")
            draw(r['config'])
            for sib, base in (('C', 'A'), ('D', 'B'), ('D-NLI', 'B')):  # a verifier run can now rate its sibling
                if r['config'] == sib and base in by_cfg:
                    draw(base)
    except Exception as e:
        progress.empty()
        st.error(f'Pipeline error: {e}')
        st.stop()
    progress.progress(1.0, text=f'All {len(results)} configurations done')
    for cfg in by_cfg:
        draw(cfg, final=True)
    results.sort(key=lambda r: ALL_CONFIGS.index(r['config']))
    with summary_slot.container():
        ranked = sorted(((rate(r, by_cfg)[0], r) for r in results), key=lambda t: -1 if t[0] is None else t[0],
                        reverse=True)
        best_score, best = ranked[0]
        if best_score is not None:
            ties = [r['config'] for s, r in ranked if s == best_score]
            st.markdown(f'<div class="winner">🏆 <b>Best answer: {", ".join(ties)}</b> · rated {best_score}/100 '
                        f'{stars(best_score)} ({grade(best_score)[1]})<br><small>{html.escape(rate(best, by_cfg)[2])}'
                        '</small></div>', unsafe_allow_html=True)
        st.subheader('📊 Side-by-side summary')
        left, right = st.columns([3, 2])
        with left:
            st.dataframe(summary_table(results, by_cfg), hide_index=True, use_container_width=True,
                         column_config={'Rating': st.column_config.ProgressColumn(
                             'Rating', min_value=0, max_value=100, format='%d')})
        with right:
            chart = rating_chart(results, by_cfg)
            if chart is not None:
                st.altair_chart(chart, use_container_width=True)
        chart = claim_chart(results)
        if chart is not None:
            st.markdown('**What each verifying configuration delivered**')
            st.altair_chart(chart, use_container_width=True)
        st.caption('Rating: see "How answers are rated" in the sidebar. Flagged hallucinated = delivered claims the '
                   'verifier labels Contradicted or Unsupported. Latency is wall-clock time for that configuration, '
                   'counting the shared steps it depends on.')
        st.divider()
    evid = {r['config']: r['evidence'] for r in results}
    with st.expander('📚 Retrieved evidence'):
        for label, cfg in (('Without KG (A, C)', 'A'), ('With KG facts (B, D, E, D-NLI, E-NLI)', 'B'), ('E-PG', 'E-PG')):
            if cfg in evid:
                st.markdown(f'**{label}**')
                for e in evid[cfg]:
                    st.markdown(f"`{e['chunk_id']}` ({e.get('source', '')}) {e['text'][:300]}")
