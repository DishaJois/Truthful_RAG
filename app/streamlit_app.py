"""DCAR-RAG demo: one question, every configuration, side by side.

    streamlit run app/streamlit_app.py

Results appear as each configuration finishes. Configurations share work
(one retrieval, one draft without and one with KG evidence), so comparing all
eight costs about as much as running three on their own.
"""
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
STATE_COLOR = {'SUPPORTED': 'blue', 'PARTIALLY_SUPPORTED': 'blue', 'CONTRADICTED': 'orange', 'UNSUPPORTED': 'orange',
               'CONFLICTING_EVIDENCE': 'violet', 'INSUFFICIENT_EVIDENCE': 'gray', 'UNSAFE_TO_ANSWER': 'red',
               'OUT_OF_SCOPE': 'gray', 'AMBIGUOUS_QUERY': 'gray'}
GROUP_COLOR = {'Faithful': '#257de0', 'Hallucinated': '#f47230', 'Unresolved': '#b4b4b4'}
SEVERITIES = ('major', 'moderate', 'minor', 'unknown')
SINGLE_EXAMPLES = ['Is it safe to co-administer Warfarin with Clarithromycin, or is there a known interaction?',
                   'Does Fluconazole interact with Sildenafil?',
                   'Can Ciprofloxacin be taken with Theophylline?']

st.set_page_config(page_title='DCAR-RAG: compare configurations', layout='wide')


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
st.sidebar.header('Configurations')
chosen = st.sidebar.multiselect('Compare', ALL_CONFIGS, default=list(ALL_CONFIGS),
                                format_func=lambda c: f'{c}: {INFO[c][0]}')
st.sidebar.caption('All eight share one retrieval and two drafts. On this laptop CPU a full comparison '
                   'takes several minutes; E-PG, A and B appear first.')
with st.sidebar.expander('What each configuration does'):
    for c in ALL_CONFIGS:
        st.markdown(f'**{c}: {INFO[c][0]}**  \n{INFO[c][1]}')

st.sidebar.header('Questions')
labels = ['(type your own)'] + [f"{q['qid']} · {q['type'].replace('_', ' ')}" for q in demos] + \
         [f'Single pair · {i + 1}' for i in range(len(SINGLE_EXAMPLES))]
pick = st.sidebar.selectbox('Multi-hop demo set', labels)
gold = None
default_q = ''
if pick.startswith('MH'):
    gold = next(q for q in demos if pick.startswith(q['qid']))
    default_q = gold['question']
elif pick.startswith('Single pair'):
    default_q = SINGLE_EXAMPLES[int(pick.split('·')[1]) - 1]

# ------------------------------------------------------------------ header
st.title('DCAR-RAG: one question, every configuration')
st.caption('Fully local drug-interaction QA with claim-level verification. Academic prototype, not medical advice.')
question = st.text_area('Question', value=default_q, height=80)

if gold:
    with st.expander('Gold answer for this demo question (from DDInter records)', expanded=True):
        st.markdown('\n'.join(f"- **{p['drugs'][0].title()} + {p['drugs'][1].title()}**: {p['severity']} "
                              f"(`{p['chunk_id']}`)" for p in gold['gold_pairs']))
        if gold['unknown_drugs']:
            st.markdown(f"- No evidence exists for **{', '.join(d.title() for d in gold['unknown_drugs'])}**: "
                        'a good answer makes no claim about it.')
        st.caption(gold['note'])

run = st.button('Compare configurations', type='primary', disabled=not (question.strip() and chosen))


# ------------------------------------------------------------------ scoring helpers
def delivered_claims(r):
    claims = [c for c in r['claims'] if c.get('reason') not in NON_CLAIM]
    if r['config'] in ('A', 'B') or r['abstained']:
        return []
    if r['config'] == 'C':
        return claims
    if r['config'] in ('E', 'E-NLI'):
        kept = {rep['original'] for rep in r['repairs'] if rep['action'] == 'keep'}
        return [c for c in claims if c['claim'] in kept]
    if r['config'] == 'E-PG':
        return claims
    return [c for c in claims if c['state'] in KEEP]


def sentences(text):
    return [s for s in re.split(r'(?<=[.!?])\s+', text or '') if s.strip()]


def score(r):
    out = {}
    if gold:
        ans = '' if r['abstained'] else r['answer']
        out['pairs'] = sum(bool(ans) and pair_correct(ans, p['drugs'], p['severity']) for p in gold['gold_pairs'])
        out['unknown_claims'] = sum(1 for s in sentences(r['answer']) for d in gold['unknown_drugs']
                                    if d in s.lower() and any(v in s.lower() for v in SEVERITIES))
    dl = delivered_claims(r)
    out['delivered'] = len(dl)
    out['flagged'] = sum(c['state'] in BAD for c in dl)
    out['verified'] = r['config'] not in ('A', 'B')
    return out


def card(r):
    s = score(r)
    with st.container(border=True):
        st.markdown(f"#### {r['config']} · {r['name']}")
        st.caption(r['description'])
        if r['abstained']:
            st.warning('Abstained')
        else:
            st.success('Answered')
        st.write(r['answer'])
        if s['verified']:
            st.markdown(f"⏱ **{r['latency_s']:.0f} s** · claims delivered **{s['delivered']}** · "
                        f"flagged hallucinated **{s['flagged']}**")
        else:
            st.markdown(f"⏱ **{r['latency_s']:.0f} s** · claims not verified")
        if gold:
            msg = f"Gold pairs correct: **{s['pairs']}/{len(gold['gold_pairs'])}**"
            if gold['unknown_drugs']:
                msg += ' · ' + ('claims about unknown drug: **%d**' % s['unknown_claims'])
            st.markdown(msg)
        claims = [c for c in r['claims'] if c.get('reason') not in NON_CLAIM]
        if claims:
            with st.expander(f'Claim verdicts ({len(claims)})'):
                kept = {id(c) for c in delivered_claims(r)}
                for c in claims:
                    tag = 'kept' if id(c) in kept else 'removed'
                    st.markdown(f":{STATE_COLOR.get(c['state'], 'gray')}[**{c['state']}**] {c['claim']}  \n"
                                f"<small>{tag} · {c.get('reason', '')[:140]}</small>", unsafe_allow_html=True)


def summary_table(results):
    rows = []
    for r in results:
        s = score(r)
        row = {'Config': f"{r['config']}: {r['name']}", 'Outcome': 'Abstained' if r['abstained'] else 'Answered'}
        if gold:
            row['Gold pairs correct'] = f"{s['pairs']}/{len(gold['gold_pairs'])}"
            if gold['unknown_drugs']:
                row['Claims about unknown drug'] = s['unknown_claims']
        row['Claims delivered'] = str(s['delivered']) if s['verified'] else '—'
        row['Flagged hallucinated'] = str(s['flagged']) if s['verified'] else '—'
        row['Latency (s)'] = r['latency_s']
        rows.append(row)
    return pd.DataFrame(rows)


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
    results = []
    summary_slot = st.empty()
    status = st.status('Running configurations...', expanded=False)
    order = [c for c in ALL_CONFIGS if c in chosen]
    slots = {}
    for i in range(0, len(order), 2):
        cols = st.columns(2)
        for col, cfg in zip(cols, order[i:i + 2]):
            with col:
                slots[cfg] = st.empty()
                slots[cfg].info(f'{cfg} · {INFO[cfg][0]}: waiting...')
    try:
        for r in compare_question(question, configs=chosen):
            results.append(r)
            status.update(label=f"Done: {', '.join(x['config'] for x in results)} ({len(results)}/{len(chosen)})")
            with slots[r['config']].container():
                card(r)
    except Exception as e:
        status.update(label='Pipeline error', state='error')
        st.error(f'Pipeline error: {e}')
        st.stop()
    status.update(label=f'All {len(results)} configurations done', state='complete')
    results.sort(key=lambda r: ALL_CONFIGS.index(r['config']))
    with summary_slot.container():
        st.subheader('Side-by-side summary')
        st.dataframe(summary_table(results), hide_index=True, use_container_width=True)
        chart = claim_chart(results)
        if chart is not None:
            st.altair_chart(chart, use_container_width=True)
        st.caption('Flagged hallucinated = delivered claims the verifier labels Contradicted or Unsupported. '
                   'A and B do not verify their claims. Latency is wall-clock time for that configuration, '
                   'counting the shared steps it depends on.')
    evid = {r['config']: r['evidence'] for r in results}
    with st.expander('Retrieved evidence'):
        for label, cfg in (('Without KG (A, C)', 'A'), ('With KG facts (B, D, E, D-NLI, E-NLI)', 'B'), ('E-PG', 'E-PG')):
            if cfg in evid:
                st.markdown(f'**{label}**')
                for e in evid[cfg]:
                    st.markdown(f"`{e['chunk_id']}` ({e.get('source', '')}) {e['text'][:300]}")
