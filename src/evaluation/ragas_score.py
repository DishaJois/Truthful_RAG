"""Score exported ablation rows with RAGAS, using the local Llama 3.2 (3B) as judge.

Runs in the separate Python 3.12 environment (.venv-ragas), reading the files
written by ragas_export.py:

    .venv-ragas\\Scripts\\python.exe src\\evaluation\\ragas_score.py A B D E E-PG [--limit N]

Metrics (LLM-judged; no embedding model needed):
  faithfulness       share of answer statements supported by the retrieved contexts
                     (non-abstained answers only; an abstention has no statements)
  context_precision  are the contexts useful for the reference ranked first (answerable only)
  context_recall     share of the reference answer covered by the contexts (answerable only)
  factual_correctness  claim-level agreement of the answer with the reference (answerable, answered)
Judge = the same local model that wrote the answers, so scores may carry self-judging bias.
"""
import json
import math
import sys
import time
from pathlib import Path

from langchain_ollama import ChatOllama
from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics._context_precision import LLMContextPrecisionWithReference
from ragas.metrics._context_recall import LLMContextRecall
from ragas.metrics._factual_correctness import FactualCorrectness
from ragas.metrics._faithfulness import Faithfulness

IN = Path('results/ragas/inputs')
OUT = Path('results/ragas/scores')


def _mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return (sum(xs) / len(xs), len(xs)) if xs else (None, 0)


def score_config(cfg, llm, limit=None):
    rows = [json.loads(l) for l in open(IN / f'{cfg}.jsonl', encoding='utf-8') if l.strip()]
    if limit:
        rows = rows[:limit]
    run_cfg = RunConfig(timeout=900, max_retries=2, max_workers=1)
    out = {r['qid']: {'qid': r['qid'], 'type': r['type'], 'abstained': r['abstained']} for r in rows}

    def run(subset, metrics, cols):
        if not subset:
            return
        ds = EvaluationDataset.from_list([{k: r[k] for k in cols} for r in subset])
        res = evaluate(ds, metrics=metrics, llm=llm, run_config=run_cfg, show_progress=True,
                       raise_exceptions=False).to_pandas()
        for r, (_, rec) in zip(subset, res.iterrows()):
            for m in metrics:
                v = rec.get(m.name)
                out[r['qid']][m.name] = None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)

    answered = [r for r in rows if not r['abstained']]
    answerable = [r for r in rows if r['type'] != 'unanswerable']
    t0 = time.time()
    run(answered, [Faithfulness()], ['user_input', 'response', 'retrieved_contexts'])
    run(answerable, [LLMContextPrecisionWithReference(), LLMContextRecall()],
        ['user_input', 'retrieved_contexts', 'reference'])
    run([r for r in answerable if not r['abstained']], [FactualCorrectness(mode='f1')],
        ['user_input', 'response', 'reference'])
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f'{cfg}.jsonl', 'w', encoding='utf-8') as f:
        for v in out.values():
            f.write(json.dumps(v) + '\n')
    summ = {'config': cfg, 'questions': len(rows), 'minutes': round((time.time() - t0) / 60, 1)}
    for m in ('faithfulness', 'llm_context_precision_with_reference', 'context_recall', 'factual_correctness(mode=f1)'):
        mean, n = _mean([v.get(m) for v in out.values()])
        summ[m] = {'mean': None if mean is None else round(mean, 3), 'n': n}
    print(json.dumps(summ), flush=True)
    return summ


def main(argv):
    limit = None
    if '--limit' in argv:
        i = argv.index('--limit'); limit = int(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
    configs = argv or ['A', 'B', 'D', 'E', 'E-PG']
    llm = LangchainLLMWrapper(ChatOllama(model='llama3.2:3b', temperature=0, num_ctx=4096))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / ('summary_test.jsonl' if limit else 'summary.jsonl'), 'a', encoding='utf-8') as f:
        for cfg in configs:
            f.write(json.dumps(score_config(cfg, llm, limit)) + '\n')


if __name__ == '__main__':
    main(sys.argv[1:])
