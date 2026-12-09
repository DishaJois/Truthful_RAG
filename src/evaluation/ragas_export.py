"""Export held-out ablation logs to RAGAS input rows.

One JSONL per config under results/ragas/inputs/<cfg>.jsonl with
  user_input, response, retrieved_contexts, reference, qid, type
Contexts are the texts of the evidence chunks each run actually used.
Run with the project's Python; the RAGAS scorer (ragas_score.py) only
needs these files, so it can run in a separate Python environment.

    python -m src.evaluation.ragas_export A B D E E-PG
"""
import json
import sys
from pathlib import Path

RUNS = Path('results/runs/final_ablation')
OUT = Path('results/ragas/inputs')
CHUNKS = ['data/processed/chunks.jsonl']


def main(configs):
    rows = {c: [json.loads(l) for l in open(RUNS / f'{c}.jsonl', encoding='utf-8') if l.strip()] for c in configs}
    need = {cid for rs in rows.values() for r in rs for cid in r.get('evidence_ids', [])}
    text = {}
    for path in CHUNKS:
        with open(path, encoding='utf-8-sig') as f:
            for line in f:
                if '"chunk_id"' not in line:
                    continue
                cid = line.split('"chunk_id": "', 1)[1].split('"', 1)[0]
                if cid in need:
                    text[cid] = json.loads(line)['text']
    OUT.mkdir(parents=True, exist_ok=True)
    for c, rs in rows.items():
        with open(OUT / f'{c}.jsonl', 'w', encoding='utf-8') as f:
            for r in rs:
                f.write(json.dumps({
                    'qid': r['qid'], 'type': r['type'], 'config': c,
                    'user_input': r['question'],
                    'response': r['answer'],
                    'retrieved_contexts': [text[cid] for cid in r.get('evidence_ids', []) if cid in text],
                    'reference': r.get('gold_answer') or 'The available evidence does not answer this question.',
                    'abstained': r['abstained'],
                }, ensure_ascii=False) + '\n')
        print(f'{c}: {len(rs)} rows, contexts found {sum(1 for r in rs for cid in r.get("evidence_ids", []) if cid in text)}'
              f'/{sum(len(r.get("evidence_ids", [])) for r in rs)}')


if __name__ == '__main__':
    main(sys.argv[1:] or ['A', 'B', 'D', 'E', 'E-PG'])
