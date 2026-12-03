import json

from src.evaluation.metrics import recall_at_k
from src.retrieval.retriever import retrieve


def tune_w_dense(
    questions_path="data/eval/questions.jsonl",
    weights=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    k=5,
):
    rows = []
    with open(questions_path, encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") == "tune" and row.get("gold_chunk_ids"):
                rows.append(row)

    results = []
    for weight in weights:
        scores = []
        for row in rows:
            evidence = retrieve(row["question"], k=k, w_dense=weight)
            retrieved_ids = [item["chunk_id"] for item in evidence]
            scores.append(recall_at_k(retrieved_ids, row["gold_chunk_ids"], k=k))
        mean_recall = sum(scores) / len(scores) if scores else 0.0
        results.append({
            "w_dense": weight,
            "recall_at_k": round(mean_recall, 4),
            "n_questions": len(rows),
        })
    return results


if __name__ == "__main__":
    for result in tune_w_dense():
        print(result)
