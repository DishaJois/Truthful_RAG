import json
from collections import OrderedDict


def test_retrieve_blends_dense_and_bm25_scores(monkeypatch):
    import numpy as np
    from src.retrieval import retriever

    class FakeIndex:
        ntotal = 1

        def search(self, query_vector, pool_size):
            return np.array([[0.8]], dtype=np.float32), np.array([[0]], dtype=np.int64)

    class FakeModel:
        def encode(self, texts, **kwargs):
            if texts == ["query"]:
                return np.array([[1.0, 0.0]], dtype=np.float32)
            return np.array([[0.0, 1.0] for _ in texts], dtype=np.float32)

    class FakeBM25:
        def get_scores(self, tokens):
            return np.array([1.0, 2.0])

    chunks = {
        "dense": {"chunk_id": "dense", "text": "dense evidence", "source": "OpenFDA"},
        "sparse": {"chunk_id": "sparse", "text": "sparse evidence", "source": "OpenFDA"},
    }
    monkeypatch.setattr(retriever, "_ensure_loaded", lambda: None)
    monkeypatch.setattr(retriever, "_chunks_by_id", chunks)
    monkeypatch.setattr(retriever, "_chunk_ids", ["dense"])
    monkeypatch.setattr(retriever, "_index", FakeIndex())
    monkeypatch.setattr(retriever, "_bm25", FakeBM25())
    monkeypatch.setattr(retriever, "_bm25_chunk_ids", ["dense", "sparse"])
    monkeypatch.setattr(retriever, "_drug_to_cids", {})
    monkeypatch.setattr(retriever, "_retrieval_cache", OrderedDict())
    monkeypatch.setattr(retriever, "_model", FakeModel())
    monkeypatch.setattr(retriever, "_expanded_entities", lambda query: [])

    dense_first = retriever.retrieve("query", k=1, w_dense=1.0)
    sparse_first = retriever.retrieve("query", k=1, w_dense=0.0)

    assert dense_first[0]["chunk_id"] == "dense"
    assert sparse_first[0]["chunk_id"] == "sparse"


def test_tune_weights_uses_only_scored_tuning_questions(tmp_path, monkeypatch):
    from src.evaluation import tune_weights

    question_path = tmp_path / "questions.jsonl"
    rows = [
        {"qid": "tune", "question": "tune question", "gold_chunk_ids": ["c1"], "split": "tune"},
        {"qid": "heldout", "question": "heldout question", "gold_chunk_ids": ["c2"], "split": "heldout"},
        {"qid": "unanswerable", "question": "unanswerable question", "gold_chunk_ids": [], "split": "tune"},
    ]
    question_path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    calls = []

    def fake_retrieve(question, k, w_dense):
        calls.append((question, k, w_dense))
        return [{"chunk_id": "c1"}]

    monkeypatch.setattr(tune_weights, "retrieve", fake_retrieve)

    results = tune_weights.tune_w_dense(
        str(question_path),
        weights=(0.0, 0.6),
        k=1,
    )

    assert results == [
        {"w_dense": 0.0, "recall_at_k": 1.0, "n_questions": 1},
        {"w_dense": 0.6, "recall_at_k": 1.0, "n_questions": 1},
    ]
    assert calls == [
        ("tune question", 1, 0.0),
        ("tune question", 1, 0.6),
    ]


def test_canonical_gold_answers_only_claim_pair_and_severity():
    with open("data/eval/questions.jsonl", encoding="utf-8-sig") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]

    for row in rows:
        if row["type"] == "unanswerable":
            assert row["gold_answer"] == ""
            continue
        answer = row["gold_answer"].lower()
        assert answer.startswith("the source ddinter csv records a ")
        assert " interaction between " in answer
        assert not any(term in answer for term in (
            "avoidance",
            "specialist supervision",
            "dose adjustment",
            "clinical monitoring",
        ))


def test_pipeline_forwards_dense_weight(monkeypatch):
    from src.pipeline import pipeline

    calls = []

    def fake_retrieve(question, k, w_dense):
        calls.append((question, k, w_dense))
        return []

    monkeypatch.setattr(pipeline, "retrieve", fake_retrieve)
    monkeypatch.setattr(pipeline, "generate", lambda question, evidence: "answer")

    result = pipeline.run_pipeline("test question", "A", w_dense=0.4)

    assert calls == [("test question", 5, 0.4)]
    assert result["w_dense"] == 0.4
