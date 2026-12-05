import json

from src.evaluation import evaluate_answers


def test_score_answerable_checks_pair_severity_and_citations():
    question = {
        "qid": "q1",
        "question": "What is the interaction severity between warfarin and aspirin?",
        "gold_answer": (
            "The source DDInter CSV records a Major interaction between "
            "Warfarin and Aspirin."
        ),
        "gold_chunk_ids": ["dd_000001"],
        "type": "answerable",
    }
    result = {
        "answer": (
            "Warfarin and aspirin have a Major interaction [dd_000001]."
        ),
        "abstained": False,
        "evidence": [{"chunk_id": "dd_000001"}, {"chunk_id": "other"}],
        "claims": [],
        "latency_s": 1.0,
    }

    scored = evaluate_answers.score_result(question, result)

    assert scored["answer_correct"]
    assert scored["pair_correct"]
    assert scored["severity_correct"]
    assert scored["citations_valid"]
    assert scored["gold_evidence_retrieved"]
    assert scored["gold_evidence_cited"]


def test_score_pair_severity_ignores_other_pairs_in_answer():
    question = {
        "qid": "q1",
        "question": "What is the interaction severity?",
        "gold_answer": (
            "The source DDInter CSV records a Major interaction between "
            "Fluconazole and Nilotinib."
        ),
        "gold_chunk_ids": ["dd_000001"],
        "type": "answerable",
    }
    result = {
        "answer": (
            "Fluconazole and Nilotinib have a Major interaction [dd_000001]. "
            "Miconazole and Nilotinib have a Moderate interaction [dd_000002]."
        ),
        "abstained": False,
        "evidence": [{"chunk_id": "dd_000001"}, {"chunk_id": "dd_000002"}],
    }

    scored = evaluate_answers.score_result(question, result)

    assert scored["severity_correct"]
    assert scored["answer_correct"]


def test_score_pair_severity_accepts_unambiguous_followup_sentence():
    question = {
        "qid": "q1",
        "question": "What is the interaction severity?",
        "gold_answer": (
            "The source DDInter CSV records a Moderate interaction between "
            "Piroxicam and Defibrotide."
        ),
        "gold_chunk_ids": ["dd_000001"],
        "type": "tricky",
    }
    result = {
        "answer": (
            "Piroxicam and Defibrotide have a known interaction. "
            "The interaction is classified as Moderate."
        ),
        "abstained": False,
        "evidence": [{"chunk_id": "dd_000001"}],
    }

    scored = evaluate_answers.score_result(question, result)

    assert scored["severity_correct"]
    assert scored["answer_correct"]


def test_score_result_rejects_wrong_severity_and_unknown_citation():
    question = {
        "qid": "q2",
        "question": "What is the interaction severity?",
        "gold_answer": (
            "The source DDInter CSV records a Major interaction between "
            "Warfarin and Aspirin."
        ),
        "gold_chunk_ids": ["dd_000001"],
        "type": "tricky",
    }
    result = {
        "answer": "Warfarin and aspirin have a Moderate interaction [fake_chunk].",
        "abstained": False,
        "evidence": [{"chunk_id": "dd_000001"}],
    }

    scored = evaluate_answers.score_result(question, result)

    assert not scored["answer_correct"]
    assert scored["pair_correct"]
    assert not scored["severity_correct"]
    assert not scored["citations_valid"]
    assert not scored["gold_evidence_cited"]


def test_error_categories_identify_abstention_pair_claim_and_citation_issues():
    categories = evaluate_answers.error_categories(
        {
            "qid": "q1",
            "type": "answerable",
            "answer_correct": False,
            "abstained": False,
            "pair_correct": False,
            "severity_correct": False,
            "claim_states": [{"state": "UNSUPPORTED"}],
            "cited_ids": ["unknown"],
            "citations_valid": False,
        }
    )

    assert categories == [
        "wrong_pair",
        "unsupported_or_unresolved_claim",
        "invalid_citation",
    ]


def test_error_categories_report_false_abstention_separately():
    categories = evaluate_answers.error_categories(
        {
            "type": "tricky",
            "answer_correct": False,
            "abstained": True,
            "pair_correct": False,
            "severity_correct": False,
            "cited_ids": [],
        }
    )

    assert categories == ["false_abstention", "missing_citation"]


def test_score_unanswerable_requires_abstention():
    question = {
        "qid": "q3",
        "question": "Does unknown drug interact with warfarin?",
        "gold_answer": "",
        "gold_chunk_ids": [],
        "type": "unanswerable",
    }

    correct = evaluate_answers.score_result(
        question,
        {"answer": "The evidence does not say.", "evidence": [], "abstained": False},
    )
    incorrect = evaluate_answers.score_result(
        question,
        {"answer": "It interacts.", "evidence": [], "abstained": False},
    )

    assert correct["answer_correct"]
    assert correct["abstention_correct"]
    assert not incorrect["answer_correct"]
    assert not incorrect["abstention_correct"]


def test_summary_pair_metrics_exclude_abstained_answerable_questions():
    report = evaluate_answers.summarize(
        [
            {
                "type": "answerable",
                "answer_correct": True,
                "pair_correct": True,
                "severity_correct": True,
                "abstained": False,
                "abstention_correct": True,
                "cited_ids": [],
                "citations_valid": None,
                "gold_evidence_retrieved": True,
                "gold_evidence_cited": False,
                "latency_s": 1,
            },
            {
                "type": "tricky",
                "answer_correct": False,
                "pair_correct": True,
                "severity_correct": False,
                "abstained": True,
                "abstention_correct": False,
                "cited_ids": [],
                "citations_valid": None,
                "gold_evidence_retrieved": True,
                "gold_evidence_cited": False,
                "latency_s": 1,
            },
        ],
        "A",
        "heldout",
    )

    assert report["drug_pair_accuracy_on_answered"] == 1.0
    assert report["severity_accuracy_on_answered"] == 1.0
    assert report["abstained_answerable"] == 1
    assert report["answerable_accuracy"] == 0.5


def test_summary_reports_claim_support_and_evidence_linkage():
    report = evaluate_answers.summarize(
        [
            {
                "type": "answerable",
                "answer_correct": True,
                "pair_correct": True,
                "severity_correct": True,
                "abstained": False,
                "abstention_correct": True,
                "cited_ids": ["chunk-1"],
                "citations_valid": True,
                "evidence_ids": ["chunk-1", "chunk-2"],
                "gold_evidence_retrieved": True,
                "gold_evidence_cited": True,
                "claim_states": [
                    {
                        "state": "SUPPORTED",
                        "risk_level": "low",
                        "evidence_ids": ["chunk-1"],
                    },
                    {
                        "state": "UNSUPPORTED",
                        "risk_level": "high",
                        "evidence_ids": ["not-retrieved"],
                    },
                ],
                "latency_s": 1,
            },
        ],
        "E",
        "heldout",
    )

    assert report["claims_total"] == 2
    assert report["claim_state_counts"] == {"SUPPORTED": 1, "UNSUPPORTED": 1}
    assert report["claim_support_rate"] == 0.5
    assert report["non_supported_claim_rate"] == 0.5
    assert report["claim_evidence_coverage"] == 1.0
    assert report["valid_claim_evidence_references"] == 1
    assert report["claim_evidence_reference_validity"] == 0.5
    assert report["high_risk_claims"] == 1


def test_summary_excludes_adjudication_placeholders_from_claim_rates():
    report = evaluate_answers.summarize(
        [
            {
                "type": "unanswerable",
                "answer_correct": True,
                "pair_correct": None,
                "severity_correct": None,
                "abstained": True,
                "abstention_correct": True,
                "cited_ids": [],
                "citations_valid": None,
                "evidence_ids": [],
                "gold_evidence_retrieved": None,
                "gold_evidence_cited": None,
                "claim_states": [{
                    "state": "UNSUPPORTED",
                    "reason": "no claims to verify",
                    "claim": "question placeholder",
                }],
                "repairs": [],
                "latency_s": 1,
            },
        ],
        "E",
        "heldout",
    )

    assert report["claims_total"] == 0
    assert report["non_claim_adjudications"] == 1
    assert report["claim_support_rate"] is None


def test_rescore_saved_results_uses_pair_scoped_severity(tmp_path):
    question_path = tmp_path / "questions.jsonl"
    question = {
        "qid": "q1",
        "question": "What is the interaction severity?",
        "gold_answer": (
            "The source DDInter CSV records a Major interaction between "
            "Fluconazole and Nilotinib."
        ),
        "gold_chunk_ids": ["dd_000001"],
        "type": "answerable",
        "split": "heldout",
    }
    question_path.write_text(json.dumps(question) + "\n", encoding="utf-8")
    results_path = tmp_path / "results.jsonl"
    results_path.write_text(
        json.dumps({
            "qid": "q1",
            "config": "A",
            "w_dense": 0.6,
            "answer": (
                "Fluconazole and Nilotinib have a Major interaction [dd_000001]. "
                "Miconazole and Nilotinib have a Moderate interaction [dd_000002]."
            ),
            "abstained": False,
            "evidence_ids": ["dd_000001", "dd_000002"],
            "claim_states": [],
            "latency_s": 1.0,
        }) + "\n",
        encoding="utf-8",
    )

    report = evaluate_answers.rescore_saved_results(
        str(results_path),
        questions_path=str(question_path),
        summary_path=str(tmp_path / "summary.json"),
    )

    saved = json.loads(results_path.read_text(encoding="utf-8").splitlines()[0])
    assert report["answer_correct"] == 1
    assert saved["severity_correct"]


def test_evaluate_answers_resumes_completed_questions(tmp_path, monkeypatch):
    question_path = tmp_path / "questions.jsonl"
    questions = [
        {
            "qid": "q1",
            "question": "What is the interaction severity?",
            "gold_answer": (
                "The source DDInter CSV records a Major interaction between "
                "Warfarin and Aspirin."
            ),
            "gold_chunk_ids": ["dd_000001"],
            "type": "answerable",
            "split": "heldout",
        }
    ]
    question_path.write_text(
        "".join(json.dumps(question) + "\n" for question in questions),
        encoding="utf-8",
    )
    output = tmp_path / "results.jsonl"
    calls = []

    def fake_pipeline(question, config, w_dense):
        calls.append((question, config, w_dense))
        return {
            "answer": "Warfarin and aspirin have a Major interaction [dd_000001].",
            "abstained": False,
            "evidence": [{"chunk_id": "dd_000001"}],
            "claims": [],
            "latency_s": 0.1,
        }

    monkeypatch.setattr(evaluate_answers, "run_pipeline", fake_pipeline)

    first = evaluate_answers.evaluate_answers(
        questions_path=str(question_path),
        output=str(output),
        split="heldout",
    )
    second = evaluate_answers.evaluate_answers(
        questions_path=str(question_path),
        output=str(output),
        split="heldout",
    )

    assert len(calls) == 1
    assert first["answer_accuracy"] == 1.0
    assert first["gold_evidence_citation_recall"] == 1.0
    assert first["answerable_citation_coverage"] == 1.0
    assert second["questions"] == 1
