import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

from src.evaluation.metrics import is_abstained
from src.pipeline.pipeline import run_pipeline

SEVERITIES = {"major", "moderate", "minor", "unknown"}
SCORING_METHOD = "pair-scoped severity; answer-level abstention and citation checks"
GOLD_RE = re.compile(
    r"\brecords?\s+a\s+(major|moderate|minor|unknown)\s+interaction\s+between\s+(.+)\.\s*$",
    re.IGNORECASE,
)
CITATION_RE = re.compile(r"\[([^\[\]]+)\]")
SUPPORTED_CLAIM_STATES = {"SUPPORTED", "PARTIALLY_SUPPORTED"}
NON_SUPPORTED_CLAIM_STATES = {
    "CONTRADICTED",
    "CONFLICTING_EVIDENCE",
    "INSUFFICIENT_EVIDENCE",
    "UNSUPPORTED",
    "UNSAFE_TO_ANSWER",
    "AMBIGUOUS_QUERY",
}


def error_categories(row):
    if row.get("type") not in {"answerable", "tricky"} or row.get("answer_correct"):
        return []

    categories = []
    if row.get("abstained"):
        categories.append("false_abstention")
    elif row.get("pair_correct") is False:
        categories.append("wrong_pair")
    elif row.get("severity_correct") is False:
        categories.append("wrong_severity")
    if any(
        str(claim.get("state") or "").upper() in NON_SUPPORTED_CLAIM_STATES
        for claim in row.get("claim_states", [])
        if claim.get("reason") not in {"no claims to verify", "question-level check"}
    ):
        categories.append("unsupported_or_unresolved_claim")
    if row.get("cited_ids") and row.get("citations_valid") is not True:
        categories.append("invalid_citation")
    elif not row.get("cited_ids"):
        categories.append("missing_citation")
    return categories


def _tokens(text):
    return re.findall(r"\b\w+\b", str(text).lower())


def _contains_phrase(text, phrase):
    tokens = _tokens(text)
    target = _tokens(phrase)
    return bool(target) and any(
        tokens[index:index + len(target)] == target
        for index in range(len(tokens) - len(target) + 1)
    )


def expected_fact(gold_answer):
    match = GOLD_RE.search(gold_answer or "")
    if not match:
        return None
    pair = match.group(2).rsplit(" and ", 1)
    if len(pair) != 2 or not all(part.strip() for part in pair):
        raise ValueError(f"Unable to parse gold drug pair: {gold_answer}")
    return {
        "severity": match.group(1).lower(),
        "drugs": [part.strip().rstrip(".") for part in pair],
    }


def _pair_severity_correct(answer, drugs, expected_severity):
    relevant_sentences = re.split(r"(?<=[.!?])\s+", answer)
    for sentence in relevant_sentences:
        if all(_contains_phrase(sentence, drug) for drug in drugs):
            severities = set(_tokens(sentence)) & SEVERITIES
            if expected_severity in severities and len(severities) == 1:
                return True
    answer_severities = set(_tokens(answer)) & SEVERITIES
    return (
        all(_contains_phrase(answer, drug) for drug in drugs)
        and answer_severities == {expected_severity}
    )


def score_result(question, result):
    answer = str(result.get("answer") or "")
    evidence_ids = {
        str(item["chunk_id"])
        for item in result.get("evidence", [])
        if item.get("chunk_id")
    }
    cited_ids = [citation.strip() for citation in CITATION_RE.findall(answer)]
    valid_citations = bool(cited_ids) and all(
        citation in evidence_ids for citation in cited_ids
    )
    abstained = is_abstained(result)
    question_type = str(question.get("type") or "").lower()
    gold_ids = set(question.get("gold_chunk_ids") or [])
    fact = expected_fact(question.get("gold_answer", ""))

    if question_type == "unanswerable":
        answer_correct = abstained
        pair_correct = None
        severity_correct = None
        gold_evidence_retrieved = None
        gold_evidence_cited = None
    else:
        if fact is None:
            raise ValueError(
                f"Answerable question {question.get('qid')} has an unrecognized gold answer"
            )
        pair_correct = all(_contains_phrase(answer, drug) for drug in fact["drugs"])
        severity_correct = _pair_severity_correct(
            answer,
            fact["drugs"],
            fact["severity"],
        )
        answer_correct = pair_correct and severity_correct and not abstained
        gold_evidence_retrieved = bool(gold_ids & evidence_ids)
        gold_evidence_cited = bool(gold_ids & set(cited_ids))

    scored = {
        "qid": question.get("qid"),
        "type": question_type,
        "question": question["question"],
        "gold_answer": question.get("gold_answer", ""),
        "expected_fact": fact,
        "generated_answer": str(result.get("generated_answer") or ""),
        "answer": answer,
        "answer_correct": answer_correct,
        "pair_correct": pair_correct,
        "severity_correct": severity_correct,
        "abstained": abstained,
        "abstention_correct": abstained if question_type == "unanswerable" else not abstained,
        "evidence_ids": sorted(evidence_ids),
        "gold_evidence_retrieved": gold_evidence_retrieved,
        "cited_ids": cited_ids,
        "citations_valid": valid_citations if cited_ids else None,
        "gold_evidence_cited": gold_evidence_cited,
        "claim_states": result.get("claims", []),
        "repairs": result.get("repairs", []),
        "latency_s": result.get("latency_s"),
    }
    scored["error_categories"] = error_categories(scored)
    return scored


def summarize(results, config, split):
    answerable = [row for row in results if row["type"] in {"answerable", "tricky"}]
    unanswerable = [row for row in results if row["type"] == "unanswerable"]
    cited = [row for row in results if row["cited_ids"]]
    answerable_responses = [row for row in answerable if not row["abstained"]]
    abstentions = [row for row in results if row["abstained"]]
    latencies = [
        float(row["latency_s"])
        for row in results
        if row.get("latency_s") is not None
    ]
    all_claim_assessments = [
        claim
        for row in results
        for claim in row.get("claim_states", [])
    ]
    claims = [
        claim
        for claim in all_claim_assessments
        if claim.get("reason") not in {"no claims to verify", "question-level check"}
    ]
    repairs = [
        repair
        for row in results
        for repair in row.get("repairs", [])
    ]
    repair_action_counts = Counter(
        str(repair.get("action") or "unknown")
        for repair in repairs
    )
    error_category_counts = Counter(
        category
        for row in results
        for category in row.get("error_categories", error_categories(row))
    )
    error_category_qids = {
        category: sorted(
            row.get("qid")
            for row in results
            if row.get("qid") is not None
            and category in row.get("error_categories", error_categories(row))
        )
        for category in sorted(error_category_counts)
    }
    claim_state_counts = Counter(
        str(claim.get("state") or "MISSING").upper()
        for claim in claims
    )
    claims_with_evidence = [
        claim for claim in claims if claim.get("evidence_ids")
    ]
    claim_evidence_references = [
        (row, claim, evidence_id)
        for row in results
        for claim in row.get("claim_states", [])
        if claim.get("reason") not in {"no claims to verify", "question-level check"}
        for evidence_id in claim.get("evidence_ids", [])
    ]
    valid_claim_evidence = sum(
        evidence_id in set(row.get("evidence_ids", []))
        for row, _, evidence_id in claim_evidence_references
    )

    def rate(numerator, denominator):
        return round(numerator / denominator, 4) if denominator else None

    correct = sum(row["answer_correct"] for row in results)
    return {
        "scoring_method": SCORING_METHOD,
        "config": config,
        "split": split,
        "questions": len(results),
        "answer_correct": correct,
        "answer_accuracy": rate(correct, len(results)),
        "answerable_questions": len(answerable),
        "answerable_correct": sum(row["answer_correct"] for row in answerable),
        "answerable_accuracy": rate(
            sum(row["answer_correct"] for row in answerable), len(answerable)
        ),
        "answerable_error_category_counts": dict(sorted(error_category_counts.items())),
        "answerable_error_category_qids": error_category_qids,
        "drug_pair_accuracy_on_answered": rate(
            sum(row["pair_correct"] is True for row in answerable_responses),
            len(answerable_responses),
        ),
        "severity_accuracy_on_answered": rate(
            sum(row["severity_correct"] is True for row in answerable_responses),
            len(answerable_responses),
        ),
        "abstained_answerable": sum(row["abstained"] for row in answerable),
        "unanswerable_questions": len(unanswerable),
        "correct_unanswerable_abstentions": sum(
            row["abstention_correct"] for row in unanswerable
        ),
        "unanswerable_abstention_recall": rate(
            sum(row["abstention_correct"] for row in unanswerable),
            len(unanswerable),
        ),
        "answerable_coverage": rate(
            sum(not row["abstained"] for row in answerable), len(answerable)
        ),
        "abstention_precision": rate(
            sum(row["type"] == "unanswerable" for row in abstentions),
            len(abstentions),
        ),
        "valid_citations": sum(row["citations_valid"] is True for row in cited),
        "answers_with_citations": len(cited),
        "citation_validity": rate(
            sum(row["citations_valid"] is True for row in cited), len(cited)
        ),
        "answerable_citation_coverage": rate(
            sum(bool(row["cited_ids"]) for row in answerable_responses),
            len(answerable_responses),
        ),
        "gold_evidence_retrieved": sum(
            row["gold_evidence_retrieved"] is True for row in answerable
        ),
        "gold_evidence_retrieval_recall": rate(
            sum(row["gold_evidence_retrieved"] is True for row in answerable),
            len(answerable),
        ),
        "gold_evidence_cited": sum(
            row["gold_evidence_cited"] is True for row in answerable
        ),
        "gold_evidence_citation_recall": rate(
            sum(row["gold_evidence_cited"] is True for row in answerable),
            len(answerable),
        ),
        "claims_total": len(claims),
        "non_claim_adjudications": len(all_claim_assessments) - len(claims),
        "claim_state_counts": dict(sorted(claim_state_counts.items())),
        "claim_support_rate": rate(
            sum(
                str(claim.get("state") or "").upper() in SUPPORTED_CLAIM_STATES
                for claim in claims
            ),
            len(claims),
        ),
        "non_supported_claim_rate": rate(
            sum(
                str(claim.get("state") or "").upper() in NON_SUPPORTED_CLAIM_STATES
                for claim in claims
            ),
            len(claims),
        ),
        "claims_with_evidence_ids": len(claims_with_evidence),
        "claim_evidence_coverage": rate(
            len(claims_with_evidence),
            len(claims),
        ),
        "claim_evidence_references": len(claim_evidence_references),
        "valid_claim_evidence_references": valid_claim_evidence,
        "claim_evidence_reference_validity": rate(
            valid_claim_evidence,
            len(claim_evidence_references),
        ),
        "high_risk_claims": sum(
            str(claim.get("risk_level") or "").lower() == "high"
            for claim in claims
        ),
        "high_risk_unsafe_or_contradicted": sum(
            str(claim.get("risk_level") or "").lower() == "high"
            and str(claim.get("state") or "").upper()
            in {"UNSAFE_TO_ANSWER", "CONTRADICTED"}
            for claim in claims
        ),
        "repairs_total": len(repairs),
        "repair_action_counts": dict(sorted(repair_action_counts.items())),
        "mean_latency_s": round(statistics.mean(latencies), 2) if latencies else None,
    }


def rescore_saved_results(
    results_path,
    questions_path="data/eval/questions.jsonl",
    split="heldout",
    summary_path=None,
):
    questions = _load_questions(questions_path, split)
    questions_by_id = {row["qid"]: row for row in questions}
    result_path = Path(results_path)
    with result_path.open(encoding="utf-8-sig") as handle:
        saved = [json.loads(line) for line in handle if line.strip()]

    rescored = []
    for row in saved:
        question = questions_by_id.get(row.get("qid"))
        if question is None:
            raise ValueError(f"Result qid {row.get('qid')} is not in split {split!r}")
        updated = score_result(
            question,
            {
                "answer": row.get("answer", ""),
                "generated_answer": row.get("generated_answer", ""),
                "abstained": row.get("abstained", False),
                "evidence": [{"chunk_id": chunk_id} for chunk_id in row.get("evidence_ids", [])],
                "claims": row.get("claim_states", []),
                "repairs": row.get("repairs", []),
                "latency_s": row.get("latency_s"),
            },
        )
        updated["config"] = row.get("config")
        updated["w_dense"] = row.get("w_dense")
        rescored.append(updated)

    temp_path = result_path.with_suffix(result_path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        for row in rescored:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp_path.replace(result_path)

    config = rescored[0]["config"] if rescored else "unknown"
    report = summarize(rescored, config, split)
    if summary_path:
        summary_output = Path(summary_path)
        summary_output.parent.mkdir(parents=True, exist_ok=True)
        with summary_output.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
    return report


def _load_questions(path, split):
    rows = []
    with Path(path).open(encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                question = json.loads(line)
                if question.get("split") == split:
                    rows.append(question)
    return rows


def _load_completed(path, config):
    completed = {}
    if not path.exists():
        return completed
    with path.open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("config") != config:
                raise ValueError(
                    f"{path}:{line_number} has config {row.get('config')!r}, "
                    f"expected {config!r}"
                )
            qid = row.get("qid")
            if not qid or qid in completed:
                raise ValueError(f"{path}:{line_number} has a missing or duplicate qid")
            completed[qid] = row
    return completed


def evaluate_answers(
    questions_path="data/eval/questions.jsonl",
    split="heldout",
    config="A",
    output="results/heldout_answers_A.jsonl",
    summary_path=None,
    w_dense=0.6,
    max_questions=None,
):
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    questions = _load_questions(questions_path, split)
    if max_questions is not None:
        if max_questions < 1:
            raise ValueError("max_questions must be at least one")
        questions = questions[:max_questions]

    completed = _load_completed(output_path, config)
    for question in questions:
        qid = question.get("qid")
        if qid in completed:
            continue
        pipeline_result = run_pipeline(
            question["question"],
            config,
            w_dense=w_dense,
        )
        scored = score_result(question, pipeline_result)
        scored["config"] = config
        scored["w_dense"] = w_dense
        with output_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(scored, ensure_ascii=False) + "\n")
            handle.flush()
        completed[qid] = scored
        print(
            f"{len(completed)}/{len(questions)} {qid}: "
            f"correct={scored['answer_correct']} "
            f"abstained={scored['abstained']} "
            f"latency={scored['latency_s']}s",
            flush=True,
        )

    ordered_results = [completed[row["qid"]] for row in questions if row["qid"] in completed]
    report = summarize(ordered_results, config, split)
    if summary_path:
        summary_output = Path(summary_path)
        summary_output.parent.mkdir(parents=True, exist_ok=True)
        with summary_output.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate generated answers on a question split.")
    parser.add_argument("--questions", default="data/eval/questions.jsonl")
    parser.add_argument("--split", default="heldout")
    parser.add_argument("--config", default="A")
    parser.add_argument("--output", default="results/heldout_answers_A.jsonl")
    parser.add_argument("--summary", default="results/heldout_answers_A_summary.json")
    parser.add_argument("--w-dense", type=float, default=0.6)
    parser.add_argument("--max-questions", type=int)
    parser.add_argument("--rescore-existing", action="store_true")
    args = parser.parse_args()
    if args.rescore_existing:
        summary = rescore_saved_results(
            results_path=args.output,
            questions_path=args.questions,
            split=args.split,
            summary_path=args.summary,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        raise SystemExit(0)
    summary = evaluate_answers(
        questions_path=args.questions,
        split=args.split,
        config=args.config,
        output=args.output,
        summary_path=args.summary,
        w_dense=args.w_dense,
        max_questions=args.max_questions,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
