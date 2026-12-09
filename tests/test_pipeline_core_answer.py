from src.pipeline import pipeline


def test_resolve_entities_matches_graph_names_and_aliases(monkeypatch):
    monkeypatch.setattr(pipeline, "_GRAPH_DRUG_NAMES", ("warfarin", "aspirin"))
    monkeypatch.setattr(pipeline, "ALIASES", {"coumadin": "warfarin"})
    monkeypatch.setattr(pipeline, "detect_entities", lambda question: ["clinicalm"])

    entities = pipeline._resolve_entities(
        "Does Coumadin interact with aspirin?",
        [],
    )

    assert entities == ["warfarin", "aspirin"]


def test_resolve_entities_prefers_exact_retrieved_drug_over_fuzzy_detector(monkeypatch):
    monkeypatch.setattr(pipeline, "_GRAPH_DRUG_NAMES", ("albuterol", "carvedilol"))
    monkeypatch.setattr(pipeline, "ALIASES", {})
    monkeypatch.setattr(pipeline, "detect_entities", lambda question: ["albuterol", "carvedilol"])

    entities = pipeline._resolve_entities(
        "Does Salbutamol interact with Carvedilol?",
        [
            {
                "drugs": ["salbutamol", "carvedilol"],
            },
        ],
    )

    assert entities == ["salbutamol", "carvedilol"]


def test_supported_core_fact_requires_exact_ddinter_pair_and_severity():
    evidence = [
        {
            "chunk_id": "wrong-pair",
            "source": "DDInter",
            "drugs": ["warfarin", "clopidogrel"],
            "text": (
                "DDInter reports an interaction between warfarin and clopidogrel "
                "with a severity rating of Major."
            ),
        },
        {
            "chunk_id": "pair-fact",
            "source": "DDInter",
            "drugs": ["aspirin", "warfarin"],
            "text": (
                "DDInter reports an interaction between warfarin and aspirin "
                "with a severity rating of Moderate."
            ),
        },
    ]

    fact = pipeline._supported_core_fact(["warfarin", "aspirin"], evidence)

    assert fact["evidence_id"] == "pair-fact"
    assert "moderate interaction" in fact["answer"]
    assert fact["answer"].endswith("[pair-fact]")


def test_core_fact_refuses_missing_or_conflicting_severity():
    evidence = [
        {
            "chunk_id": "major",
            "source": "DDInter",
            "drugs": ["warfarin", "aspirin"],
            "text": "Interaction with a severity rating of Major.",
        },
        {
            "chunk_id": "moderate",
            "source": "DDInter",
            "drugs": ["warfarin", "aspirin"],
            "text": "Interaction with a severity rating of Moderate.",
        },
    ]

    assert pipeline._supported_core_fact(["warfarin", "aspirin"], evidence) is None


def test_pipeline_returns_cited_core_fact_without_optional_generation(monkeypatch):
    evidence = [
        {
            "chunk_id": "dd_000001",
            "source": "DDInter",
            "drugs": ["warfarin", "aspirin"],
            "text": (
                "DDInter reports an interaction between warfarin and aspirin "
                "with a severity rating of Major."
            ),
            "score": 1.0,
        },
    ]
    monkeypatch.setattr(pipeline, "retrieve", lambda *args, **kwargs: evidence)
    monkeypatch.setattr(
        pipeline,
        "_resolve_entities",
        lambda question, retrieved: ["warfarin", "aspirin"],
    )
    monkeypatch.setattr(pipeline, "kg_lookup", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        pipeline,
        "generate",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("generation should be skipped")),
    )

    result = pipeline.run_pipeline("Does warfarin interact with aspirin?", "E-PG")

    assert result["answer"] == (
        "The source DDInter record reports a major interaction between "
        "warfarin and aspirin. [dd_000001]"
    )
    assert result["abstained"] is False
    assert result["claims"][0]["evidence_ids"] == ["dd_000001"]


def test_pipeline_abstains_without_exact_supported_fact(monkeypatch):
    evidence = [
        {
            "chunk_id": "unrelated",
            "source": "DDInter",
            "drugs": ["warfarin", "clopidogrel"],
            "text": "DDInter reports a Major interaction.",
            "score": 1.0,
        },
    ]
    monkeypatch.setattr(pipeline, "retrieve", lambda *args, **kwargs: evidence)
    monkeypatch.setattr(
        pipeline,
        "_resolve_entities",
        lambda question, retrieved: ["warfarin", "aspirin"],
    )
    monkeypatch.setattr(pipeline, "kg_lookup", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        pipeline,
        "generate",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("generation should be skipped")),
    )

    result = pipeline.run_pipeline("Does warfarin interact with aspirin?", "E-PG")

    assert result["abstained"] is True
    assert "exact pair-and-severity" in result["answer"]
