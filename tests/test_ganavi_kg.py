import csv
import json
import os


def test_load_triples_detects_csv_content_in_jsonl_named_file(tmp_path):
    from src.kg.build_kg import load_triples

    source = tmp_path / "triples.jsonl"
    source.write_text(
        "subject,relation,object,chunk_id,source\n"
        "Warfarin,INTERACTS_WITH,Aspirin,dd_000001,openFDA\n",
        encoding="utf-8",
    )

    rows, loaded_path = load_triples(source)

    assert loaded_path == str(source)
    assert rows == [{
        "subject": "warfarin",
        "relation": "interacts_with",
        "object": "aspirin",
        "chunk_id": "dd_000001",
        "source": "openFDA",
    }]


def test_build_kg_merges_sources_and_deduplicates_by_provenance(tmp_path, monkeypatch):
    from src.kg import build_kg

    openfda = tmp_path / "openfda.csv"
    ddinter = tmp_path / "ddinter.csv"
    output = tmp_path / "unified.csv"
    openfda.write_text(
        "subject,relation,object,chunk_id,source\n"
        "warfarin,interacts_with,aspirin,shared,openFDA\n"
        "warfarin,contraindicated_with,aspirin,shared,openFDA\n",
        encoding="utf-8",
    )
    ddinter.write_text(
        "subject,relation,object,chunk_id,source\n"
        "warfarin,interacts_with_major,aspirin,shared,DDInter\n"
        "warfarin,interacts_with_unknown,aspirin,dd_2,DDInter\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(build_kg, "load_chunks", lambda: {"shared": "", "dd_2": ""})

    build_kg.build_kg(
        source_path=str(openfda),
        output=str(output),
        additional_sources=[str(ddinter)],
    )

    with output.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [(row["source"], row["relation"], row["severity"]) for row in rows] == [
        ("openFDA", "interacts_with", "unspecified"),
        ("DDInter", "interacts_with_major", "major"),
        ("DDInter", "interacts_with_unknown", "unknown"),
    ]


def test_kg_filter_preserves_ddinter_and_limits_openfda_to_valid_section(tmp_path, monkeypatch):
    from src.kg import kg_filter

    chunks = tmp_path / "chunks.jsonl"
    chunks.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {"chunk_id": "fda_interactions", "doc_id": "openFDA:set:drug_interactions"},
                {"chunk_id": "fda_warnings", "doc_id": "openFDA:set:warnings"},
                {"chunk_id": "dd_major", "doc_id": "DDInter:set"},
            ]
        ),
        encoding="utf-8",
    )
    source = tmp_path / "source.csv"
    source.write_text(
        "subject,relation,object,chunk_id,source,severity\n"
        "warfarin,interacts_with,aspirin,fda_interactions,openFDA,unspecified\n"
        "warfarin,interacts_with,aspirin,fda_warnings,openFDA,unspecified\n"
        "warfarin,interacts_with,control,fda_interactions,openFDA,unspecified\n"
        "novel-a,interacts_with_major,novel-b,dd_major,DDInter,major\n"
        "novel-a,interacts_with_unknown,novel-b,dd_major,DDInter,unknown\n",
        encoding="utf-8",
    )
    dictionary = tmp_path / "drugs.json"
    dictionary.write_text(json.dumps(["warfarin", "aspirin"]), encoding="utf-8")
    output = tmp_path / "filtered.csv"

    monkeypatch.setattr(kg_filter, "CHUNK_SOURCES", (str(chunks),))
    monkeypatch.setattr(kg_filter, "DRUG_DICTIONARY", str(dictionary))
    kg_filter.kg_filter(str(source), str(output))

    with output.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [(row["source"], row["severity"]) for row in rows] == [
        ("openFDA", "unspecified"),
        ("DDInter", "major"),
    ]


def test_graph_lookup_preserves_provenance_severity_and_excludes_heldout_evidence(
    tmp_path, monkeypatch
):
    from src.kg import graph

    triples = tmp_path / "triples.csv"
    triples.write_text(
        "subject,relation,object,chunk_id,source,severity\n"
        "warfarin,interacts_with,aspirin,fda_1,openFDA,unspecified\n"
        "warfarin,interacts_with_major,aspirin,dd_1,DDInter,major\n"
        "warfarin,interacts_with_unknown,aspirin,dd_hold,DDInter,unknown\n",
        encoding="utf-8",
    )
    chunks = tmp_path / "chunks.jsonl"
    chunks.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {"chunk_id": "fda_1", "text": "Warfarin and aspirin interaction."},
                {"chunk_id": "dd_1", "text": "Warfarin and aspirin interaction."},
                {"chunk_id": "dd_hold", "text": "Metformin and aspirin interaction."},
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(graph, "CHUNK_SOURCES", (str(chunks),))
    monkeypatch.setattr(graph, "CHUNK_IDS", str(tmp_path / "missing_chunk_ids.json"))

    loaded = graph._load(str(triples), str(tmp_path / "graph.pkl"))
    edges = graph._lookup(loaded, ["warfarin", "aspirin"])

    assert {(edge["source"], edge["severity"]) for edge in edges} == {
        ("openFDA", "unspecified"),
        ("DDInter", "major"),
    }


def test_show_sample_is_seeded_and_includes_source_evidence(tmp_path, monkeypatch):
    from src.kg import show_sample

    source = tmp_path / "triples.csv"
    source.write_text(
        "subject,relation,object,chunk_id,source,severity\n"
        "warfarin,interacts_with,aspirin,c1,openFDA,unspecified\n"
        "warfarin,interacts_with_major,aspirin,c2,DDInter,major\n"
        "warfarin,interacts_with_minor,aspirin,c3,DDInter,minor\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        show_sample,
        "load_chunks",
        lambda: {"c1": "OpenFDA supporting passage", "c2": "DDInter major passage", "c3": "DDInter minor passage"},
    )
    output = tmp_path / "sample.csv"

    show_sample.show_sample(str(source), count=2, seed=42, output=str(output))
    with output.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert all(row["evidence"] and row["supported"] == "" for row in rows)

    first_sample = [(row["subject"], row["chunk_id"]) for row in rows]
    show_sample.show_sample(str(source), count=2, seed=42, output=str(output))
    with output.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [(row["subject"], row["chunk_id"]) for row in rows] == first_sample


def test_filtered_triples_file_exists_and_resolves():
    triples = "data/kg/triples.csv"
    assert os.path.exists(triples)
    from src.kg.build_kg import load_chunks
    chunk_ids = set(load_chunks())

    with open(triples, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    assert all(row["chunk_id"] in chunk_ids for row in rows)


def test_graph_lookup_prioritizes_pair_edges():
    from src.kg.graph import kg_lookup
    edges = kg_lookup(["warfarin", "aspirin"])
    assert edges
    pair_edges = [
        edge for edge in edges
        if edge["subject"] in {"warfarin", "aspirin"}
        and edge["object"] in {"warfarin", "aspirin"}
    ]
    assert pair_edges == edges[:len(pair_edges)]
