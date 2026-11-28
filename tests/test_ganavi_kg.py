import csv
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
