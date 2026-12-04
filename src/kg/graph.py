import json
import os
import pickle

import networkx as nx
import pandas as pd

from src.data.openfda_process import build_term_trie, load_heldout, match_trie
from src.kg.build_kg import CHUNK_SOURCES

CSV = "data/kg/triples.csv"
CACHE = "data/kg/graph.pkl"
CHUNK_IDS = "data/processed/chunk_ids.json"
HELDOUT = build_term_trie(
    load_heldout("docs/heldout_drugs.txt", "docs/heldout_drug_aliases.txt")
)


def _chunk_filters(referenced_chunk_ids):
    valid_chunk_ids = None
    if os.path.exists(CHUNK_IDS):
        with open(CHUNK_IDS, encoding="utf-8-sig") as handle:
            valid_chunk_ids = {str(chunk_id) for chunk_id in json.load(handle)}

    discovered_chunk_ids = set()
    heldout_chunk_ids = set()
    found_chunk_file = False
    for chunk_path in CHUNK_SOURCES:
        if not os.path.exists(chunk_path):
            continue
        found_chunk_file = True
        with open(chunk_path, encoding="utf-8-sig") as handle:
            for line in handle:
                if not line.strip():
                    continue
                chunk = json.loads(line)
                chunk_id = str(chunk["chunk_id"])
                discovered_chunk_ids.add(chunk_id)
                if (
                    chunk_id in referenced_chunk_ids
                    and match_trie(str(chunk.get("text", "")), HELDOUT)
                ):
                    heldout_chunk_ids.add(chunk_id)

    if valid_chunk_ids is None and found_chunk_file:
        valid_chunk_ids = discovered_chunk_ids
    return valid_chunk_ids, heldout_chunk_ids


def _load(csv_path=CSV, cache_path=CACHE):
    if (
        os.path.exists(cache_path)
        and os.path.getmtime(cache_path) >= os.path.getmtime(csv_path)
        and os.path.getmtime(cache_path) >= os.path.getmtime(__file__)
    ):
        with open(cache_path, "rb") as handle:
            return pickle.load(handle)

    frame = pd.read_csv(csv_path, encoding="utf-8-sig")
    referenced_chunk_ids = set(frame["chunk_id"].dropna().astype(str))
    valid_chunk_ids, heldout_chunk_ids = _chunk_filters(referenced_chunk_ids)
    graph = nx.MultiDiGraph()

    for row in frame.itertuples(index=False):
        subject = str(row.subject).lower().strip()
        object_name = str(row.object).lower().strip()
        chunk_id = str(row.chunk_id).strip()
        source = str(getattr(row, "source", "")).strip()
        relation = str(row.relation).lower().strip()
        severity = str(getattr(row, "severity", "unspecified")).lower().strip()

        if valid_chunk_ids is not None and chunk_id not in valid_chunk_ids:
            continue
        if chunk_id in heldout_chunk_ids:
            continue
        if match_trie(subject, HELDOUT) or match_trie(object_name, HELDOUT):
            continue

        graph.add_edge(
            subject,
            object_name,
            key=(source, chunk_id),
            relation=relation,
            chunk_id=chunk_id,
            source=source,
            severity=severity,
        )

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "wb") as handle:
        pickle.dump(graph, handle)
    return graph


def _lookup(graph, entities, max_hops=1, max_edges=20):
    ents = [str(entity).lower() for entity in entities]
    frontier = {entity for entity in ents if entity in graph}
    visited = set(frontier)
    edges = []
    seen = set()

    for _ in range(max_hops):
        following = set()
        for node in frontier:
            incident = list(graph.out_edges(node, data=True)) + list(graph.in_edges(node, data=True))
            for subject, object_name, data in incident:
                key = (
                    subject,
                    object_name,
                    data.get("source", ""),
                    data["chunk_id"],
                )
                if key in seen:
                    continue
                seen.add(key)
                edges.append({
                    "subject": subject,
                    "relation": data["relation"],
                    "object": object_name,
                    "chunk_id": data["chunk_id"],
                    "source": data.get("source", ""),
                    "severity": data.get("severity", "unspecified"),
                })
                following.update((subject, object_name))
        frontier = following - visited
        visited |= frontier

    pair = [
        edge for edge in edges
        if edge["subject"] in ents and edge["object"] in ents
    ]
    rest = [edge for edge in edges if edge not in pair]
    return (pair + rest)[:max_edges]


G = _load()


def kg_lookup(entities, max_hops=1, max_edges=20):
    return _lookup(G, entities, max_hops=max_hops, max_edges=max_edges)
