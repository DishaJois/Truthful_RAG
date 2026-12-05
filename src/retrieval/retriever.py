import json
import os
import re
from collections import OrderedDict, defaultdict
import numpy as np
import faiss
from sklearn.feature_extraction.text import CountVectorizer
from sentence_transformers import SentenceTransformer
from src.retrieval.entities import detect_entities

INDEX_PATH = "data/processed/faiss.index"
IDS_PATH = "data/processed/chunk_ids.json"
CHUNKS_PATH = "data/processed/chunks.jsonl"

SYNONYMS = {
    "aspirin": "acetylsalicylic acid",
    "acetylsalicylic acid": "aspirin",
    "acetaminophen": "paracetamol",
    "paracetamol": "acetaminophen",
}

_index = None
_chunk_ids = None
_chunks_by_id = None
_drug_to_cids = None
_bm25 = None
_bm25_chunk_ids = None
_retrieval_cache = OrderedDict()
_model = None


class _SparseBM25:
    def __init__(self, texts):
        self.vectorizer = CountVectorizer(
            token_pattern=r"(?u)\b[a-z0-9]+\b",
            dtype=np.float32,
        )
        self.matrix = self.vectorizer.fit_transform(texts).tocsc()
        self.document_lengths = np.asarray(self.matrix.sum(axis=1)).ravel()
        self.average_length = float(self.document_lengths.mean()) or 1.0
        document_count = self.matrix.shape[0]
        document_frequency = np.diff(self.matrix.indptr)
        idf = np.log(document_count - document_frequency + 0.5) - np.log(document_frequency + 0.5)
        average_idf = float(idf.mean()) if len(idf) else 0.0
        idf[idf < 0] = 0.25 * average_idf
        self.idf = idf

    def get_scores(self, tokens):
        scores = np.zeros(self.matrix.shape[0], dtype=np.float32)
        for token in tokens:
            term_index = self.vectorizer.vocabulary_.get(token)
            if term_index is None:
                continue
            start, end = self.matrix.indptr[term_index:term_index + 2]
            document_ids = self.matrix.indices[start:end]
            term_frequencies = self.matrix.data[start:end]
            normalization = term_frequencies + 1.5 * (
                1.0 - 0.75 + 0.75 * self.document_lengths[document_ids] / self.average_length
            )
            scores[document_ids] += (
                self.idf[term_index] * term_frequencies * 2.5 / normalization
            )
        return scores


def _tokenize(text):
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def get_embedder():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model

def _ensure_loaded():
    global _index, _chunk_ids, _chunks_by_id, _drug_to_cids, _bm25, _bm25_chunk_ids
    if _chunks_by_id is None:
        _chunks_by_id = {}
        _drug_to_cids = defaultdict(list)
        if os.path.exists(CHUNKS_PATH):
            with open(CHUNKS_PATH, "r", encoding="utf-8-sig") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    cid = rec["chunk_id"]
                    _chunks_by_id[cid] = rec
                    for d in rec.get("drugs", []):
                        _drug_to_cids[d.lower()].append(cid)
    if _bm25 is None and _chunks_by_id:
        _bm25_chunk_ids = list(_chunks_by_id)
        _bm25 = _SparseBM25(
            _chunks_by_id[cid].get("text", "")
            for cid in _bm25_chunk_ids
        )
    if _index is None and os.path.exists(INDEX_PATH) and os.path.exists(IDS_PATH):
        _index = faiss.read_index(INDEX_PATH)
        with open(IDS_PATH, "r", encoding="utf-8-sig") as f:
            _chunk_ids = json.load(f)
    get_embedder()

def get_chunk(chunk_id):
    _ensure_loaded()
    rec = _chunks_by_id.get(chunk_id)
    if rec:
        return {
            "chunk_id": rec["chunk_id"],
            "text": rec["text"],
            "source": rec.get("source", "unknown"),
            "drugs": rec.get("drugs", []),
        }
    return None

def _expanded_entities(query):
    base = detect_entities(query)
    out = []
    for e in base:
        if e not in out:
            out.append(e)
        syn = SYNONYMS.get(e)
        if syn and syn not in out:
            out.append(syn)
    return out

def retrieve(query, k=5, ddi_cap=2, w_dense=0.6):
    w_dense = max(0.0, min(1.0, float(w_dense)))
    w_bm25 = 1.0 - w_dense
    _ensure_loaded()
    if _index is None or not _chunk_ids:
        return []

    if k <= 0:
        return []

    cache_key = (query, k)
    components = _retrieval_cache.get(cache_key)
    if components is None:
        entities = _expanded_entities(query)
        ent_set = set(entities)
        model = get_embedder()
        q_vec = model.encode([query], normalize_embeddings=True).astype("float32")

        pool_size = min(max(k * 10, 50), _index.ntotal)
        scores, idxs = _index.search(q_vec, pool_size)

        dense_scores = {}
        for score, idx in zip(scores[0], idxs[0]):
            if 0 <= idx < len(_chunk_ids):
                cid = _chunk_ids[idx]
                if cid in _chunks_by_id:
                    dense_scores[cid] = float(score)

        bm25_scores = {}
        if _bm25 is not None:
            query_tokens = _tokenize(query)
            if query_tokens:
                all_scores = _bm25.get_scores(query_tokens)
                bm25_pool_size = min(max(k * 20, 100), len(_bm25_chunk_ids))
                if bm25_pool_size:
                    top_indices = np.argpartition(-all_scores, bm25_pool_size - 1)[:bm25_pool_size]
                    top_indices = top_indices[np.argsort(-all_scores[top_indices])]
                    bm25_scores = {
                        _bm25_chunk_ids[idx]: float(all_scores[idx])
                        for idx in top_indices
                        if all_scores[idx] > 0
                    }

        # Inject entity-matched chunks so multi-drug pairs are never missed by global top-K
        entity_cids = []
        if len(entities) >= 2:
            sets = [set(_drug_to_cids.get(e, [])) for e in entities if _drug_to_cids.get(e)]
            if len(sets) >= 2:
                both = list(sets[0] & sets[1])[:40]
                entity_cids.extend(both)
        for e in entities:
            entity_cids.extend(_drug_to_cids.get(e, [])[:25])

        candidate_ids = set(dense_scores) | set(bm25_scores)
        candidate_ids.update(cid for cid in entity_cids if cid in _chunks_by_id)
        missing = [cid for cid in candidate_ids if cid not in dense_scores and cid in _chunks_by_id]
        if missing:
            m_vecs = model.encode([_chunks_by_id[c]["text"] for c in missing], normalize_embeddings=True, batch_size=32).astype("float32")
            m_scores = (m_vecs @ q_vec[0]).tolist()
            for cid, sc in zip(missing, m_scores):
                dense_scores[cid] = float(sc)

        max_dense = max((max(0.0, score) for score in dense_scores.values()), default=0.0) or 1.0
        max_bm25 = max(bm25_scores.values(), default=0.0) or 1.0
        components = []
        for cid in sorted(candidate_ids):
            rec = _chunks_by_id[cid]
            chunk_drugs = {d.lower() for d in rec.get("drugs", [])}
            text_low = rec["text"].lower()
            drug_hits = sum(1 for e in ent_set if e in chunk_drugs or e in text_low)
            dense_score = max(0.0, dense_scores.get(cid, 0.0)) / max_dense
            bm25_score = bm25_scores.get(cid, 0.0) / max_bm25
            components.append((dense_score, bm25_score, drug_hits, rec))
        _retrieval_cache[cache_key] = components
        if len(_retrieval_cache) > 128:
            _retrieval_cache.popitem(last=False)
    else:
        _retrieval_cache.move_to_end(cache_key)

    scored = [
        (w_dense * dense_score + w_bm25 * bm25_score + 0.15 * drug_hits, rec)
        for dense_score, bm25_score, drug_hits, rec in components
    ]

    scored.sort(key=lambda x: x[0], reverse=True)

    results = []
    ddi_count = 0
    for score, rec in scored:
        is_ddi = rec.get("source", "").lower() == "ddinter" or rec.get("is_synthetic", False)
        if is_ddi:
            if ddi_cap is not None and ddi_count >= ddi_cap:
                continue
            ddi_count += 1
        results.append({
            "chunk_id": rec["chunk_id"],
            "text": rec["text"],
            "score": round(float(score), 4),
            "source": rec.get("source", "unknown"),
            "drugs": rec.get("drugs", []),
        })
        if len(results) >= k:
            break
    return results
