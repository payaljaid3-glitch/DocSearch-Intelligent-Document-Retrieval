"""Business document retrieval engine for DocuMind AI.

BM25 provides lexical retrieval. Semantic embeddings are persisted per user and
corpus version, so application restarts do not require re-encoding unchanged
passages. FAISS is used for exact inner-product search when installed; NumPy is
kept as a reliable fallback. Hybrid retrieval uses Reciprocal Rank Fusion.
"""
import hashlib
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from core.database import get_search_corpus

DEFAULT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
_TOKEN_PATTERN = re.compile(r"[^\W_]+(?:[-./][^\W_]+)*", flags=re.UNICODE)

# Optional dependency: app remains functional without FAISS.
try:
    import faiss
    FAISS_AVAILABLE = True
except Exception:
    faiss = None
    FAISS_AVAILABLE = False

# Cache indexes by the identity of the embedding matrix. Keep a reference to
# each matrix so Python cannot recycle its id while the cached index exists.
_FAISS_INDEX_CACHE = {}
_MAX_FAISS_CACHE = 8


def tokenize(text):
    """Unicode-aware tokenization with normalization and identifier splitting."""
    normalized = unicodedata.normalize("NFKC", str(text or "")).casefold()
    tokens = _TOKEN_PATTERN.findall(normalized)
    expanded = []
    for token in tokens:
        token = token.strip("-./")
        if not token:
            continue
        expanded.append(token)
        if any(separator in token for separator in ("-", ".", "/")):
            expanded.extend(part for part in re.split(r"[-./]", token) if part)
    return expanded


def load_document_chunks(user_id=None):
    """Load this user's passages with document metadata in one database query."""
    columns = ["document_id", "document_name", "file_type", "chunk_number", "page_number", "text"]
    if user_id is None:
        return pd.DataFrame(columns=columns)
    records = get_search_corpus(user_id)
    cleaned = []
    for row in records:
        text = str(row[5] or "").strip()
        if text:
            cleaned.append({
                "document_id": row[0], "document_name": row[1], "file_type": row[2],
                "chunk_number": row[3], "page_number": row[4], "text": text,
            })
    return pd.DataFrame(cleaned, columns=columns)


def build_bm25_index(texts):
    """Build BM25; keep dataframe and index in the same row order."""
    corpus = [tokenize(text) for text in texts]
    corpus = [tokens if tokens else ["__empty__"] for tokens in corpus]
    if not corpus:
        raise ValueError("Cannot build BM25 index: no searchable text was found.")
    return BM25Okapi(corpus, k1=1.5, b=0.75, epsilon=0.25)


@lru_cache(maxsize=2)
def _load_model(model_name):
    return SentenceTransformer(model_name)


def load_semantic_model(model_name=DEFAULT_MODEL_NAME):
    """Load the multilingual embedding model once per process, on demand."""
    return _load_model(model_name)


def _valid_embedding_matrix(embeddings, expected_rows=None):
    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.ndim != 2 or (expected_rows is not None and arr.shape[0] != expected_rows):
        return False
    return arr.shape[0] > 0 and arr.shape[1] > 0 and np.isfinite(arr).all()


def build_semantic_index(texts, model, cache_path=None):
    """Load a valid persisted embedding matrix or create and atomically save it.

    cache_path should be unique to a user and a corpus fingerprint. The cache
    contains embeddings only (not document text), in NumPy's non-pickle format.
    """
    clean_texts = [str(text or "").strip() for text in texts]
    if not clean_texts:
        raise ValueError("Cannot build semantic index: no searchable text was found.")

    path = Path(cache_path) if cache_path else None
    if path and path.exists():
        try:
            cached = np.load(path, mmap_mode=None, allow_pickle=False)
            if _valid_embedding_matrix(cached, len(clean_texts)):
                return np.asarray(cached, dtype=np.float32)
        except (OSError, ValueError, EOFError):
            # A partial/corrupt cache is safe to rebuild.
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

    embeddings = model.encode(
        clean_texts, batch_size=64, convert_to_numpy=True,
        normalize_embeddings=True, show_progress_bar=len(clean_texts) > 500,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if not _valid_embedding_matrix(embeddings, len(clean_texts)):
        raise ValueError("Semantic index contains invalid vectors or has an unexpected size.")

    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(path.name + f".{os.getpid()}.tmp")
        try:
            with open(temp_path, "wb") as handle:
                np.save(handle, embeddings, allow_pickle=False)
            os.replace(temp_path, path)
        finally:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
    return embeddings


def _get_faiss_index(vectors):
    """Build each in-memory FAISS exact index once per cached vector matrix."""
    if not FAISS_AVAILABLE:
        return None
    key = id(vectors)
    cached = _FAISS_INDEX_CACHE.get(key)
    if cached is not None and cached[0] is vectors:
        return cached[1]
    matrix = np.ascontiguousarray(vectors, dtype=np.float32)
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    if len(_FAISS_INDEX_CACHE) >= _MAX_FAISS_CACHE:
        _FAISS_INDEX_CACHE.pop(next(iter(_FAISS_INDEX_CACHE)))
    _FAISS_INDEX_CACHE[key] = (vectors, index)
    return index


def _semantic_scores(query, frame, model, embeddings):
    vectors = np.asarray(embeddings, dtype=np.float32)
    if not _valid_embedding_matrix(vectors, len(frame)):
        raise ValueError("Semantic vectors and passage table are out of sync. Rebuild the index.")
    query_vector = model.encode(
        [str(query).strip()], convert_to_numpy=True,
        normalize_embeddings=True, show_progress_bar=False,
    )
    query_vector = np.ascontiguousarray(query_vector, dtype=np.float32)
    if FAISS_AVAILABLE:
        index = _get_faiss_index(embeddings)
        scores, positions = index.search(query_vector, len(frame))
        ordered_scores = np.empty(len(frame), dtype=np.float32)
        ordered_scores[positions[0]] = scores[0]
        return np.clip(ordered_scores, -1.0, 1.0)
    return np.clip(vectors @ query_vector[0], -1.0, 1.0)


def _valid_search(query, frame, top_k):
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return False
    if "text" not in frame.columns:
        raise ValueError("Search dataframe must contain a 'text' column.")
    if not str(query or "").strip():
        return False
    if int(top_k) < 1:
        raise ValueError("top_k must be at least 1.")
    return True


def _result_frame(frame, ranked_indices, raw_scores, top_k, relevance, extras=None):
    indices = np.asarray(ranked_indices, dtype=int)[:int(top_k)]
    if not len(indices):
        return pd.DataFrame(columns=list(frame.columns) + ["score", "relevance_score"])
    result = frame.iloc[indices].copy().reset_index(drop=True)
    result["score"] = np.asarray(raw_scores, dtype=float)[indices]
    result["relevance_score"] = np.asarray(relevance, dtype=float)[indices]
    if extras:
        for name, values in extras.items():
            result[name] = np.asarray(values, dtype=float)[indices]
    return result


def bm25_search(query, frame, bm25, top_k=5):
    """Fast keyword search. Zero-match queries return no results."""
    if not _valid_search(query, frame, top_k) or bm25 is None:
        return pd.DataFrame()
    terms = tokenize(query)
    if not terms:
        return pd.DataFrame()
    scores = np.asarray(bm25.get_scores(terms), dtype=np.float64)
    if len(scores) != len(frame):
        raise ValueError("BM25 index and passage table are out of sync. Rebuild the index.")
    valid = np.flatnonzero(scores > 0)
    if not len(valid):
        return pd.DataFrame()
    ranked = valid[np.argsort(scores[valid], kind="stable")[::-1]]
    maximum = max(float(scores[ranked[0]]), 1e-12)
    return _result_frame(frame, ranked, scores, top_k, np.clip(scores / maximum, 0.0, 1.0))


def semantic_search(query, frame, model, embeddings, top_k=5, min_similarity=None):
    """Meaning-based retrieval using cosine similarity and optional FAISS."""
    if not _valid_search(query, frame, top_k):
        return pd.DataFrame()
    scores = _semantic_scores(query, frame, model, embeddings)
    valid = np.arange(len(frame))
    if min_similarity is not None:
        valid = valid[scores[valid] >= float(min_similarity)]
    if not len(valid):
        return pd.DataFrame()
    ranked = valid[np.argsort(scores[valid], kind="stable")[::-1]]
    display_signal = np.clip((scores + 1.0) / 2.0, 0.0, 1.0)
    return _result_frame(frame, ranked, scores, top_k, display_signal)


def hybrid_search(query, frame, bm25, model, embeddings, top_k=5,
                  rrf_k=60, candidate_pool=200, min_similarity=None):
    """Combine BM25 and semantic rankings using Reciprocal Rank Fusion."""
    if not _valid_search(query, frame, top_k):
        return pd.DataFrame()
    if int(rrf_k) < 1:
        raise ValueError("RRF k must be at least 1.")
    if bm25 is None:
        return semantic_search(query, frame, model, embeddings, top_k, min_similarity)

    terms = tokenize(query)
    lexical_scores = np.asarray(bm25.get_scores(terms), dtype=np.float64) if terms else np.zeros(len(frame))
    if len(lexical_scores) != len(frame):
        raise ValueError("BM25 index and passage table are out of sync. Rebuild the index.")
    semantic_scores = _semantic_scores(query, frame, model, embeddings)
    pool_size = min(len(frame), max(int(candidate_pool), int(top_k) * 10))
    lexical_valid = np.flatnonzero(lexical_scores > 0)
    lexical_ranked = lexical_valid[np.argsort(lexical_scores[lexical_valid], kind="stable")[::-1]][:pool_size]
    semantic_valid = np.arange(len(frame))
    if min_similarity is not None:
        semantic_valid = semantic_valid[semantic_scores[semantic_valid] >= float(min_similarity)]
    semantic_ranked = semantic_valid[np.argsort(semantic_scores[semantic_valid], kind="stable")[::-1]][:pool_size]
    if not len(lexical_ranked) and not len(semantic_ranked):
        return pd.DataFrame()

    fused = np.zeros(len(frame), dtype=np.float64)
    for rank, index in enumerate(lexical_ranked, start=1):
        fused[index] += 1.0 / (int(rrf_k) + rank)
    for rank, index in enumerate(semantic_ranked, start=1):
        fused[index] += 1.0 / (int(rrf_k) + rank)
    candidates = np.flatnonzero(fused > 0)
    ranked = candidates[np.argsort(fused[candidates], kind="stable")[::-1]]
    maximum = max(float(fused[ranked[0]]), 1e-12)
    return _result_frame(
        frame, ranked, fused, top_k, np.clip(fused / maximum, 0.0, 1.0),
        extras={"bm25_score": lexical_scores, "semantic_score": semantic_scores},
    )
