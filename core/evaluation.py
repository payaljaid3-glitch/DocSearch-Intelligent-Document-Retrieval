"""
Evaluation module for DocSearch.

Metrics are calculated only when the judgments required by each metric exist.
Unjudged passages are represented by None / "Unjudged", never by Not Relevant.
"""

import json
import math
import uuid
from datetime import datetime, timezone

from core.database import get_connection


UNJUDGED = "Unjudged"
RELEVANT = "Relevant"
NOT_RELEVANT = "Not Relevant"
VALID_JUDGMENTS = {UNJUDGED, RELEVANT, NOT_RELEVANT}
NOT_ENOUGH = "Not enough judgments"


def initialize_evaluation_storage():
    """Create the independent evaluation history table and migrate old installs."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS evaluation_history (
                id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                query TEXT NOT NULL,
                method TEXT NOT NULL DEFAULT '',
                judgments TEXT NOT NULL,
                results TEXT NOT NULL,
                metrics TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        columns = {
            row[1] for row in conn.execute("PRAGMA table_info(evaluation_history)")
        }
        if "method" not in columns:
            conn.execute(
                "ALTER TABLE evaluation_history ADD COLUMN method TEXT NOT NULL DEFAULT ''"
            )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_evaluation_user_created "
            "ON evaluation_history(user_id, created_at)"
        )


def _is_relevant(value):
    """Convert an explicit judgment to binary relevance; unknown stays unknown."""
    if value == RELEVANT or value is True or value == 1:
        return 1
    if value == NOT_RELEVANT or value is False or value == 0:
        return 0
    return None


def _top_k_binary(judgments, k):
    if k <= 0 or len(judgments) < k:
        return None
    top = [_is_relevant(item) for item in judgments[:k]]
    if any(value is None for value in top):
        return None
    return top


def precision_at_k(relevance, k=5):
    """Precision@K; returns None when any of the first K results is unjudged."""
    top = _top_k_binary(relevance, k)
    if top is None:
        return None
    return sum(top) / k


def recall_at_k(relevance, total_relevant=None, k=5):
    """Recall@K requires judged top-K results and a known corpus-wide relevant total."""
    top = _top_k_binary(relevance, k)
    if top is None or total_relevant is None:
        return None
    try:
        total_relevant = int(total_relevant)
    except (TypeError, ValueError):
        return None
    if total_relevant <= 0 or sum(top) > total_relevant:
        return None
    return sum(top) / total_relevant


def mean_reciprocal_rank(relevance):
    """
    MRR for one evaluated ranking.
    A relevant result establishes MRR if every earlier result was judged.
    If no relevant result is found, the whole supplied ranking must be judged.
    """
    if not relevance:
        return None

    for position, judgment in enumerate(relevance, start=1):
        binary = _is_relevant(judgment)
        if binary is None:
            return None
        if binary == 1:
            return 1.0 / position

    # No relevant result: only conclude MRR=0 if the complete supplied ranking
    # was judged (all elements were traversed above).
    return 0.0


def ndcg_at_k(relevance, k=5):
    """Binary NDCG@K, using the judged top-K set as the ideal ranking pool."""
    top = _top_k_binary(relevance, k)
    if top is None:
        return None

    dcg = sum(
        rel / math.log2(rank + 1)
        for rank, rel in enumerate(top, start=1)
    )
    ideal = sorted(top, reverse=True)
    idcg = sum(
        rel / math.log2(rank + 1)
        for rank, rel in enumerate(ideal, start=1)
    )
    if idcg == 0:
        return 0.0
    return dcg / idcg


def calculate_metrics(relevance, total_relevant=None, k=5):
    """Return metric values or the explicit insufficient-judgment message."""
    precision = precision_at_k(relevance, k)
    recall = recall_at_k(relevance, total_relevant, k)
    mrr = mean_reciprocal_rank(relevance)
    ndcg = ndcg_at_k(relevance, k)

    return {
        f"Precision@{k}": round(precision, 4) if precision is not None else NOT_ENOUGH,
        f"Recall@{k}": round(recall, 4) if recall is not None else NOT_ENOUGH,
        "MRR": round(mrr, 4) if mrr is not None else NOT_ENOUGH,
        f"NDCG@{k}": round(ndcg, 4) if ndcg is not None else NOT_ENOUGH,
    }


def save_evaluation(user_id, query, method, judgments, results, metrics):
    """Save a user's evaluation snapshot after verifying all result ownership."""
    if user_id is None:
        raise ValueError("A logged-in user is required.")
    if not str(query).strip():
        raise ValueError("Evaluation query cannot be empty.")

    clean_results = []
    document_ids = set()
    for result in results:
        item = dict(result)
        if item.get("document_id") is None:
            raise ValueError("A retrieved result is missing its document ID.")
        document_ids.add(int(item["document_id"]))
        clean_results.append(item)

    with get_connection() as conn:
        for document_id in document_ids:
            owned = conn.execute(
                "SELECT 1 FROM documents WHERE id=? AND user_id=?",
                (document_id, user_id),
            ).fetchone()
            if not owned:
                raise ValueError("An evaluation result does not belong to this user.")

        evaluation_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        conn.execute(
            """
            INSERT INTO evaluation_history
                (id, user_id, query, method, judgments, results, metrics, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                evaluation_id,
                int(user_id),
                str(query).strip(),
                str(method),
                json.dumps(judgments, ensure_ascii=False, default=str),
                json.dumps(clean_results, ensure_ascii=False, default=str),
                json.dumps(metrics, ensure_ascii=False, default=str),
                created_at,
            ),
        )
    return evaluation_id


def get_evaluation_history(user_id):
    """Return only the signed-in user's saved evaluations."""
    if user_id is None:
        return []
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, query, method, judgments, results, metrics, created_at
            FROM evaluation_history
            WHERE user_id=?
            ORDER BY created_at DESC
            """,
            (user_id,),
        ).fetchall()

    history = []
    for row in rows:
        history.append({
            "id": row[0],
            "query": row[1],
            "method": row[2],
            "judgments": json.loads(row[3] or "[]"),
            "results": json.loads(row[4] or "[]"),
            "metrics": json.loads(row[5] or "{}"),
            "created_at": row[6],
        })
    return history


def delete_evaluation(evaluation_id, user_id):
    """Delete one evaluation only when it belongs to the supplied user."""
    if user_id is None:
        return False
    with get_connection() as conn:
        cursor = conn.execute(
            "DELETE FROM evaluation_history WHERE id=? AND user_id=?",
            (str(evaluation_id), int(user_id)),
        )
        return cursor.rowcount > 0
