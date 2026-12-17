import sqlite3
import hashlib
import secrets
import hmac
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DB_DIR = BASE_DIR / "data"
DB_PATH = DB_DIR / "documind.db"


# =========================================================
# DATABASE CONNECTION
# =========================================================

def get_connection():
    DB_DIR.mkdir(parents=True, exist_ok=True)

    con = sqlite3.connect(DB_PATH, timeout=30)
    con.execute("PRAGMA foreign_keys=ON")

    return con


# =========================================================
# PASSWORD SECURITY
# =========================================================

def _hash_password(password, salt=None):
    salt = salt or secrets.token_hex(16)

    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode(),
        salt.encode(),
        310000
    ).hex()

    return salt, digest


def verify_password(password, salt, stored_hash):
    return hmac.compare_digest(
        _hash_password(password, salt)[1],
        stored_hash
    )


# =========================================================
# DATABASE INITIALIZATION
# =========================================================

def initialize_database():

    with get_connection() as c:

        q = c.cursor()

        q.execute('''
            CREATE TABLE IF NOT EXISTS users(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                email TEXT NOT NULL COLLATE NOCASE UNIQUE,
                password_salt TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        q.execute('''
            CREATE TABLE IF NOT EXISTS documents(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_name TEXT NOT NULL,
                file_type TEXT NOT NULL,
                file_size INTEGER,
                uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                user_id INTEGER REFERENCES users(id) ON DELETE CASCADE
            )
        ''')

        # Migrate existing documents table
        cols = [
            r[1] for r in q.execute(
                'PRAGMA table_info(documents)'
            )
        ]

        for name, typ in [
            ('user_id', 'INTEGER'),
            ('category', "TEXT DEFAULT 'General'"),
            ('description', "TEXT DEFAULT ''"),
            ('file_hash', 'TEXT')
        ]:

            if name not in cols:
                q.execute(
                    f'ALTER TABLE documents ADD COLUMN {name} {typ}'
                )

        q.execute('''
            CREATE TABLE IF NOT EXISTS chunks(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                chunk_number INTEGER NOT NULL,
                page_number INTEGER,
                text TEXT NOT NULL,
                FOREIGN KEY(document_id)
                    REFERENCES documents(id) ON DELETE CASCADE
            )
        ''')

        q.execute('''
            CREATE TABLE IF NOT EXISTS search_history(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                query TEXT NOT NULL,
                method TEXT NOT NULL,
                result_count INTEGER DEFAULT 0,
                latency_ms REAL DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id)
                    REFERENCES users(id) ON DELETE CASCADE
            )
        ''')

        q.execute('''
            CREATE TABLE IF NOT EXISTS saved_results(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                query TEXT NOT NULL,
                method TEXT NOT NULL,
                document_id INTEGER,
                document_name TEXT NOT NULL,
                file_type TEXT,
                page_number INTEGER,
                chunk_number INTEGER,
                passage_text TEXT NOT NULL,
                saved_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id)
                    REFERENCES users(id) ON DELETE CASCADE
            )
        ''')

        # Search feedback
        q.execute('''
            CREATE TABLE IF NOT EXISTS search_feedback(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                query TEXT NOT NULL,
                method TEXT NOT NULL,
                document_id INTEGER NOT NULL,
                document_name TEXT NOT NULL,
                chunk_number INTEGER NOT NULL,
                page_number INTEGER,
                passage_text TEXT NOT NULL,
                is_relevant INTEGER NOT NULL
                    CHECK(is_relevant IN (0, 1)),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id)
                    REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY(document_id)
                    REFERENCES documents(id) ON DELETE CASCADE,
                UNIQUE(
                    user_id,
                    query,
                    method,
                    document_id,
                    chunk_number
                )
            )
        ''')

        # Indexes
        q.execute('''
            CREATE INDEX IF NOT EXISTS idx_documents_user_id
            ON documents(user_id)
        ''')

        q.execute('''
            CREATE INDEX IF NOT EXISTS idx_documents_user_hash
            ON documents(user_id, file_hash)
        ''')

        q.execute('''
            CREATE INDEX IF NOT EXISTS idx_chunks_document_id
            ON chunks(document_id)
        ''')

        q.execute('''
            CREATE INDEX IF NOT EXISTS idx_history_user_id
            ON search_history(user_id)
        ''')

        q.execute('''
            CREATE INDEX IF NOT EXISTS idx_saved_results_user_id
            ON saved_results(user_id)
        ''')

        q.execute('''
            CREATE INDEX IF NOT EXISTS idx_feedback_user_id
            ON search_feedback(user_id)
        ''')


# =========================================================
# USER REGISTRATION
# =========================================================

def register_user(username, email, password):

    username = username.strip()
    email = email.strip().lower()

    if not username or not email or not password:
        raise ValueError('All fields are required.')

    if len(password) < 8:
        raise ValueError(
            'Password must contain at least 8 characters.'
        )

    if '@' not in email or '.' not in email.rsplit('@', 1)[-1]:
        raise ValueError('Enter a valid email address.')

    salt, digest = _hash_password(password)

    try:
        with get_connection() as c:

            cur = c.execute(
                '''
                INSERT INTO users(
                    username, email, password_salt, password_hash
                )
                VALUES(?,?,?,?)
                ''',
                (username, email, salt, digest)
            )

            uid = cur.lastrowid

            c.execute(
                'UPDATE documents SET user_id=? WHERE user_id IS NULL',
                (uid,)
            )

            return uid

    except sqlite3.IntegrityError as e:
        raise ValueError(
            'That username or email is already registered.'
        ) from e


# =========================================================
# USER LOGIN
# =========================================================

def authenticate_user(identifier, password):

    identifier = identifier.strip()

    with get_connection() as c:
        row = c.execute(
            '''
            SELECT id, username, email, password_salt, password_hash
            FROM users
            WHERE username=? OR email=?
            ''',
            (identifier, identifier.lower())
        ).fetchone()

    if not row or not verify_password(password, row[3], row[4]):
        return None

    return {
        'id': row[0],
        'username': row[1],
        'email': row[2]
    }


# =========================================================
# DUPLICATE DOCUMENT DETECTION
# =========================================================

def calculate_file_hash(file_path):

    digest = hashlib.sha256()

    with open(file_path, "rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def get_duplicate_document(user_id, file_hash):

    if user_id is None or not file_hash:
        return None

    with get_connection() as c:
        return c.execute(
            '''
            SELECT id, document_name, uploaded_at
            FROM documents
            WHERE user_id=? AND file_hash=?
            ORDER BY id DESC
            LIMIT 1
            ''',
            (user_id, file_hash)
        ).fetchone()


# =========================================================
# SAVE PROCESSED DOCUMENT
# =========================================================

def save_processed_document(
    file_path,
    chunks,
    user_id=None,
    category='General',
    description=''
):

    if user_id is None:
        raise ValueError('A logged-in user is required.')

    p = Path(file_path)
    file_hash = calculate_file_hash(p)

    with get_connection() as c:

        if not c.execute(
            'SELECT 1 FROM users WHERE id=?',
            (user_id,)
        ).fetchone():
            raise ValueError('Invalid user session.')

        duplicate = c.execute(
            '''
            SELECT document_name
            FROM documents
            WHERE user_id=? AND file_hash=?
            LIMIT 1
            ''',
            (user_id, file_hash)
        ).fetchone()

        if duplicate:
            raise ValueError(
                f"Duplicate file: an identical document named "
                f"'{duplicate[0]}' already exists in your workspace."
            )

        cur = c.execute(
            '''
            INSERT INTO documents(
                document_name, file_type, file_size,
                user_id, category, description, file_hash
            )
            VALUES(?,?,?,?,?,?,?)
            ''',
            (
                p.name,
                p.suffix.lower().lstrip('.'),
                p.stat().st_size,
                user_id,
                category,
                description,
                file_hash
            )
        )

        did = cur.lastrowid

        c.executemany(
            '''
            INSERT INTO chunks(
                document_id, chunk_number, page_number, text
            )
            VALUES(?,?,?,?)
            ''',
            [
                (
                    did,
                    x['chunk_number'],
                    x.get('page_number'),
                    x['text']
                )
                for x in chunks
            ]
        )

        return did


# =========================================================
# GET ALL DOCUMENTS
# =========================================================

def get_all_documents(user_id=None):

    if user_id is None:
        return []

    with get_connection() as c:
        return c.execute(
            '''
            SELECT id, document_name, file_type, file_size,
                   uploaded_at, category, description
            FROM documents
            WHERE user_id=?
            ORDER BY id DESC
            ''',
            (user_id,)
        ).fetchall()


# =========================================================
# GET DOCUMENT CHUNKS
# =========================================================

def get_document_chunks(document_id, user_id=None):

    if user_id is None:
        return []

    with get_connection() as c:
        return c.execute(
            '''
            SELECT d.document_name, d.file_type,
                   c.chunk_number, c.page_number, c.text
            FROM chunks c
            JOIN documents d ON d.id=c.document_id
            WHERE d.id=? AND d.user_id=?
            ORDER BY c.chunk_number
            ''',
            (document_id, user_id)
        ).fetchall()


# =========================================================
# UPDATE DOCUMENT
# =========================================================

def update_document(
    document_id,
    user_id,
    name=None,
    category=None,
    description=None
):

    with get_connection() as c:
        c.execute(
            '''
            UPDATE documents
            SET document_name=COALESCE(?, document_name),
                category=COALESCE(?, category),
                description=COALESCE(?, description)
            WHERE id=? AND user_id=?
            ''',
            (name, category, description, document_id, user_id)
        )

        return c.total_changes > 0


# =========================================================
# DELETE DOCUMENT
# =========================================================

def delete_document(document_id, user_id):

    with get_connection() as c:
        c.execute(
            'DELETE FROM documents WHERE id=? AND user_id=?',
            (document_id, user_id)
        )

        return c.total_changes > 0


# =========================================================
# SEARCH HISTORY
# =========================================================

def add_search_history(
    user_id,
    query,
    method,
    result_count,
    latency_ms
):

    with get_connection() as c:
        c.execute(
            '''
            INSERT INTO search_history(
                user_id, query, method, result_count, latency_ms
            )
            VALUES(?,?,?,?,?)
            ''',
            (user_id, query, method, result_count, latency_ms)
        )


def get_search_history(user_id, limit=100):

    with get_connection() as c:
        return c.execute(
            '''
            SELECT query, method, result_count, latency_ms, created_at
            FROM search_history
            WHERE user_id=?
            ORDER BY id DESC
            LIMIT ?
            ''',
            (user_id, limit)
        ).fetchall()


def clear_search_history(user_id):

    with get_connection() as c:
        c.execute(
            'DELETE FROM search_history WHERE user_id=?',
            (user_id,)
        )


# =========================================================
# GET CHUNK COUNT
# =========================================================

def get_chunk_count(user_id):

    with get_connection() as c:
        row = c.execute(
            '''
            SELECT COUNT(*)
            FROM chunks c
            JOIN documents d ON c.document_id=d.id
            WHERE d.user_id=?
            ''',
            (user_id,)
        ).fetchone()

        return row[0]


# =========================================================
# GET SEARCH CORPUS
# =========================================================

def get_search_corpus(user_id):

    if user_id is None:
        return []

    with get_connection() as c:
        return c.execute(
            '''
            SELECT d.id, d.document_name, d.file_type,
                   c.chunk_number, c.page_number, c.text
            FROM documents d
            JOIN chunks c ON c.document_id=d.id
            WHERE d.user_id=?
            ORDER BY d.id DESC, c.chunk_number ASC
            ''',
            (user_id,)
        ).fetchall()


# =========================================================
# CORPUS FINGERPRINT
# =========================================================

def get_corpus_fingerprint(user_id):

    if user_id is None:
        return tuple()

    with get_connection() as c:
        rows = c.execute(
            '''
            SELECT d.id, d.document_name, d.file_type, d.file_size,
                   COALESCE(d.category, 'General'),
                   COUNT(ch.id), COALESCE(MAX(ch.id), 0)
            FROM documents d
            LEFT JOIN chunks ch ON ch.document_id=d.id
            WHERE d.user_id=?
            GROUP BY d.id, d.document_name, d.file_type,
                     d.file_size, d.category
            ORDER BY d.id
            ''',
            (user_id,)
        ).fetchall()

    return tuple(tuple(row) for row in rows)


# =========================================================
# SAVE SEARCH RESULT
# =========================================================

def save_search_result(user_id, query, method, result):

    if user_id is None:
        raise ValueError("A logged-in user is required.")

    with get_connection() as c:

        document_id = result.get("document_id")

        if document_id is not None:

            owned = c.execute(
                '''
                SELECT 1 FROM documents
                WHERE id=? AND user_id=?
                ''',
                (int(document_id), user_id)
            ).fetchone()

            if not owned:
                raise ValueError(
                    "The source document is no longer available."
                )

        c.execute(
            '''
            INSERT INTO saved_results(
                user_id, query, method, document_id,
                document_name, file_type, page_number,
                chunk_number, passage_text
            )
            VALUES(?,?,?,?,?,?,?,?,?)
            ''',
            (
                user_id,
                str(query),
                str(method),
                document_id,
                str(result.get("document_name", "Document")),
                str(result.get("file_type", "")),
                result.get("page_number"),
                result.get("chunk_number"),
                str(result.get("text", ""))
            )
        )


# =========================================================
# GET SAVED RESULTS
# =========================================================

def get_saved_results(user_id, limit=500):

    if user_id is None:
        return []

    with get_connection() as c:
        return c.execute(
            '''
            SELECT s.id, s.query, s.method, s.document_id,
                   s.document_name, s.file_type, s.page_number,
                   s.chunk_number, s.passage_text, s.saved_at,
                   CASE WHEN d.id IS NULL THEN 0 ELSE 1 END
            FROM saved_results s
            LEFT JOIN documents d
                ON d.id=s.document_id AND d.user_id=s.user_id
            WHERE s.user_id=?
            ORDER BY s.id DESC
            LIMIT ?
            ''',
            (user_id, int(limit))
        ).fetchall()


# =========================================================
# DELETE SAVED RESULT
# =========================================================

def delete_saved_result(saved_result_id, user_id):

    with get_connection() as c:
        cursor = c.execute(
            'DELETE FROM saved_results WHERE id=? AND user_id=?',
            (saved_result_id, user_id)
        )

        return cursor.rowcount > 0


# =========================================================
# SEARCH FEEDBACK SYSTEM
# =========================================================

def save_search_feedback(
    user_id,
    query,
    method,
    result,
    is_relevant
):

    if user_id is None:
        raise ValueError("A logged-in user is required.")

    document_id = result.get("document_id")

    if document_id is None:
        raise ValueError("Document ID is missing from search result.")

    document_id = int(document_id)
    chunk_number = int(result.get("chunk_number", -1))

    with get_connection() as c:

        owned = c.execute(
            '''
            SELECT 1 FROM documents
            WHERE id=? AND user_id=?
            ''',
            (document_id, user_id)
        ).fetchone()

        if not owned:
            raise ValueError("Document does not belong to this user.")

        c.execute(
            '''
            INSERT INTO search_feedback(
                user_id, query, method, document_id,
                document_name, chunk_number, page_number,
                passage_text, is_relevant
            )
            VALUES(?,?,?,?,?,?,?,?,?)

            ON CONFLICT(
                user_id, query, method, document_id, chunk_number
            )
            DO UPDATE SET
                is_relevant=excluded.is_relevant,
                created_at=CURRENT_TIMESTAMP
            ''',
            (
                user_id,
                str(query),
                str(method),
                document_id,
                str(result.get("document_name", "Document")),
                chunk_number,
                result.get("page_number"),
                str(result.get("text", "")),
                int(bool(is_relevant))
            )
        )


# =========================================================
# GET SEARCH FEEDBACK STATISTICS
# =========================================================

def get_search_feedback_stats(user_id):

    if user_id is None:
        return {
            "total": 0,
            "relevant": 0,
            "not_relevant": 0,
            "relevance_percentage": 0
        }

    with get_connection() as c:
        row = c.execute(
            '''
            SELECT
                COUNT(*),
                SUM(CASE WHEN is_relevant=1 THEN 1 ELSE 0 END),
                SUM(CASE WHEN is_relevant=0 THEN 1 ELSE 0 END)
            FROM search_feedback
            WHERE user_id=?
            ''',
            (user_id,)
        ).fetchone()

    total = row[0] or 0
    relevant = row[1] or 0
    not_relevant = row[2] or 0

    percentage = (
        (relevant / total) * 100
        if total > 0 else 0
    )

    return {
        "total": total,
        "relevant": relevant,
        "not_relevant": not_relevant,
        "relevance_percentage": round(percentage, 2)
    }


# =========================================================
# ANALYTICS: OVERVIEW
# =========================================================

def get_analytics_overview(user_id):

    if user_id is None:
        return {
            "total_documents": 0,
            "total_searches": 0,
            "total_passages": 0,
            "average_latency": 0
        }

    with get_connection() as c:

        documents = c.execute(
            'SELECT COUNT(*) FROM documents WHERE user_id=?',
            (user_id,)
        ).fetchone()[0]

        searches = c.execute(
            'SELECT COUNT(*) FROM search_history WHERE user_id=?',
            (user_id,)
        ).fetchone()[0]

        passages = c.execute(
            '''
            SELECT COUNT(*)
            FROM chunks ch
            JOIN documents d ON d.id=ch.document_id
            WHERE d.user_id=?
            ''',
            (user_id,)
        ).fetchone()[0]

        average_latency = c.execute(
            '''
            SELECT AVG(latency_ms)
            FROM search_history
            WHERE user_id=?
            ''',
            (user_id,)
        ).fetchone()[0] or 0

    return {
        "total_documents": documents,
        "total_searches": searches,
        "total_passages": passages,
        "average_latency": round(average_latency, 2)
    }


# =========================================================
# ANALYTICS: SEARCH METHOD DISTRIBUTION
# =========================================================

def get_search_method_distribution(user_id):

    if user_id is None:
        return []

    with get_connection() as c:
        return c.execute(
            '''
            SELECT method, COUNT(*) AS search_count
            FROM search_history
            WHERE user_id=?
            GROUP BY method
            ORDER BY search_count DESC
            ''',
            (user_id,)
        ).fetchall()


# =========================================================
# ANALYTICS: MOST SEARCHED QUERIES
# =========================================================

def get_popular_search_queries(user_id, limit=10):

    if user_id is None:
        return []

    with get_connection() as c:
        return c.execute(
            '''
            SELECT
                MIN(TRIM(query)) AS query,
                COUNT(*) AS search_count
            FROM search_history
            WHERE user_id=?
            GROUP BY LOWER(TRIM(query))
            ORDER BY search_count DESC, query COLLATE NOCASE ASC
            LIMIT ?
            ''',
            (user_id, int(limit))
        ).fetchall()


# =========================================================
# ANALYTICS: DAILY SEARCH ACTIVITY
# =========================================================

def get_daily_search_activity(user_id, limit=30):

    if user_id is None:
        return []

    with get_connection() as c:
        return c.execute(
            '''
            SELECT DATE(created_at) AS day, COUNT(*) AS searches
            FROM (
                SELECT created_at
                FROM search_history
                WHERE user_id=?
                ORDER BY id DESC
                LIMIT ?
            )
            GROUP BY DATE(created_at)
            ORDER BY day ASC
            ''',
            (user_id, int(limit))
        ).fetchall()


# =========================================================
# EVALUATION + EXTENDED EVALUATION ANALYTICS (ADDITIVE)
# =========================================================

def get_feedback_by_method(user_id):
    """Return voluntary feedback counts grouped by retrieval method."""
    if user_id is None:
        return []

    with get_connection() as c:
        rows = c.execute(
            """
            SELECT method,
                   COUNT(*) AS total,
                   SUM(CASE WHEN is_relevant=1 THEN 1 ELSE 0 END) AS relevant,
                   SUM(CASE WHEN is_relevant=0 THEN 1 ELSE 0 END) AS not_relevant
            FROM search_feedback
            WHERE user_id=?
            GROUP BY method
            ORDER BY method
            """,
            (user_id,)
        ).fetchall()

    output = []
    for method, total, relevant, not_relevant in rows:
        total = total or 0
        relevant = relevant or 0
        not_relevant = not_relevant or 0
        output.append({
            "method": method,
            "total": total,
            "relevant": relevant,
            "not_relevant": not_relevant,
            "relevance_percentage": round((relevant / total) * 100, 2) if total else 0.0,
        })
    return output


def get_search_performance_by_method(user_id):
    """Return count, mean latency and mean result count for each method."""
    if user_id is None:
        return []

    with get_connection() as c:
        rows = c.execute(
            """
            SELECT method, COUNT(*), AVG(latency_ms), AVG(result_count)
            FROM search_history
            WHERE user_id=?
            GROUP BY method
            ORDER BY method
            """,
            (user_id,)
        ).fetchall()

    return [
        {
            "method": row[0],
            "searches": int(row[1] or 0),
            "average_latency_ms": round(float(row[2] or 0), 2),
            "average_results": round(float(row[3] or 0), 2),
        }
        for row in rows
    ]


def get_search_performance_overview(user_id):
    """Aggregate all stored searches; no ranked result list is inferred."""
    if user_id is None:
        return {
            "total_searches": 0,
            "average_latency_ms": 0.0,
            "average_results": 0.0,
        }

    with get_connection() as c:
        row = c.execute(
            """
            SELECT COUNT(*), AVG(latency_ms), AVG(result_count)
            FROM search_history
            WHERE user_id=?
            """,
            (user_id,)
        ).fetchone()

    return {
        "total_searches": int(row[0] or 0),
        "average_latency_ms": round(float(row[1] or 0), 2),
        "average_results": round(float(row[2] or 0), 2),
    }


def get_search_activity_for_evaluation(user_id, limit=30):
    """Return daily search counts for the user's most recent search records."""
    if user_id is None:
        return []

    with get_connection() as c:
        return c.execute(
            """
            SELECT DATE(created_at) AS day, COUNT(*) AS searches
            FROM (
                SELECT created_at
                FROM search_history
                WHERE user_id=?
                ORDER BY id DESC
                LIMIT ?
            )
            GROUP BY DATE(created_at)
            ORDER BY day ASC
            """,
            (user_id, int(limit))
        ).fetchall()


# =========================================================
# GET FEEDBACK FOR A SPECIFIC QUERY AND SEARCH METHOD
# =========================================================

def get_search_feedback_for_query(user_id, query, method):
    """
    Return saved relevance feedback for one user's exact query and method.

    The result is keyed by (document_id, chunk_number), matching the keys
    used by the Evaluation page when it checks the current ranked results.
    """
    if user_id is None:
        return {}

    with get_connection() as c:
        rows = c.execute(
            """
            SELECT document_id, chunk_number, is_relevant
            FROM search_feedback
            WHERE user_id=? AND query=? AND method=?
            """,
            (user_id, str(query), str(method))
        ).fetchall()

    return {
        (int(document_id), int(chunk_number)): {
            "is_relevant": bool(is_relevant)
        }
        for document_id, chunk_number, is_relevant in rows
    }
