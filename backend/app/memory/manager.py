import sqlite3
import json
import os
import re
import uuid
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any, Tuple


MEMORY_DB_PATH = os.path.join(os.path.dirname(__file__), "memory.db")

# Block patterns to prevent storing sensitive information
SENSITIVE_PATTERNS = [
    re.compile(r"(?:api[_-]?key|secret|token|password|passwd|bearer\s+[a-zA-Z0-9_\-\.]{15,})", re.IGNORECASE),
    re.compile(r"data:image\/[a-zA-Z]+;base64,", re.IGNORECASE),
]

# Common English stop words for lightweight TF-IDF semantic relevance ranking
STOP_WORDS = {
    "a", "an", "the", "in", "on", "at", "to", "for", "of", "with", "by", "from", "and",
    "or", "is", "was", "are", "were", "be", "been", "being", "have", "has", "had", "do",
    "does", "did", "i", "me", "my", "myself", "you", "your", "he", "him", "his", "she",
    "her", "it", "its", "we", "us", "our", "they", "them", "their", "what", "which", "who",
    "whom", "this", "that", "these", "those", "am", "about", "there", "here", "tell", "remember",
    "that", "know", "can", "could", "would", "should", "how", "when", "where", "why", "just",
}


def _tokenize(text: str) -> List[str]:
    """Tokenize and stem/clean words for semantic indexing."""
    cleaned = re.sub(r"[^\w\s]", " ", (text or "").lower())
    tokens = [w.strip() for w in cleaned.split() if len(w.strip()) > 1 and w.strip() not in STOP_WORDS]
    return tokens


def _compute_similarity(query_tokens: List[str], doc_tokens: List[str]) -> float:
    """Compute normalized token overlap / cosine-like semantic similarity score (0.0 to 1.0)."""
    if not query_tokens or not doc_tokens:
        return 0.0

    q_set = set(query_tokens)
    d_set = set(doc_tokens)
    intersection = q_set.intersection(d_set)
    if not intersection:
        return 0.0

    score = len(intersection) / math.sqrt(len(q_set) * len(d_set))
    return float(score)


def _contains_sensitive_data(content: str) -> bool:
    """Check if content contains passwords, API keys, or raw image payloads."""
    for pattern in SENSITIVE_PATTERNS:
        if pattern.search(content):
            return True
    return False


def _init_db(db_path: str = MEMORY_DB_PATH):
    """Create the memories table with semantic metadata if it does not already exist."""
    try:
        conn = sqlite3.connect(db_path)
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS memories "
                "(id TEXT PRIMARY KEY, content TEXT NOT NULL, type TEXT NOT NULL, "
                "created_at TEXT NOT NULL, updated_at TEXT NOT NULL, "
                "metadata TEXT, active INTEGER NOT NULL DEFAULT 1, "
                "source TEXT DEFAULT 'user', category TEXT DEFAULT 'general', "
                "vector_json TEXT DEFAULT NULL, importance REAL DEFAULT 1.0)"
            )
            # Add columns if migrating from older schema
            cursor = conn.cursor()
            cursor.execute("PRAGMA table_info(memories)")
            columns = [col[1] for col in cursor.fetchall()]
            if "source" not in columns:
                conn.execute("ALTER TABLE memories ADD COLUMN source TEXT DEFAULT 'user'")
            if "category" not in columns:
                conn.execute("ALTER TABLE memories ADD COLUMN category TEXT DEFAULT 'general'")
            if "vector_json" not in columns:
                conn.execute("ALTER TABLE memories ADD COLUMN vector_json TEXT DEFAULT NULL")
            if "importance" not in columns:
                conn.execute("ALTER TABLE memories ADD COLUMN importance REAL DEFAULT 1.0")
            conn.commit()
        finally:
            conn.close()
    except Exception:
        # Ignore initialization error on invalid paths (will fail safely on queries)
        pass


def _get_conn(db_path: str = MEMORY_DB_PATH):
    """Get a database connection, ensuring the table exists."""
    conn = sqlite3.connect(db_path)
    _init_db(db_path)
    return conn


def _row_to_memory(row) -> dict:
    return {
        "id": row[0],
        "content": row[1],
        "type": row[2],
        "created_at": row[3],
        "updated_at": row[4],
        "metadata": json.loads(row[5]) if row[5] else {},
        "active": bool(row[6]),
        "source": row[7] if len(row) > 7 and row[7] is not None else "user",
        "category": row[8] if len(row) > 8 and row[8] is not None else "general",
        "vector_json": row[9] if len(row) > 9 else None,
        "importance": float(row[10]) if len(row) > 10 and row[10] is not None else 1.0,
    }


class MemoryManager:
    """Semantic persistent memory manager using SQLite and similarity ranking.

    Features:
    - Add, get, list, update, delete memories
    - Semantic similarity matching and relevance scoring
    - Duplicate memory prevention
    - Privacy protection: blocks passwords, API keys, and raw payloads
    - Bounded context retrieval
    """

    def __init__(self, db_path: str = MEMORY_DB_PATH):
        self._db_path = db_path
        _init_db(self._db_path)

    # ------------------------------------------------------------------
    # Core CRUD & Explicit Commands
    # ------------------------------------------------------------------

    def add_memory(
        self,
        content: str,
        mem_type: str = "personal_fact",
        metadata: Optional[Dict[str, Any]] = None,
        source: str = "user",
        category: str = "general",
        vector: Optional[List[float]] = None,
        importance: float = 1.0,
    ) -> Optional[str]:
        """Add a new memory record and return its id, preventing duplicates and sensitive data."""
        cleaned_content = (content or "").strip()
        if not cleaned_content:
            return None

        # Privacy check: reject secrets, tokens, raw binary/images
        if _contains_sensitive_data(cleaned_content):
            return None

        # Auto-classify preference category if mem_type is preference or content implies preference
        cleaned_lower = cleaned_content.lower()
        if mem_type == "user_preference" or "prefer" in cleaned_lower or "usually want" in cleaned_lower or "preferred" in cleaned_lower or "always want" in cleaned_lower:
            mem_type = "user_preference"
            category = "preference"

        # Duplicate & preference update check
        existing = self.list_memories(active_only=True)
        for m in existing:
            existing_content = m.get("content", "").strip().lower()
            if existing_content == cleaned_lower:
                # Exact duplicate found — update updated_at timestamp, importance and metadata
                self.update_memory(m["id"], content=cleaned_content, metadata=metadata, importance=importance)
                return m["id"]
            # If both are preferences on the exact same subject (e.g. "dark mode" vs "light mode"), update in-place
            if mem_type == "user_preference" and m.get("type") == "user_preference":
                for pref_topic in ("mode", "theme", "editor", "concise", "metric", "imperial", "units"):
                    if pref_topic in existing_content and pref_topic in cleaned_lower:
                        self.update_memory(m["id"], content=cleaned_content, metadata=metadata, importance=importance)
                        return m["id"]

        mid = f"mem_{uuid.uuid4().hex[:8]}"
        now = datetime.now(timezone.utc).isoformat()
        vector_json = json.dumps(vector) if vector is not None else None

        conn = _get_conn(self._db_path)
        try:
            conn.execute(
                "INSERT INTO memories (id, content, type, created_at, updated_at, metadata, active, source, category, vector_json, importance) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    mid,
                    cleaned_content,
                    mem_type,
                    now,
                    now,
                    json.dumps(metadata or {}),
                    1,
                    source,
                    category,
                    vector_json,
                    float(importance),
                ),
            )
            conn.commit()
            return mid
        finally:
            conn.close()

    def get_memory(self, memory_id: str) -> Optional[dict]:
        """Retrieve a single memory by id. Returns None if not found."""
        conn = _get_conn(self._db_path)
        try:
            row = conn.execute(
                "SELECT id, content, type, created_at, updated_at, metadata, active, source, category, vector_json, importance "
                "FROM memories WHERE id = ?",
                (memory_id,),
            ).fetchone()
            if row is None:
                return None
            return _row_to_memory(row)
        finally:
            conn.close()

    def list_memories(
        self,
        mem_type: Optional[str] = None,
        category: Optional[str] = None,
        active_only: bool = True,
        limit: Optional[int] = None,
    ) -> List[dict]:
        """List memories, optionally filtered by type, category and active flag."""
        conn = _get_conn(self._db_path)
        try:
            conditions: List[str] = []
            params: List[Any] = []
            if mem_type is not None:
                conditions.append("type = ?")
                params.append(mem_type)
            if category is not None:
                conditions.append("category = ?")
                params.append(category)
            if active_only:
                conditions.append("active = 1")
            where = " AND ".join(conditions) if conditions else ""
            query = f"SELECT id, content, type, created_at, updated_at, metadata, active, source, category, vector_json, importance FROM memories {('WHERE ' + where) if where else ''} ORDER BY created_at DESC"
            if limit is not None and limit > 0:
                query += f" LIMIT {int(limit)}"
            rows = conn.execute(query, params).fetchall()
            return [_row_to_memory(r) for r in rows]
        finally:
            conn.close()

    def update_memory(
        self,
        memory_id: str,
        content: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        category: Optional[str] = None,
        importance: Optional[float] = None,
        vector: Optional[List[float]] = None,
    ) -> bool:
        """Update a memory's content, metadata, category, importance, or vector."""
        conn = _get_conn(self._db_path)
        try:
            now = datetime.now(timezone.utc).isoformat()
            sets: List[str] = []
            params: List[Any] = []
            if content is not None:
                cleaned = content.strip()
                if _contains_sensitive_data(cleaned):
                    return False
                sets.append("content = ?")
                params.append(cleaned)
            if metadata is not None:
                sets.append("metadata = ?")
                params.append(json.dumps(metadata))
            if category is not None:
                sets.append("category = ?")
                params.append(category)
            if importance is not None:
                sets.append("importance = ?")
                params.append(float(importance))
            if vector is not None:
                sets.append("vector_json = ?")
                params.append(json.dumps(vector))
            if not sets:
                return False
            sets.append("updated_at = ?")
            params.append(now)
            params.append(memory_id)
            conn.execute(f"UPDATE memories SET {', '.join(sets)} WHERE id = ?", params)
            conn.commit()
            return conn.total_changes > 0
        finally:
            conn.close()

    def delete_memory(self, memory_id: str) -> bool:
        """Soft-delete: mark the memory inactive."""
        conn = _get_conn(self._db_path)
        try:
            now = datetime.now(timezone.utc).isoformat()
            conn.execute("UPDATE memories SET active = 0, updated_at = ? WHERE id = ?", (now, memory_id))
            success = conn.total_changes > 0
            conn.commit()
            return success
        finally:
            conn.close()

    def forget_fact(self, query: str) -> int:
        """Delete memories matching the specified fact or topic string."""
        cleaned = query.strip()
        if not cleaned:
            return 0
        matches = self.search_memory(cleaned, limit=5, min_score=0.2)
        count = 0
        for m in matches:
            if self.delete_memory(m["id"]):
                count += 1
        return count

    def clear_memories(self) -> int:
        """Hard delete all memories."""
        conn = _get_conn(self._db_path)
        try:
            count = conn.execute("DELETE FROM memories").rowcount
            conn.commit()
            return count
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Semantic Search & Relevance Scoring
    # ------------------------------------------------------------------

    def search_memory(
        self,
        query: str,
        mem_type: Optional[str] = None,
        category: Optional[str] = None,
        query_vector: Optional[List[float]] = None,
        limit: int = 3,
        min_score: float = 0.15,
    ) -> List[dict]:
        """Return up to *limit* semantically relevant memories with relevance scores.

        Combines token overlap / TF-IDF similarity, vector cosine similarity (if available),
        and exact matches, boosted by memory importance.
        """
        raw_query = (query or "").strip()
        if not raw_query and not query_vector:
            return []

        all_memories = self.list_memories(mem_type=mem_type, category=category, active_only=True)
        if not all_memories:
            return []

        query_tokens = _tokenize(raw_query) if raw_query else []
        scored_memories: List[Tuple[float, dict]] = []

        q_lower = raw_query.lower() if raw_query else ""

        for m in all_memories:
            content = m.get("content", "")
            content_lower = content.lower()
            doc_tokens = _tokenize(content)
            importance = float(m.get("importance") or 1.0)

            # 1. Exact substring match gets high base score
            exact_bonus = 0.5 if (q_lower and q_lower in content_lower) else 0.0

            # 2. Semantic token overlap similarity
            overlap_score = _compute_similarity(query_tokens, doc_tokens)

            # 3. Optional vector cosine similarity
            vector_score = 0.0
            if query_vector and m.get("vector_json"):
                try:
                    doc_vec = json.loads(m["vector_json"])
                    if isinstance(doc_vec, list) and len(doc_vec) == len(query_vector):
                        dot = sum(a * b for a, b in zip(query_vector, doc_vec))
                        norm_q = math.sqrt(sum(a * a for a in query_vector))
                        norm_d = math.sqrt(sum(b * b for b in doc_vec))
                        if norm_q > 0 and norm_d > 0:
                            vector_score = max(0.0, dot / (norm_q * norm_d))
                except Exception:
                    vector_score = 0.0

            base_score = max(overlap_score, vector_score)
            total_score = min(1.0, (exact_bonus + base_score) * min(1.5, max(0.5, importance)))
            if total_score >= min_score or (not query_tokens and exact_bonus > 0):
                m_with_score = dict(m)
                m_with_score["relevance_score"] = round(total_score, 3)
                scored_memories.append((total_score, m_with_score))

        # Sort by relevance score descending, then by updated_at descending
        scored_memories.sort(key=lambda x: (x[0], x[1].get("updated_at", "")), reverse=True)
        results = [item[1] for item in scored_memories[:limit]]
        return results


# ==============================================================================
# Phase 7G.1 — TaskHistoryManager (Bounded Persistent Safe Task History)
# ==============================================================================

TASK_HISTORY_DB_PATH = os.path.join(os.path.dirname(__file__), "task_history.db")


def _init_task_history_db(db_path: str = TASK_HISTORY_DB_PATH):
    """Initialize task_history table."""
    try:
        conn = sqlite3.connect(db_path)
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS task_history ("
                "id TEXT PRIMARY KEY, "
                "conversation_id TEXT, "
                "intent TEXT NOT NULL, "
                "status TEXT NOT NULL, "
                "completed_steps INTEGER NOT NULL DEFAULT 0, "
                "total_steps INTEGER NOT NULL DEFAULT 1, "
                "summary TEXT, "
                "result_summary TEXT, "
                "created_at TEXT NOT NULL, "
                "updated_at TEXT NOT NULL, "
                "completed_at TEXT"
                ")"
            )
            conn.commit()
        finally:
            conn.close()
    except Exception:
        pass


class TaskHistoryManager:
    """Safe, bounded persistent task history storage (max 100 records)."""

    def __init__(self, db_path: str = TASK_HISTORY_DB_PATH, max_records: int = 100) -> None:
        self._db_path = db_path
        self._max_records = max_records
        _init_task_history_db(self._db_path)

    def _get_conn(self) -> sqlite3.Connection:
        _init_task_history_db(self._db_path)
        return sqlite3.connect(self._db_path)

    def _enforce_bound(self, conn: sqlite3.Connection) -> None:
        """Enforce maximum record bound by deleting oldest records."""
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM task_history")
        count = cursor.fetchone()[0]
        if count > self._max_records:
            excess = count - self._max_records
            cursor.execute(
                "DELETE FROM task_history WHERE id IN ("
                "SELECT id FROM task_history ORDER BY created_at ASC LIMIT ?"
                ")",
                (excess,),
            )

    def record_task_completion(
        self,
        conversation_id: str,
        intent: str,
        status: str,
        completed_steps: int,
        total_steps: int,
        summary: Optional[str] = None,
        result_summary: Optional[str] = None,
    ) -> Optional[str]:
        """Record a completed, cancelled, expired, or interrupted task safely."""
        cleaned_intent = (intent or "").strip()
        cleaned_summary = (summary or "").strip()
        cleaned_result = (result_summary or "").strip()

        if _contains_sensitive_data(cleaned_intent) or _contains_sensitive_data(cleaned_summary) or _contains_sensitive_data(cleaned_result):
            return None

        record_id = uuid.uuid4().hex[:12]
        now_iso = datetime.now(timezone.utc).isoformat()

        try:
            conn = self._get_conn()
            try:
                conn.execute(
                    "INSERT INTO task_history "
                    "(id, conversation_id, intent, status, completed_steps, total_steps, summary, result_summary, created_at, updated_at, completed_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        record_id,
                        conversation_id,
                        cleaned_intent,
                        status,
                        completed_steps,
                        total_steps,
                        cleaned_summary or None,
                        cleaned_result or None,
                        now_iso,
                        now_iso,
                        now_iso if status in ("completed", "cancelled", "expired") else None,
                    ),
                )
                self._enforce_bound(conn)
                conn.commit()
                return record_id
            finally:
                conn.close()
        except Exception:
            return None

    def update_history_record(
        self,
        record_id: str,
        status: Optional[str] = None,
        summary: Optional[str] = None,
        result_summary: Optional[str] = None,
    ) -> bool:
        """Update an existing task history record."""
        now_iso = datetime.now(timezone.utc).isoformat()
        try:
            conn = self._get_conn()
            try:
                updates = ["updated_at = ?"]
                params: List[Any] = [now_iso]

                if status:
                    updates.append("status = ?")
                    params.append(status)
                    if status in ("completed", "cancelled", "expired"):
                        updates.append("completed_at = ?")
                        params.append(now_iso)

                if summary is not None:
                    if not _contains_sensitive_data(summary):
                        updates.append("summary = ?")
                        params.append(summary.strip())

                if result_summary is not None:
                    if not _contains_sensitive_data(result_summary):
                        updates.append("result_summary = ?")
                        params.append(result_summary.strip())

                params.append(record_id)
                query = f"UPDATE task_history SET {', '.join(updates)} WHERE id = ?"
                cursor = conn.cursor()
                cursor.execute(query, params)
                conn.commit()
                return cursor.rowcount > 0
            finally:
                conn.close()
        except Exception:
            return False

    def list_history(self, limit: int = 50, conversation_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """List task history records ordered by recency."""
        try:
            conn = self._get_conn()
            try:
                cursor = conn.cursor()
                if conversation_id:
                    cursor.execute(
                        "SELECT id, conversation_id, intent, status, completed_steps, total_steps, summary, result_summary, created_at, updated_at, completed_at "
                        "FROM task_history WHERE conversation_id = ? ORDER BY created_at DESC LIMIT ?",
                        (conversation_id, limit),
                    )
                else:
                    cursor.execute(
                        "SELECT id, conversation_id, intent, status, completed_steps, total_steps, summary, result_summary, created_at, updated_at, completed_at "
                        "FROM task_history ORDER BY created_at DESC LIMIT ?",
                        (limit,),
                    )
                rows = cursor.fetchall()
                results = []
                for row in rows:
                    results.append({
                        "id": row[0],
                        "conversation_id": row[1],
                        "intent": row[2],
                        "status": row[3],
                        "completed_steps": row[4],
                        "total_steps": row[5],
                        "summary": row[6],
                        "result_summary": row[7],
                        "created_at": row[8],
                        "updated_at": row[9],
                        "completed_at": row[10],
                    })
                return results
            finally:
                conn.close()
        except Exception:
            return []

    def search_history(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Search task history by query keyword in intent or summary."""
        cleaned = (query or "").strip().lower()
        if not cleaned:
            return self.list_history(limit=limit)
        try:
            conn = self._get_conn()
            try:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT id, conversation_id, intent, status, completed_steps, total_steps, summary, result_summary, created_at, updated_at, completed_at "
                    "FROM task_history WHERE LOWER(intent) LIKE ? OR LOWER(summary) LIKE ? ORDER BY created_at DESC LIMIT ?",
                    (f"%{cleaned}%", f"%{cleaned}%", limit),
                )
                rows = cursor.fetchall()
                results = []
                for row in rows:
                    results.append({
                        "id": row[0],
                        "conversation_id": row[1],
                        "intent": row[2],
                        "status": row[3],
                        "completed_steps": row[4],
                        "total_steps": row[5],
                        "summary": row[6],
                        "result_summary": row[7],
                        "created_at": row[8],
                        "updated_at": row[9],
                        "completed_at": row[10],
                    })
                return results
            finally:
                conn.close()
        except Exception:
            return []

    def recall_history(
        self,
        query: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """Retrieve bounded, relevant task history with optional status filtering."""
        limit = min(max(1, limit), 5)  # Strict max 5 bound
        cleaned_query = (query or "").strip().lower()
        cleaned_status = (status or "").strip().lower() if status else None

        try:
            conn = self._get_conn()
            try:
                cursor = conn.cursor()
                conditions = []
                params: List[Any] = []

                if cleaned_status:
                    if cleaned_status in ("completed", "finished", "done"):
                        conditions.append("status = 'completed'")
                    elif cleaned_status in ("unfinished", "interrupted", "cancelled", "expired", "failed"):
                        conditions.append("status IN ('interrupted', 'cancelled', 'expired', 'failed')")
                    else:
                        conditions.append("status = ?")
                        params.append(cleaned_status)

                if cleaned_query:
                    conditions.append("(LOWER(intent) LIKE ? OR LOWER(summary) LIKE ?)")
                    params.extend([f"%{cleaned_query}%", f"%{cleaned_query}%"])

                where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
                query_sql = (
                    f"SELECT id, conversation_id, intent, status, completed_steps, total_steps, summary, result_summary, created_at, updated_at, completed_at "
                    f"FROM task_history {where_clause} ORDER BY created_at DESC LIMIT ?"
                )
                params.append(limit)
                cursor.execute(query_sql, params)
                rows = cursor.fetchall()
                results = []
                for row in rows:
                    results.append({
                        "id": row[0],
                        "conversation_id": row[1],
                        "intent": row[2],
                        "status": row[3],
                        "completed_steps": row[4],
                        "total_steps": row[5],
                        "summary": row[6],
                        "result_summary": row[7],
                        "created_at": row[8],
                        "updated_at": row[9],
                        "completed_at": row[10],
                    })
                return results
            finally:
                conn.close()
        except Exception:
            return []

    def format_history_summary(
        self,
        query: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 5,
    ) -> str:
        """Format historical tasks as a concise, voice-friendly summary within a 2000 character budget."""
        records = self.recall_history(query=query, status=status, limit=limit)
        if not records:
            return "I don't have a matching task in my history."

        items = []
        for r in records:
            intent = r["intent"]
            st = r["status"]
            comp = r["completed_steps"]
            tot = r["total_steps"]
            summary_part = f": {r['summary']}" if r.get("summary") else ""
            items.append(f"- {intent} ({st}, {comp}/{tot} steps completed){summary_part}")

        full_text = "Here are the matching tasks:\n" + "\n".join(items)
        if len(full_text) > 2000:
            full_text = full_text[:1990] + "..."
        return full_text

    def delete_history_record(self, record_id: str) -> bool:
        """Delete a single task history record."""
        try:
            conn = self._get_conn()
            try:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM task_history WHERE id = ?", (record_id,))
                conn.commit()
                return cursor.rowcount > 0
            finally:
                conn.close()
        except Exception:
            return False

    def clear_completed(self) -> int:
        """Delete all completed/finished task history records."""
        try:
            conn = self._get_conn()
            try:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM task_history WHERE status = 'completed'")
                count = cursor.rowcount
                conn.commit()
                return count
            finally:
                conn.close()
        except Exception:
            return 0

    def delete_matching(self, query: str) -> int:
        """Delete task history records matching a keyword query."""
        cleaned = (query or "").strip().lower()
        if not cleaned:
            return 0
        try:
            conn = self._get_conn()
            try:
                cursor = conn.cursor()
                cursor.execute(
                    "DELETE FROM task_history WHERE LOWER(intent) LIKE ? OR LOWER(summary) LIKE ?",
                    (f"%{cleaned}%", f"%{cleaned}%"),
                )
                count = cursor.rowcount
                conn.commit()
                return count
            finally:
                conn.close()
        except Exception:
            return 0

    def clear_history(self) -> int:
        """Clear all task history records."""
        try:
            conn = self._get_conn()
            try:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM task_history")
                count = cursor.rowcount
                conn.commit()
                return count
            finally:
                conn.close()
        except Exception:
            return 0


# ==============================================================================
# Phase 7O: Action Memory & Learned Workflow Patterns
# ==============================================================================

class WorkflowPatternManager:
    """Lightweight persistent manager for learned user workflows and action patterns."""

    def __init__(self, memory_manager: MemoryManager):
        self._memory = memory_manager

    def save_workflow(self, name: str, steps: List[str], description: Optional[str] = None) -> Optional[str]:
        """Save an explicit or learned high-level action pattern (max 10 steps)."""
        cleaned_name = (name or "").strip()
        if not cleaned_name or not steps:
            return None
        safe_steps = [str(s).strip() for s in steps if str(s).strip()][:10]
        if not safe_steps:
            return None

        content = f"Workflow '{cleaned_name}': " + " -> ".join(safe_steps)
        metadata = {
            "workflow_name": cleaned_name,
            "steps": safe_steps,
            "description": description or "",
            "frequency": 1,
        }

        # Check if already exists to update
        existing = self.get_workflow(cleaned_name)
        if existing:
            freq = existing.get("metadata", {}).get("frequency", 1) + 1
            metadata["frequency"] = freq
            self._memory.update_memory(existing["id"], content, metadata=metadata)
            return existing["id"]

        return self._memory.add_memory(
            content=content,
            mem_type="workflow_pattern",
            metadata=metadata,
            category="workflow",
            importance=1.5,
        )

    def get_workflow(self, name: str) -> Optional[Dict[str, Any]]:
        """Retrieve a saved workflow by name/label."""
        cleaned = (name or "").strip().lower()
        if not cleaned:
            return None
        all_workflows = self.list_workflows()
        for w in all_workflows:
            w_name = str(w.get("metadata", {}).get("workflow_name", "")).lower()
            if w_name == cleaned or cleaned in w_name:
                return w
        return None

    def list_workflows(self) -> List[Dict[str, Any]]:
        """List all saved active workflow patterns."""
        memories = self._memory.list_memories(active_only=True)
        return [m for m in memories if m.get("type") == "workflow_pattern"]

    def delete_workflow(self, name: str) -> bool:
        """Delete a saved workflow by name/label."""
        target = self.get_workflow(name)
        if target:
            return self._memory.delete_memory(target["id"])
        return False


# ==============================================================================
# Phase 8A: Persistent Mission & Multi-Session Execution Bridge
# ==============================================================================

@dataclass
class PersistentMission:
    """Bounded, safe representation of a multi-session high-level persistent mission."""
    mission_id: str
    objective: str
    steps: List[str] = field(default_factory=list)  # Max 20 steps
    completed_steps: List[int] = field(default_factory=list)
    current_step: int = 1
    status: str = "active"  # "active", "paused", "completed", "failed", "blocked", "cancelled"
    priority: str = "normal"  # "low", "normal", "high"
    deadline: Optional[str] = None
    recent_references: List[str] = field(default_factory=list)  # Max 10 references
    replanning_count: int = 0  # Max 3 replanning cycles
    summary: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class PersistentMissionManager:
    """Persistent storage and lifecycle manager for long-running missions (max 10 active)."""

    def __init__(self, memory_manager: MemoryManager):
        self._memory = memory_manager

    def save_mission(self, mission: PersistentMission) -> Optional[str]:
        """Persist or update mission state in memory database without sensitive payloads."""
        if not mission.objective or not mission.mission_id:
            return None
        safe_steps = [str(s).strip() for s in mission.steps if str(s).strip()][:20]
        safe_refs = [str(r).strip() for r in mission.recent_references if str(r).strip()][:10]

        metadata = {
            "mission_id": mission.mission_id,
            "objective": mission.objective,
            "steps": safe_steps,
            "completed_steps": mission.completed_steps,
            "current_step": mission.current_step,
            "status": mission.status,
            "priority": mission.priority,
            "deadline": mission.deadline,
            "recent_references": safe_refs,
            "replanning_count": mission.replanning_count,
            "summary": mission.summary,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        content = f"Persistent Mission [{mission.mission_id}]: {mission.objective} (Status: {mission.status}, Step: {mission.current_step}/{max(1, len(safe_steps))})"

        existing = self.get_mission(mission.mission_id) or self.get_mission_by_objective(mission.objective)
        if existing:
            self._memory.update_memory(existing["id"], content, metadata=metadata)
            return existing["id"]

        # Enforce max 10 active missions
        active = [m for m in self.list_missions() if m.status in ("active", "paused", "blocked")]
        if len(active) >= 10:
            return None

        return self._memory.add_memory(
            content=content,
            mem_type="persistent_mission",
            metadata=metadata,
            category="mission",
            importance=2.0,
        )

    def get_mission(self, mission_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve mission record by ID."""
        cleaned = (mission_id or "").strip().lower()
        if not cleaned:
            return None
        for m in self._memory.list_memories(active_only=True):
            if m.get("type") == "persistent_mission":
                if str(m.get("metadata", {}).get("mission_id", "")).lower() == cleaned:
                    return m
        return None

    def get_mission_by_objective(self, query: str) -> Optional[Dict[str, Any]]:
        """Retrieve matching mission by keyword in objective."""
        cleaned = (query or "").strip().lower()
        if not cleaned:
            return None
        for m in self._memory.list_memories(active_only=True):
            if m.get("type") == "persistent_mission":
                obj = str(m.get("metadata", {}).get("objective", "")).lower()
                mid = str(m.get("metadata", {}).get("mission_id", "")).lower()
                if cleaned in obj or cleaned in mid or obj in cleaned:
                    return m
        return None

    def list_missions(self) -> List[PersistentMission]:
        """List all active and paused missions as PersistentMission models."""
        res = []
        for m in self._memory.list_memories(active_only=True):
            if m.get("type") == "persistent_mission":
                meta = m.get("metadata", {})
                res.append(
                    PersistentMission(
                        mission_id=meta.get("mission_id", m["id"][:8]),
                        objective=meta.get("objective", ""),
                        steps=meta.get("steps", []),
                        completed_steps=meta.get("completed_steps", []),
                        current_step=meta.get("current_step", 1),
                        status=meta.get("status", "active"),
                        recent_references=meta.get("recent_references", []),
                        replanning_count=meta.get("replanning_count", 0),
                        summary=meta.get("summary", ""),
                        created_at=m.get("created_at", ""),
                        updated_at=meta.get("updated_at", m.get("updated_at", "")),
                    )
                )
        return res