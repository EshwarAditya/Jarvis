"""Fast SQLite-backed local file index inspired by JARVIS-master `file_index.py`."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional

DEFAULT_INDEX_DB = Path(__file__).resolve().parent.parent / "memory" / "file_index.db"
_SKIP_DIRS = frozenset({".git", "node_modules", ".venv", "venv", "__pycache__", ".pytest_cache", "AppData"})


class FileIndex:
    """Indexes file names/paths in SQLite for fast multi-token local search."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(DEFAULT_INDEX_DB if db_path is None else db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS indexed_files (
                    path TEXT PRIMARY KEY,
                    name_low TEXT NOT NULL,
                    ext TEXT NOT NULL,
                    size INTEGER NOT NULL,
                    mtime REAL NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_name_low ON indexed_files(name_low)")
            conn.commit()

    def build_index(self, roots: List[Path], *, max_depth: int = 5, max_files: int = 5000) -> int:
        rows: List[tuple] = []
        for root in roots:
            root = Path(root)
            if not root.exists() or not root.is_dir():
                continue
            base_depth = len(root.parts)
            for dirpath, dirnames, filenames in os.walk(root):
                if len(Path(dirpath).parts) - base_depth >= max_depth:
                    dirnames[:] = []
                else:
                    dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
                for fname in filenames:
                    full = Path(dirpath) / fname
                    if full.resolve() == self.db_path.resolve():
                        continue
                    try:
                        st = full.stat()
                    except OSError:
                        continue
                    rows.append((str(full), fname.lower(), full.suffix.lower(), int(st.st_size), float(st.st_mtime)))
                    if len(rows) >= max_files:
                        break
                if len(rows) >= max_files:
                    break
        with self._connect() as conn:
            conn.execute("DELETE FROM indexed_files")
            conn.executemany(
                "INSERT OR REPLACE INTO indexed_files (path, name_low, ext, size, mtime) VALUES (?, ?, ?, ?, ?)",
                rows,
            )
            conn.commit()
        return len(rows)

    def search(self, query: str, *, ext: str = "", limit: int = 25) -> List[Dict[str, object]]:
        tokens = [t.strip().lower() for t in (query or "").split() if t.strip()]
        clauses: List[str] = []
        params: List[object] = []
        for tok in tokens:
            clauses.append("name_low LIKE ?")
            params.append(f"%{tok}%")
        if ext:
            norm_ext = ext.lower() if ext.startswith(".") else f".{ext.lower()}"
            clauses.append("ext = ?")
            params.append(norm_ext)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT path, ext, size, mtime FROM indexed_files {where} ORDER BY mtime DESC LIMIT ?"
        params.append(max(1, min(int(limit), 100)))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            {"path": str(r["path"]), "ext": str(r["ext"]), "size": int(r["size"]), "mtime": float(r["mtime"])}
            for r in rows
        ]
