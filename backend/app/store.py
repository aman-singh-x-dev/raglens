from __future__ import annotations
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .corpus import SEED_DOCUMENTS

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
DB_PATH = DATA / "rag_eval.db"
DATA.mkdir(exist_ok=True)


@contextmanager
def db():
    con = sqlite3.connect(DB_PATH, timeout=15.0)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def init_db() -> None:
    with db() as con:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                category TEXT NOT NULL,
                content TEXT NOT NULL,
                is_seed INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS eval_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                summary TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS query_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                query TEXT NOT NULL,
                mode TEXT NOT NULL,
                chunk_strategy TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                faithfulness REAL NOT NULL
            );
            """
        )
        cnt = con.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        if cnt == 0:
            seed_corpus(con)
        else:
            now = datetime.now(timezone.utc).isoformat()
            for doc in SEED_DOCUMENTS:
                con.execute(
                    "INSERT INTO documents(id, title, category, content, is_seed, created_at) VALUES(?,?,?,?,1,?) "
                    "ON CONFLICT(id) DO UPDATE SET title=excluded.title, category=excluded.category, content=excluded.content WHERE documents.is_seed=1",
                    (doc["id"], doc["title"], doc["category"], doc["content"], now),
                )


def seed_corpus(con: sqlite3.Connection) -> None:
    now = datetime.now(timezone.utc).isoformat()
    con.execute("DELETE FROM documents")
    for doc in SEED_DOCUMENTS:
        con.execute(
            "INSERT INTO documents(id, title, category, content, is_seed, created_at) VALUES(?,?,?,?,1,?)",
            (doc["id"], doc["title"], doc["category"], doc["content"], now),
        )


def reset_corpus() -> int:
    with db() as con:
        seed_corpus(con)
        return con.execute("SELECT COUNT(*) FROM documents").fetchone()[0]


def list_documents() -> list[dict[str, Any]]:
    with db() as con:
        rows = con.execute("SELECT id, title, category, content, is_seed, created_at FROM documents ORDER BY id").fetchall()
        return [dict(r) for r in rows]


def add_document(doc_id: str, title: str, category: str, content: str) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    with db() as con:
        con.execute(
            "INSERT INTO documents(id, title, category, content, is_seed, created_at) VALUES(?,?,?,?,0,?) "
            "ON CONFLICT(id) DO UPDATE SET title=excluded.title, category=excluded.category, content=excluded.content, created_at=excluded.created_at",
            (doc_id, title, category, content, now),
        )
    return {"id": doc_id, "title": title, "category": category, "content": content, "is_seed": 0, "created_at": now}


def delete_document(doc_id: str) -> str:
    """Delete a user-uploaded document; protects seed benchmark documents."""
    with db() as con:
        row = con.execute("SELECT is_seed FROM documents WHERE id=?", (doc_id,)).fetchone()
        if row is None:
            return "not_found"
        if row["is_seed"]:
            return "seed_protected"
        con.execute("DELETE FROM documents WHERE id=?", (doc_id,))
        return "deleted"


def save_eval_run(summary: dict[str, Any]) -> None:
    with db() as con:
        con.execute(
            "INSERT INTO eval_runs(ts, summary) VALUES(?,?)",
            (datetime.now(timezone.utc).isoformat(), json.dumps(summary)),
        )


def list_eval_runs(limit: int = 10) -> list[dict[str, Any]]:
    with db() as con:
        rows = con.execute("SELECT id, ts, summary FROM eval_runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [{"id": r["id"], "ts": r["ts"], **json.loads(r["summary"])} for r in rows]


def log_query(query: str, mode: str, chunk_strategy: str, latency_ms: float, faithfulness: float) -> None:
    with db() as con:
        con.execute(
            "INSERT INTO query_logs(ts, query, mode, chunk_strategy, latency_ms, faithfulness) VALUES(?,?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(), query, mode, chunk_strategy, latency_ms, faithfulness),
        )


def list_query_logs(limit: int = 25) -> list[dict[str, Any]]:
    with db() as con:
        rows = con.execute("SELECT * FROM query_logs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]


def clear_query_logs() -> int:
    """Clear logged query history without modifying documents or evaluation runs."""
    with db() as con:
        cur = con.execute("DELETE FROM query_logs")
        return cur.rowcount
