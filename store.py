# -*- coding: utf-8 -*-
"""SQLite 存储层。

两个工程细节（面试可以直接讲）：
1. 幂等落库：app_id 由 (公司 | 岗位 | 归一化日期) 的 hash 生成，重复写入不产生脏行。
2. 30 天去重：同一公司同一岗位在窗口内只推荐一次，避免 Agent 反复输出同一条建议。
"""
from __future__ import annotations

import hashlib
import sqlite3
from datetime import datetime, timedelta, timezone

import config
from schema import Application

_SCHEMA = """
CREATE TABLE IF NOT EXISTS applications (
    app_id      TEXT PRIMARY KEY,
    company     TEXT NOT NULL,
    title       TEXT NOT NULL,
    city        TEXT,
    score       INTEGER,
    status      TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    note        TEXT
);
CREATE INDEX IF NOT EXISTS idx_company_title ON applications (company, title);
"""


def _now() -> datetime:
    return datetime.now(timezone.utc).astimezone()


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _conn() as conn:
        conn.executescript(_SCHEMA)


def make_app_id(company: str, title: str, day: str | None = None) -> str:
    day = day or _now().strftime("%Y-%m-%d")
    raw = f"{company.strip()}|{title.strip()}|{day}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def find_recent(company: str, title: str, window_days: int = config.DEDUP_WINDOW_DAYS) -> Application | None:
    """在去重窗口内查找同公司同岗位的既有记录。"""
    since = (_now() - timedelta(days=window_days)).isoformat()
    with _conn() as conn:
        row = conn.execute(
            """SELECT * FROM applications
               WHERE company = ? AND title = ? AND created_at >= ?
               ORDER BY created_at DESC LIMIT 1""",
            (company.strip(), title.strip(), since),
        ).fetchone()
    if not row:
        return None
    return Application(
        app_id=row["app_id"],
        company=row["company"],
        title=row["title"],
        city=row["city"] or "",
        score=row["score"] or 0,
        status=row["status"] or "",
        created_at=row["created_at"],
        dedup_hit=True,
    )


def upsert_application(
    company: str,
    title: str,
    city: str = "",
    score: int = 0,
    status: str = "suggested",
    note: str = "",
) -> Application:
    """幂等写入：同一天同岗位重复调用只有第一次会 INSERT。"""
    init_db()
    app_id = make_app_id(company, title)
    now = _now().isoformat()
    with _conn() as conn:
        conn.execute(
            """INSERT INTO applications (app_id, company, title, city, score, status, created_at, updated_at, note)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(app_id) DO UPDATE SET
                   score = excluded.score,
                   status = excluded.status,
                   updated_at = excluded.updated_at,
                   note = excluded.note""",
            (app_id, company.strip(), title.strip(), city, score, status, now, now, note),
        )
        row = conn.execute("SELECT * FROM applications WHERE app_id = ?", (app_id,)).fetchone()
    return Application(
        app_id=row["app_id"],
        company=row["company"],
        title=row["title"],
        city=row["city"] or "",
        score=row["score"] or 0,
        status=row["status"] or "",
        created_at=row["created_at"],
    )


def list_applications(limit: int = 200) -> list[Application]:
    init_db()
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM applications ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [
        Application(
            app_id=r["app_id"],
            company=r["company"],
            title=r["title"],
            city=r["city"] or "",
            score=r["score"] or 0,
            status=r["status"] or "",
            created_at=r["created_at"],
        )
        for r in rows
    ]


def count() -> int:
    init_db()
    with _conn() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM applications").fetchone()[0])
