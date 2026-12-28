"""Store query text only, never the result rows."""

import sqlite3
from contextlib import closing
from pathlib import Path


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE IF NOT EXISTS saved_queries (name TEXT PRIMARY KEY, sql TEXT NOT NULL)")
    return conn


def load_queries(path: Path) -> dict[str, str]:
    with closing(_connect(path)) as conn:
        return dict(conn.execute("SELECT name, sql FROM saved_queries ORDER BY name"))


def save_query(path: Path, name: str, sql: str) -> None:
    if not name.strip() or not sql.strip():
        raise ValueError("저장할 이름과 SQL을 입력하세요.")
    with closing(_connect(path)) as conn, conn:
        try:
            conn.execute("INSERT INTO saved_queries VALUES (?, ?)", (name.strip(), sql))
        except sqlite3.IntegrityError as exc:
            raise ValueError("같은 이름의 쿼리가 있습니다. 다른 이름으로 저장하세요.") from exc
