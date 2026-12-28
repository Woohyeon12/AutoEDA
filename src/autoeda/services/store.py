import json
import sqlite3
from contextlib import closing
from pathlib import Path

from autoeda import __version__


class History:
    def __init__(self, path: Path):
        self.path = path
        with closing(sqlite3.connect(path)) as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS runs(
                id INTEGER PRIMARY KEY, stamp TEXT DEFAULT CURRENT_TIMESTAMP,
                name TEXT, digest TEXT, rows INTEGER, score REAL, schema_json TEXT, settings TEXT, version TEXT);
            CREATE TABLE IF NOT EXISTS feedback(features TEXT PRIMARY KEY, label TEXT);""")

    def query(self, sql: str, *params):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.row_factory = sqlite3.Row
            return [dict(r) for r in db.execute(sql, params)]

    def save(self, name, digest, rows, score, schema, settings):
        self.query(
            "INSERT INTO runs(name,digest,rows,score,schema_json,settings,version) VALUES(?,?,?,?,?,?,?)",
            name,
            digest,
            rows,
            score,
            json.dumps(schema),
            settings,
            __version__,
        )

    def previous(self, name):
        row = self.query("SELECT schema_json FROM runs WHERE name=? ORDER BY id DESC LIMIT 1", name)
        return json.loads(row[0]["schema_json"]) if row else None

    def correct(self, features, label):
        self.query(
            "INSERT OR REPLACE INTO feedback VALUES(?,?)", json.dumps(features, sort_keys=True), label
        )

    def feedback(self):
        return [
            (json.loads(r["features"]), r["label"])
            for r in self.query("SELECT * FROM feedback ORDER BY features")
        ]

    def recent(self):
        return self.query(
            "SELECT stamp AS UTC,name,rows,score,version,substr(digest,1,12) AS hash FROM runs ORDER BY id DESC LIMIT 50"
        )
