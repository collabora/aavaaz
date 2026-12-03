import hashlib
import json
import secrets
import sqlite3
import time
from contextlib import closing, contextmanager
from pathlib import Path


def digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class MeetingStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(mode=0o600, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS meetings (
                    id TEXT PRIMARY KEY,
                    owner TEXT NOT NULL,
                    title TEXT NOT NULL,
                    started INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    notes TEXT,
                    error TEXT,
                    end_reason TEXT
                );
                CREATE TABLE IF NOT EXISTS segments (
                    meeting TEXT NOT NULL REFERENCES meetings(id),
                    start REAL NOT NULL,
                    end REAL NOT NULL,
                    text TEXT NOT NULL,
                    speaker TEXT,
                    PRIMARY KEY (meeting, start, end, text)
                );
                CREATE TABLE IF NOT EXISTS credentials (
                    digest TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    meeting TEXT,
                    expires INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS credential_meeting ON credentials(meeting, kind);
            """)

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            yield db

    def issue(self, kind, subject, lifetime, *, meeting=None):
        token = secrets.token_urlsafe(24)
        now = int(time.time())
        with self.connect() as db:
            db.execute("DELETE FROM credentials WHERE expires <= ?", (now,))
            db.execute(
                "INSERT INTO credentials VALUES (?, ?, ?, ?, ?)",
                (digest(token), kind, subject, meeting, now + lifetime),
            )
        return token

    def credential(self, token, kind, *, meeting=None):
        if not token or len(token) > 128:
            return None
        match = "digest = ? AND kind = ? AND meeting IS ? AND expires > ?"
        args = (digest(token), kind, meeting, int(time.time()))
        with self.connect() as db:
            return db.execute(f"SELECT * FROM credentials WHERE {match}", args).fetchone()

    def exchange(self, code, kind, new_kind, lifetime, *, meeting=None):
        token = secrets.token_urlsafe(24)
        now = int(time.time())
        with self.connect() as db:
            previous = db.execute(
                """
                DELETE FROM credentials
                WHERE digest = ? AND kind = ? AND meeting IS ? AND expires > ?
                RETURNING subject
                """,
                (digest(code), kind, meeting, now),
            ).fetchone()
            if not previous:
                return None
            db.execute(
                "INSERT INTO credentials VALUES (?, ?, ?, NULL, ?)",
                (digest(token), new_kind, previous["subject"], now + lifetime),
            )
        return token

    def revoke(self, token, kind):
        with self.connect() as db:
            db.execute(
                "DELETE FROM credentials WHERE digest = ? AND kind = ?", (digest(token), kind)
            )

    def create(self, owner, title):
        meeting = secrets.token_urlsafe(12)
        with self.connect() as db:
            db.execute(
                "INSERT INTO meetings (id, owner, title, started, status) "
                "VALUES (?, ?, ?, ?, 'live')",
                (meeting, owner, title, int(time.time())),
            )
        return meeting

    def meeting(self, meeting):
        with self.connect() as db:
            return db.execute("SELECT * FROM meetings WHERE id = ?", (meeting,)).fetchone()

    def list_for(self, owner):
        with self.connect() as db:
            return db.execute(
                "SELECT id, title, started, status FROM meetings WHERE owner = ? "
                "ORDER BY started DESC LIMIT 100",
                (owner,),
            ).fetchall()

    def revoke_attendee_links(self, meeting):
        with self.connect() as db:
            db.execute(
                "DELETE FROM credentials WHERE meeting = ? AND kind = 'attendee'", (meeting,)
            )

    def add_segments(self, meeting, segments):
        with self.connect() as db:
            cursor = db.executemany(
                "INSERT OR IGNORE INTO segments VALUES (?, ?, ?, ?, ?)",
                [(meeting, start, end, text, speaker) for start, end, text, speaker in segments],
            )
            return cursor.rowcount

    def segments(self, meeting):
        with self.connect() as db:
            return [
                dict(row)
                for row in db.execute(
                    "SELECT start, end, text, speaker FROM segments "
                    "WHERE meeting = ? ORDER BY start, end",
                    (meeting,),
                )
            ]

    def update_notes(self, meeting, notes=None, *, error=None):
        with self.connect() as db:
            db.execute(
                "UPDATE meetings SET notes = COALESCE(?, notes), error = ? WHERE id = ?",
                (json.dumps(notes) if notes is not None else None, error, meeting),
            )

    def interrupt_live(self):
        with self.connect() as db:
            rows = db.execute(
                "UPDATE meetings SET status = 'interrupted', end_reason = ? "
                "WHERE status = 'live' RETURNING id",
                ("The notes service restarted during the meeting",),
            ).fetchall()
        return [row["id"] for row in rows]

    def delete(self, meeting):
        with self.connect() as db:
            db.execute("DELETE FROM credentials WHERE meeting = ?", (meeting,))
            db.execute("DELETE FROM segments WHERE meeting = ?", (meeting,))
            db.execute("DELETE FROM meetings WHERE id = ?", (meeting,))

    def end(self, meeting, status, end_reason):
        with self.connect() as db:
            db.execute(
                "UPDATE meetings SET status = ?, end_reason = ? WHERE id = ?",
                (status, end_reason, meeting),
            )
