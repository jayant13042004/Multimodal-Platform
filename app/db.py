"""SQLite (WAL mode) shared by the API and all workers. Swap for Postgres + pgvector to scale out."""
import sqlite3, time, uuid, json
from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS media(
  id TEXT PRIMARY KEY, filename TEXT, kind TEXT, path TEXT,
  status TEXT DEFAULT 'queued', duration REAL, summary TEXT, action_items TEXT, topics TEXT,
  created REAL);
CREATE TABLE IF NOT EXISTS jobs(
  id TEXT PRIMARY KEY, media_id TEXT, status TEXT, stage TEXT, progress INTEGER DEFAULT 0,
  error TEXT, created REAL, updated REAL);
CREATE TABLE IF NOT EXISTS chunks(
  id INTEGER PRIMARY KEY AUTOINCREMENT, media_id TEXT, kind TEXT,   -- speech | scene | image
  start REAL, end REAL, speaker TEXT, text TEXT, frame TEXT, embedding BLOB);
CREATE INDEX IF NOT EXISTS idx_chunks_media ON chunks(media_id, start);
"""

def conn() -> sqlite3.Connection:
    c = sqlite3.connect(config.DB_PATH, timeout=30)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    return c

def init():
    with conn() as c:
        c.executescript(SCHEMA)

def query(sql, args=()):
    c = conn()
    try:
        return [dict(r) for r in c.execute(sql, args).fetchall()]
    finally:
        c.close()

def one(sql, args=()):
    rows = query(sql, args)
    return rows[0] if rows else None

def execute(sql, args=()):
    c = conn()
    try:
        with c:
            return c.execute(sql, args).lastrowid
    finally:
        c.close()

# ---- jobs -----------------------------------------------------------------
def create_job(media_id: str) -> str:
    jid = uuid.uuid4().hex[:12]
    now = time.time()
    execute("INSERT INTO jobs(id,media_id,status,stage,progress,created,updated) VALUES(?,?,?,?,?,?,?)",
            (jid, media_id, "queued", "queued", 0, now, now))
    execute("UPDATE media SET status='queued' WHERE id=?", (media_id,))
    return jid

def update_job(media_id: str, status: str, stage: str, progress: int, error: str | None = None):
    """Updates the latest job for this media and mirrors status onto the media row."""
    job = one("SELECT id FROM jobs WHERE media_id=? ORDER BY created DESC LIMIT 1", (media_id,))
    if job:
        execute("UPDATE jobs SET status=?,stage=?,progress=?,error=?,updated=? WHERE id=?",
                (status, stage, progress, error, time.time(), job["id"]))
    execute("UPDATE media SET status=? WHERE id=?", (status, media_id))

def dumps(x): return json.dumps(x, ensure_ascii=False)
