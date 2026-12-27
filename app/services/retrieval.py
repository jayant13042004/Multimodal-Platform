"""Embeddings, indexing, cross-media semantic search, timestamp lookup, RAG Q&A."""
import hashlib, re
import numpy as np
from .. import config, db
from . import llm

_model = None
DIM = 256

def embed(texts: list[str]) -> np.ndarray:
    if config.MOCK_MODELS:  # feature-hashing bag of words: deterministic, no downloads
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(config.EMBED_MODEL)
    return _model.encode(texts, normalize_embeddings=True).astype(np.float32)

def index_chunks(media_id: str, chunks: list[dict]):
    if not chunks:
        return
    vecs = embed([c["text"] for c in chunks])
    c = db.conn()
    with c:
        c.executemany(
            "INSERT INTO chunks(media_id,kind,start,end,speaker,text,frame,embedding) VALUES(?,?,?,?,?,?,?,?)",
            [(media_id, ch["kind"], ch["start"], ch["end"], ch.get("speaker"), ch["text"],
              ch.get("frame"), v.tobytes()) for ch, v in zip(chunks, vecs)])
    c.close()

_cache = {"key": None, "ids": None, "mat": None}

def _matrix():
    key = db.one("SELECT COUNT(*) n, COALESCE(MAX(id),0) m FROM chunks")
    key = (key["n"], key["m"])
    if _cache["key"] != key:  # rebuild only when the index changed
        rows = db.query("SELECT id, embedding FROM chunks")
        _cache.update(key=key, ids=[r["id"] for r in rows],
                      mat=np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
                      if rows else np.zeros((0, 1), dtype=np.float32))
    return _cache["ids"], _cache["mat"]

def search(query: str, k=8, media_ids: list[str] | None = None, kinds: list[str] | None = None) -> list[dict]:
    ids, mat = _matrix()
    if not ids:
        return []
    scores = mat @ embed([query])[0]
    out = []
    for i in np.argsort(-scores)[: max(k * 5, 50)]:   # over-fetch, then filter
        row = db.one("""SELECT c.id, c.media_id, m.filename, c.kind, c.start, c.end, c.speaker, c.text, c.frame
                        FROM chunks c JOIN media m ON m.id=c.media_id WHERE c.id=?""", (ids[i],))
        if not row or (media_ids and row["media_id"] not in media_ids) or (kinds and row["kind"] not in kinds):
            continue
        row["score"] = round(float(scores[i]), 4)
        out.append(row)
        if len(out) == k:
            break
    return out

def at_time(media_id: str, start: float, end: float, kind: str | None = None) -> list[dict]:
    """Timestamp retrieval: everything overlapping [start, end]."""
    sql = "SELECT id,kind,start,end,speaker,text,frame FROM chunks WHERE media_id=? AND end>=? AND start<=?"
    args = [media_id, start, end]
    if kind:
        sql += " AND kind=?"; args.append(kind)
    return db.query(sql + " ORDER BY start", args)

def ts(sec: float) -> str:
    sec = int(sec or 0)
    return f"{sec // 60:02d}:{sec % 60:02d}"

def ask(question: str, media_ids: list[str] | None = None, k=8) -> dict:
    hits = search(question, k=k, media_ids=media_ids)
    if not hits:
        return {"answer": "No indexed content yet. Upload and process a file first.", "sources": []}
    lines = [f"[{i}] ({h['filename']} @ {ts(h['start'])}, {h['kind']}"
             f"{', ' + h['speaker'] if h['speaker'] else ''}) {h['text']}" for i, h in enumerate(hits, 1)]
    return {"answer": llm.answer(question, lines), "sources": hits}
