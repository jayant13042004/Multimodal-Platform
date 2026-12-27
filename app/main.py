import uuid, time, base64, secrets
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from . import config, db, queue
from .services import retrieval as R

app = FastAPI(title="Multimodal AI Intelligence Platform")
db.init()

@app.middleware("http")
async def basic_auth(request, call_next):
    pw = config.ACCESS_PASSWORD
    if pw and request.url.path != "/health":
        h, ok = request.headers.get("authorization", ""), False
        if h.startswith("Basic "):
            try:
                ok = secrets.compare_digest(base64.b64decode(h[6:]).decode().split(":", 1)[1], pw)
            except Exception:
                ok = False
        if not ok:
            return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="app"'})
    return await call_next(request)

class SearchReq(BaseModel):
    query: str
    k: int = 8
    media_ids: list[str] | None = None
    kinds: list[str] | None = None      # speech | scene | image

class AskReq(BaseModel):
    question: str
    media_ids: list[str] | None = None

def _kind(ext: str) -> str:
    if ext in config.VIDEO_EXT: return "video"
    if ext in config.AUDIO_EXT: return "audio"
    if ext in config.IMAGE_EXT: return "image"
    raise HTTPException(415, f"Unsupported file type {ext}")

def _media_or_404(mid: str) -> dict:
    m = db.one("SELECT * FROM media WHERE id=?", (mid,))
    if not m: raise HTTPException(404, "media not found")
    return m

@app.get("/health")
def health():
    return {"ok": True, "queue": queue.mode(), "mock_models": config.MOCK_MODELS}

@app.post("/media", status_code=202)
async def upload(file: UploadFile = File(...)):
    ext = Path(file.filename or "").suffix.lower()
    kind = _kind(ext)
    mid = uuid.uuid4().hex[:12]
    path = config.UPLOAD_DIR / f"{mid}{ext}"
    size, limit = 0, config.MAX_UPLOAD_MB * 1024 * 1024
    with open(path, "wb") as f:                      # stream to disk, never hold the file in RAM
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                f.close(); path.unlink(missing_ok=True)
                raise HTTPException(413, f"File exceeds {config.MAX_UPLOAD_MB} MB")
            f.write(chunk)
    db.execute("INSERT INTO media(id,filename,kind,path,created) VALUES(?,?,?,?,?)",
               (mid, file.filename, kind, str(path), time.time()))
    jid = db.create_job(mid)
    queue.enqueue(mid)
    return {"media_id": mid, "job_id": jid, "status": "queued"}

@app.get("/media")
def list_media():
    return db.query("""SELECT m.id, m.filename, m.kind, m.status, m.duration, m.created,
                       (SELECT stage FROM jobs j WHERE j.media_id=m.id ORDER BY created DESC LIMIT 1) stage,
                       (SELECT progress FROM jobs j WHERE j.media_id=m.id ORDER BY created DESC LIMIT 1) progress
                       FROM media m ORDER BY created DESC""")

@app.get("/media/{mid}")
def get_media(mid: str):
    import json
    m = _media_or_404(mid)
    for k in ("action_items", "topics"):
        m[k] = json.loads(m[k]) if m[k] else []
    m.pop("path")
    m["counts"] = {r["kind"]: r["n"] for r in
                   db.query("SELECT kind, COUNT(*) n FROM chunks WHERE media_id=? GROUP BY kind", (mid,))}
    return m

@app.get("/media/{mid}/chunks")
def chunks(mid: str, start: float = 0, end: float = 1e9, kind: str | None = None):
    """Timestamp-based retrieval: transcript + scene captions overlapping [start, end] seconds."""
    _media_or_404(mid)
    return R.at_time(mid, start, end, kind)

@app.get("/media/{mid}/file")
def media_file(mid: str):
    return FileResponse(_media_or_404(mid)["path"])

@app.get("/frames/{name}")
def frame(name: str):
    p = config.FRAME_DIR / Path(name).name
    if not p.exists(): raise HTTPException(404)
    return FileResponse(p)

@app.post("/media/{mid}/reprocess", status_code=202)
def reprocess(mid: str):
    _media_or_404(mid)
    jid = db.create_job(mid)
    queue.enqueue(mid)
    return {"media_id": mid, "job_id": jid}

@app.delete("/media/{mid}")
def delete(mid: str):
    m = _media_or_404(mid)
    Path(m["path"]).unlink(missing_ok=True)
    for f in config.FRAME_DIR.glob(f"{mid}_*"): f.unlink()
    for t in ("chunks", "jobs"): db.execute(f"DELETE FROM {t} WHERE media_id=?", (mid,))
    db.execute("DELETE FROM media WHERE id=?", (mid,))
    return {"deleted": mid}

@app.get("/jobs")
def jobs(limit: int = 50):
    return db.query("SELECT * FROM jobs ORDER BY created DESC LIMIT ?", (limit,))

@app.get("/jobs/{jid}")
def job(jid: str):
    j = db.one("SELECT * FROM jobs WHERE id=?", (jid,))
    if not j: raise HTTPException(404, "job not found")
    return j

@app.post("/search")
def search(req: SearchReq):
    return R.search(req.query, req.k, req.media_ids, req.kinds)

@app.post("/ask")
def ask(req: AskReq):
    return R.ask(req.question, req.media_ids)

app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
