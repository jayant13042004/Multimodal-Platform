"""The background job: one function per media file, with staged progress reporting."""
import traceback
from pathlib import Path
from . import config, db
from .services import media as M, llm, retrieval as R

def _stage(media_id, stage, pct):
    db.update_job(media_id, "running", stage, pct)

def process_media(media_id: str):
    m = db.one("SELECT * FROM media WHERE id=?", (media_id,))
    if not m:
        raise ValueError(f"unknown media {media_id}")
    try:
        _stage(media_id, "starting", 2)
        db.execute("DELETE FROM chunks WHERE media_id=?", (media_id,))   # idempotent for retries/reprocess
        info = M.probe(m["path"]) if m["kind"] != "image" else {"duration": 0, "has_audio": False}
        db.execute("UPDATE media SET duration=? WHERE id=?", (info["duration"], media_id))

        speech, scenes = [], []
        if m["kind"] == "image":
            speech_ctx, scenes = "", _image(m)
        else:
            if info["has_audio"]:
                speech = _speech(m, info["duration"])
            if m["kind"] == "video":
                scenes = _video(m, info["duration"])

        _stage(media_id, "indexing", 85)
        R.index_chunks(media_id, speech + scenes)

        _stage(media_id, "summarizing", 93)
        ctx = "\n".join([f"[{R.ts(c['start'])}] {c.get('speaker') or 'VISUAL'}: {c['text']}"
                         for c in sorted(speech + scenes, key=lambda c: c["start"])])
        res = llm.summarize(ctx) if ctx else {"summary": "No speech or visuals detected.", "action_items": [], "topics": []}
        db.execute("UPDATE media SET summary=?, action_items=?, topics=? WHERE id=?",
                   (res.get("summary"), db.dumps(res.get("action_items", [])),
                    db.dumps(res.get("topics", [])), media_id))
        db.update_job(media_id, "done", "done", 100)
    except Exception as e:
        db.update_job(media_id, "failed", "failed", 0, error=f"{type(e).__name__}: {e}")
        traceback.print_exc()
        raise

def _speech(m, duration):
    wav = str(config.UPLOAD_DIR / f"{m['id']}.16k.wav")
    _stage(m["id"], "extracting audio", 10)
    M.extract_wav(m["path"], wav)
    _stage(m["id"], "transcribing", 25)
    segs = M.transcribe(wav, duration)
    _stage(m["id"], "identifying speakers", 50)
    segs = M.diarize(wav, segs)
    Path(wav).unlink(missing_ok=True)
    return [{**s, "kind": "speech"} for s in M.merge_segments(segs)]

def _video(m, duration):
    _stage(m["id"], "detecting scenes", 60)
    scenes = M.detect_scenes(m["path"], duration)
    out = []
    for i, (s, e) in enumerate(scenes):
        _stage(m["id"], f"captioning frames {i + 1}/{len(scenes)}", 60 + int(25 * i / len(scenes)))
        frame = config.FRAME_DIR / f"{m['id']}_{i:03d}.jpg"
        M.extract_frame(m["path"], (s + e) / 2, str(frame))
        out.append({"kind": "scene", "start": s, "end": e, "text": llm.describe_image(str(frame)),
                    "frame": frame.name})
    return out

def _image(m):
    _stage(m["id"], "describing image", 40)
    return [{"kind": "image", "start": 0, "end": 0, "text": llm.describe_image(m["path"]),
             "frame": Path(m["path"]).name}]
