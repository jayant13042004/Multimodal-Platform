"""ffmpeg/ffprobe helpers, ASR, speaker identification, scene detection."""
import json, subprocess
from pathlib import Path
import numpy as np
from .. import config

def run(cmd: list[str]):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {r.stderr[-400:]}")
    return r.stdout

def probe(path: str) -> dict:
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type",
               "-of", "json", path])
    info = json.loads(out)
    types = {s["codec_type"] for s in info.get("streams", [])}
    return {"duration": float(info.get("format", {}).get("duration", 0) or 0),
            "has_audio": "audio" in types, "has_video": "video" in types}

def extract_wav(src: str, dst: str):
    run(["ffmpeg", "-y", "-i", src, "-vn", "-ac", "1", "-ar", "16000", dst])

# ---------------- ASR ----------------
_whisper = None

def transcribe(wav: str, duration: float) -> list[dict]:
    if config.MOCK_MODELS:  # deterministic fake transcript for tests/demos
        n = max(2, int(duration // 5) or 2)
        step = duration / n
        topics = ["project roadmap", "budget review", "launch date", "hiring plan"]
        return [{"start": i * step, "end": (i + 1) * step - 0.1,
                 "text": f"We should discuss the {topics[i % 4]} and assign an owner."} for i in range(n)]
    global _whisper
    if _whisper is None:
        from faster_whisper import WhisperModel
        _whisper = WhisperModel(config.WHISPER_MODEL, compute_type="int8")
    segs, _ = _whisper.transcribe(wav, vad_filter=True)
    return [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segs if s.text.strip()]

# ---------------- Speaker identification ----------------
def cluster_embeddings(embs: np.ndarray, threshold: float) -> list[int]:
    """Agglomerative clustering on cosine distance -> speaker index per segment."""
    if len(embs) < 2:
        return [0] * len(embs)
    from sklearn.cluster import AgglomerativeClustering
    labels = AgglomerativeClustering(n_clusters=None, distance_threshold=threshold,
                                     metric="cosine", linkage="average").fit_predict(embs)
    # relabel by order of first appearance so SPEAKER_00 is whoever speaks first
    order, out = {}, []
    for l in labels:
        order.setdefault(l, len(order))
        out.append(order[l])
    return out

def diarize(wav: str, segs: list[dict]) -> list[dict]:
    """Speaker embeddings (Resemblyzer d-vectors) per ASR segment, then clustering."""
    if config.MOCK_MODELS:
        for i, s in enumerate(segs):
            s["speaker"] = f"SPEAKER_{i % 2:02d}"
        return segs
    from resemblyzer import VoiceEncoder, preprocess_wav
    audio = preprocess_wav(Path(wav))
    enc, sr = VoiceEncoder(), 16000
    embs, idx = [], []
    for i, s in enumerate(segs):
        chunk = audio[int(s["start"] * sr): int(s["end"] * sr)]
        if len(chunk) >= int(0.8 * sr):          # too-short clips give unreliable embeddings
            embs.append(enc.embed_utterance(chunk)); idx.append(i)
    labels = cluster_embeddings(np.array(embs), config.DIARIZE_THRESHOLD) if embs else []
    lab = dict(zip(idx, labels))
    last = 0
    for i, s in enumerate(segs):
        last = lab.get(i, last)                   # short segments inherit previous speaker
        s["speaker"] = f"SPEAKER_{last:02d}"
    return segs

def merge_segments(segs: list[dict], max_chars=500, max_gap=2.0) -> list[dict]:
    """Group consecutive same-speaker segments into retrieval-sized chunks."""
    out: list[dict] = []
    for s in segs:
        if out and out[-1]["speaker"] == s.get("speaker") \
           and s["start"] - out[-1]["end"] <= max_gap \
           and len(out[-1]["text"]) + len(s["text"]) <= max_chars:
            out[-1]["text"] += " " + s["text"]
            out[-1]["end"] = s["end"]
        else:
            out.append({**s})
    return out

# ---------------- Scene detection ----------------
def detect_scenes(path: str, duration: float) -> list[tuple[float, float]]:
    from scenedetect import detect, ContentDetector
    raw = detect(path, ContentDetector(threshold=27.0))
    sec = lambda t: t.seconds if hasattr(t, 'seconds') else t.get_seconds()
    scenes = [(sec(s), sec(e)) for s, e in raw] or [(0.0, duration)]
    # merge flashes shorter than MIN_SCENE_SEC into the previous scene
    merged: list[list[float]] = []
    for s, e in scenes:
        if merged and e - s < config.MIN_SCENE_SEC:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    # split long static scenes so we still sample them
    split: list[tuple[float, float]] = []
    for s, e in merged:
        t = s
        while e - t > config.MAX_SCENE_SEC * 1.5:
            split.append((t, t + config.MAX_SCENE_SEC)); t += config.MAX_SCENE_SEC
        split.append((t, e))
    # cap number of scenes (cost control): keep an even sample
    if len(split) > config.MAX_SCENES:
        step = len(split) / config.MAX_SCENES
        split = [split[int(i * step)] for i in range(config.MAX_SCENES)]
    return split

def extract_frame(path: str, t: float, out: str):
    run(["ffmpeg", "-y", "-ss", f"{t:.2f}", "-i", path, "-frames:v", "1",
         "-vf", "scale=768:-2", "-q:v", "3", out])
