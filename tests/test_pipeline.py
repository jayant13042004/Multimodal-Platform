"""End-to-end test in mock mode: real ffmpeg + scene detection + queue + DB + API, fake models."""
import os, subprocess, tempfile, time
os.environ["MOCK_MODELS"] = "1"
os.environ["DATA_DIR"] = tempfile.mkdtemp()
os.environ.pop("REDIS_URL", None)

import numpy as np
import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.services import media as M

client = TestClient(app)

@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """12s video: 3 solid-colour 'scenes' + a sine tone."""
    p = tmp_path_factory.mktemp("v") / "demo.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", "color=c=red:s=320x240:d=4", "-f", "lavfi", "-i", "color=c=blue:s=320x240:d=4",
        "-f", "lavfi", "-i", "color=c=green:s=320x240:d=4", "-f", "lavfi", "-i", "sine=f=440:d=12",
        "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]", "-map", "[v]", "-map", "3:a",
        "-pix_fmt", "yuv420p", "-shortest", str(p)], check=True)
    return p

def wait(job_id, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/jobs/{job_id}").json()
        if j["status"] in ("done", "failed"):
            return j
        time.sleep(0.3)
    raise TimeoutError

def test_video_end_to_end(video):
    r = client.post("/media", files={"file": ("demo.mp4", video.read_bytes(), "video/mp4")})
    assert r.status_code == 202
    job = wait(r.json()["job_id"])
    assert job["status"] == "done", job
    mid = r.json()["media_id"]

    m = client.get(f"/media/{mid}").json()
    assert m["counts"]["speech"] >= 1 and m["counts"]["scene"] >= 3   # 3 colour cuts detected
    assert m["summary"] and m["action_items"]

    hits = client.post("/search", json={"query": "launch date owner", "kinds": ["speech"]}).json()
    assert hits and hits[0]["media_id"] == mid and hits[0]["speaker"].startswith("SPEAKER_")

    window = client.get(f"/media/{mid}/chunks", params={"start": 0, "end": 3}).json()
    assert window and all(c["start"] <= 3 for c in window)

    ans = client.post("/ask", json={"question": "what is the launch date?"}).json()
    assert ans["answer"] and ans["sources"]

def test_search_spans_multiple_files(video):
    ids = [client.post("/media", files={"file": (f"f{i}.mp4", video.read_bytes())}).json() for i in range(2)]
    for i in ids: assert wait(i["job_id"])["status"] == "done"
    found = {h["media_id"] for h in client.post("/search", json={"query": "budget review", "k": 30}).json()}
    assert {i["media_id"] for i in ids} <= found

def test_bad_upload_rejected():
    assert client.post("/media", files={"file": ("x.exe", b"abc")}).status_code == 415

def test_failed_job_is_reported(tmp_path):
    r = client.post("/media", files={"file": ("broken.mp4", b"not a video")})
    job = wait(r.json()["job_id"])
    assert job["status"] == "failed" and job["error"]

def test_merge_segments():
    segs = [{"start": 0, "end": 1, "text": "a", "speaker": "S0"}, {"start": 1.2, "end": 2, "text": "b", "speaker": "S0"},
            {"start": 2.1, "end": 3, "text": "c", "speaker": "S1"}]
    out = M.merge_segments(segs)
    assert len(out) == 2 and out[0]["text"] == "a b" and out[0]["end"] == 2

def test_speaker_clustering_separates_two_voices():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=64), rng.normal(size=64)
    embs = np.array([a + rng.normal(scale=.1, size=64) for _ in range(5)] +
                    [b + rng.normal(scale=.1, size=64) for _ in range(5)])
    labels = M.cluster_embeddings(embs, 0.3)
    assert len(set(labels[:5])) == 1 and len(set(labels[5:])) == 1 and labels[0] != labels[-1]

def test_access_password(monkeypatch):
    from app import config
    monkeypatch.setattr(config, "ACCESS_PASSWORD", "s3cret")
    assert client.get("/media").status_code == 401
    assert client.get("/health").status_code == 200
    assert client.get("/media", auth=("me", "s3cret")).status_code == 200
    assert client.get("/media", auth=("me", "wrong")).status_code == 401

def test_provider_calls(monkeypatch, tmp_path):
    """Real (non-mock) path with a fake OpenAI-compatible client: verifies request shape + routing."""
    from types import SimpleNamespace as NS
    from app import config
    from app.services import llm
    calls = []
    def fake_create(**kw):
        calls.append(kw)
        return NS(choices=[NS(message=NS(content='{"summary":"ok","action_items":["a"],"topics":["t"]}'))])
    fake = NS(chat=NS(completions=NS(create=fake_create)))
    monkeypatch.setattr(config, "MOCK_MODELS", False)
    monkeypatch.setattr(config, "KEYS", {"gemini": "k", "groq": "k"})
    monkeypatch.setattr(config, "TEXT_PROVIDER", "groq"); monkeypatch.setattr(config, "TEXT_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setattr(config, "VISION_PROVIDER", "gemini"); monkeypatch.setattr(config, "VISION_MODEL", "gem")
    monkeypatch.setattr(llm, "client", lambda p: (calls.append({"provider": p}), fake)[1])
    img = tmp_path / "a.jpg"; img.write_bytes(b"\xff\xd8fake")
    assert llm.summarize("[00:01] hello")["action_items"] == ["a"]
    llm.describe_image(str(img))
    provs = [c["provider"] for c in calls if "provider" in c]
    models = [c["model"] for c in calls if "model" in c]
    assert provs == ["groq", "gemini"] and models == ["openai/gpt-oss-120b", "gem"]
    assert calls[-1]["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
