# Multimodal AI Intelligence Platform

Upload videos, audio and images. The system transcribes speech, identifies speakers, detects scenes, captions frames with a vision model, and makes everything searchable by meaning **and timestamp** across all files — with summaries, action items and cited Q&A.

## Architecture
```
Browser ──► FastAPI ──► Redis queue ──► RQ workers (scale horizontally)
               │                            │  ffprobe/ffmpeg → 16kHz audio
               │                            │  faster-whisper → timestamped transcript
               │                            │  Resemblyzer + clustering → SPEAKER_xx
               │                            │  PySceneDetect → scenes → keyframes → Gemini vision
               │                            │  embeddings → index → LLM summary/action items
               ▼                            ▼
          SQLite (WAL): media · jobs · chunks(+embeddings)
```
Every chunk = `(media, kind: speech|scene|image, start, end, speaker, text, embedding)`. One unified index is what enables cross-media search and timestamp lookup.

## Run
```bash
# Local, no Docker/Redis (thread-pool workers), fake models: zero setup. Needs ffmpeg.
uv sync
MOCK_MODELS=1 uv run uvicorn app.main:app --reload     # http://localhost:8000
uv run pytest                                          # e2e tests

# Real models locally
uv sync --extra ml        # then put GEMINI_API_KEY (+ optional GROQ_API_KEY) in .env
uv run --env-file .env uvicorn app.main:app --reload
uv run --env-file .env rq worker media                 # only if REDIS_URL is set

# Full stack (API + Redis + scalable workers)
cp .env.example .env
docker compose up --build --scale worker=2
```
Set `ACCESS_PASSWORD` on any public deployment (enables a browser login prompt).

## API
| Endpoint | Purpose |
|---|---|
| `POST /media` | Upload → `202 {media_id, job_id}` |
| `GET /jobs/{id}` · `GET /jobs` | Status, stage, progress %, error |
| `GET /media` · `GET /media/{id}` | List / summary, action items, topics |
| `GET /media/{id}/chunks?start=&end=&kind=` | **Timestamp retrieval** |
| `POST /search` `{query, media_ids?, kinds?}` | Semantic search across all files |
| `POST /ask` `{question, media_ids?}` | RAG answer with `[n]` citations → source timestamps |
| `POST /media/{id}/reprocess` · `DELETE /media/{id}` | Re-run / remove |

## Design decisions (interview talking points)
- **Async by design:** upload returns instantly; workers report stage + progress; failures are stored with the error; RQ retries twice with backoff. Pipeline is idempotent (clears old chunks first).
- **Speaker ID without gated models:** Resemblyzer d-vectors per Whisper segment → agglomerative clustering on cosine distance. Trade-off: weaker than pyannote on overlapping speech; clips < 0.8s inherit the previous speaker. Pyannote is a drop-in upgrade in `diarize()`.
- **Cost control on vision:** one keyframe per scene (middle frame), min scene length, max 40 scenes per video, cheap flash-lite model for captions, stronger model only for summary/Q&A.
- **Grounded answers:** the LLM sees only retrieved, timestamped chunks and must cite them; it's told to say "not found" instead of guessing.
- **Mock mode:** `MOCK_MODELS=1` swaps models for deterministic fakes, so the real pipeline (ffmpeg, scene detection, queue, DB, API) is tested in CI without GPUs or API keys.

## Known limits / next steps
SQLite + in-memory numpy search is fine to ~100k chunks → move to Postgres + pgvector and S3 for uploads. No auth/multi-tenancy. Speaker labels are anonymous (`SPEAKER_00`), not named. Frame captions are per-scene, not per-second. Add an eval set (WER on sample audio, retrieval hit-rate@k) to quantify quality.

## Resume bullets
- Built a multimodal media-intelligence platform (Whisper ASR, speaker diarization, scene detection, Gemini vision, semantic search/RAG) processing video/audio/images via a Redis/RQ worker pipeline with job tracking, retries and horizontal scaling.
- Unified speech and visual content into one timestamped vector index, enabling cross-file search and cited Q&A that jumps to the exact moment in playback.
- Cut vision-API cost via scene-based keyframe sampling and model tiering; covered pipeline with end-to-end tests using mock models.
