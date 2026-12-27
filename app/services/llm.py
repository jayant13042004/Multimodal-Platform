"""LLM wrapper over OpenAI-compatible APIs (Gemini + Groq): vision captions, summaries, grounded Q&A."""
import base64, json, re, sys
from pathlib import Path
from .. import config

BASE_URLS = {"gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
             "groq": "https://api.groq.com/openai/v1"}
_clients = {}

def client(provider: str):
    if provider not in _clients:
        from openai import OpenAI
        _clients[provider] = OpenAI(base_url=BASE_URLS[provider], api_key=config.KEYS[provider])
    return _clients[provider]

CAPTION_PROMPT = ("Describe this image for a search index in 2-3 sentences: main subjects, actions, "
                  "setting, and any readable on-screen text (quote it exactly).")

def describe_image(path: str) -> str:
    if config.mock_vision():
        if not config.MOCK_MODELS:
            print("WARNING: no vision provider configured (set GEMINI_API_KEY) - using mock captions", file=sys.stderr)
        return f"[mock caption] visual content of {Path(path).name}"
    if config.VISION_PROVIDER == "groq":
        raise ValueError("Groq's gpt-oss has no vision. Set VISION_PROVIDER=gemini.")
    ext = Path(path).suffix.lower().lstrip(".")
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
    b64 = base64.b64encode(Path(path).read_bytes()).decode()
    r = client(config.VISION_PROVIDER).chat.completions.create(
        model=config.VISION_MODEL, max_tokens=500,
        messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            {"type": "text", "text": CAPTION_PROMPT}]}])
    return (r.choices[0].message.content or "").strip()

def complete(system: str, user: str, max_tokens=2500) -> str:
    if config.mock_text():
        return "[mock answer] " + user[-200:]
    r = client(config.TEXT_PROVIDER).chat.completions.create(
        model=config.TEXT_MODEL, max_tokens=max_tokens,   # generous: reasoning models spend tokens thinking
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    return (r.choices[0].message.content or "").strip()

def _parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0)) if m else {}

def summarize(context: str) -> dict:
    """context = timestamped transcript and/or scene captions. Returns summary/action_items/topics."""
    if config.mock_text():
        return {"summary": "[mock summary] " + context[:200], "action_items": ["[mock] follow up on owners"],
                "topics": ["mock"]}
    system = ("You analyse media transcripts and visual scene descriptions. Reply with JSON only: "
              '{"summary": str (3-5 sentences), "action_items": [str] (empty if none; include owner '
              'and timestamp if known), "topics": [str] (max 6)}. Use only the provided content.')
    try:
        return _parse_json(complete(system, context[:60000]))
    except Exception:
        return {"summary": "Summary unavailable (model returned invalid JSON).", "action_items": [], "topics": []}

def answer(question: str, sources: list[str]) -> str:
    system = ("Answer the question using ONLY the numbered sources. Cite like [1] or [2][3] after each claim. "
              "If the sources don't contain the answer, say so plainly - do not guess.")
    return complete(system, "SOURCES:\n" + "\n".join(sources) + f"\n\nQUESTION: {question}")
