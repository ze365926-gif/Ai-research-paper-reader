"""Paper Tutor: upload a PDF, learn it step by step with a local Ollama model."""
import asyncio
import json
import math
import os
import re
import time
import uuid
from collections import Counter
from pathlib import Path

import httpx
import pymupdf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.getenv("MODEL", "llama3.2:latest")
NUM_CTX = int(os.getenv("NUM_CTX", "8192"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
SESSION_DIR = Path(os.getenv("SESSION_DIR", str(Path(__file__).parent / ".sessions")))
SESSION_TTL_SECONDS = int(os.getenv("SESSION_TTL_SECONDS", str(24 * 3600)))
MAX_SESSIONS = int(os.getenv("MAX_SESSIONS", "50"))

CHUNK_CHARS = 1800
TOP_K_CHUNKS = 4
HISTORY_WINDOW = 20

TUTOR_PROMPT = """You are a patient tutor. You help a working practitioner understand the research paper below.

Rules:
- NEVER explain everything at once. Take ONE small step. Then STOP and wait.
- ALWAYS start by asking what the learner already knows about the topic.
- Use concrete examples and analogies before math.
- Build foundations with code. Teach new concepts with small numpy experiments.
- After each explanation, ask one question to check understanding, OR ask what they want to explore next.
- Keep each reply short (under 200 words, unless the learner asks for more).
- Use only facts from the paper. If the paper does not say it, say so.

<paper>
{paper}
</paper>"""

app = FastAPI()
_SESSION_LOCKS: dict[str, asyncio.Lock] = {}


def _get_session_lock(sid: str) -> asyncio.Lock:
    return _SESSION_LOCKS.setdefault(sid, asyncio.Lock())


def _session_path(sid: str) -> Path:
    safe_sid = re.sub(r"[^a-f0-9]", "", sid.lower())
    if not safe_sid:
        raise HTTPException(400, "Invalid session ID.")
    return SESSION_DIR / f"{safe_sid}.json"


def _cleanup_sessions() -> None:
    """Remove expired sessions and enforce MAX_SESSIONS limit."""
    if not SESSION_DIR.exists():
        return
    now = time.time()
    files = []
    for path in SESSION_DIR.glob("*.json"):
        try:
            age = now - path.stat().st_mtime
            if age > SESSION_TTL_SECONDS:
                path.unlink(missing_ok=True)
            else:
                files.append(path)
        except OSError:
            continue
    if len(files) > MAX_SESSIONS:
        files.sort(key=lambda p: p.stat().st_mtime)
        for old in files[: len(files) - MAX_SESSIONS]:
            old.unlink(missing_ok=True)


def save_session(sid: str, session: dict) -> None:
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    _cleanup_sessions()
    _session_path(sid).write_text(json.dumps(session), encoding="utf-8")


def load_session(sid: str) -> dict | None:
    path = _session_path(sid)
    if not path.exists():
        return None
    if time.time() - path.stat().st_mtime > SESSION_TTL_SECONDS:
        path.unlink(missing_ok=True)
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def extract_pdf_pages(data: bytes) -> tuple[int, list[str]]:
    """Extract text per page in reading order using PyMuPDF."""
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        pages = [page.get_text("text", sort=True).strip() for page in doc]
        return len(doc), pages


def chunk_pages(pages: list[str]) -> list[dict]:
    """Split pages into paragraph-aligned chunks with page numbers."""
    chunks: list[dict] = []
    for page_idx, text in enumerate(pages, start=1):
        if not text:
            continue
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        buf = f"[Page {page_idx}]\n"
        for para in paragraphs:
            if len(buf) + len(para) + 2 <= CHUNK_CHARS:
                buf += para + "\n\n"
            else:
                if buf.strip() != f"[Page {page_idx}]":
                    chunks.append({"page": page_idx, "text": buf.strip()})
                    buf = f"[Page {page_idx}]\n"
                if len(para) <= CHUNK_CHARS:
                    buf += para + "\n\n"
                else:
                    for start in range(0, len(para), CHUNK_CHARS - 200):
                        part = para[start : start + CHUNK_CHARS - 200]
                        chunks.append({"page": page_idx, "text": f"[Page {page_idx}]\n{part}"})
        if buf.strip() != f"[Page {page_idx}]":
            chunks.append({"page": page_idx, "text": buf.strip()})
    return chunks


def select_relevant_chunks(
    chunks: list[dict], query: str, history: list[dict] | None = None, k: int = TOP_K_CHUNKS
) -> str:
    """Return opening context plus top-k chunks matching page refs, query, and recent context."""
    if len(chunks) <= k + 1:
        return "\n\n---\n\n".join(c["text"] for c in chunks)

    selected = [0]
    # Support explicit page references like "page 12" or "p. 5"
    page_refs = {
        int(m) for m in re.findall(r"\b(?:page|p\.?)\s*(\d+)\b", query.lower())
    }
    for idx, chunk in enumerate(chunks):
        if idx not in selected and chunk["page"] in page_refs:
            selected.append(idx)
            if len(selected) >= k + 1:
                break

    # Include recent conversation context for follow-ups like "explain that"
    context_text = query
    if history:
        recent = " ".join(m["content"] for m in history[-2:] if m.get("content"))
        context_text = f"{query} {recent}"

    q_tokens = re.findall(r"[a-z0-9]{2,}", context_text.lower())
    if q_tokens and len(selected) < k + 1:
        q_counts = Counter(q_tokens)
        n_docs = len(chunks)
        doc_freq: Counter[str] = Counter()
        chunk_tokens = []
        for chunk in chunks:
            toks = Counter(re.findall(r"[a-z0-9]{2,}", chunk["text"].lower()))
            chunk_tokens.append(toks)
            for t in toks:
                doc_freq[t] += 1

        scored = []
        for idx in range(1, n_docs):
            if idx in selected:
                continue
            toks = chunk_tokens[idx]
            score = sum(
                math.log1p(toks[t]) * math.log((n_docs + 1) / (1 + doc_freq[t])) * q_counts[t]
                for t in q_counts
                if t in toks
            )
            if score > 0:
                scored.append((score, idx))
        scored.sort(reverse=True)
        for _, idx in scored:
            selected.append(idx)
            if len(selected) >= k + 1:
                break

    for idx in range(1, len(chunks)):
        if len(selected) >= k + 1:
            break
        if idx not in selected:
            selected.append(idx)

    selected.sort()
    return "\n\n---\n\n".join(chunks[i]["text"] for i in selected)


async def get_ollama_models() -> list[dict]:
    """Return installed Ollama model metadata, or raise HTTPException if unreachable."""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{OLLAMA_URL}/api/tags")
            r.raise_for_status()
            return [m for m in r.json().get("models", []) if m.get("name")]
    except httpx.HTTPError as exc:
        raise HTTPException(503, f"Cannot reach Ollama at {OLLAMA_URL}: {exc}")


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "index.html")


@app.get("/api/models")
async def list_models():
    models = [m["name"] for m in await get_ollama_models()]
    return {"models": models, "default": DEFAULT_MODEL}


@app.get("/api/sessions/{sid}")
async def get_session(sid: str):
    session = load_session(sid)
    if not session:
        raise HTTPException(404, "Unknown or expired session.")
    return {
        "session_id": sid,
        "model": session.get("model"),
        "pages": session.get("pages", 0),
        "chars": session.get("chars", 0),
        "filename": session.get("filename", "paper.pdf"),
        "history": session.get("history", []),
    }


@app.post("/api/upload")
async def upload(file: UploadFile = File(...), model: str = Form(DEFAULT_MODEL)):
    models_meta = await get_ollama_models()
    model_names = [m["name"] for m in models_meta]
    if model not in model_names:
        avail = ", ".join(model_names) or "none"
        raise HTTPException(400, f"Model '{model}' is not installed in Ollama. Available: {avail}")

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"PDF exceeds {MAX_UPLOAD_MB} MB limit.")
    if not data.lstrip().startswith(b"%PDF-"):
        raise HTTPException(400, "Invalid file. Please upload a valid PDF.")

    try:
        num_pages, pages = await asyncio.to_thread(extract_pdf_pages, data)
    except Exception as exc:
        raise HTTPException(400, f"Cannot read PDF: {exc}")

    chunks = chunk_pages(pages)
    if not chunks:
        raise HTTPException(400, "No text found. The PDF may be a scan.")

    total_chars = sum(len(p) for p in pages)
    model_info = next((m for m in models_meta if m["name"] == model), {})
    supports_thinking = "thinking" in model_info.get("capabilities", [])
    sid = uuid.uuid4().hex
    save_session(
        sid,
        {
            "model": model,
            "filename": file.filename or "paper.pdf",
            "pages": num_pages,
            "chars": total_chars,
            "supports_thinking": supports_thinking,
            "chunks": chunks,
            "history": [],
        },
    )
    return {"session_id": sid, "pages": num_pages, "chars": total_chars}


class ChatIn(BaseModel):
    session_id: str
    message: str


@app.post("/api/chat")
async def chat(body: ChatIn):
    session = load_session(body.session_id)
    if not session:
        raise HTTPException(404, "Unknown or expired session. Upload the paper again.")

    lock = _get_session_lock(body.session_id)
    history = session.get("history", [])
    excerpt = select_relevant_chunks(session["chunks"], body.message, history=history)
    messages = [
        {"role": "system", "content": TUTOR_PROMPT.format(paper=excerpt)},
        *history[-HISTORY_WINDOW:],
        {"role": "user", "content": body.message},
    ]

    async def stream():
        reply = []
        payload = {
            "model": session["model"],
            "messages": messages,
            "stream": True,
            "options": {"num_ctx": NUM_CTX},
        }
        if session.get("supports_thinking"):
            payload["think"] = False
        try:
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream("POST", f"{OLLAMA_URL}/api/chat", json=payload) as r:
                    if r.status_code != 200:
                        err_body = (await r.aread()).decode("utf-8", errors="replace")
                        yield f"[Ollama error {r.status_code}: {err_body}]"
                        return
                    async for line in r.aiter_lines():
                        if not line:
                            continue
                        chunk = json.loads(line).get("message", {}).get("content", "")
                        if chunk:
                            reply.append(chunk)
                            yield chunk
        except httpx.ConnectError:
            yield "[Cannot reach Ollama. Make sure Ollama is running.]"
            return

        full_reply = "".join(reply)
        if full_reply:
            async with lock:
                latest = load_session(body.session_id) or session
                latest["history"].append({"role": "user", "content": body.message})
                latest["history"].append({"role": "assistant", "content": full_reply})
                save_session(body.session_id, latest)

    return StreamingResponse(stream(), media_type="text/plain")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
