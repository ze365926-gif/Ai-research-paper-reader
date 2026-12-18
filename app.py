"""Paper Tutor: upload a PDF, learn it step by step with a local Ollama model."""
import asyncio
import json
import math
import os
import re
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
CHUNK_CHARS = 1800
CHUNK_OVERLAP = 200
TOP_K_CHUNKS = 4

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
SESSIONS: dict[str, dict] = {}


def extract_pdf_pages(data: bytes) -> tuple[int, list[str]]:
    """Extract text per page quickly using PyMuPDF."""
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        pages = [page.get_text("text").strip() for page in doc]
        return len(doc), pages


def chunk_pages(pages: list[str]) -> list[str]:
    """Split pages into overlapping chunks with page labels."""
    full = "\n\n".join(
        f"[Page {i + 1}]\n{text}" for i, text in enumerate(pages) if text
    )
    if not full:
        return []
    chunks = []
    step = CHUNK_CHARS - CHUNK_OVERLAP
    for start in range(0, len(full), step):
        chunks.append(full[start : start + CHUNK_CHARS])
        if start + CHUNK_CHARS >= len(full):
            break
    return chunks


def select_relevant_chunks(chunks: list[str], query: str, k: int = TOP_K_CHUNKS) -> str:
    """Return opening context plus the top-k chunks matching the query."""
    if len(chunks) <= k + 1:
        return "\n\n---\n\n".join(chunks)

    q_tokens = re.findall(r"[a-z0-9]{3,}", query.lower())
    selected = [0]
    if q_tokens:
        q_counts = Counter(q_tokens)
        scored = []
        n_docs = len(chunks)
        for idx in range(1, n_docs):
            c_tokens = Counter(re.findall(r"[a-z0-9]{3,}", chunks[idx].lower()))
            score = sum(
                math.log1p(c_tokens[t]) * q_counts[t]
                for t in q_counts
                if t in c_tokens
            )
            if score > 0:
                scored.append((score, idx))
        scored.sort(reverse=True)
        selected.extend(idx for _, idx in scored[:k])

    # Fill remaining slots from early pages (abstract/intro) if query had few matches
    for idx in range(1, len(chunks)):
        if len(selected) >= k + 1:
            break
        if idx not in selected:
            selected.append(idx)

    selected.sort()
    return "\n\n---\n\n".join(chunks[i] for i in selected)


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


@app.post("/api/upload")
async def upload(file: UploadFile = File(...), model: str = Form(DEFAULT_MODEL)):
    models_meta = await get_ollama_models()
    model_names = [m["name"] for m in models_meta]
    if model not in model_names:
        avail = ", ".join(model_names) or "none"
        raise HTTPException(400, f"Model '{model}' is not installed in Ollama. Available: {avail}")
    data = await file.read()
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
    SESSIONS[sid] = {
        "model": model,
        "supports_thinking": supports_thinking,
        "chunks": chunks,
        "history": [],
    }
    return {"session_id": sid, "pages": num_pages, "chars": total_chars}


class ChatIn(BaseModel):
    session_id: str
    message: str


@app.post("/api/chat")
async def chat(body: ChatIn):
    session = SESSIONS.get(body.session_id)
    if not session:
        raise HTTPException(404, "Unknown session. Upload the paper again.")
    session["history"].append({"role": "user", "content": body.message})
    excerpt = select_relevant_chunks(session["chunks"], body.message)
    messages = [
        {"role": "system", "content": TUTOR_PROMPT.format(paper=excerpt)},
        *session["history"][-12:],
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
        session["history"].append({"role": "assistant", "content": "".join(reply)})

    return StreamingResponse(stream(), media_type="text/plain")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)