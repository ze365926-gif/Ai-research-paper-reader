import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pymupdf
from fastapi.testclient import TestClient

import app


def make_pdf(pages_text: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    return doc.tobytes()


class PaperTutorTests(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.orig_session_dir = app.SESSION_DIR
        app.SESSION_DIR = Path(self.tmp_dir.name)
        self.client = TestClient(app.app)
        self.mock_models = [
            {"name": "llama3.2:latest", "capabilities": ["completion"]},
            {"name": "qwen3:4b", "capabilities": ["completion", "thinking"]},
        ]

    def tearDown(self):
        app.SESSION_DIR = self.orig_session_dir
        self.tmp_dir.cleanup()

    def test_list_models(self):
        with patch("app.get_ollama_models", AsyncMock(return_value=self.mock_models)):
            res = self.client.get("/api/models")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["models"], ["llama3.2:latest", "qwen3:4b"])

    def test_upload_rejects_non_pdf_and_uninstalled_model(self):
        with patch("app.get_ollama_models", AsyncMock(return_value=self.mock_models)):
            bad_model = self.client.post(
                "/api/upload",
                files={"file": ("paper.pdf", b"%PDF-1.4", "application/pdf")},
                data={"model": "missing:latest"},
            )
            self.assertEqual(bad_model.status_code, 400)

            not_pdf = self.client.post(
                "/api/upload",
                files={"file": ("notes.txt", b"hello world", "text/plain")},
                data={"model": "llama3.2:latest"},
            )
            self.assertEqual(not_pdf.status_code, 400)

    def test_upload_persists_session_and_retrieves_page_refs(self):
        pages = [f"Page {i} discusses topic {i}." for i in range(1, 15)]
        pages[11] = "Page 12 defines the scaled dot-product attention equation."
        pdf_bytes = make_pdf(pages)

        with patch("app.get_ollama_models", AsyncMock(return_value=self.mock_models)):
            res = self.client.post(
                "/api/upload",
                files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
                data={"model": "llama3.2:latest"},
            )
        self.assertEqual(res.status_code, 200)
        sid = res.json()["session_id"]
        session = app.load_session(sid)
        self.assertIsNotNone(session)
        excerpt = app.select_relevant_chunks(session["chunks"], "Explain page 12", k=2)
        self.assertIn("scaled dot-product attention", excerpt)

    def test_chat_rolls_back_history_on_ollama_error(self):
        pdf_bytes = make_pdf(["Introduction to transformers and attention."])
        with patch("app.get_ollama_models", AsyncMock(return_value=self.mock_models)):
            up = self.client.post(
                "/api/upload",
                files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
                data={"model": "llama3.2:latest"},
            )
        sid = up.json()["session_id"]

        class FakeErrorResp:
            status_code = 500

            async def aread(self):
                return b"internal error"

        class FakeStreamCtx:
            async def __aenter__(self):
                return FakeErrorResp()

            async def __aexit__(self, *args):
                return False

        with patch("httpx.AsyncClient.stream", return_value=FakeStreamCtx()):
            res = self.client.post("/api/chat", json={"session_id": sid, "message": "Hi"})
        self.assertEqual(res.status_code, 200)
        self.assertIn("Ollama error 500", res.text)
        self.assertEqual(app.load_session(sid)["history"], [])

    def test_chat_persists_history_on_success(self):
        pdf_bytes = make_pdf(["Introduction to transformers and attention."])
        with patch("app.get_ollama_models", AsyncMock(return_value=self.mock_models)):
            up = self.client.post(
                "/api/upload",
                files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
                data={"model": "qwen3:4b"},
            )
        sid = up.json()["session_id"]

        class FakeOkResp:
            status_code = 200

            async def aiter_lines(self):
                yield json.dumps({"message": {"content": "Hello "}})
                yield json.dumps({"message": {"content": "learner!"}})

        class FakeStreamCtx:
            async def __aenter__(self):
                return FakeOkResp()

            async def __aexit__(self, *args):
                return False

        with patch("httpx.AsyncClient.stream", return_value=FakeStreamCtx()):
            res = self.client.post("/api/chat", json={"session_id": sid, "message": "Start"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.text, "Hello learner!")
        history = app.load_session(sid)["history"]
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["content"], "Start")
        self.assertEqual(history[1]["content"], "Hello learner!")


if __name__ == "__main__":
    unittest.main()
