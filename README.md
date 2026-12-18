# Paper Tutor

Upload a research paper PDF and learn it step by step with a local [Ollama](https://ollama.com/) model.

## Features

- **Local & Private:** Runs completely locally using FastAPI and Ollama.
- **Fast PDF Parsing:** Extracts text per page with PyMuPDF (`pymupdf`) without blocking the server.
- **Automatic Model Discovery:** Lists your installed Ollama models in the UI dropdown (`/api/models`) and validates selection on upload.
- **Chunked Retrieval:** Splits large PDFs into overlapping chunks and sends the opening context plus the top matching sections for each question.
- **Streaming Tutor UI:** Streams markdown-formatted responses in real time.

## Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com/) installed and running locally with at least one model pulled, for example:
  ```bash
  ollama pull llama3.2
  ```

## Setup & Run

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\activate
   ```

2. Install dependencies:
   ```powershell
   pip install -r requirement.txt
   ```

3. Start the server:
   ```powershell
   python app.py
   ```

4. Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser, choose a PDF, select a model, and click **Load paper**.

## Configuration (Optional)

You can customize behavior with environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `OLLAMA_URL` | `http://localhost:11434` | Local or remote Ollama server URL |
| `MODEL` | `llama3.2:latest` | Default model selected in the UI |
| `NUM_CTX` | `8192` | Context window size passed to Ollama |
