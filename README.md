# Enterprise AI Document Assistant

Enterprise document Q&A using Retrieval-Augmented Generation. Upload PDF/DOCX files, ask questions, and get grounded answers with file and page citations using FastAPI, Hugging Face, and FAISS.

Ask questions about enterprise PDFs and Word documents, with answers grounded in retrieved passages and citations to the source file and page.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688.svg)](https://fastapi.tiangolo.com/)
[![CI](https://github.com/javindiNethnika/Enterprise-AI-Document-Assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/javindiNethnika/Enterprise-AI-Document-Assistant/actions/workflows/ci.yml)

## Features

- Upload PDF and DOCX documents with filename sanitization and a configurable size limit.
- Extract page-aware text, then split it into overlapping character chunks.
- Embed passages with normalized `sentence-transformers/all-MiniLM-L6-v2` vectors.
- Persist vectors in a FAISS `IndexFlatIP` index and passage metadata in JSON.
- Answer questions with a configurable Hugging Face model; the default is `google/flan-t5-base` for CPU inference.
- Return citations with ranked ID, source filename, page, snippet, and similarity score.
- List and delete indexed documents; deletion rebuilds the FAISS index.
- Evaluate retrieval quality with hit@1, hit@3, and hit@k.
- Load embedding and generation models lazily, so API imports and tests do not download models.

## Architecture

```mermaid
flowchart LR
    U[User] --> API[FastAPI]
    API --> UP[Upload PDF or DOCX]
    UP --> EX[Extract text by page]
    EX --> CH[Chunk with overlap]
    CH --> EMB[Sentence Transformers]
    EMB --> FAISS[(FAISS IndexFlatIP)]
    CH --> META[(JSON metadata)]
    U --> Q[Ask question]
    Q --> API
    API --> EMB
    EMB --> RET[Top-k retrieval]
    FAISS --> RET
    META --> RET
    RET --> PROMPT[Grounded prompt with numbered passages]
    PROMPT --> LLM[Hugging Face model]
    LLM --> RESP[Answer and citations]
    RESP --> U
```

## Tech Stack

| Area | Technology |
| --- | --- |
| Runtime and API | Python 3.10+, FastAPI, Uvicorn |
| Configuration and validation | pydantic-settings, Pydantic |
| Embeddings | sentence-transformers, `all-MiniLM-L6-v2` |
| Generation | transformers, default `google/flan-t5-base` |
| Vector search | FAISS `IndexFlatIP`, normalized vectors |
| Document parsing | pypdf, python-docx |
| Tests | pytest, FastAPI TestClient |
| Container and CI | Docker, GitHub Actions |

## Setup

Python 3.11 is recommended. Model files are downloaded the first time a document is embedded or a question is answered; the API does not load models at startup.

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate the environment again.

### macOS and Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

## Configuration

Copy `.env.example` to `.env`. Available settings:

| Variable | Default | Description |
| --- | --- | --- |
| `DATA_DIR` | `data` | Upload staging area and persistent FAISS/JSON index directory |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Hugging Face sentence embedding model |
| `LLM_MODEL` | `google/flan-t5-base` | Hugging Face encoder-decoder or causal generation model |
| `CHUNK_SIZE` | `800` | Maximum characters per chunk |
| `CHUNK_OVERLAP` | `150` | Overlap characters between chunks; must be smaller than chunk size |
| `DEFAULT_TOP_K` | `5` | Default number of passages retrieved per question |
| `MAX_UPLOAD_SIZE_MB` | `25` | Maximum accepted upload size |
| `LLM_MAX_NEW_TOKENS` | `256` | Maximum generated answer length |

DOCX files do not have stable page numbers until rendered by a word processor. Explicit page breaks are used when present; otherwise, DOCX text is associated with page 1. Scanned PDFs have no extractable text and currently need OCR before upload.

## Run the API

From the activated virtual environment:

```bash
uvicorn app.main:app --reload
```

The API is available at `http://127.0.0.1:8000`; interactive OpenAPI docs are at `http://127.0.0.1:8000/docs`.

## API Usage

Upload a document:

```bash
curl -X POST "http://127.0.0.1:8000/upload" \
  -F "file=@./employee-handbook.pdf"
```

Ask a question:

```bash
curl -X POST "http://127.0.0.1:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{"question":"How many years are employee records retained?","top_k":5}'
```

Example response:

```json
{
  "answer": "Employee records are retained for seven years [1].",
  "citations": [
    {
      "id": 1,
      "source": "employee-handbook.pdf",
      "page": 12,
      "snippet": "Employment records are retained for seven years after separation...",
      "score": 0.784
    }
  ]
}
```

`id` is the one-based position of the passage in the prompt; a generated `[1]` citation refers to citation ID 1. `score` is the inner product of normalized vectors (cosine similarity).

List indexed documents:

```bash
curl "http://127.0.0.1:8000/documents"
```

Check service health and vector count:

```bash
curl "http://127.0.0.1:8000/health"
```

Delete a document and its vectors:

```bash
curl -X DELETE "http://127.0.0.1:8000/documents/employee-handbook.pdf"
```

The API returns `415` for unsupported file types, `413` when the upload limit is exceeded, `422` for corrupted or text-empty documents, and `409` when asking before any documents are indexed.

## Tests

```bash
python -m pytest -q
```

API tests use fake embedding and generation services. The test suite does not download Hugging Face models.

## Docker

Build and run the service from the repository root:

```bash
docker build -t enterprise-ai-document-assistant .
docker run --rm -p 8000:8000 --env-file .env -v "${PWD}/data:/app/data" enterprise-ai-document-assistant
```

The container uses Python 3.11 and listens on port 8000. Mounting `data` preserves the index between container runs. The first upload/question may download the configured embedding and generation models.

## Retrieval Evaluation

Create a JSON array with expected source and page labels:

```json
[
  {
    "question": "How many years are employee records retained?",
    "expected_source": "employee-handbook.pdf",
    "expected_page": 12
  }
]
```

Upload the evaluation documents first, then run:

```bash
python scripts/evaluate.py evaluation.json --top-k 5
```

The script embeds each question, retrieves passages without invoking the LLM, and reports the fraction of cases where the expected source/page appears in the first result, first three results, and first `k` results.

| Metric | Baseline | Current |
| --- | ---: | ---: |
| hit@1 | Not measured | -- |
| hit@3 | Not measured | -- |
| hit@5 | Not measured | -- |

Replace the placeholders after running on a labeled evaluation set.

## Project Structure

```text
.
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── embeddings.py
│   ├── ingestion.py
│   ├── llm.py
│   ├── main.py
│   ├── rag.py
│   ├── schemas.py
│   └── vector_store.py
├── data/                       # ignored uploads, FAISS index, and metadata
├── scripts/
│   └── evaluate.py
├── tests/
│   ├── test_api.py
│   ├── test_chunking.py
│   └── test_vector_store.py
├── .github/workflows/ci.yml
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── LICENSE
├── README.md
└── requirements.txt
```

## Roadmap

- Add cross-encoder re-ranking after vector retrieval.
- Stream generated answers with Server-Sent Events (SSE).
- Build a Streamlit or React user interface.
- Add multi-user collections and access controls.
- Add OCR for scanned PDFs.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
