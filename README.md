# Conversational RAG with PDF and NLI Guardrails

PDF question answering with a React + Tailwind frontend and a FastAPI backend. The backend performs PDF extraction, hybrid retrieval, Groq answer generation, and NLI claim verification.

## Features

- Upload multiple PDFs and keep a per-session conversation.
- Extract page text and bounding boxes; split into 500-character chunks with 50-character overlap.
- Retrieve with BM25 and BGE embeddings, merge results with RRF, then rerank.
- Generate citation-grounded claims and score them with an NLI model.
- Flag claims below 0.75 entailment and abstain if none pass.
- Inspect claims, page numbers, and their source excerpts in the React audit view.

## Requirements

- Python 3.10+
- Node.js 20.19+ and npm
- A Groq API key
- Optional Hugging Face token for model downloads

## Install

Run these commands in **Windows Command Prompt** from the repository root:

```bat
python -m venv backend\venv
backend\venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
```

Create `backend\.env` and add your credentials:

```dotenv
GROQ_API_KEY=your_groq_api_key
HF_TOKEN=your_hugging_face_token
```

`GROQ_API_KEY` is required. `HF_TOKEN` is optional for public model downloads. Never commit real tokens.

Install the frontend dependencies:

```bat
cd frontend
npm install
cd ..
```

The backend URL is configured in `frontend/.env` with `VITE_API_URL`. Update it
if your FastAPI server runs at a different address, then restart the Vite
development server. This value is bundled into the frontend and must not contain
secrets.

## Start the application

Open two Command Prompt windows in the repository root.

**Terminal 1 — FastAPI backend:**

```bat
backend\venv\Scripts\activate.bat
uvicorn backend.app:app --reload
```

**Terminal 2 — React frontend:**

```bat
cd frontend
npm run dev
```

Open `http://127.0.0.1:5173`. FastAPI docs are at `http://127.0.0.1:8000/docs`; health is at `http://127.0.0.1:8000/health`.

The first PDF upload may take several minutes while the embedding and reranker models download. Chroma indexes and chat sessions are in memory and reset when the backend restarts.

## Use

1. Keep or change the session ID in the frontend.
2. Select one or more PDFs and choose **Upload and index**.
3. Ask a question with **Ask and verify**.
4. Select a response in the conversation to inspect its claim scores and source excerpts.

## Backend API

- `POST /sessions/{session_id}/documents` — multipart upload; send one or more `files`.
- `GET /sessions/{session_id}` — read indexed documents and conversation history.
- `POST /sessions/{session_id}/chat` — JSON body `{"query":"..."}`; returns the answer, audited claims, and source chunks.
- `POST /answer` — directly audit a query with 1–4 supplied chunk objects.

`backend/pdf_ingestion.py` provides `ingest_pdf(path)`. `backend/hybrid_retriever.py` provides `HybridRetriever.index(chunks)` and `.query(question)`.

## Evaluation

Create `gold_qa.json` with rows containing `question`, `ground_truth_answer`, `expected_chunk_id`, and boolean `is_unanswerable`. `chunks.json` should be a JSON array of chunk objects from `ingest_pdf`; IDs must match `expected_chunk_id`.

```bat
backend\venv\Scripts\activate.bat
python -m backend.evaluate --gold gold_qa.json --chunks chunks.json
```

The comparison reports Ragas Faithfulness and Context Precision, Citation Recall, and the true-refusal rate on unanswerable questions. Both runs use the Groq model configured by `GROQ_API_KEY`; the baseline uses dense retrieval and the guarded pipeline uses hybrid retrieval plus NLI.

## Project layout

```text
.
|-- backend/
|   |-- app.py
|   |-- guarded_api.py
|   |-- pdf_ingestion.py
|   |-- hybrid_retriever.py
|   |-- evaluate.py
|   `-- requirements.txt
|-- frontend/
|   |-- package.json
|   |-- vite.config.js
|   |-- tailwind.config.js
|   `-- src/
|       |-- App.jsx
|       |-- DocumentAuditor.jsx
|       `-- main.jsx
`-- tests/
```

Models: `BAAI/bge-small-en-v1.5`, `BAAI/bge-reranker-base`, and `cross-encoder/nli-deberta-v3-base`; Groq chat model: `openai/gpt-oss-20b`.
