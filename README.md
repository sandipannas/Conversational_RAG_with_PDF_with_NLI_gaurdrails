# Conversational RAG with PDF and NLI Guardrails

A Streamlit application that lets users upload one or more PDF documents and ask questions about them through a conversational retrieval-augmented generation (RAG) pipeline.

The application retrieves relevant PDF text, reformulates follow-up questions using chat history, and sends the retrieved context to a Groq-hosted language model. Answers are restricted by a prompt to the retrieved document context rather than relying only on the model's general knowledge.

> The current implementation uses context-grounded prompting as its guardrail. It does not yet perform a separate NLI entailment or contradiction classification step.

## Features

- Upload and process multiple PDF files
- Split PDF content into overlapping text chunks
- Create embeddings with `all-MiniLM-L6-v2`
- Store temporary vector indexes in ChromaDB
- Rewrite follow-up questions into standalone questions
- Maintain separate in-session chat history for each session ID
- Generate concise answers with `openai/gpt-oss-20b` through Groq
- Warn users when no PDF or Groq API key is available

## Technology Stack

- [Streamlit](https://streamlit.io/) - Web interface
- [LangChain](https://www.langchain.com/) - RAG and chat-history orchestration
- [Groq](https://groq.com/) - Hosted LLM inference
- [Hugging Face](https://huggingface.co/) - Sentence embeddings
- [ChromaDB](https://www.trychroma.com/) - In-memory vector storage
- [PyPDF](https://pypdf.readthedocs.io/) - PDF text loading
- [python-dotenv](https://saurabh-kumar.com/python-dotenv/) - Environment variable loading

## How It Works

1. A user enters a session ID and uploads one or more PDF files.
2. Each PDF is copied temporarily to `backend/temp.pdf` and loaded with `PyPDFLoader`.
3. The extracted text is split into chunks of 5,000 characters with 500-character overlap.
4. Sentence-transformer embeddings are generated and stored in Chroma.
5. A history-aware retriever reformulates the latest question when it depends on earlier conversation context.
6. Relevant document chunks are passed to the Groq LLM as context.
7. The answer is returned in the Streamlit interface along with the chat history.

## Prerequisites

- Python 3.10 or newer
- A [Groq API key](https://console.groq.com/)
- Optional: a [Hugging Face token](https://huggingface.co/settings/tokens)

## Installation

The commands below use **Windows Command Prompt (CMD)**.

### 1. Clone the repository

```bat
git clone https://github.com/sandipannas/Conversational_RAG_with_PDF_with_NLI_gaurdrails.git
cd Conversational_RAG_with_PDF_with_NLI_gaurdrails
```

### 2. Create and activate a virtual environment

```bat
cd backend
python -m venv venv
venv\Scripts\activate.bat
```

### 3. Install dependencies

```bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Create `backend\.env` using Notepad:

```bat
notepad .env
```

Add:

```dotenv
GROQ_API_KEY=your_groq_api_key
HF_TOKEN=your_hugging_face_token
```

`GROQ_API_KEY` is required. `HF_TOKEN` may be needed depending on your Hugging Face access and cache state.

> Never commit real API keys or tokens. The repository ignores `backend/.env` and `backend/venv/`.

## Running the Application

Open Command Prompt in the repository root, then run:

```bat
cd backend
streamlit run app.py
```

Then open the local URL shown by Streamlit, enter a session ID, upload one or more PDFs, and submit a question.

## Usage

1. Enter a unique session ID to keep a separate conversation history.
2. Upload one or more PDF files.
3. Ask a question in the **Your question** field.
4. Review the answer generated from the retrieved PDF context.

Example questions:

- What is the main topic of this document?
- Summarize the conclusions.
- What does the document say about the first research method?
- What is different between section two and section three?

## Project Structure

```text
.
|-- README.md
`-- backend/
    |-- app.py
    |-- requirements.txt
    |-- .gitignore
    `-- .env                 # Local secrets; not committed
```

## Configuration

The application currently uses these defaults in `backend/app.py`:

| Setting | Value |
|---|---|
| Embedding model | `all-MiniLM-L6-v2` |
| Groq chat model | `openai/gpt-oss-20b` |
| Chunk size | 5,000 characters |
| Chunk overlap | 500 characters |
| Temporary PDF path | `./temp.pdf` |
| Default session ID | `default_session` |
