import { useEffect, useMemo, useState } from "react";

import DocumentAuditor from "./DocumentAuditor.jsx";

const API_BASE = import.meta.env.VITE_API_URL?.replace(/\/+$/, "");

async function request(path, options = {}) {
  if (!API_BASE) {
    throw new Error("VITE_API_URL is missing. Set it in frontend/.env and restart Vite.");
  }
  const response = await fetch(`${API_BASE}${path}`, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.detail || `Request failed (${response.status})`);
  }
  return payload;
}

function createSessionId() {
  return globalThis.crypto?.randomUUID?.() || `session-${Date.now()}`;
}

export default function App() {
  const initialSession =
    localStorage.getItem("pdf-rag-session") || createSessionId();
  const [sessionInput, setSessionInput] = useState(initialSession);
  const [sessionId, setSessionId] = useState(initialSession);
  const [documentNames, setDocumentNames] = useState([]);
  const [chunkCount, setChunkCount] = useState(0);
  const [history, setHistory] = useState([]);
  const [activeTurn, setActiveTurn] = useState(null);
  const [files, setFiles] = useState([]);
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  const activeTurnIndex = useMemo(() => {
    if (!activeTurn || history.length === 0) return -1;
    return history.indexOf(activeTurn);
  }, [activeTurn, history]);

  useEffect(() => {
    localStorage.setItem("pdf-rag-session", sessionId);
    let active = true;

    request(`/sessions/${encodeURIComponent(sessionId)}`)
      .then((session) => {
        if (!active) return;
        setDocumentNames(session.document_names);
        setChunkCount(session.chunk_count);
        setHistory(session.history);
        setActiveTurn(session.history.at(-1) || null);
      })
      .catch((requestError) => {
        if (!active) return;
        setError(requestError.message);
      });

    return () => {
      active = false;
    };
  }, [sessionId]);

  async function activateSession(event) {
    event.preventDefault();
    const nextSession = sessionInput.trim();
    if (!nextSession) {
      setError("Enter a session ID.");
      return;
    }
    setError("");
    setNotice("");
    setSessionId(nextSession);
  }

  async function uploadDocuments(event) {
    event.preventDefault();
    if (files.length === 0) {
      setError("Choose at least one PDF to upload.");
      return;
    }

    setBusy(true);
    setError("");
    setNotice("");
    const formData = new FormData();
    files.forEach((file) => formData.append("files", file));

    try {
      const result = await request(
        `/sessions/${encodeURIComponent(sessionId)}/documents`,
        { method: "POST", body: formData },
      );
      setDocumentNames(result.document_names);
      setChunkCount(result.chunk_count);
      setNotice(`Indexed ${files.length} PDF${files.length === 1 ? "" : "s"}.`);
      setFiles([]);
      document.getElementById("pdf-upload").value = "";
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusy(false);
    }
  }

  async function askQuestion(event) {
    event.preventDefault();
    const query = question.trim();
    if (!query) return;

    setBusy(true);
    setError("");
    setNotice("");
    try {
      const turn = await request(
        `/sessions/${encodeURIComponent(sessionId)}/chat`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query }),
        },
      );
      setHistory((previous) => [...previous, turn]);
      setActiveTurn(turn);
      setQuestion("");
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusy(false);
    }
  }

  function chooseTurn(turn) {
    setActiveTurn(turn);
    setError("");
  }

  return (
    <main className="mx-auto min-h-screen max-w-[1500px] px-4 py-8 sm:px-7 lg:px-10">
      <header className="mb-7 flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="mb-2 inline-flex items-center gap-2 rounded-full border border-indigo-100 bg-white/80 px-3 py-1 text-xs font-semibold uppercase tracking-[0.16em] text-indigo-700 shadow-sm">
            <span className="h-2 w-2 rounded-full bg-indigo-500" />
            Citation-grounded AI
          </div>
          <h1 className="text-3xl font-semibold tracking-tight text-slate-950 sm:text-4xl">
            PDF RAG Auditor
          </h1>
          <p className="mt-2 max-w-2xl text-sm leading-6 text-slate-600">
            Ask questions about your PDFs, then inspect the source and NLI
            verification for every generated claim.
          </p>
        </div>
        <div className="rounded-2xl border border-white bg-white/75 px-4 py-3 shadow-sm">
          <p className="text-xs font-medium uppercase tracking-wide text-slate-500">
            Indexed sources
          </p>
          <p className="mt-1 text-lg font-semibold text-slate-900">
            {documentNames.length} documents
            <span className="ml-2 text-sm font-normal text-slate-500">
              · {chunkCount} chunks
            </span>
          </p>
        </div>
      </header>

      <section className="mb-6 grid gap-4 xl:grid-cols-[0.9fr_1.1fr]">
        <form
          onSubmit={activateSession}
          className="rounded-2xl border border-white bg-white/85 p-5 shadow-sm"
        >
          <label
            htmlFor="session-id"
            className="mb-2 block text-sm font-semibold text-slate-800"
          >
            Conversation session
          </label>
          <div className="flex gap-2">
            <input
              id="session-id"
              value={sessionInput}
              onChange={(event) => setSessionInput(event.target.value)}
              className="min-w-0 flex-1 rounded-xl border border-slate-200 bg-slate-50 px-3 py-2.5 text-sm outline-none transition focus:border-indigo-400 focus:ring-4 focus:ring-indigo-100"
              maxLength={128}
            />
            <button
              type="submit"
              className="rounded-xl bg-slate-900 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-slate-700"
            >
              Open
            </button>
          </div>
          <p className="mt-2 text-xs text-slate-500">
            Use the same ID to return to this session while the API is running.
          </p>
        </form>

        <form
          onSubmit={uploadDocuments}
          className="rounded-2xl border border-white bg-white/85 p-5 shadow-sm"
        >
          <label
            htmlFor="pdf-upload"
            className="mb-2 block text-sm font-semibold text-slate-800"
          >
            Add PDF documents
          </label>
          <div className="flex flex-wrap items-center gap-3">
            <input
              id="pdf-upload"
              type="file"
              accept=".pdf,application/pdf"
              multiple
              onChange={(event) => setFiles(Array.from(event.target.files || []))}
              className="block min-w-0 flex-1 text-sm text-slate-600 file:mr-3 file:rounded-lg file:border-0 file:bg-indigo-50 file:px-3 file:py-2 file:text-sm file:font-semibold file:text-indigo-700 hover:file:bg-indigo-100"
            />
            <button
              type="submit"
              disabled={busy || files.length === 0}
              className="rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {busy ? "Working…" : "Upload and index"}
            </button>
          </div>
          <div className="mt-3 flex flex-wrap gap-2">
            {documentNames.map((name) => (
              <span
                key={name}
                className="rounded-full bg-slate-100 px-3 py-1 text-xs text-slate-600"
              >
                {name}
              </span>
            ))}
            {files.length > 0 && (
              <span className="self-center text-xs text-slate-500">
                {files.length} selected
              </span>
            )}
          </div>
        </form>
      </section>

      <form
        onSubmit={askQuestion}
        className="mb-6 rounded-2xl border border-indigo-100 bg-white p-4 shadow-sm sm:flex sm:items-end sm:gap-3 sm:p-5"
      >
        <div className="min-w-0 flex-1">
          <label
            htmlFor="question"
            className="mb-2 block text-sm font-semibold text-slate-800"
          >
            Ask your documents
          </label>
          <textarea
            id="question"
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault();
                event.currentTarget.form.requestSubmit();
              }
            }}
            placeholder="Ask a question grounded in your uploaded PDFs…"
            rows={2}
            className="block w-full resize-y rounded-xl border border-slate-200 bg-slate-50 px-4 py-3 text-sm leading-6 outline-none transition placeholder:text-slate-400 focus:border-indigo-400 focus:ring-4 focus:ring-indigo-100"
          />
        </div>
        <button
          type="submit"
          disabled={busy || !question.trim() || documentNames.length === 0}
          className="mt-3 inline-flex h-11 items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50 sm:mt-0"
        >
          {busy ? "Auditing…" : "Ask and verify"}
          <span aria-hidden="true">→</span>
        </button>
      </form>

      {(error || notice) && (
        <div
          role={error ? "alert" : "status"}
          className={`mb-5 rounded-xl border px-4 py-3 text-sm ${
            error
              ? "border-red-200 bg-red-50 text-red-800"
              : "border-emerald-200 bg-emerald-50 text-emerald-800"
          }`}
        >
          {error || notice}
        </div>
      )}

      <section className="mb-6 rounded-2xl border border-white bg-white/75 p-5 shadow-sm">
        <div className="mb-4 flex items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Conversation
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              Select an earlier response to review its evidence.
            </p>
          </div>
          <span className="rounded-full bg-slate-100 px-3 py-1 text-xs font-medium text-slate-600">
            {history.length} {history.length === 1 ? "question" : "questions"}
          </span>
        </div>
        {history.length === 0 ? (
          <p className="rounded-xl border border-dashed border-slate-200 px-4 py-6 text-center text-sm text-slate-500">
            Upload a PDF and ask your first question to begin.
          </p>
        ) : (
          <ol className="max-h-80 space-y-3 overflow-y-auto pr-1">
            {history.map((turn, index) => (
              <li key={`${turn.query}-${index}`}>
                <button
                  type="button"
                  onClick={() => chooseTurn(turn)}
                  aria-pressed={activeTurnIndex === index}
                  className={`w-full rounded-xl border p-4 text-left transition ${
                    activeTurnIndex === index
                      ? "border-indigo-300 bg-indigo-50/70"
                      : "border-slate-100 bg-white hover:border-slate-200"
                  }`}
                >
                  <span className="mb-1 block text-xs font-semibold uppercase tracking-wide text-indigo-700">
                    You
                  </span>
                  <span className="block text-sm text-slate-800">{turn.query}</span>
                  <span className="mb-1 mt-3 block text-xs font-semibold uppercase tracking-wide text-slate-500">
                    Assistant
                  </span>
                  <span className="block text-sm leading-6 text-slate-700">
                    {turn.answer}
                  </span>
                </button>
              </li>
            ))}
          </ol>
        )}
      </section>

      {activeTurn && (
        <section>
          <div className="mb-3 flex flex-wrap items-end justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Source audit
              </h2>
              <p className="mt-1 text-sm text-slate-500">
                {activeTurn.abstained
                  ? "No claim met the entailment threshold."
                  : "Select a claim to jump to its source excerpt."}
              </p>
            </div>
            <span className="text-xs text-slate-500">
              Entailment threshold: 75%
            </span>
          </div>
          <DocumentAuditor
            claims={activeTurn.claims}
            chunks={activeTurn.sources}
          />
        </section>
      )}

      <footer className="mt-8 text-center text-xs text-slate-400">
        PDF RAG Auditor · Answers are shown with source-level entailment checks.
      </footer>
    </main>
  );
}
