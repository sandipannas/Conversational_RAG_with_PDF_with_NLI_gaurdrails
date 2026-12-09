import { useEffect, useMemo, useState } from "react";

export default function DocumentAuditor({ claims = [], chunks = [] }) {
  const [selectedChunkId, setSelectedChunkId] = useState(null);
  const pages = useMemo(() => {
    const groups = chunks.reduce((result, chunk) => {
      const sourceName = chunk.source_name || "Document";
      const pageNumber = chunk.page_number ?? 1;
      const key = `${sourceName}:${pageNumber}`;
      result[key] ??= { key, sourceName, pageNumber, chunks: [] };
      result[key].chunks.push(chunk);
      return result;
    }, {});
    return Object.values(groups).sort(
      (left, right) =>
        left.sourceName.localeCompare(right.sourceName) ||
        left.pageNumber - right.pageNumber,
    );
  }, [chunks]);

  const selectedChunk = chunks.find((chunk) => chunk.chunk_id === selectedChunkId);

  useEffect(() => {
    if (selectedChunkId) {
      document
        .getElementById(`source-${selectedChunkId}`)
        ?.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }, [selectedChunkId]);

  return (
    <div className="grid min-h-[70vh] grid-cols-1 gap-4 bg-slate-100 p-4 lg:grid-cols-2">
      <section aria-label="Audited answer" className="overflow-y-auto rounded-xl bg-white p-5 shadow-sm">
        <h1 className="mb-4 text-xl font-semibold text-slate-900">Answer audit</h1>
        <ul className="space-y-3">
          {claims.map((claim) => (
            <li key={`${claim.chunk_id}-${claim.statement}`}>
              <button
                type="button"
                aria-pressed={selectedChunkId === claim.chunk_id}
                onClick={() => setSelectedChunkId(claim.chunk_id)}
                className="w-full rounded-lg border border-slate-200 p-4 text-left transition hover:border-indigo-300 hover:bg-indigo-50 focus:outline-none focus:ring-2 focus:ring-indigo-500"
              >
                <span className="block text-sm leading-6 text-slate-800">{claim.statement}</span>
                <span className="mt-2 block max-h-12 overflow-hidden text-xs leading-5 text-slate-500">
                  Checked evidence: {claim.evidence_text}
                </span>
                <span
                  className={`mt-3 inline-flex rounded-full px-2.5 py-1 text-xs font-medium ${
                    claim.flagged
                      ? "bg-red-100 text-red-800"
                      : "bg-green-100 text-green-800"
                  }`}
                >
                  {claim.flagged
                    ? `Flagged · entailment ${(claim.entailment_probability * 100).toFixed(1)}%`
                    : `Verified · entailment ${(claim.entailment_probability * 100).toFixed(1)}%`}
                </span>
                <span className="ml-2 text-xs text-slate-500">
                  Page {chunks.find((chunk) => chunk.chunk_id === claim.chunk_id)?.page_number ?? "—"}
                </span>
              </button>
            </li>
          ))}
          {claims.length === 0 && (
            <li className="rounded-lg border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">
              No claims were verified from the supplied excerpts.
            </li>
          )}
        </ul>
      </section>

      <section
        aria-label="Source document excerpts"
        className="max-h-[80vh] overflow-y-auto rounded-xl bg-white p-5 shadow-sm"
      >
        <h2 className="mb-4 text-xl font-semibold text-slate-900">
          Source document
          {selectedChunk
            ? ` · ${selectedChunk.source_name || "document"} · page ${selectedChunk.page_number}`
            : ""}
        </h2>
        <div className="space-y-6">
          {pages.map(({ key, sourceName, pageNumber, chunks: pageChunks }) => (
              <article key={key} className="space-y-2">
                <h3 className="sticky top-0 bg-white py-2 text-sm font-semibold text-slate-500">
                  {sourceName} · page {pageNumber}
                </h3>
                {pageChunks.map((chunk) => {
                  const selected = chunk.chunk_id === selectedChunkId;
                  return (
                    <p
                      key={chunk.chunk_id}
                      id={`source-${chunk.chunk_id}`}
                      className={`whitespace-pre-wrap rounded-md border-l-4 p-3 text-sm leading-7 text-slate-800 ${
                        selected
                          ? "border-indigo-500 bg-indigo-50 ring-1 ring-indigo-200"
                          : "border-transparent bg-slate-50"
                      }`}
                    >
                      {chunk.text}
                    </p>
                  );
                })}
              </article>
            ))}
        </div>
      </section>
    </div>
  );
}
