import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import { num, pages, pct } from "../format";
import type { ChunkContext, Citation, SearchHit, Span } from "../types";

export type InspectorTarget =
  | { kind: "citation"; citation: Citation; messageId: string }
  | { kind: "hit"; hit: SearchHit; messageId: string };

interface Props {
  target: InspectorTarget | null;
  onClose: () => void;
}

/** Reflows hard-wrapped lines (common in PDF extraction). Replaces a single newline with a single
 * space, so string lengths, and therefore highlight offsets, are unchanged. */
const reflow = (t: string) => {
  const chars = t.split("");
  let lineStart = 0;
  for (let i = 0; i < chars.length; i++) {
    if (chars[i] !== "\n") continue;
    const line = t.slice(lineStart, i).trim();
    const nextIsBreak = t[i + 1] === "\n" || t[i - 1] === "\n";
    // Only join wrapped body lines; keep breaks after short lines (headings, paragraph ends).
    if (!nextIsBreak && line.length > 60) chars[i] = " ";
    lineStart = i + 1;
  }
  return chars.join("");
};

/** Splits the chunk text into plain / highlighted runs using document-level highlight offsets. */
function segment(text: string, chunkStart: number, highlights: Span[]) {
  const runs: { text: string; marked: boolean }[] = [];
  let cursor = 0;
  const local = highlights
    .map((h) => ({ start: Math.max(0, h.start - chunkStart), end: Math.min(text.length, h.end - chunkStart) }))
    .filter((h) => h.end > h.start)
    .sort((a, b) => a.start - b.start);
  for (const h of local) {
    if (h.start < cursor) continue;
    if (h.start > cursor) runs.push({ text: text.slice(cursor, h.start), marked: false });
    runs.push({ text: text.slice(h.start, h.end), marked: true });
    cursor = h.end;
  }
  if (cursor < text.length) runs.push({ text: text.slice(cursor), marked: false });
  return runs;
}

export default function SourceInspector({ target, onClose }: Props) {
  const [ctx, setCtx] = useState<ChunkContext | null>(null);
  const [error, setError] = useState<string | null>(null);
  const markRef = useRef<HTMLElement | null>(null);
  const chunkRef = useRef<HTMLSpanElement | null>(null);

  const chunkId = target ? (target.kind === "citation" ? target.citation.chunk_id : target.hit.chunk_id) : null;

  useEffect(() => {
    if (chunkId === null) return;
    let cancelled = false;
    setError(null);
    api
      .chunk(chunkId, 700)
      .then((c) => !cancelled && setCtx(c))
      .catch((e) => !cancelled && setError((e as Error).message));
    return () => {
      cancelled = true;
    };
  }, [chunkId]);

  useEffect(() => {
    (markRef.current ?? chunkRef.current)?.scrollIntoView({ block: "center", behavior: "smooth" });
  }, [ctx, target]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const highlights = target?.kind === "citation" ? target.citation.highlights : [];
  const ready = ctx && ctx.chunk.id === chunkId;
  // Reflow the whole visible window once (length-preserving), then slice it back apart.
  const flowed = ready ? reflow(ctx.before + ctx.chunk.text + ctx.after) : "";
  const bLen = ready ? ctx.before.length : 0;
  const cLen = ready ? ctx.chunk.text.length : 0;
  const runs = ready ? segment(flowed.slice(bLen, bLen + cLen), ctx.chunk.char_start, highlights) : [];
  const firstMarked = runs.findIndex((r) => r.marked);

  return (
    <aside
      aria-label="Source inspector"
      className={`${
        target ? "fixed inset-0 z-30 flex md:left-auto md:w-[min(32rem,100%)] md:shadow-2xl" : "hidden"
      } min-h-0 flex-col border-l border-rule bg-surface xl:static xl:z-auto xl:flex xl:w-auto xl:shadow-none`}
    >
      <div className="flex items-start gap-3 border-b border-rule px-5 py-3">
        <div className="min-w-0 flex-1">
          {target ? (
            <>
              <p className="text-xs text-muted">
                {target.kind === "citation" ? `Source ${target.citation.number}` : `Retrieved passage ${target.hit.rank}`}
              </p>
              <h2 className="truncate font-serif text-lg font-semibold" title={ready ? ctx.document.title : ""}>
                {ready ? ctx.document.title : "Loading…"}
              </h2>
              {ready && (
                <p className="truncate text-xs text-muted">
                  {ctx.document.filename}, {pages(ctx.chunk.page_start, ctx.chunk.page_end)}
                  {ctx.chunk.section_title && `, section “${ctx.chunk.section_title}”`}
                </p>
              )}
            </>
          ) : (
            <h2 className="text-sm font-semibold">Source</h2>
          )}
        </div>
        {target && (
          <button onClick={onClose} className="rounded px-2 py-1 text-sm text-muted hover:bg-paper hover:text-ink" aria-label="Close source">
            Close
          </button>
        )}
      </div>

      <div className="scroll-thin min-h-0 flex-1 overflow-y-auto px-5 py-4">
        {!target && (
          <p className="text-sm text-muted">
            Select a numbered citation in an answer to read the passage it came from, with the supporting sentence marked.
          </p>
        )}
        {error && <p className="text-sm text-bad">{error}</p>}
        {target && ready && (
          <>
            <Scores target={target} />
            <div className="mt-4 whitespace-pre-wrap font-serif text-[0.98rem] leading-[1.75]">
              {ctx.context_start > 0 && <span className="text-muted">… </span>}
              <span className="text-muted">{flowed.slice(0, bLen)}</span>
              <span ref={chunkRef} className="rounded-sm bg-lapis-soft/60 px-0.5 py-0.5 dark:bg-lapis-soft/50">
                {runs.map((run, i) =>
                  run.marked ? (
                    <mark
                      key={`${chunkId}-${i}`}
                      ref={i === firstMarked ? markRef : undefined}
                      className="marker marker-sweep"
                    >
                      {run.text}
                    </mark>
                  ) : (
                    <span key={i}>{run.text}</span>
                  ),
                )}
              </span>
              <span className="text-muted">{flowed.slice(bLen + cLen)}</span>
              {ctx.after && <span className="text-muted"> …</span>}
            </div>
            <p className="mt-4 text-xs text-muted">
              Characters {ctx.chunk.char_start.toLocaleString()}–{ctx.chunk.char_end.toLocaleString()} of the document text,
              passage {ctx.chunk.chunk_index + 1} of {ctx.document.num_chunks}.
            </p>
          </>
        )}
      </div>
    </aside>
  );
}

function Scores({ target }: { target: InspectorTarget }) {
  if (target.kind === "citation") {
    const c = target.citation;
    return (
      <p className="text-xs text-muted">
        {c.highlights.length ? "Marked: the sentence that best supports the claim." : "No single sentence matched strongly."}
        {c.support !== null && ` Term support ${pct(c.support)}.`}
      </p>
    );
  }
  const h = target.hit;
  return (
    <dl className="grid grid-cols-3 gap-2 text-xs">
      <div>
        <dt className="text-muted">BM25 rank</dt>
        <dd className="font-medium tabular-nums">{h.sparse_rank ?? "not retrieved"}</dd>
      </div>
      <div>
        <dt className="text-muted">Vector rank</dt>
        <dd className="font-medium tabular-nums">{h.dense_rank ?? "not retrieved"}</dd>
      </div>
      <div>
        <dt className="text-muted">Fused score</dt>
        <dd className="font-medium tabular-nums">{num(h.score, 3)}</dd>
      </div>
    </dl>
  );
}
