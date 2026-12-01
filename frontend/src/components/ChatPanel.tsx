import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import { ms, num, pages } from "../format";
import type { AppConfig, LLMMode, QueryResponse, RetrievalMode, SearchHit } from "../types";
import AnswerText from "./AnswerText";
import GroundingMeter from "./GroundingMeter";
import type { InspectorTarget } from "./SourceInspector";

export interface ChatMessage {
  id: string;
  question: string;
  pending: boolean;
  response?: QueryResponse;
  error?: string;
}

interface Props {
  messages: ChatMessage[];
  onAsk: (q: string) => void;
  hasDocuments: boolean;
  scopeCount: number;
  mode: RetrievalMode;
  onModeChange: (m: RetrievalMode) => void;
  topK: number;
  onTopKChange: (k: number) => void;
  llmMode: LLMMode;
  onLlmModeChange: (m: LLMMode) => void;
  config: AppConfig | null;
  target: InspectorTarget | null;
  onInspect: (t: InspectorTarget) => void;
}

const SUGGESTIONS = [
  "What happens when a Raft follower stops hearing from the leader?",
  "How long are application logs retained?",
  "What does error code E12 mean?",
];

export default function ChatPanel(props: Props) {
  const { messages, onAsk, hasDocuments } = props;
  const [draft, setDraft] = useState("");
  const endRef = useRef<HTMLDivElement>(null);
  const busy = messages.some((m) => m.pending);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages]);

  const submit = (q?: string) => {
    const question = (q ?? draft).trim();
    if (!question || busy) return;
    onAsk(question);
    setDraft("");
  };

  return (
    <section className="flex min-h-0 flex-col" aria-label="Questions and answers">
      <Controls {...props} />
      <div className="scroll-thin min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-[46rem] px-5 py-6">
          {messages.length === 0 && (
            <div className="py-10">
              <p className="font-serif text-2xl leading-snug">Ask a question about your documents.</p>
              <p className="mt-2 max-w-prose text-muted">
                Every sentence in an answer links to the passage it came from. Select a numbered source to see the exact
                text, highlighted on its page.
              </p>
              {hasDocuments ? (
                <div className="mt-6 flex flex-col items-start gap-2">
                  {SUGGESTIONS.map((s) => (
                    <button
                      key={s}
                      onClick={() => submit(s)}
                      className="rounded-md border border-rule bg-surface px-3 py-2 text-left text-sm hover:border-lapis"
                    >
                      {s}
                    </button>
                  ))}
                </div>
              ) : (
                <p className="mt-6 text-sm text-muted">
                  Start by adding files in the left panel — or load the sample set with{" "}
                  <code className="rounded bg-surface px-1 py-0.5 font-mono text-xs">make seed</code>.
                </p>
              )}
            </div>
          )}
          <div className="space-y-10">
            {messages.map((m) => (
              <MessageView key={m.id} message={m} target={props.target} onInspect={props.onInspect} />
            ))}
          </div>
          <div ref={endRef} />
        </div>
      </div>
      <form
        className="border-t border-rule bg-surface p-3"
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
      >
        <div className="mx-auto flex max-w-[46rem] gap-2">
          <label htmlFor="question" className="sr-only">
            Your question
          </label>
          <textarea
            id="question"
            rows={1}
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                submit();
              }
            }}
            placeholder={hasDocuments ? "Ask about your documents…" : "Add a document first"}
            disabled={!hasDocuments}
            className="min-h-[2.75rem] flex-1 resize-none rounded-lg border border-rule bg-paper px-3 py-2.5 text-[15px] placeholder:text-muted focus:border-lapis focus:outline-none disabled:opacity-60"
          />
          <button
            type="submit"
            disabled={!draft.trim() || busy || !hasDocuments}
            className="rounded-lg bg-lapis px-4 text-sm font-medium text-white disabled:opacity-40 dark:text-paper"
          >
            {busy ? "Answering…" : "Ask"}
          </button>
        </div>
      </form>
    </section>
  );
}

function Controls({ mode, onModeChange, topK, onTopKChange, llmMode, onLlmModeChange, config, scopeCount }: Props) {
  const select = "rounded-md border border-rule bg-surface px-2 py-1 text-xs text-ink";
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-rule px-5 py-2 text-xs text-muted">
      <label className="flex items-center gap-1.5">
        Retrieval
        <select className={select} value={mode} onChange={(e) => onModeChange(e.target.value as RetrievalMode)}>
          <option value="hybrid">Hybrid (BM25 + vectors, RRF)</option>
          <option value="sparse">Keyword only (BM25)</option>
          <option value="dense">Vectors only</option>
        </select>
      </label>
      <label className="flex items-center gap-1.5">
        Passages
        <select className={select} value={topK} onChange={(e) => onTopKChange(Number(e.target.value))}>
          {[3, 5, 8, 10].map((k) => (
            <option key={k} value={k}>
              {k}
            </option>
          ))}
        </select>
      </label>
      <label className="flex items-center gap-1.5">
        Answer
        <select className={select} value={llmMode} onChange={(e) => onLlmModeChange(e.target.value as LLMMode)}>
          <option value="auto">Automatic</option>
          <option value="openai">Language model</option>
          <option value="extractive">Extract sentences (offline)</option>
        </select>
      </label>
      <span className="ml-auto hidden lg:inline">
        {config ? `${config.effective_llm === "extractive" ? "Offline extractive answers" : config.llm_model}, ${config.embedder} embeddings` : ""}
        {scopeCount > 0 && `, ${scopeCount} documents selected`}
      </span>
    </div>
  );
}

function MessageView({
  message,
  target,
  onInspect,
}: {
  message: ChatMessage;
  target: InspectorTarget | null;
  onInspect: (t: InspectorTarget) => void;
}) {
  const r = message.response;
  const activeNumber = target?.kind === "citation" && target.messageId === message.id ? target.citation.number : null;
  return (
    <article>
      <h3 className="text-[15px] font-semibold">{message.question}</h3>
      {message.pending && (
        <p className="mt-3 animate-pulse font-serif text-muted" aria-live="polite">
          Searching passages and composing a cited answer…
        </p>
      )}
      {message.error && (
        <p role="alert" className="mt-3 text-sm text-bad">
          {message.error}
        </p>
      )}
      {r && (
        <div className="mt-3 space-y-4">
          {r.abstained ? (
            <p className="font-serif text-[1.075rem] leading-[1.7] text-muted">
              {r.answer} Try rephrasing, adding more passages, or widening the document selection.
            </p>
          ) : (
            <AnswerText
              text={r.answer}
              citations={r.citations}
              activeNumber={activeNumber}
              onCite={(citation) => onInspect({ kind: "citation", citation, messageId: message.id })}
            />
          )}
          <div className="flex flex-wrap items-start gap-x-5 gap-y-2 text-xs text-muted">
            <GroundingMeter grounding={r.grounding} />
            <span title={`Retrieval ${ms(r.latency.retrieval_ms)}, generation ${ms(r.latency.generation_ms)}`}>
              {ms(r.latency.total_ms)}
            </span>
            <span>{r.llm.provider === "extractive" ? "Extracted from sources" : r.llm.model}</span>
          </div>
          {r.llm.fallback_reason && <p className="text-xs text-warn">{r.llm.fallback_reason}</p>}
          {r.llm.invalid_citations.length > 0 && (
            <p className="text-xs text-warn">
              Removed citation{r.llm.invalid_citations.length > 1 ? "s" : ""} to non-existent sources:{" "}
              {r.llm.invalid_citations.join(", ")}
            </p>
          )}
          {r.citations.length > 0 && (
            <ol className="space-y-1 text-sm">
              {r.citations.map((c) => (
                <li key={c.number}>
                  <button
                    className="flex w-full gap-2 rounded px-1 py-0.5 text-left hover:bg-surface"
                    onClick={() => onInspect({ kind: "citation", citation: c, messageId: message.id })}
                  >
                    <span className="w-5 shrink-0 text-right font-semibold text-lapis">{c.number}</span>
                    <span className="min-w-0 truncate">
                      {c.document_title}
                      <span className="text-muted">
                        , {pages(c.page_start, c.page_end)}
                        {c.section_title && `, ${c.section_title}`}
                      </span>
                    </span>
                  </button>
                </li>
              ))}
            </ol>
          )}
          <RetrievedList response={r} messageId={message.id} onInspect={onInspect} />
        </div>
      )}
    </article>
  );
}

function RetrievedList({
  response,
  messageId,
  onInspect,
}: {
  response: QueryResponse;
  messageId: string;
  onInspect: (t: InspectorTarget) => void;
}) {
  const [open, setOpen] = useState(false);
  const [relevant, setRelevant] = useState<Set<number>>(new Set());
  const [saved, setSaved] = useState<"idle" | "saving" | "saved" | "error">("idle");

  const toggle = (id: number) => {
    const next = new Set(relevant);
    if (next.has(id)) next.delete(id);
    else next.add(id);
    setRelevant(next);
    setSaved("idle");
  };

  const save = async () => {
    setSaved("saving");
    try {
      await api.feedback(response.query_id, [...relevant]);
      setSaved("saved");
    } catch {
      setSaved("error");
    }
  };

  return (
    <div className="text-sm">
      <button className="text-xs font-medium text-lapis hover:underline" onClick={() => setOpen((o) => !o)} aria-expanded={open}>
        {open ? "Hide" : "Show"} all {response.retrieved.length} retrieved passages
      </button>
      {open && (
        <div className="mt-2 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="text-muted">
              <tr className="border-b border-rule">
                <th className="py-1 pr-2 font-medium">Rank</th>
                <th className="py-1 pr-2 font-medium">Passage</th>
                <th className="py-1 pr-2 text-right font-medium" title="Rank in the keyword (BM25) list">BM25</th>
                <th className="py-1 pr-2 text-right font-medium" title="Rank in the vector list">Vector</th>
                <th className="py-1 pr-2 text-right font-medium" title="Fused score, normalised to 0–1">Score</th>
                <th className="py-1 font-medium">Relevant</th>
              </tr>
            </thead>
            <tbody>
              {response.retrieved.map((h: SearchHit) => (
                <tr key={h.chunk_id} className="border-b border-rule/60 align-top">
                  <td className="py-1.5 pr-2 tabular-nums">{h.rank}</td>
                  <td className="py-1.5 pr-2">
                    <button className="text-left hover:text-lapis" onClick={() => onInspect({ kind: "hit", hit: h, messageId })}>
                      <span className="font-medium">{h.document_title}</span>
                      <span className="text-muted">, {pages(h.page_start, h.page_end)}</span>
                      <span className="mt-0.5 line-clamp-2 block text-muted">{h.text}</span>
                    </button>
                  </td>
                  <td className="py-1.5 pr-2 text-right tabular-nums">{h.sparse_rank ?? "—"}</td>
                  <td className="py-1.5 pr-2 text-right tabular-nums">{h.dense_rank ?? "—"}</td>
                  <td className="py-1.5 pr-2 text-right tabular-nums">{num(h.score, 2)}</td>
                  <td className="py-1.5">
                    <input
                      type="checkbox"
                      checked={relevant.has(h.chunk_id)}
                      onChange={() => toggle(h.chunk_id)}
                      aria-label={`Mark passage ${h.rank} as relevant`}
                      className="accent-[rgb(var(--lapis))]"
                    />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="mt-2 flex items-center gap-3 text-xs">
            <button onClick={save} disabled={saved === "saving"} className="rounded-md border border-rule px-2.5 py-1 hover:border-lapis">
              Save relevance judgements
            </button>
            {saved === "saved" && <span className="text-good">Saved — counted in Evaluation</span>}
            {saved === "error" && <span className="text-bad">Couldn't save. Try again.</span>}
          </div>
        </div>
      )}
    </div>
  );
}
