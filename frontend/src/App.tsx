import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import ChatPanel, { type ChatMessage } from "./components/ChatPanel";
import DocumentSidebar from "./components/DocumentSidebar";
import EvalDashboard from "./components/EvalDashboard";
import SourceInspector, { type InspectorTarget } from "./components/SourceInspector";
import type { AppConfig, DocumentInfo, LLMMode, RetrievalMode } from "./types";

type Tab = "ask" | "eval";

export default function App() {
  const [tab, setTab] = useState<Tab>("ask");
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [scope, setScope] = useState<Set<number>>(new Set());
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [target, setTarget] = useState<InspectorTarget | null>(null);
  const [mode, setMode] = useState<RetrievalMode>("hybrid");
  const [topK, setTopK] = useState(5);
  const [llmMode, setLlmMode] = useState<LLMMode>("auto");
  const [loadError, setLoadError] = useState<string | null>(null);

  const refreshDocuments = useCallback(async () => {
    try {
      const docs = await api.listDocuments();
      setDocuments(docs);
      setScope((prev) => new Set([...prev].filter((id) => docs.some((d) => d.id === id))));
      setLoadError(null);
    } catch (e) {
      setLoadError((e as Error).message);
    }
  }, []);

  useEffect(() => {
    refreshDocuments();
    api.config().then(setConfig).catch(() => undefined);
  }, [refreshDocuments]);

  const ask = async (question: string) => {
    const id = crypto.randomUUID();
    setMessages((m) => [...m, { id, question, pending: true }]);
    try {
      const response = await api.query({
        question,
        top_k: topK,
        mode,
        document_ids: scope.size ? [...scope] : undefined,
        llm_mode: llmMode,
      });
      setMessages((m) => m.map((msg) => (msg.id === id ? { ...msg, pending: false, response } : msg)));
      if (response.citations.length) setTarget({ kind: "citation", citation: response.citations[0], messageId: id });
    } catch (e) {
      setMessages((m) => m.map((msg) => (msg.id === id ? { ...msg, pending: false, error: (e as Error).message } : msg)));
    }
  };

  return (
    <div className="flex h-full flex-col">
      <header className="flex items-center gap-6 border-b border-rule bg-surface px-5 py-3">
        <div className="flex items-baseline gap-3">
          <h1 className="font-serif text-xl font-semibold tracking-tight">Citation Engine</h1>
          <span className="hidden text-sm text-muted md:inline">Answers you can trace back to the page</span>
        </div>
        <nav className="ml-auto flex gap-1 rounded-lg bg-paper p-1" aria-label="Views">
          {(
            [
              ["ask", "Ask"],
              ["eval", "Evaluation"],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              onClick={() => setTab(key)}
              aria-current={tab === key ? "page" : undefined}
              className={`rounded-md px-4 py-1.5 text-sm font-medium ${
                tab === key ? "bg-surface text-ink shadow-sm ring-1 ring-rule" : "text-muted hover:text-ink"
              }`}
            >
              {label}
            </button>
          ))}
        </nav>
      </header>

      {loadError && (
        <div role="alert" className="border-b border-bad/30 bg-bad/10 px-5 py-2 text-sm text-bad">
          {loadError}
        </div>
      )}

      {tab === "ask" ? (
        <main className="grid min-h-0 flex-1 grid-cols-1 md:grid-cols-[280px_minmax(0,1fr)] xl:grid-cols-[280px_minmax(0,1fr)_440px]">
          <DocumentSidebar
            documents={documents}
            scope={scope}
            onScopeChange={setScope}
            onChanged={refreshDocuments}
            maxUploadMb={config?.max_upload_mb ?? 25}
          />
          <ChatPanel
            messages={messages}
            onAsk={ask}
            hasDocuments={documents.length > 0}
            scopeCount={scope.size}
            mode={mode}
            onModeChange={setMode}
            topK={topK}
            onTopKChange={setTopK}
            llmMode={llmMode}
            onLlmModeChange={setLlmMode}
            config={config}
            target={target}
            onInspect={setTarget}
          />
          <SourceInspector target={target} onClose={() => setTarget(null)} />
        </main>
      ) : (
        <EvalDashboard config={config} />
      )}
    </div>
  );
}
