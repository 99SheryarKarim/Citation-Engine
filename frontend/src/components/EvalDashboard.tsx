import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import { ms, num, pct } from "../format";
import type { AppConfig, BenchmarkResults, MetricsSummary, QueryLog } from "../types";
import LatencyChart from "./LatencyChart";

const MODE_LABEL: Record<string, string> = {
  sparse: "Keyword (BM25)",
  dense: "Vectors",
  hybrid: "Hybrid (RRF)",
};

export default function EvalDashboard({ config }: { config: AppConfig | null }) {
  const [k, setK] = useState(5);
  const [metrics, setMetrics] = useState<MetricsSummary | null>(null);
  const [logs, setLogs] = useState<QueryLog[]>([]);
  const [bench, setBench] = useState<BenchmarkResults | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const [m, q] = await Promise.all([api.metrics(k), api.queries(100)]);
      setMetrics(m);
      setLogs(q);
      if (m.latest_eval) setBench(m.latest_eval);
      setError(null);
    } catch (e) {
      setError((e as Error).message);
    }
  }, [k]);

  useEffect(() => {
    load();
  }, [load]);

  const runBenchmark = async () => {
    setRunning(true);
    setError(null);
    try {
      const run = await api.runEval(k);
      setBench({ ...run.results, created_at: run.created_at });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setRunning(false);
    }
  };

  return (
    <main className="scroll-thin min-h-0 flex-1 overflow-y-auto">
      <div className="mx-auto max-w-6xl space-y-10 px-5 py-8">
        <div className="flex flex-wrap items-end gap-4">
          <div>
            <h2 className="font-serif text-2xl font-semibold">Evaluation</h2>
            <p className="mt-1 max-w-prose text-sm text-muted">
              Retrieval quality on the bundled benchmark, plus live latency, grounding and your own relevance judgements.
            </p>
          </div>
          <label className="ml-auto flex items-center gap-2 text-sm text-muted">
            Cut-off k
            <select
              value={k}
              onChange={(e) => setK(Number(e.target.value))}
              className="rounded-md border border-rule bg-surface px-2 py-1 text-ink"
            >
              {[1, 3, 5, 10].map((v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              ))}
            </select>
          </label>
          <button onClick={load} className="rounded-md border border-rule bg-surface px-3 py-1.5 text-sm hover:border-lapis">
            Refresh
          </button>
        </div>

        {error && (
          <p role="alert" className="text-sm text-bad">
            {error}
          </p>
        )}

        {/* --- Benchmark ------------------------------------------------------------------- */}
        <section aria-labelledby="bench-h">
          <div className="flex flex-wrap items-baseline gap-3">
            <h3 id="bench-h" className="text-base font-semibold">
              Benchmark retrieval
            </h3>
            <span className="text-sm text-muted">
              {bench
                ? `${bench.num_questions} labelled questions over ${bench.num_documents} documents (${bench.num_chunks} passages), ${bench.embedder}`
                : "Runs the bundled question set against an isolated index; your documents are untouched."}
            </span>
            <button
              onClick={runBenchmark}
              disabled={running}
              className="ml-auto rounded-md bg-lapis px-3 py-1.5 text-sm font-medium text-white disabled:opacity-50 dark:text-paper"
            >
              {running ? "Running benchmark…" : `Run benchmark at k = ${k}`}
            </button>
          </div>

          {bench ? (
            <>
              <div className="mt-4 overflow-x-auto rounded-lg border border-rule bg-surface">
                <table className="w-full min-w-[640px] text-sm">
                  <thead>
                    <tr className="border-b border-rule text-left text-xs text-muted">
                      <th className="px-4 py-2 font-medium">Retriever</th>
                      <th className="px-4 py-2 text-right font-medium">Hit rate@{bench.k}</th>
                      <th className="px-4 py-2 text-right font-medium">MRR</th>
                      <th className="px-4 py-2 text-right font-medium">Precision@{bench.k}</th>
                      <th className="px-4 py-2 text-right font-medium">Recall@{bench.k}</th>
                      <th className="px-4 py-2 text-right font-medium">nDCG@{bench.k}</th>
                      <th className="px-4 py-2 text-right font-medium">Median latency</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(bench.modes).map(([mode, m]) => {
                      const best = (key: keyof typeof m) =>
                        Math.max(...Object.values(bench.modes).map((x) => x[key] as number)) === m[key];
                      const cell = (key: "hit_rate" | "mrr" | "precision" | "recall" | "ndcg") => (
                        <td className={`px-4 py-2.5 text-right tabular-nums ${best(key) ? "font-semibold" : "text-muted"}`}>
                          {num(m[key])}
                        </td>
                      );
                      return (
                        <tr key={mode} className="border-b border-rule/60 last:border-0">
                          <td className="px-4 py-2.5 font-medium">{MODE_LABEL[mode] ?? mode}</td>
                          {cell("hit_rate")}
                          {cell("mrr")}
                          {cell("precision")}
                          {cell("recall")}
                          {cell("ndcg")}
                          <td className="px-4 py-2.5 text-right tabular-nums text-muted">{ms(m.latency_ms_p50)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <div className="mt-4 grid gap-4 sm:grid-cols-2">
                <div className="rounded-lg border border-rule bg-surface p-4 text-sm">
                  <p className="font-medium">Hit rate by question type</p>
                  <table className="mt-2 w-full text-xs">
                    <tbody>
                      {Object.entries(bench.by_type).map(([type, byMode]) => (
                        <tr key={type}>
                          <td className="py-1 pr-2 text-muted">{type === "paraphrase" ? "Paraphrased" : "Keyword-matching"}</td>
                          {Object.entries(byMode).map(([mode, v]) => (
                            <td key={mode} className="py-1 pr-2 text-right tabular-nums">
                              <span className="text-muted">{MODE_LABEL[mode]}</span> {num(v, 2)}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div className="rounded-lg border border-rule bg-surface p-4 text-sm">
                  <p className="font-medium">Offline extractive answers (hybrid context)</p>
                  <dl className="mt-2 grid grid-cols-3 gap-2 text-xs">
                    <Stat label="Answered" value={pct(bench.generation.answer_rate)} />
                    <Stat label="Citations on target" value={pct(bench.generation.citation_precision)} />
                    <Stat label="Mean grounding" value={pct(bench.generation.mean_grounding)} />
                  </dl>
                </div>
              </div>
            </>
          ) : (
            <p className="mt-4 rounded-lg border border-dashed border-rule p-6 text-sm text-muted">
              No benchmark results yet. Run the benchmark to compare keyword, vector and hybrid retrieval.
            </p>
          )}
        </section>

        {/* --- Live metrics ---------------------------------------------------------------- */}
        <section aria-labelledby="live-h">
          <h3 id="live-h" className="text-base font-semibold">
            Live usage
          </h3>
          {metrics && (
            <dl className="mt-4 grid grid-cols-2 gap-x-6 gap-y-5 sm:grid-cols-3 lg:grid-cols-6">
              <Stat big label="Questions asked" value={String(metrics.total_queries)} />
              <Stat big label="Median response" value={ms(metrics.total_latency_ms.p50)} />
              <Stat big label="95th percentile" value={ms(metrics.total_latency_ms.p95)} />
              <Stat big label="Mean grounding" value={pct(metrics.mean_grounding)} />
              <Stat big label="Unanswered" value={pct(metrics.abstention_rate)} />
              <Stat
                big
                label={`Your precision@${metrics.k}`}
                value={pct(metrics.online_precision_at_k)}
                note={metrics.judged_queries ? `${metrics.judged_queries} judged` : "Mark relevant passages under an answer"}
              />
            </dl>
          )}
          <div className="mt-6 rounded-lg border border-rule bg-surface p-4">
            <p className="mb-2 text-sm font-medium">Latency, last {metrics?.latency_series.length ?? 0} questions</p>
            <LatencyChart series={metrics?.latency_series ?? []} />
          </div>
        </section>

        {/* --- Query log ------------------------------------------------------------------- */}
        <section aria-labelledby="log-h">
          <h3 id="log-h" className="text-base font-semibold">
            Query log
          </h3>
          {logs.length === 0 ? (
            <p className="mt-3 text-sm text-muted">Questions you ask appear here with their timings and grounding.</p>
          ) : (
            <div className="mt-3 overflow-x-auto rounded-lg border border-rule bg-surface">
              <table className="w-full min-w-[760px] text-sm">
                <thead>
                  <tr className="border-b border-rule text-left text-xs text-muted">
                    <th className="px-4 py-2 font-medium">Question</th>
                    <th className="px-4 py-2 font-medium">Retriever</th>
                    <th className="px-4 py-2 font-medium">Answer</th>
                    <th className="px-4 py-2 text-right font-medium">Retrieval</th>
                    <th className="px-4 py-2 text-right font-medium">Total</th>
                    <th className="px-4 py-2 text-right font-medium">Grounding</th>
                    <th className="px-4 py-2 text-right font-medium">Precision@k</th>
                  </tr>
                </thead>
                <tbody>
                  {logs.map((q) => (
                    <tr key={q.id} className="border-b border-rule/60 last:border-0">
                      <td className="max-w-[22rem] truncate px-4 py-2" title={q.question}>
                        {q.question}
                      </td>
                      <td className="px-4 py-2 text-muted">{MODE_LABEL[q.mode] ?? q.mode}</td>
                      <td className="px-4 py-2 text-muted">
                        {q.abstained ? "Not found" : q.provider === "extractive" ? "Extractive" : "Language model"}
                      </td>
                      <td className="px-4 py-2 text-right tabular-nums">{ms(q.retrieval_ms)}</td>
                      <td className="px-4 py-2 text-right tabular-nums">{ms(q.total_ms)}</td>
                      <td className="px-4 py-2 text-right tabular-nums">{pct(q.grounding_score)}</td>
                      <td className="px-4 py-2 text-right tabular-nums">{q.precision_at_k === null ? "—" : num(q.precision_at_k, 2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        {config && (
          <p className="text-xs text-muted">
            Configuration: passages of up to {config.chunk_size} characters with {config.chunk_overlap} overlap, RRF k ={" "}
            {config.rrf_k}, embeddings {config.embedder}, answers {config.effective_llm === "extractive" ? "extracted offline" : `by ${config.llm_model}`}.
          </p>
        )}
      </div>
    </main>
  );
}

function Stat({ label, value, note, big }: { label: string; value: string; note?: string; big?: boolean }) {
  return (
    <div>
      <dt className="text-xs text-muted">{label}</dt>
      <dd className={`${big ? "font-serif text-2xl" : "text-base font-semibold"} tabular-nums`}>{value}</dd>
      {note && <dd className="mt-0.5 text-xs text-muted">{note}</dd>}
    </div>
  );
}
