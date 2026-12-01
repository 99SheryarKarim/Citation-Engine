import { ms } from "../format";

interface Point {
  id: number;
  retrieval_ms: number;
  generation_ms: number;
  total_ms: number;
}

/** Stacked bars of retrieval + generation latency for recent queries (oldest left). */
export default function LatencyChart({ series }: { series: Point[] }) {
  if (series.length === 0) {
    return <p className="py-8 text-sm text-muted">Ask a few questions to see latency here.</p>;
  }
  const W = 640;
  const H = 160;
  const pad = { l: 44, r: 8, t: 8, b: 20 };
  const max = Math.max(...series.map((p) => p.retrieval_ms + p.generation_ms), 1);
  const nice = Math.pow(10, Math.ceil(Math.log10(max)));
  const top = [0.1, 0.2, 0.25, 0.5, 1].map((f) => f * nice).find((v) => v >= max) ?? nice;
  const bw = (W - pad.l - pad.r) / series.length;
  const y = (v: number) => pad.t + (H - pad.t - pad.b) * (1 - v / top);
  const ticks = [0, top / 2, top];
  return (
    <div className="overflow-x-auto">
      <svg viewBox={`0 0 ${W} ${H}`} className="h-44 w-full min-w-[420px]" role="img" aria-label="Latency per query">
        {ticks.map((t) => (
          <g key={t}>
            <line x1={pad.l} x2={W - pad.r} y1={y(t)} y2={y(t)} className="stroke-rule" strokeWidth={1} />
            <text x={pad.l - 6} y={y(t) + 3} textAnchor="end" className="fill-muted text-[10px]">
              {ms(t)}
            </text>
          </g>
        ))}
        {series.map((p, i) => {
          const x = pad.l + i * bw + bw * 0.15;
          const w = Math.max(bw * 0.7, 1);
          return (
            <g key={p.id}>
              <title>{`Query ${p.id}: retrieval ${ms(p.retrieval_ms)}, generation ${ms(p.generation_ms)}`}</title>
              <rect x={x} width={w} y={y(p.retrieval_ms)} height={y(0) - y(p.retrieval_ms)} className="fill-lapis" />
              <rect
                x={x}
                width={w}
                y={y(p.retrieval_ms + p.generation_ms)}
                height={y(p.retrieval_ms) - y(p.retrieval_ms + p.generation_ms)}
                className="fill-lapis/35"
              />
            </g>
          );
        })}
      </svg>
      <div className="mt-1 flex gap-4 text-xs text-muted">
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-sm bg-lapis" /> Retrieval
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-sm bg-lapis/35" /> Answer generation
        </span>
      </div>
    </div>
  );
}
