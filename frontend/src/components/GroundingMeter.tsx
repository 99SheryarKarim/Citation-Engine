import { useState } from "react";
import { pct } from "../format";
import type { QueryResponse } from "../types";

const tone = (v: number) => (v >= 0.7 ? "bg-good" : v >= 0.4 ? "bg-warn" : "bg-bad");
const textTone = (v: number) => (v >= 0.7 ? "text-good" : v >= 0.4 ? "text-warn" : "text-bad");

export default function GroundingMeter({ grounding }: { grounding: QueryResponse["grounding"] }) {
  const [open, setOpen] = useState(false);
  if (grounding.score === null) return null;
  const score = grounding.score;
  return (
    <div className="text-xs">
      <button
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className="flex items-center gap-2 text-muted hover:text-ink"
        title="Share of each sentence's key terms found in the passages it cites"
      >
        <span>Grounding</span>
        <span className="relative h-1.5 w-20 overflow-hidden rounded-full bg-rule">
          <span className={`absolute inset-y-0 left-0 ${tone(score)}`} style={{ width: `${score * 100}%` }} />
        </span>
        <span className={`font-semibold ${textTone(score)}`}>{pct(score)}</span>
        <span>{pct(grounding.citation_coverage)} of sentences cited</span>
      </button>
      {open && (
        <ol className="mt-2 space-y-1.5 border-l-2 border-rule pl-3">
          {grounding.sentences.map((s, i) => (
            <li key={i} className="flex gap-2">
              <span className={`mt-0.5 shrink-0 font-semibold ${textTone(s.support)}`}>{pct(s.support)}</span>
              <span className="text-muted">
                {s.text}
                {s.citations.length === 0 && <em className="ml-1 text-bad">no citation</em>}
              </span>
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}
