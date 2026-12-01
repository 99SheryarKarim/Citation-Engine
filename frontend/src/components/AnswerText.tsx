import type { Citation } from "../types";

interface Props {
  text: string;
  citations: Citation[];
  activeNumber: number | null;
  onCite: (c: Citation) => void;
}

/** Renders an answer, turning [n] markers into clickable footnote badges. */
export default function AnswerText({ text, citations, activeNumber, onCite }: Props) {
  const byNumber = new Map(citations.map((c) => [c.number, c]));
  const parts = text.replace(/\s+(\[\d+\])/g, "$1").split(/(\[\d+\])/g);
  return (
    <p className="font-serif text-[1.075rem] leading-[1.7]">
      {parts.map((part, i) => {
        const m = part.match(/^\[(\d+)\]$/);
        const citation = m ? byNumber.get(Number(m[1])) : undefined;
        if (!citation) return <span key={i}>{part}</span>;
        const active = activeNumber === citation.number;
        return (
          <button
            key={i}
            onClick={() => onCite(citation)}
            title={`${citation.document_title}, page ${citation.page_start}`}
            aria-label={`Source ${citation.number}: ${citation.document_title}, page ${citation.page_start}`}
            className={`ml-0.5 mr-px inline-flex h-[1.35em] min-w-[1.35em] -translate-y-[0.35em] items-center justify-center rounded px-1 align-baseline font-sans text-[0.68rem] font-semibold leading-none ${
              active ? "bg-lapis text-white dark:text-paper" : "bg-lapis-soft text-lapis hover:bg-lapis hover:text-white"
            }`}
          >
            {citation.number}
          </button>
        );
      })}
    </p>
  );
}
