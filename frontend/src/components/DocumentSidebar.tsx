import { useRef, useState } from "react";
import { api } from "../api";
import { bytes, fileKind } from "../format";
import type { DocumentInfo } from "../types";

interface UploadStatus {
  name: string;
  state: "uploading" | "done" | "error";
  message?: string;
}

interface Props {
  documents: DocumentInfo[];
  scope: Set<number>;
  onScopeChange: (s: Set<number>) => void;
  onChanged: () => Promise<void> | void;
  maxUploadMb: number;
}

const ACCEPT = ".pdf,.md,.markdown,.txt";

export default function DocumentSidebar({ documents, scope, onScopeChange, onChanged, maxUploadMb }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [uploads, setUploads] = useState<UploadStatus[]>([]);
  const [confirmDelete, setConfirmDelete] = useState<number | null>(null);

  const upload = async (files: FileList | File[]) => {
    const list = Array.from(files);
    if (!list.length) return;
    setUploads((u) => [...list.map((f) => ({ name: f.name, state: "uploading" as const })), ...u].slice(0, 8));
    for (const file of list) {
      try {
        await api.uploadDocument(file);
        setUploads((u) => u.map((s) => (s.name === file.name && s.state === "uploading" ? { ...s, state: "done" } : s)));
      } catch (e) {
        setUploads((u) =>
          u.map((s) =>
            s.name === file.name && s.state === "uploading" ? { ...s, state: "error", message: (e as Error).message } : s,
          ),
        );
      }
      await onChanged();
    }
  };

  const toggle = (id: number) => {
    const next = new Set(scope);
    if (next.has(id)) next.delete(id);
    else next.add(id);
    onScopeChange(next);
  };

  const remove = async (id: number) => {
    await api.deleteDocument(id);
    setConfirmDelete(null);
    await onChanged();
  };

  return (
    <aside className="flex min-h-0 flex-col border-b border-rule bg-surface md:border-b-0 md:border-r">
      <div className="p-4">
        <h2 className="text-sm font-semibold">Documents</h2>
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            upload(e.dataTransfer.files);
          }}
          className={`mt-3 rounded-lg border border-dashed p-4 text-center transition-colors ${
            dragging ? "border-lapis bg-lapis-soft" : "border-rule"
          }`}
        >
          <p className="text-sm text-muted">Drop PDF, Markdown or text files here</p>
          <button
            onClick={() => inputRef.current?.click()}
            className="mt-2 rounded-md bg-lapis px-3 py-1.5 text-sm font-medium text-white hover:opacity-90 dark:text-paper"
          >
            Add documents
          </button>
          <p className="mt-2 text-xs text-muted">Up to {maxUploadMb} MB each</p>
          <input
            ref={inputRef}
            type="file"
            accept={ACCEPT}
            multiple
            className="sr-only"
            aria-label="Choose files to add"
            onChange={(e) => {
              if (e.target.files) upload(e.target.files);
              e.target.value = "";
            }}
          />
        </div>

        {uploads.length > 0 && (
          <ul className="mt-3 space-y-1 text-xs" aria-live="polite">
            {uploads.map((u, i) => (
              <li key={`${u.name}-${i}`} className="flex gap-2">
                <span
                  className={`mt-1 h-1.5 w-1.5 shrink-0 rounded-full ${
                    u.state === "done" ? "bg-good" : u.state === "error" ? "bg-bad" : "animate-pulse bg-lapis"
                  }`}
                />
                <span className="min-w-0">
                  <span className="block truncate">{u.name}</span>
                  {u.state === "uploading" && <span className="text-muted">Indexing…</span>}
                  {u.state === "done" && <span className="text-muted">Added</span>}
                  {u.state === "error" && <span className="text-bad">{u.message}</span>}
                </span>
              </li>
            ))}
          </ul>
        )}
      </div>

      <div className="flex items-center justify-between border-t border-rule px-4 py-2 text-xs text-muted">
        <span>
          {scope.size ? `Searching ${scope.size} of ${documents.length}` : `Searching all ${documents.length}`}
        </span>
        {scope.size > 0 && (
          <button className="font-medium text-lapis hover:underline" onClick={() => onScopeChange(new Set())}>
            Search all
          </button>
        )}
      </div>

      <ul className="scroll-thin max-h-36 min-h-0 flex-1 overflow-y-auto px-2 pb-4 md:max-h-none">
        {documents.length === 0 && (
          <li className="px-2 py-6 text-sm text-muted">
            No documents yet. Add a few files, then ask a question about them.
          </li>
        )}
        {documents.map((d) => {
          const inScope = scope.has(d.id);
          return (
            <li key={d.id} className="group rounded-md px-2 py-2 hover:bg-paper">
              <div className="flex items-start gap-2">
                <input
                  type="checkbox"
                  checked={inScope}
                  onChange={() => toggle(d.id)}
                  className="mt-1 accent-[rgb(var(--lapis))]"
                  aria-label={`Limit search to ${d.title}`}
                />
                <div className="min-w-0 flex-1">
                  <p className="truncate text-sm font-medium" title={d.title}>
                    {d.title}
                  </p>
                  <p className="truncate text-xs text-muted" title={d.filename}>
                    {fileKind(d.mime_type, d.filename)}, {d.num_pages} {d.num_pages === 1 ? "page" : "pages"},{" "}
                    {d.num_chunks} passages, {bytes(d.size_bytes)}
                  </p>
                  {confirmDelete === d.id ? (
                    <div className="mt-1 flex gap-3 text-xs">
                      <button className="font-medium text-bad hover:underline" onClick={() => remove(d.id)}>
                        Remove from index
                      </button>
                      <button className="text-muted hover:underline" onClick={() => setConfirmDelete(null)}>
                        Keep
                      </button>
                    </div>
                  ) : (
                    <button
                      className="mt-1 text-xs text-muted hover:text-bad focus:opacity-100 group-hover:opacity-100 md:opacity-0"
                      onClick={() => setConfirmDelete(d.id)}
                    >
                      Remove
                    </button>
                  )}
                </div>
              </div>
            </li>
          );
        })}
      </ul>
    </aside>
  );
}
