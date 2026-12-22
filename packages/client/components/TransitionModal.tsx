"use client";

import { useEffect, useState } from "react";
import { addTransitionEntry, setTransitionStatus } from "@/lib/api";
import { Transition, TransitionStatus } from "@/lib/types";

const STATUSES: { value: TransitionStatus; label: string; active: string }[] = [
  { value: "planned", label: "Planned", active: "border-amber-500 bg-amber-950/40 text-amber-300" },
  { value: "in_progress", label: "In progress", active: "border-sky-500 bg-sky-950/40 text-sky-300" },
  { value: "done", label: "Done", active: "border-emerald-500 bg-emerald-950/40 text-emerald-300" },
];

function formatEntryTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
}

/**
 * Status and running log for the transition from one song to the next.
 * Nothing is written for a pair with no record until a status is chosen or an
 * entry is added.
 */
export function TransitionModal({
  fromSongId,
  toSongId,
  fromTitle,
  toTitle,
  transition,
  onSaved,
  onClose,
}: {
  fromSongId: string;
  toSongId: string;
  fromTitle: string;
  toTitle: string;
  transition: Transition | null;
  onSaved: (updated: Transition) => void;
  onClose: () => void;
}) {
  const [text, setText] = useState("");
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const entries = transition ? [...transition.entries].reverse() : [];

  const handleStatus = async (status: TransitionStatus) => {
    if (transition?.status === status) return;
    setPending(true);
    setError(null);
    try {
      onSaved(await setTransitionStatus(fromSongId, toSongId, status));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Status update failed");
    } finally {
      setPending(false);
    }
  };

  const handleAdd = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!text.trim()) return;
    setPending(true);
    setError(null);
    try {
      onSaved(await addTransitionEntry(fromSongId, toSongId, text.trim()));
      setText("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Adding entry failed");
    } finally {
      setPending(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-label={`Transition ${fromTitle} to ${toTitle}`}
        className="relative bg-zinc-900 border border-zinc-700 rounded-xl w-full max-w-lg mx-4 flex flex-col max-h-[85vh] shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between gap-3 px-5 py-3.5 border-b border-zinc-800 flex-shrink-0">
          <span className="text-sm font-semibold text-white font-sans min-w-0 truncate">
            {fromTitle} <span className="text-zinc-500">→</span> {toTitle}
          </span>
          <button
            onClick={onClose}
            className="text-zinc-500 hover:text-zinc-200 text-lg leading-none transition-colors"
            aria-label="Close"
          >
            ×
          </button>
        </div>

        <div className="px-5 py-3 border-b border-zinc-800/60 flex-shrink-0 flex items-center gap-2">
          <span className="text-[11px] font-sans text-zinc-500 mr-1">Status</span>
          {STATUSES.map((s) => {
            const selected = transition?.status === s.value;
            return (
              <button
                key={s.value}
                type="button"
                disabled={pending}
                aria-pressed={selected}
                onClick={() => handleStatus(s.value)}
                className={`px-2.5 py-1 rounded border text-xs font-sans transition-colors disabled:opacity-50 ${
                  selected ? s.active : "border-zinc-700 text-zinc-400 hover:border-zinc-500 hover:text-zinc-200"
                }`}
              >
                {s.label}
              </button>
            );
          })}
          {!transition && <span className="text-[11px] font-sans text-zinc-600 italic ml-auto">no plan yet</span>}
        </div>

        <div className="flex-1 overflow-y-auto px-5 py-3 flex flex-col gap-3">
          {entries.length === 0 ? (
            <p className="text-[11px] font-sans text-zinc-600 italic">No entries yet.</p>
          ) : (
            entries.map((entry, idx) => (
              <div key={`${entry.created_at}-${idx}`} className="flex gap-3 text-xs font-sans">
                <span className="text-zinc-500 shrink-0 w-24">{formatEntryTime(entry.created_at)}</span>
                <p className="text-zinc-200 whitespace-pre-wrap break-words min-w-0">{entry.text}</p>
              </div>
            ))
          )}
        </div>

        <form onSubmit={handleAdd} className="px-5 py-3 border-t border-zinc-800 flex-shrink-0 flex flex-col gap-2">
          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) handleAdd(e);
            }}
            rows={3}
            placeholder="Idea, attempt, decision…"
            className="w-full bg-zinc-950 border border-zinc-700 rounded px-2 py-1.5 text-xs font-sans text-zinc-200 placeholder-zinc-600 focus:outline-none focus:border-zinc-500 resize-y"
          />
          <div className="flex items-center gap-3">
            {error && <span className="text-xs font-sans text-red-400 min-w-0 truncate">{error}</span>}
            <button
              type="submit"
              disabled={pending || !text.trim()}
              className="ml-auto px-3 py-1 rounded border border-blue-700 bg-blue-950/40 text-xs font-sans text-blue-300 hover:bg-blue-950/70 disabled:opacity-50 disabled:cursor-not-allowed"
            >
              Add entry
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
