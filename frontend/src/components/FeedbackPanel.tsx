import { useState } from "react";
import { type Feedback, type Prediction, type Priority, useFeedback } from "../api/client";

const PRIORITIES: Priority[] = ["urgent", "high", "medium", "low"];

export function FeedbackPanel({
  ticketId,
  prediction,
  categories,
  editedReply,
  latest,
}: {
  ticketId: number;
  prediction: Prediction;
  categories: string[];
  editedReply: string | null; // null = draft unchanged
  latest: Feedback | null | undefined;
}) {
  const [wrong, setWrong] = useState(false);
  const [category, setCategory] = useState(prediction.category ?? "");
  const [priority, setPriority] = useState<Priority | "">(prediction.priority ?? "");
  const mutation = useFeedback(ticketId);
  const hasDraft = !!prediction.draft_reply;

  const send = (isCorrect: boolean, replyUsed: boolean) =>
    mutation.mutate({
      is_correct: isCorrect,
      corrected_category: !isCorrect && category !== prediction.category ? category : null,
      corrected_priority:
        !isCorrect && priority && priority !== prediction.priority ? priority : null,
      edited_reply: editedReply,
      reply_used: replyUsed,
    });

  return (
    <div className="space-y-3 rounded-lg border border-slate-200 bg-white p-4">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-semibold">Agent feedback</h3>
        {latest && (
          <span className="text-xs text-emerald-700">
            Saved: {latest.is_correct ? "correct" : "corrected"}
            {latest.reply_used ? " · reply used" : ""}
          </span>
        )}
      </div>
      {!wrong ? (
        <div className="flex flex-wrap gap-2">
          <button
            className="rounded-md bg-emerald-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-emerald-700 disabled:opacity-50"
            disabled={mutation.isPending}
            onClick={() => send(true, hasDraft)}
          >
            {hasDraft ? "Correct · use reply" : "Correct"}
          </button>
          {hasDraft && (
            <button
              className="rounded-md border border-slate-300 px-3 py-1.5 text-sm hover:bg-slate-50 disabled:opacity-50"
              disabled={mutation.isPending}
              onClick={() => send(true, false)}
            >
              Correct · don't use reply
            </button>
          )}
          <button
            className="rounded-md border border-red-300 px-3 py-1.5 text-sm text-red-700 hover:bg-red-50"
            onClick={() => setWrong(true)}
          >
            Wrong…
          </button>
        </div>
      ) : (
        <div className="space-y-2">
          <div className="grid grid-cols-2 gap-2">
            <label className="text-xs text-slate-600">
              Correct category
              <select
                className="mt-1 block w-full rounded-md border border-slate-300 px-2 py-1.5 text-sm"
                value={category}
                onChange={(e) => setCategory(e.target.value)}
              >
                {categories.map((c) => (
                  <option key={c}>{c}</option>
                ))}
              </select>
            </label>
            <label className="text-xs text-slate-600">
              Correct priority
              <select
                className="mt-1 block w-full rounded-md border border-slate-300 px-2 py-1.5 text-sm"
                value={priority}
                onChange={(e) => setPriority(e.target.value as Priority)}
              >
                {PRIORITIES.map((p) => (
                  <option key={p}>{p}</option>
                ))}
              </select>
            </label>
          </div>
          <div className="flex gap-2">
            <button
              className="rounded-md bg-slate-800 px-3 py-1.5 text-sm font-medium text-white hover:bg-slate-900 disabled:opacity-50"
              disabled={mutation.isPending}
              onClick={() => send(false, hasDraft && editedReply !== null)}
            >
              Save correction
            </button>
            <button className="text-sm text-slate-500 underline" onClick={() => setWrong(false)}>
              Cancel
            </button>
          </div>
          <p className="text-xs text-slate-500">
            Corrections are reused as examples when similar tickets arrive.
          </p>
        </div>
      )}
      {mutation.isError && <p className="text-sm text-red-600">{mutation.error.message}</p>}
    </div>
  );
}
