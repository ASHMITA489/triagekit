import { useEffect, useState } from "react";

export function DraftEditor({
  draft,
  onChange,
}: {
  draft: string;
  onChange: (text: string) => void;
}) {
  const [text, setText] = useState(draft);
  const [copied, setCopied] = useState(false);
  useEffect(() => setText(draft), [draft]);

  const update = (value: string) => {
    setText(value);
    onChange(value);
  };
  const copy = async () => {
    await navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <div>
      <textarea
        className="h-64 w-full rounded-md border border-slate-300 bg-white p-3 font-sans text-sm leading-relaxed focus:border-slate-500 focus:outline-none"
        value={text}
        onChange={(e) => update(e.target.value)}
      />
      <div className="mt-1 flex items-center justify-between text-xs text-slate-500">
        <span>{text !== draft ? "Edited — your version is saved with feedback" : "AI draft"}</span>
        <div className="flex gap-3">
          {text !== draft && (
            <button className="underline" onClick={() => update(draft)}>
              Reset
            </button>
          )}
          <button className="underline" onClick={copy}>
            {copied ? "Copied" : "Copy"}
          </button>
        </div>
      </div>
    </div>
  );
}
