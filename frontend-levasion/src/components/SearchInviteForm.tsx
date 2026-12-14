import { useState, type FormEvent } from "react";
import { setConfiguredAuthToken } from "../lib/api";

type SearchInviteFormProps = {
  status: "required" | "invalid";
  onRetry: () => void;
};

export default function SearchInviteForm({ status, onRetry }: SearchInviteFormProps) {
  const [token, setToken] = useState("");
  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const normalized = setConfiguredAuthToken(token);
    if (!normalized) return;
    onRetry();
  };
  return (
    <section aria-labelledby="search-invite-heading" className="bg-zinc-900 border border-amber-700/60 text-amber-100 p-4 rounded-xl space-y-3">
      <h3 id="search-invite-heading" className="font-medium">Pilot invite required</h3>
      <p className="text-sm text-amber-200/80">
        {status === "invalid" ? "That invite was invalid or expired. Enter a replacement to retry this search." : "Enter your pilot invite to search."}
      </p>
      <form onSubmit={submit} className="flex flex-col sm:flex-row gap-2">
        <label htmlFor="search-invite-token" className="sr-only">Pilot invite</label>
        <input id="search-invite-token" type="password" autoComplete="off" value={token} onChange={(event) => setToken(event.target.value)} placeholder="Pilot invite" className="min-w-0 flex-1 bg-black border border-gray-700 rounded-lg px-3 py-2 text-white" />
        <button type="submit" disabled={!token.trim()} className="bg-amber-500 hover:bg-amber-400 disabled:opacity-50 text-black px-4 py-2 rounded-lg font-medium">Retry search</button>
      </form>
    </section>
  );
}
