import { useEffect, useMemo, useRef, useState } from "react";
import { API_BASE, ApiError, BOOKING_AUTH_TOKEN_CHANGED_EVENT, clearConfiguredAuthToken, getConfiguredAuthToken, hasConfiguredAuthToken, pilotAllowanceMessage, postJson, setConfiguredAuthToken } from "../lib/api";
import { recordPilotEvent } from "../lib/pilotAnalytics";
import type { BookingResolveHandoffResponse, Flight, TripPlan } from "../lib/types";

type Props = { plan: TripPlan; query: string };
type RouteContext = { origin: string; destination: string; depart_date: string; return_date?: string };
type RowState = { loading: boolean; message: string; url?: string; provider?: string };
type PropsSnapshot = { plan: TripPlan; query: string };

function record(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" ? value as Record<string, unknown> : {};
}

function unsafeHostname(hostname: string): boolean {
  const host = hostname.toLowerCase().replace(/^\[|\]$/g, "");
  if (!host) return true;
  if (!host.includes(":")) {
    if (host === "localhost" || host.endsWith(".localhost")) return true;
    if (/^(?:127\.|0\.|10\.|192\.168\.)/.test(host)) return true;
    return /^172\.(?:1[6-9]|2\d|3[01])\./.test(host) || host.startsWith("169.254.");
  }

  // URL.hostname preserves brackets for IPv6. Expand enough of the address to
  // recognize loopback, ULA, link-local, and IPv4-mapped private addresses.
  const halves = host.split("::");
  if (halves.length > 2) return true;
  const left = halves[0] ? halves[0].split(":").filter(Boolean) : [];
  const right = halves.length === 2 && halves[1] ? halves[1].split(":").filter(Boolean) : [];
  const parse = (part: string) => /^[0-9a-f]{1,4}$/.test(part) ? parseInt(part, 16) : null;
  const values = [...left, ...(halves.length === 2 ? Array(8 - left.length - right.length).fill("0") : []), ...right].map(parse);
  if (values.length !== 8 || values.some((value) => value === null)) return true;
  const words = values as number[];
  if (words.every((word) => word === 0) || (words.slice(0, 7).every((word) => word === 0) && words[7] === 1)) return true;
  if ((words[0] & 0xfe00) === 0xfc00 || (words[0] & 0xffc0) === 0xfe80) return true;
  if (words.slice(0, 5).every((word) => word === 0) && words[5] === 0xffff) {
    const mapped = `${words[6] >> 8}.${words[6] & 0xff}.${words[7] >> 8}.${words[7] & 0xff}`;
    return /^(?:127\.|0\.|10\.|192\.168\.)/.test(mapped)
      || /^172\.(?:1[6-9]|2\d|3[01])\./.test(mapped)
      || mapped.startsWith("169.254.");
  }
  return false;
}

function safeProviderUrl(value: unknown): string | null {
  if (typeof value !== "string" || !value.trim()) return null;
  const raw = value.trim();
  try {
    if (raw.startsWith("/booking/") && !raw.startsWith("//")) {
      const apiOrigin = new URL(API_BASE).origin;
      const resolved = new URL(raw, API_BASE);
      return resolved.origin === apiOrigin && resolved.pathname.startsWith("/booking/") ? resolved.toString() : null;
    }
    if (!/^https:\/\//i.test(raw)) return null;
    const resolved = new URL(raw);
    const hostname = resolved.hostname.toLowerCase();
    if (resolved.username || resolved.password || unsafeHostname(hostname)) return null;
    return resolved.toString();
  } catch {
    return null;
  }
}

function routeContext(plan: TripPlan, query: string, flight: Flight): RouteContext {
  const debug = record(plan.debug_info);
  const intent = record(debug.intent);
  const labels = record(debug.route_labels);
  const originValue = String(intent.origin_iata || labels.origin_iata || "").trim().toUpperCase();
  const destinationValue = String(intent.destination_iata || labels.destination_iata || "").trim().toUpperCase();
  const routeMatch = query.match(/\b([A-Z]{3})\s*(?:to|[-→])\s*([A-Z]{3})\b/);
  const dateMatch = query.match(/\b(20\d{2}-\d{2}-\d{2})\b/);
  const origin = /^[A-Z]{3}$/.test(originValue) ? originValue : routeMatch?.[1] || "";
  const destination = /^[A-Z]{3}$/.test(destinationValue) ? destinationValue : routeMatch?.[2] || "";
  const departDate = String(flight.date || intent.date || (plan as TripPlan & { search_date?: string }).search_date || dateMatch?.[1] || "").trim();
  const context: RouteContext = { origin, destination, depart_date: departDate };
  const returnDate = typeof intent.return_date === "string" ? intent.return_date.trim() : "";
  if (returnDate) context.return_date = returnDate;
  return context;
}

function flightKey(flight: Flight): string {
  return [flight.flight_no, flight.airline, flight.departure_time, flight.arrival_time, flight.price_inr, flight.date || "", flight.itinerary_type || "", flight.booking_token || ""].join("|");
}

function priceText(flight: Flight): string {
  if (flight.price_unavailable || flight.price_inr === "" || flight.price_inr == null) return "Fare unavailable";
  const amount = Number(flight.price_inr);
  return Number.isFinite(amount) ? `₹${amount.toLocaleString("en-IN")}` : String(flight.price_inr);
}

function readyProvider(flight: Flight): { url: string; provider: string } | null {
  const metadata = record(flight.booking_handoff);
  if (String(metadata.status || "").toLowerCase() !== "booking_ready") return null;
  const url = safeProviderUrl(flight.handoff_url || metadata.url);
  return url ? { url, provider: typeof metadata.provider === "string" ? metadata.provider : "" } : null;
}

function isAuthError(message: string): boolean {
  return /\b401\b|unauthori[sz]ed|authentication required|invalid (?:authentication )?token|bearer token/i.test(message);
}

export default function FlightResults({ plan, query }: Props) {
  const flights = useMemo(() => {
    const debug = record(plan.debug_info);
    const candidates = [...(plan.all_flights || []), ...(plan.top_flights || []), ...(Array.isArray(debug.all_flights) ? debug.all_flights as Flight[] : []), ...(Array.isArray(debug.top_flights) ? debug.top_flights as Flight[] : []), ...(plan.best_flight ? [plan.best_flight] : [])];
    const seen = new Set<string>();
    return candidates.filter((flight) => {
      const key = flightKey(flight);
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });
  }, [plan]);
  const [rowStates, setRowStates] = useState<Record<string, RowState>>({});
  const [clearedProviderKeys, setClearedProviderKeys] = useState<Set<string>>(() => new Set());
  const [inviteDraft, setInviteDraft] = useState("");
  const [authPromptKey, setAuthPromptKey] = useState<string | null>(null);
  const inviteInputRef = useRef<HTMLInputElement | null>(null);
  const sequence = useRef(0);
  const controller = useRef<AbortController | null>(null);
  const latestProps = useRef<PropsSnapshot>({ plan, query });
  const recordedPlanRef = useRef<TripPlan | null>(null);

  useEffect(() => {
    if (flights.length > 0 && recordedPlanRef.current !== plan) {
      recordedPlanRef.current = plan;
      recordPilotEvent("useful_result");
    }
  }, [flights.length, plan]);

  useEffect(() => {
    latestProps.current = { plan, query };
  }, [plan, query]);

  useEffect(() => {
    if (authPromptKey) inviteInputRef.current?.focus();
  }, [authPromptKey]);

  useEffect(() => () => {
    sequence.current += 1;
    controller.current?.abort();
  }, []);

  useEffect(() => {
    const handleInviteChange = () => {
      if (getConfiguredAuthToken()) return;
      setInviteDraft("");
      setAuthPromptKey(null);
      sequence.current += 1;
      controller.current?.abort();
      controller.current = null;
      setRowStates({});
      setClearedProviderKeys(new Set(flights.map(flightKey)));
    };
    window.addEventListener(BOOKING_AUTH_TOKEN_CHANGED_EVENT, handleInviteChange);
    return () => window.removeEventListener(BOOKING_AUTH_TOKEN_CHANGED_EVENT, handleInviteChange);
  }, [flights]);

  async function resolveProvider(flight: Flight) {
    const key = flightKey(flight);
    if ((!clearedProviderKeys.has(key) && readyProvider(flight)) || rowStates[key]?.url || rowStates[key]?.loading) return;
    const requestId = ++sequence.current;
    controller.current?.abort();
    const activeController = new AbortController();
    controller.current = activeController;
    const submittedProps = { plan, query };
    const context = routeContext(plan, query, flight);
    setRowStates((current) => ({ ...current, [key]: { loading: true, message: "Checking provider availability for this flight…" } }));

    if (!context.origin || !context.destination || !context.depart_date) {
      setRowStates((current) => ({ ...current, [key]: { loading: false, message: "Provider lookup needs a specific origin, destination, and departure date. This result does not include enough context." } }));
      return;
    }
    if (plan.multicity) {
      setRowStates((current) => ({ ...current, [key]: { loading: false, message: "Provider lookup is unavailable for this combined itinerary because a leg-specific route is not available." } }));
      return;
    }

    try {
      const data = await postJson<BookingResolveHandoffResponse>("/booking/handoff/resolve", {
        flight,
        origin: context.origin,
        destination: context.destination,
        depart_date: context.depart_date,
        return_date: context.return_date,
        passengers: 1,
      }, { signal: activeController.signal });
      if (requestId !== sequence.current || activeController.signal.aborted || latestProps.current.plan !== submittedProps.plan || latestProps.current.query !== submittedProps.query) return;
      const metadata = record(data.booking_handoff);
      const declaredStatus = typeof metadata.status === "string" ? metadata.status.toLowerCase() : "";
      const url = data.success && (!declaredStatus || declaredStatus === "booking_ready") ? safeProviderUrl(data.handoff_url) : null;
      if (!url) {
        setRowStates((current) => ({ ...current, [key]: { loading: false, message: data.message || "No safe provider handoff is currently available for this flight." } }));
        return;
      }
      setRowStates((current) => ({ ...current, [key]: { loading: false, message: data.message || "Provider link is available. Fare and availability may change on the provider’s site.", url, provider: typeof metadata.provider === "string" ? metadata.provider : "" } }));
    } catch (error) {
      if (requestId !== sequence.current || activeController.signal.aborted || latestProps.current.plan !== submittedProps.plan || latestProps.current.query !== submittedProps.query) return;
      const errorMessage = error instanceof Error ? error.message : "Provider lookup is unavailable right now.";
      const allowanceMessage = pilotAllowanceMessage(error instanceof ApiError ? error.data : error, error instanceof ApiError ? error.retryAfterSeconds : undefined);
      if (allowanceMessage) {
        setRowStates((current) => ({ ...current, [key]: { loading: false, message: allowanceMessage } }));
      } else if (isAuthError(errorMessage)) {
        setAuthPromptKey(key);
        setRowStates((current) => ({ ...current, [key]: { loading: false, message: "This flight needs your individual pilot invite token. Enter it below and retry." } }));
      } else {
        setRowStates((current) => ({ ...current, [key]: { loading: false, message: `Provider lookup failed: ${errorMessage}` } }));
      }
    }
  }

  function saveInvite(flight: Flight) {
    const token = inviteDraft.trim();
    if (!token) return;
    setConfiguredAuthToken(token);
    setInviteDraft("");
    setAuthPromptKey(null);
    void resolveProvider(flight);
  }

  function clearInvite() {
    clearConfiguredAuthToken();
    setInviteDraft("");
    setAuthPromptKey(null);
    sequence.current += 1;
    controller.current?.abort();
    controller.current = null;
    setRowStates({});
    setClearedProviderKeys(new Set(flights.map(flightKey)));
  }

  if (!flights.length) {
    return <section className="mx-auto max-w-5xl px-6 py-10"><h2 className="text-2xl text-amber-200">Flight options</h2><p className="mt-3 text-zinc-400">No flight results are available for this search.</p></section>;
  }

  return (
    <section className="mx-auto max-w-5xl px-6 py-10" aria-labelledby="flight-results-title">
      <div className="mb-6"><p className="text-xs uppercase tracking-[0.25em] text-amber-400">Your itinerary</p><h2 id="flight-results-title" className="mt-2 text-3xl font-light">Flight options</h2><p className="mt-2 text-sm text-zinc-400">Review the returned flight details. Any fare shown is from search results and can change.</p></div>
      {hasConfiguredAuthToken() && (
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-zinc-800 bg-zinc-900/60 px-4 py-3">
          <p className="text-sm text-zinc-300">Pilot invite is active for this browser.</p>
          <button data-testid="clear-invite" type="button" onClick={clearInvite} className="rounded-full border border-zinc-600 px-4 py-2 text-sm text-zinc-200 hover:bg-zinc-800">Clear invite</button>
        </div>
      )}
      <div className="space-y-4">
        {flights.map((flight, index) => {
          const key = flightKey(flight);
          const savedState = rowStates[key];
          const existingProvider = clearedProviderKeys.has(key) ? null : readyProvider(flight);
          const provider = existingProvider || (savedState?.url ? { url: savedState.url, provider: savedState.provider || "" } : null);
          const message = savedState?.message || (existingProvider ? "Provider link is available. Fare and availability may change on the provider’s site." : "");
          const hasStopCount = flight.stops !== undefined && flight.stops !== null && String(flight.stops).trim() !== "";
          const stopText = hasStopCount ? Number(flight.stops) === 0 ? "Nonstop" : `${flight.stops} stop(s)` : "";
          const details = [flight.duration_min > 0 ? `${flight.duration_min} min` : "", stopText, flight.date || ""].filter(Boolean);
          return (
            <article data-testid="flight-result" key={key} aria-busy={savedState?.loading || undefined} className="rounded-2xl border border-zinc-800 bg-zinc-900/80 p-5 shadow-lg shadow-black/20">
              <div className="flex flex-wrap items-start justify-between gap-4">
                <div><p className="text-xs uppercase tracking-widest text-amber-400">Option {index + 1}</p><h3 className="mt-1 text-xl font-medium">{flight.airline} <span className="text-zinc-400">{flight.flight_no}</span></h3><p className="mt-2 text-zinc-200">{flight.departure_time} <span className="px-2 text-zinc-500">→</span> {flight.arrival_time}</p>{details.length > 0 && <p className="mt-1 text-sm text-zinc-400">{details.join(" · ")}</p>}</div>
                <div className="text-right"><p className="text-xl text-amber-200">{priceText(flight)}</p><p className="mt-1 text-xs text-zinc-500">Returned fare</p></div>
              </div>
              {(flight.baggage || flight.layover_info) && <div className="mt-4 flex flex-wrap items-center gap-x-5 gap-y-2 border-t border-zinc-800 pt-4 text-sm text-zinc-400">{flight.baggage && <span>Baggage: {flight.baggage}</span>}{flight.layover_info && <span>{flight.layover_info}</span>}</div>}
              <div className="mt-5 flex flex-wrap items-center gap-3">
                {!provider && <button data-testid="resolve-provider" type="button" disabled={savedState?.loading} onClick={() => void resolveProvider(flight)} className="rounded-full bg-amber-400 px-5 py-2.5 text-sm font-semibold text-black transition hover:bg-amber-300 disabled:cursor-wait disabled:opacity-60">{savedState?.loading ? "Checking provider…" : "Find provider link"}</button>}
                {provider && <a data-testid="provider-link" href={provider.url} target="_blank" rel="noopener noreferrer" aria-label={`Open ${provider.provider || "provider"} booking link (opens in a new tab)`} onClick={() => recordPilotEvent("provider_open")} className="rounded-full border border-amber-300 px-5 py-2.5 text-sm text-amber-200 hover:bg-amber-300/10">Open {provider.provider || "provider"}</a>}
              </div>
              {message && <p role="status" aria-live="polite" aria-atomic="true" className="mt-3 text-sm text-zinc-300">{message}</p>}
              {authPromptKey === key && (
                <form data-testid="invite-form" className="mt-3 flex flex-wrap items-end gap-2" onSubmit={(event) => { event.preventDefault(); saveInvite(flight); }}>
                  <div className="flex flex-col gap-1">
                    <label htmlFor={`invite-token-${index}`} className="text-sm text-zinc-300">Pilot invite token</label>
                    <input ref={inviteInputRef} id={`invite-token-${index}`} data-testid="invite-token-input" type="password" autoComplete="off" spellCheck={false} value={inviteDraft} onChange={(event) => setInviteDraft(event.target.value)} placeholder="Paste your individual invite token" className="w-72 rounded-lg border border-zinc-700 bg-black px-3 py-2 text-sm text-white placeholder-zinc-500 focus:border-amber-500 focus:outline-none" />
                  </div>
                  <button data-testid="save-invite" type="submit" disabled={!inviteDraft.trim()} className="rounded-full bg-amber-400 px-4 py-2 text-sm font-semibold text-black disabled:cursor-not-allowed disabled:opacity-50">Save invite and retry</button>
                </form>
              )}
            </article>
          );
        })}
      </div>
    </section>
  );
}
