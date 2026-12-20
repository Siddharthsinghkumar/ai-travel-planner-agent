import { useCallback, useEffect, useRef, useState } from "react";
import { API_BASE, BOOKING_AUTH_TOKEN_CHANGED_EVENT, getConfiguredAuthToken, pilotAllowanceMessage } from "../lib/api";
import type { AskPayload, TripPlan } from "../lib/types";

const FIRST_CHUNK_TIMEOUT_MS = 120_000;
const IDLE_TIMEOUT_MS = 60_000;
const DONE_MARKER = "[DONE_JSON]";
type ParsedFrame = { event: string | null; data: string };

function parseFrame(frame: string): ParsedFrame {
  let event: string | null = null;
  const data: string[] = [];
  for (const line of frame.split("\n")) {
    if (line.startsWith("event:")) event = line.slice(6).trim() || null;
    else if (line.startsWith("data:")) data.push(line.startsWith("data: ") ? line.slice(6) : line.slice(5));
  }
  return { event, data: data.join("\n") };
}

function errorMessage(value: unknown, fallback: string): string {
  if (typeof value === "string" && value.trim()) return value.trim();
  if (value && typeof value === "object") {
    const body = value as Record<string, unknown>;
    if (body.detail && typeof body.detail === "object") return errorMessage(body.detail, fallback);
    for (const key of ["detail", "message", "error", "warning"]) {
      if (typeof body[key] === "string" && body[key].trim()) return body[key].trim();
    }
  }
  return value instanceof Error && value.message ? value.message : fallback;
}

function userSafeFailureMessage(value: unknown, fallback: string): string {
  const message = errorMessage(value, fallback);
  const publicMessages = new Set([
    "Request stopped before completion.",
    "The planning service did not return a stream.",
    "The planning service failed.",
    "The planning stream ended before a final result arrived.",
    "The planning service returned an unreadable result.",
    "The planning service stopped responding. Please try again.",
    "We couldn't complete your plan. Please try again.",
    "We couldn't complete this search. Please try again.",
    "The flight provider could not complete this search.",
    "The flight provider is temporarily unavailable. Please try again shortly.",
    "provider temporarily unavailable",
  ]);
  const publicPrefixes = [
    "Searches are temporarily paused because this pilot has reached its monthly allowance.",
    "Your search allowance is temporarily used up.",
  ];
  return publicMessages.has(message) || publicPrefixes.some((prefix) => message.startsWith(prefix)) ? message : fallback;
}

function planFailureMessage(plan: TripPlan): string {
  const reason = String(plan.failure_reason || "").toLowerCase();
  if (["provider_unavailable", "provider_failure", "upstream_provider", "upstream_timeout", "upstream_unavailable"].includes(reason)) {
    return "The flight provider is temporarily unavailable. Please try again shortly.";
  }
  if (["planner_error", "stream_contract_violation", "invalid_request_payload"].includes(reason)) {
    return "We couldn't complete this search. Please try again.";
  }
  return userSafeFailureMessage(plan.error || plan.warning || plan.degradation?.message, "The flight provider could not complete this search.");
}

export function useStreamingPlan() {
  const [tokens, setTokens] = useState("");
  const [finalJson, setFinalJson] = useState<TripPlan | null>(null);
  const [reasoningSteps, setReasoningSteps] = useState<string[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [inviteStatus, setInviteStatus] = useState<"required" | "invalid" | null>(null);
  const controllerRef = useRef<AbortController | null>(null);
  const requestIdRef = useRef(0);
  const mountedRef = useRef(false);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      requestIdRef.current += 1;
      controllerRef.current?.abort();
      controllerRef.current = null;
    };
  }, []);

  const cancel = useCallback(() => {
    requestIdRef.current += 1;
    controllerRef.current?.abort();
    controllerRef.current = null;
    setIsStreaming(false);
    setError("Request stopped before completion.");
  }, []);

  const clearInviteStatus = useCallback(() => {
    requestIdRef.current += 1;
    controllerRef.current?.abort();
    controllerRef.current = null;
    setInviteStatus(null);
    setError(null);
  }, []);

  useEffect(() => {
    const handleInviteChange = () => {
      if (!getConfiguredAuthToken()) clearInviteStatus();
    };
    window.addEventListener(BOOKING_AUTH_TOKEN_CHANGED_EVENT, handleInviteChange);
    return () => window.removeEventListener(BOOKING_AUTH_TOKEN_CHANGED_EVENT, handleInviteChange);
  }, [clearInviteStatus]);

  const start = useCallback(async (payload: AskPayload) => {
    const requestId = ++requestIdRef.current;
    controllerRef.current?.abort();
    const controller = new AbortController();
    controllerRef.current = controller;
    let idleTimer: ReturnType<typeof setTimeout> | null = null;
    let timedOut = false;
    let receivedFirstChunk = false;
    let finalReceived = false;
    let pendingStreamError: string | null = null;
    let structuredStreamError: unknown = null;
    let responseRetryAfter: number | undefined;
    let narrative = "";
    let buffer = "";
    const active = () => mountedRef.current && requestIdRef.current === requestId;
    const armIdleTimer = () => {
      if (idleTimer) clearTimeout(idleTimer);
      idleTimer = setTimeout(() => { timedOut = true; controller.abort(); }, receivedFirstChunk ? IDLE_TIMEOUT_MS : FIRST_CHUNK_TIMEOUT_MS);
    };

    setTokens("");
    setFinalJson(null);
    setReasoningSteps([]);
    setError(null);
    setInviteStatus(null);
    setIsStreaming(true);
    armIdleTimer();

    try {
      const searchHeaders: Record<string, string> = { "Content-Type": "application/json", Accept: "text/event-stream" };
      const inviteToken = getConfiguredAuthToken();
      // Only attach the invite to the same-origin API or an explicitly
      // configured backend. This avoids leaking a stored invite to an
      // accidental/redirected third-party endpoint.
      const configuredBackend = Boolean(String(import.meta.env.VITE_API_BASE_URL || "").trim());
      let trustedBackend = configuredBackend;
      if (!trustedBackend && typeof window !== "undefined") {
        try { trustedBackend = new URL(API_BASE, window.location.href).origin === window.location.origin; } catch { trustedBackend = false; }
      }
      if (inviteToken && trustedBackend) searchHeaders.Authorization = `Bearer ${inviteToken}`;
      const response = await fetch(`${API_BASE}/ask?stream=true`, {
        method: "POST",
        headers: searchHeaders,
        body: JSON.stringify(payload),
        signal: controller.signal,
      });
      if (!response.ok) {
        const body = await response.json().catch(() => ({}));
        const detail = body && typeof body === "object" && body.detail && typeof body.detail === "object" ? body.detail : body;
        const inviteCode = detail && typeof detail === "object" ? (detail as Record<string, unknown>).error : undefined;
        if (response.status === 401 && (inviteCode === "invite_required" || inviteCode === "invalid_invite")) {
          setInviteStatus(inviteCode === "invalid_invite" ? "invalid" : "required");
        }
        responseRetryAfter = Number(response.headers.get("Retry-After"));
        const friendly = pilotAllowanceMessage(body, Number.isFinite(responseRetryAfter) ? responseRetryAfter : undefined);
        throw new Error(friendly || errorMessage(body, `Request failed (HTTP ${response.status}).`));
      }
      if (!response.body) throw new Error("The planning service did not return a stream.");

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      const processFrame = (frame: string) => {
        if (!active()) return;
        const { event, data } = parseFrame(frame);
        if (!data.trim()) return;
        if (event === "reasoning_step") {
          let step = data;
          try {
            const parsed = JSON.parse(data) as { step?: unknown };
            if (typeof parsed.step === "string") step = parsed.step;
          } catch { /* Plain text reasoning is also supported. */ }
          const trimmed = step.trim();
          if (trimmed) setReasoningSteps((steps) => steps.includes(trimmed) ? steps : [...steps, trimmed].slice(0, 8));
          return;
        }
        if (data.startsWith("[ERROR]")) {
          // Allow the following DONE_JSON frame to provide the structured allowance
          // reset time; the text itself contains implementation details.
          pendingStreamError = userSafeFailureMessage(data.slice(7).trim(), "The planning service failed.");
          return;
        }
        if (event === "error") {
          let parsed: unknown = data;
          try { parsed = JSON.parse(data); } catch { /* Plain text error is also supported. */ }
          const friendly = pilotAllowanceMessage(parsed, responseRetryAfter);
          throw new Error(friendly || userSafeFailureMessage(parsed, "The planning service failed."));
        }
        const markerIndex = data.indexOf(DONE_MARKER);
        if (markerIndex >= 0) {
          const before = data.slice(0, markerIndex);
          if (before) { narrative += before; setTokens(narrative); }
          const jsonText = data.slice(markerIndex + DONE_MARKER.length).trim();
          if (!jsonText) return;
          let plan: TripPlan;
          try { plan = JSON.parse(jsonText) as TripPlan; }
          catch { throw new Error("The planning service returned an unreadable result."); }
          structuredStreamError = plan;
          const friendlyAllowance = pilotAllowanceMessage(plan, responseRetryAfter);
          if (friendlyAllowance) throw new Error(friendlyAllowance);
          if (plan.error) throw new Error(planFailureMessage(plan));
          if (plan.result_status === "error" && plan.failure_reason !== "no_flights") {
            throw new Error(planFailureMessage(plan));
          }
          finalReceived = true;
          setFinalJson(plan);
          return;
        }
        if (!event || event === "token" || event === "narrative") {
          narrative += data;
          setTokens(narrative);
        }
      };

      while (active()) {
        const { value, done } = await reader.read();
        if (done) break;
        const decoded = decoder.decode(value, { stream: true });
        if (decoded.length > 0) {
          receivedFirstChunk = true;
          armIdleTimer();
        }
        buffer = (buffer + decoded).replace(/\r\n/g, "\n");
        let separator = buffer.indexOf("\n\n");
        while (separator >= 0) {
          processFrame(buffer.slice(0, separator));
          buffer = buffer.slice(separator + 2);
          separator = buffer.indexOf("\n\n");
        }
      }
      if (!active()) return;
      buffer += decoder.decode();
      if (buffer.trim()) processFrame(buffer);
      if (!finalReceived && active()) {
        // Some proxies close an SSE response after sending an [ERROR] frame
        // instead of returning a structured DONE_JSON payload. Preserve that
        // useful server message rather than reporting a misleading truncation.
        throw new Error(pendingStreamError || "The planning stream ended before a final result arrived.");
      }
    } catch (cause) {
      if (!active()) return;
      if (timedOut) setError("The planning service stopped responding. Please try again.");
      else if (cause instanceof DOMException && cause.name === "AbortError") setError("Request stopped before completion.");
      else {
        const friendlyAllowance = pilotAllowanceMessage(
          structuredStreamError || (pendingStreamError ? { error: pendingStreamError } : cause),
          responseRetryAfter,
        );
        setError(friendlyAllowance || userSafeFailureMessage(cause, pendingStreamError || "We couldn't complete your plan. Please try again."));
      }
      setFinalJson(null);
    } finally {
      controller.abort();
      if (idleTimer) clearTimeout(idleTimer);
      if (controllerRef.current === controller) controllerRef.current = null;
      if (active()) setIsStreaming(false);
    }
  }, []);

  return { start, cancel, clearInviteStatus, tokens, isStreaming, error, inviteStatus, reasoningSteps, finalJson };
}
