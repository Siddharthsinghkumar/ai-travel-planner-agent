import { API_BASE } from "./api";

export type PilotEvent = "visit" | "search_submitted" | "useful_result" | "provider_open";

let visitSent = false;

export function recordPilotEvent(event: PilotEvent): void {
  if (event === "visit") {
    if (visitSent) return;
    visitSent = true;
  }
  void fetch(`${API_BASE}/analytics/event`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ event }),
    credentials: "include",
    keepalive: true,
  }).catch(() => {
    // Analytics failures must never block the traveler journey.
  });
}
