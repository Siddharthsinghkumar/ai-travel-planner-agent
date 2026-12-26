export const API_BASE =
  (import.meta.env.VITE_API_BASE_URL || (import.meta.env.DEV ? "http://127.0.0.1:8000" : window.location.origin)).replace(/\/+$/, "");
const AUTH_STORAGE_KEY = "travelyst_auth_token";
const AUTH_LEGACY_STORAGE_KEYS = ["AUTH_TOKEN", "auth_token"];
const AUTH_TOKEN_STORAGE_KEYS = [AUTH_STORAGE_KEY, ...AUTH_LEGACY_STORAGE_KEYS];
export const BOOKING_AUTH_TOKEN_CHANGED_EVENT = "travelyst:booking-auth-token-changed";
type RequestAuthMode = "auto" | "omit";
type RequestOptions = {
  authMode?: RequestAuthMode;
  authToken?: string;
  cache?: RequestCache;
  timeoutMs?: number;
  signal?: AbortSignal;
};

function csrfToken(): string {
  if (typeof document === "undefined") return "";
  const match = document.cookie.match(/(?:^|;\s*)levasion_csrf=([^;]*)/);
  return match ? decodeURIComponent(match[1]) : "";
}

function buildMutationHeaders(base: HeadersInit = {}, options?: RequestOptions): Headers {
  const headers = buildRequestHeaders(base, options);
  const csrf = csrfToken();
  if (csrf) headers.set("X-CSRF-Token", csrf);
  return headers;
}

export class ApiError extends Error {
  status: number;
  data: unknown;
  retryAfterSeconds?: number;

  constructor(message: string, status: number, data: unknown, retryAfterSeconds?: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.data = data;
    this.retryAfterSeconds = retryAfterSeconds;
  }
}

function normalizeAuthToken(raw: string): string {
  const trimmed = String(raw || "").trim();
  if (!trimmed) return "";
  const unquoted =
    (trimmed.startsWith('"') && trimmed.endsWith('"')) || (trimmed.startsWith("'") && trimmed.endsWith("'"))
      ? trimmed.slice(1, -1).trim()
      : trimmed;
  const bearerPrefix = /^bearer\s+/i;
  return bearerPrefix.test(unquoted) ? unquoted.replace(bearerPrefix, "").trim() : unquoted;
}

let runtimeAuthToken = "";

export function getConfiguredAuthToken(): string {
  if (typeof window !== "undefined" && window.localStorage) {
    for (const key of AUTH_TOKEN_STORAGE_KEYS) {
      const fromStorage = normalizeAuthToken(String(window.localStorage.getItem(key) || ""));
      if (!fromStorage) continue;
      if (key !== AUTH_STORAGE_KEY) {
        window.localStorage.setItem(AUTH_STORAGE_KEY, fromStorage);
        window.localStorage.removeItem(key);
      }
      runtimeAuthToken = fromStorage;
      return fromStorage;
    }
  }
  return runtimeAuthToken;
}

export function hasConfiguredAuthToken(): boolean {
  return getConfiguredAuthToken().length > 0;
}

export function setConfiguredAuthToken(rawToken: string): string {
  const normalized = normalizeAuthToken(rawToken);
  runtimeAuthToken = normalized;
  if (typeof window !== "undefined" && window.localStorage) {
    if (normalized) {
      window.localStorage.setItem(AUTH_STORAGE_KEY, normalized);
    } else {
      window.localStorage.removeItem(AUTH_STORAGE_KEY);
    }
    for (const legacyKey of AUTH_LEGACY_STORAGE_KEYS) {
      window.localStorage.removeItem(legacyKey);
    }
    window.dispatchEvent(new Event(BOOKING_AUTH_TOKEN_CHANGED_EVENT));
  }
  return normalized;
}

export function clearConfiguredAuthToken(): void {
  runtimeAuthToken = "";
  if (typeof window === "undefined" || !window.localStorage) return;
  for (const key of AUTH_TOKEN_STORAGE_KEYS) {
    window.localStorage.removeItem(key);
  }
  window.dispatchEvent(new Event(BOOKING_AUTH_TOKEN_CHANGED_EVENT));
}

export const ACCOUNT_SESSION_CHANGED_EVENT = "levasion:account-session-changed";

function buildRequestHeaders(base: HeadersInit = {}, options?: RequestOptions): Headers {
  const headers = new Headers(base);
  const authMode = options?.authMode || "auto";
  if (authMode === "omit") return headers;
  const token = normalizeAuthToken(options?.authToken || getConfiguredAuthToken());
  if (token && !headers.has("Authorization")) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  return headers;
}

function extractErrorDetail(data: unknown, fallback: string): string {
  if (!data || typeof data !== "object") return fallback;
  const record = data as Record<string, unknown>;
  const detail = record.detail;
  if (typeof detail === "string" && detail.trim()) return detail;
  if (detail && typeof detail === "object") {
    const detailRecord = detail as Record<string, unknown>;
    if (typeof detailRecord.message === "string" && detailRecord.message.trim()) {
      return detailRecord.message;
    }
    if (typeof detailRecord.error === "string" && detailRecord.error.trim()) {
      return detailRecord.error;
    }
  }
  if (typeof record.message === "string" && record.message.trim()) return record.message;
  return fallback;
}

function allowanceData(value: unknown): Record<string, unknown> | null {
  if (!value || typeof value !== "object") return null;
  const body = value as Record<string, unknown>;
  const allowance = body.allowance;
  if (allowance && typeof allowance === "object") return allowance as Record<string, unknown>;
  const code = [body.error, body.error_code, body.failure_reason].find((item) => typeof item === "string");
  return typeof code === "string" && /(?:pilot|traveler).*allowance|allowance.*(?:pilot|traveler)/i.test(code) ? body : null;
}

export function pilotAllowanceMessage(value: unknown, retryAfterSeconds?: number): string | null {
  const body = value && typeof value === "object" ? value as Record<string, unknown> : {};
  const allowance = allowanceData(value) || allowanceData(body.detail);
  const code = [body.error, body.error_code, body.failure_reason, allowance?.error].find((item) => typeof item === "string") || "";
  if (!allowance && !/(?:pilot|traveler).*allowance|allowance.*(?:pilot|traveler)/i.test(code)) return null;

  const isTraveler = [body.error, body.error_code, body.failure_reason, body.failure_domain, allowance?.error]
    .some((item) => typeof item === "string" && /traveler/i.test(item));
  const prefix = isTraveler
    ? "Your search allowance is temporarily used up."
    : "Searches are temporarily paused because this pilot has reached its monthly allowance.";
  const rawReset = allowance?.reset_at;
  if (typeof rawReset === "string") {
    const reset = new Date(rawReset);
    if (!Number.isNaN(reset.getTime())) {
      return `${prefix} You can try again after ${reset.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })}.`;
    }
  }
  if (typeof retryAfterSeconds === "number" && Number.isFinite(retryAfterSeconds) && retryAfterSeconds > 0) {
    const rounded = Math.max(1, Math.ceil(retryAfterSeconds));
    const unit = rounded === 1 ? "second" : "seconds";
    return `${prefix} Please try again in about ${rounded} ${unit}.`;
  }
  return `${prefix} Please try again later.`;
}

export function resolveApiUrl(url: string): string {
  const raw = (url || "").trim();
  if (!raw) return raw;
  try {
    return new URL(raw, API_BASE).toString();
  } catch {
    return raw;
  }
}

export async function postJson<T>(
  path: string,
  payload: unknown,
  options?: RequestOptions
): Promise<T> {
  const timeoutMs = typeof options?.timeoutMs === "number" ? Math.max(1, options.timeoutMs) : 0;
  const controller = timeoutMs > 0 ? new AbortController() : null;
  let timeoutId: ReturnType<typeof setTimeout> | null = null;
  const signal = controller?.signal || options?.signal;
  if (controller && timeoutMs > 0) {
    timeoutId = setTimeout(() => controller.abort(), timeoutMs);
  }
  try {
    const resp = await fetch(`${API_BASE}${path}`, {
      method: "POST",
      headers: buildMutationHeaders({ "Content-Type": "application/json" }, options),
      body: JSON.stringify(payload),
      credentials: "include",
      cache: options?.cache,
      signal,
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const detail = extractErrorDetail(data, `HTTP Error ${resp.status}`);
      const retryAfter = Number(resp.headers.get("Retry-After"));
      throw new ApiError(detail, resp.status, data, Number.isFinite(retryAfter) ? retryAfter : undefined);
    }
    return data as T;
  } finally {
    if (timeoutId) clearTimeout(timeoutId);
  }
}

export async function putJson<T>(
  path: string,
  payload: unknown,
  options?: RequestOptions
): Promise<T> {
  const resp = await fetch(`${API_BASE}${path}`, {
    method: "PUT",
    headers: buildMutationHeaders({ "Content-Type": "application/json" }, options),
    body: JSON.stringify(payload),
    credentials: "include",
    cache: options?.cache,
    signal: options?.signal,
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new ApiError(extractErrorDetail(data, `HTTP Error ${resp.status}`), resp.status, data);
  }
  return data as T;
}

export async function deleteJson<T = void>(
  path: string,
  options?: RequestOptions
): Promise<T> {
  const resp = await fetch(`${API_BASE}${path}`, {
    method: "DELETE",
    headers: buildMutationHeaders({}, options),
    credentials: "include",
    cache: options?.cache,
    signal: options?.signal,
  });
  if (resp.status === 204) return undefined as T;
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new ApiError(extractErrorDetail(data, `HTTP Error ${resp.status}`), resp.status, data);
  }
  return data as T;
}

export async function getJson<T>(
  path: string,
  options?: RequestOptions
): Promise<T> {
  const timeoutMs = typeof options?.timeoutMs === "number" ? Math.max(1, options.timeoutMs) : 0;
  const controller = timeoutMs > 0 ? new AbortController() : null;
  let timeoutId: ReturnType<typeof setTimeout> | null = null;
  const signal = controller?.signal || options?.signal;
  if (controller && timeoutMs > 0) {
    timeoutId = setTimeout(() => controller.abort(), timeoutMs);
  }
  try {
    const resp = await fetch(`${API_BASE}${path}`, {
      headers: buildRequestHeaders({}, options),
      credentials: "include",
      cache: options?.cache,
      signal,
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const detail = extractErrorDetail(data, `HTTP Error ${resp.status}`);
      throw new Error(detail);
    }
    return data as T;
  } finally {
    if (timeoutId) clearTimeout(timeoutId);
  }
}
