import { ACCOUNT_SESSION_CHANGED_EVENT, API_BASE, ApiError } from './api';

export type Account = { id: string; email: string; verified: boolean };
export type AccountSession = { authenticated: boolean; account: Account | null };

function csrfToken(): string {
  const match = document.cookie.match(/(?:^|;\s*)levasion_csrf=([^;]*)/);
  return match ? decodeURIComponent(match[1]) : '';
}

async function accountRequest<T>(path: string, method: 'GET' | 'POST', body?: unknown): Promise<T> {
  const headers = new Headers(body === undefined ? undefined : { 'Content-Type': 'application/json' });
  if (method !== 'GET') {
    const csrf = csrfToken();
    if (csrf) headers.set('X-CSRF-Token', csrf);
  }
  const response = await fetch(`${API_BASE}${path}`, { method, headers, credentials: 'include', body: body === undefined ? undefined : JSON.stringify(body) });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = typeof data?.detail === 'string' ? data.detail : `Request failed (${response.status})`;
    throw new ApiError(detail, response.status, data);
  }
  return data as T;
}

export const accountSession = () => accountRequest<AccountSession>('/auth/session', 'GET');
export const signupAccount = (email: string, password: string) => accountRequest<{ message: string }>('/auth/signup', 'POST', { email, password });
export const loginAccount = async (email: string, password: string) => {
  const result = await accountRequest<{ account: Account }>('/auth/login', 'POST', { email, password });
  window.dispatchEvent(new Event(ACCOUNT_SESSION_CHANGED_EVENT));
  return result;
};
export const verifyAccount = (token: string) => accountRequest<{ message: string }>('/auth/verify', 'POST', { token });
export const forgotPassword = (email: string) => accountRequest<{ message: string }>('/auth/password/forgot', 'POST', { email });
export const resetPassword = (token: string, password: string) => accountRequest<{ message: string }>('/auth/password/reset', 'POST', { token, password });
export const logoutAccount = async () => {
  const result = await accountRequest<void>('/auth/logout', 'POST');
  window.dispatchEvent(new Event(ACCOUNT_SESSION_CHANGED_EVENT));
  return result;
};
