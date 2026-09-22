export const API_URL = import.meta.env.VITE_API_URL ?? "http://localhost:8000";
const API_TOKEN = import.meta.env.VITE_API_TOKEN ?? "";

/** localStorage key holding the logged-in user's session token (shared with AuthContext). */
export const TOKEN_KEY = "proofline.auth_token";
/** Fired when the server rejects the stored session token, so AuthContext can log out. */
export const SESSION_EXPIRED_EVENT = "proofline:session-expired";

export function storedUserToken(): string | null {
  try {
    return localStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

/**
 * Headers for every data request. Besides the optional deployment API key this
 * MUST carry the logged-in user's session token (`X-User-Token`): the backend
 * scopes documents, chats and history to that account. Without it every
 * request lands in the shared anonymous workspace, so all accounts saw (and
 * could delete) each other's data.
 */
export function authHeaders(): Record<string, string> {
  const headers: Record<string, string> = {};
  if (API_TOKEN) headers.Authorization = `Bearer ${API_TOKEN}`;
  const userToken = storedUserToken();
  if (userToken) headers["X-User-Token"] = userToken;
  return headers;
}

/** Built at connect time (not module load) so it always carries the current session token. */
export function websocketUrl(): string {
  const base = API_URL.replace(/^http/, "ws") + "/ws/chat";
  const params = new URLSearchParams();
  if (API_TOKEN) params.set("token", API_TOKEN);
  const userToken = storedUserToken();
  if (userToken) params.set("user_token", userToken);
  const query = params.toString();
  return query ? `${base}?${query}` : base;
}

/** Tells the app the session is no longer valid (expired or revoked). */
export function notifyIfSessionExpired(response: Response): void {
  if (response.status === 401 && storedUserToken()) {
    window.dispatchEvent(new Event(SESSION_EXPIRED_EVENT));
  }
}

/**
 * Turns a FastAPI error body into a single readable message. `detail` is
 * usually a string; the auth endpoints raise a `{field: message}` object so a
 * form can point at the field; and request-validation failures (HTTP 422) are
 * an array of `{msg, loc}` items, previously shown as "Request failed (422)".
 */
export function readableDetail(body: unknown, status: number): string {
  const detail = (body as { detail?: unknown } | null)?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    const first = detail[0] as { msg?: unknown } | undefined;
    if (first && typeof first.msg === "string") return first.msg.replace(/^Value error, /, "");
  } else if (detail && typeof detail === "object") {
    const first = Object.values(detail as Record<string, unknown>)[0];
    if (typeof first === "string") return first;
  }
  return `Request failed (${status})`;
}

/**
 * Fetches JSON from the API and raises a readable error for non-2xx
 * responses, so a page shows a clear message instead of crashing on
 * malformed or missing data.
 */
export async function apiGet<T>(path: string): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, { headers: authHeaders() });
  if (!response.ok) {
    notifyIfSessionExpired(response);
    const detail = await response.json().catch(() => null);
    throw new Error(readableDetail(detail, response.status));
  }
  return response.json() as Promise<T>;
}

/**
 * PATCH / DELETE (and any other verb) with the account's session headers.
 * Used by the chat-list actions (rename, pin, delete).
 */
export async function apiSend<T>(method: "PATCH" | "DELETE" | "POST", path: string, body?: unknown): Promise<T> {
  const headers: Record<string, string> = { ...authHeaders() };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const response = await fetch(`${API_URL}${path}`, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    notifyIfSessionExpired(response);
    throw new Error(readableDetail(data, response.status));
  }
  return data as T;
}

/**
 * POSTs a JSON body and raises a readable error for non-2xx responses. Used
 * by the auth pages (register/login/verify/set-password/forgot-reset
 * password) -- those endpoints don't need the device-level API key, so this
 * intentionally does not send authHeaders().
 */
export async function apiPost<T>(path: string, body: unknown, extraHeaders?: Record<string, string>): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...extraHeaders },
    body: JSON.stringify(body),
  });
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(readableDetail(data, response.status));
  }
  return data as T;
}
