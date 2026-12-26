# Account authentication

Individual accounts are separate from the pilot invite bearer plane. Account
cookies are accepted only by `/auth/*` and never satisfy the invite gate used
by planner, search, or booking routes. Existing `AUTH_BEARER_TOKENS` behavior
is unchanged.

## Lifecycle

- `POST /auth/signup` accepts an email and a 12–256 character password. It only
  succeeds when email delivery is explicitly enabled and configured.
- Verification and recovery links put the opaque one-use token in a URL
  fragment. The browser must submit it via `POST /auth/verify` or
  `POST /auth/password/reset`; tokens are never accepted from a GET route or
  query string.
- `POST /auth/login` issues a seven-day HttpOnly, SameSite=Lax session cookie
  and a separate CSRF cookie. Mutating authenticated requests require the
  `X-CSRF-Token` header to match both the cookie and its server-side hash.
- `POST /auth/logout` revokes only the current session. Password reset and
  password change revoke every session for that account.
- `GET /auth/session` is cookie-only and returns `{authenticated, account}`;
  an invite bearer header is deliberately ignored.

## Email configuration

Email is disabled by default. Set `ACCOUNT_EMAIL_ENABLED=1`,
`ACCOUNT_SMTP_HOST`, `ACCOUNT_SMTP_FROM`, and an explicit HTTPS
`ACCOUNT_EMAIL_ORIGIN` (for example `https://pilot.example.com`). Optional
`ACCOUNT_SMTP_PORT` (default 587), `ACCOUNT_SMTP_USERNAME`,
`ACCOUNT_SMTP_PASSWORD`, and `ACCOUNT_SMTP_STARTTLS` control SMTP. The origin
is never derived from the request Host header. Tests inject a recording
transport; production is the only place where SMTP is used.

## Limits and state

Signup, login, and recovery are limited by client IP and normalized email via
`ACCOUNT_RATE_LIMIT_PER_WINDOW` (default 8) over
`ACCOUNT_RATE_LIMIT_WINDOW_SECONDS` (default 900); token validation has a
separate IP limit, `ACCOUNT_TOKEN_RATE_LIMIT_PER_WINDOW` (default 12).
Passwords use salted scrypt;
sessions and verification/reset capabilities store only SHA-256 token hashes.
Verification and recovery tokens expire after one hour. Recovery responses are
generic to prevent account enumeration; when email is disabled the service
returns 503 rather than pretending mail was sent.
