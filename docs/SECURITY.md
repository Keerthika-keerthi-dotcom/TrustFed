# TrustFed security and privacy layer (v6)

Industrial-style prototype. Everything below is implemented and covered by `tests/test_security.py` (20 tests).

## What exists
| Area | What it does |
|---|---|
| Accounts | Register (pending until an admin approves), email + password login, scrypt password hashing, password policy (10+ chars, letters and digits). Roles: admin, organization, client, viewer. |
| Organisations | Each experiment belongs to an organisation. A user sees and opens only their own organisation's experiments (403 + blocked alert otherwise). |
| MFA | TOTP authenticator app (RFC 6238, replay-protected) or email OTP (SMTP, or printed in the server console in demo mode). |
| Face factor (experimental) | Optional extra factor: enrol 3 face captures at `/face`. It combines with the email code or authenticator app: login then asks password, then the code, then the face (all must pass). Distance threshold 0.5. |
| Lockout | 5 wrong passwords (or codes) lock the account for 300 s; 5 attempts with unknown emails lock the sending address for 300 s (any email, same generic error, so account existence is not revealed). Critical alert. |
| Sessions | Token `tfs_...`, idle expiry 30 min, maximum 12 h, list and revoke, logout. |
| Devices and IP | New-device and new-IP alerts, optional "require device approval" per user, per-organisation IP allow list. |
| Privacy-protected dashboard | Per-client views (client status, history, explanation, activity) need the `client_details` permission for non-admins. Aggregated metrics are open to the organisation. |
| Alerts | "SECURITY ALERT!" messages (user, activity, target, time, status, action). Raised only on real events: blocked access, allowed client-data access (de-duplicated), failed logins, new device/IP, flagged client. **Normal model updates and aggregation create no alerts** (tested). The organisation is notified when an admin reads its client details. |
| Audit | Hash-chained audit log, verify endpoint, CSV and PDF export, incident-report PDF, permission and role change history. |
| Emergency revoke | Admin "Revoke access" disables the user and ends all sessions at once. |
| Risk score | 0-100 per account from visible factors (failed logins, blocked attempts, lockout, new IP/device, no MFA). A heuristic, not machine learning. |
| Dashboard | Console sections: Security Overview, Live Alerts, User Management, Permission Management, Device Management, Access Monitoring, Sessions, Security Analytics, Audit Logs, Data Privacy Status. |

API keys stay the credential for machine clients (phones, bots). Logged-in users use session tokens in the same `X-API-Key` header.

## Setup
```
$env:TRUSTFED_ADMIN_KEY="<long random value>"
$env:TRUSTFED_ADMIN_EMAIL="you@example.com"
$env:TRUSTFED_ADMIN_PASSWORD="<10+ chars, letters and digits>"
python -m trustfed --port 8090
```
Optional: `TRUSTFED_SECRET_KEY` (+ `pip install cryptography`) encrypts MFA secrets; `TRUSTFED_SMTP_HOST/PORT/USER/PASSWORD/FROM` sends real email OTPs; `TRUSTFED_LOCK_AFTER`, `TRUSTFED_LOCK_SECONDS`, `TRUSTFED_SESSION_IDLE_S`, `TRUSTFED_SESSION_MAX_S`.

## Honest limits
- **Face factor is experimental**: the browser (face-api.js, loaded from cdn.jsdelivr.net, internet needed) turns the face into 128 numbers; only the numbers are sent and stored (encrypted if a secret key is set). There is no liveness check, so a photo may fool it; it was tested here only with a stubbed model, the real camera and model must be tried on your laptop. The camera works on `http://127.0.0.1` or HTTPS, not on a plain LAN IP.
- **Voice login is not implemented** (reliable speaker verification needs a trained model). Future work.
- Email OTP has been tested only in console demo mode, not with a real SMTP server.
- MFA secrets are stored in plain text unless `TRUSTFED_SECRET_KEY` and `cryptography` are set.
- The audit chain detects edits and deletions inside the log, not deletion of the newest records. Export regularly.
- Traffic on the LAN is plain HTTP. Use the HTTPS setup in `docs/DEPLOY.md` beyond a classroom.
- The IP check uses the connection address; behind a proxy configure it properly.
- Admin API-key access to client details is logged but not blocked (the key is the admin credential).
- The risk score is a transparent rule-based heuristic.
