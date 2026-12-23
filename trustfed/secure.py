"""Account security helpers: password hashing, TOTP one-time codes, optional encryption of MFA secrets, risk score.

Honest scope: standard-library building blocks (scrypt, HMAC-based TOTP per RFC 6238). Email OTP needs an SMTP server
(TRUSTFED_SMTP_HOST ...); without it the code is only printed in the server console (demo mode) and the API says so.
Face or voice login is NOT implemented.
"""
from __future__ import annotations
import base64, hashlib, hmac, os, re, secrets, smtplib, struct, time
from email.message import EmailMessage

# ------------------------------------------------------------------ passwords
_N, _R, _P = 2 ** 14, 8, 1


def hash_password(pw: str) -> str:
    salt = secrets.token_bytes(16)
    h = hashlib.scrypt(pw.encode(), salt=salt, n=_N, r=_R, p=_P, dklen=32)
    return "scrypt$%d$%d$%d$%s$%s" % (_N, _R, _P, base64.b64encode(salt).decode(), base64.b64encode(h).decode())


def verify_password(pw: str, stored: str) -> bool:
    try:
        _, n, r, p, salt, h = stored.split("$")
        calc = hashlib.scrypt(pw.encode(), salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p), dklen=32)
        return hmac.compare_digest(calc, base64.b64decode(h))
    except Exception:
        return False


def password_problem(pw: str) -> str | None:
    if not isinstance(pw, str) or len(pw) < 10:
        return "password must be at least 10 characters"
    if len(pw) > 200:
        return "password too long"
    if not re.search(r"[A-Za-z]", pw) or not re.search(r"\d", pw):
        return "password must contain letters and digits"
    return None


def email_ok(e) -> bool:
    return isinstance(e, str) and len(e) <= 120 and re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", e) is not None


# ------------------------------------------------------------------ TOTP (RFC 6238, SHA-1, 6 digits, 30 s)
def new_totp_secret() -> str:
    return base64.b32encode(secrets.token_bytes(20)).decode().rstrip("=")


def totp_code(secret: str, step: int | None = None) -> str:
    step = int(time.time() // 30) if step is None else step
    key = base64.b32decode(secret + "=" * (-len(secret) % 8))
    mac = hmac.new(key, struct.pack(">Q", step), hashlib.sha1).digest()
    o = mac[-1] & 15
    return "%06d" % ((struct.unpack(">I", mac[o:o + 4])[0] & 0x7FFFFFFF) % 1_000_000)


def totp_verify(secret: str, code: str, last_step: int = 0, window: int = 1):
    """Returns the matched time step (to block replay of the same code) or None."""
    code = (code or "").strip().replace(" ", "")
    if not re.fullmatch(r"\d{6}", code):
        return None
    now = int(time.time() // 30)
    for st in range(now - window, now + window + 1):
        if st > last_step and hmac.compare_digest(totp_code(secret, st), code):
            return st
    return None


def otpauth_uri(secret: str, email: str, issuer: str = "TrustFed") -> str:
    from urllib.parse import quote
    return "otpauth://totp/%s:%s?secret=%s&issuer=%s&digits=6&period=30" % (quote(issuer), quote(email), secret, quote(issuer))


# ------------------------------------------------------------------ encryption of stored secrets (optional)
def _fernet():
    key = os.environ.get("TRUSTFED_SECRET_KEY", "")
    if not key:
        return None
    try:
        from cryptography.fernet import Fernet
    except ImportError:
        return None
    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(key.encode()).digest()))


def encryption_status() -> dict:
    f = _fernet()
    return dict(enabled=f is not None,
                note="MFA secrets are encrypted at rest (Fernet) with TRUSTFED_SECRET_KEY" if f else
                     "MFA secrets are stored unencrypted: set TRUSTFED_SECRET_KEY and install the 'cryptography' package to encrypt them")


def protect(secret: str) -> str:
    f = _fernet()
    return "enc:" + f.encrypt(secret.encode()).decode() if f else "plain:" + secret


def unprotect(stored: str) -> str:
    if stored.startswith("plain:"):
        return stored[6:]
    f = _fernet()
    if f is None:
        raise RuntimeError("secret is encrypted but TRUSTFED_SECRET_KEY / cryptography is not available")
    return f.decrypt(stored[4:].encode()).decode()


# ------------------------------------------------------------------ face factor (experimental)
FACE_DIM, FACE_THRESHOLD = 128, 0.5      # face-api.js descriptors are 128 floats; 0.6 is its default, 0.5 is stricter


def face_vector(v):
    """Validate an embedding sent by the browser: exactly 128 finite numbers of sane size. Returns a list of floats or None."""
    import math
    if not isinstance(v, (list, tuple)) or len(v) != FACE_DIM:
        return None
    try:
        out = [float(x) for x in v]
    except (TypeError, ValueError):
        return None
    if any(not math.isfinite(x) or abs(x) > 10 for x in out):
        return None
    return out


def face_distance(a, b) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


# ------------------------------------------------------------------ email OTP
def send_email_otp(to: str, code: str) -> str:
    """Returns 'smtp' if a mail was sent, 'console' (demo mode: printed in the server console) otherwise."""
    host = os.environ.get("TRUSTFED_SMTP_HOST")
    if not host:
        print("[TrustFed demo] email OTP for %s: %s (no SMTP configured, so this code is only shown here)" % (to, code), flush=True)
        return "console"
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = "TrustFed login code", os.environ.get("TRUSTFED_SMTP_FROM", "trustfed@localhost"), to
    msg.set_content("Your TrustFed login code is %s. It expires in 5 minutes." % code)
    with smtplib.SMTP(host, int(os.environ.get("TRUSTFED_SMTP_PORT", "587")), timeout=15) as s:
        s.starttls()
        if os.environ.get("TRUSTFED_SMTP_USER"):
            s.login(os.environ["TRUSTFED_SMTP_USER"], os.environ.get("TRUSTFED_SMTP_PASSWORD", ""))
        s.send_message(msg)
    return "smtp"


# ------------------------------------------------------------------ risk score
def risk_score(f: dict) -> tuple:
    """Transparent heuristic 0..100 from recent facts about an account (not machine learning). Returns (score, factors)."""
    parts = [
        ("failed logins (24 h)", min(30, 6 * f.get("failed_24h", 0))),
        ("blocked access attempts (24 h)", min(30, 10 * f.get("blocked_24h", 0))),
        ("account locked in the last 24 h", 10 if f.get("locked_24h") else 0),
        ("logins from a new IP (24 h)", min(10, 5 * f.get("new_ip_24h", 0))),
        ("logins from a new device (24 h)", min(10, 5 * f.get("new_device_24h", 0))),
        ("MFA not enabled", 10 if not f.get("mfa") else 0),
        ("elevated role (admin) without MFA", 10 if f.get("role") == "admin" and not f.get("mfa") else 0),
    ]
    score = min(100, sum(v for _, v in parts))
    return score, [dict(factor=n, points=v) for n, v in parts if v]
