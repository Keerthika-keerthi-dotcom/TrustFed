"""Accounts, organisations, sessions, MFA, device/IP monitoring, security alerts, access monitoring, audit export.

Everything here sits ON TOP of the existing API-key system, which keeps working unchanged. A logged-in user gets a session
token that starts with "tfs_" and is sent in the same X-API-Key header, so the console and scripts need no other change.
"""
from __future__ import annotations
import csv, hashlib, io, ipaddress, json, os, secrets, threading, time
from flask import g, jsonify, request
from . import db, secure, privacy as _privacy

LOCK_AFTER = int(os.environ.get("TRUSTFED_LOCK_AFTER", "5"))
LOCK_SECONDS = float(os.environ.get("TRUSTFED_LOCK_SECONDS", "300"))
SESSION_IDLE_S = float(os.environ.get("TRUSTFED_SESSION_IDLE_S", "1800"))
SESSION_MAX_S = float(os.environ.get("TRUSTFED_SESSION_MAX_S", str(12 * 3600)))
ROLES = ("admin", "organization", "client", "viewer")
PERMISSIONS = ("client_details",)
DUMMY_HASH = secure.hash_password("dummy-password-1234")


def sha(x: str) -> str:
    return hashlib.sha256(x.encode()).hexdigest()


def alert_text(ev: dict) -> str:
    """The notification layout from the feature plan, built only from stored fields."""
    d = ev.get("detail") or {}
    act = d.get("text") or ev["kind"].replace("_", " ")
    return ("SECURITY ALERT!\nUser: %s\nActivity: %s\nTarget: %s\nTime: %s\nStatus: %s\n%s" % (
        (ev.get("actor") or "unknown").replace("user:", ""), act, ev.get("target") or "-",
        time.strftime("%d/%m/%Y %H:%M:%S", time.localtime(ev["ts"])), (ev["status"] or "").upper(),
        "Action: Admin has been notified." if ev["status"] == "blocked" else "Action: logged."))


def register(app, deps):
    ApiError, auth, body, limiter = deps["ApiError"], deps["auth"], deps["body"], deps["limiter"]
    ip_limiter = deps["ip_limiter"]
    challenges: dict = {}                   # MFA challenges: in memory, 5 minutes
    ch_lock = threading.Lock()
    recent: dict = {}                       # dedupe of access events
    rate: dict = {}                         # per-user request counter for the abnormal-rate alert

    def ip():
        return request.remote_addr or "-"

    def ev(kind, severity, status, actor=None, target=None, detail=None, org_id=None, notify_org=False):
        return db.event(g.con, kind, severity, status, actor=actor, target=target, org_id=org_id, ip=ip(), detail=detail, notify_org=notify_org)

    def user_json(u):
        o = g.con.execute("SELECT name FROM orgs WHERE id=?", (u["org_id"],)).fetchone() if u["org_id"] else None
        return dict(id=u["id"], email=u["email"], full_name=u["full_name"], role=u["role"], org_id=u["org_id"], org=o["name"] if o else None,
                    active=bool(u["active"]), permissions=json.loads(u["permissions"] or "{}"), mfa_enabled=bool(u["mfa_enabled"] or u["face_vec"]), mfa_method=u["mfa_method"], face_enabled=bool(u["face_vec"]), factors=factors_of(u),
                    locked=u["locked_until"] > time.time(), require_device_approval=bool(u["require_device_approval"]),
                    created_at=u["created_at"], last_login=u["last_login"])

    # ------------------------------------------------------------------ sessions (used by the auth decorator in api.py)
    def session_row(token: str):
        s = g.con.execute("SELECT s.*, u.email, u.role urole, u.org_id uorg, u.active, u.permissions FROM sessions s JOIN users u ON u.id=s.user_id WHERE s.token_hash=?",
                          (sha(token),)).fetchone()
        now = time.time()
        if s is None or s["revoked"]:
            raise ApiError(401, "session is not valid, please log in again")
        if now > s["expires_at"] or now - s["last_seen"] > SESSION_IDLE_S:
            g.con.execute("UPDATE sessions SET revoked=1 WHERE id=?", (s["id"],))
            raise ApiError(401, "session expired (inactive or too old), please log in again")
        if not s["active"]:
            raise ApiError(401, "account is disabled")
        if now - s["last_seen"] > 5:
            g.con.execute("UPDATE sessions SET last_seen=? WHERE id=?", (now, s["id"]))
        g.user = dict(id=s["user_id"], email=s["email"], role=s["urole"], org_id=s["uorg"], permissions=json.loads(s["permissions"] or "{}"), session_id=s["id"])
        w = rate.setdefault(s["user_id"], [])                       # abnormal request rate: more than 240 requests in 60 s
        w.append(now)
        while w and now - w[0] > 60:
            w.pop(0)
        if len(w) > 240 and now - recent.get(("rate", s["user_id"]), 0) > 600:
            recent[("rate", s["user_id"])] = now
            ev("abnormal_request_rate", "warning", "info", actor="user:" + s["email"], org_id=s["uorg"], notify_org=True,
               detail=dict(text="Unusual activity: %d requests in 60 seconds" % len(w)))
        return dict(id="u%d" % s["user_id"], role="admin" if s["urole"] == "admin" else "viewer", label=s["email"], experiment_id=None, client_index=None)

    def issue_session(u, device_row_id):
        token = "tfs_" + secrets.token_urlsafe(32)
        now = time.time()
        g.con.execute("INSERT INTO sessions(token_hash, user_id, created_at, last_seen, expires_at, ip, user_agent, device_id) VALUES(?,?,?,?,?,?,?,?)",
                      (sha(token), u["id"], now, now, now + SESSION_MAX_S, ip(), request.headers.get("User-Agent", "")[:200], device_row_id))
        g.con.execute("UPDATE users SET failed_logins=0, last_login=? WHERE id=?", (now, u["id"]))
        db.audit(g.con, "user:" + u["email"], "auth.login", dict(ip=ip()))
        return jsonify(token=token, expires_in_s=SESSION_MAX_S, idle_timeout_s=SESSION_IDLE_S, user=user_json(g.con.execute("SELECT * FROM users WHERE id=?", (u["id"],)).fetchone()))

    # ------------------------------------------------------------------ scope and privacy checks (used by api.py)
    def scope_ok(e):
        """Organisation isolation: org users see only experiments of their own organisation."""
        u = getattr(g, "user", None)
        if u is None or u["role"] == "admin":
            return True
        if e["org_id"] is not None and e["org_id"] == u["org_id"]:
            return True
        ev("unauthorized_access", "critical", "blocked", actor="user:" + u["email"], target="experiment %d" % e["id"], org_id=e["org_id"], notify_org=True,
           detail=dict(text="Tried to open an experiment of another organisation"))
        db.audit(g.con, "user:" + u["email"], "access.blocked", dict(experiment=e["id"]))
        return False

    def client_data_guard(e, what):
        """Per-client details (status, history, reasons, activity) are privacy protected: non-admin users need the 'client_details' permission.
        Allowed access is logged (once per 5 minutes per user, experiment and view); blocked attempts always raise an alert."""
        u = getattr(g, "user", None)
        who = "user:" + u["email"] if u else "%s:%s" % (g.key["role"], g.key["label"] or g.key["id"])
        target = "experiment %d: %s" % (e["id"], what)
        if u is not None and u["role"] != "admin" and not u["permissions"].get("client_details"):
            if time.time() - recent.get(("deny", who, e["id"], what), 0) > 30:
                recent[("deny", who, e["id"], what)] = time.time()
                ev("unauthorized_client_data_access", "critical", "blocked", actor=who, target=target, org_id=e["org_id"], notify_org=True,
                   detail=dict(text="Tried to read per-client details without permission"))
                db.audit(g.con, who, "client_data.blocked", dict(experiment=e["id"], view=what))
            raise ApiError(403, "per-client details are privacy protected: ask an admin for the 'client_details' permission")
        k = ("allow", who, e["id"], what)
        if time.time() - recent.get(k, 0) > 300:
            recent[k] = time.time()
            own = u is not None and u["role"] != "admin"
            ev("client_data_access", "info", "allowed", actor=who, target=target, org_id=e["org_id"], notify_org=not own and e["org_id"] is not None,
               detail=dict(text="Viewed per-client details (%s)" % what))
            db.audit(g.con, who, "client_data.access", dict(experiment=e["id"], view=what))

    # ------------------------------------------------------------------ registration and login
    @app.post("/api/v1/auth/register")
    def register_user():
        if not ip_limiter.allow("reg:" + ip()):
            raise ApiError(429, "too many attempts")
        d = body()
        email, pw, org = str(d.get("email", "")).strip().lower(), d.get("password", ""), str(d.get("organization", "")).strip()
        if not secure.email_ok(email):
            raise ApiError(400, "a valid email is required")
        pr = secure.password_problem(pw)
        if pr:
            raise ApiError(400, pr)
        if not 2 <= len(org) <= 80:
            raise ApiError(400, "organization name (2..80 characters) is required")
        if g.con.execute("SELECT 1 FROM users WHERE email=?", (email,)).fetchone():
            raise ApiError(409, "this email is already registered")
        row = g.con.execute("SELECT id FROM orgs WHERE name=?", (org,)).fetchone()
        new_org = row is None
        oid = row["id"] if row else g.con.execute("INSERT INTO orgs(name, created_at) VALUES(?,?)", (org, time.time())).lastrowid
        role = "organization" if new_org else "client"          # the first registrant of a new organisation manages it; later ones are clients
        g.con.execute("INSERT INTO users(email, full_name, pw_hash, role, org_id, active, created_at) VALUES(?,?,?,?,?,0,?)",
                      (email, str(d.get("full_name", ""))[:80], secure.hash_password(pw), role, oid, time.time()))
        ev("registration_pending", "info", "info", actor="user:" + email, target="organization " + org, org_id=oid, detail=dict(text="New registration waiting for admin approval", role=role))
        db.audit(g.con, "user:" + email, "auth.register", dict(org=org, role=role))
        return jsonify(status="pending", role=role, note="An admin has to approve the account before you can log in."), 201

    ip_fails, ip_fail_lock = {}, threading.Lock()

    def factors_of(u):
        """Factors asked after the password, in order: the primary one (email code or authenticator app), then the face."""
        out = []
        if u["mfa_enabled"] and u["mfa_method"] in ("email", "totp"):
            out.append(u["mfa_method"])
        if u["face_vec"]:
            out.append("face")
        return out

    def start_stage(u, entry):
        """Prepare the current factor (send the email code) and describe it for the browser."""
        method = entry["stages"][entry["idx"]]
        delivery, note = None, None
        if method == "email":
            entry["code"] = "%06d" % secrets.randbelow(1_000_000)
            try:
                delivery = secure.send_email_otp(u["email"], entry["code"])
            except Exception as ex:                            # SMTP failure: do not leak the code, tell the user
                raise ApiError(502, "could not send the email code: %s" % type(ex).__name__)
            if delivery == "console":
                note = "DEMO: no SMTP configured, the code is printed in the server console"
        elif method == "face":
            note = "Look at the camera: your face is compared with the one you enrolled (experimental factor)"
        return dict(mfa_required=True, method=method, step=entry["idx"] + 1, steps=len(entry["stages"]), delivery=delivery, note=note)

    @app.post("/api/v1/auth/login")
    def login():
        if not ip_limiter.allow("login:" + ip()):
            raise ApiError(429, "too many login attempts from this address")
        d = body()
        email, pw, dev = str(d.get("email", "")).strip().lower(), str(d.get("password", "")), str(d.get("device_id", ""))[:64]
        u = g.con.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        now = time.time()
        with ip_fail_lock:                                         # address lock: repeated unknown-email attempts from one address
            recent = [t for t in ip_fails.get(ip(), []) if t > now - LOCK_SECONDS]
            ip_fails[ip()] = recent
        if len(recent) >= LOCK_AFTER:
            wait = int(recent[0] + LOCK_SECONDS - now) + 1
            ev("login_address_locked", "warning", "blocked", actor="user:" + email, detail=dict(text="Login attempt from an address locked after repeated unknown-email attempts"))
            raise ApiError(423, "too many failed attempts from this address, try again in %d s" % wait)
        if u is None:
            secure.verify_password(pw, DUMMY_HASH)                # similar timing for unknown emails
            with ip_fail_lock:
                ip_fails.setdefault(ip(), []).append(now)
                n_ip = len(ip_fails[ip()])
            if n_ip == LOCK_AFTER:
                ev("multiple_failed_logins", "critical", "blocked", actor="unknown:" + ip(), notify_org=False,
                   detail=dict(text="%d login attempts with unknown emails from one address, address locked for %d s" % (LOCK_AFTER, LOCK_SECONDS)))
            else:
                ev("failed_login", "info", "blocked", actor="user:" + email, detail=dict(text="Login with an unknown email"))
            raise ApiError(401, "invalid email or password")
        if u["locked_until"] > now:
            ev("login_while_locked", "warning", "blocked", actor="user:" + email, org_id=u["org_id"], detail=dict(text="Login attempt while the account is locked"))
            raise ApiError(423, "account temporarily locked after repeated failures, try again in %d s" % (u["locked_until"] - now))
        if not secure.verify_password(pw, u["pw_hash"]):
            n = u["failed_logins"] + 1
            if n >= LOCK_AFTER:
                g.con.execute("UPDATE users SET failed_logins=0, locked_until=? WHERE id=?", (now + LOCK_SECONDS, u["id"]))
                ev("multiple_failed_logins", "critical", "blocked", actor="user:" + email, org_id=u["org_id"], notify_org=True,
                   detail=dict(text="%d unsuccessful login attempts detected, account locked for %d s" % (LOCK_AFTER, LOCK_SECONDS)))
                db.audit(g.con, "user:" + email, "auth.locked", dict(ip=ip()))
            else:
                g.con.execute("UPDATE users SET failed_logins=? WHERE id=?", (n, u["id"]))
                ev("failed_login", "info", "blocked", actor="user:" + email, org_id=u["org_id"], detail=dict(text="Wrong password (%d of %d)" % (n, LOCK_AFTER)))
            raise ApiError(401, "invalid email or password")
        if not u["active"]:
            ev("login_inactive_account", "warning", "blocked", actor="user:" + email, org_id=u["org_id"], detail=dict(text="Correct password but the account is pending or disabled"))
            raise ApiError(403, "this account is not active (pending approval or disabled)")
        if u["org_id"]:                                            # IP allow list of the organisation
            o = g.con.execute("SELECT ip_allowlist FROM orgs WHERE id=?", (u["org_id"],)).fetchone()
            allow = json.loads(o["ip_allowlist"]) if o and o["ip_allowlist"] else []
            if allow and not any(_ip_in(ip(), a) for a in allow):
                ev("login_ip_blocked", "critical", "blocked", actor="user:" + email, org_id=u["org_id"], notify_org=True, detail=dict(text="Login from an address that is not on the allow list"))
                raise ApiError(403, "login from this IP address is not allowed for your organisation")
        fp = sha(dev + "|" + request.headers.get("User-Agent", "")[:120])
        dr = g.con.execute("SELECT * FROM devices WHERE user_id=? AND fingerprint=?", (u["id"], fp)).fetchone()
        if dr is None:
            had = g.con.execute("SELECT 1 FROM devices WHERE user_id=?", (u["id"],)).fetchone() is not None
            approved = 0 if (u["require_device_approval"] and had) else 1
            did = g.con.execute("INSERT INTO devices(user_id, fingerprint, label, approved, first_seen, last_seen, last_ip) VALUES(?,?,?,?,?,?,?)",
                                (u["id"], fp, deps["device_label"](), approved, now, now, ip())).lastrowid
            if had:
                ev("new_device_login", "warning", "blocked" if not approved else "info", actor="user:" + email, org_id=u["org_id"], notify_org=True,
                   detail=dict(text="New device login detected: " + deps["device_label"](), approved=bool(approved)))
            dr = g.con.execute("SELECT * FROM devices WHERE id=?", (did,)).fetchone()
        elif not dr["approved"]:
            ev("login_unapproved_device", "warning", "blocked", actor="user:" + email, org_id=u["org_id"], detail=dict(text="Login from a device that is not approved"))
            raise ApiError(403, "this device is not approved yet, ask an admin")
        if not dr["approved"]:
            raise ApiError(403, "this new device needs admin approval before you can log in")
        g.con.execute("UPDATE devices SET last_seen=?, last_ip=? WHERE id=?", (now, ip(), dr["id"]))
        known = g.con.execute("SELECT 1 FROM user_ips WHERE user_id=? AND ip=?", (u["id"], ip())).fetchone()
        if not known:
            first = g.con.execute("SELECT 1 FROM user_ips WHERE user_id=?", (u["id"],)).fetchone() is None
            g.con.execute("INSERT OR IGNORE INTO user_ips(user_id, ip, first_seen) VALUES(?,?,?)", (u["id"], ip(), now))
            if not first:
                ev("login_new_ip", "warning", "info", actor="user:" + email, org_id=u["org_id"], notify_org=True, detail=dict(text="Login from a new IP address"))
        stages = factors_of(u)
        if stages:
            ch = secrets.token_urlsafe(24)
            entry = dict(user_id=u["id"], expires=now + 300, tries=0, device=dr["id"], code=None, stages=stages, idx=0)
            with ch_lock:
                for k in [k for k, v in challenges.items() if v["expires"] < now]:
                    challenges.pop(k)
                challenges[ch] = entry
            return jsonify(challenge=ch, expires_in_s=300, **start_stage(u, entry))
        return issue_session(u, dr["id"])

    @app.post("/api/v1/auth/mfa/verify")
    def mfa_verify():
        d = body()
        with ch_lock:
            c = challenges.get(str(d.get("challenge", "")))
        if c is None or c["expires"] < time.time():
            raise ApiError(401, "the login step expired, log in again")
        u = g.con.execute("SELECT * FROM users WHERE id=?", (c["user_id"],)).fetchone()
        code, ok = str(d.get("code", "")).strip(), False
        method = c["stages"][c["idx"]]
        if method == "email":
            ok = c["code"] is not None and secrets.compare_digest(c["code"], code)
        elif method == "face":
            probe = secure.face_vector(d.get("embedding"))
            ref = json.loads(secure.unprotect(u["face_vec"])) if u["face_vec"] else None
            ok = probe is not None and ref is not None and secure.face_distance(probe, ref) < secure.FACE_THRESHOLD
        else:
            st = secure.totp_verify(secure.unprotect(u["mfa_secret"]), code, u["mfa_last_step"])
            if st:
                ok = True
                g.con.execute("UPDATE users SET mfa_last_step=? WHERE id=?", (st, u["id"]))
        if not ok:
            c["tries"] += 1
            n = u["failed_logins"] + 1
            g.con.execute("UPDATE users SET failed_logins=? WHERE id=?", (n, u["id"]))
            ev("failed_mfa", "warning", "blocked", actor="user:" + u["email"], org_id=u["org_id"], detail=dict(text="Wrong face" if method == "face" else "Wrong one-time code"))
            if c["tries"] >= 5 or n >= LOCK_AFTER:
                with ch_lock:
                    challenges.pop(str(d.get("challenge")), None)
                g.con.execute("UPDATE users SET failed_logins=0, locked_until=? WHERE id=?", (time.time() + LOCK_SECONDS, u["id"]))
                ev("multiple_failed_logins", "critical", "blocked", actor="user:" + u["email"], org_id=u["org_id"], notify_org=True,
                   detail=dict(text="Too many wrong one-time codes, account locked"))
                raise ApiError(423, "too many wrong codes, account locked")
            raise ApiError(401, "wrong code")
        if c["idx"] + 1 < len(c["stages"]):                      # more factors to go: same challenge, next factor
            c["idx"] += 1
            return jsonify(challenge=str(d.get("challenge")), expires_in_s=int(c["expires"] - time.time()), **start_stage(u, c))
        with ch_lock:
            challenges.pop(str(d.get("challenge")), None)
        return issue_session(u, c["device"])

    @app.post("/api/v1/auth/logout")
    @auth("admin", "viewer", "organization")
    def logout():
        if getattr(g, "user", None) is None:
            raise ApiError(400, "this is an API key, not a login session")
        g.con.execute("UPDATE sessions SET revoked=1 WHERE id=?", (g.user["session_id"],))
        db.audit(g.con, "user:" + g.user["email"], "auth.logout")
        return jsonify(ok=True)

    @app.get("/api/v1/auth/me")
    @auth("admin", "viewer", "organization")
    def me():
        if getattr(g, "user", None) is None:
            return jsonify(kind="api-key", role=g.key["role"], label=g.key["label"])
        u = g.con.execute("SELECT * FROM users WHERE id=?", (g.user["id"],)).fetchone()
        s = g.con.execute("SELECT expires_at, last_seen FROM sessions WHERE id=?", (g.user["session_id"],)).fetchone()
        return jsonify(kind="user", user=user_json(u), session_expires_at=s["expires_at"], idle_timeout_s=SESSION_IDLE_S, risk=risk_for(u["id"]))

    # --- own MFA
    def need_user():
        if getattr(g, "user", None) is None:
            raise ApiError(400, "log in as a user for this (API keys have no account)")
        return g.con.execute("SELECT * FROM users WHERE id=?", (g.user["id"],)).fetchone()

    @app.post("/api/v1/auth/mfa/setup")
    @auth("admin", "viewer", "organization")
    def mfa_setup():
        u = need_user()
        sec = secure.new_totp_secret()
        g.con.execute("UPDATE users SET mfa_secret=?, mfa_method='totp', mfa_enabled=0, mfa_last_step=0 WHERE id=?", (secure.protect(sec), u["id"]))
        return jsonify(secret=sec, otpauth_uri=secure.otpauth_uri(sec, u["email"]),
                       note="Add this key in an authenticator app (Google Authenticator, Microsoft Authenticator, Authy: 'enter a setup key'), then confirm with a code via /auth/mfa/enable.")

    @app.post("/api/v1/auth/mfa/enable")
    @auth("admin", "viewer", "organization")
    def mfa_enable():
        u = need_user()
        d = body()
        if d.get("method") == "email":
            g.con.execute("UPDATE users SET mfa_method='email', mfa_enabled=1 WHERE id=?", (u["id"],))
            db.audit(g.con, "user:" + u["email"], "mfa.enable", dict(method="email"))
            return jsonify(enabled=True, method="email", note="codes are emailed if SMTP is configured, otherwise printed in the server console (demo)")
        if not u["mfa_secret"] or u["mfa_method"] != "totp":
            raise ApiError(400, "call /auth/mfa/setup first")
        st = secure.totp_verify(secure.unprotect(u["mfa_secret"]), str(d.get("code", "")), 0)
        if not st:
            raise ApiError(400, "wrong code")
        g.con.execute("UPDATE users SET mfa_enabled=1, mfa_last_step=? WHERE id=?", (st, u["id"]))
        db.audit(g.con, "user:" + u["email"], "mfa.enable", dict(method="totp"))
        return jsonify(enabled=True, method="totp")

    @app.post("/api/v1/auth/mfa/face/enroll")
    @auth("admin", "viewer", "organization")
    def face_enroll():
        """Experimental second factor: the browser computes a 128-number face descriptor; three captures are averaged and stored (encrypted when a secret key is set). No image ever reaches the server."""
        u = need_user()
        d = body()
        if not secure.verify_password(str(d.get("password", "")), u["pw_hash"]):
            raise ApiError(403, "password is wrong")
        caps = d.get("embeddings")
        if not isinstance(caps, list) or not 3 <= len(caps) <= 5:
            raise ApiError(400, "send 3 to 5 face captures")
        vs = [secure.face_vector(c) for c in caps]
        if any(v is None for v in vs):
            raise ApiError(400, "each capture must be 128 finite numbers")
        mean = [sum(v[i] for v in vs) / len(vs) for i in range(secure.FACE_DIM)]
        if max(secure.face_distance(v, mean) for v in vs) >= secure.FACE_THRESHOLD:
            raise ApiError(400, "the captures do not look like the same face, try again in even light")
        g.con.execute("UPDATE users SET face_vec=? WHERE id=?", (secure.protect(json.dumps(mean)), u["id"]))
        db.audit(g.con, "user:" + u["email"], "mfa.enable", dict(method="face"))
        return jsonify(enabled=True, method="face", also_required=[m for m in factors_of(g.con.execute("SELECT * FROM users WHERE id=?", (u["id"],)).fetchone()) if m != "face"], note="Experimental: a photo of you could fool this factor (no liveness check). Keep the password and the email code factor for real protection.")

    @app.post("/api/v1/auth/mfa/disable")
    @auth("admin", "viewer", "organization")
    def mfa_disable():
        u = need_user()
        if not secure.verify_password(str(body().get("password", "")), u["pw_hash"]):
            raise ApiError(403, "password is wrong")
        g.con.execute("UPDATE users SET mfa_enabled=0, mfa_secret=NULL, mfa_method=NULL, face_vec=NULL WHERE id=?", (u["id"],))
        ev("mfa_disabled", "warning", "info", actor="user:" + u["email"], org_id=u["org_id"], detail=dict(text="MFA was turned off"))
        db.audit(g.con, "user:" + u["email"], "mfa.disable")
        return jsonify(enabled=False)

    @app.get("/api/v1/auth/sessions")
    @auth("admin", "viewer", "organization")
    def my_sessions():
        u = need_user()
        rows = g.con.execute("SELECT id, created_at, last_seen, expires_at, ip, user_agent, revoked FROM sessions WHERE user_id=? ORDER BY id DESC LIMIT 30", (u["id"],)).fetchall()
        return jsonify(sessions=[dict(id=r["id"], created_at=r["created_at"], last_seen=r["last_seen"], expires_at=r["expires_at"], ip=r["ip"], user_agent=r["user_agent"],
                                      active=not r["revoked"] and r["expires_at"] > time.time(), current=r["id"] == g.user["session_id"]) for r in rows])

    @app.post("/api/v1/auth/sessions/<int:sid>/revoke")
    @auth("admin", "viewer", "organization")
    def revoke_my_session(sid):
        u = need_user()
        n = g.con.execute("UPDATE sessions SET revoked=1 WHERE id=? AND user_id=?", (sid, u["id"])).rowcount
        if not n:
            raise ApiError(404, "no such session")
        db.audit(g.con, "user:" + u["email"], "session.revoke", dict(id=sid))
        return jsonify(ok=True)

    # ------------------------------------------------------------------ admin: organisations, users, permissions, devices, sessions
    def _ip_in(addr, rule):
        try:
            return ipaddress.ip_address(addr) in ipaddress.ip_network(rule, strict=False)
        except ValueError:
            return False

    @app.get("/api/v1/security/orgs")
    @auth("admin")
    def orgs_list():
        rows = g.con.execute("SELECT o.*, (SELECT COUNT(*) FROM users u WHERE u.org_id=o.id) users FROM orgs o ORDER BY id").fetchall()
        return jsonify(organizations=[dict(id=r["id"], name=r["name"], users=r["users"], ip_allowlist=json.loads(r["ip_allowlist"]) if r["ip_allowlist"] else [], created_at=r["created_at"]) for r in rows])

    @app.post("/api/v1/security/orgs")
    @auth("admin")
    def org_create():
        d = body()
        name = str(d.get("name", "")).strip()
        if not 2 <= len(name) <= 80:
            raise ApiError(400, "name (2..80 characters) is required")
        al = d.get("ip_allowlist") or []
        if not isinstance(al, list) or any(not isinstance(a, str) for a in al):
            raise ApiError(400, "ip_allowlist must be a list of IP addresses or CIDR ranges")
        for a in al:
            try:
                ipaddress.ip_network(a, strict=False)
            except ValueError:
                raise ApiError(400, "bad address %r" % a)
        try:
            oid = g.con.execute("INSERT INTO orgs(name, ip_allowlist, created_at) VALUES(?,?,?)", (name, json.dumps(al) if al else None, time.time())).lastrowid
        except Exception:
            raise ApiError(409, "organisation name already exists")
        db.audit(g.con, deps["actor"](), "org.create", dict(id=oid, name=name))
        return jsonify(id=oid), 201

    @app.post("/api/v1/security/orgs/<int:oid>/ip-allowlist")
    @auth("admin")
    def org_ips(oid):
        al = body().get("ip_allowlist") or []
        for a in al:
            try:
                ipaddress.ip_network(str(a), strict=False)
            except ValueError:
                raise ApiError(400, "bad address %r" % a)
        if not g.con.execute("UPDATE orgs SET ip_allowlist=? WHERE id=?", (json.dumps(al) if al else None, oid)).rowcount:
            raise ApiError(404, "no such organisation")
        db.audit(g.con, deps["actor"](), "org.ip_allowlist", dict(id=oid, entries=len(al)))
        return jsonify(ok=True)

    @app.get("/api/v1/security/users")
    @auth("admin")
    def users_list():
        return jsonify(users=[user_json(u) | dict(risk=risk_for(u["id"])) for u in g.con.execute("SELECT * FROM users ORDER BY id").fetchall()])

    @app.post("/api/v1/security/users")
    @auth("admin")
    def user_create():
        d = body()
        email, role = str(d.get("email", "")).strip().lower(), d.get("role", "client")
        if not secure.email_ok(email) or role not in ROLES:
            raise ApiError(400, "valid email and role (%s) required" % ", ".join(ROLES))
        pr = secure.password_problem(d.get("password", ""))
        if pr:
            raise ApiError(400, pr)
        oid = d.get("org_id")
        if role != "admin" and not g.con.execute("SELECT 1 FROM orgs WHERE id=?", (oid,)).fetchone():
            raise ApiError(400, "org_id of an existing organisation is required for this role")
        try:
            uid = g.con.execute("INSERT INTO users(email, full_name, pw_hash, role, org_id, active, created_at) VALUES(?,?,?,?,?,1,?)",
                                (email, str(d.get("full_name", ""))[:80], secure.hash_password(d["password"]), role, oid if role != "admin" else None, time.time())).lastrowid
        except Exception:
            raise ApiError(409, "email already registered")
        db.audit(g.con, deps["actor"](), "user.create", dict(id=uid, email=email, role=role))
        return jsonify(id=uid), 201

    def _user_or_404(uid):
        u = g.con.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
        if u is None:
            raise ApiError(404, "no such user")
        return u

    @app.post("/api/v1/security/users/<int:uid>/approve")
    @auth("admin")
    def user_approve(uid):
        u = _user_or_404(uid)
        g.con.execute("UPDATE users SET active=1 WHERE id=?", (uid,))
        db.audit(g.con, deps["actor"](), "user.approve", dict(id=uid, email=u["email"]))
        ev("user_approved", "info", "info", actor=deps["actor"](), target="user " + u["email"], org_id=u["org_id"], detail=dict(text="Account approved"))
        return jsonify(ok=True)

    @app.post("/api/v1/security/users/<int:uid>/disable")
    @auth("admin")
    def user_disable(uid):
        """Emergency access revocation: the account is disabled and every session is ended immediately."""
        u = _user_or_404(uid)
        if getattr(g, "user", None) and g.user["id"] == uid:
            raise ApiError(400, "you cannot disable your own account")
        g.con.execute("UPDATE users SET active=0 WHERE id=?", (uid,))
        n = g.con.execute("UPDATE sessions SET revoked=1 WHERE user_id=? AND revoked=0", (uid,)).rowcount
        db.audit(g.con, deps["actor"](), "user.disable", dict(id=uid, email=u["email"], sessions_ended=n))
        ev("access_revoked", "warning", "info", actor=deps["actor"](), target="user " + u["email"], org_id=u["org_id"], notify_org=True,
           detail=dict(text="Access revoked by an admin (%d session(s) ended)" % n))
        return jsonify(ok=True, sessions_ended=n)

    @app.post("/api/v1/security/users/<int:uid>/enable")
    @auth("admin")
    def user_enable(uid):
        u = _user_or_404(uid)
        g.con.execute("UPDATE users SET active=1 WHERE id=?", (uid,))
        db.audit(g.con, deps["actor"](), "user.enable", dict(id=uid, email=u["email"]))
        return jsonify(ok=True)

    @app.post("/api/v1/security/users/<int:uid>/unlock")
    @auth("admin")
    def user_unlock(uid):
        u = _user_or_404(uid)
        g.con.execute("UPDATE users SET locked_until=0, failed_logins=0 WHERE id=?", (uid,))
        db.audit(g.con, deps["actor"](), "user.unlock", dict(id=uid, email=u["email"]))
        return jsonify(ok=True)

    @app.post("/api/v1/security/users/<int:uid>/role")
    @auth("admin")
    def user_role(uid):
        u = _user_or_404(uid)
        role = body().get("role")
        if role not in ROLES:
            raise ApiError(400, "role must be one of %s" % (ROLES,))
        if role != "admin" and not u["org_id"]:
            raise ApiError(400, "this user has no organisation, so it can only be an admin")
        g.con.execute("UPDATE users SET role=? WHERE id=?", (role, uid))
        g.con.execute("UPDATE sessions SET revoked=1 WHERE user_id=? AND revoked=0", (uid,))     # the old permissions must not live on in a session
        db.audit(g.con, deps["actor"](), "permission.role_change", dict(id=uid, email=u["email"], old=u["role"], new=role))
        ev("permission_change", "warning", "info", actor=deps["actor"](), target="user " + u["email"], org_id=u["org_id"], detail=dict(text="Role changed from %s to %s" % (u["role"], role)))
        return jsonify(ok=True)

    @app.post("/api/v1/security/users/<int:uid>/permissions")
    @auth("admin")
    def user_permissions(uid):
        u = _user_or_404(uid)
        d = body()
        perms = json.loads(u["permissions"] or "{}")
        for k, v in d.items():
            if k not in PERMISSIONS or not isinstance(v, bool):
                raise ApiError(400, "permissions must be booleans from %s" % (PERMISSIONS,))
            perms[k] = v
        g.con.execute("UPDATE users SET permissions=? WHERE id=?", (json.dumps(perms), uid))
        db.audit(g.con, deps["actor"](), "permission.change", dict(id=uid, email=u["email"], permissions=perms))
        ev("permission_change", "info", "info", actor=deps["actor"](), target="user " + u["email"], org_id=u["org_id"], detail=dict(text="Permissions now %s" % json.dumps(perms)))
        return jsonify(ok=True, permissions=perms)

    @app.post("/api/v1/security/users/<int:uid>/require-device-approval")
    @auth("admin")
    def user_require_device(uid):
        _user_or_404(uid)
        g.con.execute("UPDATE users SET require_device_approval=? WHERE id=?", (int(bool(body().get("on", True))), uid))
        db.audit(g.con, deps["actor"](), "user.device_policy", dict(id=uid, on=bool(body().get("on", True))))
        return jsonify(ok=True)

    @app.get("/api/v1/security/devices")
    @auth("admin")
    def devices_list():
        rows = g.con.execute("SELECT d.*, u.email FROM devices d JOIN users u ON u.id=d.user_id ORDER BY d.id DESC LIMIT 200").fetchall()
        return jsonify(devices=[dict(id=r["id"], user=r["email"], label=r["label"], approved=bool(r["approved"]), first_seen=r["first_seen"], last_seen=r["last_seen"], last_ip=r["last_ip"]) for r in rows])

    @app.post("/api/v1/security/devices/<int:did>/<action>")
    @auth("admin")
    def device_action(did, action):
        if action not in ("approve", "revoke"):
            raise ApiError(404, "not found")
        d = g.con.execute("SELECT * FROM devices WHERE id=?", (did,)).fetchone()
        if d is None:
            raise ApiError(404, "no such device")
        g.con.execute("UPDATE devices SET approved=? WHERE id=?", (1 if action == "approve" else 0, did))
        if action == "revoke":
            g.con.execute("UPDATE sessions SET revoked=1 WHERE device_id=? AND revoked=0", (did,))
        db.audit(g.con, deps["actor"](), "device." + action, dict(id=did))
        return jsonify(ok=True)

    @app.get("/api/v1/security/sessions")
    @auth("admin")
    def sessions_all():
        rows = g.con.execute("SELECT s.*, u.email FROM sessions s JOIN users u ON u.id=s.user_id ORDER BY s.id DESC LIMIT 100").fetchall()
        now = time.time()
        return jsonify(sessions=[dict(id=r["id"], user=r["email"], ip=r["ip"], user_agent=r["user_agent"], created_at=r["created_at"], last_seen=r["last_seen"],
                                      active=not r["revoked"] and r["expires_at"] > now and now - r["last_seen"] <= SESSION_IDLE_S) for r in rows])

    @app.post("/api/v1/security/sessions/<int:sid>/revoke")
    @auth("admin")
    def session_revoke(sid):
        if not g.con.execute("UPDATE sessions SET revoked=1 WHERE id=?", (sid,)).rowcount:
            raise ApiError(404, "no such session")
        db.audit(g.con, deps["actor"](), "session.revoke", dict(id=sid))
        return jsonify(ok=True)

    # ------------------------------------------------------------------ alerts, overview, analytics, access log, risk
    def ev_json(r):
        d = dict(id=r["id"], ts=r["ts"], severity=r["severity"], kind=r["kind"], status=r["status"], actor=r["actor"], target=r["target"],
                 org_id=r["org_id"], ip=r["ip"], detail=json.loads(r["detail"]) if r["detail"] else None, acked=bool(r["acked"]))
        d["message"] = alert_text(d)
        return d

    @app.get("/api/v1/security/alerts")
    @auth("admin", "viewer", "organization")
    def alerts():
        try:
            since, limit = int(request.args.get("since", 0)), min(int(request.args.get("limit", 50)), 200)
        except ValueError:
            raise ApiError(400, "since and limit must be integers")
        u = getattr(g, "user", None)
        if u is None or u["role"] == "admin":
            rows = g.con.execute("SELECT * FROM security_events WHERE id>? ORDER BY id DESC LIMIT ?", (since, limit)).fetchall()
        else:                                                   # an organisation sees events about its own data that were marked for notification
            rows = g.con.execute("SELECT * FROM security_events WHERE id>? AND ((org_id=? AND notify_org=1) OR actor=?) ORDER BY id DESC LIMIT ?",
                                 (since, u["org_id"], "user:" + u["email"], limit)).fetchall()
        mx = g.con.execute("SELECT COALESCE(MAX(id),0) m FROM security_events").fetchone()["m"]
        return jsonify(alerts=[ev_json(r) for r in rows], latest_id=mx)

    @app.post("/api/v1/security/alerts/<int:aid>/ack")
    @auth("admin")
    def alert_ack(aid):
        g.con.execute("UPDATE security_events SET acked=1 WHERE id=?", (aid,))
        return jsonify(ok=True)

    def risk_for(uid):
        u = g.con.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
        a, since = "user:" + u["email"], time.time() - 86400
        c = lambda sql, *p: g.con.execute(sql, (a, since) + p).fetchone()[0]
        facts = dict(failed_24h=c("SELECT COUNT(*) FROM security_events WHERE actor=? AND ts>? AND kind IN ('failed_login','failed_mfa')"),
                     blocked_24h=c("SELECT COUNT(*) FROM security_events WHERE actor=? AND ts>? AND status='blocked' AND kind NOT IN ('failed_login','failed_mfa','login_inactive_account','registration_pending')"),
                     locked_24h=c("SELECT COUNT(*) FROM security_events WHERE actor=? AND ts>? AND kind='multiple_failed_logins'") > 0,
                     new_ip_24h=c("SELECT COUNT(*) FROM security_events WHERE actor=? AND ts>? AND kind='login_new_ip'"),
                     new_device_24h=c("SELECT COUNT(*) FROM security_events WHERE actor=? AND ts>? AND kind='new_device_login'"),
                     mfa=bool(u["mfa_enabled"] or u["face_vec"]), role=u["role"])
        score, factors = secure.risk_score(facts)
        return dict(score=score, level="high" if score >= 50 else "medium" if score >= 20 else "low", factors=factors)

    @app.get("/api/v1/security/overview")
    @auth("admin")
    def overview():
        q = lambda sql, *p: g.con.execute(sql, p).fetchone()[0]
        since = time.time() - 86400
        v = db.verify_audit(g.con)
        users = q("SELECT COUNT(*) FROM users")
        mfa = q("SELECT COUNT(*) FROM users WHERE mfa_enabled=1 OR face_vec IS NOT NULL")
        crit = q("SELECT COUNT(*) FROM security_events WHERE ts>? AND severity='critical'", since)
        status = "attention needed" if crit or not v["ok"] else "normal"
        return jsonify(status=status, users=users, organizations=q("SELECT COUNT(*) FROM orgs"), pending_users=q("SELECT COUNT(*) FROM users WHERE active=0"),
                       locked_users=q("SELECT COUNT(*) FROM users WHERE locked_until>?", time.time()), mfa_users=mfa, mfa_coverage=(mfa / users) if users else None,
                       active_sessions=q("SELECT COUNT(*) FROM sessions WHERE revoked=0 AND expires_at>? AND last_seen>?", time.time(), time.time() - SESSION_IDLE_S),
                       devices=q("SELECT COUNT(*) FROM devices"), unapproved_devices=q("SELECT COUNT(*) FROM devices WHERE approved=0"),
                       events_24h=q("SELECT COUNT(*) FROM security_events WHERE ts>?", since), critical_24h=crit,
                       blocked_24h=q("SELECT COUNT(*) FROM security_events WHERE ts>? AND status='blocked'", since),
                       failed_logins_24h=q("SELECT COUNT(*) FROM security_events WHERE ts>? AND kind='failed_login'", since),
                       audit_chain=v, https=request.is_secure or request.headers.get("X-Forwarded-Proto") == "https" or app.config.get("HTTPS", False),
                       session_idle_timeout_s=SESSION_IDLE_S, lockout=dict(after=LOCK_AFTER, seconds=LOCK_SECONDS))

    @app.get("/api/v1/security/analytics")
    @auth("admin")
    def analytics():
        now = time.time()
        rows = g.con.execute("SELECT ts, kind, status, severity, ip, actor FROM security_events WHERE ts>?", (now - 86400,)).fetchall()
        hours = [dict(hours_ago=h, failed_logins=0, blocked=0) for h in range(23, -1, -1)]
        by_kind, ips, actors = {}, {}, {}
        for r in rows:
            h = min(23, int((now - r["ts"]) // 3600))
            slot = hours[23 - h]
            if r["kind"] == "failed_login":
                slot["failed_logins"] += 1
                ips[r["ip"]] = ips.get(r["ip"], 0) + 1
            if r["status"] == "blocked":
                slot["blocked"] += 1
                actors[r["actor"]] = actors.get(r["actor"], 0) + 1
            by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + 1
        top = lambda d: sorted(([k, v] for k, v in d.items()), key=lambda x: -x[1])[:8]
        return jsonify(hourly=hours, events_by_kind=by_kind, top_failed_login_ips=top(ips), top_blocked_actors=top(actors), window="last 24 hours")

    @app.get("/api/v1/security/access-log")
    @auth("admin")
    def access_log():
        rows = g.con.execute("SELECT * FROM security_events WHERE kind IN ('client_data_access','unauthorized_client_data_access','unauthorized_access') ORDER BY id DESC LIMIT 100").fetchall()
        return jsonify(access=[ev_json(r) for r in rows])

    @app.get("/api/v1/security/privacy-status")
    @auth("admin")
    def privacy_status():
        exps = []
        for e in g.con.execute("SELECT id, name, source, config, current_round, org_id FROM experiments ORDER BY id DESC LIMIT 50").fetchall():
            cfg = json.loads(e["config"])
            exps.append(dict(id=e["id"], name=e["name"], org_id=e["org_id"], data_mode=cfg.get("data_mode", "server" if e["source"].startswith("phone-") else "simulated"),
                             privacy=_privacy.summary(cfg.get("dp"), e["current_round"])))
        return jsonify(server=dict(passwords="hashed with scrypt, never stored in clear", api_keys="stored only as SHA-256 hashes",
                                   raw_client_updates="deleted from the database right after each aggregation",
                                   mfa_secrets=secure.encryption_status(), transport=("HTTPS" if request.is_secure or request.headers.get("X-Forwarded-Proto") == "https" or app.config.get("HTTPS") else "plain HTTP (use the HTTPS setup in docs/DEPLOY.md for anything beyond a classroom)"),
                                   per_client_details="hidden from non-admin users unless the 'client_details' permission is granted; every access is logged"),
                       experiments=exps)

    # ------------------------------------------------------------------ audit log: verify and export
    @app.get("/api/v1/security/audit/verify")
    @auth("admin")
    def audit_verify():
        return jsonify(db.verify_audit(g.con))

    def audit_rows(limit=2000):
        return g.con.execute("SELECT id, ts, actor, action, detail FROM audit ORDER BY id DESC LIMIT ?", (limit,)).fetchall()

    @app.get("/api/v1/security/audit.csv")
    @auth("admin")
    def audit_csv():
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["id", "time", "actor", "action", "detail"])
        for r in audit_rows():
            w.writerow([r["id"], time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["ts"])), r["actor"], r["action"], r["detail"] or ""])
        db.audit(g.con, deps["actor"](), "audit.export", dict(format="csv"))
        return app.response_class(buf.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=trustfed_audit_log.csv"})

    def _pdf(title, header, rows, note):
        try:
            from reportlab.lib import colors
            from reportlab.lib.pagesizes import A4, landscape
            from reportlab.lib.styles import getSampleStyleSheet
            from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
        except ImportError:
            raise ApiError(503, "PDF export needs the reportlab package")
        st = getSampleStyleSheet()
        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=landscape(A4), leftMargin=24, rightMargin=24, topMargin=24, bottomMargin=24, title=title)
        cell = lambda t: Paragraph(str(t).replace("&", "&amp;").replace("<", "&lt;")[:300], st["BodyText"])
        data = [header] + [[cell(c) for c in r] for r in rows]
        t = Table(data, repeatRows=1, colWidths=None)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")), ("GRID", (0, 0), (-1, -1), 0.25, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("FONTSIZE", (0, 0), (-1, -1), 7)]))
        doc.build([Paragraph(title, st["Title"]), Paragraph(note, st["BodyText"]), Spacer(1, 8), t])
        return buf.getvalue()

    @app.get("/api/v1/security/audit.pdf")
    @auth("admin")
    def audit_pdf():
        v = db.verify_audit(g.con)
        rows = [[r["id"], time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["ts"])), r["actor"], r["action"], r["detail"] or ""] for r in audit_rows(500)]
        pdf = _pdf("TrustFed audit log", ["ID", "Time", "Actor", "Action", "Detail"], rows,
                   "Newest 500 entries. Hash-chain check: %s (%d chained rows checked, %d older rows without a hash)." % ("OK" if v["ok"] else "FAILED at row %s" % v["first_bad_id"], v["checked"], v["legacy_unchained"]))
        db.audit(g.con, deps["actor"](), "audit.export", dict(format="pdf"))
        return app.response_class(pdf, mimetype="application/pdf", headers={"Content-Disposition": "attachment; filename=trustfed_audit_log.pdf"})

    @app.get("/api/v1/security/incident-report.pdf")
    @auth("admin")
    def incident_pdf():
        rows = [[ev_json(r)["id"], time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["ts"])), r["severity"], r["status"], r["kind"], (r["actor"] or "").replace("user:", ""), r["target"] or "",
                 (json.loads(r["detail"]).get("text", "") if r["detail"] else ""), r["ip"] or ""]
                for r in g.con.execute("SELECT * FROM security_events WHERE severity IN ('warning','critical') OR status='blocked' ORDER BY id DESC LIMIT 300").fetchall()]
        pdf = _pdf("TrustFed security incident report", ["ID", "Time", "Severity", "Status", "Kind", "User", "Target", "What happened", "IP"], rows,
                   "Warnings, critical events and blocked actions (newest 300). Generated from the stored security events; nothing is added by hand.")
        db.audit(g.con, deps["actor"](), "incident_report.export")
        return app.response_class(pdf, mimetype="application/pdf", headers={"Content-Disposition": "attachment; filename=trustfed_incident_report.pdf"})

    return dict(session_row=session_row, scope_ok=scope_ok, client_data_guard=client_data_guard)


def bootstrap_admin(con):
    """Optional first admin account from TRUSTFED_ADMIN_EMAIL / TRUSTFED_ADMIN_PASSWORD (otherwise an admin API key can create users)."""
    email, pw = os.environ.get("TRUSTFED_ADMIN_EMAIL", "").strip().lower(), os.environ.get("TRUSTFED_ADMIN_PASSWORD", "")
    if not email or not secure.email_ok(email) or secure.password_problem(pw):
        return False
    if con.execute("SELECT 1 FROM users WHERE email=?", (email,)).fetchone():
        return False
    con.execute("INSERT INTO users(email, full_name, pw_hash, role, active, created_at) VALUES(?,?,?,?,1,?)", (email, "Admin", secure.hash_password(pw), "admin", time.time()))
    return True
