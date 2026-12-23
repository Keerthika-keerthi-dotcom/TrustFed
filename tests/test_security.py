"""Tests for accounts, organisations, MFA, sessions, lockout, devices, IP rules, alerts, access monitoring and the tamper-evident audit log."""
import json, sqlite3, time
import numpy as np
import pytest
from conftest import ADMIN, H
from trustfed import secure, security_routes, db

PW = "Str0ngPassword1"


def mk_org(client, name="Org A", **kw):
    r = client.post("/api/v1/security/orgs", json=dict(name=name, **kw), headers=H(ADMIN))
    assert r.status_code == 201, r.get_json()
    return r.get_json()["id"]


def mk_user(client, org_id, email, role="organization", pw=PW):
    r = client.post("/api/v1/security/users", json=dict(email=email, password=pw, role=role, org_id=org_id), headers=H(ADMIN))
    assert r.status_code == 201, r.get_json()
    return r.get_json()["id"]


def login(client, email, pw=PW, device="dev1", ua="Mozilla/5.0 (Windows NT 10.0) Chrome/120"):
    return client.post("/api/v1/auth/login", json=dict(email=email, password=pw, device_id=device), headers={"User-Agent": ua})


def token(client, email, **kw):
    r = login(client, email, **kw)
    assert r.status_code == 200, r.get_json()
    return r.get_json()["token"]


def alerts(client, key=ADMIN, **q):
    return client.get("/api/v1/security/alerts", query_string=q, headers=H(key)).get_json()["alerts"]


def kinds(client):
    return [a["kind"] for a in alerts(client, limit=200)]


# ------------------------------------------------------------------ building blocks
def test_password_and_totp_building_blocks():
    h = secure.hash_password(PW)
    assert secure.verify_password(PW, h) and not secure.verify_password("wrong", h) and PW not in h
    assert secure.password_problem("short1") and secure.password_problem("onlyletterslong") and secure.password_problem(PW) is None
    sec = "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ"                           # RFC 6238 test secret ("12345678901234567890"), T = 59 s
    assert secure.totp_code(sec, 59 // 30) == "287082"
    st = secure.totp_verify(sec, secure.totp_code(sec))
    assert st and secure.totp_verify(sec, secure.totp_code(sec), last_step=st) is None      # replay of the same code is refused
    assert secure.totp_verify(sec, "12345") is None and secure.totp_verify(sec, "abcdef") is None
    assert secure.email_ok("a@b.co") and not secure.email_ok("nope")
    score, fac = secure.risk_score(dict(failed_24h=2, mfa=False, role="admin"))
    assert score == 12 + 10 + 10 and {f["factor"] for f in fac} == {"failed logins (24 h)", "MFA not enabled", "elevated role (admin) without MFA"}
    assert secure.risk_score(dict(mfa=True))[0] == 0


def test_secret_protection_modes(monkeypatch):
    monkeypatch.delenv("TRUSTFED_SECRET_KEY", raising=False)
    assert secure.protect("ABC").startswith("plain:") and secure.unprotect(secure.protect("ABC")) == "ABC" and not secure.encryption_status()["enabled"]
    pytest.importorskip("cryptography")
    monkeypatch.setenv("TRUSTFED_SECRET_KEY", "k" * 20)
    p = secure.protect("ABC")
    assert p.startswith("enc:") and "ABC" not in p and secure.unprotect(p) == "ABC" and secure.encryption_status()["enabled"]


# ------------------------------------------------------------------ registration, login, approval
def test_register_approve_login(client):
    assert client.post("/api/v1/auth/register", json=dict(email="x", password=PW, organization="Org A")).status_code == 400
    assert client.post("/api/v1/auth/register", json=dict(email="a@org.com", password="short", organization="Org A")).status_code == 400
    r = client.post("/api/v1/auth/register", json=dict(email="a@org.com", password=PW, organization="Org A", full_name="A"))
    assert r.status_code == 201 and r.get_json()["status"] == "pending" and r.get_json()["role"] == "organization"
    assert client.post("/api/v1/auth/register", json=dict(email="a@org.com", password=PW, organization="Org A")).status_code == 409
    assert login(client, "a@org.com").status_code == 403                                    # pending
    uid = [u for u in client.get("/api/v1/security/users", headers=H(ADMIN)).get_json()["users"] if u["email"] == "a@org.com"][0]["id"]
    assert client.post("/api/v1/security/users/%d/approve" % uid, headers=H(ADMIN)).status_code == 200
    t = token(client, "a@org.com")
    me = client.get("/api/v1/auth/me", headers=H(t)).get_json()
    assert me["user"]["email"] == "a@org.com" and me["user"]["role"] == "organization" and me["risk"]["level"] == "low"
    r2 = client.post("/api/v1/auth/register", json=dict(email="b@org.com", password=PW, organization="Org A"))
    assert r2.get_json()["role"] == "client"                                                # later registrants of an existing organisation are clients
    assert "registration_pending" in kinds(client)


def test_wrong_credentials_are_generic(client):
    o = mk_org(client)
    mk_user(client, o, "a@org.com")
    a = login(client, "a@org.com", pw="WrongPassword1")
    b = login(client, "nobody@org.com")
    assert a.status_code == b.status_code == 401 and a.get_json() == b.get_json()          # no hint whether the email exists


def test_lockout_after_five_failures_and_alert(client):
    o = mk_org(client)
    uid = mk_user(client, o, "a@org.com")
    for i in range(4):
        assert login(client, "a@org.com", pw="WrongPassword1").status_code == 401
    r = login(client, "a@org.com", pw="WrongPassword1")                                     # 5th failure locks
    assert r.status_code == 401
    r = login(client, "a@org.com")                                                          # even the right password is refused now
    assert r.status_code == 423
    al = [a for a in alerts(client, limit=200) if a["kind"] == "multiple_failed_logins"]
    assert al and al[0]["severity"] == "critical" and al[0]["status"] == "blocked" and "5 unsuccessful login attempts" in al[0]["detail"]["text"]
    assert "SECURITY ALERT!" in al[0]["message"] and "Status: BLOCKED" in al[0]["message"] and "Admin has been notified." in al[0]["message"]
    risk = [u for u in client.get("/api/v1/security/users", headers=H(ADMIN)).get_json()["users"] if u["id"] == uid][0]["risk"]
    assert risk["score"] >= 40 and risk["level"] in ("medium", "high")
    assert client.post("/api/v1/security/users/%d/unlock" % uid, headers=H(ADMIN)).status_code == 200
    assert login(client, "a@org.com").status_code == 200


# ------------------------------------------------------------------ organisation isolation and privacy-protected client data
def new_exp(client, org_id=None, n=4):
    r = client.post("/api/v1/experiments", json=dict(name="e", n_clients=n, param_dim=8, config=dict(warmup=1), org_id=org_id), headers=H(ADMIN))
    assert r.status_code == 201, r.get_json()
    eid = r.get_json()["id"]
    keys = [c["api_key"] for c in client.post("/api/v1/experiments/%d/clients" % eid, json={}, headers=H(ADMIN)).get_json()["clients"]]
    return eid, keys


def do_round(client, eid, keys, rnd):
    rng = np.random.default_rng(rnd)
    from trustfed.api import enc
    for i, k in enumerate(keys):
        d = np.ones(8) + rng.normal(size=8) * 0.1
        assert client.post("/api/v1/experiments/%d/updates" % eid, json=dict(round=rnd, n_samples=10, update=enc(d)), headers=H(k)).status_code == 201
    assert client.post("/api/v1/experiments/%d/aggregate" % eid, headers=H(ADMIN)).status_code == 200


def test_organisation_isolation(client):
    a, b = mk_org(client, "Org A"), mk_org(client, "Org B")
    mk_user(client, a, "a@a.com")
    mk_user(client, b, "b@b.com")
    eid, _ = new_exp(client, a)
    ta, tb = token(client, "a@a.com"), token(client, "b@b.com")
    assert [e["id"] for e in client.get("/api/v1/experiments", headers=H(ta)).get_json()["experiments"]] == [eid]
    assert client.get("/api/v1/experiments", headers=H(tb)).get_json()["experiments"] == []
    assert client.get("/api/v1/experiments/%d" % eid, headers=H(ta)).status_code == 200
    r = client.get("/api/v1/experiments/%d" % eid, headers=H(tb))
    assert r.status_code == 403
    blocked = [x for x in alerts(client, limit=200) if x["kind"] == "unauthorized_access"]
    assert blocked and blocked[0]["status"] == "blocked" and blocked[0]["actor"] == "user:b@b.com" and blocked[0]["org_id"] == a
    assert [x["kind"] for x in alerts(client, ta)] == ["unauthorized_access"]              # Org A is told someone else tried to open its experiment
    assert alerts(client, tb) == [] or all(x["actor"] == "user:b@b.com" for x in alerts(client, tb))
    assert client.get("/api/v1/security/users", headers=H(tb)).status_code == 403          # admin-only areas
    assert client.get("/api/v1/security/overview", headers=H(ta)).status_code == 403


def test_client_details_are_privacy_protected_and_access_is_monitored(client):
    a = mk_org(client, "Org A")
    uid = mk_user(client, a, "a@a.com")
    eid, keys = new_exp(client, a)
    do_round(client, eid, keys, 0)
    n0 = len(alerts(client, limit=200))
    for r in range(1, 3):                                                                   # ordinary model updates and aggregation never create security alerts
        do_round(client, eid, keys, r)
    assert len(alerts(client, limit=200)) == n0
    ta = token(client, "a@a.com")
    n1 = len(alerts(client, limit=200))
    assert client.get("/api/v1/experiments/%d/rounds" % eid, headers=H(ta)).status_code == 200      # aggregated metrics are fine
    assert client.get("/api/v1/experiments/%d/detection" % eid, headers=H(ta)).status_code == 200
    assert len(alerts(client, limit=200)) == n1
    for path in ("clients/status", "clients/1/history", "explain", "activity"):
        assert client.get("/api/v1/experiments/%d/%s" % (eid, path), headers=H(ta)).status_code == 403
    deny = [x for x in alerts(client, limit=200) if x["kind"] == "unauthorized_client_data_access"]
    assert len(deny) == 4 and all(x["status"] == "blocked" for x in deny)
    # grant the permission: access works and is logged once per 5 minutes per view
    assert client.post("/api/v1/security/users/%d/permissions" % uid, json=dict(client_details=True), headers=H(ADMIN)).status_code == 200
    assert client.get("/api/v1/experiments/%d/clients/status" % eid, headers=H(ta)).status_code == 200
    assert client.get("/api/v1/experiments/%d/clients/status" % eid, headers=H(ta)).status_code == 200
    allowed = [x for x in alerts(client, limit=200) if x["kind"] == "client_data_access" and x["actor"] == "user:a@a.com"]
    assert len(allowed) == 1 and allowed[0]["status"] == "allowed"
    # revoke it again
    client.post("/api/v1/security/users/%d/permissions" % uid, json=dict(client_details=False), headers=H(ADMIN))
    assert client.get("/api/v1/experiments/%d/clients/1/history" % eid, headers=H(ta)).status_code == 403
    # an admin reading client details is logged and the organisation is notified
    assert client.get("/api/v1/experiments/%d/clients/status" % eid, headers=H(ADMIN)).status_code == 200
    seen = [x for x in alerts(client, ta, limit=100) if x["kind"] == "client_data_access"]
    assert seen and seen[0]["actor"].startswith("admin:")
    assert client.post("/api/v1/security/users/%d/permissions" % uid, json=dict(bogus=True), headers=H(ADMIN)).status_code == 400
    log = client.get("/api/v1/security/access-log", headers=H(ADMIN)).get_json()["access"]
    assert {x["status"] for x in log} == {"allowed", "blocked"}


def test_flagged_client_raises_abnormal_activity_alert(app):
    con = db.connect(app.config["DB_PATH"])
    con.execute("INSERT INTO experiments(name, source, n_clients, param_dim, config, status, created_at) VALUES('x','api',4,2,'{}','open',0)")
    db.flag_transitions(con, 1, 5, [2], [], [0.9, 0.8, 0.05, 0.9])
    db.flag_transitions(con, 1, 6, [2], [2], [0.9, 0.8, 0.04, 0.9])                       # still flagged: no second alert
    ev = con.execute("SELECT kind, detail FROM security_events").fetchall()
    assert [e["kind"] for e in ev] == ["abnormal_client_activity"] and "client 2 flagged" in json.loads(ev[0]["detail"])["text"]


# ------------------------------------------------------------------ MFA
def test_totp_mfa_flow(client):
    o = mk_org(client)
    mk_user(client, o, "a@a.com")
    t = token(client, "a@a.com")
    s = client.post("/api/v1/auth/mfa/setup", headers=H(t)).get_json()
    assert client.post("/api/v1/auth/mfa/enable", json=dict(code="000000"), headers=H(t)).status_code == 400
    assert client.post("/api/v1/auth/mfa/enable", json=dict(code=secure.totp_code(s["secret"])), headers=H(t)).status_code == 200
    r = login(client, "a@a.com").get_json()
    assert r["mfa_required"] and r["method"] == "totp" and "token" not in r
    assert client.post("/api/v1/auth/mfa/verify", json=dict(challenge=r["challenge"], code="123456"), headers={}).status_code == 401
    nxt = secure.totp_code(s["secret"], int(time.time() // 30) + 1)                         # the code used to enable MFA is burned (replay protection)
    ok = client.post("/api/v1/auth/mfa/verify", json=dict(challenge=r["challenge"], code=nxt))
    assert ok.status_code == 200 and ok.get_json()["token"].startswith("tfs_")
    r2 = login(client, "a@a.com").get_json()                                               # the same code cannot be used twice
    assert client.post("/api/v1/auth/mfa/verify", json=dict(challenge=r2["challenge"], code=nxt)).status_code == 401
    assert "failed_mfa" in kinds(client)
    assert client.post("/api/v1/auth/mfa/disable", json=dict(password="nope"), headers=H(ok.get_json()["token"])).status_code == 403
    assert client.post("/api/v1/auth/mfa/disable", json=dict(password=PW), headers=H(ok.get_json()["token"])).status_code == 200
    assert login(client, "a@a.com").get_json()["token"]


def test_email_otp_demo_mode(client, monkeypatch):
    sent = {}
    monkeypatch.setattr(secure, "send_email_otp", lambda to, code: sent.update(to=to, code=code) or "console")
    o = mk_org(client)
    mk_user(client, o, "a@a.com")
    t = token(client, "a@a.com")
    assert client.post("/api/v1/auth/mfa/enable", json=dict(method="email"), headers=H(t)).status_code == 200
    r = login(client, "a@a.com").get_json()
    assert r["mfa_required"] and r["method"] == "email" and r["delivery"] == "console" and "DEMO" in r["note"] and sent["to"] == "a@a.com"
    assert client.post("/api/v1/auth/mfa/verify", json=dict(challenge=r["challenge"], code="000000")).status_code in (401, 423)
    r = login(client, "a@a.com").get_json()
    assert client.post("/api/v1/auth/mfa/verify", json=dict(challenge=r["challenge"], code=sent["code"])).status_code == 200


# ------------------------------------------------------------------ sessions
def test_session_idle_expiry_logout_and_revoke(client, app, monkeypatch):
    o = mk_org(client)
    uid = mk_user(client, o, "a@a.com")
    t = token(client, "a@a.com")
    assert client.get("/api/v1/auth/me", headers=H(t)).status_code == 200
    con = db.connect(app.config["DB_PATH"])
    con.execute("UPDATE sessions SET last_seen=? WHERE user_id=?", (time.time() - security_routes.SESSION_IDLE_S - 5, uid))   # idle too long
    assert client.get("/api/v1/auth/me", headers=H(t)).status_code == 401
    t2 = token(client, "a@a.com")
    assert client.post("/api/v1/auth/logout", headers=H(t2)).status_code == 200
    assert client.get("/api/v1/auth/me", headers=H(t2)).status_code == 401
    t3, t4 = token(client, "a@a.com"), token(client, "a@a.com", device="dev1")
    sess = client.get("/api/v1/auth/sessions", headers=H(t3)).get_json()["sessions"]
    other = [s for s in sess if not s["current"] and s["active"]][0]
    assert client.post("/api/v1/auth/sessions/%d/revoke" % other["id"], headers=H(t3)).status_code == 200
    assert client.get("/api/v1/auth/me", headers=H(t4)).status_code == 401 and client.get("/api/v1/auth/me", headers=H(t3)).status_code == 200
    assert any(s["user"] == "a@a.com" for s in client.get("/api/v1/security/sessions", headers=H(ADMIN)).get_json()["sessions"])
    # emergency revocation ends every session at once and blocks new logins
    assert client.post("/api/v1/security/users/%d/disable" % uid, headers=H(ADMIN)).get_json()["sessions_ended"] >= 1
    assert client.get("/api/v1/auth/me", headers=H(t3)).status_code == 401 and login(client, "a@a.com").status_code == 403
    assert "access_revoked" in kinds(client)
    assert client.post("/api/v1/security/users/%d/enable" % uid, headers=H(ADMIN)).status_code == 200 and login(client, "a@a.com").status_code == 200


def test_api_keys_still_work_and_are_not_users(client):
    assert client.get("/api/v1/experiments", headers=H(ADMIN)).status_code == 200
    assert client.get("/api/v1/auth/me", headers=H(ADMIN)).get_json()["kind"] == "api-key"
    assert client.get("/api/v1/auth/sessions", headers=H(ADMIN)).status_code == 400
    assert client.get("/api/v1/experiments", headers=H("tfs_notasession")).status_code == 401


# ------------------------------------------------------------------ devices and IP rules
def test_new_device_alert_and_device_approval(client):
    o = mk_org(client)
    uid = mk_user(client, o, "a@a.com")
    assert login(client, "a@a.com", device="laptop").status_code == 200                    # the first device is registered silently
    assert "new_device_login" not in kinds(client)
    assert login(client, "a@a.com", device="phone", ua="Mozilla/5.0 (Linux; Android 13; CPH2481) Chrome/124 Mobile").status_code == 200
    nd = [a for a in alerts(client, limit=100) if a["kind"] == "new_device_login"]
    assert nd and "Android CPH2481" in nd[0]["detail"]["text"]
    client.post("/api/v1/security/users/%d/require-device-approval" % uid, json=dict(on=True), headers=H(ADMIN))
    r = login(client, "a@a.com", device="stranger")
    assert r.status_code == 403
    dev = [d for d in client.get("/api/v1/security/devices", headers=H(ADMIN)).get_json()["devices"] if not d["approved"]]
    assert len(dev) == 1
    assert login(client, "a@a.com", device="stranger").status_code == 403                  # still blocked until approved
    assert client.post("/api/v1/security/devices/%d/approve" % dev[0]["id"], headers=H(ADMIN)).status_code == 200
    assert login(client, "a@a.com", device="stranger").status_code == 200
    assert client.post("/api/v1/security/devices/%d/revoke" % dev[0]["id"], headers=H(ADMIN)).status_code == 200
    assert login(client, "a@a.com", device="stranger").status_code == 403


def test_ip_allow_list_blocks_logins(client):
    o = mk_org(client, ip_allowlist=["10.9.9.9"])
    mk_user(client, o, "a@a.com")
    r = login(client, "a@a.com")
    assert r.status_code == 403 and "login_ip_blocked" in kinds(client)
    assert client.post("/api/v1/security/orgs/%d/ip-allowlist" % o, json=dict(ip_allowlist=["127.0.0.0/8"]), headers=H(ADMIN)).status_code == 200
    assert login(client, "a@a.com").status_code == 200
    assert client.post("/api/v1/security/orgs/%d/ip-allowlist" % o, json=dict(ip_allowlist=["not-an-ip"]), headers=H(ADMIN)).status_code == 400


def test_new_ip_alert(client, app):
    o = mk_org(client)
    mk_user(client, o, "a@a.com")
    assert login(client, "a@a.com").status_code == 200 and "login_new_ip" not in kinds(client)
    r = client.post("/api/v1/auth/login", json=dict(email="a@a.com", password=PW, device_id="dev1"),
                    headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0) Chrome/120"}, environ_overrides={"REMOTE_ADDR": "203.0.113.7"})
    assert r.status_code == 200 and "login_new_ip" in kinds(client)


# ------------------------------------------------------------------ audit chain, exports, dashboards
def test_audit_log_is_tamper_evident(client, app):
    o = mk_org(client)
    mk_user(client, o, "a@a.com")
    login(client, "a@a.com")
    v = client.get("/api/v1/security/audit/verify", headers=H(ADMIN)).get_json()
    assert v["ok"] and v["checked"] >= 3
    con = sqlite3.connect(app.config["DB_PATH"])
    rid = con.execute("SELECT id FROM audit ORDER BY id LIMIT 1 OFFSET 1").fetchone()[0]
    con.execute("UPDATE audit SET action='nothing.happened' WHERE id=?", (rid,))
    con.commit()
    v = client.get("/api/v1/security/audit/verify", headers=H(ADMIN)).get_json()
    assert not v["ok"] and v["first_bad_id"] == rid
    con.execute("UPDATE audit SET action=(SELECT action FROM audit WHERE id=%d) WHERE id=%d" % (rid + 1, rid))          # undo is not possible: wrong value
    con.close()


def test_audit_deletion_is_detected(client, app):
    o = mk_org(client)
    mk_user(client, o, "a@a.com")
    login(client, "a@a.com")
    login(client, "a@a.com", device="d2")
    assert client.get("/api/v1/security/audit/verify", headers=H(ADMIN)).get_json()["ok"]
    con = sqlite3.connect(app.config["DB_PATH"])
    con.execute("DELETE FROM audit WHERE id=(SELECT id FROM audit ORDER BY id LIMIT 1 OFFSET 1)")
    con.commit()
    con.close()
    assert not client.get("/api/v1/security/audit/verify", headers=H(ADMIN)).get_json()["ok"]


def test_exports_and_dashboard_endpoints(client):
    o = mk_org(client)
    mk_user(client, o, "a@a.com")
    login(client, "a@a.com", pw="WrongPassword1")
    csv = client.get("/api/v1/security/audit.csv", headers=H(ADMIN))
    assert csv.status_code == 200 and csv.mimetype == "text/csv" and b"org.create" in csv.data and b"user.create" in csv.data
    pytest.importorskip("reportlab")
    for path in ("audit.pdf", "incident-report.pdf"):
        r = client.get("/api/v1/security/" + path, headers=H(ADMIN))
        assert r.status_code == 200 and r.data[:4] == b"%PDF"
    ov = client.get("/api/v1/security/overview", headers=H(ADMIN)).get_json()
    assert ov["users"] == 1 and ov["organizations"] == 1 and ov["audit_chain"]["ok"] and ov["failed_logins_24h"] == 1 and ov["lockout"]["after"] == 5
    an = client.get("/api/v1/security/analytics", headers=H(ADMIN)).get_json()
    assert len(an["hourly"]) == 24 and sum(h["failed_logins"] for h in an["hourly"]) == 1 and an["events_by_kind"]["failed_login"] == 1
    ps = client.get("/api/v1/security/privacy-status", headers=H(ADMIN)).get_json()
    assert "hashed with scrypt" in ps["server"]["passwords"] and "mfa_secrets" in ps["server"]
    assert client.get("/api/v1/security/orgs", headers=H(ADMIN)).get_json()["organizations"][0]["users"] == 1
    t = token(client, "a@a.com")
    for path in ("audit.csv", "audit.pdf", "incident-report.pdf", "overview", "analytics", "access-log", "privacy-status", "users", "devices", "sessions"):
        assert client.get("/api/v1/security/" + path, headers=H(t)).status_code == 403, path


def test_organisation_user_can_create_own_phone_experiment(client):
    pytest.importorskip("sklearn")
    a, b = mk_org(client, "Org A"), mk_org(client, "Org B")
    mk_user(client, a, "a@a.com")
    mk_user(client, b, "b@b.com", role="viewer")
    ta, tb = token(client, "a@a.com"), token(client, "b@b.com")
    r = client.post("/api/v1/phone/experiments", json=dict(n_clients=3, dataset="breast-cancer", org_id=b), headers=H(ta))
    assert r.status_code == 201                                                              # org_id in the request is ignored: it is always the caller's own
    eid = r.get_json()["id"]
    assert client.get("/api/v1/experiments/%d" % eid, headers=H(ta)).status_code == 200
    assert client.get("/api/v1/experiments/%d" % eid, headers=H(tb)).status_code == 403
    assert client.post("/api/v1/phone/experiments", json=dict(n_clients=3), headers=H(tb)).status_code == 403      # viewers cannot create


def test_bootstrap_admin_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("TRUSTFED_ADMIN_EMAIL", "boss@example.com")
    monkeypatch.setenv("TRUSTFED_ADMIN_PASSWORD", PW)
    from trustfed.api import create_app
    app = create_app(str(tmp_path / "b.db"), admin_key=ADMIN, rate_per_minute=100000)
    c = app.test_client()
    r = login(c, "boss@example.com")
    assert r.status_code == 200 and r.get_json()["user"]["role"] == "admin"
    assert c.get("/api/v1/security/overview", headers=H(r.get_json()["token"])).status_code == 200


def test_unknown_email_attempts_lock_the_address(client):
    o = mk_org(client)
    mk_user(client, o, "a@a.com")
    for i in range(5):
        assert login(client, "nobody%d@x.com" % i).status_code == 401
    r = login(client, "other@x.com")                          # any email from this address is now refused, real or not
    assert r.status_code == 423 and "try again in" in r.get_json()["error"]
    assert login(client, "a@a.com").status_code == 423
    al = alerts(client, limit=200)
    assert any(a["kind"] == "multiple_failed_logins" and "unknown emails" in a["detail"]["text"] for a in al) and "login_address_locked" in [a["kind"] for a in al]


# ------------------------------------------------------------------ experimental face factor
def vec(seed, jitter=0.0):
    import random
    r = random.Random(seed)
    j = random.Random(seed * 7 + 1)
    return [r.uniform(-0.3, 0.3) + j.uniform(-jitter, jitter) for _ in range(128)]


def test_face_factor_enrol_and_login(client):
    o = mk_org(client)
    mk_user(client, o, "a@a.com")
    t = token(client, "a@a.com")
    caps = [vec(1, 0.01) for _ in range(3)]
    assert client.post("/api/v1/auth/mfa/face/enroll", json=dict(password="nope", embeddings=caps), headers=H(t)).status_code == 403
    assert client.post("/api/v1/auth/mfa/face/enroll", json=dict(password=PW, embeddings=caps[:2]), headers=H(t)).status_code == 400
    assert client.post("/api/v1/auth/mfa/face/enroll", json=dict(password=PW, embeddings=[[0] * 5] * 3), headers=H(t)).status_code == 400
    assert client.post("/api/v1/auth/mfa/face/enroll", json=dict(password=PW, embeddings=[vec(1), vec(2), vec(3)]), headers=H(t)).status_code == 400   # not one face
    r = client.post("/api/v1/auth/mfa/face/enroll", json=dict(password=PW, embeddings=caps), headers=H(t))
    assert r.status_code == 200 and "photo" in r.get_json()["note"]
    ch = login(client, "a@a.com").get_json()
    assert ch["mfa_required"] and ch["method"] == "face" and "token" not in ch
    assert client.post("/api/v1/auth/mfa/verify", json=dict(challenge=ch["challenge"], embedding=vec(99))).status_code == 401      # someone else's face
    assert client.post("/api/v1/auth/mfa/verify", json=dict(challenge=ch["challenge"], embedding=[0] * 3)).status_code == 401       # malformed
    ok = client.post("/api/v1/auth/mfa/verify", json=dict(challenge=ch["challenge"], embedding=vec(1, 0.02)))                       # same face, new capture
    assert ok.status_code == 200 and ok.get_json()["token"].startswith("tfs_")
    assert "failed_mfa" in kinds(client)
    assert client.post("/api/v1/auth/mfa/disable", json=dict(password=PW), headers=H(ok.get_json()["token"])).status_code == 200
    assert login(client, "a@a.com").get_json()["token"]


def test_face_page_and_csp(client):
    r = client.get("/face")
    assert r.status_code == 200 and b"Face factor" in r.data
    assert "cdn.jsdelivr.net" in r.headers["Content-Security-Policy"]
    assert "cdn.jsdelivr.net" not in client.get("/").headers["Content-Security-Policy"]          # the relaxed policy is only for this page


def test_password_then_email_code_then_face(client, monkeypatch):
    sent = {}
    monkeypatch.setattr(secure, "send_email_otp", lambda to, code: sent.update(code=code) or "console")
    o = mk_org(client)
    mk_user(client, o, "a@a.com")
    t = token(client, "a@a.com")
    caps = [vec(5, 0.01) for _ in range(3)]
    r = client.post("/api/v1/auth/mfa/face/enroll", json=dict(password=PW, embeddings=caps), headers=H(t))
    assert r.status_code == 200 and r.get_json()["also_required"] == []
    assert client.post("/api/v1/auth/mfa/enable", json=dict(method="email"), headers=H(t)).status_code == 200      # email code does NOT replace the face
    me = client.get("/api/v1/auth/me", headers=H(t)).get_json()["user"]
    assert me["factors"] == ["email", "face"] and me["face_enabled"]
    r = login(client, "a@a.com").get_json()
    assert r["method"] == "email" and r["step"] == 1 and r["steps"] == 2 and "token" not in r
    ch = r["challenge"]
    r = client.post("/api/v1/auth/mfa/verify", json=dict(challenge=ch, code=sent["code"])).get_json()                # code ok -> face is asked next
    assert r["mfa_required"] and r["method"] == "face" and r["step"] == 2 and r["challenge"] == ch and "token" not in r
    assert client.post("/api/v1/auth/mfa/verify", json=dict(challenge=ch, embedding=vec(77))).status_code == 401      # wrong face: still no session
    ok = client.post("/api/v1/auth/mfa/verify", json=dict(challenge=ch, embedding=vec(5, 0.02)))
    assert ok.status_code == 200 and ok.get_json()["token"].startswith("tfs_")
    # the face alone is not enough: a stolen challenge cannot skip the email step
    r = login(client, "a@a.com").get_json()
    assert client.post("/api/v1/auth/mfa/verify", json=dict(challenge=r["challenge"], embedding=vec(5, 0.02))).status_code == 401


def test_old_face_only_accounts_are_migrated(tmp_path):
    import sqlite3
    from trustfed.api import create_app
    path = str(tmp_path / "old.db")
    app = create_app(path, admin_key=ADMIN, rate_per_minute=100000)
    c = app.test_client()
    o = mk_org(c)
    mk_user(c, o, "a@a.com")
    con = sqlite3.connect(path)
    con.execute("UPDATE users SET mfa_method='face', mfa_enabled=1, mfa_secret='plain:[0.1]'")       # how v8 stored it
    con.commit(); con.close()
    app2 = create_app(path, admin_key=ADMIN, rate_per_minute=100000)
    con = sqlite3.connect(path)
    row = con.execute("SELECT face_vec, mfa_method, mfa_enabled FROM users").fetchone()
    assert row == ("plain:[0.1]", None, 0)
