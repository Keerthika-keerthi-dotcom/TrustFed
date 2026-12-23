"""Flask API (v1). Roles: admin (everything), client (own model/update endpoints), viewer (read only)."""
from __future__ import annotations
import base64, binascii, csv, hmac, io, json, os, time
from functools import wraps
import numpy as np
from flask import Flask, g, jsonify, request, send_from_directory
from . import db, security
from .engine import TrustEngine, aggregate, validate_config
from .live import LiveError, LiveSim
from . import phone
from . import datasets as dsets, attacks as atk, privacy, benchmark, secure, security_routes
from .metrics import detection
from .explain import explain_round
from .compare import compare as compare_summaries, summarise
from . import report as report_mod

MAX_PARAMS = 2_000_000
MAX_CLIENTS = 200
ONLINE_WINDOW_S = 15.0        # a client counts as online if it called the API within this many seconds
START = time.time()


def enc(a: np.ndarray) -> str:
    return base64.b64encode(np.asarray(a, dtype="<f4").tobytes()).decode()


def dec(s: str, dim: int) -> np.ndarray:
    try:
        raw = base64.b64decode(s, validate=True)
    except (binascii.Error, ValueError, TypeError):
        raise ApiError(400, "payload is not valid base64")
    if len(raw) != dim * 4:
        raise ApiError(400, "payload must be %d float32 values (%d bytes), got %d bytes" % (dim, dim * 4, len(raw)))
    a = np.frombuffer(raw, dtype="<f4").astype(np.float64)
    if not np.all(np.isfinite(a)):
        raise ApiError(400, "payload contains NaN or inf")
    return a


class ApiError(Exception):
    def __init__(self, code, msg):
        self.code, self.msg = code, msg


def create_app(db_path: str = "trustfed.db", admin_key: str | None = None, rate_per_minute: int = 600,
               max_body_mb: int = 16) -> Flask:
    app = Flask(__name__, static_folder=os.path.join(os.path.dirname(__file__), "static"), static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = max_body_mb * 1024 * 1024
    app.config["DB_PATH"] = db_path
    app.config.setdefault("ONLINE_WINDOW_S", float(os.environ.get("TRUSTFED_ONLINE_WINDOW_S", ONLINE_WINDOW_S)))
    app.config["HTTPS"] = os.environ.get("TRUSTFED_HTTPS", "") == "1"          # set when a TLS proxy sits in front: adds HSTS
    if os.environ.get("TRUSTFED_BEHIND_PROXY", "") == "1":                    # trust one proxy hop for scheme/host headers
        from werkzeug.middleware.proxy_fix import ProxyFix
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)
    db.init(db_path)
    limiter = security.RateLimiter(rate_per_minute)
    ip_limiter = security.RateLimiter(30)                    # login / registration attempts per address
    stats = {"requests": 0, "errors": 0, "aggregations": 0, "updates": 0}

    boot = db.connect(db_path)
    if admin_key is None:
        admin_key = os.environ.get("TRUSTFED_ADMIN_KEY")
    generated = False
    if not admin_key:
        has_admin = boot.execute("SELECT 1 FROM api_keys WHERE role='admin' AND revoked=0").fetchone()
        if not has_admin:
            admin_key, generated = security.new_key(), True
    if admin_key:
        boot.execute("INSERT OR IGNORE INTO api_keys(key_hash, role, label, created_at) VALUES(?,?,?,?)",
                     (security.hash_key(admin_key), "admin", "bootstrap-admin", time.time()))
    security_routes.bootstrap_admin(boot)
    boot.close()
    app.config["GENERATED_ADMIN_KEY"] = admin_key if generated else None

    @app.before_request
    def _open():
        g.con = db.connect(db_path)
        g.key = None
        g.user = None
        stats["requests"] += 1

    @app.teardown_request
    def _close(exc):
        con = g.pop("con", None)
        if con is not None:
            con.close()

    @app.errorhandler(ApiError)
    def _api_error(e):
        stats["errors"] += 1
        return jsonify(error=e.msg), e.code

    @app.errorhandler(413)
    def _too_big(e):
        return jsonify(error="request body too large"), 413

    @app.errorhandler(404)
    def _nf(e):
        return jsonify(error="not found"), 404

    @app.errorhandler(405)
    def _na(e):
        return jsonify(error="method not allowed"), 405

    @app.errorhandler(Exception)
    def _boom(e):
        stats["errors"] += 1
        app.logger.exception("unhandled error")
        return jsonify(error="internal server error"), 500

    @app.after_request
    def _headers(r):
        r.headers["X-Content-Type-Options"] = "nosniff"
        r.headers["X-Frame-Options"] = "DENY"
        r.headers["Referrer-Policy"] = "no-referrer"
        r.headers["Cache-Control"] = "no-store"
        if request.path == "/face":                              # the face page loads the model library and weights from one CDN, nothing else does
            r.headers["Content-Security-Policy"] = ("default-src 'self'; script-src 'self' 'unsafe-inline' 'unsafe-eval' https://cdn.jsdelivr.net; style-src 'self' 'unsafe-inline'; "
                                                    "img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self' https://cdn.jsdelivr.net data: blob:; worker-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        else:
            r.headers["Content-Security-Policy"] = ("default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                                                    "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        if request.path == "/face":
            r.headers["Permissions-Policy"] = "camera=(self)"
        if app.config["HTTPS"]:
            r.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        return r

    def auth(*roles):
        def deco(fn):
            @wraps(fn)
            def wrapper(*a, **kw):
                key = request.headers.get("X-API-Key", "")
                if not key:
                    raise ApiError(401, "missing X-API-Key header")
                if key.startswith("tfs_"):                       # a login session of a user account (see security_routes.py)
                    row = sec["session_row"](key)
                    have = {row["role"]} | ({"organization"} if g.user["role"] == "organization" else set())
                else:
                    row = g.con.execute("SELECT * FROM api_keys WHERE key_hash=? AND revoked=0", (security.hash_key(key),)).fetchone()
                    if row is None:
                        raise ApiError(401, "invalid API key")
                    have = {row["role"]}
                if not limiter.allow(row["id"]):
                    raise ApiError(429, "rate limit exceeded")
                if not (have & set(roles)):
                    raise ApiError(403, "role '%s' is not allowed here" % (g.user["role"] if g.user else row["role"]))
                g.key = row
                if g.user is None and row["role"] == "client":
                    touch_client(row)
                return fn(*a, **kw)
            return wrapper
        return deco

    def device_label():
        """Short description of the device from the User-Agent header (shown in Client status, so you can see real different devices)."""
        import re
        ua = request.headers.get("User-Agent", "")
        if "Python-urllib" in ua or "python-requests" in ua:
            return "script (bot)"
        m = re.search(r"Android [\d.]+; ([^;)]+)", ua)
        osn = ("Android" + (" " + m.group(1).strip() if m else "")) if "Android" in ua else "iPhone" if "iPhone" in ua else "iPad" if "iPad" in ua \
            else "Windows" if "Windows" in ua else "Mac" if "Macintosh" in ua else "Linux" if "Linux" in ua else "unknown device"
        br = "Edge" if "Edg/" in ua else "Opera" if "OPR/" in ua else "Firefox" if "Firefox/" in ua else "Chrome" if "Chrome/" in ua else "Safari" if "Safari/" in ua else ""
        return (osn + (" / " + br if br else ""))[:80]

    def touch_client(row):
        """Remember when a client was last seen (powers online/offline) and log joins and returns."""
        now, prev = time.time(), row["last_seen"]
        if prev is not None and now - prev < 2.0:
            return                                              # throttle: at most one write per 2 seconds per client
        g.con.execute("UPDATE api_keys SET last_seen=?, device=? WHERE id=?", (now, device_label(), row["id"]))
        if row["experiment_id"] is None:
            return
        if prev is None:
            db.log_activity(g.con, row["experiment_id"], row["client_index"], "joined")
        elif now - prev > app.config["ONLINE_WINDOW_S"]:
            db.log_activity(g.con, row["experiment_id"], row["client_index"], "reconnected", dict(offline_seconds=round(now - prev, 1)))

    def actor():
        if g.user is not None:
            return "user:%s" % g.user["email"]
        k = g.key
        return "%s:%s" % (k["role"], k["label"] or k["id"])

    def exp_or_404(eid):
        row = g.con.execute("SELECT * FROM experiments WHERE id=?", (eid,)).fetchone()
        if row is None:
            raise ApiError(404, "experiment not found")
        k = g.key
        if k["role"] == "client" and k["experiment_id"] != eid:
            raise ApiError(403, "this key belongs to a different experiment")
        if not sec["scope_ok"](row):
            raise ApiError(403, "no access to this experiment (it belongs to another organisation)")
        return row

    def exp_json(r):
        return dict(id=r["id"], name=r["name"], source=r["source"], n_clients=r["n_clients"], param_dim=r["param_dim"],
                    config=json.loads(r["config"]), status=r["status"], current_round=r["current_round"], created_at=r["created_at"])

    def body():
        d = request.get_json(silent=True)
        if not isinstance(d, dict):
            raise ApiError(400, "JSON object body required")
        return d

    sec = security_routes.register(app, dict(ApiError=ApiError, auth=auth, body=body, limiter=limiter, ip_limiter=ip_limiter, actor=actor, device_label=device_label))

    # ------------------------------------------------------------------ public
    @app.get("/healthz")
    def healthz():
        g.con.execute("SELECT 1").fetchone()
        return jsonify(status="ok", uptime_s=round(time.time() - START, 1))

    @app.get("/face")
    def face_page():
        return send_from_directory(app.static_folder, "face.html")

    @app.get("/")
    def index():
        return send_from_directory(app.static_folder, "index.html")

    # ------------------------------------------------------------------ experiments
    @app.post("/api/v1/experiments")
    @auth("admin")
    def create_experiment():
        d = body()
        name = str(d.get("name", "")).strip()[:100]
        if not name:
            raise ApiError(400, "name is required")
        try:
            n, dim = int(d["n_clients"]), int(d["param_dim"])
        except (KeyError, TypeError, ValueError):
            raise ApiError(400, "n_clients and param_dim (integers) are required")
        if not 3 <= n <= MAX_CLIENTS:
            raise ApiError(400, "n_clients must be 3..%d" % MAX_CLIENTS)
        if not 1 <= dim <= MAX_PARAMS:
            raise ApiError(400, "param_dim must be 1..%d" % MAX_PARAMS)
        try:
            cfg = validate_config(d.get("config"))
        except (ValueError, TypeError, KeyError) as e:
            raise ApiError(400, "bad config: %s" % e)
        init = dec(d["initial_model"], dim) if d.get("initial_model") else np.zeros(dim)
        org_id = d.get("org_id")
        if org_id is not None and not g.con.execute("SELECT 1 FROM orgs WHERE id=?", (org_id,)).fetchone():
            raise ApiError(400, "org_id does not exist")
        cur = g.con.execute(
            "INSERT INTO experiments(name, source, n_clients, param_dim, config, status, global_model, engine_state, created_at, org_id) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (name, str(d.get("source", "api"))[:40], n, dim, json.dumps(cfg), "open",
             np.asarray(init, "<f4").tobytes(), json.dumps(TrustEngine(n, cfg).state()), time.time(), org_id))
        db.audit(g.con, actor(), "experiment.create", dict(id=cur.lastrowid, name=name, n_clients=n, param_dim=dim))
        return jsonify(id=cur.lastrowid), 201

    @app.get("/api/v1/experiments")
    @auth("admin", "viewer")
    def list_experiments():
        if g.user is not None and g.user["role"] != "admin":          # organisation isolation
            rows = g.con.execute("SELECT * FROM experiments WHERE org_id=? ORDER BY id DESC LIMIT 500", (g.user["org_id"],)).fetchall()
        else:
            rows = g.con.execute("SELECT * FROM experiments ORDER BY id DESC LIMIT 500").fetchall()
        return jsonify(experiments=[exp_json(r) for r in rows])

    @app.get("/api/v1/experiments/<int:eid>")
    @auth("admin", "viewer", "client")
    def get_experiment(eid):
        return jsonify(exp_json(exp_or_404(eid)))

    @app.post("/api/v1/experiments/<int:eid>/clients")
    @auth("admin")
    def create_clients(eid):
        e = exp_or_404(eid)
        have = g.con.execute("SELECT COUNT(*) c FROM api_keys WHERE experiment_id=? AND role='client'", (eid,)).fetchone()["c"]
        if have:
            raise ApiError(409, "client keys already issued for this experiment")
        out = []
        g.con.execute("BEGIN IMMEDIATE")
        try:
            for i in range(e["n_clients"]):
                k = security.new_key()
                g.con.execute("INSERT INTO api_keys(key_hash, role, experiment_id, client_index, label, created_at) VALUES(?,?,?,?,?,?)",
                              (security.hash_key(k), "client", eid, i, "exp%d-client%d" % (eid, i), time.time()))
                out.append(dict(client_index=i, api_key=k))
            db.audit(g.con, actor(), "clients.issue", dict(experiment=eid, count=len(out)))
            g.con.execute("COMMIT")
        except Exception:
            g.con.execute("ROLLBACK")
            raise
        return jsonify(clients=out, note="keys are shown once and stored only as hashes"), 201

    @app.post("/api/v1/viewer-keys")
    @auth("admin")
    def create_viewer():
        k = security.new_key()
        g.con.execute("INSERT INTO api_keys(key_hash, role, label, created_at) VALUES(?,?,?,?)",
                      (security.hash_key(k), "viewer", str(body().get("label", "viewer"))[:60], time.time()))
        db.audit(g.con, actor(), "viewer.issue")
        return jsonify(api_key=k), 201

    @app.get("/api/v1/experiments/<int:eid>/model")
    @auth("admin", "viewer", "client")
    def get_model(eid):
        e = exp_or_404(eid)
        if maybe_close_round(eid):
            e = exp_or_404(eid)
        return jsonify(round=e["current_round"], status=e["status"], param_dim=e["param_dim"],
                       model=enc(np.frombuffer(e["global_model"], dtype="<f4")))

    @app.post("/api/v1/experiments/<int:eid>/updates")
    @auth("client")
    def submit_update(eid):
        e = exp_or_404(eid)
        if e["status"] != "open":
            raise ApiError(409, "experiment is %s" % e["status"])
        d = body()
        try:
            rnd, ns = int(d["round"]), int(d["n_samples"])
        except (KeyError, TypeError, ValueError):
            raise ApiError(400, "round and n_samples (integers) are required")
        if rnd != e["current_round"]:
            raise ApiError(409, "current round is %d, got %d" % (e["current_round"], rnd))
        if not 1 <= ns <= 10**9:
            raise ApiError(400, "n_samples out of range")
        a = dec(str(d.get("update", "")), e["param_dim"])
        ci = g.key["client_index"]
        dm = d.get("declared_malicious")           # optional, for evaluation only: lets the demo measure the detector (never used by the engine)
        if dm is not None and not isinstance(dm, bool):
            raise ApiError(400, "declared_malicious must be true or false")
        at, la = d.get("attack"), d.get("local_acc")       # optional, evaluation/history only: declared attack type, accuracy of the global model on the client's own data
        if at is not None:
            try:
                atk.check(str(at))
            except ValueError as ex:
                raise ApiError(400, str(ex))
        if la is not None:
            try:
                la = float(la)
            except (TypeError, ValueError):
                raise ApiError(400, "local_acc must be a number")
            if not 0.0 <= la <= 1.0:
                raise ApiError(400, "local_acc must be between 0 and 1")
        try:
            g.con.execute("INSERT INTO updates(experiment_id, round_no, client_index, n_samples, payload, created_at, declared_malicious, attack, local_acc) VALUES(?,?,?,?,?,?,?,?,?)",
                          (eid, rnd, ci, ns, a.astype("<f4").tobytes(), time.time(), None if dm is None else int(dm), str(at) if at else None, la))
        except Exception as ex:
            if "UNIQUE" in str(ex):
                raise ApiError(409, "update for this round already submitted")
            raise
        stats["updates"] += 1
        db.log_activity(g.con, eid, ci, "update_sent", dict(round=rnd + 1, n_samples=ns))
        got = g.con.execute("SELECT COUNT(*) c FROM updates WHERE experiment_id=? AND round_no=?", (eid, rnd)).fetchone()["c"]
        aggregated = maybe_close_round(eid)
        return jsonify(received=got, expected=e["n_clients"], aggregated=aggregated), 201

    def maybe_close_round(eid):
        """Aggregate automatically when the round is complete, or (partial participation) when enough clients have sent
        and the timeout since the first update has passed. Called on every update and on status polls. Returns True if it aggregated."""
        e = g.con.execute("SELECT * FROM experiments WHERE id=?", (eid,)).fetchone()
        if e is None or e["status"] != "open":
            return False
        cfg = json.loads(e["config"])
        if not cfg.get("auto_aggregate"):
            return False
        n, rnd = e["n_clients"], e["current_round"]
        r = g.con.execute("SELECT COUNT(*) c, MIN(created_at) t0 FROM updates WHERE experiment_id=? AND round_no=?", (eid, rnd)).fetchone()
        got, need, timeout = r["c"], cfg.get("min_clients") or n, float(cfg.get("round_timeout_s") or 0)
        due = got >= n or (need < n and got >= need and timeout > 0 and time.time() - r["t0"] >= timeout)
        if not due:
            return False
        try:
            do_aggregate(eid, "auto:round %d" % (rnd + 1) + ("" if got >= n else " (partial %d/%d)" % (got, n)))
            return True
        except ApiError:
            return False                                       # another request aggregated first

    def do_aggregate(eid, who):
        e = exp_or_404(eid)
        if e["status"] != "open":
            raise ApiError(409, "experiment is %s" % e["status"])
        rnd, n, dim = e["current_round"], e["n_clients"], e["param_dim"]
        g.con.execute("BEGIN IMMEDIATE")
        try:
            e = g.con.execute("SELECT * FROM experiments WHERE id=?", (eid,)).fetchone()  # re-read inside the lock
            if e["status"] != "open" or e["current_round"] != rnd:
                g.con.execute("ROLLBACK")
                raise ApiError(409, "round changed while aggregating, retry")
            rows = g.con.execute("SELECT client_index, n_samples, payload, declared_malicious, attack, local_acc FROM updates WHERE experiment_id=? AND round_no=? ORDER BY client_index",
                                 (eid, rnd)).fetchall()
            cfg = json.loads(e["config"])
            need = cfg.get("min_clients") or n
            if len(rows) < need:
                g.con.execute("ROLLBACK")
                raise ApiError(409, ("need updates from all %d clients, have %d" % (n, len(rows))) if need == n
                               else "need updates from at least %d of %d clients, have %d" % (need, n, len(rows)))
            U = np.zeros((n, dim))
            sizes = [1] * n
            active = np.zeros(n, bool)
            for r in rows:
                U[r["client_index"]] = np.frombuffer(r["payload"], dtype="<f4").astype(np.float64)
                sizes[r["client_index"]] = r["n_samples"]
                active[r["client_index"]] = True
            eng = TrustEngine(n, cfg, T=json.loads(e["engine_state"]))
            res = eng.step(U, sizes, rnd, active=active)
            newg = aggregate(np.frombuffer(e["global_model"], dtype="<f4").astype(np.float64), res)
            parts = [int(i) for i in res["active"]]
            data = dict(round=rnd + 1, trust=[float(x) for x in res["trust"]], weights=[float(x) for x in res["weights"]],
                        flagged=[int(i) for i in np.flatnonzero(res["flagged"])],
                        flagged_rel=[int(i) for i in np.flatnonzero(res["flagged_rel"])],
                        norms=[float(x) for x in res["raw_norms"]], gamma=float(res["gamma"]),
                        participants=parts, skipped=[i for i in range(n) if i not in parts],
                        cos=[round(float(x), 6) for x in res["cos"]], norm_ratio=[round(float(x), 4) for x in res["norm_ratio"]],
                        clipped=[int(i) for i in np.flatnonzero(res["clipped"])],
                        boosted=[int(i) for i in np.flatnonzero(res["boosted"])], penalised=[int(i) for i in np.flatnonzero(res["penalised"])])
            if any(r["attack"] for r in rows if r["declared_malicious"]):
                data["attacks"] = {str(r["client_index"]): r["attack"] for r in rows if r["declared_malicious"] and r["attack"]}
            if any(r["local_acc"] is not None for r in rows):
                data["local_acc"] = {str(r["client_index"]): round(float(r["local_acc"]), 4) for r in rows if r["local_acc"] is not None}
            if all(r["declared_malicious"] is not None for r in rows):      # ground truth, only when every sending client declared it
                data["malicious"] = [int(r["client_index"]) for r in rows if r["declared_malicious"]]
            pr = g.con.execute("SELECT data FROM rounds WHERE experiment_id=? AND round_no=?", (eid, rnd - 1)).fetchone()
            db.flag_transitions(g.con, eid, rnd + 1, data["flagged_rel"], json.loads(pr["data"]).get("flagged_rel", []) if pr else [], data["trust"])
            g.con.execute("INSERT INTO rounds(experiment_id, round_no, data, created_at) VALUES(?,?,?,?)", (eid, rnd, json.dumps(data), time.time()))
            g.con.execute("UPDATE experiments SET global_model=?, engine_state=?, current_round=? WHERE id=?",
                          (newg.astype("<f4").tobytes(), json.dumps(eng.state()), rnd + 1, eid))
            g.con.execute("DELETE FROM updates WHERE experiment_id=? AND round_no=?", (eid, rnd))  # raw updates are not kept
            db.audit(g.con, who, "round.aggregate", dict(experiment=eid, round=rnd + 1, flagged=data["flagged"], participants=len(parts)))
            g.con.execute("COMMIT")
        except ApiError:
            raise
        except ValueError as ex:
            g.con.execute("ROLLBACK")
            raise ApiError(400, str(ex))
        except Exception:
            g.con.execute("ROLLBACK")
            raise
        stats["aggregations"] += 1
        if e["source"].startswith("phone-"):                   # held-out accuracy for the phone demo
            acc = phone.accuracy(newg, n, json.loads(e["config"]).get("dataset", "digits"))
            if acc is not None:
                data["accuracy"] = acc
                g.con.execute("UPDATE rounds SET data=? WHERE experiment_id=? AND round_no=?", (json.dumps(data), eid, rnd))
        return data

    @app.post("/api/v1/experiments/<int:eid>/aggregate")
    @auth("admin")
    def run_aggregate(eid):
        return jsonify(do_aggregate(eid, actor()))

    @app.post("/api/v1/experiments/<int:eid>/metrics")
    @auth("admin")
    def post_metrics(eid):
        """Attach an evaluation metric (e.g. test accuracy) to an already-aggregated round."""
        exp_or_404(eid)
        d = body()
        try:
            rno, acc = int(d["round"]), float(d["accuracy"])
        except (KeyError, TypeError, ValueError):
            raise ApiError(400, "round and accuracy are required")
        if not 0 <= acc <= 1 or not np.isfinite(acc):
            raise ApiError(400, "accuracy must be in [0, 1]")
        r = g.con.execute("SELECT id, data FROM rounds WHERE experiment_id=? AND round_no=?", (eid, rno - 1)).fetchone()
        if r is None:
            raise ApiError(404, "round %d has not been aggregated" % rno)
        data = json.loads(r["data"]); data["accuracy"] = acc
        g.con.execute("UPDATE rounds SET data=? WHERE id=?", (json.dumps(data), r["id"]))
        return jsonify(ok=True)

    @app.post("/api/v1/experiments/<int:eid>/close")
    @auth("admin")
    def close_exp(eid):
        exp_or_404(eid)
        g.con.execute("UPDATE experiments SET status='closed' WHERE id=?", (eid,))
        db.audit(g.con, actor(), "experiment.close", dict(id=eid))
        return jsonify(ok=True)

    @app.get("/api/v1/experiments/<int:eid>/rounds")
    @auth("admin", "viewer")
    def get_rounds(eid):
        exp_or_404(eid)
        rows = g.con.execute("SELECT data FROM rounds WHERE experiment_id=? ORDER BY round_no", (eid,)).fetchall()
        return jsonify(rounds=[json.loads(r["data"]) for r in rows])

    @app.post("/api/v1/import")
    @auth("admin")
    def import_run():
        """Store results that were produced elsewhere (for example our PyTorch experiment logs)."""
        d = body()
        name, rounds = str(d.get("name", "")).strip()[:100], d.get("rounds")
        if not name or not isinstance(rounds, list) or not rounds or len(rounds) > 10000:
            raise ApiError(400, "name and a non-empty rounds list are required")
        cfg = d.get("config") if isinstance(d.get("config"), dict) else {}
        if not all(isinstance(r, dict) for r in rounds):
            raise ApiError(400, "each round must be an object")
        g.con.execute("BEGIN IMMEDIATE")
        cur = g.con.execute(
            "INSERT INTO experiments(name, source, n_clients, param_dim, config, status, current_round, global_model, engine_state, created_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (name, str(d.get("source", "imported"))[:40], int(d.get("n_clients", 0) or 0), 0, json.dumps(cfg), "imported", len(rounds), b"", "[]", time.time()))
        eid = cur.lastrowid
        for i, r in enumerate(rounds):
            g.con.execute("INSERT INTO rounds(experiment_id, round_no, data, created_at) VALUES(?,?,?,?)", (eid, i, json.dumps(r), time.time()))
        db.audit(g.con, actor(), "experiment.import", dict(id=eid, name=name, rounds=len(rounds)))
        g.con.execute("COMMIT")
        return jsonify(id=eid), 201

    # ------------------------------------------------------------------ status, activity, detection metrics, export
    def round_rows(eid):
        rows = g.con.execute("SELECT data FROM rounds WHERE experiment_id=? ORDER BY round_no", (eid,)).fetchall()
        return [json.loads(r["data"]) for r in rows]

    @app.get("/api/v1/experiments/<int:eid>/clients/status")
    @auth("admin", "viewer")
    def clients_status(eid):
        e = exp_or_404(eid)
        sec["client_data_guard"](e, "client status")
        now, window, n = time.time(), app.config["ONLINE_WINDOW_S"], e["n_clients"]
        rows_k = g.con.execute("SELECT client_index, last_seen, device FROM api_keys WHERE experiment_id=? AND role='client'", (eid,)).fetchall()
        seen = {r["client_index"]: r["last_seen"] for r in rows_k}
        devs = {r["client_index"]: r["device"] for r in rows_k}
        got = {r["client_index"] for r in g.con.execute("SELECT client_index FROM updates WHERE experiment_id=? AND round_no=?", (eid, e["current_round"]))}
        sent = {r["client_index"]: r["c"] for r in g.con.execute(
            "SELECT client_index, COUNT(*) c FROM activity WHERE experiment_id=? AND kind='update_sent' GROUP BY client_index", (eid,))}
        last = g.con.execute("SELECT data FROM rounds WHERE experiment_id=? ORDER BY round_no DESC LIMIT 1", (eid,)).fetchone()
        ld = json.loads(last["data"]) if last else {}
        sim_running = None
        if e["source"] == "live-sim":                                   # simulated clients live inside the server
            st = live.status()
            sim_running = st["state"] == "running" and eid in [st["methods"][m]["exp_id"] for m in st["methods"]]
        out = []
        for i in range(n):
            ls = seen.get(i)
            if sim_running is not None:
                online, state, ago = sim_running, ("running" if sim_running else "finished"), None
            elif ls is None:
                online, state, ago = False, "never joined", None
            else:
                ago = round(now - ls, 1)
                online = ago <= window
                state = "offline" if not online else ("update received" if i in got else "online, waiting or training")
            tr = ld.get("trust")
            out.append(dict(client_index=i, online=bool(online), state=state, seconds_since_seen=ago, device=devs.get(i) or ("simulated in the server" if sim_running is not None else None),
                            updates_sent=sent.get(i, e["current_round"] if sim_running is not None else 0),
                            trust=tr[i] if isinstance(tr, list) and len(tr) > i else None,
                            weight=ld["weights"][i] if isinstance(ld.get("weights"), list) and len(ld["weights"]) > i else None,
                            flagged=(i in ld.get("flagged_rel", [])) if "flagged_rel" in ld else None))
        return jsonify(experiment=eid, round=e["current_round"], online_window_s=window, online_count=sum(c["online"] for c in out), clients=out)

    @app.get("/api/v1/experiments/<int:eid>/activity")
    @auth("admin", "viewer")
    def client_activity(eid):
        sec["client_data_guard"](exp_or_404(eid), "client activity")
        try:
            limit = max(1, min(500, int(request.args.get("limit", 100))))
            cl = request.args.get("client")
            cl = None if cl in (None, "") else int(cl)
        except ValueError:
            raise ApiError(400, "limit and client must be integers")
        kind = request.args.get("kind") or None
        if kind is not None and kind not in ("joined", "reconnected", "update_sent", "flagged", "unflagged"):
            raise ApiError(400, "kind must be one of joined, reconnected, update_sent, flagged, unflagged")
        q, args = "SELECT * FROM activity WHERE experiment_id=?", [eid]
        if cl is not None:
            q, args = q + " AND client_index=?", args + [cl]
        if kind is not None:
            q, args = q + " AND kind=?", args + [kind]
        rows = g.con.execute(q + " ORDER BY id DESC LIMIT ?", args + [limit]).fetchall()
        return jsonify(activity=[dict(client=r["client_index"], ts=r["ts"], kind=r["kind"], detail=json.loads(r["detail"]) if r["detail"] else None) for r in rows])

    @app.get("/api/v1/experiments/<int:eid>/detection")
    @auth("admin", "viewer")
    def detection_metrics(eid):
        exp_or_404(eid)
        return jsonify(detection(round_rows(eid)))

    @app.get("/api/v1/experiments/<int:eid>/export.csv")
    @auth("admin", "viewer")
    def export_csv(eid):
        exp_or_404(eid)
        R = round_rows(eid)
        n = next((len(r["trust"]) for r in R if isinstance(r.get("trust"), list)), 0)
        has_truth = any("malicious" in r for r in R)
        head = ["round", "accuracy", "gamma"] + ["trust_%d" % i for i in range(n)] + ["weight_%d" % i for i in range(n)] \
            + ["flagged_relative_%d" % i for i in range(n)] + ["flagged_fixed_%d" % i for i in range(n)]
        if has_truth:
            head += ["malicious_%d" % i for i in range(n)]
        extra = [k for k in ("trust_honest", "trust_bad", "w_bad", "fairness_gap") if any(k in r for r in R)]
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(head + extra)
        for r in R:
            row = [r.get("round"), r.get("accuracy"), r.get("gamma")]
            for key in ("trust", "weights"):
                v = r.get(key)
                row += v[:n] if isinstance(v, list) and len(v) == n else [None] * n
            for key in ("flagged_rel", "flagged"):
                row += [(1 if i in r.get(key, []) else 0) if "trust" in r else None for i in range(n)]
            if has_truth:
                row += [(1 if i in r["malicious"] else 0) if "malicious" in r else None for i in range(n)]
            row += [r.get(k) for k in extra]
            w.writerow(["" if v is None else v for v in row])
        db.audit(g.con, actor(), "experiment.export", dict(id=eid, rows=len(R)))
        return app.response_class(buf.getvalue(), mimetype="text/csv",
                                  headers={"Content-Disposition": "attachment; filename=trustfed_experiment_%d.csv" % eid})

    # ------------------------------------------------------------------ round status, explanations, comparison, PDF report
    def exp_plain(e):
        return dict(id=e["id"], name=e["name"], source=e["source"], n_clients=e["n_clients"], status=e["status"], config=json.loads(e["config"]))

    @app.get("/api/v1/experiments/<int:eid>/round-status")
    @auth("admin", "viewer")
    def round_status(eid):
        e = exp_or_404(eid)
        if maybe_close_round(eid):
            e = exp_or_404(eid)
        cfg, n, now = json.loads(e["config"]), e["n_clients"], time.time()
        mc, timeout = cfg.get("min_clients") or n, float(cfg.get("round_timeout_s") or 0)
        sent, first = set(), None
        if e["status"] == "open":
            for r in g.con.execute("SELECT client_index, created_at FROM updates WHERE experiment_id=? AND round_no=?", (eid, e["current_round"])):
                sent.add(r["client_index"])
                first = r["created_at"] if first is None else min(first, r["created_at"])
        online = [r["client_index"] for r in g.con.execute("SELECT client_index, last_seen FROM api_keys WHERE experiment_id=? AND role='client'", (eid,))
                  if r["last_seen"] is not None and now - r["last_seen"] <= app.config["ONLINE_WINDOW_S"]]
        got = len(sent)
        until = None
        if e["status"] != "open":
            state = e["status"]
        elif got >= n:
            state = "complete"
        elif got >= mc:
            state = "quorum reached" + (", waiting for the timeout" if timeout > 0 else ", waiting for the rest (no timeout set)")
            if timeout > 0 and first is not None:
                until = max(0.0, round(timeout - (now - first), 1))
        else:
            state = "waiting for updates"
        hist = []
        for r in g.con.execute("SELECT data FROM rounds WHERE experiment_id=? ORDER BY round_no DESC LIMIT 12", (eid,)):
            d = json.loads(r["data"])
            tr = d.get("trust") if isinstance(d.get("trust"), list) else []
            hist.append(dict(round=d.get("round"), participants=len(d["participants"]) if "participants" in d else len(tr), of=len(tr) or n,
                             skipped=d.get("skipped", [])))
        hist.reverse()
        return jsonify(experiment=eid, collecting_round=e["current_round"] + 1, state=state, expected=n, min_clients=mc,
                       partial_enabled=mc < n, timeout_s=timeout, received=sorted(sent), missing=[i for i in range(n) if i not in sent] if e["status"] == "open" else [],
                       online=sorted(online), seconds_until_timeout=until, history=hist)

    @app.get("/api/v1/experiments/<int:eid>/explain")
    @auth("admin", "viewer")
    def explain(eid):
        e = exp_or_404(eid)
        sec["client_data_guard"](e, "flag reasons")
        R = round_rows(eid)
        if not R or not isinstance(R[-1].get("trust"), list):
            return jsonify(round=None, median_trust=None, thresholds={}, has_diagnostics=False, clients=[],
                           note="no trust data yet, so there is nothing to explain")
        try:
            rno = int(request.args.get("round", R[-1].get("round", len(R))))
        except ValueError:
            raise ApiError(400, "round must be an integer")
        idx = next((i for i, r in enumerate(R) if r.get("round") == rno), None)
        if idx is None:
            raise ApiError(404, "round %d not found" % rno)
        out = explain_round(R, idx, json.loads(e["config"]))
        hist = {}
        for r in g.con.execute("SELECT client_index, ts, kind, detail FROM activity WHERE experiment_id=? AND kind IN ('flagged','unflagged') ORDER BY id", (eid,)):
            hist.setdefault(r["client_index"], []).append(dict(kind=r["kind"], detail=json.loads(r["detail"]) if r["detail"] else None))
        for c in out["clients"]:
            c["detection_history"] = hist.get(c["client"], [])
        cl = request.args.get("client")
        if cl not in (None, ""):
            try:
                out["clients"] = [c for c in out["clients"] if c["client"] == int(cl)]
            except ValueError:
                raise ApiError(400, "client must be an integer")
        return jsonify(out)

    def summary_for(eid):
        e = g.con.execute("SELECT * FROM experiments WHERE id=?", (eid,)).fetchone()
        if e is None:
            raise ApiError(404, "experiment %d not found" % eid)
        return summarise(exp_plain(e), round_rows(eid))

    @app.get("/api/v1/compare")
    @auth("admin", "viewer")
    def compare_api():
        try:
            ids = [int(x) for x in request.args.get("ids", "").split(",") if x.strip()]
        except ValueError:
            raise ApiError(400, "ids must be integers separated by commas")
        if not 2 <= len(ids) <= 4 or len(set(ids)) != len(ids):
            raise ApiError(400, "give 2 to 4 different experiment ids, for example ?ids=1,2")
        return jsonify(compare_summaries([summary_for(i) for i in ids]))

    def paired_run(e):
        """The sibling FedAvg/TrustFed run of a live simulation (they are created together with the same name apart from the method)."""
        if e["source"] != "live-sim":
            return None
        base, _, meth = e["name"].rpartition(", ")
        other = {"fedavg": "trustfed", "trustfed": "fedavg"}.get(meth)
        if other is None:
            return None
        row = g.con.execute("SELECT id FROM experiments WHERE name=? AND source='live-sim' AND ABS(id-?)<=1 ORDER BY id DESC LIMIT 1", ("%s, %s" % (base, other), e["id"])).fetchone()
        return row["id"] if row else None

    @app.get("/api/v1/experiments/<int:eid>/report.pdf")
    @auth("admin", "viewer")
    def report_pdf(eid):
        e = exp_or_404(eid)
        if not report_mod.AVAILABLE:
            raise ApiError(503, "PDF report needs reportlab (pip install reportlab)")
        R = round_rows(eid)
        if not R:
            raise ApiError(404, "this experiment has no rounds yet")
        summ = summarise(exp_plain(e), R)
        expl = explain_round(R, len(R) - 1, json.loads(e["config"])) if isinstance(R[-1].get("trust"), list) else dict(clients=[], has_diagnostics=False)
        first = {}
        for r in R:
            for i in r.get("flagged_rel", []):
                first.setdefault(i, r.get("round"))
        pid = paired_run(e)
        paired = summary_for(pid) if pid else None
        pdf = report_mod.build_pdf(exp_plain(e), R, summ, expl, first, paired)
        db.audit(g.con, actor(), "experiment.report", dict(id=eid, bytes=len(pdf)))
        return app.response_class(pdf, mimetype="application/pdf", headers={"Content-Disposition": "attachment; filename=trustfed_report_%d.pdf" % eid})

    # ------------------------------------------------------------------ phone / web client demo
    @app.get("/client")
    def client_page():
        return send_from_directory(app.static_folder, "client.html")

    @app.post("/api/v1/phone/experiments")
    @auth("admin", "organization")
    def phone_create():
        d = request.get_json(silent=True) or {}
        if not isinstance(d, dict):
            raise ApiError(400, "JSON object body expected")
        if not phone.available():
            raise ApiError(503, "phone demo needs scikit-learn (pip install scikit-learn)")
        n = num(d, "n_clients", 6, int)
        if not 3 <= n <= 20:
            raise ApiError(400, "n_clients must be 3..20")
        mode = d.get("mode", "trustfed")
        dataset = str(d.get("dataset", "digits"))
        if dataset not in dsets.SPECS:
            raise ApiError(400, "dataset must be one of %s" % sorted(dsets.SPECS))
        extra = {}
        if d.get("min_clients") not in (None, ""):
            extra["min_clients"] = num(d, "min_clients", 0, int)
            extra["round_timeout_s"] = num(d, "timeout_s", 20.0, float)
        if d.get("recovery"):
            extra["recovery"] = True
        try:
            if extra.get("min_clients", 0) > n:
                raise ValueError("min_clients is larger than the number of clients")
            cfg = validate_config(dict(mode=mode, warmup=2, auto_aggregate=True, **extra))
        except (ValueError, TypeError) as e:
            raise ApiError(400, "bad config: %s" % e)
        cfg["dataset"] = dataset
        if g.user is not None and g.user["role"] == "organization":
            org_id = g.user["org_id"]                                  # an organisation can only create experiments for itself
        else:
            org_id = d.get("org_id")
            if org_id is not None and not g.con.execute("SELECT 1 FROM orgs WHERE id=?", (org_id,)).fetchone():
                raise ApiError(400, "org_id does not exist")
        data_mode = str(d.get("data_mode", "server"))
        if data_mode not in ("server", "local"):
            raise ApiError(400, "data_mode must be 'server' or 'local'")
        cfg["data_mode"] = data_mode
        try:
            dp = privacy.validate(d.get("dp"))
        except (ValueError, TypeError) as e:
            raise ApiError(400, "bad dp: %s" % e)
        if dp:
            cfg["dp"] = dp
        pdim = dsets.dim(dataset)
        name = str(d.get("name") or "Phone demo (%s, %s, %d clients)" % (dataset, mode, n)).strip()[:100]
        g.con.execute("BEGIN IMMEDIATE")
        try:
            cur = g.con.execute(
                "INSERT INTO experiments(name, source, n_clients, param_dim, config, status, global_model, engine_state, created_at, org_id) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (name, "phone-" + dataset, n, pdim, json.dumps(cfg), "open", np.zeros(pdim, "<f4").tobytes(),
                 json.dumps(TrustEngine(n, cfg).state()), time.time(), org_id))
            eid = cur.lastrowid
            out = []
            for i in range(n):
                k = security.new_key()
                g.con.execute("INSERT INTO api_keys(key_hash, role, experiment_id, client_index, label, created_at) VALUES(?,?,?,?,?,?)",
                              (security.hash_key(k), "client", eid, i, "exp%d-client%d" % (eid, i), time.time()))
                out.append(dict(client_index=i, api_key=k))
            db.audit(g.con, actor(), "phone.create", dict(id=eid, n_clients=n, mode=mode, dataset=dataset, data_mode=data_mode, dp=dp or None))
            g.con.execute("COMMIT")
        except Exception:
            g.con.execute("ROLLBACK")
            raise
        return jsonify(id=eid, clients=out, note="keys are shown once and stored only as hashes"), 201

    @app.get("/api/v1/experiments/<int:eid>/shard")
    @auth("client")
    def get_shard(eid):
        e = exp_or_404(eid)
        if not e["source"].startswith("phone-"):
            raise ApiError(400, "this experiment has no data shards")
        if not phone.available():
            raise ApiError(503, "scikit-learn is not installed on the server")
        cfgs = json.loads(e["config"])
        dataset = cfgs.get("dataset", "digits")
        spec = dsets.SPECS[dataset]
        common = dict(client_index=g.key["client_index"], dataset=dataset, dim=spec["features"], features=spec["features"], classes=spec["classes"],
                      data_mode=cfgs.get("data_mode", "server"), dp=cfgs.get("dp"))
        if common["data_mode"] == "local":                         # the client brings its own CSV: the server never sends or sees rows
            return jsonify(n_samples=0, x_format=None, x="", y=[], **common)
        X, y = phone.shard(g.key["client_index"], e["n_clients"], dataset)
        if dataset == "digits":                                   # pixels 0..16 as bytes (smaller); the client divides by 16
            xb, fmt = np.rint(X * 16).astype(np.uint8).tobytes(), "uint8"
        else:
            xb, fmt = X.astype("<f4").tobytes(), "float32"
        return jsonify(n_samples=int(len(y)), x_format=fmt, x=base64.b64encode(xb).decode(), y=[int(v) for v in y], **common)

    @app.get("/api/v1/experiments/<int:eid>/me")
    @auth("client")
    def client_me(eid):
        """What a client may know about itself: its own trust and weight, and the global accuracy. Nothing about other clients."""
        e = exp_or_404(eid)
        if maybe_close_round(eid):
            e = exp_or_404(eid)
        idx = g.key["client_index"]
        r = g.con.execute("SELECT data FROM rounds WHERE experiment_id=? ORDER BY round_no DESC LIMIT 1", (eid,)).fetchone()
        out = dict(client_index=idx, status=e["status"], round=e["current_round"], accuracy=None, trust=None, weight=None, flagged=None)
        if r is not None:
            dat = json.loads(r["data"])
            out["accuracy"] = dat.get("accuracy")
            if len(dat.get("trust", [])) > idx:
                out["trust"], out["weight"] = dat["trust"][idx], dat["weights"][idx]
                out["flagged"] = idx in dat.get("flagged_rel", [])
        got = g.con.execute("SELECT COUNT(*) c FROM updates WHERE experiment_id=? AND round_no=?", (eid, e["current_round"])).fetchone()["c"]
        out["received_this_round"], out["expected"] = got, e["n_clients"]
        return jsonify(out)

    # ------------------------------------------------------------------ privacy, client history, attack list, recommendation
    @app.get("/api/v1/attacks")
    @auth("admin", "viewer")
    def attacks_list():
        return jsonify(attacks=atk.ATTACKS)

    @app.get("/api/v1/experiments/<int:eid>/privacy")
    @auth("admin", "viewer")
    def exp_privacy(eid):
        e = exp_or_404(eid)
        cfg = json.loads(e["config"])
        dp = cfg.get("dp")
        if e["source"] == "live-sim":                           # live runs keep their DP settings in the audit log of the start call
            st = live.status()
            if eid in [st["methods"][m]["exp_id"] for m in st["methods"]]:
                dp = st.get("dp") or None
        return jsonify(experiment=eid, **privacy.summary(dp, e["current_round"]))

    @app.get("/api/v1/experiments/<int:eid>/clients/<int:ci>/history")
    @auth("admin", "viewer")
    def client_history(eid, ci):
        """Everything stored about one client over the rounds: trust, weight, flags, similarity, update size, accuracy of the
        global model on the client's own data (when the client reported it) and its attack history (declared or simulated)."""
        e = exp_or_404(eid)
        sec["client_data_guard"](e, "client history")
        if not 0 <= ci < e["n_clients"]:
            raise ApiError(404, "no such client")
        out = []
        for r in round_rows(eid):
            def at(key):
                v = r.get(key)
                return v[ci] if isinstance(v, list) and len(v) > ci else None
            part = r.get("participants")
            la = (r.get("local_acc") or {}).get(str(ci))
            att = (r.get("attacks") or {}).get(str(ci))
            out.append(dict(round=r["round"], participated=(ci in part) if part is not None else True, trust=at("trust"), weight=at("weights"),
                            flagged=ci in r.get("flagged_rel", []), cos=at("cos"), norm=at("norms"), norm_ratio=at("norm_ratio"),
                            local_accuracy=la, global_accuracy=r.get("accuracy"), attack=att,
                            attacking=(ci in r.get("malicious", [])) if "malicious" in r else None))
        flagged_rounds = [x["round"] for x in out if x["flagged"]]
        attack_rounds = [x["round"] for x in out if x["attacking"] or x["attack"]]
        las = [x["local_accuracy"] for x in out if x["local_accuracy"] is not None]
        trusts = [x["trust"] for x in out if x["trust"] is not None]
        first_attack = attack_rounds[0] if attack_rounds else None
        first_flag_after = next((r for r in flagged_rounds if first_attack is not None and r >= first_attack), None)
        summ = dict(rounds=len(out), rounds_participated=sum(x["participated"] for x in out), rounds_flagged=len(flagged_rounds),
                    first_flagged_round=flagged_rounds[0] if flagged_rounds else None, rounds_attacking=len(attack_rounds),
                    attack_types=sorted({x["attack"] for x in out if x["attack"]}),
                    first_attack_round=first_attack, rounds_from_first_attack_to_flag=(first_flag_after - first_attack) if first_flag_after is not None else None,
                    trust_last=trusts[-1] if trusts else None, trust_min=min(trusts) if trusts else None,
                    local_accuracy_last=las[-1] if las else None, local_accuracy_mean=float(np.mean(las)) if las else None)
        return jsonify(experiment=eid, client=ci, summary=summ, rounds=out,
                       note="local_accuracy = accuracy of the global model on this client's own data before it trained that round (reported by the client; not available for older runs). attack info is known only in simulations or when the client declares it.")

    @app.post("/api/v1/recommend")
    @auth("admin", "viewer")
    def recommend_api():
        d = body()
        dataset = str(d.get("dataset", "digits"))
        if dataset not in dsets.SPECS:
            raise ApiError(400, "dataset must be one of %s" % sorted(dsets.SPECS))
        attack = d.get("attack", "label_flip")
        if attack in ("", "none"):
            attack = None
        if attack is not None and attack not in atk.ATTACKS:
            raise ApiError(400, "attack must be none or one of %s" % sorted(atk.ATTACKS))
        n, bad = num(d, "clients", 10, int), num(d, "attackers", 3, int)
        rounds, seeds = num(d, "rounds", 40, int), num(d, "seeds", 3, int)
        if not 5 <= n <= 20 or not 1 <= seeds <= 5 or not 10 <= rounds <= 60:
            raise ApiError(400, "clients 5..20, seeds 1..5, rounds 10..60")
        if attack and not (1 <= bad and bad * 2 < n):
            raise ApiError(400, "attackers must be at least 1 and fewer than half of the clients")
        cpc = d.get("classes_per_client")
        if cpc not in (None, "", 0):
            cpc = num(d, "classes_per_client", 3, int)
            if not 1 <= cpc <= dsets.SPECS[dataset]["classes"]:
                raise ApiError(400, "classes_per_client out of range")
            if dsets.SPECS[dataset]["classes"] < 3:
                raise ApiError(400, "non-IID label skew needs a dataset with at least 3 classes")
        else:
            cpc = None
        dpn = d.get("dp_noise")
        if dpn in (None, ""):
            dpn = None
        else:
            dpn = num(d, "dp_noise", 0.0, float)
            if not 0 <= dpn <= 10:
                raise ApiError(400, "dp_noise must be 0..10")
        if not dsets.available():
            raise ApiError(503, "needs scikit-learn")
        res = benchmark.recommend(dataset, attack, bad, n, rounds, seeds, cpc, dpn)
        db.audit(g.con, actor(), "recommend", res["scenario"])
        return jsonify(res)

    @app.post("/api/v1/compare-attacks")
    @auth("admin", "viewer")
    def compare_attacks_api():
        d = body()
        dataset = str(d.get("dataset", "digits"))
        if dataset not in dsets.SPECS:
            raise ApiError(400, "dataset must be one of %s" % sorted(dsets.SPECS))
        n, bad = num(d, "clients", 10, int), num(d, "attackers", 3, int)
        rounds, seeds = num(d, "rounds", 40, int), num(d, "seeds", 3, int)
        if not 5 <= n <= 20 or not 1 <= seeds <= 5 or not 10 <= rounds <= 60:
            raise ApiError(400, "clients 5..20, seeds 1..5, rounds 10..60")
        if not (1 <= bad and bad * 2 < n):
            raise ApiError(400, "attackers must be at least 1 and fewer than half of the clients")
        methods = d.get("methods", ["fedavg", "trustfed"])
        if not isinstance(methods, list) or not methods or not set(methods) <= set(benchmark.METHODS) or "fedavg" not in methods:
            raise ApiError(400, "methods must be a list of %s and include fedavg" % list(benchmark.METHODS))
        if not dsets.available():
            raise ApiError(503, "needs scikit-learn")
        res = benchmark.compare_attacks(dataset, bad, n, rounds, seeds, tuple(methods))
        db.audit(g.con, actor(), "compare_attacks", res["scenario"])
        return jsonify(res)

    @app.post("/api/v1/research")
    @auth("admin", "viewer")
    def research_api():
        d = body()
        n, bad = num(d, "clients", 10, int), num(d, "attackers", 3, int)
        rounds, seeds, cpc = num(d, "rounds", 40, int), num(d, "seeds", 3, int), num(d, "classes_per_client", 3, int)
        if not 5 <= n <= 20 or not 1 <= seeds <= 5 or not 10 <= rounds <= 60 or not 1 <= cpc <= 9:
            raise ApiError(400, "clients 5..20, seeds 1..5, rounds 10..60, classes_per_client 1..9")
        if not (1 <= bad and bad * 2 < n):
            raise ApiError(400, "attackers must be at least 1 and fewer than half of the clients")
        attack = str(d.get("attack", "label_flip"))
        if attack not in atk.ATTACKS:
            raise ApiError(400, "attack must be one of %s" % sorted(atk.ATTACKS))
        if not dsets.available():
            raise ApiError(503, "needs scikit-learn")
        res = benchmark.research("digits", bad, n, rounds, seeds, cpc, attack)
        db.audit(g.con, actor(), "research", res["scenario"])
        return jsonify(res)

    # ------------------------------------------------------------------ live simulation
    live = LiveSim(db_path)
    app.config["LIVE"] = live

    def live_call(fn, *a, **kw):
        try:
            return fn(*a, **kw)
        except LiveError as e:
            raise ApiError(e.code, e.msg)

    def num(d, key, default, cast):
        try:
            return cast(d.get(key, default))
        except (TypeError, ValueError):
            raise ApiError(400, "%s must be a number" % key)

    @app.post("/api/v1/live/start")
    @auth("admin")
    def live_start():
        d = request.get_json(silent=True) or {}
        if not isinstance(d, dict):
            raise ApiError(400, "JSON object body expected")
        live_call(live.start, clients=num(d, "clients", 10, int), bad=num(d, "bad", 3, int), interval=num(d, "interval", 1.0, float),
                  max_rounds=num(d, "max_rounds", 60, int), seed=num(d, "seed", 0, int), attack=bool(d.get("attack", False)), actor=actor(),
                  dropout=num(d, "dropout", 0.0, float), recovery=bool(d.get("recovery", False)), dataset=str(d.get("dataset", "digits")),
                  attack_type=str(d.get("attack_type", "label_flip")), dp=d.get("dp"))
        return jsonify(live.status()), 201

    @app.post("/api/v1/live/attack")
    @auth("admin")
    def live_attack():
        d = body()
        if not isinstance(d.get("on"), bool):
            raise ApiError(400, "'on' (true/false) is required")
        live_call(live.set_attack, d["on"], actor=actor(), attack_type=d.get("attack_type"))
        return jsonify(live.status())

    @app.post("/api/v1/live/stop")
    @auth("admin")
    def live_stop():
        live_call(live.stop, actor=actor())
        return jsonify(live.status())

    @app.get("/api/v1/live/status")
    @auth("admin", "viewer")
    def live_status():
        return jsonify(live.status())

    @app.get("/api/v1/audit")
    @auth("admin")
    def get_audit():
        rows = g.con.execute("SELECT ts, actor, action, detail FROM audit ORDER BY id DESC LIMIT 200").fetchall()
        return jsonify(audit=[dict(ts=r["ts"], actor=r["actor"], action=r["action"], detail=json.loads(r["detail"]) if r["detail"] else None) for r in rows])

    @app.get("/metrics")
    @auth("admin")
    def metrics():
        lines = ["trustfed_%s_total %d" % (k, v) for k, v in stats.items()]
        lines.append("trustfed_uptime_seconds %.0f" % (time.time() - START))
        return "\n".join(lines) + "\n", 200, {"Content-Type": "text/plain; version=0.0.4"}

    return app
