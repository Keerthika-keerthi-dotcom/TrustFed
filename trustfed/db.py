"""SQLite storage. One connection per request; WAL mode; parameterised queries only."""
import hashlib, json, sqlite3, threading, time

SCHEMA = """
CREATE TABLE IF NOT EXISTS api_keys(
  id INTEGER PRIMARY KEY, key_hash TEXT UNIQUE NOT NULL, role TEXT NOT NULL CHECK(role IN ('admin','client','viewer')),
  experiment_id INTEGER, client_index INTEGER, label TEXT, created_at REAL NOT NULL, revoked INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS experiments(
  id INTEGER PRIMARY KEY, name TEXT NOT NULL, source TEXT NOT NULL, n_clients INTEGER NOT NULL, param_dim INTEGER NOT NULL,
  config TEXT NOT NULL, status TEXT NOT NULL, current_round INTEGER NOT NULL DEFAULT 0,
  global_model BLOB, engine_state TEXT, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS updates(
  id INTEGER PRIMARY KEY, experiment_id INTEGER NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
  round_no INTEGER NOT NULL, client_index INTEGER NOT NULL, n_samples INTEGER NOT NULL, payload BLOB NOT NULL, created_at REAL NOT NULL,
  UNIQUE(experiment_id, round_no, client_index));
CREATE TABLE IF NOT EXISTS rounds(
  id INTEGER PRIMARY KEY, experiment_id INTEGER NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
  round_no INTEGER NOT NULL, data TEXT NOT NULL, created_at REAL NOT NULL, UNIQUE(experiment_id, round_no));
CREATE TABLE IF NOT EXISTS audit(
  id INTEGER PRIMARY KEY, ts REAL NOT NULL, actor TEXT NOT NULL, action TEXT NOT NULL, detail TEXT);
CREATE TABLE IF NOT EXISTS activity(
  id INTEGER PRIMARY KEY, experiment_id INTEGER NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
  client_index INTEGER NOT NULL, ts REAL NOT NULL, kind TEXT NOT NULL, detail TEXT);
CREATE TABLE IF NOT EXISTS orgs(
  id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, ip_allowlist TEXT, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL, full_name TEXT, pw_hash TEXT NOT NULL,
  role TEXT NOT NULL CHECK(role IN ('admin','organization','client','viewer')), org_id INTEGER REFERENCES orgs(id),
  active INTEGER NOT NULL DEFAULT 0, permissions TEXT NOT NULL DEFAULT '{}',
  mfa_method TEXT, mfa_secret TEXT, mfa_enabled INTEGER NOT NULL DEFAULT 0, mfa_last_step INTEGER NOT NULL DEFAULT 0,
  failed_logins INTEGER NOT NULL DEFAULT 0, locked_until REAL NOT NULL DEFAULT 0, require_device_approval INTEGER NOT NULL DEFAULT 0,
  created_at REAL NOT NULL, last_login REAL);
CREATE TABLE IF NOT EXISTS sessions(
  id INTEGER PRIMARY KEY, token_hash TEXT UNIQUE NOT NULL, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  created_at REAL NOT NULL, last_seen REAL NOT NULL, expires_at REAL NOT NULL, ip TEXT, user_agent TEXT, device_id INTEGER, revoked INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS devices(
  id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE, fingerprint TEXT NOT NULL, label TEXT,
  approved INTEGER NOT NULL DEFAULT 1, first_seen REAL NOT NULL, last_seen REAL NOT NULL, last_ip TEXT, UNIQUE(user_id, fingerprint));
CREATE TABLE IF NOT EXISTS user_ips(
  user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE, ip TEXT NOT NULL, first_seen REAL NOT NULL, PRIMARY KEY(user_id, ip));
CREATE TABLE IF NOT EXISTS security_events(
  id INTEGER PRIMARY KEY, ts REAL NOT NULL, severity TEXT NOT NULL, kind TEXT NOT NULL, status TEXT NOT NULL, actor TEXT, target TEXT,
  org_id INTEGER, ip TEXT, detail TEXT, notify_org INTEGER NOT NULL DEFAULT 0, acked INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS idx_secev_ts ON security_events(id);
CREATE INDEX IF NOT EXISTS idx_activity_exp ON activity(experiment_id, id);
CREATE INDEX IF NOT EXISTS idx_updates_exp ON updates(experiment_id, round_no);
CREATE INDEX IF NOT EXISTS idx_rounds_exp ON rounds(experiment_id, round_no);
"""


def connect(path: str) -> sqlite3.Connection:
    con = sqlite3.connect(path, timeout=30, isolation_level=None)  # autocommit; we use explicit transactions
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    if path != ":memory:":
        con.execute("PRAGMA journal_mode=WAL")
    return con


def init(path: str) -> None:
    con = connect(path)
    con.executescript(SCHEMA)
    # small migrations so a database created by an older version keeps working
    for table, col, decl in (("api_keys", "last_seen", "REAL"), ("api_keys", "device", "TEXT"), ("updates", "declared_malicious", "INTEGER"),
                           ("updates", "attack", "TEXT"), ("updates", "local_acc", "REAL"),
                           ("experiments", "org_id", "INTEGER"), ("audit", "prev_hash", "TEXT"), ("audit", "hash", "TEXT"), ("users", "face_vec", "TEXT")):
        have = [r["name"] for r in con.execute("PRAGMA table_info(%s)" % table)]
        if col not in have:
            con.execute("ALTER TABLE %s ADD COLUMN %s %s" % (table, col, decl))
    # v8 stored the face template in mfa_secret as the only factor; the face is now its own, combinable factor
    con.execute("UPDATE users SET face_vec=mfa_secret, mfa_secret=NULL, mfa_method=NULL, mfa_enabled=0 WHERE mfa_method='face'")
    con.close()


_audit_lock = threading.Lock()
GENESIS = "genesis"


def audit_hash(prev: str, ts: float, actor: str, action: str, detail) -> str:
    return hashlib.sha256(("%s|%r|%s|%s|%s" % (prev, ts, actor, action, detail or "")).encode()).hexdigest()


def audit(con, actor: str, action: str, detail=None) -> None:
    """Append to the audit log. Every row stores the hash of the previous row (a hash chain), so editing or deleting a
    row in the middle of the log is detected by verify_audit(). Truncating the END of the log cannot be detected by the chain alone."""
    d = json.dumps(detail) if detail is not None else None
    ts = time.time()
    with _audit_lock:
        own = not con.in_transaction
        if own:
            con.execute("BEGIN IMMEDIATE")                     # read the last hash and insert under one write lock
        try:
            row = con.execute("SELECT hash FROM audit WHERE hash IS NOT NULL ORDER BY id DESC LIMIT 1").fetchone()
            prev = row["hash"] if row else GENESIS
            con.execute("INSERT INTO audit(ts, actor, action, detail, prev_hash, hash) VALUES(?,?,?,?,?,?)",
                        (ts, actor, action, d, prev, audit_hash(prev, ts, actor, action, d)))
            if own:
                con.execute("COMMIT")
        except Exception:
            if own:
                con.execute("ROLLBACK")
            raise


def verify_audit(con) -> dict:
    """Recompute the chain. Rows written before the chain existed (hash NULL) are reported as legacy and not checked."""
    prev, checked, legacy, bad = GENESIS, 0, 0, None
    for r in con.execute("SELECT id, ts, actor, action, detail, prev_hash, hash FROM audit ORDER BY id"):
        if r["hash"] is None:
            legacy += 1
            continue
        if r["prev_hash"] != prev or audit_hash(r["prev_hash"], r["ts"], r["actor"], r["action"], r["detail"]) != r["hash"]:
            bad = r["id"]
            break
        prev, checked = r["hash"], checked + 1
    return dict(ok=bad is None, checked=checked, legacy_unchained=legacy, first_bad_id=bad,
                note="Detects edits and deletions inside the log. Deleting the most recent rows cannot be detected by the chain alone; export the log regularly.")


def log_activity(con, experiment_id: int, client_index: int, kind: str, detail=None) -> None:
    con.execute("INSERT INTO activity(experiment_id, client_index, ts, kind, detail) VALUES(?,?,?,?,?)",
                (experiment_id, client_index, time.time(), kind, json.dumps(detail) if detail is not None else None))


def flag_transitions(con, experiment_id: int, round_no: int, flagged, prev_flagged, trust) -> None:
    """Record when a client becomes flagged (relative rule) or stops being flagged."""
    ts = sorted(float(x) for x in trust)
    med = ts[(len(ts) - 1) // 2] if ts else 0.0
    now, prev = set(flagged), set(prev_flagged or [])
    for i in sorted(now - prev):
        log_activity(con, experiment_id, i, "flagged", dict(round=round_no, trust=round(float(trust[i]), 3), median=round(med, 3)))
        try:
            org = con.execute("SELECT org_id FROM experiments WHERE id=?", (experiment_id,)).fetchone()
            event(con, "abnormal_client_activity", "warning", "info", actor="trustfed-engine", target="experiment %d client %d" % (experiment_id, i),
                  org_id=org["org_id"] if org else None, notify_org=True,
                  detail=dict(round=round_no, trust=round(float(trust[i]), 3), median=round(med, 3), text="Unusual client activity: client %d flagged as suspicious" % i))
        except Exception:
            pass
    for i in sorted(prev - now):
        log_activity(con, experiment_id, i, "unflagged", dict(round=round_no, trust=round(float(trust[i]), 3), median=round(med, 3)))


def event(con, kind: str, severity: str, status: str, actor=None, target=None, org_id=None, ip=None, detail=None, notify_org=False) -> int:
    """Security event shown in the live alerts panel. status: allowed / blocked / info. Normal model updates never create events."""
    cur = con.execute("INSERT INTO security_events(ts, severity, kind, status, actor, target, org_id, ip, detail, notify_org) VALUES(?,?,?,?,?,?,?,?,?,?)",
                      (time.time(), severity, kind, status, actor, target, org_id, ip, json.dumps(detail) if detail is not None else None, int(bool(notify_org))))
    return cur.lastrowid
