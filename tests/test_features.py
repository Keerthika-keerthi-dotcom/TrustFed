import csv, io, sqlite3, time
import numpy as np
import pytest
from conftest import ADMIN, H, submit_all
from trustfed.api import create_app, enc
from trustfed import db
from trustfed.metrics import detection


def vec(rng, attacker=False, n=8):
    base = np.linspace(1, 2, n)
    return (-base if attacker else base) + rng.normal(size=n) * 0.05


def run_rounds(client, eid, keys, rounds, declare=True, attackers=(4,)):
    rng = np.random.default_rng(0)
    for rnd in range(rounds):
        for i, k in enumerate(keys):
            body = dict(round=rnd, n_samples=100, update=enc(vec(rng, i in attackers)))
            if declare:
                body["declared_malicious"] = i in attackers
            r = client.post("/api/v1/experiments/%d/updates" % eid, json=body, headers=H(k))
            assert r.status_code == 201, r.get_json()
        assert client.post("/api/v1/experiments/%d/aggregate" % eid, json={}, headers=H(ADMIN)).status_code == 200


# ---------------------------------------------------------------- 1. online / offline status
def test_status_online_offline_and_roles(client, app, exp):
    eid, keys = exp
    st = client.get("/api/v1/experiments/%d/clients/status" % eid, headers=H(ADMIN)).get_json()
    assert st["online_count"] == 0 and {c["state"] for c in st["clients"]} == {"never joined"}
    client.get("/api/v1/experiments/%d" % eid, headers=H(keys[0]))                      # client 0 shows up
    st = client.get("/api/v1/experiments/%d/clients/status" % eid, headers=H(ADMIN)).get_json()
    assert st["online_count"] == 1 and st["clients"][0]["online"] and st["clients"][1]["state"] == "never joined"
    # simulate 100 s of silence
    con = sqlite3.connect(app.config["DB_PATH"])
    con.execute("UPDATE api_keys SET last_seen = last_seen - 100 WHERE experiment_id=? AND client_index=0", (eid,))
    con.commit(); con.close()
    st = client.get("/api/v1/experiments/%d/clients/status" % eid, headers=H(ADMIN)).get_json()
    assert st["clients"][0]["state"] == "offline" and not st["clients"][0]["online"] and st["clients"][0]["seconds_since_seen"] >= 100
    client.get("/api/v1/experiments/%d" % eid, headers=H(keys[0]))                      # it comes back
    st = client.get("/api/v1/experiments/%d/clients/status" % eid, headers=H(ADMIN)).get_json()
    assert st["clients"][0]["online"]
    kinds = [a["kind"] for a in client.get("/api/v1/experiments/%d/activity?client=0" % eid, headers=H(ADMIN)).get_json()["activity"]]
    assert kinds == ["reconnected", "joined"]                                           # newest first
    rec = client.get("/api/v1/experiments/%d/activity" % eid, headers=H(ADMIN)).get_json()["activity"][0]
    assert rec["detail"]["offline_seconds"] >= 100
    # permissions: viewers may read, clients may not
    vk = client.post("/api/v1/viewer-keys", json={}, headers=H(ADMIN)).get_json()["api_key"]
    assert client.get("/api/v1/experiments/%d/clients/status" % eid, headers=H(vk)).status_code == 200
    assert client.get("/api/v1/experiments/%d/clients/status" % eid, headers=H(keys[0])).status_code == 403
    assert client.get("/api/v1/experiments/%d/activity" % eid, headers=H(keys[0])).status_code == 403
    assert client.get("/api/v1/experiments/%d/activity?limit=x" % eid, headers=H(ADMIN)).status_code == 400


def test_status_shows_update_received_this_round(client, exp):
    eid, keys = exp
    rng = np.random.default_rng(1)
    client.post("/api/v1/experiments/%d/updates" % eid, json=dict(round=0, n_samples=10, update=enc(vec(rng))), headers=H(keys[2]))
    st = client.get("/api/v1/experiments/%d/clients/status" % eid, headers=H(ADMIN)).get_json()["clients"]
    assert st[2]["state"] == "update received" and st[2]["updates_sent"] == 1 and st[3]["state"] == "never joined"


# ---------------------------------------------------------------- 2. activity history
def test_activity_records_updates_and_flags(client, exp):
    eid, keys = exp
    run_rounds(client, eid, keys, 8)
    act = client.get("/api/v1/experiments/%d/activity?limit=500" % eid, headers=H(ADMIN)).get_json()["activity"]
    kinds = {a["kind"] for a in act}
    assert {"joined", "update_sent", "flagged"} <= kinds
    sent = [a for a in act if a["kind"] == "update_sent" and a["client"] == 0]
    assert len(sent) == 8 and sent[0]["detail"]["round"] == 8
    flagged = [a for a in act if a["kind"] == "flagged"]
    assert {a["client"] for a in flagged} == {4}                                        # only the attacker
    assert flagged[0]["detail"]["trust"] < flagged[0]["detail"]["median"]
    assert len(client.get("/api/v1/experiments/%d/activity?limit=3" % eid, headers=H(ADMIN)).get_json()["activity"]) == 3
    only = client.get("/api/v1/experiments/%d/activity?kind=flagged" % eid, headers=H(ADMIN)).get_json()["activity"]
    assert only and {a["kind"] for a in only} == {"flagged"}
    assert client.get("/api/v1/experiments/%d/activity?kind=bogus" % eid, headers=H(ADMIN)).status_code == 400


# ---------------------------------------------------------------- 3. detection metrics
def test_detection_metrics_with_declared_truth(client, exp):
    eid, keys = exp
    run_rounds(client, eid, keys, 8)
    d = client.get("/api/v1/experiments/%d/detection" % eid, headers=H(ADMIN)).get_json()
    assert d["available"] and d["rounds_with_truth"] == 8
    r = d["relative_rule"]
    assert r["tp"] + r["fn"] == 8 and r["tp"] + r["fp"] + r["fn"] + r["tn"] == 40       # 5 clients x 8 rounds
    assert r["fp"] == 0 and r["precision"] == 1.0 and r["recall"] > 0.5 and 0 < r["f1"] <= 1 and r["false_positive_rate"] == 0
    assert d["detection_delay_rounds"]["4"] is not None


def test_detection_unavailable_without_truth_and_bad_flag(client, exp):
    eid, keys = exp
    run_rounds(client, eid, keys, 2, declare=False)
    d = client.get("/api/v1/experiments/%d/detection" % eid, headers=H(ADMIN)).get_json()
    assert d["available"] is False and "no ground truth" in d["note"]
    r = client.post("/api/v1/experiments/%d/updates" % eid, json=dict(round=2, n_samples=1, update=enc(np.ones(8)), declared_malicious="yes"), headers=H(keys[0]))
    assert r.status_code == 400


def test_metrics_edge_cases():
    # no flags at all and no attackers: precision/recall/F1 undefined (None), FPR 0
    d = detection([dict(round=1, trust=[1, 1, 1], malicious=[], flagged=[], flagged_rel=[])])
    assert d["relative_rule"]["precision"] is None and d["relative_rule"]["recall"] is None and d["relative_rule"]["f1"] is None
    assert d["relative_rule"]["false_positive_rate"] == 0
    # worked example, checked by hand: truth {0}; relative misses in round 2 then catches; fixed rule also flags client 1 twice
    R = [dict(round=1, trust=[1, 1, 1], malicious=[], flagged=[], flagged_rel=[]),
         dict(round=2, trust=[1, 1, 1], malicious=[0], flagged=[0, 1], flagged_rel=[]),
         dict(round=3, trust=[1, 1, 1], malicious=[0], flagged=[0, 1], flagged_rel=[0])]
    d = detection(R)
    assert (d["relative_rule"]["tp"], d["relative_rule"]["fp"], d["relative_rule"]["fn"], d["relative_rule"]["tn"]) == (1, 0, 1, 7)
    assert (d["fixed_rule"]["tp"], d["fixed_rule"]["fp"], d["fixed_rule"]["fn"], d["fixed_rule"]["tn"]) == (2, 2, 0, 5)
    assert d["fixed_rule"]["precision"] == 0.5 and d["fixed_rule"]["recall"] == 1.0 and d["fixed_rule"]["false_positive_rate"] == pytest.approx(2 / 7)
    assert d["detection_delay_rounds"] == {"0": 1}


# ---------------------------------------------------------------- 4. export
def test_export_csv(client, exp):
    eid, keys = exp
    run_rounds(client, eid, keys, 4)
    r = client.get("/api/v1/experiments/%d/export.csv" % eid, headers=H(ADMIN))
    assert r.status_code == 200 and r.mimetype == "text/csv" and "attachment" in r.headers["Content-Disposition"]
    rows = list(csv.reader(io.StringIO(r.get_data(as_text=True))))
    assert rows[0][:3] == ["round", "accuracy", "gamma"] and "trust_4" in rows[0] and "weight_0" in rows[0] and "malicious_4" in rows[0]
    assert len(rows) == 5 and [x[0] for x in rows[1:]] == ["1", "2", "3", "4"]
    last, col = rows[-1], {name: i for i, name in enumerate(rows[0])}
    assert float(last[col["trust_4"]]) < float(last[col["trust_0"]])                      # the attacker has the lowest trust
    assert last[col["malicious_4"]] == "1" and last[col["malicious_0"]] == "0"
    assert abs(sum(float(last[col["weight_%d" % i]]) for i in range(5)) - 1) < 1e-6
    vk = client.post("/api/v1/viewer-keys", json={}, headers=H(ADMIN)).get_json()["api_key"]
    assert client.get("/api/v1/experiments/%d/export.csv" % eid, headers=H(vk)).status_code == 200
    assert client.get("/api/v1/experiments/%d/export.csv" % eid, headers=H(keys[0])).status_code == 403
    assert client.get("/api/v1/experiments/%d/export.csv" % eid).status_code == 401
    assert client.get("/api/v1/experiments/999/export.csv", headers=H(ADMIN)).status_code == 404
    actions = [a["action"] for a in client.get("/api/v1/audit", headers=H(ADMIN)).get_json()["audit"]]
    assert "experiment.export" in actions


def test_export_csv_of_imported_run(client):
    rounds = [dict(round=1, accuracy=0.5, trust_honest=0.9, trust_bad=0.2), dict(round=2, accuracy=0.6, trust_honest=0.8, trust_bad=0.1)]
    eid = client.post("/api/v1/import", json=dict(name="imp", rounds=rounds), headers=H(ADMIN)).get_json()["id"]
    rows = list(csv.reader(io.StringIO(client.get("/api/v1/experiments/%d/export.csv" % eid, headers=H(ADMIN)).get_data(as_text=True))))
    assert rows[0] == ["round", "accuracy", "gamma", "trust_honest", "trust_bad"] and rows[2][:2] == ["2", "0.6"]


# ---------------------------------------------------------------- 5. deployment hardening + migration
def test_security_headers_and_hsts_option(tmp_path, monkeypatch):
    c = create_app(str(tmp_path / "a.db"), admin_key=ADMIN).test_client()
    h = c.get("/healthz").headers
    assert "default-src 'self'" in h["Content-Security-Policy"] and "frame-ancestors 'none'" in h["Content-Security-Policy"]
    assert "Strict-Transport-Security" not in h
    monkeypatch.setenv("TRUSTFED_HTTPS", "1")
    c2 = create_app(str(tmp_path / "b.db"), admin_key=ADMIN).test_client()
    assert "max-age=31536000" in c2.get("/healthz").headers["Strict-Transport-Security"]


def test_old_database_is_migrated(tmp_path):
    p = str(tmp_path / "old.db")
    con = sqlite3.connect(p)
    con.executescript("""CREATE TABLE api_keys(id INTEGER PRIMARY KEY, key_hash TEXT UNIQUE NOT NULL, role TEXT NOT NULL, experiment_id INTEGER,
        client_index INTEGER, label TEXT, created_at REAL NOT NULL, revoked INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE updates(id INTEGER PRIMARY KEY, experiment_id INTEGER NOT NULL, round_no INTEGER NOT NULL, client_index INTEGER NOT NULL,
        n_samples INTEGER NOT NULL, payload BLOB NOT NULL, created_at REAL NOT NULL);""")
    con.commit(); con.close()
    db.init(p)
    db.init(p)                                                                          # running it twice must be harmless
    con = db.connect(p)
    assert "last_seen" in [r["name"] for r in con.execute("PRAGMA table_info(api_keys)")]
    assert "declared_malicious" in [r["name"] for r in con.execute("PRAGMA table_info(updates)")]
    assert con.execute("SELECT COUNT(*) c FROM activity").fetchone()["c"] == 0
    con.close()
