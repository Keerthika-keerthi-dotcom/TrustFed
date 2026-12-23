import numpy as np
from conftest import ADMIN, H, submit_all
from trustfed.api import enc, create_app


def mk_updates(rng, n=5, d=8, bad=1):
    good = rng.normal(size=d)
    U = np.stack([good + 0.1 * rng.normal(size=d) for _ in range(n)])
    U[:bad] = -3 * good
    return U


# ---------------------------------------------------------------- health, auth
def test_health_is_public(client):
    r = client.get("/healthz")
    assert r.status_code == 200 and r.get_json()["status"] == "ok"


def test_missing_and_invalid_key(client):
    assert client.get("/api/v1/experiments").status_code == 401
    assert client.get("/api/v1/experiments", headers=H("nope")).status_code == 401


def test_roles_are_enforced(client, exp):
    eid, keys = exp
    assert client.get("/api/v1/experiments", headers=H(keys[0])).status_code == 403          # client cannot list
    assert client.post("/api/v1/experiments/%d/aggregate" % eid, headers=H(keys[0])).status_code == 403
    v = client.post("/api/v1/viewer-keys", json={}, headers=H(ADMIN)).get_json()["api_key"]
    assert client.get("/api/v1/experiments", headers=H(v)).status_code == 200
    assert client.post("/api/v1/experiments", json={}, headers=H(v)).status_code == 403
    assert client.get("/api/v1/audit", headers=H(v)).status_code == 403


def test_client_key_is_bound_to_its_experiment(client, exp):
    eid, keys = exp
    r2 = client.post("/api/v1/experiments", json=dict(name="other", n_clients=3, param_dim=4), headers=H(ADMIN))
    other = r2.get_json()["id"]
    assert client.get("/api/v1/experiments/%d/model" % other, headers=H(keys[0])).status_code == 403


def test_rate_limit(tmp_path):
    app = create_app(str(tmp_path / "r.db"), admin_key="k", rate_per_minute=3)
    c = app.test_client()
    codes = [c.get("/api/v1/experiments", headers=H("k")).status_code for _ in range(6)]
    assert 429 in codes and codes[0] == 200


# ---------------------------------------------------------------- validation
def test_create_experiment_validation(client):
    bad = [dict(), dict(name="x"), dict(name="x", n_clients=2, param_dim=4), dict(name="x", n_clients=5, param_dim=0),
           dict(name="x", n_clients=5, param_dim=4, config=dict(alpha=5)), dict(name="x", n_clients=5, param_dim=4, config=dict(mode="zzz"))]
    for b in bad:
        assert client.post("/api/v1/experiments", json=b, headers=H(ADMIN)).status_code == 400, b
    assert client.post("/api/v1/experiments", data="notjson", headers=H(ADMIN)).status_code == 400


def test_update_validation(client, exp):
    eid, keys = exp
    url = "/api/v1/experiments/%d/updates" % eid
    ok = enc(np.ones(8))
    assert client.post(url, json=dict(round=0, n_samples=10, update=enc(np.ones(7))), headers=H(keys[0])).status_code == 400   # wrong length
    assert client.post(url, json=dict(round=0, n_samples=10, update=enc(np.full(8, np.nan))), headers=H(keys[0])).status_code == 400
    assert client.post(url, json=dict(round=0, n_samples=10, update="!!!notbase64"), headers=H(keys[0])).status_code == 400
    assert client.post(url, json=dict(round=3, n_samples=10, update=ok), headers=H(keys[0])).status_code == 409                  # wrong round
    assert client.post(url, json=dict(round=0, n_samples=0, update=ok), headers=H(keys[0])).status_code == 400
    assert client.post(url, json=dict(round=0, n_samples=10, update=ok), headers=H(keys[0])).status_code == 201
    assert client.post(url, json=dict(round=0, n_samples=10, update=ok), headers=H(keys[0])).status_code == 409                  # duplicate


def test_aggregate_requires_all_clients(client, exp):
    eid, keys = exp
    submit_all(client, eid, keys[:3], 0, np.ones((3, 8)))
    r = client.post("/api/v1/experiments/%d/aggregate" % eid, headers=H(ADMIN))
    assert r.status_code == 409


def test_body_size_limit(tmp_path):
    app = create_app(str(tmp_path / "b.db"), admin_key="k", rate_per_minute=1000, max_body_mb=1)
    c = app.test_client()
    r = c.post("/api/v1/experiments", data=b"x" * (2 * 1024 * 1024), headers={**H("k"), "Content-Type": "application/json"})
    assert r.status_code == 413


def test_sql_injection_strings_are_just_data(client):
    r = client.post("/api/v1/experiments", json=dict(name="x'); DROP TABLE experiments;--", n_clients=5, param_dim=4), headers=H(ADMIN))
    assert r.status_code == 201
    assert client.get("/api/v1/experiments", headers=H(ADMIN)).status_code == 200


# ---------------------------------------------------------------- full flow
def test_full_training_flow_downweights_the_attacker(client, exp):
    eid, keys = exp
    rng = np.random.default_rng(0)
    for rnd in range(8):
        m = client.get("/api/v1/experiments/%d/model" % eid, headers=H(keys[0])).get_json()
        assert m["round"] == rnd
        submit_all(client, eid, keys, rnd, mk_updates(rng))
        r = client.post("/api/v1/experiments/%d/aggregate" % eid, headers=H(ADMIN))
        assert r.status_code == 200
    d = r.get_json()
    assert d["trust"][0] < min(d["trust"][1:])
    assert d["weights"][0] < 0.2 / 2                      # fair share is 0.20
    assert 0 in d["flagged_rel"] or 0 in d["flagged"]
    rounds = client.get("/api/v1/experiments/%d/rounds" % eid, headers=H(ADMIN)).get_json()["rounds"]
    assert len(rounds) == 8
    assert client.post("/api/v1/experiments/%d/metrics" % eid, json=dict(round=8, accuracy=0.91), headers=H(ADMIN)).status_code == 200
    assert client.post("/api/v1/experiments/%d/metrics" % eid, json=dict(round=99, accuracy=0.5), headers=H(ADMIN)).status_code == 404
    assert client.post("/api/v1/experiments/%d/metrics" % eid, json=dict(round=8, accuracy=7), headers=H(ADMIN)).status_code == 400


def test_raw_updates_are_deleted_after_aggregation(app, client, exp):
    eid, keys = exp
    submit_all(client, eid, keys, 0, mk_updates(np.random.default_rng(1)))
    client.post("/api/v1/experiments/%d/aggregate" % eid, headers=H(ADMIN))
    from trustfed import db
    con = db.connect(app.config["DB_PATH"])
    assert con.execute("SELECT COUNT(*) FROM updates").fetchone()[0] == 0


def test_fedavg_mode_never_flags(client):
    r = client.post("/api/v1/experiments", json=dict(name="f", n_clients=4, param_dim=4, config=dict(mode="fedavg")), headers=H(ADMIN))
    eid = r.get_json()["id"]
    keys = [c["api_key"] for c in client.post("/api/v1/experiments/%d/clients" % eid, json={}, headers=H(ADMIN)).get_json()["clients"]]
    submit_all(client, eid, keys, 0, mk_updates(np.random.default_rng(2), n=4, d=4))
    d = client.post("/api/v1/experiments/%d/aggregate" % eid, headers=H(ADMIN)).get_json()
    assert d["flagged"] == [] and np.allclose(d["weights"], 0.25)


def test_state_survives_restart(tmp_path):
    path = str(tmp_path / "p.db")
    a1 = create_app(path, admin_key=ADMIN, rate_per_minute=10**6); c1 = a1.test_client()
    eid = c1.post("/api/v1/experiments", json=dict(name="p", n_clients=5, param_dim=8, config=dict(warmup=0)), headers=H(ADMIN)).get_json()["id"]
    keys = [c["api_key"] for c in c1.post("/api/v1/experiments/%d/clients" % eid, json={}, headers=H(ADMIN)).get_json()["clients"]]
    rng = np.random.default_rng(3)
    submit_all(c1, eid, keys, 0, mk_updates(rng))
    t1 = c1.post("/api/v1/experiments/%d/aggregate" % eid, headers=H(ADMIN)).get_json()["trust"]
    a2 = create_app(path, admin_key=ADMIN, rate_per_minute=10**6); c2 = a2.test_client()          # "restart"
    assert c2.get("/api/v1/experiments/%d" % eid, headers=H(ADMIN)).get_json()["current_round"] == 1
    submit_all(c2, eid, keys, 1, mk_updates(rng))
    t2 = c2.post("/api/v1/experiments/%d/aggregate" % eid, headers=H(ADMIN)).get_json()["trust"]
    assert all(abs(a - b) < 0.9 for a, b in zip(t1, t2)) and t2 != t1


def test_client_keys_issued_once_and_stored_hashed(app, client, exp):
    eid, keys = exp
    assert client.post("/api/v1/experiments/%d/clients" % eid, json={}, headers=H(ADMIN)).status_code == 409
    from trustfed import db
    con = db.connect(app.config["DB_PATH"])
    stored = [r[0] for r in con.execute("SELECT key_hash FROM api_keys")]
    assert all(k not in stored for k in keys) and ADMIN not in stored


def test_import_and_audit_log(client):
    r = client.post("/api/v1/import", json=dict(name="imported run", source="torch-logs", n_clients=10,
                    rounds=[dict(round=1, accuracy=0.5), dict(round=2, accuracy=0.7)]), headers=H(ADMIN))
    assert r.status_code == 201
    eid = r.get_json()["id"]
    assert [x["accuracy"] for x in client.get("/api/v1/experiments/%d/rounds" % eid, headers=H(ADMIN)).get_json()["rounds"]] == [0.5, 0.7]
    assert client.post("/api/v1/import", json=dict(name="bad", rounds=["x"]), headers=H(ADMIN)).status_code == 400
    assert client.post("/api/v1/import", json=dict(name="", rounds=[]), headers=H(ADMIN)).status_code == 400
    a = client.get("/api/v1/audit", headers=H(ADMIN)).get_json()["audit"]
    assert any(x["action"] == "experiment.import" for x in a)


def test_metrics_endpoint_needs_admin(client):
    assert client.get("/metrics").status_code == 401
    assert "trustfed_requests_total" in client.get("/metrics", headers=H(ADMIN)).get_data(as_text=True)


def test_security_headers_and_error_shape(client):
    r = client.get("/nope")
    assert r.status_code == 404 and r.get_json()["error"]
    assert client.get("/healthz").headers["X-Content-Type-Options"] == "nosniff"
