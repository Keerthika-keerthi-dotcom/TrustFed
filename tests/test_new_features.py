"""Tests for: partial participation, explainable detection, experiment comparison, PDF report, trust recovery."""
import time
import numpy as np
import pytest
from conftest import ADMIN, H
from trustfed.api import enc
from trustfed.engine import TrustEngine, validate_config
from trustfed import report


def vec(rng, attacker=False, n=8):
    base = np.linspace(1, 2, n)
    return (-base if attacker else base) + rng.normal(size=n) * 0.05


def make_exp(client, n=6, **cfg):
    c = dict(warmup=1, auto_aggregate=True)
    c.update(cfg)
    r = client.post("/api/v1/experiments", json=dict(name="partial", n_clients=n, param_dim=8, config=c), headers=H(ADMIN))
    assert r.status_code == 201, r.get_json()
    eid = r.get_json()["id"]
    keys = [k["api_key"] for k in client.post("/api/v1/experiments/%d/clients" % eid, json={}, headers=H(ADMIN)).get_json()["clients"]]
    return eid, keys


def send(client, eid, key, rnd, u, mal=None):
    body = dict(round=rnd, n_samples=100, update=enc(u))
    if mal is not None:
        body["declared_malicious"] = mal
    return client.post("/api/v1/experiments/%d/updates" % eid, json=body, headers=H(key))


# ======================================================== 1. partial participation (engine)
def test_engine_partial_skips_absent_clients():
    rng = np.random.default_rng(1)
    eng = TrustEngine(6, dict(warmup=1, min_clients=4))
    U = np.stack([vec(rng, attacker=(i == 0)) for i in range(6)])
    for r in range(8):
        act = np.array([True, True, True, True, False, True]) if r >= 1 else np.ones(6, bool)
        res = eng.step(U + rng.normal(size=U.shape) * 0.01, [100] * 6, r, active=act)
    assert res["weights"][4] == 0.0 and abs(res["weights"].sum() - 1) < 1e-9
    assert res["active"] == [0, 1, 2, 3, 5]
    t4 = eng.T[4]
    eng.step(U, [100] * 6, 9, active=np.array([True, True, True, True, False, True]))
    assert eng.T[4] == t4                                         # absent client: trust untouched
    assert eng.T[0] < 0.3 < eng.T[1]                              # the attacker is still caught with 5 of 6 clients
    assert not res["flagged_rel"][4] and not res["flagged"][4]


def test_engine_partial_needs_three_clients_and_valid_config():
    eng = TrustEngine(5, dict(min_clients=3))
    U = np.ones((5, 4))
    with pytest.raises(ValueError):
        eng.step(U, [1] * 5, 0, active=np.array([True, True, False, False, False]))
    with pytest.raises(ValueError):
        TrustEngine(5, dict(min_clients=6))
    with pytest.raises(ValueError):
        validate_config(dict(min_clients=2))
    with pytest.raises(ValueError):
        validate_config(dict(round_timeout_s=-1))


def test_engine_all_active_equals_no_mask():
    rng = np.random.default_rng(2)
    U = np.stack([vec(rng, i == 1) for i in range(6)])
    a, b = TrustEngine(6, dict(warmup=1)), TrustEngine(6, dict(warmup=1))
    for r in range(4):
        x = a.step(U, [100] * 6, r)
        y = b.step(U, [100] * 6, r, active=np.ones(6, bool))
        assert np.allclose(x["weights"], y["weights"]) and np.allclose(x["trust"], y["trust"])


# ======================================================== 2. partial participation (API)
def test_api_partial_round_closes_after_timeout(client):
    eid, keys = make_exp(client, n=5, min_clients=3, round_timeout_s=0.3)
    rng = np.random.default_rng(3)
    for i in range(3):
        r = send(client, eid, keys[i], 0, vec(rng))
        assert r.status_code == 201
    assert r.get_json()["aggregated"] is False                    # quorum reached but the timeout has not passed
    st = client.get("/api/v1/experiments/%d/round-status" % eid, headers=H(ADMIN)).get_json()
    assert st["state"].startswith("quorum reached") and st["received"] == [0, 1, 2] and st["missing"] == [3, 4] and st["partial_enabled"]
    time.sleep(0.4)
    st = client.get("/api/v1/experiments/%d/round-status" % eid, headers=H(ADMIN)).get_json()   # a status poll closes the round
    assert st["collecting_round"] == 2
    rd = client.get("/api/v1/experiments/%d/rounds" % eid, headers=H(ADMIN)).get_json()["rounds"][0]
    assert rd["participants"] == [0, 1, 2] and rd["skipped"] == [3, 4]
    assert rd["weights"][3] == 0 and rd["weights"][4] == 0 and abs(sum(rd["weights"]) - 1) < 1e-9
    assert st["history"][0]["participants"] == 3 and st["history"][0]["of"] == 5


def test_api_partial_too_few_updates_do_not_aggregate(client):
    eid, keys = make_exp(client, n=5, min_clients=4, round_timeout_s=0.1)
    rng = np.random.default_rng(4)
    for i in range(3):
        send(client, eid, keys[i], 0, vec(rng))
    time.sleep(0.2)
    st = client.get("/api/v1/experiments/%d/round-status" % eid, headers=H(ADMIN)).get_json()
    assert st["collecting_round"] == 1 and st["state"] == "waiting for updates"
    r = client.post("/api/v1/experiments/%d/aggregate" % eid, json={}, headers=H(ADMIN))
    assert r.status_code == 409 and "at least 4 of 5" in r.get_json()["error"]
    send(client, eid, keys[3], 0, vec(rng))                       # fourth update reaches the quorum; timeout already passed
    assert client.get("/api/v1/experiments/%d/round-status" % eid, headers=H(ADMIN)).get_json()["collecting_round"] == 2


def test_api_without_min_clients_still_needs_everyone(client):
    eid, keys = make_exp(client, n=4)
    rng = np.random.default_rng(5)
    for i in range(3):
        send(client, eid, keys[i], 0, vec(rng))
    r = client.post("/api/v1/experiments/%d/aggregate" % eid, json={}, headers=H(ADMIN))
    assert r.status_code == 409 and "all 4" in r.get_json()["error"]
    st = client.get("/api/v1/experiments/%d/round-status" % eid, headers=H(ADMIN)).get_json()
    assert st["partial_enabled"] is False and st["missing"] == [3]


def test_api_rejects_bad_partial_config(client):
    r = client.post("/api/v1/experiments", json=dict(name="x", n_clients=5, param_dim=4, config=dict(min_clients=2)), headers=H(ADMIN))
    assert r.status_code == 400


# ======================================================== 3. explainable detection
def test_explain_gives_reasons_from_real_numbers(client):
    eid, keys = make_exp(client, n=5, auto_aggregate=False)
    rng = np.random.default_rng(6)
    for rnd in range(8):
        for i, k in enumerate(keys):
            assert send(client, eid, k, rnd, vec(rng, i == 4), mal=(i == 4)).status_code == 201
        assert client.post("/api/v1/experiments/%d/aggregate" % eid, json={}, headers=H(ADMIN)).status_code == 200
    ex = client.get("/api/v1/experiments/%d/explain" % eid, headers=H(ADMIN)).get_json()
    assert ex["has_diagnostics"] and ex["round"] == 8
    by = {c["client"]: c for c in ex["clients"]}
    bad = by[4]
    codes = {r["code"] for r in bad["reasons"]}
    assert bad["status"] == "flagged" and {"opposite_direction", "below_relative_threshold", "trust_dropped"} <= codes or \
        {"opposite_direction", "below_relative_threshold"} <= codes
    assert bad["cosine"] < 0 and "cosine" in " ".join(r["text"] for r in bad["reasons"])
    assert by[0]["status"] == "ok" and by[0]["reasons"][0]["code"] == "ok" and by[0]["cosine"] > 0.9
    assert any(h["kind"] == "flagged" for h in bad["detection_history"])
    one = client.get("/api/v1/experiments/%d/explain?client=4&round=3" % eid, headers=H(ADMIN)).get_json()
    assert len(one["clients"]) == 1 and one["round"] == 3
    assert client.get("/api/v1/experiments/%d/explain?round=99" % eid, headers=H(ADMIN)).status_code == 404
    assert client.get("/api/v1/experiments/%d/explain?round=x" % eid, headers=H(ADMIN)).status_code == 400


def test_explain_clipped_and_absent_reasons(client):
    eid, keys = make_exp(client, n=5, min_clients=3, round_timeout_s=0.1)
    rng = np.random.default_rng(7)
    for rnd in range(3):
        for i in range(4):                                         # client 4 never sends
            u = vec(rng) * (50 if i == 3 and rnd == 2 else 1)
            send(client, eid, keys[i], rnd, u)
        time.sleep(0.15)
        client.get("/api/v1/experiments/%d/round-status" % eid, headers=H(ADMIN))
    ex = client.get("/api/v1/experiments/%d/explain" % eid, headers=H(ADMIN)).get_json()
    by = {c["client"]: c for c in ex["clients"]}
    assert not by[4]["participated"] and by[4]["reasons"][0]["code"] == "absent" and by[4]["status"] == "absent"
    assert "abnormal_norm" in {r["code"] for r in by[3]["reasons"]}


def test_explain_for_old_runs_without_diagnostics(client):
    rounds = [dict(round=i + 1, accuracy=0.9, trust=[0.9, 0.9, 0.9, 0.1], weights=[.3, .3, .3, .1], flagged=[3], flagged_rel=[3]) for i in range(3)]
    eid = client.post("/api/v1/import", json=dict(name="old", n_clients=4, rounds=rounds), headers=H(ADMIN)).get_json()["id"]
    ex = client.get("/api/v1/experiments/%d/explain" % eid, headers=H(ADMIN)).get_json()
    assert ex["has_diagnostics"] is False
    assert {r["code"] for r in ex["clients"][3]["reasons"]} == {"below_relative_threshold"}      # only what the stored numbers support


# ======================================================== 4. comparison
def import_run(client, name, accs, mal_share, flagged_from, n=4, mode=None):
    rounds = []
    for i, a in enumerate(accs):
        fl = [0] if i >= flagged_from else []
        w = [mal_share] + [(1 - mal_share) / (n - 1)] * (n - 1)
        rounds.append(dict(round=i + 1, accuracy=a, trust=[0.2 if fl else 0.9] + [0.9] * (n - 1), weights=w, flagged_rel=fl, flagged=fl, malicious=[0]))
    cfg = dict(mode=mode) if mode else {}
    return client.post("/api/v1/import", json=dict(name=name, n_clients=n, rounds=rounds, config=cfg), headers=H(ADMIN)).get_json()["id"]


def test_compare_two_experiments_numbers(client):
    a = import_run(client, "FedAvg run", [0.8, 0.7, 0.6, 0.5], 0.25, 99, mode="fedavg")
    b = import_run(client, "TrustFed run", [0.8, 0.85, 0.9, 0.95], 0.1, 1, mode="trustfed")
    r = client.get("/api/v1/compare?ids=%d,%d" % (a, b), headers=H(ADMIN))
    assert r.status_code == 200
    c = r.get_json()
    A, B = c["experiments"]
    assert A["has_detector"] is False and B["has_detector"] is True
    assert A["final_accuracy"] == 0.5 and B["final_accuracy"] == 0.95
    assert abs(c["delta_B_minus_A"]["final_accuracy"] - 0.45) < 1e-9
    assert abs(A["attacker_weight_share"] - 0.25) < 1e-9 and abs(B["attacker_weight_share"] - 0.1) < 1e-9
    assert A["detection"]["available"] is False
    rel = B["detection"]["relative_rule"]                          # client 0 is malicious every round and flagged in rounds 2..4
    assert (rel["tp"], rel["fn"], rel["fp"], rel["tn"]) == (3, 1, 0, 12)
    assert abs(rel["recall"] - 0.75) < 1e-9 and rel["precision"] == 1.0 and rel["false_positive_rate"] == 0.0
    assert B["trust_malicious_last"] == 0.2 and B["trust_honest_last"] == 0.9


def test_compare_validation_and_different_lengths(client):
    a = import_run(client, "A", [0.5, 0.6], 0.2, 99)
    b = import_run(client, "B", [0.5, 0.6, 0.7], 0.2, 99)
    assert client.get("/api/v1/compare?ids=%d" % a, headers=H(ADMIN)).status_code == 400
    assert client.get("/api/v1/compare?ids=%d,%d" % (a, a), headers=H(ADMIN)).status_code == 400
    assert client.get("/api/v1/compare?ids=1,x", headers=H(ADMIN)).status_code == 400
    assert client.get("/api/v1/compare?ids=%d,9999" % a, headers=H(ADMIN)).status_code == 404
    assert client.get("/api/v1/compare?ids=%d,%d" % (a, b)).status_code == 401
    c = client.get("/api/v1/compare?ids=%d,%d" % (a, b), headers=H(ADMIN)).get_json()
    assert c["common_rounds"] == 2 and c["accuracy_at_common_round"] == [0.6, 0.6] and c["notes"]


# ======================================================== 5. PDF report
@pytest.mark.skipif(not report.AVAILABLE, reason="reportlab not installed")
def test_pdf_report_for_real_api_run(client):
    eid, keys = make_exp(client, n=5, auto_aggregate=False)
    rng = np.random.default_rng(8)
    for rnd in range(6):
        for i, k in enumerate(keys):
            send(client, eid, k, rnd, vec(rng, i == 4), mal=(i == 4))
        client.post("/api/v1/experiments/%d/aggregate" % eid, json={}, headers=H(ADMIN))
        client.post("/api/v1/experiments/%d/metrics" % eid, json=dict(round=rnd + 1, accuracy=0.8 + 0.02 * rnd), headers=H(ADMIN))
    r = client.get("/api/v1/experiments/%d/report.pdf" % eid, headers=H(ADMIN))
    assert r.status_code == 200 and r.mimetype == "application/pdf" and r.data[:5] == b"%PDF-" and len(r.data) > 3000
    assert b"trustfed_report_%d.pdf" % eid in r.headers["Content-Disposition"].encode()
    assert client.get("/api/v1/experiments/%d/report.pdf" % eid).status_code == 401
    # report text is built from stored numbers: check the generated conclusion directly
    from trustfed.compare import summarise
    rounds = client.get("/api/v1/experiments/%d/rounds" % eid, headers=H(ADMIN)).get_json()["rounds"]
    s = summarise(dict(id=eid, name="x", source="api", n_clients=5, config=dict(mode="trustfed")), rounds)
    text = " ".join(report.conclusion(dict(id=eid), s, None))
    assert "90.0%" in text and "precision" in text


@pytest.mark.skipif(not report.AVAILABLE, reason="reportlab not installed")
def test_pdf_report_for_imported_run_without_truth_and_empty(client):
    rounds = [dict(round=i + 1, accuracy=0.9, trust=[0.9] * 4, weights=[.25] * 4, flagged=[], flagged_rel=[]) for i in range(4)]
    eid = client.post("/api/v1/import", json=dict(name="no truth & <odd> name", n_clients=4, rounds=rounds), headers=H(ADMIN)).get_json()["id"]
    r = client.get("/api/v1/experiments/%d/report.pdf" % eid, headers=H(ADMIN))
    assert r.status_code == 200 and r.data[:5] == b"%PDF-"
    empty, _ = make_exp(client, n=4)
    assert client.get("/api/v1/experiments/%d/report.pdf" % empty, headers=H(ADMIN)).status_code == 404


# ======================================================== 6. adaptive trust recovery (opt-in)
def test_recovery_off_by_default_and_state_format():
    assert validate_config(None)["recovery"] is False
    e = TrustEngine(4)
    assert isinstance(e.state(), list)
    e2 = TrustEngine(4, dict(recovery=True))
    st = e2.state()
    assert set(st) == {"T", "good", "bad"}
    e3 = TrustEngine(4, dict(recovery=True), T=st)
    assert e3.state() == st


def test_recovery_off_changes_nothing():
    rng = np.random.default_rng(9)
    a, b = TrustEngine(6, dict(warmup=1)), TrustEngine(6, dict(warmup=1, recovery=False, recovery_rate=0.9))
    for r in range(10):
        U = np.stack([vec(rng, i == 0) for i in range(6)])
        x, y = a.step(U, [100] * 6, r), b.step(U, [100] * 6, r)
        assert np.array_equal(x["trust"], y["trust"]) and np.array_equal(x["weights"], y["weights"])


def rounds_to_recover(recovery, level=0.8):
    """Client 0 attacks for 12 rounds and then behaves honestly. Returns how many honest rounds its trust needs to reach `level`."""
    rng = np.random.default_rng(10)
    eng = TrustEngine(6, dict(warmup=1, recovery=recovery))
    for r in range(40):
        U = np.stack([vec(rng, attacker=(i == 0 and r < 12)) for i in range(6)])
        eng.step(U, [100] * 6, r)
        if r >= 12 and eng.T[0] >= level:
            return r - 11
    return None


def test_recovery_helps_a_reformed_client_recover_faster():
    off, on = rounds_to_recover(False), rounds_to_recover(True)
    assert off is not None and on is not None and on < off, (on, off)


def test_recovery_lowers_trust_of_a_persistent_attacker():
    rng = np.random.default_rng(11)
    plain, rec = TrustEngine(6, dict(warmup=1)), TrustEngine(6, dict(warmup=1, recovery=True))
    pen = 0
    for r in range(20):
        U = np.stack([vec(rng, attacker=(i == 0)) for i in range(6)])
        plain.step(U, [100] * 6, r)
        res = rec.step(U, [100] * 6, r)
        pen += bool(res["penalised"][0])
    assert rec.T[0] < plain.T[0] and pen > 0
    assert not res["penalised"][1:].any()                          # honest clients are never penalised


def test_recovery_state_survives_api_roundtrip(client):
    eid, keys = make_exp(client, n=5, auto_aggregate=False, recovery=True)
    rng = np.random.default_rng(12)
    for rnd in range(5):
        for i, k in enumerate(keys):
            send(client, eid, k, rnd, vec(rng, i == 4))
        assert client.post("/api/v1/experiments/%d/aggregate" % eid, json={}, headers=H(ADMIN)).status_code == 200
    rd = client.get("/api/v1/experiments/%d/rounds" % eid, headers=H(ADMIN)).get_json()["rounds"]
    assert 4 in rd[-1]["penalised"] or rd[-1]["trust"][4] < 0.5
    assert rd[-1]["trust"][4] < rd[-1]["trust"][0]


# ======================================================== 7. live simulation: dropout and recovery
def test_live_dropout_and_recovery_flags():
    pytest.importorskip("sklearn")
    from conftest import ADMIN as A
    from trustfed.api import create_app
    import tempfile, os
    d = tempfile.mkdtemp()
    app = create_app(os.path.join(d, "l.db"), admin_key=A, rate_per_minute=100000)
    c = app.test_client()
    assert c.post("/api/v1/live/start", json=dict(dropout=0.9), headers=H(A)).status_code == 400
    r = c.post("/api/v1/live/start", json=dict(max_rounds=10, interval=0.05, dropout=0.3, recovery=True, attack=True), headers=H(A))
    assert r.status_code == 201
    t0 = time.time()
    while c.get("/api/v1/live/status", headers=H(A)).get_json()["state"] == "running":
        assert time.time() - t0 < 90
        time.sleep(0.05)
    s = c.get("/api/v1/live/status", headers=H(A)).get_json()
    assert s["state"] == "finished", s["error"]
    eid = s["methods"]["trustfed"]["exp_id"]
    rd = c.get("/api/v1/experiments/%d/rounds" % eid, headers=H(A)).get_json()["rounds"]
    assert len(rd) == 10 and all(3 <= len(x["participants"]) <= 10 for x in rd)
    assert any(len(x["participants"]) < 10 for x in rd)
    assert all(x["weights"][i] == 0 for x in rd for i in x["skipped"])
    exp = c.get("/api/v1/experiments/%d" % eid, headers=H(A)).get_json()
    assert exp["config"]["recovery"] is True and exp["config"]["min_clients"] == 3
    det = c.get("/api/v1/experiments/%d/detection" % eid, headers=H(A)).get_json()
    assert det["available"]
    assert c.get("/api/v1/experiments/%d/explain" % eid, headers=H(A)).status_code == 200
