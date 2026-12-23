import time
import pytest
from conftest import ADMIN, H

pytest.importorskip("sklearn")


def wait_for(client, states, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = client.get("/api/v1/live/status", headers=H(ADMIN)).get_json()
        if s["state"] in states:
            return s
        time.sleep(0.05)
    raise AssertionError("timed out, last state %s" % s["state"])


def test_live_requires_admin_for_control_and_key_for_status(client):
    assert client.post("/api/v1/live/start", json={}).status_code == 401
    assert client.get("/api/v1/live/status").status_code == 401
    vk = client.post("/api/v1/viewer-keys", json={}, headers=H(ADMIN)).get_json()["api_key"]
    assert client.get("/api/v1/live/status", headers=H(vk)).status_code == 200
    assert client.post("/api/v1/live/start", json={}, headers=H(vk)).status_code == 403
    assert client.post("/api/v1/live/attack", json={"on": True}, headers=H(vk)).status_code == 403
    assert client.post("/api/v1/live/stop", json={}, headers=H(vk)).status_code == 403


def test_live_validation_and_no_run(client):
    for bad in (dict(clients=2), dict(clients=10, bad=5), dict(interval=0), dict(max_rounds=0), dict(max_rounds="x")):
        assert client.post("/api/v1/live/start", json=bad, headers=H(ADMIN)).status_code == 400, bad
    assert client.post("/api/v1/live/attack", json={"on": True}, headers=H(ADMIN)).status_code == 409
    assert client.post("/api/v1/live/stop", json={}, headers=H(ADMIN)).status_code == 409
    assert client.get("/api/v1/live/status", headers=H(ADMIN)).get_json()["state"] == "idle"


def test_live_run_attack_toggle_and_persistence(client):
    r = client.post("/api/v1/live/start", json=dict(max_rounds=14, interval=0.05), headers=H(ADMIN))
    assert r.status_code == 201
    assert client.post("/api/v1/live/start", json={}, headers=H(ADMIN)).status_code == 409   # only one run at a time
    assert client.post("/api/v1/live/attack", json={"on": "yes"}, headers=H(ADMIN)).status_code == 400
    # wait until a few clean rounds exist, then switch the attack on
    t0 = time.time()
    while client.get("/api/v1/live/status", headers=H(ADMIN)).get_json()["round"] < 4:
        assert time.time() - t0 < 60
        time.sleep(0.02)
    r = client.post("/api/v1/live/attack", json={"on": True}, headers=H(ADMIN))
    assert r.status_code == 200
    s = wait_for(client, ("finished", "error", "stopped"))
    assert s["state"] == "finished", s["error"]
    assert s["round"] == 14 and s["error"] is None
    assert any("ON" in e["text"] for e in s["events"])
    tf0 = s["methods"]["trustfed"]
    assert len(tf0["trust_hist"]) == len(tf0["flag_hist"]) == len(tf0["norm_honest"]) == 14
    assert all(len(r) == 10 for r in tf0["trust_hist"])
    assert all(a["kind"] in ("flagged", "cleared") and 0 <= a["client"] < 10 for a in s["alerts"])
    fa, tf = s["methods"]["fedavg"], s["methods"]["trustfed"]
    assert len(fa["accuracy"]) == len(tf["accuracy"]) == 14
    assert abs(sum(tf["weights"]) - 1) < 1e-9
    # TrustFed must give the attackers less weight than their fair share (3 of 10 = 0.3); FedAvg gives exactly the fair share
    # (shards differ by at most one sample, so FedAvg's size-weighted share is 0.3 up to a tiny rounding difference)
    assert fa["bad_share"][-1] == pytest.approx(0.3, abs=0.005)
    assert tf["bad_share"][-1] < 0.3
    # both runs are stored as ordinary experiments with per-round data, and closed
    for m in (fa, tf):
        e = client.get("/api/v1/experiments/%d" % m["exp_id"], headers=H(ADMIN)).get_json()
        assert e["status"] == "closed" and e["current_round"] == 14
        rounds = client.get("/api/v1/experiments/%d/rounds" % m["exp_id"], headers=H(ADMIN)).get_json()["rounds"]
        assert len(rounds) == 14 and all("accuracy" in x for x in rounds)
    actions = [a["action"] for a in client.get("/api/v1/audit", headers=H(ADMIN)).get_json()["audit"]]
    assert "live.start" in actions and "live.attack" in actions


def test_live_stop(client):
    assert client.post("/api/v1/live/start", json=dict(max_rounds=200, interval=0.2), headers=H(ADMIN)).status_code == 201
    time.sleep(0.5)
    r = client.post("/api/v1/live/stop", json={}, headers=H(ADMIN))
    assert r.status_code == 200
    assert r.get_json()["state"] == "stopped"
    # a new run can start afterwards
    assert client.post("/api/v1/live/start", json=dict(max_rounds=2, interval=0.05), headers=H(ADMIN)).status_code == 201
    wait_for(client, ("finished",))


def test_live_run_status_and_detection_metrics(client):
    assert client.post("/api/v1/live/start", json=dict(max_rounds=25, interval=0.05, attack=True), headers=H(ADMIN)).status_code == 201
    t0 = time.time()
    while client.get("/api/v1/live/status", headers=H(ADMIN)).get_json()["round"] < 3:
        assert time.time() - t0 < 60
        time.sleep(0.02)
    tid = client.get("/api/v1/live/status", headers=H(ADMIN)).get_json()["methods"]["trustfed"]["exp_id"]
    st = client.get("/api/v1/experiments/%d/clients/status" % tid, headers=H(ADMIN)).get_json()
    assert st["online_count"] == 10 and st["clients"][0]["state"] == "running"        # simulated clients are online while the run is active
    s = wait_for(client, ("finished", "error"))
    assert s["state"] == "finished", s["error"]
    st = client.get("/api/v1/experiments/%d/clients/status" % tid, headers=H(ADMIN)).get_json()
    assert st["online_count"] == 0 and st["clients"][0]["state"] == "finished"
    d = client.get("/api/v1/experiments/%d/detection" % tid, headers=H(ADMIN)).get_json()
    assert d["available"] and d["rounds_with_truth"] == 25
    r = d["relative_rule"]
    assert r["tp"] + r["fn"] == 25 * 3 and r["tp"] > 0 and r["fp"] == 0               # attack on from round 1: 3 attackers per round
    acts = client.get("/api/v1/experiments/%d/activity?limit=100" % tid, headers=H(ADMIN)).get_json()["activity"]
    assert {a["client"] for a in acts if a["kind"] == "flagged"} <= {0, 1, 2}
