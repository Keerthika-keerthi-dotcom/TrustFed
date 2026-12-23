"""Tests for: attack types, differential-privacy clipping + noise and its epsilon estimate, local-CSV phone experiments,
client performance history and the method recommendation."""
import base64, json, math, os, tempfile, time
import numpy as np
import pytest
from conftest import ADMIN, H
from trustfed.api import create_app, enc
from trustfed import attacks as atk, privacy

pytest.importorskip("sklearn")
from trustfed import datasets as dsets, benchmark


# ======================================================== attacks
def test_attack_transforms():
    rng = np.random.default_rng(0)
    d = np.arange(1.0, 11.0)
    assert np.allclose(atk.transform("sign_flip", d, rng), -3 * d) and np.allclose(atk.transform("boost", d, rng), 10 * d)
    z = atk.transform("noise", d, rng)
    assert abs(np.linalg.norm(z) - 3 * np.linalg.norm(d)) < 1e-9 and not np.allclose(z, d)
    assert np.linalg.norm(atk.transform("free_rider", d, rng)) < 0.01
    assert np.allclose(atk.transform("label_flip", d, rng), d) and atk.flips_labels("label_flip") and not atk.flips_labels("noise")
    with pytest.raises(ValueError):
        atk.check("backdoor")


# ======================================================== privacy
def test_clip_and_noise():
    rng = np.random.default_rng(1)
    d = np.ones(1000) * 3.0                                            # norm ~ 94.9
    c = privacy.clip_and_noise(d, 1.0, 0.0, rng)
    assert abs(np.linalg.norm(c) - 1.0) < 1e-9                         # clipped to C, no noise
    small = np.ones(1000) * 1e-3
    assert np.allclose(privacy.clip_and_noise(small, 1.0, 0.0, rng), small)   # below C: unchanged
    n = privacy.clip_and_noise(np.zeros(200000), 2.0, 0.5, rng)
    assert abs(n.std() - 1.0) < 0.01                                   # noise std = sigma * C = 1.0


def test_epsilon_estimate():
    e = [privacy.epsilon(s) for s in (0.5, 1.0, 2.0, 4.0, 8.0)]
    assert all(a > b for a, b in zip(e, e[1:])) and privacy.epsilon(0) is None
    a = 2.0 / 1.0                                                      # sigma = 1: check the root really satisfies delta(eps) = 1e-5
    assert abs(privacy._delta_of_eps(e[1], a) - 1e-5) / 1e-5 < 1e-3
    assert privacy.epsilon(0.001) == math.inf
    s = privacy.summary(dict(clip=1.0, noise=1.0, delta=1e-5), 10)
    assert s["enabled"] and abs(s["epsilon_total_basic"] - 10 * s["epsilon_per_round"]) < 1e-9
    assert privacy.summary({}, 5)["enabled"] is False
    assert privacy.summary(dict(clip=1.0, noise=0.0), 5)["epsilon_per_round"] is None
    assert privacy.validate(None) == {}
    for bad in (dict(clip=0), dict(noise=-1), dict(delta=2), "x"):
        with pytest.raises(ValueError):
            privacy.validate(bad)


# ======================================================== phone experiment: local data, DP, attacks, history
def make(client, **kw):
    r = client.post("/api/v1/phone/experiments", json=dict(n_clients=4, dataset="breast-cancer", **kw), headers=H(ADMIN))
    assert r.status_code == 201, r.get_json()
    j = r.get_json()
    return j["id"], [c["api_key"] for c in j["clients"]]


def test_phone_validation_and_local_shard(client):
    assert client.post("/api/v1/phone/experiments", json=dict(data_mode="cloud"), headers=H(ADMIN)).status_code == 400
    assert client.post("/api/v1/phone/experiments", json=dict(dp=dict(clip=-1)), headers=H(ADMIN)).status_code == 400
    eid, keys = make(client, data_mode="local", dp=dict(clip=1.0, noise=0.1))
    s = client.get("/api/v1/experiments/%d/shard" % eid, headers=H(keys[0])).get_json()
    assert s["data_mode"] == "local" and s["n_samples"] == 0 and s["x"] == "" and s["y"] == [] and s["features"] == 30
    assert s["dp"]["noise"] == 0.1
    eid2, keys2 = make(client)
    s2 = client.get("/api/v1/experiments/%d/shard" % eid2, headers=H(keys2[0])).get_json()
    assert s2["data_mode"] == "server" and s2["n_samples"] > 0 and s2["dp"] is None


def test_local_csv_training_end_to_end(client, tmp_path):
    """Clients hold their own data (never sent to the server), apply DP and an attack, report local accuracy; history and privacy endpoints use it."""
    eid, keys = make(client, data_mode="local", dp=dict(clip=1.0, noise=0.05))
    Xtr, ytr, _, _, shards = dsets.load("breast-cancer", 0, 4)
    rng = np.random.default_rng(0)
    for rnd in range(6):
        m = client.get("/api/v1/experiments/%d/model" % eid, headers=H(keys[0])).get_json()
        g = np.frombuffer(base64.b64decode(m["model"]), "<f4").astype(float)
        for i, k in enumerate(keys):
            X, y = Xtr[shards[i]], ytr[shards[i]]
            la = dsets.accuracy(g, X, y, "breast-cancer")
            evil = i == 0
            d = dsets.train(g, X, y, "breast-cancer") - g
            if evil:
                d = atk.transform("sign_flip", d, rng)
            d = privacy.clip_and_noise(d, 1.0, 0.05, rng)
            body = dict(round=m["round"], n_samples=len(y), update=enc(d), declared_malicious=evil, local_acc=la)
            if evil:
                body["attack"] = "sign_flip"
            assert client.post("/api/v1/experiments/%d/updates" % eid, json=body, headers=H(k)).status_code == 201
    rounds = client.get("/api/v1/experiments/%d/rounds" % eid, headers=H(ADMIN)).get_json()["rounds"]
    assert len(rounds) == 6 and rounds[-1]["attacks"] == {"0": "sign_flip"} and set(rounds[-1]["local_acc"]) == {"0", "1", "2", "3"}
    h = client.get("/api/v1/experiments/%d/clients/0/history" % eid, headers=H(ADMIN)).get_json()
    assert len(h["rounds"]) == 6 and h["summary"]["rounds_attacking"] == 6 and h["summary"]["attack_types"] == ["sign_flip"]
    assert h["rounds"][-1]["local_accuracy"] is not None and h["rounds"][-1]["trust"] is not None
    h1 = client.get("/api/v1/experiments/%d/clients/1/history" % eid, headers=H(ADMIN)).get_json()
    assert h1["summary"]["rounds_attacking"] == 0 and h1["summary"]["local_accuracy_last"] is not None
    assert client.get("/api/v1/experiments/%d/clients/9/history" % eid, headers=H(ADMIN)).status_code == 404
    p = client.get("/api/v1/experiments/%d/privacy" % eid, headers=H(ADMIN)).get_json()
    assert p["enabled"] and p["rounds"] == 6 and p["epsilon_per_round"] > 0
    assert client.get("/api/v1/experiments/%d/privacy" % make(client)[0], headers=H(ADMIN)).get_json()["enabled"] is False


def test_update_field_validation(client):
    eid, keys = make(client)
    m = client.get("/api/v1/experiments/%d/model" % eid, headers=H(keys[0])).get_json()
    base = dict(round=0, n_samples=10, update=enc(np.zeros(62)))
    assert client.post("/api/v1/experiments/%d/updates" % eid, json=dict(base, attack="backdoor", declared_malicious=True), headers=H(keys[0])).status_code == 400
    assert client.post("/api/v1/experiments/%d/updates" % eid, json=dict(base, local_acc=1.5), headers=H(keys[0])).status_code == 400
    assert client.post("/api/v1/experiments/%d/updates" % eid, json=dict(base, local_acc="x"), headers=H(keys[0])).status_code == 400


def test_attacks_endpoint(client):
    assert set(client.get("/api/v1/attacks", headers=H(ADMIN)).get_json()["attacks"]) == set(atk.ATTACKS)


# ======================================================== live simulation with attack type and privacy
def test_live_attack_type_dp_and_history(client):
    r = client.post("/api/v1/live/start", json=dict(clients=6, bad=1, interval=0.05, max_rounds=8, attack=True, attack_type="sign_flip",
                                                     dp=dict(clip=1.0, noise=0.01), dataset="breast-cancer"), headers=H(ADMIN))
    assert r.status_code == 201 and r.get_json()["attack_type"] == "sign_flip" and r.get_json()["privacy"]["enabled"]
    assert client.post("/api/v1/live/start", json=dict(attack_type="virus"), headers=H(ADMIN)).status_code in (400, 409)
    for _ in range(100):
        st = client.get("/api/v1/live/status", headers=H(ADMIN)).get_json()
        if st["state"] != "running":
            break
        time.sleep(0.1)
    assert st["state"] == "finished"
    eid = st["methods"]["trustfed"]["exp_id"]
    rounds = client.get("/api/v1/experiments/%d/rounds" % eid, headers=H(ADMIN)).get_json()["rounds"]
    assert rounds[-1]["attack_type"] == "sign_flip" and rounds[-1]["attacks"] == {"0": "sign_flip"} and len(rounds[-1]["local_acc"]) == 6
    h = client.get("/api/v1/experiments/%d/clients/0/history" % eid, headers=H(ADMIN)).get_json()
    assert h["summary"]["rounds_attacking"] == 8 and h["summary"]["first_attack_round"] == 1
    p = client.get("/api/v1/experiments/%d/privacy" % eid, headers=H(ADMIN)).get_json()
    assert p["enabled"] and p["noise"] == 0.01


def test_live_attack_type_can_change_while_running(client):
    assert client.post("/api/v1/live/start", json=dict(clients=6, bad=1, interval=0.2, max_rounds=30, dataset="breast-cancer"), headers=H(ADMIN)).status_code == 201
    assert client.post("/api/v1/live/attack", json=dict(on=True, attack_type="boost"), headers=H(ADMIN)).get_json()["attack_type"] == "boost"
    assert client.post("/api/v1/live/attack", json=dict(on=True, attack_type="nope"), headers=H(ADMIN)).status_code == 400
    client.post("/api/v1/live/stop", headers=H(ADMIN))


# ======================================================== benchmark + recommendation
def test_benchmark_run_is_deterministic_and_trustfed_beats_fedavg_under_signflip():
    a = benchmark.run("trustfed", "breast-cancer", "sign_flip", 3, rounds=15, seed=0)
    b = benchmark.run("trustfed", "breast-cancer", "sign_flip", 3, rounds=15, seed=0)
    assert a["final"] == b["final"]
    f = benchmark.run("fedavg", "breast-cancer", "sign_flip", 3, rounds=15, seed=0)
    assert a["final"] > 0.9 and f["final"] < 0.5 and a["attackers_flagged_end"] >= 1


def test_recommend_endpoint(client):
    r = client.post("/api/v1/recommend", json=dict(dataset="breast-cancer", attack="sign_flip", attackers=3, rounds=15, seeds=1), headers=H(ADMIN))
    assert r.status_code == 200
    j = r.get_json()
    assert j["recommended"] != "fedavg" and len(j["ranking"]) == 5 and j["ranking"][0]["method"] == j["recommended"]
    means = [x["mean"] for x in j["ranking"]]
    assert means == sorted(means, reverse=True) and j["confidence"] in ("clear", "close") and j["caveats"]
    fa = [x for x in j["ranking"] if x["method"] == "fedavg"][0]
    assert fa["mean"] < 0.5
    for bad in (dict(dataset="x"), dict(attack="virus"), dict(attackers=6), dict(seeds=9), dict(rounds=3), dict(dp_noise=50),
                dict(dataset="breast-cancer", classes_per_client=3)):
        assert client.post("/api/v1/recommend", json=bad, headers=H(ADMIN)).status_code == 400, bad
    assert client.post("/api/v1/recommend", json={}).status_code == 401
