import base64
import numpy as np
import pytest
from conftest import ADMIN, H
from trustfed.api import enc

pytest.importorskip("sklearn")
D = 650


def make(client, n=4, mode="trustfed"):
    r = client.post("/api/v1/phone/experiments", json=dict(n_clients=n, mode=mode), headers=H(ADMIN))
    assert r.status_code == 201, r.get_json()
    j = r.get_json()
    return j["id"], [c["api_key"] for c in j["clients"]]


def test_phone_create_validation_and_admin_only(client):
    assert client.post("/api/v1/phone/experiments", json={}).status_code == 401
    assert client.post("/api/v1/phone/experiments", json=dict(n_clients=2), headers=H(ADMIN)).status_code == 400
    assert client.post("/api/v1/phone/experiments", json=dict(n_clients="x"), headers=H(ADMIN)).status_code == 400
    assert client.post("/api/v1/phone/experiments", json=dict(mode="nope"), headers=H(ADMIN)).status_code == 400
    eid, keys = make(client, 3)
    assert client.post("/api/v1/phone/experiments", json={}, headers=H(keys[0])).status_code == 403


def test_shard_is_per_client_and_client_only(client):
    eid, keys = make(client, 4)
    sizes, seen = 0, []
    for i, k in enumerate(keys):
        s = client.get("/api/v1/experiments/%d/shard" % eid, headers=H(k)).get_json()
        assert s["client_index"] == i and s["dim"] == 64
        raw = base64.b64decode(s["x"])
        assert len(raw) == s["n_samples"] * 64 and len(s["y"]) == s["n_samples"]
        assert max(raw) <= 16 and set(s["y"]) <= set(range(10))
        sizes += s["n_samples"]
        seen.append(raw)
    assert sizes == 1797 - 400 and len(set(seen)) == 4            # shards are disjoint partitions of the training split
    assert client.get("/api/v1/experiments/%d/shard" % eid, headers=H(ADMIN)).status_code == 403
    # a normal (non-phone) experiment has no shards
    r = client.post("/api/v1/experiments", json=dict(name="t", n_clients=3, param_dim=8), headers=H(ADMIN))
    e2 = r.get_json()["id"]
    k2 = client.post("/api/v1/experiments/%d/clients" % e2, json={}, headers=H(ADMIN)).get_json()["clients"][0]["api_key"]
    assert client.get("/api/v1/experiments/%d/shard" % e2, headers=H(k2)).status_code == 400


def test_auto_aggregate_runs_when_last_update_arrives(client):
    eid, keys = make(client, 3)
    rng = np.random.default_rng(0)
    for rnd in range(2):
        for j, k in enumerate(keys):
            r = client.post("/api/v1/experiments/%d/updates" % eid, json=dict(round=rnd, n_samples=100, update=enc(rng.normal(size=D) * 0.01)), headers=H(k))
            assert r.status_code == 201
            assert r.get_json()["aggregated"] == (j == len(keys) - 1)
        e = client.get("/api/v1/experiments/%d" % eid, headers=H(ADMIN)).get_json()
        assert e["current_round"] == rnd + 1
    rounds = client.get("/api/v1/experiments/%d/rounds" % eid, headers=H(ADMIN)).get_json()["rounds"]
    assert len(rounds) == 2 and all(0 <= r["accuracy"] <= 1 for r in rounds)          # server-side held-out accuracy
    actors = [a["actor"] for a in client.get("/api/v1/audit", headers=H(ADMIN)).get_json()["audit"] if a["action"] == "round.aggregate"]
    assert all(a.startswith("auto:") for a in actors)


def test_me_shows_only_own_info(client):
    eid, keys = make(client, 3)
    m = client.get("/api/v1/experiments/%d/me" % eid, headers=H(keys[1])).get_json()
    assert m["client_index"] == 1 and m["round"] == 0 and m["trust"] is None and m["expected"] == 3
    rng = np.random.default_rng(1)
    for k in keys:
        client.post("/api/v1/experiments/%d/updates" % eid, json=dict(round=0, n_samples=100, update=enc(rng.normal(size=D) * 0.01)), headers=H(k))
    m = client.get("/api/v1/experiments/%d/me" % eid, headers=H(keys[1])).get_json()
    assert m["round"] == 1 and m["trust"] is not None and 0 <= m["weight"] <= 1 and m["accuracy"] is not None
    assert set(m) == {"client_index", "status", "round", "accuracy", "trust", "weight", "flagged", "received_this_round", "expected"}
    assert client.get("/api/v1/experiments/%d/me" % eid).status_code == 401


def test_client_page_and_manifest_are_served(client):
    r = client.get("/client")
    assert r.status_code == 200 and b"TrustFed client" in r.data
    assert client.get("/static/manifest.json").status_code == 200
