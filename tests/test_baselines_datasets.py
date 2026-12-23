"""Tests for: baseline aggregators (median, trimmed mean, Krum), FedProx, the Breast Cancer dataset, phone/live dataset option, device labels."""
import base64, os, tempfile, time
import numpy as np
import pytest
from conftest import ADMIN, H
from trustfed.api import create_app, enc
from trustfed.engine import TrustEngine, aggregate, validate_config

pytest.importorskip("sklearn")
from trustfed import datasets as dsets


# ======================================================== baselines in the engine
def poisoned(n=7, bad=2, dim=5):
    rng = np.random.default_rng(0)
    U = np.stack([np.ones(dim) + rng.normal(size=dim) * 0.01 for _ in range(n)])
    U[:bad] = -50.0
    return U


def run_mode(mode, U, **cfg):
    e = TrustEngine(len(U), dict(mode=mode, warmup=0, **cfg))
    r = e.step(U, [10] * len(U), 0)
    return aggregate(np.zeros(U.shape[1]), r), r


def test_fedavg_is_destroyed_but_median_and_krum_are_not():
    U = poisoned()
    fa, _ = run_mode("fedavg", U)
    md, _ = run_mode("median", U)
    kr, rk = run_mode("krum", U)
    assert fa[0] < -10 and abs(md[0] - 1) < 0.1 and abs(kr[0] - 1) < 0.1
    assert rk["weights"].sum() == 1.0 and rk["weights"][:2].sum() == 0.0          # Krum picked an honest client


def test_trimmed_mean_needs_enough_trimming():
    U = poisoned(n=10, bad=3)
    weak, _ = run_mode("trimmed_mean", U, trim=0.2)       # trims 2 per side but 3 attackers: still pulled down
    ok, _ = run_mode("trimmed_mean", U, trim=0.3)         # trims 3 per side: attackers removed
    assert weak[0] < 0.5 and abs(ok[0] - 1) < 0.1


def test_baselines_exact_values_on_a_tiny_example():
    U = np.array([[1.0, 10.0], [2.0, 20.0], [2.9, 29.0], [4.0, 40.0], [100.0, 1000.0]])
    md, _ = run_mode("median", U)
    tm, _ = run_mode("trimmed_mean", U, trim=0.2)         # k=5, t=1: mean of the middle three
    assert np.allclose(md, [2.9, 29.0]) and np.allclose(tm, [(2 + 2.9 + 4) / 3, (20 + 29 + 40) / 3])
    kr, r = run_mode("krum", U)                           # f=(5-3)//2=1, m=k-f-2=2 nearest neighbours, scores by hand: 465, 182.8, 204, 526, huge
    assert list(kr) == [2.0, 20.0] and r["weights"].argmax() == 1


def test_baselines_work_with_partial_participation_and_validate():
    U = poisoned(n=8, bad=2)
    for mode in ("median", "trimmed_mean", "krum"):
        e = TrustEngine(8, dict(mode=mode, warmup=0))
        act = np.array([True] * 6 + [False] * 2)
        r = e.step(U, [10] * 8, 0, active=act)
        assert r["weights"][6:].sum() == 0 and r["active"] == [0, 1, 2, 3, 4, 5]
        assert np.all(np.isfinite(aggregate(np.zeros(5), r)))
    with pytest.raises(ValueError):
        validate_config(dict(mode="nope"))
    with pytest.raises(ValueError):
        validate_config(dict(trim=0.5))
    with pytest.raises(ValueError):
        validate_config(dict(krum_f=-1))


def test_api_runs_a_median_experiment(client):
    r = client.post("/api/v1/experiments", json=dict(name="median run", n_clients=5, param_dim=4, config=dict(mode="median")), headers=H(ADMIN))
    assert r.status_code == 201, r.get_json()
    eid = r.get_json()["id"]
    keys = [k["api_key"] for k in client.post("/api/v1/experiments/%d/clients" % eid, json={}, headers=H(ADMIN)).get_json()["clients"]]
    for i, k in enumerate(keys):
        u = np.full(4, -40.0 if i == 0 else 1.0)
        assert client.post("/api/v1/experiments/%d/updates" % eid, json=dict(round=0, n_samples=10, update=enc(u)), headers=H(k)).status_code == 201
    assert client.post("/api/v1/experiments/%d/aggregate" % eid, json={}, headers=H(ADMIN)).status_code == 200
    m = client.get("/api/v1/experiments/%d/model" % eid, headers=H(keys[0])).get_json()
    g = np.frombuffer(base64.b64decode(m["model"]), "<f4")
    assert np.allclose(g, 1.0)                                    # the outlier did not move the median


# ======================================================== datasets and FedProx
def test_digits_data_matches_the_original_pipeline_and_breast_cancer_shapes():
    assert dsets.dim("digits") == 650 and dsets.dim("breast-cancer") == 62
    Xtr, ytr, Xte, yte, sh = dsets.load("digits", 0, 10)
    assert len(Xte) == 400 and sum(len(s) for s in sh) == 1797 - 400 and Xtr.max() <= 1.0
    Xtr, ytr, Xte, yte, sh = dsets.load("breast-cancer", 0, 10)
    assert Xtr.shape[1] == 30 and len(Xte) == 143 and sum(len(s) for s in sh) == 569 - 143 and set(ytr) == {0, 1}
    assert abs(Xtr.mean()) < 1e-6                                  # standardised with train statistics
    with pytest.raises(ValueError):
        dsets.load("mnist", 0, 5)


def test_label_skew_shards_cover_everything_once():
    y = np.repeat(np.arange(10), 30)
    sh = dsets.label_skew_shards(y, 10, 3)
    allidx = np.concatenate(sh)
    assert sorted(allidx) == list(range(300))
    assert all(len(set(y[s])) <= 3 for s in sh)


def test_local_training_learns_breast_cancer_and_fedprox_stays_closer():
    Xtr, ytr, Xte, yte, sh = dsets.load("breast-cancer", 0, 5)
    v = np.zeros(dsets.dim("breast-cancer"))
    for _ in range(10):
        v = dsets.train(v, Xtr, ytr, "breast-cancer")
    assert dsets.accuracy(v, Xte, yte, "breast-cancer") > 0.9
    w0 = np.zeros_like(v)
    plain = dsets.train(w0, Xtr[sh[0]], ytr[sh[0]], "breast-cancer", epochs=20)
    prox = dsets.train(w0, Xtr[sh[0]], ytr[sh[0]], "breast-cancer", epochs=20, mu=1.0)
    assert np.linalg.norm(prox - w0) < np.linalg.norm(plain - w0)   # the proximal term pulls the local model toward the global one


# ======================================================== phone clients with the healthcare dataset + device labels
def test_phone_experiment_with_breast_cancer(client):
    assert client.post("/api/v1/phone/experiments", json=dict(dataset="mnist"), headers=H(ADMIN)).status_code == 400
    r = client.post("/api/v1/phone/experiments", json=dict(n_clients=4, dataset="breast-cancer"), headers=H(ADMIN))
    assert r.status_code == 201
    j = r.get_json()
    eid, keys = j["id"], [c["api_key"] for c in j["clients"]]
    exp = client.get("/api/v1/experiments/%d" % eid, headers=H(ADMIN)).get_json()
    assert exp["source"] == "phone-breast-cancer" and exp["param_dim"] == 62
    sh = [client.get("/api/v1/experiments/%d/shard" % eid, headers=H(k)).get_json() for k in keys]
    assert all(s["features"] == 30 and s["classes"] == 2 and s["x_format"] == "float32" and s["dataset"] == "breast-cancer" for s in sh)
    for s in sh:
        assert len(np.frombuffer(base64.b64decode(s["x"]), "<f4")) == s["n_samples"] * 30
    accs = []
    for rnd in range(6):                                          # four "devices" train on their own shards, server aggregates and tests
        m = client.get("/api/v1/experiments/%d/model" % eid, headers=H(keys[0])).get_json()
        g = np.frombuffer(base64.b64decode(m["model"]), "<f4").astype(float)
        for k, s in zip(keys, sh):
            X = np.frombuffer(base64.b64decode(s["x"]), "<f4").astype(float).reshape(-1, 30)
            d = dsets.train(g, X, np.array(s["y"]), "breast-cancer") - g
            assert client.post("/api/v1/experiments/%d/updates" % eid, json=dict(round=m["round"], n_samples=s["n_samples"], update=enc(d)), headers=H(k)).status_code == 201
        rd = client.get("/api/v1/experiments/%d/rounds" % eid, headers=H(ADMIN)).get_json()["rounds"]
        accs.append(rd[-1]["accuracy"])
    assert accs[-1] > 0.85 and len(accs) == 6


def test_device_labels_in_client_status(client):
    r = client.post("/api/v1/phone/experiments", json=dict(n_clients=3), headers=H(ADMIN)).get_json()
    eid, keys = r["id"], [c["api_key"] for c in r["clients"]]
    ua = "Mozilla/5.0 (Linux; Android 13; CPH2481) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Mobile Safari/537.36"
    client.get("/api/v1/experiments/%d/me" % eid, headers={**H(keys[0]), "User-Agent": ua})
    client.get("/api/v1/experiments/%d/me" % eid, headers={**H(keys[1]), "User-Agent": "Python-urllib/3.12"})
    client.get("/api/v1/experiments/%d/me" % eid, headers={**H(keys[2]), "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36 Edg/124.0"})
    cs = client.get("/api/v1/experiments/%d/clients/status" % eid, headers=H(ADMIN)).get_json()["clients"]
    assert cs[0]["device"] == "Android CPH2481 / Chrome" and cs[1]["device"] == "script (bot)" and cs[2]["device"] == "Windows / Edge"


# ======================================================== live simulation with the healthcare dataset
def test_live_with_breast_cancer():
    d = tempfile.mkdtemp()
    app = create_app(os.path.join(d, "l.db"), admin_key=ADMIN, rate_per_minute=100000)
    c = app.test_client()
    assert c.post("/api/v1/live/start", json=dict(dataset="mnist"), headers=H(ADMIN)).status_code == 400
    assert c.post("/api/v1/live/start", json=dict(max_rounds=12, interval=0.05, dataset="breast-cancer", attack=True), headers=H(ADMIN)).status_code == 201
    t0 = time.time()
    while c.get("/api/v1/live/status", headers=H(ADMIN)).get_json()["state"] == "running":
        assert time.time() - t0 < 90
        time.sleep(0.05)
    s = c.get("/api/v1/live/status", headers=H(ADMIN)).get_json()
    assert s["state"] == "finished", s["error"] and s["dataset"] == "breast-cancer"
    assert s["dataset"] == "breast-cancer"
    eid = s["methods"]["trustfed"]["exp_id"]
    exp = c.get("/api/v1/experiments/%d" % eid, headers=H(ADMIN)).get_json()
    assert "breast-cancer" in exp["name"] and exp["param_dim"] == 62
    assert s["methods"]["trustfed"]["accuracy"][-1] > 0.8
