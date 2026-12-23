"""End-to-end demo of the platform over HTTP: 10 clients train a softmax-regression model on the
scikit-learn digits dataset (bundled, no download). 3 clients flip labels. Runs FedAvg and TrustFed
as two experiments on the SAME data and SAME start model, then stores test accuracy per round.

This is a small integration demo of the platform (numpy model, 64x10 weights). It is NOT the MNIST CNN
experiment; those results come from fl_trust_v4.py and are imported with scripts/import_experiments.py.

    python scripts/simulate_clients.py --url http://127.0.0.1:8080 --admin-key <KEY> --rounds 15
"""
import argparse, base64, json, sys, urllib.request, urllib.error
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://127.0.0.1:8080")
p.add_argument("--admin-key", required=True)
p.add_argument("--clients", type=int, default=10)
p.add_argument("--bad", type=int, default=3)
p.add_argument("--rounds", type=int, default=15)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()


def call(method, path, key, payload=None):
    req = urllib.request.Request(a.url + path, method=method, headers={"X-API-Key": key, "Content-Type": "application/json"},
                                 data=json.dumps(payload).encode() if payload is not None else None)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        sys.exit("HTTP %d on %s %s: %s" % (e.code, method, path, e.read().decode()))


enc = lambda v: base64.b64encode(np.asarray(v, "<f4").tobytes()).decode()
dec = lambda s: np.frombuffer(base64.b64decode(s), "<f4").astype(np.float64)

from sklearn.datasets import load_digits
X, y = load_digits(return_X_y=True)
X = X / 16.0
rng = np.random.default_rng(a.seed)
idx = rng.permutation(len(X)); X, y = X[idx], y[idx]
ntest = 400
Xte, yte, Xtr, ytr = X[:ntest], y[:ntest], X[ntest:], y[ntest:]
shards = np.array_split(np.arange(len(Xtr)), a.clients)
D = 64 * 10 + 10


def unpack(v):
    return v[:640].reshape(64, 10), v[640:]


def probs(v, X):
    W, b = unpack(v)
    z = X @ W + b
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def local_train(v, X, y, epochs=5, lr=0.5):
    v = v.copy()
    for _ in range(epochs):
        P = probs(v, X)
        P[np.arange(len(y)), y] -= 1
        gW, gb = X.T @ P / len(y), P.mean(0)
        v[:640] -= lr * gW.ravel(); v[640:] -= lr * gb
    return v


def acc(v):
    return float((probs(v, Xte).argmax(1) == yte).mean())


results = {}
for mode in ("fedavg", "trustfed"):
    eid = call("POST", "/api/v1/experiments", a.admin_key, dict(
        name="digits demo, %d of %d clients flip labels, %s" % (a.bad, a.clients, mode), source="simulator-digits",
        n_clients=a.clients, param_dim=D, config=dict(mode=mode, warmup=2)))["id"]
    keys = [c["api_key"] for c in call("POST", "/api/v1/experiments/%d/clients" % eid, a.admin_key, {})["clients"]]
    for rnd in range(a.rounds):
        for ci, k in enumerate(keys):
            m = call("GET", "/api/v1/experiments/%d/model" % eid, k)
            g = dec(m["model"])
            ys = ytr[shards[ci]]
            if ci < a.bad:
                ys = (ys + 1) % 10                      # label-flipping attacker
            new = local_train(g, Xtr[shards[ci]], ys)
            call("POST", "/api/v1/experiments/%d/updates" % eid, k, dict(round=rnd, n_samples=len(ys), update=enc(new - g)))
        r = call("POST", "/api/v1/experiments/%d/aggregate" % eid, a.admin_key)
        g = dec(call("GET", "/api/v1/experiments/%d/model" % eid, a.admin_key)["model"])
        call("POST", "/api/v1/experiments/%d/metrics" % eid, a.admin_key, dict(round=rnd + 1, accuracy=acc(g)))
    rounds = call("GET", "/api/v1/experiments/%d/rounds" % eid, a.admin_key)["rounds"]
    last5 = float(np.mean([x["accuracy"] for x in rounds[-5:]]))
    results[mode] = last5
    w_bad = sum(rounds[-1]["weights"][:a.bad])
    print("%-9s last-5 accuracy %.3f | final round: attackers' weight share %.3f (fair share %.2f)%s" %
          (mode, last5, w_bad, a.bad / a.clients, " | flagged clients %s" % rounds[-1]["flagged"] if mode == "trustfed" else ""))
    call("POST", "/api/v1/experiments/%d/close" % eid, a.admin_key)
