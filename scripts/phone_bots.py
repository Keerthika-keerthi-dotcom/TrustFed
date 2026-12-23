"""Simulated clients for the phone demo: they play the OTHER clients while real phones join with their own keys.

Create the phone experiment in the console (card "Phone / client app"), copy the printed command, and run it.
The first --attack keys of --keys act as label-flipping attackers. Stops when the experiment is closed.

    python scripts/phone_bots.py --url http://127.0.0.1:8090 --exp 3 --keys KEY1,KEY2,KEY3 --attack 1

Training recipe is the same as the phone page and the server-side simulations (softmax regression, 5 epochs, lr 0.5).
The dataset (digits or Breast Cancer) is chosen when the phone experiment is created; the bots read it from the server.
Bots can run on another laptop too: use --url http://<server laptop IP>:8090.

Extra options
  --attack-type label_flip|sign_flip|noise|boost|free_rider   what the attacking bots do (default label_flip)
  --csv-dir DIR   if the experiment was created with local data (data_mode "local"), each bot reads DIR/client_<index>.csv
                  (features..., label in the last column; make them with scripts/make_client_csvs.py). The server never sees these rows.
If the experiment has a privacy setting (dp), every bot clips its update and adds Gaussian noise before sending, like the phone page.
"""
import argparse, base64, json, sys, time, urllib.request, urllib.error
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://127.0.0.1:8080")
p.add_argument("--exp", type=int, required=True)
p.add_argument("--keys", required=True, help="comma separated client API keys")
p.add_argument("--attack", type=int, default=0, help="how many of the first keys flip their labels")
p.add_argument("--attack-type", default="label_flip", choices=["label_flip", "sign_flip", "noise", "boost", "free_rider"])
p.add_argument("--csv-dir", default=None, help="folder with client_<index>.csv files (for experiments with local data)")
p.add_argument("--pause", type=float, default=1.0, help="seconds to wait between polls")
a = p.parse_args()
keys = [k.strip() for k in a.keys.split(",") if k.strip()]


def call(method, path, key, payload=None):
    req = urllib.request.Request(a.url + path, method=method, headers={"X-API-Key": key, "Content-Type": "application/json"},
                                 data=json.dumps(payload).encode() if payload is not None else None)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read()).get("error", "")
        except Exception:
            msg = ""
        raise RuntimeError("HTTP %d %s" % (e.code, msg)) from None


def train(v, X, y, F, C, epochs=5, lr=0.5):
    v = v.copy()
    for _ in range(epochs):
        z = X @ v[:F * C].reshape(F, C) + v[F * C:]
        z -= z.max(1, keepdims=True)
        P = np.exp(z)
        P /= P.sum(1, keepdims=True)
        P[np.arange(len(y)), y] -= 1
        v[:F * C] -= lr * (X.T @ P / len(y)).ravel()
        v[F * C:] -= lr * P.mean(0)
    return v


rng = np.random.default_rng(12345)


def attack_delta(kind, d):
    if kind == "sign_flip":
        return -3.0 * d
    if kind == "boost":
        return 10.0 * d
    if kind == "noise":
        z = rng.normal(size=d.shape)
        return z * (3.0 * np.linalg.norm(d) / (np.linalg.norm(z) + 1e-12))
    if kind == "free_rider":
        return rng.normal(scale=1e-4, size=d.shape)
    return d


def dp_apply(d, dp):
    if not dp or not dp.get("clip"):
        return d
    d = d * min(1.0, dp["clip"] / (np.linalg.norm(d) + 1e-12))
    return d + rng.normal(scale=dp.get("noise", 0.0) * dp["clip"], size=d.shape) if dp.get("noise", 0) > 0 else d


def read_csv(path, F, C):
    rows = [r.strip().split(",") for r in open(path).read().splitlines() if r.strip() and not r.startswith("#")]
    try:
        float(rows[0][0])
    except ValueError:
        rows = rows[1:]                                          # header
    arr = np.array([[float(x) for x in r] for r in rows])
    if arr.shape[1] != F + 1:
        sys.exit("%s: %d columns, expected %d (features + label)" % (path, arr.shape[1], F + 1))
    y = arr[:, F].astype(int)
    if y.min() < 0 or y.max() >= C:
        sys.exit("%s: labels must be 0..%d" % (path, C - 1))
    return arr[:, :F], y


def local_acc(v, X, y, F, C):
    z = X @ v[:F * C].reshape(F, C) + v[F * C:]
    return float((z.argmax(1) == y).mean())


bots = []
for i, k in enumerate(keys):
    s = call("GET", "/api/v1/experiments/%d/shard" % a.exp, k)
    F, C = s.get("features", 64), s.get("classes", 10)
    if s.get("data_mode") == "local":
        if not a.csv_dir:
            sys.exit("this experiment uses local data: pass --csv-dir with client_<index>.csv files")
        X, y = read_csv("%s/client_%d.csv" % (a.csv_dir.rstrip("/\\"), s["client_index"]), F, C)
    else:
        raw = base64.b64decode(s["x"])
        X = (np.frombuffer(raw, dtype="<f4").astype(float) if s.get("x_format") == "float32" else np.frombuffer(raw, dtype=np.uint8).astype(float) / 16.0).reshape(-1, F)
        y = np.array(s["y"])
    bots.append(dict(key=k, idx=s["client_index"], X=X, y=y, F=F, C=C, evil=i < a.attack, done=-1, dp=s.get("dp")))
    print("bot for client %d ready (%d samples%s)%s%s" % (s["client_index"], len(X), ", own CSV" if s.get("data_mode") == "local" else "",
                                                       " - MALICIOUS (%s)" % a.attack_type if i < a.attack else "", " - privacy noise on" if s.get("dp") else ""))

while True:
    idle = True
    for b in bots:
        m = call("GET", "/api/v1/experiments/%d/model" % a.exp, b["key"])
        if m["status"] != "open":
            print("experiment is %s, stopping" % m["status"])
            sys.exit(0)
        if m["round"] == b["done"]:
            continue
        g = np.frombuffer(base64.b64decode(m["model"]), "<f4").astype(float)
        la = local_acc(g, b["X"], b["y"], b["F"], b["C"])
        y = (b["y"] + 1) % b["C"] if (b["evil"] and a.attack_type == "label_flip") else b["y"]
        d = train(g, b["X"], y, b["F"], b["C"]) - g
        if b["evil"]:
            d = attack_delta(a.attack_type, d)
        d = dp_apply(d, b["dp"])
        try:
            r = call("POST", "/api/v1/experiments/%d/updates" % a.exp, b["key"],
                     dict(round=m["round"], n_samples=len(y), update=base64.b64encode(d.astype("<f4").tobytes()).decode(),
                          declared_malicious=bool(b["evil"]), local_acc=la, **(dict(attack=a.attack_type) if b["evil"] else {})))   # evaluation only: lets the console compute precision/recall
            print("round %d: client %d sent update (%d/%d)%s" % (m["round"] + 1, b["idx"], r["received"], r["expected"], " -> aggregated" if r.get("aggregated") else ""))
        except RuntimeError as e:
            print("round %d: client %d: %s" % (m["round"] + 1, b["idx"], e))
        b["done"] = m["round"]
        idle = False
    time.sleep(a.pause if idle else 0.05)
