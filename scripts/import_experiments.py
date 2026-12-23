"""Import our real PyTorch experiment runs (data/experiment_runs.json, parsed from the team's logs and
summary CSV) into the platform database, one experiment per run and method.

    python scripts/import_experiments.py --url http://127.0.0.1:8080 --admin-key <KEY>
"""
import argparse, json, os, sys, urllib.request, urllib.error

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://127.0.0.1:8080")
p.add_argument("--admin-key", required=True)
p.add_argument("--file", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "experiment_runs.json"))
a = p.parse_args()
runs = json.load(open(a.file))
n = 0
for r in runs:
    if r.get("summaryOnly"):
        continue  # no per-round data recorded for these; they appear in the static dashboard only
    for m, v in r["methods"].items():
        rounds = []
        for i in range(len(v["acc"])):
            rounds.append(dict(round=i + 1, accuracy=v["acc"][i], fairness_gap=v["gap"][i], trust_bad=v["trust_bad"][i],
                               trust_honest=v["trust_honest"][i], w_bad=v["w_bad"][i], norm_bad=v["norm_bad"][i], norm_honest=v["norm_honest"][i]))
        name = "MNIST CNN | %s | %s | %d attackers | %d rounds | seed %d" % (
            m, "non-IID %s classes" % r["shards"] if r["noniid"] else "IID", r["bad"], r["rounds"], r["seed"])
        body = json.dumps(dict(name=name, source="torch-logs", n_clients=r["clients"], config=dict(method=m, seed=r["seed"]), rounds=rounds)).encode()
        req = urllib.request.Request(a.url + "/api/v1/import", data=body, method="POST", headers={"X-API-Key": a.admin_key, "Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=60).read()
        except urllib.error.HTTPError as e:
            sys.exit("import failed: %s %s" % (e.code, e.read().decode()))
        n += 1
print("imported %d experiments" % n)
