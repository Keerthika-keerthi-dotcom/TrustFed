"""Real comparison of TrustFed with existing aggregation methods (no hand-typed numbers).

Methods
  fedavg        weighted average of all updates
  fedprox       FedAvg aggregation + proximal term in local training (mu = 0.1, not tuned). FedProx is designed for heterogeneous
                data, NOT as an attack defence, so it is expected to behave like FedAvg under attack.
  median        coordinate-wise median
  trimmed_mean  coordinate-wise trimmed mean, trim 30% from each end (>= the attacker share, which is generous to this baseline)
  krum          Krum with f = 3 (the true number of attackers, which TrustFed does NOT need to know)
  trustfed      this project, default settings, warm-up 2

Scenarios (10 clients, 3 attackers where an attack is listed, 60 rounds, softmax regression, 3 seeds)
  clean_iid        nobody attacks, IID shards
  labelflip_iid    3 label-flipping attackers from round 1
  signflip_iid     3 attackers send -3 x their honest update (scaled model poisoning) from round 1
  clean_noniid     nobody attacks, each client holds 3 digit classes (digits only)
  labelflip_noniid 3 label-flipping attackers + non-IID (digits only)

Datasets: digits and Breast Cancer (healthcare, IID only). Numbers: test accuracy averaged over the last 5 rounds, mean and standard
deviation over seeds. Writes data/baseline_results.json and data/baseline_results.md.

    python scripts/baseline_comparison.py [--seeds 3]
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trustfed import datasets as dsets
from trustfed.engine import TrustEngine, aggregate

N, BAD, ROUNDS, FEDPROX_MU = 10, 3, 60, 0.1
METHODS = ["fedavg", "fedprox", "median", "trimmed_mean", "krum", "trustfed"]
SCENARIOS = {  # name: (attack, classes_per_client, datasets)
    "clean_iid": (None, None, ("digits", "breast-cancer")),
    "labelflip_iid": ("label_flip", None, ("digits", "breast-cancer")),
    "signflip_iid": ("sign_flip", None, ("digits", "breast-cancer")),
    "clean_noniid": (None, 3, ("digits",)),
    "labelflip_noniid": ("label_flip", 3, ("digits",)),
}


def run(method, dataset, attack, cpc, seed):
    Xtr, ytr, Xte, yte, shards = dsets.load(dataset, seed, N, cpc)
    C = dsets.SPECS[dataset]["classes"]
    cfg = dict(mode="fedavg" if method == "fedprox" else method, warmup=2, trim=0.3)
    eng = TrustEngine(N, cfg)
    g = np.zeros(dsets.dim(dataset))
    sizes = [len(s) for s in shards]
    mu = FEDPROX_MU if method == "fedprox" else 0.0
    accs, flagged_last = [], 0
    for r in range(ROUNDS):
        U = np.zeros((N, len(g)))
        for ci in range(N):
            ys = ytr[shards[ci]]
            if attack == "label_flip" and ci < BAD:
                ys = (ys + 1) % C
            d = dsets.train(g, Xtr[shards[ci]], ys, dataset, mu=mu) - g
            if attack == "sign_flip" and ci < BAD:
                d = -3.0 * d
            U[ci] = d
        res = eng.step(U, sizes, r)
        g = aggregate(g, res)
        accs.append(dsets.accuracy(g, Xte, yte, dataset))
        if method == "trustfed":
            flagged_last = len(set(np.flatnonzero(res["flagged_rel"])) & set(range(BAD)))
    return dict(final=float(np.mean(accs[-5:])), curve=accs, attackers_flagged_end=int(flagged_last))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    t0, out = time.time(), {}
    for sc, (attack, cpc, dss) in SCENARIOS.items():
        for ds in dss:
            for m in METHODS:
                runs = [run(m, ds, attack, cpc, s) for s in range(a.seeds)]
                f = [r["final"] for r in runs]
                out["%s|%s|%s" % (ds, sc, m)] = dict(mean=float(np.mean(f)), std=float(np.std(f)), per_seed=f,
                                                     attackers_flagged_end=[r["attackers_flagged_end"] for r in runs] if m == "trustfed" else None)
                print("%-14s %-17s %-13s %.1f%% +- %.1f" % (ds, sc, m, 100 * np.mean(f), 100 * np.std(f)), flush=True)
    base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    json.dump(dict(setup=dict(clients=N, attackers=BAD, rounds=ROUNDS, seeds=a.seeds, fedprox_mu=FEDPROX_MU, trim=0.3,
                              note="accuracy = mean of the last 5 rounds; krum is given the true f=3, trimmed mean trim=0.3; nothing was tuned per scenario"),
                   results=out, seconds=round(time.time() - t0, 1)), open(os.path.join(base, "baseline_results.json"), "w"), indent=1)
    lines = ["| Dataset | Scenario | " + " | ".join(METHODS) + " |", "|---|---|" + "---|" * len(METHODS)]
    for sc, (_, _, dss) in SCENARIOS.items():
        for ds in dss:
            row = [out["%s|%s|%s" % (ds, sc, m)] for m in METHODS]
            best = max(r["mean"] for r in row)
            lines.append("| %s | %s | " % (ds, sc) + " | ".join(("**%.1f%%**" if r["mean"] == best else "%.1f%%") % (100 * r["mean"]) + " +- %.1f" % (100 * r["std"]) for r in row) + " |")
    open(os.path.join(base, "baseline_results.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("saved in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
