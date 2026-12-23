"""Real experiments for the privacy and attack-type features (no hand-typed numbers).

1. Privacy: label-flip attack (3 of 10 clients) with clipping C=1 and Gaussian noise sigma in {off, 0, 0.03, 0.1, 0.3, 1.0};
   FedAvg vs TrustFed accuracy, attackers/honest flagged at the end (TrustFed), and the epsilon estimate per round.
2. Attack types: 3 of 10 clients attack, every aggregation method, 5 attack types (and no attack), digits and breast-cancer.

40 rounds, 3 seeds, accuracy = mean of the last 5 rounds on the held-out test split. Writes data/privacy_results.* and data/attack_type_results.*.

    python scripts/privacy_attack_experiments.py [--seeds 3] [--rounds 40]
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trustfed import benchmark as bm, attacks as atk, privacy

NOISES = [None, 0.0, 0.03, 0.1, 0.3, 1.0]
DATASETS = ("digits", "breast-cancer")


def label(nz):
    return "no DP" if nz is None else ("clip only" if nz == 0 else "sigma=%g" % nz)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=40)
    a = ap.parse_args()
    base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    t0 = time.time()
    priv, lines = {}, ["| Dataset | Privacy | eps per round | FedAvg | TrustFed | attackers flagged (of 3) | honest flagged (of 7) |", "|---|---|---|---|---|---|---|"]
    for ds in DATASETS:
        for nz in NOISES:
            fa = [bm.run("fedavg", ds, "label_flip", 3, rounds=a.rounds, seed=s, dp_noise=nz)["final"] for s in range(a.seeds)]
            tr = [bm.run("trustfed", ds, "label_flip", 3, rounds=a.rounds, seed=s, dp_noise=nz) for s in range(a.seeds)]
            e = privacy.epsilon(nz) if nz else None
            e = None if (e is not None and e == float("inf")) else e
            einf = nz is not None and nz > 0 and e is None
            priv["%s|%s" % (ds, label(nz))] = dict(noise=nz, epsilon_per_round=e, epsilon_above_1000=bool(einf), fedavg=fa, trustfed=[x["final"] for x in tr],
                                                    attackers_flagged_end=[x["attackers_flagged_end"] for x in tr], honest_flagged_end=[x["honest_flagged_end"] for x in tr])
            lines.append("| %s | %s | %s | %.1f%% +- %.1f | %.1f%% +- %.1f | %s | %s |" % (
                ds, label(nz), (">1000" if einf else "n/a") if e is None else "%.1f" % e, 100 * np.mean(fa), 100 * np.std(fa), 100 * np.mean([x["final"] for x in tr]),
                100 * np.std([x["final"] for x in tr]), tr and [x["attackers_flagged_end"] for x in tr], [x["honest_flagged_end"] for x in tr]))
            print(lines[-1], flush=True)
    json.dump(dict(setup=dict(clients=10, attackers=3, attack="label_flip", clip=1.0, delta=1e-5, rounds=a.rounds, seeds=a.seeds, note="epsilon = Gaussian mechanism, sensitivity 2C, one client one round (see trustfed/privacy.py)"),
                   results=priv), open(os.path.join(base, "privacy_results.json"), "w"), indent=1)
    open(os.path.join(base, "privacy_results.md"), "w").write("\n".join(lines) + "\n")

    methods = list(bm.METHODS)
    out, rows = {}, ["| Dataset | Attack | " + " | ".join(methods) + " |", "|---|---|" + "---|" * len(methods)]
    for ds in DATASETS:
        for at in [None] + sorted(atk.ATTACKS):
            vals = []
            for m in methods:
                f = [bm.run(m, ds, at, 3, rounds=a.rounds, seed=s)["final"] for s in range(a.seeds)]
                out["%s|%s|%s" % (ds, at or "none", m)] = dict(mean=float(np.mean(f)), std=float(np.std(f)), per_seed=f)
                vals.append((np.mean(f), np.std(f)))
            best = max(v[0] for v in vals)
            rows.append("| %s | %s | " % (ds, at or "none") + " | ".join(("**%.1f%%**" if v[0] == best else "%.1f%%") % (100 * v[0]) + " +- %.1f" % (100 * v[1]) for v in vals) + " |")
            print(rows[-1], flush=True)
    json.dump(dict(setup=dict(clients=10, attackers=3, rounds=a.rounds, seeds=a.seeds, note="IID shards; krum is given f=3, trimmed mean trims 30%; nothing tuned per attack"), results=out,
                   seconds=round(time.time() - t0, 1)), open(os.path.join(base, "attack_type_results.json"), "w"), indent=1)
    open(os.path.join(base, "attack_type_results.md"), "w").write("\n".join(rows) + "\n")
    print("saved in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
