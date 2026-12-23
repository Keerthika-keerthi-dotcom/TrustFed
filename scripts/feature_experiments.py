"""Real experiments for the partial-participation and trust-recovery features (no hand-typed numbers).

Runs the same scikit-learn digits simulation as the live demo, offline and deterministic (no server, no threads), and writes
data/new_feature_results.json plus a printed table. Scenarios (10 clients, 3 label-flipping attackers, 3 seeds each):

  attack      attack from round 20 to the end of 60 rounds
  reform      attackers attack rounds 20..39, then behave honestly until round 80 (does trust come back?)
  clean       nobody attacks, 60 rounds (how often are honest clients flagged?)

Each scenario is run with recovery off/on and with 0% / 20% of the clients offline each round (partial participation).

Usage:  python scripts/feature_experiments.py [--seeds 3]
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trustfed.engine import TrustEngine, aggregate
from trustfed.live import D, _load_data, _probs, _train
from trustfed.metrics import detection

N, BAD = 10, 3


def run(scenario, recovery, dropout, seed, rparams=None):
    Xtr, ytr, Xte, yte, shards = _load_data(seed, N)
    rounds_total = {"attack": 60, "reform": 80, "clean": 60}[scenario]
    atk = {"attack": range(19, 60), "reform": range(19, 39), "clean": range(0)}[scenario]
    eng = TrustEngine(N, dict(mode="trustfed", warmup=2, recovery=recovery, **(rparams or {}), **(dict(min_clients=3) if dropout else {})))
    fed = TrustEngine(N, dict(mode="fedavg"))
    g, gf = np.zeros(D), np.zeros(D)
    arng = np.random.default_rng(seed + 12345)
    rows = []
    sizes = [len(s) for s in shards]
    acc_f = []
    for r in range(rounds_total):
        attacking = r in atk
        active = np.ones(N, bool)
        if dropout:
            active = arng.random(N) >= dropout
            while active.sum() < 3:
                active[arng.integers(N)] = True
        U, Uf = np.zeros((N, D)), np.zeros((N, D))
        for ci in np.flatnonzero(active):
            ys = ytr[shards[ci]]
            if attacking and ci < BAD:
                ys = (ys + 1) % 10
            U[ci] = _train(g, Xtr[shards[ci]], ys) - g
            Uf[ci] = _train(gf, Xtr[shards[ci]], ys) - gf
        res = eng.step(U, sizes, r, active=active)
        g = aggregate(g, res)
        gf = aggregate(gf, fed.step(Uf, sizes, r, active=active))
        acc_f.append(float((_probs(gf, Xte).argmax(1) == yte).mean()))
        rows.append(dict(round=r + 1, accuracy=float((_probs(g, Xte).argmax(1) == yte).mean()), trust=[float(x) for x in res["trust"]],
                         weights=[float(x) for x in res["weights"]], flagged=[int(i) for i in np.flatnonzero(res["flagged"])],
                         flagged_rel=[int(i) for i in np.flatnonzero(res["flagged_rel"])], participants=[int(i) for i in res["active"]],
                         malicious=list(range(BAD)) if attacking else []))
    out = dict(final_accuracy=rows[-1]["accuracy"], fedavg_final_accuracy=acc_f[-1])
    if scenario == "attack":
        out["attackers_flagged_at_end"] = int(len(set(rows[-1]["flagged_rel"]) & set(range(BAD))))
        out["attackers_flagged_last10_mean"] = float(np.mean([len(set(x["flagged_rel"]) & set(range(BAD))) for x in rows[-10:]]))
        out["attack_rounds_accuracy_mean"] = float(np.mean([x["accuracy"] for x in rows[19:]]))
        out["fedavg_attack_rounds_accuracy_mean"] = float(np.mean(acc_f[19:]))
    d = detection([x for x in rows if x["malicious"]]) if scenario != "clean" else None
    if d and d["available"]:
        out["relative"], out["fixed"], out["delay"] = d["relative_rule"], d["fixed_rule"], d["detection_delay_rounds"]
    if scenario == "clean":                                          # no attackers: any flag is a false alarm
        fr = [len(set(x["flagged_rel"]) & set(x["participants"])) for x in rows[2:]]
        ff = [len(set(x["flagged"]) & set(x["participants"])) for x in rows[2:]]
        out["false_alarm_rate_relative"] = float(np.sum(fr) / sum(len(x["participants"]) for x in rows[2:]))
        out["false_alarm_rate_fixed"] = float(np.sum(ff) / sum(len(x["participants"]) for x in rows[2:]))
    if scenario == "reform":
        after = rows[39:]
        first = next((x["round"] - 39 for x in after if not (set(x["flagged_rel"]) & set(range(BAD)))), None)
        out["rounds_until_reformed_unflagged"] = first
        out["reformed_trust_end"] = float(np.mean([rows[-1]["trust"][i] for i in range(BAD)]))
        out["honest_trust_end"] = float(np.mean([rows[-1]["trust"][i] for i in range(BAD, N)]))
        out["reformed_flagged_at_end"] = int(len(set(rows[-1]["flagged_rel"]) & set(range(BAD))))
    return out


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    res, t0 = {}, time.time()
    for scenario in ("attack", "reform", "clean"):
        for dropout in (0.0, 0.2):
            if scenario == "clean" and dropout:
                continue
            for recovery in (False, True):
                runs = [run(scenario, recovery, dropout, s) for s in range(a.seeds)]
                key = "%s|dropout=%d%%|recovery=%s" % (scenario, round(dropout * 100), "on" if recovery else "off")
                agg = dict(seeds=a.seeds, final_accuracy=mean([r["final_accuracy"] for r in runs]), fedavg_final_accuracy=mean([r["fedavg_final_accuracy"] for r in runs]))
                for k in ("attack_rounds_accuracy_mean", "fedavg_attack_rounds_accuracy_mean", "false_alarm_rate_relative", "false_alarm_rate_fixed",
                          "reformed_trust_end", "honest_trust_end", "reformed_flagged_at_end", "attackers_flagged_at_end", "attackers_flagged_last10_mean"):
                    if k in runs[0]:
                        agg[k] = mean([r[k] for r in runs])
                if "relative" in runs[0]:
                    for rule in ("relative", "fixed"):
                        for m in ("precision", "recall", "f1", "false_positive_rate"):
                            agg["%s_%s" % (rule, m)] = mean([r[rule][m] for r in runs])
                    agg["mean_detection_delay"] = mean([v for r in runs for v in r["delay"].values()])
                if scenario == "reform":
                    agg["rounds_until_reformed_unflagged_per_seed"] = [r["rounds_until_reformed_unflagged"] for r in runs]
                res[key] = agg
                print(key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in agg.items() if k not in ("seeds",)}, flush=True)
    sweep = {}                                                       # how sensitive is recovery to its "good update" threshold? (dropout 0)
    for good in (0.5, 0.7, 0.9, 1.0):
        rp = dict(recovery_good=good, recovery_bad=min(0.25, good))
        A = [run("attack", True, 0.0, s, rp) for s in range(a.seeds)]
        C = [run("clean", True, 0.0, s, rp) for s in range(a.seeds)]
        sweep["recovery_good=%.1f" % good] = dict(relative_recall=mean([r["relative"]["recall"] for r in A]), fixed_precision=mean([r["fixed"]["precision"] for r in A]),
                                                  fixed_false_positive_rate=mean([r["fixed"]["false_positive_rate"] for r in A]),
                                                  clean_false_alarm_rate_fixed=mean([r["false_alarm_rate_fixed"] for r in C]))
        print("sweep", good, sweep["recovery_good=%.1f" % good], flush=True)
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "new_feature_results.json")
    json.dump(dict(setup=dict(clients=N, attackers=BAD, seeds=a.seeds, model="softmax regression on scikit-learn digits", warmup=2,
                              recovery_params=dict(rate=0.1, after=3, penalty=0.1, good=0.7, bad=0.25),
                              note="recovery_good was chosen after looking at the sweep below, on these same seeds, so treat the recovery numbers as tuned, not as an independent test"),
                    results=res, sensitivity=sweep,
                    seconds=round(time.time() - t0, 1)), open(path, "w"), indent=1)
    print("saved", path, "in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
