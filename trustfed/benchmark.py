"""Offline federated runs used for the privacy / attack experiments and for the method recommendation.

Everything is computed by really training the softmax model on the chosen dataset (no stored or typed numbers).
"""
from __future__ import annotations
import numpy as np
from . import datasets as dsets, attacks as atk, privacy
from .engine import TrustEngine, aggregate

METHODS = ("fedavg", "median", "trimmed_mean", "krum", "trustfed")


def run(method: str, dataset: str, attack: str | None, attackers: int, n: int = 10, rounds: int = 40, seed: int = 0,
        classes_per_client: int | None = None, dp_noise: float | None = None, dp_clip: float = 1.0, trim: float = 0.3):
    """One federated run. Returns dict(final=mean accuracy of the last 5 rounds, curve, attackers_flagged_end, honest_flagged_end)."""
    Xtr, ytr, Xte, yte, shards = dsets.load(dataset, seed, n, classes_per_client)
    C = dsets.SPECS[dataset]["classes"]
    eng = TrustEngine(n, dict(mode=method, warmup=2, trim=trim, krum_f=attackers if method == "krum" and attackers else None))
    rng = np.random.default_rng(seed + 777)
    g = np.zeros(dsets.dim(dataset))
    sizes = [len(s) for s in shards]
    accs, res = [], None
    for r in range(rounds):
        U = np.zeros((n, len(g)))
        for ci in range(n):
            ys = ytr[shards[ci]]
            bad = attack is not None and ci < attackers
            if bad and atk.flips_labels(attack):
                ys = (ys + 1) % C
            d = dsets.train(g, Xtr[shards[ci]], ys, dataset) - g
            if bad:
                d = atk.transform(attack, d, rng)
            if dp_noise is not None:
                d = privacy.clip_and_noise(d, dp_clip, dp_noise, rng)
            U[ci] = d
        res = eng.step(U, sizes, r)
        g = aggregate(g, res)
        accs.append(dsets.accuracy(g, Xte, yte, dataset))
    fl = set(int(i) for i in np.flatnonzero(res["flagged_rel"])) if method == "trustfed" else set()
    from sklearn.metrics import precision_recall_fscore_support
    pred = dsets.probs(g, Xte, dataset).argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(yte, pred, average="macro", zero_division=0)
    return dict(final=float(np.mean(accs[-5:])), curve=accs, precision=float(pr), recall=float(rc), f1=float(f1), attackers_flagged_end=len(fl & set(range(attackers))) if attack else 0,
                honest_flagged_end=len(fl - set(range(attackers if attack else 0))))


def recommend(dataset: str = "digits", attack: str | None = "label_flip", attackers: int = 3, n: int = 10, rounds: int = 40,
              seeds: int = 3, classes_per_client: int | None = None, dp_noise: float | None = None, dp_clip: float = 1.0):
    """Run every aggregation method on a simulated scenario like the user's and rank them by held-out accuracy."""
    rows = []
    for m in METHODS:
        runs = [run(m, dataset, attack, attackers, n, rounds, s, classes_per_client, dp_noise, dp_clip) for s in range(seeds)]
        f = [x["final"] for x in runs]
        rows.append(dict(method=m, mean=float(np.mean(f)), std=float(np.std(f)), per_seed=f))
    rows.sort(key=lambda r: -r["mean"])
    best = rows[0]
    margin = max(0.01, best["std"])                               # within 1 accuracy point or one std of the best = not separable
    tied = [r["method"] for r in rows if best["mean"] - r["mean"] <= margin]
    gap = best["mean"] - rows[1]["mean"]
    confidence = "clear" if gap > max(0.02, 2 * max(best["std"], rows[1]["std"])) else "close"
    why = ("%s has the highest mean accuracy (%.1f%%)." % (best["method"], 100 * best["mean"]))
    if len(tied) > 1:
        why += " Not separable from: %s (within %.1f points / one standard deviation), so treat them as a tie." % (", ".join(t for t in tied if t != best["method"]), 100 * margin)
    return dict(scenario=dict(dataset=dataset, attack=attack, attackers=attackers if attack else 0, clients=n, rounds=rounds, seeds=seeds,
                              non_iid=bool(classes_per_client), dp_noise=dp_noise, dp_clip=dp_clip if dp_noise is not None else None),
                ranking=rows, recommended=best["method"], tied=tied, confidence=confidence, reason=why,
                caveats=["Simulated clients on a public dataset with a small softmax model; your real data may behave differently.",
                         "%d seeds only: gaps smaller than the standard deviation are noise." % seeds,
                         "Krum is given the true number of attackers and trimmed mean trims 30%; TrustFed is not told either.",
                         "Accuracy is the only criterion here; TrustFed also gives trust scores, flags and reasons, the other methods do not."])


def compare_attacks(dataset: str = "digits", attackers: int = 3, n: int = 10, rounds: int = 40, seeds: int = 3,
                    methods=("fedavg", "trustfed"), classes_per_client: int | None = None):
    """Every attack type (plus a no-attack baseline) against the chosen methods, by really training. One row per attack."""
    rows = []
    for name in (None,) + tuple(atk.ATTACKS):
        cells = {}
        for m in methods:
            runs = [run(m, dataset, name, attackers, n, rounds, sd, classes_per_client) for sd in range(seeds)]
            f = [x["final"] for x in runs]
            cells[m] = dict(mean=float(np.mean(f)), std=float(np.std(f)),
                            flagged=float(np.mean([x["attackers_flagged_end"] for x in runs])) if m == "trustfed" and name else None,
                            false_flags=float(np.mean([x["honest_flagged_end"] for x in runs])) if m == "trustfed" and name else None)
        gap = (cells["trustfed"]["mean"] - cells["fedavg"]["mean"]) if "trustfed" in cells and "fedavg" in cells else None
        rows.append(dict(attack=name or "none", label=atk.ATTACKS.get(name, "No attack (clean baseline)"), results=cells, trustfed_minus_fedavg=gap,
                         damaging=None if name is None else None))
    clean = {m: next(r for r in rows if r["attack"] == "none")["results"][m]["mean"] for m in methods}
    for r in rows:                                             # an attack is "damaging" when it costs FedAvg more than 3 points
        if r["attack"] != "none" and "fedavg" in methods:
            r["damaging"] = clean["fedavg"] - r["results"]["fedavg"]["mean"] > 0.03
    return dict(scenario=dict(dataset=dataset, attackers=attackers, clients=n, rounds=rounds, seeds=seeds, methods=list(methods), non_iid=bool(classes_per_client)),
                rows=rows,
                caveats=["Simulated clients on a public dataset with a small softmax model; accuracy is the mean of the last 5 rounds over %d seeds." % seeds,
                         "Differences smaller than the standard deviation are noise.",
                         "An attack that barely lowers FedAvg is not a meaningful test: TrustFed cannot improve on it."])


def research(dataset: str = "digits", attackers: int = 3, n: int = 10, rounds: int = 40, seeds: int = 3, classes_per_client: int = 3, attack: str = "label_flip"):
    """IID against non-IID, with and without an attack, FedAvg against TrustFed. Accuracy is the mean of the last 5 rounds;
    precision, recall and F1 are macro averages of the final global model on the held-out test split. All numbers come from real training."""
    scen = [("IID, no attack", None, None), ("IID, %s" % attack, attack, None),
            ("non-IID, no attack", None, classes_per_client), ("non-IID, %s" % attack, attack, classes_per_client)]
    rows = []
    for label, atk_name, cpc in scen:
        cells = {}
        for m in ("fedavg", "trustfed"):
            runs = [run(m, dataset, atk_name, attackers, n, rounds, sd, cpc) for sd in range(seeds)]
            cell = {}
            for k in ("final", "precision", "recall", "f1"):
                v = [r[k] for r in runs]
                cell[k] = float(np.mean(v))
                cell[k + "_std"] = float(np.std(v))
            if m == "trustfed" and atk_name:
                cell["attackers_flagged"] = float(np.mean([r["attackers_flagged_end"] for r in runs]))
                cell["honest_flagged"] = float(np.mean([r["honest_flagged_end"] for r in runs]))
            cells[m] = cell
        rows.append(dict(scenario=label, attack=atk_name, non_iid=cpc is not None, results=cells,
                         trustfed_minus_fedavg=cells["trustfed"]["final"] - cells["fedavg"]["final"]))
    return dict(scenario=dict(dataset=dataset, attackers=attackers, clients=n, rounds=rounds, seeds=seeds, attack=attack, classes_per_client=classes_per_client),
                rows=rows,
                caveats=["Simulated clients on the Digits dataset with a small softmax model; %d seeds, so gaps smaller than the standard deviation are noise." % seeds,
                         "Non-IID means each client sees only %d of the 10 digit classes." % classes_per_client,
                         "Precision, recall and F1 are macro averages over the 10 digit classes (how well the model classifies digits), not attack detection scores.",
                         "In the non-IID setups every client's update differs from the median, so all trust scores fall below the 0.1 floor and TrustFed gives every client the same weight: it then behaves exactly like FedAvg. Honest clients are not penalised, but attackers are not stopped either. This is a known limit of the method."])
