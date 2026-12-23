"""Experiment comparison: summarise each experiment from its stored rounds and put them side by side.

Only stored numbers are used. If something was not recorded (no ground truth, no accuracy), it is reported as None.
"""
from __future__ import annotations
from .metrics import detection


def has_detector(cfg: dict, rounds: list, name: str = "") -> bool:
    if cfg.get("mode") == "fedavg":
        return False
    if cfg.get("mode") == "trustfed":
        return True
    if "fedavg" in name.lower() and "trustfed" not in name.lower():
        return False
    return any(r.get("flagged_rel") or r.get("flagged") for r in rounds)


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def summarise(exp: dict, rounds: list) -> dict:
    cfg = exp.get("config") or {}
    acc = [r.get("accuracy") for r in rounds]
    accs = [a for a in acc if a is not None]
    det = has_detector(cfg, rounds, exp.get("name", ""))
    last = rounds[-1] if rounds else {}
    tr = last.get("trust") if isinstance(last.get("trust"), list) else None
    method = {"trustfed": "TrustFed", "fedavg": "FedAvg", "median": "Coordinate-wise median", "trimmed_mean": "Trimmed mean", "krum": "Krum"}.get(cfg.get("mode"), "TrustFed" if det else "unknown")
    out = dict(method=method, id=exp["id"], name=exp["name"], source=exp["source"], n_clients=exp["n_clients"], rounds=len(rounds), has_detector=det,
               accuracy=acc, final_accuracy=accs[-1] if accs else None, best_accuracy=max(accs) if accs else None,
               last5_accuracy=_mean(accs[-5:]) if accs else None, min_accuracy=min(accs) if accs else None,
               mean_participants=_mean([len(r["participants"]) if "participants" in r else (len(r["trust"]) if isinstance(r.get("trust"), list) else None) for r in rounds]),
               flagged_now=len(last.get("flagged_rel", [])) if det else None)
    # trust: honest vs malicious (needs ground truth), otherwise just the spread
    mal_rounds = [r for r in rounds if r.get("malicious") and isinstance(r.get("trust"), list)]
    if det and tr is not None:
        out["trust_mean"], out["trust_min"], out["trust_max"] = _mean(tr), min(tr), max(tr)
        if mal_rounds:
            lr = mal_rounds[-1]
            m = set(lr["malicious"])
            bad = [lr["trust"][i] for i in m if i < len(lr["trust"])]
            good = [lr["trust"][i] for i in range(len(lr["trust"])) if i not in m]
            out["trust_malicious_last"], out["trust_honest_last"] = _mean(bad), _mean(good)
    # attackers' share of the aggregate, averaged over rounds in which the attack was on
    shares = [sum(r["weights"][i] for i in r["malicious"] if i < len(r["weights"])) for r in mal_rounds if isinstance(r.get("weights"), list)]
    out["attacker_weight_share"] = None if cfg.get("mode") in ("median", "trimmed_mean") else _mean(shares)   # these methods have no per-client weights
    out["attack_rounds"] = len(mal_rounds)
    d = detection(rounds) if det else dict(available=False, note="FedAvg has no detector, so there is nothing to score.")
    out["detection"] = d
    if det and tr is not None:
        out["trust_series_mean"] = [_mean(r["trust"]) if isinstance(r.get("trust"), list) else None for r in rounds]
    return out


def _delta(a, b):
    return None if a is None or b is None else b - a


def compare(summaries: list) -> dict:
    common = min((s["rounds"] for s in summaries), default=0)
    at_common = []
    for s in summaries:
        at_common.append(s["accuracy"][common - 1] if common and len(s["accuracy"]) >= common else None)
    notes = []
    if len({s["rounds"] for s in summaries}) > 1:
        notes.append("The experiments have different numbers of rounds; 'accuracy at common round' compares them at round %d." % common)
    if len({s["n_clients"] for s in summaries}) > 1:
        notes.append("The experiments have different numbers of clients, so differences may come from the setup, not only from the method.")
    out = dict(experiments=summaries, common_rounds=common, accuracy_at_common_round=at_common, notes=notes)
    if len(summaries) >= 2:
        a, b = summaries[0], summaries[1]

        def rate(s, rule, k):
            d = s["detection"]
            return d[rule][k] if d.get("available") else None
        out["delta_B_minus_A"] = dict(
            final_accuracy=_delta(a["final_accuracy"], b["final_accuracy"]),
            accuracy_at_common_round=_delta(at_common[0], at_common[1]),
            attacker_weight_share=_delta(a["attacker_weight_share"], b["attacker_weight_share"]),
            relative_rule={k: _delta(rate(a, "relative_rule", k), rate(b, "relative_rule", k)) for k in ("precision", "recall", "f1", "false_positive_rate")})
    return out
