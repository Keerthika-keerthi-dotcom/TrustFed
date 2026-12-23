"""Detection metrics from stored rounds.

A round can carry `malicious`: the clients that really were attacking in that round. It exists only where the truth is known
(the live simulation, or a phone/bot client that declares it for evaluation). A real deployment would not have it, so these
numbers evaluate the detector in the demo; they are not something the server could compute on its own in production.
"""
from __future__ import annotations


def _confusion(rounds, key):
    tp = fp = fn = tn = used = 0
    for d in rounds:
        if "malicious" not in d or not isinstance(d.get("trust"), list):
            continue
        used += 1
        mal, fl = set(d["malicious"]), set(d.get(key, []))
        part = d.get("participants")                       # partial participation: absent clients are not evaluated
        for i in (range(len(d["trust"])) if part is None else part):
            m, f = i in mal, i in fl
            tp += m and f
            fp += (not m) and f
            fn += m and (not f)
            tn += (not m) and (not f)
    return used, int(tp), int(fp), int(fn), int(tn)


def _rates(tp, fp, fn, tn):
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec is not None and rec is not None and prec + rec > 0 else None
    fpr = fp / (fp + tn) if fp + tn else None
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec, f1=f1, false_positive_rate=fpr)


def delays(rounds, key):
    """Rounds between a client's first malicious round and the first round it is flagged at or after that (None = never)."""
    first = {}
    for d in rounds:
        for i in d.get("malicious", []) if "malicious" in d else []:
            first.setdefault(i, d.get("round"))
    out = {}
    for i, r0 in first.items():
        hit = next((d.get("round") for d in rounds if d.get("round") is not None and r0 is not None and d["round"] >= r0 and i in d.get(key, [])), None)
        out[str(i)] = None if hit is None else hit - r0
    return out


def detection(rounds):
    used, *c_rel = _confusion(rounds, "flagged_rel")
    if used == 0:
        return dict(available=False, rounds_with_truth=0,
                    note="no ground truth was recorded for this experiment, so precision and recall cannot be computed")
    _, *c_fix = _confusion(rounds, "flagged")
    return dict(available=True, rounds_with_truth=used,
                relative_rule=_rates(*c_rel), fixed_rule=_rates(*c_fix),
                detection_delay_rounds=delays(rounds, "flagged_rel"),
                note="Counted over every client in every round with known truth. Evaluation only: a real deployment has no ground truth.")
