"""Explainable detection: turn the numbers stored for a round into plain reasons.

Every sentence is built from values the engine really computed in that round (cosine to the group median, update size relative
to the median, the EMA step, the thresholds). Nothing here is guessed or invented: if a value was not stored (for example in an
imported run that predates this feature) the reason that needs it is simply left out.
"""
from __future__ import annotations


def _median_lower(xs):
    xs = sorted(xs)
    return xs[(len(xs) - 1) // 2] if xs else 0.0


def explain_round(rounds: list, index: int, cfg: dict) -> dict:
    """Explain round `index` (0-based position in `rounds`) for every client."""
    d = rounds[index]
    prev = rounds[index - 1] if index > 0 else None
    trust = d.get("trust") or []
    n = len(trust)
    alpha, thr, rel, clip = cfg.get("alpha", 0.8), cfg.get("thr", 0.3), cfg.get("flag_rel", 0.5), cfg.get("clip", 2.0)
    part = d.get("participants")
    part = list(range(n)) if part is None else list(part)
    med_t = _median_lower([trust[i] for i in part]) if part else 0.0
    cos, nr = d.get("cos"), d.get("norm_ratio")
    med_cos = _median_lower([cos[i] for i in part if len(cos) > i]) if isinstance(cos, list) and part else None
    fl_rel, fl_fix = set(d.get("flagged_rel", [])), set(d.get("flagged", []))
    clipped, boosted, penal = set(d.get("clipped", [])), set(d.get("boosted", [])), set(d.get("penalised", []))
    mode = cfg.get("mode")
    out = []
    for i in range(n):
        reasons = []
        t = trust[i]
        t_prev = prev["trust"][i] if prev and isinstance(prev.get("trust"), list) and len(prev["trust"]) > i else None
        last5 = None
        if index >= 5 and isinstance(rounds[index - 5].get("trust"), list) and len(rounds[index - 5]["trust"]) > i:
            last5 = t - rounds[index - 5]["trust"][i]
        took_part = i in part
        if not took_part:
            reasons.append(dict(code="absent", text="Did not send an update this round, so its trust was left unchanged."))
            if i in fl_rel:
                reasons.append(dict(code="still_flagged", value=t, text="Its last known trust %.2f is below %.2f x the median trust (%.2f), so it stays flagged." % (t, rel, med_t)))
        if took_part and mode != "fedavg":
            if isinstance(cos, list) and len(cos) > i:
                c = cos[i]
                if c < -0.05:
                    reasons.append(dict(code="opposite_direction", value=c,
                                        text="Its update points against the group's median direction (cosine %.2f), so its similarity score was 0 this round." % c))
                elif med_cos is not None and med_cos > 0.05 and c < 0.5 * med_cos:
                    reasons.append(dict(code="low_agreement", value=c,
                                        text="Its update agrees much less with the group than the typical client does (cosine %.2f, group median %.2f)." % (max(c, 0.0) if c > -0.005 else c, med_cos)))
            if isinstance(nr, list) and len(nr) > i and i in clipped:
                reasons.append(dict(code="abnormal_norm", value=nr[i],
                                    text="Its update is %.1f times the median update size (limit %.1f times), so it was clipped before aggregation." % (nr[i], clip)))
            if t_prev is not None and t_prev - t >= 0.02:
                score = max(0.0, cos[i]) if isinstance(cos, list) and len(cos) > i else None
                how = (" = %.2f x %.2f + %.2f x %.2f" % (alpha, t_prev, 1 - alpha, score)) if score is not None else ""
                reasons.append(dict(code="trust_dropped", value=t - t_prev,
                                    text="Trust fell from %.2f to %.2f%s." % (t_prev, t, how)))
            if i in fl_rel:
                reasons.append(dict(code="below_relative_threshold", value=t,
                                    text="Trust %.2f is below %.2f x the median trust (%.2f), so it is flagged as suspicious." % (t, rel, med_t)))
            elif i in fl_fix:
                reasons.append(dict(code="below_fixed_threshold", value=t,
                                    text="Only the fixed rule fires: trust %.2f is below %.2f, but it is not low compared with the group median (%.2f). "
                                         "In long runs honest clients also drift under this fixed limit." % (t, thr, med_t)))
            if i in boosted:
                reasons.append(dict(code="recovery_boost", text="Trust recovery is on: it sent consistently good updates, so its trust was raised."))
            if i in penal:
                reasons.append(dict(code="recovery_penalty", text="Trust recovery is on: repeated suspicious updates, so its trust was lowered further."))
        status = "flagged" if i in fl_rel else ("fixed-rule alert only" if i in fl_fix else ("absent" if not took_part else "ok"))
        if not reasons:
            reasons.append(dict(code="ok", text="No suspicious signal this round."))
        out.append(dict(client=i, status=status, trust=t, trust_prev=t_prev, trust_change_5_rounds=last5,
                        weight=(d.get("weights") or [None] * n)[i], cosine=(cos[i] if isinstance(cos, list) and len(cos) > i and took_part else None),
                        norm_ratio=(nr[i] if isinstance(nr, list) and len(nr) > i and took_part else None), participated=took_part, reasons=reasons))
    return dict(round=d.get("round"), median_trust=med_t, thresholds=dict(relative=rel, fixed=thr, clip=clip, alpha=alpha),
                has_diagnostics=isinstance(cos, list), clients=out)
