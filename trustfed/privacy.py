"""Differential-privacy style protection of client updates: clip, then add Gaussian noise (done on the CLIENT).

  d' = d * min(1, C / ||d||)  +  N(0, (sigma * C)^2 I)

Privacy estimate (honest scope): for ONE release of one client's update we treat the clipped update as having
L2 sensitivity 2C (one client's whole data replaced) and compute the exact (epsilon, delta) of the Gaussian mechanism with the
analytic formula of Balle and Wang (2018): delta(eps) = Phi(a/2 - eps/a) - e^eps Phi(-a/2 - eps/a), a = 2/sigma.
Over T rounds we only quote BASIC composition (T x epsilon, T x delta), which is a loose upper bound.
It is a per-client, per-round estimate for the server seeing each update (local model). It is not a formal accountant,
not tested by a privacy expert, and it ignores that the same data is reused every round beyond basic composition.
"""
from __future__ import annotations
import math
import numpy as np

EPS = 1e-12


def clip_and_noise(delta: np.ndarray, clip: float, noise: float, rng: np.random.Generator) -> np.ndarray:
    if clip <= 0:
        return delta
    d = delta * min(1.0, clip / (np.linalg.norm(delta) + EPS))
    if noise > 0:
        d = d + rng.normal(scale=noise * clip, size=d.shape)
    return d


def _phi(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _delta_of_eps(eps: float, a: float) -> float:
    # exp(eps) * Phi(-a/2 - eps/a) computed in log space for large eps
    t1 = _phi(a / 2.0 - eps / a)
    x = -a / 2.0 - eps / a
    if x < -37:                                                     # Phi(x) ~ pdf(x)/|x|, avoid underflow
        logt = eps + (-0.5 * x * x - 0.5 * math.log(2 * math.pi) - math.log(-x))
        t2 = math.exp(min(logt, 700))
    else:
        t2 = math.exp(min(eps, 700)) * _phi(x)
    return max(t1 - t2, 0.0)


def epsilon(noise: float, delta: float = 1e-5):
    """Smallest epsilon with (epsilon, delta)-DP for one Gaussian release; None when noise == 0 (no privacy claim)."""
    if noise <= 0 or not 0 < delta < 1:
        return None
    a = 2.0 / noise
    if _delta_of_eps(0.0, a) <= delta:
        return 0.0
    lo, hi = 0.0, 1000.0
    if _delta_of_eps(hi, a) > delta:
        return math.inf                                             # noise so small that epsilon > 1000: no meaningful guarantee
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _delta_of_eps(mid, a) > delta:
            lo = mid
        else:
            hi = mid
    return hi


def summary(cfg: dict | None, rounds: int) -> dict:
    cfg = cfg or {}
    noise, clip, delta = float(cfg.get("noise", 0) or 0), float(cfg.get("clip", 0) or 0), float(cfg.get("delta", 1e-5) or 1e-5)
    if clip <= 0:
        return dict(enabled=False, note="no clipping and no noise: updates are sent as they are")
    e = epsilon(noise, delta)
    if e is not None and math.isinf(e):
        out = dict(enabled=True, clip=clip, noise=noise, delta=delta, rounds=rounds, epsilon_per_round=None, epsilon_total_basic=None,
                   note="the noise is so small that epsilon per round is above 1000: no meaningful privacy guarantee")
        return out
    out = dict(enabled=True, clip=clip, noise=noise, delta=delta, rounds=rounds, epsilon_per_round=e,
               note="Estimate for one client and one round (sensitivity 2C, Gaussian mechanism). Basic composition over the rounds is a loose upper bound; this is not a formal privacy audit.")
    if e is None:
        out["note"] = "clipping only, no noise: this gives NO differential-privacy guarantee"
        out["epsilon_total_basic"] = None
    else:
        out["epsilon_total_basic"] = e * rounds
        out["delta_total_basic"] = delta * rounds
    return out


def validate(cfg) -> dict:
    """cfg from a request: {clip, noise, delta}; returns a clean dict or raises ValueError. Empty/None means DP off."""
    if not cfg:
        return {}
    if not isinstance(cfg, dict):
        raise ValueError("dp must be an object {clip, noise, delta}")
    clip, noise, delta = float(cfg.get("clip", 1.0)), float(cfg.get("noise", 0.0)), float(cfg.get("delta", 1e-5))
    if not 0 < clip <= 100:
        raise ValueError("dp.clip must be in (0, 100]")
    if not 0 <= noise <= 10:
        raise ValueError("dp.noise must be in [0, 10]")
    if not 0 < delta < 1:
        raise ValueError("dp.delta must be in (0, 1)")
    return dict(clip=clip, noise=noise, delta=delta)
