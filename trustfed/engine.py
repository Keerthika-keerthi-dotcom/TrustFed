"""Trust engine (pure numpy). Same formulas as the experiment script fl_trust_v4.py.

Per round: clip update norms -> coordinate-wise median reference -> cosine score ->
EMA trust -> warm-up / floor -> adaptive gamma -> aggregation weights -> flags.

Note on the median: PyTorch's median returns the LOWER middle value for an even count and
numpy averages the two. The experiments used PyTorch, so `median_mode="lower"` is the default
here to match them. std uses ddof=1 for the same reason.
"""
from __future__ import annotations
import numpy as np

EPS = 1e-12
DEFAULTS = dict(mode="trustfed", alpha=0.8, p=1.0, warmup=3, floor=0.1, thr=0.3, k=2.0,
                clip=2.0, flag_rel=0.5, auto_aggregate=False,
                min_clients=None,        # partial participation: aggregate when at least this many clients sent (None = all of them)
                round_timeout_s=0.0,     # with min_clients < n: after this many seconds since the first update, aggregate with who is there (0 = wait for all)
                recovery=False,          # adaptive trust recovery (opt-in, default OFF so the published results are unchanged)
                trim=0.2,                # trimmed_mean: fraction removed from each end, per coordinate
                krum_f=None,             # krum: assumed number of attackers (None = the largest the method allows, (k-3)//2)
                recovery_rate=0.1, recovery_after=3, recovery_penalty=0.1, recovery_good=0.7, recovery_bad=0.25)
BASELINES = ("median", "trimmed_mean", "krum")           # existing robust aggregation methods, for comparison with TrustFed
MODES = ("trustfed", "fedavg") + BASELINES


def median0(U: np.ndarray, mode: str = "lower") -> np.ndarray:
    if mode == "lower":
        return np.sort(U, axis=0)[(U.shape[0] - 1) // 2]
    return np.median(U, axis=0)


def clip_updates(U: np.ndarray, factor: float, median_mode: str = "lower") -> np.ndarray:
    if factor <= 0:
        return U
    norms = np.linalg.norm(U, axis=1)
    cap = factor * median0(norms[:, None], median_mode)[0]
    scale = np.minimum(1.0, cap / (norms + EPS))
    return U * scale[:, None]


def validate_config(cfg: dict | None) -> dict:
    c = dict(DEFAULTS)
    c.update(cfg or {})
    if c["mode"] not in MODES:
        raise ValueError("mode must be one of %s" % (MODES,))
    if not 0 <= c["alpha"] < 1: raise ValueError("alpha must be in [0, 1)")
    if c["p"] <= 0: raise ValueError("p must be > 0")
    if not 0 <= int(c["warmup"]) <= 100: raise ValueError("warmup must be 0..100")
    if not 0 <= c["floor"] <= 1: raise ValueError("floor must be in [0, 1]")
    if not 0 <= c["thr"] <= 1: raise ValueError("thr must be in [0, 1]")
    if c["k"] < 0: raise ValueError("k must be >= 0")
    if c["clip"] < 0: raise ValueError("clip must be >= 0")
    if not 0 < c["flag_rel"] <= 1: raise ValueError("flag_rel must be in (0, 1]")
    c["warmup"] = int(c["warmup"])
    c["auto_aggregate"] = bool(c["auto_aggregate"])
    if c["min_clients"] is not None:
        c["min_clients"] = int(c["min_clients"])
        if c["min_clients"] < 3: raise ValueError("min_clients must be at least 3 (the median reference needs 3 clients)")
    if float(c["round_timeout_s"]) < 0: raise ValueError("round_timeout_s must be >= 0")
    c["round_timeout_s"] = float(c["round_timeout_s"])
    if not 0 <= c["trim"] < 0.5: raise ValueError("trim must be in [0, 0.5)")
    if c["krum_f"] is not None and int(c["krum_f"]) < 0: raise ValueError("krum_f must be >= 0")
    c["recovery"] = bool(c["recovery"])
    if not 0 <= c["recovery_rate"] <= 1: raise ValueError("recovery_rate must be in [0, 1]")
    if not 0 <= c["recovery_penalty"] < 1: raise ValueError("recovery_penalty must be in [0, 1)")
    if int(c["recovery_after"]) < 1: raise ValueError("recovery_after must be >= 1")
    c["recovery_after"] = int(c["recovery_after"])
    if not 0 <= c["recovery_bad"] <= c["recovery_good"] <= 1: raise ValueError("need 0 <= recovery_bad <= recovery_good <= 1")
    return c


class TrustEngine:
    """Stateful engine. State = trust vector T (plus streak counters when recovery is on); JSON-serialisable via state()."""

    def __init__(self, n_clients: int, config: dict | None = None, T=None, median_mode: str = "lower"):
        if n_clients < 3:
            raise ValueError("need at least 3 clients for a median reference")
        self.cfg = validate_config(config)
        if self.cfg["min_clients"] is not None and self.cfg["min_clients"] > n_clients:
            raise ValueError("min_clients (%d) is larger than the number of clients (%d)" % (self.cfg["min_clients"], n_clients))
        self.n = n_clients
        self.median_mode = median_mode
        self.good = np.zeros(n_clients, int)
        self.bad = np.zeros(n_clients, int)
        if isinstance(T, dict):                                   # state saved with recovery on
            self.good = np.asarray(T.get("good", self.good), int).copy()
            self.bad = np.asarray(T.get("bad", self.bad), int).copy()
            T = T["T"]
        self.T = np.ones(n_clients) if T is None else np.asarray(T, float).copy()

    def state(self):
        t = [float(x) for x in self.T]
        if self.cfg["recovery"]:
            return dict(T=t, good=[int(x) for x in self.good], bad=[int(x) for x in self.bad])
        return t

    @property
    def min_needed(self) -> int:
        return self.cfg["min_clients"] or self.n

    def step(self, U: np.ndarray, sizes, rnd: int, active=None) -> dict:
        """U: [n_clients, params] float array of updates (new - global). rnd is 0-based.
        active: optional bool mask of the clients that really sent an update this round (partial participation).
        Rows of absent clients are ignored; their trust is left unchanged and their weight is 0."""
        U = np.asarray(U, float)
        if U.shape[0] != self.n:
            raise ValueError("expected %d updates, got %d" % (self.n, U.shape[0]))
        act = np.ones(self.n, bool) if active is None else np.asarray(active, bool)
        if act.shape != (self.n,):
            raise ValueError("active must have one entry per client")
        idx = np.flatnonzero(act)
        c = self.cfg
        if len(idx) < (3 if c["mode"] == "trustfed" else 1):
            raise ValueError("need updates from at least %d clients, have %d" % (3 if c["mode"] == "trustfed" else 1, len(idx)))
        if not np.all(np.isfinite(U[idx])):
            raise ValueError("updates contain NaN or inf")
        n_all = np.asarray(sizes, float)
        if np.any(n_all[idx] <= 0):
            raise ValueError("sizes must be positive")
        Ua, na = U[idx], n_all[idx]
        raw_a = np.linalg.norm(Ua, axis=1)
        zeros_f, zeros_b = np.zeros(self.n), np.zeros(self.n, bool)
        full = lambda v, fill=0.0, dt=float: self._expand(idx, v, fill, dt)
        base = dict(active=[int(i) for i in idx], raw_norms=full(raw_a), cos=zeros_f.copy(), norm_ratio=zeros_f.copy(),
                    clipped=zeros_b.copy(), boosted=zeros_b.copy(), penalised=zeros_b.copy())
        if c["mode"] == "fedavg":
            w = na / na.sum()
            return dict(base, U=np.where(act[:, None], U, 0.0), weights=full(w), trust=np.ones(self.n), flagged=zeros_b.copy(),
                        flagged_rel=zeros_b.copy(), gamma=1.0)
        if c["mode"] in BASELINES:
            delta, w = _baseline(c, Ua)
            return dict(base, U=np.where(act[:, None], U, 0.0), weights=full(w), trust=np.ones(self.n), flagged=zeros_b.copy(),
                        flagged_rel=zeros_b.copy(), gamma=1.0, delta=delta)
        cap_ref = float(median0(raw_a[:, None], self.median_mode)[0])
        norm_ratio = raw_a / (cap_ref + EPS)
        clipped = (norm_ratio > c["clip"]) if c["clip"] > 0 else np.zeros(len(idx), bool)
        Uc = clip_updates(Ua, c["clip"], self.median_mode)
        ref = median0(Uc, self.median_mode)
        cos = (Uc @ ref) / (np.linalg.norm(Uc, axis=1) * np.linalg.norm(ref) + EPS)
        s = np.clip(cos, 0.0, None) ** c["p"]
        Ta = c["alpha"] * self.T[idx] + (1 - c["alpha"]) * s
        boosted = penalised = np.zeros(len(idx), bool)
        if c["recovery"] and rnd >= c["warmup"]:
            ms = float(median0(s[:, None], self.median_mode)[0])
            if ms > 1e-9:                                         # relative to the group, so it adapts to long runs
                good, bad = s >= c["recovery_good"] * ms, s < c["recovery_bad"] * ms
            else:
                good = bad = np.zeros(len(idx), bool)
            self.good[idx] = np.where(good, self.good[idx] + 1, 0)
            self.bad[idx] = np.where(bad, self.bad[idx] + 1, 0)
            boosted = self.good[idx] >= c["recovery_after"]
            penalised = self.bad[idx] >= c["recovery_after"]
            Ta = np.where(boosted, Ta + c["recovery_rate"] * (1 - Ta), Ta)
            Ta = np.where(penalised, Ta * (1 - c["recovery_penalty"]), Ta)
        self.T[idx] = Ta
        eff = np.ones(len(idx)) if rnd < c["warmup"] else np.maximum(Ta, c["floor"])
        gamma = 1.0 + c["k"] * float(np.std(eff, ddof=1))
        w = na * eff ** gamma
        w = w / w.sum()
        after = rnd >= c["warmup"]
        med_T = median0(Ta[:, None], self.median_mode)[0]
        return dict(base, U=self._expand(idx, Uc, 0.0, rows=True, n=self.n), weights=full(w), trust=self.T.copy(),
                    flagged=(self.T < c["thr"]) & after, flagged_rel=(self.T < c["flag_rel"] * med_T) & after,   # absent clients keep their last trust, so their flag does not flicker
                    gamma=gamma, cos=full(cos), norm_ratio=full(norm_ratio), clipped=full(clipped, False, bool),
                    boosted=full(boosted, False, bool), penalised=full(penalised, False, bool))

    def _expand(self, idx, v, fill=0.0, dtype=float, rows=False, n=None):
        v = np.asarray(v)
        if rows:
            out = np.zeros((n, v.shape[1]))
            out[idx] = v
            return out
        out = np.full(self.n, fill, dtype=dtype)
        out[idx] = v
        return out


def _baseline(c: dict, Ua: np.ndarray):
    """Median / trimmed mean / Krum over the updates that took part. Returns (aggregated update, weights for display).
    Median and trimmed mean have no per-client weights (uniform is shown); Krum picks one client (weight 1)."""
    k = Ua.shape[0]
    if c["mode"] == "median":
        return np.median(Ua, axis=0), np.full(k, 1.0 / k)
    if c["mode"] == "trimmed_mean":
        t = int(np.floor(c["trim"] * k))
        S = np.sort(Ua, axis=0)
        return S[t:k - t].mean(axis=0), np.full(k, 1.0 / k)
    f = (k - 3) // 2 if c["krum_f"] is None else min(int(c["krum_f"]), (k - 3) // 2)
    f = max(f, 0)
    d2 = ((Ua[:, None, :] - Ua[None, :, :]) ** 2).sum(-1)
    m = max(k - f - 2, 1)
    scores = np.array([np.sort(np.delete(d2[i], i))[:m].sum() for i in range(k)])
    pick = int(np.argmin(scores))
    w = np.zeros(k)
    w[pick] = 1.0
    return Ua[pick].copy(), w


def aggregate(global_model: np.ndarray, result: dict) -> np.ndarray:
    if "delta" in result:                                          # median / trimmed mean / Krum
        return global_model + result["delta"]
    return global_model + (result["weights"][:, None] * result["U"]).sum(axis=0)
