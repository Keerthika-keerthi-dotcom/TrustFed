import numpy as np
import pytest
from trustfed.engine import TrustEngine, aggregate, clip_updates, median0, validate_config


def make_updates(rng, n=10, bad=3, d=50):
    """Honest clients share a direction (plus noise); attackers push the opposite way, with a bigger norm."""
    good = rng.normal(size=d)
    U = np.stack([good + 0.3 * rng.normal(size=d) for _ in range(n)])
    U[:bad] = -2.5 * good + 0.3 * rng.normal(size=(bad, d))
    return U


def test_attackers_lose_trust_and_weight():
    rng = np.random.default_rng(0)
    eng = TrustEngine(10, dict(warmup=2))
    for r in range(10):
        res = eng.step(make_updates(rng), [100] * 10, r)
    assert res["trust"][:3].max() < res["trust"][3:].min()
    assert res["weights"][:3].sum() < 0.3 * 0.5          # far below their fair share of 0.30
    assert set(res["flagged"].nonzero()[0]) >= {0, 1, 2}


def test_no_attackers_no_harm_and_equal_weights_in_warmup():
    rng = np.random.default_rng(1)
    eng = TrustEngine(10, dict(warmup=3))
    res = eng.step(make_updates(rng, bad=0), [100] * 10, 0)
    assert np.allclose(res["weights"], 0.1)              # warm-up round: equal weights
    for r in range(1, 10):
        res = eng.step(make_updates(rng, bad=0), [100] * 10, r)
    assert not res["flagged"].any()


def test_fedavg_mode_is_size_weighted_average():
    U = np.arange(12, dtype=float).reshape(4, 3)
    eng = TrustEngine(4, dict(mode="fedavg"))
    res = eng.step(U, [1, 1, 1, 5], 0)
    assert np.allclose(res["weights"], [1/8, 1/8, 1/8, 5/8])
    assert np.allclose(aggregate(np.zeros(3), res), (res["weights"][:, None] * U).sum(0))


def test_floor_keeps_weights_positive():
    rng = np.random.default_rng(2)
    eng = TrustEngine(10, dict(warmup=0, floor=0.1))
    for r in range(20):
        res = eng.step(make_updates(rng), [100] * 10, r)
    assert (res["weights"] > 0).all()


def test_clipping_limits_norm_to_multiple_of_median():
    U = np.ones((5, 4)); U[0] *= 1000
    C = clip_updates(U, 2.0)
    norms = np.linalg.norm(C, axis=1)
    assert norms.max() <= 2.0 * np.linalg.norm(U[1]) + 1e-9


def test_lower_median_matches_torch_convention():
    x = np.array([[1.0], [2.0], [3.0], [10.0]])
    assert median0(x)[0] == 2.0                          # lower of the two middle values
    assert np.median(x) == 2.5


def test_state_roundtrip_is_exact():
    """An engine rebuilt from saved state must behave exactly like the one that kept running."""
    rng = np.random.default_rng(3)
    live = TrustEngine(10)
    rebuilt = None
    for r in range(6):
        U = make_updates(rng)
        if r == 3:
            rebuilt = TrustEngine(10, T=live.state())
        a = live.step(U, [100] * 10, r)
        if rebuilt is not None:
            b = rebuilt.step(U, [100] * 10, r)
            assert np.allclose(a["weights"], b["weights"]) and np.allclose(a["trust"], b["trust"])


@pytest.mark.parametrize("bad", [dict(mode="x"), dict(alpha=1.0), dict(p=0), dict(floor=2), dict(clip=-1), dict(flag_rel=0)])
def test_config_validation_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        validate_config(bad)


def test_rejects_nan_and_wrong_shapes():
    eng = TrustEngine(5)
    with pytest.raises(ValueError):
        eng.step(np.full((5, 3), np.nan), [1] * 5, 0)
    with pytest.raises(ValueError):
        eng.step(np.ones((4, 3)), [1] * 4, 0)
    with pytest.raises(ValueError):
        TrustEngine(2)


def test_matches_torch_reference_if_torch_is_installed():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    rng = np.random.default_rng(5)
    U = make_updates(rng, n=10, bad=3, d=60)
    cfg = dict(warmup=0, clip=2.0, alpha=0.8, p=1.0, floor=0.1, k=2.0)
    eng = TrustEngine(10, cfg)
    T = torch.ones(10)
    for r in range(4):
        res = eng.step(U, [100] * 10, r)
        Ut = torch.tensor(U, dtype=torch.float64)
        norms = Ut.norm(dim=1); cap = 2.0 * norms.median()
        Ut = Ut * torch.clamp(cap / (norms + 1e-12), max=1.0).unsqueeze(1)
        ref = Ut.median(dim=0).values
        s = torch.clamp(F.cosine_similarity(Ut, ref.unsqueeze(0), dim=1), min=0)
        T = 0.8 * T.double() + 0.2 * s
        eff = torch.clamp(T, min=0.1); gamma = 1 + 2.0 * eff.std().item()
        w = 100 * eff ** gamma; w = w / w.sum()
        assert np.allclose(res["trust"], T.numpy(), atol=1e-6)
        assert np.allclose(res["weights"], w.numpy(), atol=1e-6)
