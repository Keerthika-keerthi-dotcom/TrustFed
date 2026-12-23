"""Attack simulations used by the live demo, the phone/bot clients and the benchmark.

label_flip  the client trains on wrong labels (y -> y+1), a data-poisoning attack
sign_flip   the client sends -3 x its honest update (scaled model poisoning)
noise       the client sends random Gaussian noise whose norm is 3 x the honest update norm
boost       the client sends 10 x its honest update (model replacement style scaling)
free_rider  the client sends (almost) nothing and still takes part in the aggregate

Honest scope: these are simple, well-known simulated attacks. Backdoors, adaptive attackers that try to copy honest
updates, and colluding attackers are NOT implemented.
"""
from __future__ import annotations
import numpy as np

ATTACKS = {
    "label_flip": "Label flipping (wrong labels)",
    "sign_flip": "Sign flipping (-3 x update)",
    "noise": "Random noise update (3 x norm)",
    "boost": "Boosted update (10 x)",
    "free_rider": "Free rider (empty update)",
}


def check(name: str) -> str:
    if name not in ATTACKS:
        raise ValueError("attack must be one of %s" % (sorted(ATTACKS),))
    return name


def flips_labels(name: str) -> bool:
    return name == "label_flip"


def transform(name: str, delta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Update an attacker sends instead of its honest update `delta` (label_flip already acted on the labels, so it is unchanged here)."""
    if name == "sign_flip":
        return -3.0 * delta
    if name == "boost":
        return 10.0 * delta
    if name == "noise":
        z = rng.normal(size=delta.shape)
        return z * (3.0 * np.linalg.norm(delta) / (np.linalg.norm(z) + 1e-12))
    if name == "free_rider":
        return rng.normal(scale=1e-4, size=delta.shape)
    return delta
