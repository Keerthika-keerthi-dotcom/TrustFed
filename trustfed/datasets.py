"""Datasets for the live simulation, the phone/web clients and the baseline comparison.

Both datasets ship inside scikit-learn (no download):
  digits         1797 handwritten digits, 64 pixels, 10 classes (the original demo data)
  breast-cancer  569 patients, 30 measurements of a breast-mass biopsy, 2 classes (malignant / benign): a small healthcare example

The model is always a softmax regression: weights [features x classes] followed by the class biases, so
dim = features * classes + classes. Honest scope: these are small public datasets, not hospital data.
"""
from __future__ import annotations
import functools
import numpy as np

SPECS = {
    "digits": dict(features=64, classes=10, test=400, title="Handwritten digits (scikit-learn, 1797 samples, 10 classes)"),
    "breast-cancer": dict(features=30, classes=2, test=143, title="Breast Cancer Wisconsin, diagnostic (scikit-learn, 569 patients, malignant vs benign)"),
}


def check(name: str) -> str:
    if name not in SPECS:
        raise ValueError("dataset must be one of %s" % (sorted(SPECS),))
    return name


def dim(name: str) -> int:
    s = SPECS[check(name)]
    return s["features"] * s["classes"] + s["classes"]


def available() -> bool:
    try:
        import sklearn  # noqa: F401
        return True
    except ImportError:
        return False


@functools.lru_cache(maxsize=4)
def _raw(name: str):
    if name == "digits":
        from sklearn.datasets import load_digits
        X, y = load_digits(return_X_y=True)
        return X / 16.0, y
    from sklearn.datasets import load_breast_cancer
    X, y = load_breast_cancer(return_X_y=True)
    return X.astype(float), y


def label_skew_shards(y_train: np.ndarray, clients: int, classes_per_client: int) -> list:
    """Non-IID split: client c holds `classes_per_client` classes (cyclic assignment); each class is shared among its holders."""
    C = int(y_train.max()) + 1
    holders = {c: [] for c in range(C)}
    for ci in range(clients):
        for j in range(classes_per_client):
            holders[(ci * classes_per_client + j) % C].append(ci)
    parts = [[] for _ in range(clients)]
    for c in range(C):
        idx = np.flatnonzero(y_train == c)
        if not holders[c]:
            holders[c] = [c % clients]
        for h, chunk in zip(holders[c], np.array_split(idx, len(holders[c]))):
            parts[h].extend(chunk.tolist())
    return [np.array(sorted(p), dtype=int) for p in parts]


def load(name: str, seed: int, clients: int, classes_per_client: int | None = None):
    """Returns Xtr, ytr, Xte, yte, shards. The test split is held out and never used for training."""
    check(name)
    X, y = _raw(name)
    idx = np.random.default_rng(seed).permutation(len(X))
    X, y = X[idx], y[idx]
    nte = SPECS[name]["test"]
    Xtr, ytr, Xte, yte = X[nte:], y[nte:], X[:nte], y[:nte]
    if name == "breast-cancer":                        # standardise with the TRAIN statistics only
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    if classes_per_client:
        shards = label_skew_shards(ytr, clients, classes_per_client)
    else:
        shards = np.array_split(np.arange(len(Xtr)), clients)
    return Xtr, ytr, Xte, yte, shards


def probs(v: np.ndarray, X: np.ndarray, name: str = "digits") -> np.ndarray:
    F, C = SPECS[name]["features"], SPECS[name]["classes"]
    z = X @ v[:F * C].reshape(F, C) + v[F * C:]
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def train(v: np.ndarray, X: np.ndarray, y: np.ndarray, name: str = "digits", epochs: int = 5, lr: float = 0.5,
          mu: float = 0.0) -> np.ndarray:
    """Local training (full-batch gradient descent). mu > 0 adds the FedProx proximal term mu*(w - w_global)."""
    F, C = SPECS[name]["features"], SPECS[name]["classes"]
    anchor = v.copy()
    v = v.copy()
    for _ in range(epochs):
        P = probs(v, X, name)
        P[np.arange(len(y)), y] -= 1
        g = np.concatenate([(X.T @ P / len(y)).ravel(), P.mean(0)])
        if mu:
            g = g + mu * (v - anchor)
        v -= lr * g
    return v


def accuracy(v: np.ndarray, X: np.ndarray, y: np.ndarray, name: str = "digits") -> float:
    return float((probs(v, X, name).argmax(1) == y).mean())
