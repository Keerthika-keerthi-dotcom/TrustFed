"""Helpers for the phone/web client demo: each client gets a fixed shard of a scikit-learn dataset (digits or Breast Cancer),
and the server evaluates the global model on a held-out test split after every aggregation.

Honest scope: the shard is served by the server (it is a public demo dataset), the model is a small softmax regression,
and the training itself runs on the client (browser or bot), not on the server.
"""
from __future__ import annotations
import functools
import numpy as np
from . import datasets as dsets

DIM = dsets.dim("digits")          # kept for older code; use dsets.dim(dataset)
SEED = 0


def available() -> bool:
    return dsets.available()


@functools.lru_cache(maxsize=16)
def _data(n_clients: int, dataset: str):
    return dsets.load(dataset, SEED, n_clients)


def shard(index: int, n_clients: int, dataset: str = "digits"):
    """Returns (features float [n, F], labels int [n]). For digits the features are pixel/16, so pixel = feature * 16."""
    Xtr, ytr, _, _, shards = _data(n_clients, dataset)
    ids = shards[index]
    return Xtr[ids], ytr[ids].astype(int)


def accuracy(model: np.ndarray, n_clients: int, dataset: str = "digits"):
    if not available():
        return None
    _, _, Xte, yte, _ = _data(n_clients, dataset)
    return dsets.accuracy(np.asarray(model, float), Xte, yte, dataset)
