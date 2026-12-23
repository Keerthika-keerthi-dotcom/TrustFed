import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
from trustfed.api import create_app, enc

ADMIN = "test-admin-key"


@pytest.fixture
def app(tmp_path):
    return create_app(str(tmp_path / "t.db"), admin_key=ADMIN, rate_per_minute=100000)


@pytest.fixture
def client(app):
    return app.test_client()


def H(key):
    return {"X-API-Key": key}


@pytest.fixture
def exp(client):
    """An experiment with 5 clients and 8 parameters, plus its client keys."""
    r = client.post("/api/v1/experiments", json=dict(name="t", n_clients=5, param_dim=8, config=dict(warmup=1)), headers=H(ADMIN))
    assert r.status_code == 201
    eid = r.get_json()["id"]
    r = client.post("/api/v1/experiments/%d/clients" % eid, json={}, headers=H(ADMIN))
    keys = [c["api_key"] for c in r.get_json()["clients"]]
    return eid, keys


def submit_all(client, eid, keys, rnd, updates):
    for k, u in zip(keys, updates):
        r = client.post("/api/v1/experiments/%d/updates" % eid, json=dict(round=rnd, n_samples=100, update=enc(u)), headers=H(k))
        assert r.status_code == 201, r.get_json()
