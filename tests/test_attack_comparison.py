import pytest
from conftest import ADMIN, H
pytest.importorskip("sklearn")


def test_compare_attacks_runs_every_attack(client):
    r = client.post("/api/v1/compare-attacks", json=dict(dataset="breast-cancer", clients=6, attackers=2, rounds=10, seeds=1), headers=H(ADMIN))
    assert r.status_code == 200, r.get_json()
    j = r.get_json()
    assert [x["attack"] for x in j["rows"]] == ["none", "label_flip", "sign_flip", "noise", "boost", "free_rider"]
    for row in j["rows"]:
        assert set(row["results"]) == {"fedavg", "trustfed"} and 0 <= row["results"]["fedavg"]["mean"] <= 1
    assert j["rows"][0]["damaging"] is None and all(isinstance(x["damaging"], bool) for x in j["rows"][1:])
    assert j["rows"][2]["damaging"] and j["rows"][2]["trustfed_minus_fedavg"] > 0.1          # sign flipping wrecks FedAvg, TrustFed holds


def test_compare_attacks_validation(client):
    bad = lambda **kw: client.post("/api/v1/compare-attacks", json=kw, headers=H(ADMIN)).status_code
    assert bad(attackers=6, clients=10) == 400 and bad(dataset="x") == 400 and bad(methods=["trustfed"]) == 400 and bad(rounds=5) == 400
