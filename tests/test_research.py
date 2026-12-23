import pytest
from conftest import ADMIN, H
pytest.importorskip("sklearn")


def test_research_dashboard_numbers(client):
    r = client.post("/api/v1/research", json=dict(clients=6, attackers=2, rounds=10, seeds=1), headers=H(ADMIN))
    assert r.status_code == 200, r.get_json()
    j = r.get_json()
    assert [x["scenario"] for x in j["rows"]] == ["IID, no attack", "IID, label_flip", "non-IID, no attack", "non-IID, label_flip"]
    for row in j["rows"]:
        for m in ("fedavg", "trustfed"):
            c = row["results"][m]
            assert all(0 <= c[k] <= 1 for k in ("final", "precision", "recall", "f1"))
    assert "attackers_flagged" in j["rows"][1]["results"]["trustfed"] and "attackers_flagged" not in j["rows"][0]["results"]["trustfed"]


def test_research_validation(client):
    bad = lambda **kw: client.post("/api/v1/research", json=kw, headers=H(ADMIN)).status_code
    assert bad(attackers=5, clients=10) == 400 and bad(attack="x") == 400 and bad(classes_per_client=10) == 400 and bad(seeds=9) == 400
