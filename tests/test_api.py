import pytest
from fastapi.testclient import TestClient
from api.app import app


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c

VALID_CLIENT = {
    "age": 40, "job": "admin.", "marital": "married", "education": "secondary",
    "default": "no", "balance": 1200, "housing": "yes", "loan": "no",
    "contact": "cellular", "day": 15, "month": "may", "duration": 300,
    "campaign": 2, "pdays": -1, "previous": 0, "poutcome": "unknown",
}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_predict_valid(client):
    r = client.post("/predict", json=VALID_CLIENT)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert isinstance(body["subscribes"], bool)


def test_predict_age_too_low(client):
    r = client.post("/predict", json={**VALID_CLIENT, "age": 5})
    assert r.status_code == 422


def test_predict_bad_category(client):
    r = client.post("/predict", json={**VALID_CLIENT, "month": "abc"})
    assert r.status_code == 422


def test_predict_missing_field(client):
    data = dict(VALID_CLIENT)
    del data["duration"]
    assert client.post("/predict", json=data).status_code == 422
