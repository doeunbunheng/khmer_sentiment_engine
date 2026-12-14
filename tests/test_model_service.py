import requests
import pytest
from fastapi.testclient import TestClient

from model import server
from src.predict import ModelUnavailable, predict_and_save


def test_remote_prediction(monkeypatch):
    monkeypatch.setenv("MODEL_URL", "http://model:8001")
    monkeypatch.setattr(server.local_model, "_load_production", lambda: None)
    monkeypatch.setattr(server.aspects, "_load", lambda: None)
    monkeypatch.setattr(server.local_model, "predict", lambda text: ("positive", 0.98))
    monkeypatch.setattr(server.aspects, "predict", lambda text: {})
    with TestClient(server.app) as client:
        assert client.get("/health").status_code == 200

        def post(url, json, timeout):
            assert url == "http://model:8001/predict"
            assert json == {"text": "Great!"}
            return client.post("/predict", json=json)

        monkeypatch.setattr(requests, "post", post)
        result = predict_and_save("Great!", names=["Private"], consent=True)
        assert result["sentiment"] == "positive"
        assert result["confidence"] == 0.98


def test_remote_timeout(monkeypatch):
    monkeypatch.setenv("MODEL_URL", "http://model:8001")

    def timeout(*args, **kwargs):
        raise requests.Timeout

    monkeypatch.setattr(requests, "post", timeout)
    with pytest.raises(ModelUnavailable):
        predict_and_save("Great!")
