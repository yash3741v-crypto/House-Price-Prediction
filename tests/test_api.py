"""Tests for the FastAPI REST service."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api import app
from src.config import DEMO_SAMPLE

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["currency"] == "INR"


def test_model_info_endpoint() -> None:
    response = client.get("/model-info")
    assert response.status_code == 200
    body = response.json()
    assert body["currency_code"] == "INR"
    assert body["currency_symbol"] == "₹"
    assert "best_model_name" in body
    assert "test_metrics" in body


def test_predict_endpoint_returns_inr() -> None:
    response = client.post("/predict", json=DEMO_SAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert body["currency_code"] == "INR"
    assert body["estimated_price_inr"] > 0
    assert body["estimated_price_formatted"].startswith("₹")
    assert body["lower_bound_inr"] <= body["estimated_price_inr"] <= body["upper_bound_inr"]


def test_city_rates_and_calibrated_predict() -> None:
    rates_res = client.get("/city-rates")
    assert rates_res.status_code == 200
    assert "Bengaluru" in rates_res.json()["cities"]

    cal_payload = dict(DEMO_SAMPLE, city="Bengaluru")
    res = client.post("/predict", json=cal_payload)
    assert res.status_code == 200
    body = res.json()
    assert body["city_benchmark"] == "Bengaluru"
    assert body["scale_factor"] < 1.0
    assert body["estimated_price_inr"] < body["raw_model_price_inr"]

    bad_city = dict(DEMO_SAMPLE, city="UnknownCity")
    assert client.post("/predict", json=bad_city).status_code == 422


def test_predict_endpoint_rejects_invalid_area() -> None:
    bad = dict(DEMO_SAMPLE, Area=-200)
    response = client.post("/predict", json=bad)
    assert response.status_code == 422


def test_batch_predict_endpoint() -> None:
    payload = {
        "houses": [
            {"Area": 1200, "Bedrooms": 3, "Bathrooms": 2, "Stories": 1, "Parking": 1},
            {"Area": 2400, "Bedrooms": 5, "Bathrooms": 4, "Stories": 3, "Parking": 2},
        ]
    }
    response = client.post("/batch-predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert body["predictions"][1]["Predicted_Price_INR"] > body["predictions"][0]["Predicted_Price_INR"]
    assert body["predictions"][0]["Predicted_Price_Formatted"].startswith("₹")
