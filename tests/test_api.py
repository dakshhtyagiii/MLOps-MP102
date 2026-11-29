"""Pytest suite for MP102 API and data cleaning."""

import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from src.mp102.clean import clean_dataframe

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_predict_valid():
    payload = {
        "flats_occupied": 150,
        "temp_c": 32.5,
        "garden_area_m2": 800,
        "tank_level_morning_pct": 60,
        "leak_complaints": 5,
        "supply_hours": 6.5,
        "supply_source": "tanker",
        "tower": "Tower A",
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "prediction" in data
    assert isinstance(data["prediction"], float)


def test_predict_rejects_high_leak_complaints():
    payload = {
        "flats_occupied": 150,
        "temp_c": 32.5,
        "garden_area_m2": 800,
        "tank_level_morning_pct": 60,
        "leak_complaints": 26,
        "supply_hours": 6.5,
        "supply_source": "tanker",
        "tower": "Tower A",
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_rejects_low_flats_occupied():
    payload = {
        "flats_occupied": 9,
        "temp_c": 32.5,
        "garden_area_m2": 800,
        "tank_level_morning_pct": 60,
        "leak_complaints": 5,
        "supply_hours": 6.5,
        "supply_source": "tanker",
        "tower": "Tower A",
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_clean_dataframe():
    df = pd.DataFrame({
        "flats_occupied": [-999, 100, 200],
        "supply_source": ["tan.", " Municipal ", "BOREWELL"],
        "meter_litres_next_morning": [1000, 2000, 3000],
        "litres_per_day": [10000, 200000, 15000],
    })
    cleaned = clean_dataframe(df, is_train=True)
    assert "meter_litres_next_morning" not in cleaned.columns
    assert cleaned["flats_occupied"].min() >= 100
    assert set(cleaned["supply_source"]) == {"tanker", "municipal", "borewell"}
    assert cleaned["litres_per_day"].max() == 20000
