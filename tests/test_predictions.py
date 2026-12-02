
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "data" / "models"

# Load trained artifacts
rf = joblib.load(MODEL_DIR / "load_optimizer.pkl")
gb = joblib.load(MODEL_DIR / "fuel_estimator.pkl")
km = joblib.load(MODEL_DIR / "kmeans_clusters.pkl")
scaler = joblib.load(MODEL_DIR / "scaler.pkl")

le_vehicle = joblib.load(MODEL_DIR / "le_vehicle.pkl")
le_road = joblib.load(MODEL_DIR / "le_road.pkl")
le_fuel = joblib.load(MODEL_DIR / "le_fuel.pkl")


def create_test_features():
    vehicle = le_vehicle.transform(["Truck"])[0]
    road = le_road.transform(["Highway"])[0]
    fuel = le_fuel.transform(["Diesel"])[0]

    features = pd.DataFrame([{
        "max_capacity_kg": 5000.0,
        "current_load_kg": 3000.0,
        "load_ratio": 0.6,
        "load_dist_front": 0.25,
        "load_dist_rear": 0.25,
        "load_dist_left": 0.25,
        "load_dist_right": 0.25,
        "weight_imbalance_score": 0.0,
        "front_rear_imbalance": 0.0,
        "left_right_imbalance": 0.0,
        "route_distance_km": 100.0,
        "gradient_percent": 2.0,
        "speed_kmh": 60,
        "tire_pressure_psi": 35.0,
        "tire_pressure_safe": 1,
        "temperature_celsius": 25.0,
        "temp_risk": 0.25,
        "vehicle_type_enc": vehicle,
        "road_type_enc": road,
        "fuel_type_enc": fuel
    }])

    scaled = scaler.transform(features)

    return pd.DataFrame(
    scaled,
    columns=features.columns
)


@pytest.fixture
def model_input():
    return create_test_features()


def test_input_has_20_features(model_input):
    assert model_input.shape == (1, 20)


def test_load_optimizer_prediction(model_input):
    prediction = rf.predict(model_input)

    assert len(prediction) == 1
    assert prediction[0] in rf.classes_


def test_fuel_estimator_prediction(model_input):
    prediction = gb.predict(model_input)

    assert len(prediction) == 1
    assert np.isfinite(prediction[0])


def test_kmeans_prediction(model_input):
    prediction = km.predict(model_input)

    assert len(prediction) == 1
    assert np.isfinite(prediction[0])


def test_all_predictions_are_valid(model_input):
    load_result = rf.predict(model_input)[0]
    fuel_result = gb.predict(model_input)[0]
    cluster_result = km.predict(model_input)[0]

    assert load_result in rf.classes_
    assert np.isfinite(fuel_result)
    assert np.isfinite(cluster_result)


@pytest.mark.parametrize(
    "value",
    ["Truck", "Van", "EV", "SUV"]
)
def test_vehicle_encoder(value):
    encoded = le_vehicle.transform([value])
    assert len(encoded) == 1


@pytest.mark.parametrize(
    "value",
    ["Highway", "City", "Mixed"]
)
def test_road_encoder(value):
    encoded = le_road.transform([value])
    assert len(encoded) == 1


@pytest.mark.parametrize(
    "value",
    ["Diesel", "Petrol", "Electric"]
)
def test_fuel_encoder(value):
    encoded = le_fuel.transform([value])
    assert len(encoded) == 1
