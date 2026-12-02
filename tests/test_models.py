
import os
import joblib
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(PROJECT_ROOT, "data", "models")

MODELS = [
    "load_optimizer.pkl",
    "fuel_estimator.pkl",
    "kmeans_clusters.pkl",
    "scaler.pkl",
    "le_vehicle.pkl",
    "le_road.pkl",
    "le_fuel.pkl",
]


@pytest.mark.parametrize("model_name", MODELS)
def test_model_file_exists(model_name):
    path = os.path.join(MODEL_DIR, model_name)
    assert os.path.isfile(path), f"Missing model: {path}"


@pytest.mark.parametrize("model_name", MODELS)
def test_model_loads_successfully(model_name):
    path = os.path.join(MODEL_DIR, model_name)

    assert os.path.isfile(path), f"Missing model: {path}"

    model = joblib.load(path)

    assert model is not None, f"Model failed to load: {model_name}"
