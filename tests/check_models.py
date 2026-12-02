
import joblib
import os
import traceback

MODEL_DIR = "app/data/models"

models = [
    "load_optimizer.pkl",
    "fuel_estimator.pkl",
    "kmeans_clusters.pkl",
    "scaler.pkl",
    "le_vehicle.pkl",
    "le_road.pkl",
    "le_fuel.pkl"
]

for model in models:
    path = os.path.join(MODEL_DIR, model)

    print("\nChecking:", model)

    try:
        obj = joblib.load(path)
        print("SUCCESS - Model loaded")

    except Exception as e:
        print("FAILED:", e)
        traceback.print_exc()
