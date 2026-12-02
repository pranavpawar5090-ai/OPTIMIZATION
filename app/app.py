import streamlit as st
import pandas as pd
import joblib
import os

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "data", "models")

# Load trained models
@st.cache_resource
def load_models():
    rf = joblib.load(os.path.join(MODEL_DIR, "load_optimizer.pkl"))
    gb = joblib.load(os.path.join(MODEL_DIR, "fuel_estimator.pkl"))
    km = joblib.load(os.path.join(MODEL_DIR, "kmeans_clusters.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    vehicle = joblib.load(os.path.join(MODEL_DIR, "le_vehicle.pkl"))
    road = joblib.load(os.path.join(MODEL_DIR, "le_road.pkl"))
    fuel = joblib.load(os.path.join(MODEL_DIR, "le_fuel.pkl"))
    return rf, gb, km, scaler, vehicle, road, fuel

st.set_page_config(
    page_title="VOLTEX AI",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ VOLTEX AI")
st.subheader("Smart Vehicle Load & Fuel Optimization")
st.write("AI-powered vehicle analysis and prediction dashboard.")

try:
    rf, gb, km, scaler, le_vehicle, le_road, le_fuel = load_models()
    st.success("All AI models loaded successfully!")

    st.header("Vehicle Information")

    c1, c2 = st.columns(2)

    with c1:
        vehicle_type = st.selectbox(
            "Vehicle Type", ["Truck", "Van", "EV", "SUV"]
        )
        max_capacity = st.number_input(
            "Maximum Capacity (kg)", 500.0, 20000.0, 5000.0
        )
        current_load = st.number_input(
            "Current Load (kg)", 100.0, 20000.0, 3000.0
        )
        route_distance = st.number_input(
            "Route Distance (km)", 10.0, 500.0, 100.0
        )
        road_type = st.selectbox(
            "Road Type", ["Highway", "City", "Mixed"]
        )
        gradient = st.slider(
            "Road Gradient (%)", -8.0, 12.0, 2.0
        )
        speed = st.slider(
            "Speed (km/h)", 20, 120, 60
        )

    with c2:
        fuel_type = st.selectbox(
            "Fuel Type", ["Diesel", "Petrol", "Electric"]
        )
        tire_pressure = st.slider(
            "Tire Pressure (PSI)", 28.0, 42.0, 35.0
        )
        temperature = st.slider(
            "Temperature (°C)", -10.0, 45.0, 25.0
        )

        st.write("Load Distribution (%)")
        front = st.slider("Front", 15, 40, 25)
        rear = st.slider("Rear", 15, 40, 25)
        left = st.slider("Left", 15, 40, 25)
        right = st.slider("Right", 15, 40, 25)

    if st.button("⚡ Analyze Vehicle", type="primary"):

        if current_load > max_capacity:
            st.error("Current load cannot exceed maximum capacity.")
        else:
            total = front + rear + left + right

            # Normalize load distribution
            f = front / total
            r = rear / total
            l = left / total
            rt = right / total

            load_ratio = current_load / max_capacity

            imbalance = (
                abs(f - 0.25) +
                abs(r - 0.25) +
                abs(l - 0.25) +
                abs(rt - 0.25)
            )

            tire_safe = int(
                30 <= tire_pressure <= 40
            )
            temp_risk = abs(temperature - 20) / 20

            # Encode categories
            vt = le_vehicle.transform([vehicle_type])[0]
            rd = le_road.transform([road_type])[0]
            ft = le_fuel.transform([fuel_type])[0]

            # Prepare model features in training order
            data = pd.DataFrame([{
                "max_capacity_kg": max_capacity,
                "current_load_kg": current_load,
                "load_ratio": load_ratio,
                "load_dist_front": f,
                "load_dist_rear": r,
                "load_dist_left": l,
                "load_dist_right": rt,
                "weight_imbalance_score": imbalance,
                "front_rear_imbalance": abs(f-r),
                "left_right_imbalance": abs(l-rt),
                "route_distance_km": route_distance,
                "gradient_percent": gradient,
                "speed_kmh": speed,
                "tire_pressure_psi": tire_pressure,
                "tire_pressure_safe": tire_safe,
                "temperature_celsius": temperature,
                "temp_risk": temp_risk,
                "vehicle_type_enc": vt,
                "road_type_enc": rd,
                "fuel_type_enc": ft
            }])

            X = scaler.transform(data)

            # AI predictions
            load_prediction = rf.predict(X)[0]
            fuel_prediction = gb.predict(X)[0]
            cluster = km.predict(X)[0]

            st.header("📊 AI Prediction Results")

            a, b, c = st.columns(3)

            a.metric(
                "Fuel Consumption",
                f"{fuel_prediction:.2f} L/100km"
            )

            b.metric(
                "Load Optimization",
                "Optimized" if load_prediction == 1
                else "Not Optimized"
            )

            c.metric("Vehicle Cluster", str(cluster))

            st.subheader("AI Recommendation")

            if load_prediction == 1:
                st.success("Vehicle load is predicted to be optimized.")
            else:
                st.warning(
                    "Vehicle load may need better distribution."
                )

            st.info(
                "This is an experimental prediction using "
                "synthetic training data. Verify actual vehicle "
                "safety and loading limits independently."
            )

    st.divider()
    st.header("🧠 Explainable AI – SHAP")

    for filename, title in [
        ("shap_summary.png", "Load Optimization Feature Importance"),
        ("shap_regressor.png", "Fuel Prediction Feature Importance")
    ]:
        path = os.path.join(MODEL_DIR, filename)
        if os.path.exists(path):
            st.subheader(title)
            st.image(path, use_container_width=True)
        else:
            st.warning(f"{filename} not found.")

except Exception as e:
    st.error(f"Error loading models or running prediction: {e}")