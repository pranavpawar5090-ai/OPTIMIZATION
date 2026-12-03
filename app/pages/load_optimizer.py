# VOLTEX AI — Load Optimizer Page
# VOLTEX AI — Load Optimizer Page

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import joblib
import json
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_DIR = BASE_DIR / "data" / "models"
DATA_DIR = BASE_DIR / "data" / "processed"
# Project directory
MODEL_DIR = BASE_DIR / "data" / "models"
DATA_DIR = BASE_DIR / "data" / "processed"


@st.cache_resource
def load_models():
    rf = joblib.load(MODEL_DIR / "load_optimizer.pkl")
    gb = joblib.load(MODEL_DIR / "fuel_estimator.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")

    le_vehicle = joblib.load(MODEL_DIR / "le_vehicle.pkl")
    le_road = joblib.load(MODEL_DIR / "le_road.pkl")
    le_fuel = joblib.load(MODEL_DIR / "le_fuel.pkl")

    with open(DATA_DIR / "feature_cols.json", encoding="utf-8") as f:
        feature_cols = json.load(f)

    return rf, gb, scaler, le_vehicle, le_road, le_fuel, feature_cols

def show():
    st.title("🔧 VOLTEX AI — Load Optimizer")
    st.markdown("Enter your vehicle details below and let AI optimize your load distribution!")
    st.markdown("---")

    

    rf, gb, scaler, le_vehicle, le_road, le_fuel, feature_cols = load_models()

    # --- Input Form ---
    st.subheader("🚛 Vehicle Information")
    col1, col2, col3 = st.columns(3)

    with col1:
        vehicle_type   = st.selectbox("Vehicle Type", ["Truck", "Van", "EV", "SUV"])
        max_capacity   = st.number_input("Max Capacity (kg)", 500, 20000, 5000, 100)
        current_load   = st.number_input("Current Load (kg)", 100, 20000, 3500, 100)
        fuel_type      = st.selectbox("Fuel Type", ["Diesel", "Petrol", "Electric"])

    with col2:
        st.markdown("**Load Distribution (%)**")
        front = st.slider("Front %",  5, 60, 25)
        rear  = st.slider("Rear %",   5, 60, 25)
        left  = st.slider("Left %",   5, 60, 25)
        right = 100 - front - rear - left
        st.metric("Right % (auto)", f"{right}%",
                  delta=f"{right-25}% from ideal",
                  delta_color="inverse")

    with col3:
        road_type    = st.selectbox("Road Type", ["Highway", "City", "Mixed"])
        distance     = st.number_input("Route Distance (km)", 10, 500, 150, 10)
        gradient     = st.slider("Road Gradient (%)", -8, 12, 0)
        speed        = st.number_input("Avg Speed (km/h)", 20, 120, 80, 5)
        tire_pressure = st.slider("Tire Pressure (PSI)", 28, 42, 35)
        temperature  = st.slider("Temperature (°C)", -10, 45, 20)

    st.markdown("---")

    # --- Predict Button ---
    if st.button("⚡ ANALYZE & OPTIMIZE", type="primary", use_container_width=True):

        # Normalize distribution
        total_dist = front + rear + left + right
        fd = front / total_dist
        rd = rear  / total_dist
        ld = left  / total_dist
        rrd = right / total_dist

        # Encode inputs
        vt_enc = le_vehicle.transform([vehicle_type])[0]
        rt_enc = le_road.transform([road_type])[0]
        ft_enc = le_fuel.transform([fuel_type])[0]

        # Feature engineering
        load_ratio             = current_load / max_capacity
        weight_imbalance_score = (abs(fd-0.25) + abs(rd-0.25) +
                                  abs(ld-0.25) + abs(rrd-0.25))
        front_rear_imbalance   = abs(fd - rd)
        left_right_imbalance   = abs(ld - rrd)
        tire_pressure_safe     = int(30 <= tire_pressure <= 40)
        temp_risk              = abs(temperature - 20) / 20

        # Build feature vector
        features = pd.DataFrame([[
            max_capacity, current_load, load_ratio,
            fd, rd, ld, rrd,
            weight_imbalance_score, front_rear_imbalance, left_right_imbalance,
            distance, gradient, speed,
            tire_pressure, tire_pressure_safe, temperature, temp_risk,
            vt_enc, rt_enc, ft_enc
        ]], columns=feature_cols)

        # Scale
        features_scaled = pd.DataFrame(
            scaler.transform(features), columns=feature_cols)

        # Predictions
        pred_class = rf.predict(features_scaled)[0]
        pred_proba = rf.predict_proba(features_scaled)[0]
        pred_fuel  = gb.predict(features_scaled)[0]

        # --- Results ---
        st.subheader("📊 AI Analysis Results")
        res_col1, res_col2, res_col3 = st.columns(3)

        if pred_class == 1:
            res_col1.success("✅ LOAD OPTIMIZED")
            res_col1.metric("Optimization Status", "OPTIMAL",
                           f"{pred_proba[1]*100:.1f}% confident")
        else:
            res_col1.error("❌ LOAD NOT OPTIMIZED")
            res_col1.metric("Optimization Status", "NEEDS FIXING",
                           f"{pred_proba[0]*100:.1f}% confident")

        res_col2.metric("⛽ Predicted Fuel", f"{pred_fuel:.2f} L/100km")
        res_col2.metric("⚖️ Imbalance Score",
                       f"{weight_imbalance_score:.3f}",
                       delta="0 = perfect")

        recommended_transfer = weight_imbalance_score * current_load * 0.5
        res_col3.metric("📦 Recommended Transfer", f"{recommended_transfer:.1f} kg")
        res_col3.metric("🌍 Est. CO₂",
                       f"{pred_fuel * 26.4:.1f} g/km" if fuel_type != "Electric" else "0 g/km")

        # --- Load Distribution Chart ---
        st.markdown("---")
        st.subheader("⚖️ Load Distribution Visualization")

        dist_col1, dist_col2 = st.columns(2)

        with dist_col1:
            st.markdown("**Current Distribution**")
            fig = go.Figure(go.Bar(
                x=['Front', 'Rear', 'Left', 'Right'],
                y=[fd*100, rd*100, ld*100, rrd*100],
                marker_color=['#e74c3c' if abs(v-25)>10 else '#2ecc71'
                             for v in [fd*100, rd*100, ld*100, rrd*100]],
                text=[f'{v:.1f}%' for v in [fd*100, rd*100, ld*100, rrd*100]],
                textposition='auto'
            ))
            fig.add_hline(y=25, line_dash="dash",
                         line_color="blue",
                         annotation_text="Ideal 25%")
            fig.update_layout(height=300, yaxis_title="Load %",
                            margin=dict(t=20, b=20))
            st.plotly_chart(fig, use_container_width=True)

        with dist_col2:
            st.markdown("**Optimal Distribution**")
            fig2 = go.Figure(go.Bar(
                x=['Front', 'Rear', 'Left', 'Right'],
                y=[25, 25, 25, 25],
                marker_color='#2ecc71',
                text=['25.0%', '25.0%', '25.0%', '25.0%'],
                textposition='auto'
            ))
            fig2.update_layout(height=300, yaxis_title="Load %",
                             margin=dict(t=20, b=20))
            st.plotly_chart(fig2, use_container_width=True)

        # --- SHAP Explanation ---
        st.markdown("---")
        st.subheader("🔍 AI Explanation (SHAP)")
        st.markdown("*Why did the AI make this prediction?*")

        with st.spinner("Calculating AI explanation..."):
            import shap

            explainer = shap.TreeExplainer(rf)
            shap_vals = explainer.shap_values(features_scaled)

            # Top 5 factors
            shap_df = pd.DataFrame({
                'Feature': feature_cols,
                'Impact':  shap_vals[0][:, pred_class]
            }).sort_values('Impact', key=abs, ascending=False).head(5)

            for _, row in shap_df.iterrows():
                direction = "🟢 Pushes toward OPTIMIZED" if row['Impact'] > 0 \
                           else "🔴 Pushes toward UNOPTIMIZED"
                st.markdown(
                    f"**{row['Feature']}** → Impact: `{row['Impact']:+.4f}` — {direction}")

        # --- Recommendation ---
        st.markdown("---")
        st.subheader("💡 AI Recommendations")
        if pred_class == 0:
            st.warning(f"""
            **Your load needs optimization!** Here's what to do:

            1. 📦 **Transfer {recommended_transfer:.0f} kg** from heavier side to lighter side
            2. 🔧 **Check tire pressure** — optimal range is 30–40 PSI
               (Current: {tire_pressure} PSI)
            3. ⚖️ **Target 25% load on each side** — current imbalance: {weight_imbalance_score:.3f}
            4. ⛽ **Expected fuel saving** after optimization: 
               ~{weight_imbalance_score * 2:.1f} L/100km
            """)
        else:
            st.success("""
            **Your load is well optimized!** Keep it up!

            - Load distribution is within acceptable limits
            - Fuel consumption is at optimal levels
            - Continue monitoring tire pressure regularly
            """)