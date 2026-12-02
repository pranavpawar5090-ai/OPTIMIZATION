# VOLTEX AI — Route Analyzer Page
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
from pathlib import Path

# ==========================================
# VOLTEX AI - ROUTE OPTIMIZATION MODEL
# ==========================================

from pathlib import Path

from pathlib import Path

MODEL_DIR = Path.cwd() / "data" / "models"


@st.cache_resource
def load_route_models():
    gb = joblib.load(MODEL_DIR / "fuel_estimator.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    le_vehicle = joblib.load(MODEL_DIR / "le_vehicle.pkl")
    le_road = joblib.load(MODEL_DIR / "le_road.pkl")
    le_fuel = joblib.load(MODEL_DIR / "le_fuel.pkl")

    return gb, scaler, le_vehicle, le_road, le_fuel


def predict_route_fuel(
    gb, scaler, le_vehicle, le_road, le_fuel,
    vehicle_type, fuel_type, road_type,
    capacity, current_load, distance,
    gradient, speed, tire_pressure, temperature
):
    # Encode categorical inputs
    vt = le_vehicle.transform([vehicle_type])[0]
    rd = le_road.transform([road_type])[0]
    ft = le_fuel.transform([fuel_type])[0]

    # Load distribution: balanced 25% each
    f = r = l = rt = 0.25

    load_ratio = current_load / capacity

    imbalance = (
        abs(f - 0.25) +
        abs(r - 0.25) +
        abs(l - 0.25) +
        abs(rt - 0.25)
    )

    tire_safe = int(30 <= tire_pressure <= 40)
    temp_risk = abs(temperature - 20) / 20

    features = pd.DataFrame([{
        "max_capacity_kg": capacity,
        "current_load_kg": current_load,
        "load_ratio": load_ratio,
        "load_dist_front": f,
        "load_dist_rear": r,
        "load_dist_left": l,
        "load_dist_right": rt,
        "weight_imbalance_score": imbalance,
        "front_rear_imbalance": abs(f-r),
        "left_right_imbalance": abs(l-rt),
        "route_distance_km": distance,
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

    X = scaler.transform(features)

    prediction = float(gb.predict(X)[0])

    return max(0.0, prediction)

def show():
    st.title("📊 VOLTEX AI — Route Analyzer")
    st.markdown("Analyze how routes affect vehicle efficiency and fuel consumption.")
    st.markdown("---")

    # Load data
    try:
        df = pd.read_csv('data/raw/vehicle_data.csv')
    except FileNotFoundError:
        st.error("Dataset not found!")
        return

    # --- Filters ---
    st.subheader("🔍 Filter Routes")
    col1, col2, col3 = st.columns(3)

    with col1:
        road_filter = st.multiselect(
            "Road Type:",
            options=df['road_type'].unique(),
            default=df['road_type'].unique()
        )
    with col2:
        vehicle_filter = st.multiselect(
            "Vehicle Type:",
            options=df['vehicle_type'].unique(),
            default=df['vehicle_type'].unique()
        )
    with col3:
        fuel_filter = st.multiselect(
            "Fuel Type:",
            options=df['fuel_type'].unique(),
            default=df['fuel_type'].unique()
        )

    # Apply filters
    filtered = df[
        df['road_type'].isin(road_filter) &
        df['vehicle_type'].isin(vehicle_filter) &
        df['fuel_type'].isin(fuel_filter)
    ]

    st.markdown(f"**Showing {len(filtered):,} routes**")
    st.markdown("---")

    # --- KPIs ---
    st.subheader("📈 Route KPIs")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Routes",     f"{len(filtered):,}")
    k2.metric("Avg Distance",     f"{filtered['route_distance_km'].mean():.1f} km")
    k3.metric("Avg Fuel",         f"{filtered['fuel_consumption_L100km'].mean():.2f} L/100km")
    k4.metric("Avg Efficiency",   f"{filtered['efficiency_score'].mean():.1f}/100")

    st.markdown("---")

    # --- Charts ---
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("⛽ Fuel by Road Type")
        road_fuel = filtered.groupby('road_type')['fuel_consumption_L100km'].mean().reset_index()
        fig1 = px.bar(road_fuel, x='road_type', y='fuel_consumption_L100km',
                      color='road_type',
                      labels={'road_type': 'Road Type',
                              'fuel_consumption_L100km': 'Avg Fuel (L/100km)'},
                      color_discrete_sequence=px.colors.qualitative.Set2)
        fig1.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig1, use_container_width=True)

    with col_b:
        st.subheader("📐 Gradient vs Fuel Consumption")
        sample = filtered.sample(min(500, len(filtered)), random_state=42)
        fig2 = px.scatter(sample, x='gradient_percent',
                          y='fuel_consumption_L100km',
                          color='road_type', opacity=0.6,
                          labels={'gradient_percent': 'Road Gradient (%)',
                                  'fuel_consumption_L100km': 'Fuel (L/100km)'},
                          trendline='ols')
        fig2.update_layout(height=350)
        st.plotly_chart(fig2, use_container_width=True)

    col_c, col_d = st.columns(2)

    with col_c:
        st.subheader("🚗 Speed vs Efficiency")
        sample2 = filtered.sample(min(500, len(filtered)), random_state=99)
        fig3 = px.scatter(sample2, x='speed_kmh',
                          y='efficiency_score',
                          color='vehicle_type', opacity=0.6,
                          labels={'speed_kmh': 'Speed (km/h)',
                                  'efficiency_score': 'Efficiency Score'})
        fig3.update_layout(height=350)
        st.plotly_chart(fig3, use_container_width=True)

    with col_d:
        st.subheader("📏 Distance Distribution by Road Type")
        fig4 = px.box(filtered, x='road_type', y='route_distance_km',
                      color='road_type',
                      labels={'road_type': 'Road Type',
                              'route_distance_km': 'Distance (km)'})
        fig4.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig4, use_container_width=True)

    # --- Route Efficiency Table ---
    st.markdown("---")
    st.subheader("🗺️ Route Summary by Road Type")
    summary = filtered.groupby('road_type').agg(
        Count=('vehicle_id', 'count'),
        Avg_Distance=('route_distance_km', 'mean'),
        Avg_Speed=('speed_kmh', 'mean'),
        Avg_Fuel=('fuel_consumption_L100km', 'mean'),
        Avg_Efficiency=('efficiency_score', 'mean'),
        Avg_CO2=('co2_emission_gkm', 'mean')
    ).round(2).reset_index()
    summary.columns = ['Road Type', 'Count', 'Avg Distance (km)',
                       'Avg Speed (km/h)', 'Avg Fuel (L/100km)',
                       'Avg Efficiency', 'Avg CO2 (g/km)']
    st.dataframe(summary, use_container_width=True)

    # ==========================================
    # ADVANCED ROUTE OPTIMIZATION
    # ==========================================

    st.markdown("---")
    st.title("⚡ Advanced AI Route Optimization")

    st.write(
        "Compare two alternative routes using the trained "
        "VOLTEX AI fuel prediction model."
    )

    st.subheader("🚛 Vehicle Configuration")

    v1, v2, v3 = st.columns(3)

    with v1:
        opt_vehicle = st.selectbox(
            "Vehicle Type",
            sorted(df["vehicle_type"].dropna().unique()),
            key="opt_vehicle"
        )

        opt_capacity = st.number_input(
            "Maximum Capacity (kg)",
            min_value=500.0,
            max_value=20000.0,
            value=5000.0,
            step=100.0,
            key="opt_capacity"
        )

    with v2:
        opt_load = st.number_input(
            "Current Load (kg)",
            min_value=100.0,
            max_value=opt_capacity,
            value=min(3000.0, opt_capacity),
            step=100.0,
            key="opt_load"
        )

        opt_fuel = st.selectbox(
            "Fuel Type",
            sorted(df["fuel_type"].dropna().unique()),
            key="opt_fuel"
        )

    with v3:
        opt_tire = st.number_input(
            "Tire Pressure (PSI)",
            min_value=28.0,
            max_value=42.0,
            value=35.0,
            key="opt_tire"
        )

        opt_temp = st.number_input(
            "Temperature (°C)",
            min_value=-10.0,
            max_value=45.0,
            value=25.0,
            key="opt_temp"
        )

    st.subheader("🛣️ Compare Alternative Routes")

    route_a, route_b = st.columns(2)

    with route_a:
        st.markdown("### Route A")

        distance_a = st.number_input(
            "Distance (km)",
            min_value=1.0,
            max_value=2000.0,
            value=100.0,
            key="distance_a"
        )

        road_a = st.selectbox(
            "Road Type",
            sorted(df["road_type"].dropna().unique()),
            key="road_a"
        )

        gradient_a = st.slider(
            "Gradient (%)",
            -8.0, 12.0, 2.0,
            key="gradient_a"
        )

        speed_a = st.slider(
            "Average Speed (km/h)",
            20, 120, 60,
            key="speed_a"
        )

    with route_b:
        st.markdown("### Route B")

        distance_b = st.number_input(
            "Distance (km)",
            min_value=1.0,
            max_value=2000.0,
            value=120.0,
            key="distance_b"
        )

        road_b = st.selectbox(
            "Road Type",
            sorted(df["road_type"].dropna().unique()),
            key="road_b"
        )

        gradient_b = st.slider(
            "Gradient (%)",
            -8.0, 12.0, 1.0,
            key="gradient_b"
        )

        speed_b = st.slider(
            "Average Speed (km/h)",
            20, 120, 70,
            key="speed_b"
        )

    fuel_price = st.number_input(
        "Fuel / Energy Price (₹ per litre or unit)",
        min_value=0.1,
        max_value=1000.0,
        value=90.0,
        step=1.0,
        key="fuel_price"
    )

    if st.button(
        "⚡ Compare Routes with AI",
        type="primary",
        use_container_width=True
    ):
        try:
            gb, scaler, le_vehicle, le_road, le_fuel = (
                load_route_models()
            )

            fuel_a = predict_route_fuel(
                gb, scaler, le_vehicle, le_road, le_fuel,
                opt_vehicle, opt_fuel, road_a,
                opt_capacity, opt_load, distance_a,
                gradient_a, speed_a, opt_tire, opt_temp
            )

            fuel_b = predict_route_fuel(
                gb, scaler, le_vehicle, le_road, le_fuel,
                opt_vehicle, opt_fuel, road_b,
                opt_capacity, opt_load, distance_b,
                gradient_b, speed_b, opt_tire, opt_temp
            )

            # Predicted fuel consumption per 100 km
            total_a = fuel_a * distance_a / 100
            total_b = fuel_b * distance_b / 100

            cost_a = total_a * fuel_price
            cost_b = total_b * fuel_price

            st.markdown("---")
            st.subheader("📊 AI Route Comparison")

            c1, c2 = st.columns(2)

            c1.metric(
                "Route A - Predicted Fuel",
                f"{fuel_a:.2f} L/100km"
            )

            c2.metric(
                "Route B - Predicted Fuel",
                f"{fuel_b:.2f} L/100km"
            )

            c3, c4 = st.columns(2)

            c3.metric(
                "Route A - Estimated Cost",
                f"₹{cost_a:,.2f}"
            )

            c4.metric(
                "Route B - Estimated Cost",
                f"₹{cost_b:,.2f}"
            )

            comparison = pd.DataFrame({
                "Route": ["Route A", "Route B"],
                "Distance (km)": [distance_a, distance_b],
                "Fuel (L/100km)": [fuel_a, fuel_b],
                "Estimated Fuel (L)": [total_a, total_b],
                "Estimated Cost (₹)": [cost_a, cost_b]
            })

            st.subheader("📈 Route Performance Comparison")

            fig = px.bar(
                comparison,
                x="Route",
                y="Estimated Cost (₹)",
                color="Route",
                text_auto=".2f",
                title="Estimated Total Route Cost",
                color_discrete_sequence=(
                    px.colors.qualitative.Set2
                )
            )

            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(
                comparison.round(2),
                use_container_width=True,
                hide_index=True
            )

            # Select the lower estimated cost
            if cost_a < cost_b:
                best_route = "Route A"
                savings = cost_b - cost_a
                fuel_saving = total_b - total_a
            elif cost_b < cost_a:
                best_route = "Route B"
                savings = cost_a - cost_b
                fuel_saving = total_a - total_b
            else:
                best_route = "Both routes are equal"
                savings = 0.0
                fuel_saving = 0.0

            st.markdown("---")
            st.subheader("🤖 VOLTEX AI Recommendation")

            if best_route == "Both routes are equal":
                st.info(
                    "Both routes have the same estimated cost. "
                    "Consider distance and road conditions."
                )
            else:
                st.success(
                    f"Recommended Route: {best_route}"
                )

                st.metric(
                    "Estimated Cost Saving",
                    f"₹{savings:,.2f}"
                )

                st.metric(
                    "Estimated Fuel Saving",
                    f"{fuel_saving:,.2f} L"
                )

                st.write(
                    f"Based on the trained fuel prediction model, "
                    f"{best_route} has the lower estimated total "
                    f"fuel cost for this journey."
                )

            st.caption(
                "Model predictions are experimental and use "
                "synthetic training data. Actual fuel consumption "
                "depends on traffic, driving behaviour, weather "
                "and vehicle condition. This is a comparison of "
                "user-entered route scenarios, not live navigation."
            )

        except Exception as e:
            st.error(
                f"Route optimization error: {e}"
            )
