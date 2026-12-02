# VOLTEX AI — Dashboard Page
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import json

def show():
    st.title("⚡ VOLTEX AI — Fleet Dashboard")
    st.markdown("Real-time fleet optimization overview powered by Explainable AI")
    st.markdown("---")

    # Load data
    try:
        df = pd.read_csv('data/raw/vehicle_data.csv')
    except FileNotFoundError:
        st.error("❌ Dataset not found! Make sure vehicle_data.csv is in data/raw/")
        return

    # --- KPI Cards ---
    st.subheader("📊 Fleet KPIs")
    col1, col2, col3, col4 = st.columns(4)

    total_vehicles  = len(df)
    optimized       = df['load_optimized'].sum()
    not_optimized   = total_vehicles - optimized
    avg_efficiency  = df['efficiency_score'].mean()
    avg_fuel        = df['fuel_consumption_L100km'].mean()
    total_co2       = df['co2_emission_gkm'].sum() / 1000

    col1.metric("🚛 Total Vehicles",    f"{total_vehicles:,}")
    col2.metric("✅ Optimized Loads",   f"{optimized:,}",
                f"{optimized/total_vehicles*100:.1f}%")
    col3.metric("⚡ Avg Efficiency",    f"{avg_efficiency:.1f}/100")
    col4.metric("⛽ Avg Fuel",          f"{avg_fuel:.1f} L/100km")

    st.markdown("---")

    # --- Charts Row 1 ---
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("🚗 Fleet by Vehicle Type")
        vehicle_counts = df['vehicle_type'].value_counts().reset_index()
        vehicle_counts.columns = ['Vehicle Type', 'Count']
        fig1 = px.pie(vehicle_counts, values='Count', names='Vehicle Type',
                      color_discrete_sequence=px.colors.qualitative.Set3,
                      hole=0.4)
        fig1.update_layout(height=350, margin=dict(t=20, b=20))
        st.plotly_chart(fig1, use_container_width=True)

    with col_b:
        st.subheader("⛽ Fuel Consumption by Vehicle Type")
        fuel_by_type = df.groupby('vehicle_type')['fuel_consumption_L100km'].mean().reset_index()
        fuel_by_type.columns = ['Vehicle Type', 'Avg Fuel (L/100km)']
        fig2 = px.bar(fuel_by_type, x='Vehicle Type', y='Avg Fuel (L/100km)',
                      color='Vehicle Type',
                      color_discrete_sequence=px.colors.qualitative.Set2)
        fig2.update_layout(height=350, margin=dict(t=20, b=20), showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    # --- Charts Row 2 ---
    col_c, col_d = st.columns(2)

    with col_c:
        st.subheader("📈 Efficiency Score Distribution")
        fig3 = px.histogram(df, x='efficiency_score', nbins=40,
                            color_discrete_sequence=['#2ecc71'])
        fig3.update_layout(height=350, margin=dict(t=20, b=20))
        fig3.add_vline(x=avg_efficiency, line_dash="dash", 
                       line_color="red",
                       annotation_text=f"Avg: {avg_efficiency:.1f}")
        st.plotly_chart(fig3, use_container_width=True)

    with col_d:
        st.subheader("🌍 CO₂ Emissions by Fuel Type")
        co2_by_fuel = df[df['co2_emission_gkm'] > 0].groupby(
            'fuel_type')['co2_emission_gkm'].mean().reset_index()
        co2_by_fuel.columns = ['Fuel Type', 'Avg CO2 (g/km)']
        fig4 = px.bar(co2_by_fuel, x='Fuel Type', y='Avg CO2 (g/km)',
                      color='Fuel Type',
                      color_discrete_sequence=['#e74c3c','#f39c12','#3498db'])
        fig4.update_layout(height=350, margin=dict(t=20, b=20), showlegend=False)
        st.plotly_chart(fig4, use_container_width=True)

    # --- Data Table ---
    st.markdown("---")
    st.subheader("🔍 Fleet Data Explorer")
    vehicle_filter = st.multiselect(
        "Filter by Vehicle Type:",
        options=df['vehicle_type'].unique(),
        default=df['vehicle_type'].unique()
    )
    filtered_df = df[df['vehicle_type'].isin(vehicle_filter)]
    st.dataframe(filtered_df.head(100), use_container_width=True)
    st.caption(f"Showing first 100 of {len(filtered_df):,} records")