# VOLTEX AI — Reports Page
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime

def show():
    st.title("📋 VOLTEX AI — Reports")
    st.markdown("Export fleet data and AI insights as downloadable reports.")
    st.markdown("---")

    # Load data
    try:
        df = pd.read_csv('data/raw/vehicle_data.csv')
    except FileNotFoundError:
        st.error("Dataset not found!")
        return

    # --- Report Type Selector ---
    st.subheader("📄 Choose Report Type")
    report_type = st.selectbox(
        "Select report:",
        ["Fleet Summary Report",
         "Unoptimized Vehicles Report",
         "High Fuel Consumption Report",
         "Full Dataset Export"]
    )

    st.markdown("---")

    # --- Generate Report ---
    if report_type == "Fleet Summary Report":
        st.subheader("📊 Fleet Summary Report")

        summary_data = {
            'Metric': [
                'Total Vehicles',
                'Optimized Loads',
                'Not Optimized',
                'Optimization Rate',
                'Avg Efficiency Score',
                'Avg Fuel Consumption',
                'Avg CO2 Emissions',
                'Total Routes Analyzed'
            ],
            'Value': [
                f"{len(df):,}",
                f"{df['load_optimized'].sum():,}",
                f"{(~df['load_optimized'].astype(bool)).sum():,}",
                f"{df['load_optimized'].mean()*100:.1f}%",
                f"{df['efficiency_score'].mean():.2f}/100",
                f"{df['fuel_consumption_L100km'].mean():.2f} L/100km",
                f"{df[df['co2_emission_gkm']>0]['co2_emission_gkm'].mean():.2f} g/km",
                f"{len(df):,}"
            ]
        }
        report_df = pd.DataFrame(summary_data)
        st.dataframe(report_df, use_container_width=True, hide_index=True)

    elif report_type == "Unoptimized Vehicles Report":
        st.subheader("❌ Unoptimized Vehicles Report")
        unopt = df[df['load_optimized'] == 0][[
            'vehicle_id', 'vehicle_type', 'current_load_kg',
            'efficiency_score', 'fuel_consumption_L100km',
            'recommended_transfer_kg', 'co2_emission_gkm'
        ]].sort_values('efficiency_score').head(50)
        st.markdown(f"**Showing top 50 worst vehicles (of {len(df[df['load_optimized']==0]):,} total)**")
        st.dataframe(unopt, use_container_width=True, hide_index=True)

    elif report_type == "High Fuel Consumption Report":
        st.subheader("⛽ High Fuel Consumption Report")
        threshold = st.slider("Fuel threshold (L/100km):", 10, 20, 15)
        high_fuel = df[df['fuel_consumption_L100km'] > threshold][[
            'vehicle_id', 'vehicle_type', 'fuel_type',
            'fuel_consumption_L100km', 'efficiency_score',
            'road_type', 'gradient_percent'
        ]].sort_values('fuel_consumption_L100km', ascending=False)
        st.markdown(f"**{len(high_fuel):,} vehicles above {threshold} L/100km**")
        st.dataframe(high_fuel, use_container_width=True, hide_index=True)

    elif report_type == "Full Dataset Export":
        st.subheader("📦 Full Dataset Export")
        st.markdown(f"**{len(df):,} total vehicle records**")
        st.dataframe(df.head(20), use_container_width=True)
        st.caption("Preview showing first 20 rows — full dataset will be downloaded")

    # --- Download Button ---
    st.markdown("---")
    st.subheader("⬇️ Download Report")

    if report_type == "Fleet Summary Report":
        download_df = pd.DataFrame(summary_data)
    elif report_type == "Unoptimized Vehicles Report":
        download_df = df[df['load_optimized'] == 0]
    elif report_type == "High Fuel Consumption Report":
        threshold = 15
        download_df = df[df['fuel_consumption_L100km'] > threshold]
    else:
        download_df = df

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename  = f"VOLTEX_AI_{report_type.replace(' ', '_')}_{timestamp}.csv"

    csv = download_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="⬇️ Download as CSV",
        data=csv,
        file_name=filename,
        mime='text/csv',
        type='primary',
        use_container_width=True
    )
    st.success(f"Ready to download: **{filename}** ({len(download_df):,} records)")