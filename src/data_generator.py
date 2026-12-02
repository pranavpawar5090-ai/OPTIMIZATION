# VOLTEX AI - Synthetic Dataset Generator
# Phase 2: Generates 5000+ realistic vehicle records

import pandas as pd
import numpy as np
import os

# Set random seed for reproducibility
np.random.seed(42)

def generate_vehicle_data(n_samples=5000):
    """Generate synthetic but physically realistic vehicle data."""
    
    print(f"Generating {n_samples} vehicle records...")

    # --- Vehicle Types ---
    vehicle_types = ['Truck', 'Van', 'EV', 'SUV']
    vehicle_type = np.random.choice(vehicle_types, n_samples, 
                                     p=[0.4, 0.3, 0.2, 0.1])

    # --- Vehicle IDs ---
    vehicle_id = [f"VX-{str(i).zfill(5)}" for i in range(1, n_samples + 1)]

    # --- Max Capacity based on vehicle type ---
    max_capacity_kg = np.where(vehicle_type == 'Truck',
                        np.random.uniform(5000, 20000, n_samples),
                        np.where(vehicle_type == 'Van',
                        np.random.uniform(1000, 3500, n_samples),
                        np.where(vehicle_type == 'EV',
                        np.random.uniform(500, 1500, n_samples),
                        np.random.uniform(500, 1200, n_samples))))

    # --- Current Load (60-95% of max capacity) ---
    load_ratio_raw = np.random.uniform(0.6, 0.95, n_samples)
    current_load_kg = load_ratio_raw * max_capacity_kg

    # --- Load Distribution (Front/Rear/Left/Right) ---
    # Optimal is 25% each; we add noise to simulate imbalance
    front = np.random.uniform(0.15, 0.40, n_samples)
    rear  = np.random.uniform(0.15, 0.40, n_samples)
    left  = np.random.uniform(0.15, 0.40, n_samples)
    right = 1.0 - front - rear - left
    right = np.clip(right, 0.05, 0.55)

    # Normalize so they sum to 1
    total = front + rear + left + right
    load_dist_front = front / total
    load_dist_rear  = rear  / total
    load_dist_left  = left  / total
    load_dist_right = right / total

    # --- Route & Road ---
    route_distance_km = np.random.uniform(10, 500, n_samples)
    road_types = ['Highway', 'City', 'Mixed']
    road_type = np.random.choice(road_types, n_samples, p=[0.5, 0.3, 0.2])
    gradient_percent = np.random.uniform(-8, 12, n_samples)

    # --- Speed based on road type ---
    speed_kmh = np.where(road_type == 'Highway',
                 np.random.uniform(80, 120, n_samples),
                 np.where(road_type == 'City',
                 np.random.uniform(20, 60, n_samples),
                 np.random.uniform(40, 90, n_samples)))

    # --- Fuel Type ---
    fuel_types = ['Diesel', 'Petrol', 'Electric']
    fuel_type = np.where(vehicle_type == 'EV', 'Electric',
                np.random.choice(['Diesel', 'Petrol'], n_samples, p=[0.6, 0.4]))

    # --- Tire Pressure & Temperature ---
    tire_pressure_psi = np.random.uniform(28, 42, n_samples)
    temperature_celsius = np.random.uniform(-10, 45, n_samples)

    # --- Load Imbalance Score (how far from perfect 25/25/25/25) ---
    imbalance = (np.abs(load_dist_front - 0.25) +
                 np.abs(load_dist_rear  - 0.25) +
                 np.abs(load_dist_left  - 0.25) +
                 np.abs(load_dist_right - 0.25))

    # --- Fuel Consumption (physics-based formula) ---
    base_fuel = np.where(fuel_type == 'Diesel', 8.0,
                np.where(fuel_type == 'Petrol', 10.0, 2.0))

    load_factor    = (current_load_kg / max_capacity_kg) * 3.0
    gradient_factor = gradient_percent * 0.15
    imbalance_factor = imbalance * 5.0
    temp_factor    = np.abs(temperature_celsius - 20) * 0.05
    pressure_factor = np.abs(tire_pressure_psi - 35) * 0.1

    fuel_consumption = (base_fuel + load_factor + gradient_factor +
                        imbalance_factor + temp_factor + pressure_factor +
                        np.random.normal(0, 0.5, n_samples))
    fuel_consumption = np.clip(fuel_consumption, 1.0, 40.0)

    # --- CO2 Emissions ---
    co2_emission_gkm = np.where(fuel_type == 'Electric', 0,
                       np.where(fuel_type == 'Diesel',
                       fuel_consumption * 26.4,
                       fuel_consumption * 23.1))

    # --- Efficiency Score (0-100) ---
    efficiency_score = 100 - (imbalance * 100) - (load_factor * 5) - \
                       np.abs(gradient_factor) * 2
    efficiency_score = np.clip(efficiency_score + 
                       np.random.normal(0, 5, n_samples), 0, 100)

    # --- Load Optimized (target variable) ---
    load_optimized = ((imbalance < 0.15) & 
                      (load_ratio_raw < 0.90) & 
                      (tire_pressure_psi > 30) & 
                      (tire_pressure_psi < 40)).astype(int)

    # --- Recommended Transfer ---
    recommended_transfer_kg = np.where(load_optimized == 1, 0,
                              imbalance * current_load_kg * 0.5)

    # --- Build DataFrame ---
    df = pd.DataFrame({
        'vehicle_id':           vehicle_id,
        'vehicle_type':         vehicle_type,
        'max_capacity_kg':      np.round(max_capacity_kg, 2),
        'current_load_kg':      np.round(current_load_kg, 2),
        'load_dist_front':      np.round(load_dist_front, 4),
        'load_dist_rear':       np.round(load_dist_rear, 4),
        'load_dist_left':       np.round(load_dist_left, 4),
        'load_dist_right':      np.round(load_dist_right, 4),
        'route_distance_km':    np.round(route_distance_km, 2),
        'road_type':            road_type,
        'gradient_percent':     np.round(gradient_percent, 2),
        'speed_kmh':            np.round(speed_kmh, 2),
        'fuel_type':            fuel_type,
        'fuel_consumption_L100km': np.round(fuel_consumption, 4),
        'tire_pressure_psi':    np.round(tire_pressure_psi, 2),
        'temperature_celsius':  np.round(temperature_celsius, 2),
        'load_optimized':       load_optimized,
        'efficiency_score':     np.round(efficiency_score, 2),
        'recommended_transfer_kg': np.round(recommended_transfer_kg, 2),
        'co2_emission_gkm':     np.round(co2_emission_gkm, 2)
    })

    return df


def save_data(df):
    """Save generated data to CSV."""
    os.makedirs('data/raw', exist_ok=True)
    output_path = 'data/raw/vehicle_data.csv'
    df.to_csv(output_path, index=False)
    print(f"Dataset saved to: {output_path}")
    print(f"Shape: {df.shape}")
    print(f"\nFirst 3 rows:")
    print(df.head(3))
    print(f"\nLoad Optimized distribution:")
    print(df['load_optimized'].value_counts())


if __name__ == "__main__":
    df = generate_vehicle_data(5000)
    save_data(df)
    print("\nData generation complete!")