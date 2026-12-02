# VOLTEX AI — Local Model Retraining Script
# Retrains models using local scikit-learn version

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import json
import os

print("VOLTEX AI — Local Model Retraining")
print("="*40)

# Load raw data
df = pd.read_csv('data/raw/vehicle_data.csv')
print(f"Data loaded: {df.shape}")

# Encode categoricals
le_vehicle = LabelEncoder()
le_road    = LabelEncoder()
le_fuel    = LabelEncoder()
df['vehicle_type_enc'] = le_vehicle.fit_transform(df['vehicle_type'])
df['road_type_enc']    = le_road.fit_transform(df['road_type'])
df['fuel_type_enc']    = le_fuel.fit_transform(df['fuel_type'])

# Feature engineering
df['load_ratio']             = df['current_load_kg'] / df['max_capacity_kg']
df['weight_imbalance_score'] = (np.abs(df['load_dist_front'] - 0.25) +
                                np.abs(df['load_dist_rear']  - 0.25) +
                                np.abs(df['load_dist_left']  - 0.25) +
                                np.abs(df['load_dist_right'] - 0.25))
df['front_rear_imbalance']   = np.abs(df['load_dist_front'] - df['load_dist_rear'])
df['left_right_imbalance']   = np.abs(df['load_dist_left']  - df['load_dist_right'])
df['tire_pressure_safe']     = ((df['tire_pressure_psi'] >= 30) &
                                (df['tire_pressure_psi'] <= 40)).astype(int)
df['temp_risk']              = np.abs(df['temperature_celsius'] - 20) / 20

# Features
feature_cols = [
    'max_capacity_kg', 'current_load_kg', 'load_ratio',
    'load_dist_front', 'load_dist_rear', 'load_dist_left', 'load_dist_right',
    'weight_imbalance_score', 'front_rear_imbalance', 'left_right_imbalance',
    'route_distance_km', 'gradient_percent', 'speed_kmh',
    'tire_pressure_psi', 'tire_pressure_safe', 'temperature_celsius', 'temp_risk',
    'vehicle_type_enc', 'road_type_enc', 'fuel_type_enc'
]

X       = df[feature_cols]
y_class = df['load_optimized']
y_reg   = df['fuel_consumption_L100km']

# Scale
scaler   = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=feature_cols)

# Split
X_tr, X_te, y_tr_c, y_te_c = train_test_split(
    X_scaled, y_class, test_size=0.2, random_state=42, stratify=y_class)
X_tr_r, X_te_r, y_tr_r, y_te_r = train_test_split(
    X_scaled, y_reg, test_size=0.2, random_state=42)

# Train Random Forest
print("\nTraining Random Forest...")
rf = RandomForestClassifier(n_estimators=100, max_depth=15,
                             class_weight='balanced', random_state=42, n_jobs=-1)
rf.fit(X_tr, y_tr_c)
acc = (rf.predict(X_te) == y_te_c).mean()
print(f"Random Forest Accuracy: {acc*100:.1f}%")

# Train Gradient Boosting
print("Training Gradient Boosting...")
gb = GradientBoostingRegressor(n_estimators=100, max_depth=5,
                                learning_rate=0.1, random_state=42)
gb.fit(X_tr_r, y_tr_r)
r2 = gb.score(X_te_r, y_te_r)
print(f"Gradient Boosting R2: {r2*100:.1f}%")

# Train K-Means
print("Training K-Means...")
km = KMeans(n_clusters=3, random_state=42, n_init=10)
km.fit(X_scaled)
print("K-Means done!")

# Save everything
os.makedirs('data/models', exist_ok=True)
os.makedirs('data/processed', exist_ok=True)

joblib.dump(rf, 'data/models/load_optimizer.pkl')
joblib.dump(gb, 'data/models/fuel_estimator.pkl')
joblib.dump(km, 'data/models/kmeans_clusters.pkl')
joblib.dump(scaler, 'data/models/scaler.pkl')
joblib.dump(le_vehicle, 'data/models/le_vehicle.pkl')
joblib.dump(le_road, 'data/models/le_road.pkl')
joblib.dump(le_fuel, 'data/models/le_fuel.pkl')

with open('data/processed/feature_cols.json', 'w') as f:
    json.dump(feature_cols, f)

print("\nAll models saved locally!")
print("="*40)
print("RETRAINING COMPLETE!")