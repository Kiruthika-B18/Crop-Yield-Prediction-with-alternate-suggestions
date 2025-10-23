"""
train_model.py
Trains Random Forest model for crop yield prediction
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os

print("Loading dataset...")
df = pd.read_csv('data/crop_data.csv')

print(f"Dataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# Prepare features
print("\nEncoding categorical variables...")

# Create label encoders
encoders = {}
categorical_columns = ['district', 'taluk', 'month', 'soil_type', 'crop_type']

df_encoded = df.copy()

for col in categorical_columns:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df[col])
    encoders[col] = le
    print(f"  {col}: {len(le.classes_)} categories")

# Define features and target
feature_columns = ['district', 'taluk', 'month', 'year', 'temperature', 
                   'rainfall', 'soil_type', 'crop_type', 'land_area']

X = df_encoded[feature_columns]
y = df_encoded['yield_per_hectare']

print(f"\nFeatures shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Split data
print("\nSplitting data (80% train, 20% test)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training set: {X_train.shape}")
print(f"Test set: {X_test.shape}")

# Scale features
print("\nScaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Random Forest model
print("\nTraining Random Forest model...")
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

model.fit(X_train_scaled, y_train)

# Evaluate model
print("\nEvaluating model...")
y_pred_train = model.predict(X_train_scaled)
y_pred_test = model.predict(X_test_scaled)

train_mae = mean_absolute_error(y_train, y_pred_train)
train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
train_r2 = r2_score(y_train, y_pred_train)

test_mae = mean_absolute_error(y_test, y_pred_test)
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
test_r2 = r2_score(y_test, y_pred_test)

print("\n" + "="*50)
print("MODEL PERFORMANCE")
print("="*50)
print("\nTraining Set:")
print(f"  MAE:  {train_mae:.2f} kg/hectare")
print(f"  RMSE: {train_rmse:.2f} kg/hectare")
print(f"  R²:   {train_r2:.4f}")

print("\nTest Set:")
print(f"  MAE:  {test_mae:.2f} kg/hectare")
print(f"  RMSE: {test_rmse:.2f} kg/hectare")
print(f"  R²:   {test_r2:.4f}")

# Feature importance
print("\n" + "="*50)
print("FEATURE IMPORTANCE")
print("="*50)
feature_importance = pd.DataFrame({
    'feature': feature_columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

for idx, row in feature_importance.iterrows():
    print(f"  {row['feature']:20s}: {row['importance']:.4f}")

# Save model and artifacts
print("\n" + "="*50)
print("SAVING MODEL AND ARTIFACTS")
print("="*50)

joblib.dump(model, 'model.pkl')
print("✓ Model saved to: model.pkl")

joblib.dump(scaler, 'scaler.pkl')
print("✓ Scaler saved to: scaler.pkl")

joblib.dump(encoders, 'encoders.pkl')
print("✓ Encoders saved to: encoders.pkl")

print("\n✓ Training complete!")
print("\nYou can now run the Flask app:")
print("  python app.py")