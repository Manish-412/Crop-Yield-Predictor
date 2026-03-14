"""
Run this script after training your model in the notebook to save all necessary files.
This ensures the web application can load the trained model.
"""
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor

print("Loading and preprocessing data...")
df = pd.read_csv("crop_yield.csv")
df = df.dropna()

# Encode categorical variables
le_state = LabelEncoder()
le_crop = LabelEncoder()
le_season = LabelEncoder()

df['Season'] = df['Season'].str.strip()
df['State'] = le_state.fit_transform(df['State'])
df['Crop'] = le_crop.fit_transform(df['Crop'])
df['Season'] = le_season.fit_transform(df['Season'])

# Prepare features and target (excluding Production since Yield = Production/Area)
X = df.drop(['Yield', 'Production'], axis=1)
y = df['Yield']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training Random Forest model...")
rf_model = RandomForestRegressor(n_estimators=300, random_state=42)
rf_model.fit(X_train, y_train)

# Calculate accuracy
from sklearn.metrics import r2_score
y_pred = rf_model.predict(X_test)
r2 = r2_score(y_test, y_pred)
print(f"Model R² Score: {r2:.4f}")

# Save the model and encoders
print("Saving model and encoders...")
joblib.dump(rf_model, 'crop_yield_model.pkl')
joblib.dump(le_state, 'state_encoder.pkl')
joblib.dump(le_crop, 'crop_encoder.pkl')
joblib.dump(le_season, 'season_encoder.pkl')

print("✓ Model and encoders saved successfully!")
print("\nSaved files:")
print("  - crop_yield_model.pkl")
print("  - state_encoder.pkl")
print("  - crop_encoder.pkl")
print("  - season_encoder.pkl")
print("\nNote: Model predicts Yield based on farming conditions (no Production input)")
print("\nYou can now run the Flask app with: python app.py")
