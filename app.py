from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load the trained model and encoders
try:
    model = joblib.load('crop_yield_model.pkl')
    le_state = joblib.load('state_encoder.pkl')
    le_crop = joblib.load('crop_encoder.pkl')
    le_season = joblib.load('season_encoder.pkl')
    print("Model and encoders loaded successfully!")
except:
    print("Model files not found. Please train and save the model first.")
    model = None

# Get the original categories for dropdowns
df = pd.read_csv('crop_yield.csv')
states = sorted(df['State'].unique().tolist())
crops = sorted(df['Crop'].unique().tolist())
seasons = sorted(df['Season'].str.strip().unique().tolist())

@app.route('/')
def home():
    return render_template('index.html', states=states, crops=crops, seasons=seasons)

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded. Please train the model first.'})
    
    try:
        # Get form data
        crop = request.form['crop']
        crop_year = int(request.form['crop_year'])
        season = request.form['season'].strip()
        state = request.form['state']
        area = float(request.form['area'])
        annual_rainfall = float(request.form['annual_rainfall'])
        fertilizer = float(request.form['fertilizer'])
        pesticide = float(request.form['pesticide'])
        
        # Check if this is historical data (previous year)
        current_year = 2026
        actual_yield = None
        has_historical = False
        accuracy_percent = None
        
        if crop_year < current_year:
            # Try to find actual yield from dataset with flexible matching
            # First try exact match
            historical_data = df[
                (df['Crop'].str.strip() == crop) & 
                (df['Crop_Year'] == crop_year) & 
                (df['Season'].str.strip() == season) & 
                (df['State'].str.strip() == state)
            ]
            
            # If no exact match, try matching just crop, year, and state
            if historical_data.empty:
                historical_data = df[
                    (df['Crop'].str.strip() == crop) & 
                    (df['Crop_Year'] == crop_year) & 
                    (df['State'].str.strip() == state)
                ]
            
            if not historical_data.empty:
                # Get the closest match based on area
                closest_match = historical_data.iloc[(historical_data['Area'] - area).abs().argsort()[:1]]
                if not closest_match.empty:
                    actual_yield = float(closest_match['Yield'].values[0])
                    has_historical = True
                    print(f"Found historical data: Actual Yield = {actual_yield}")  # Debug
            else:
                print(f"No historical data found for: {crop}, {crop_year}, {season}, {state}")  # Debug
        
        # Encode categorical variables
        crop_encoded = le_crop.transform([crop])[0]
        state_encoded = le_state.transform([state])[0]
        season_encoded = le_season.transform([season])[0]
        
        # Create feature array in the correct order (without Production)
        # Order: Crop, Crop_Year, Season, State, Area, Annual_Rainfall, Fertilizer, Pesticide
        features = np.array([[crop_encoded, crop_year, season_encoded, state_encoded, 
                            area, annual_rainfall, fertilizer, pesticide]])
        
        # Make prediction
        prediction = model.predict(features)[0]
        
        # Calculate accuracy if historical data exists
        if has_historical and actual_yield is not None and actual_yield > 0:
            accuracy_percent = 100 - (abs(prediction - actual_yield) / actual_yield * 100)
        
        response = {
            'success': True,
            'prediction': round(prediction, 2),
            'unit': 'tons/hectare',
            'has_historical': has_historical
        }
        
        if has_historical:
            response['actual_yield'] = round(actual_yield, 2)
            if accuracy_percent is not None:
                response['accuracy'] = round(accuracy_percent, 2)
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
