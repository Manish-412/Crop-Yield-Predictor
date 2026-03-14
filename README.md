# Crop Yield Prediction Web Application 🌾

A machine learning-powered web application that predicts crop yield based on various agricultural parameters using Random Forest Regressor.

## Features

- **Interactive Web Interface**: User-friendly form to input crop parameters
- **Real-time Predictions**: Get instant yield predictions
- **High Accuracy**: Model achieves ~99% R² score
- **Beautiful UI**: Modern, responsive design with gradient themes

## Project Structure

```
CODE/
├── app.py                      # Flask backend application
├── save_model.py              # Script to train and save the model
├── crop_yield.csv             # Dataset
├── TEST.ipynb                 # Jupyter notebook with model development
├── requirements.txt           # Python dependencies
├── templates/
│   └── index.html            # Web interface
├── static/
│   └── style.css             # Styling
└── (model files - generated after training)
    ├── crop_yield_model.pkl
    ├── state_encoder.pkl
    ├── crop_encoder.pkl
    └── season_encoder.pkl
```

## Installation & Setup

### 1. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 2. Train and Save the Model

Run the save_model.py script to train the Random Forest model and save it:

```powershell
python save_model.py
```

This will create the necessary model files (`.pkl`) that the web app needs.

### 3. Run the Web Application

```powershell
python app.py
```

The application will start on `http://127.0.0.1:5000`

### 4. Open in Browser

Navigate to `http://127.0.0.1:5000` in your web browser to use the application.

## Usage

1. Fill in the form with the following parameters:
   - **Crop Type**: Select from available crops
   - **State**: Choose the state
   - **Season**: Select growing season
   - **Crop Year**: Enter the year (1990-2030)
   - **Area**: Cultivation area in hectares
   - **Production**: Expected/actual production in tons
   - **Annual Rainfall**: Rainfall in millimeters
   - **Fertilizer**: Fertilizer used in kg
   - **Pesticide**: Pesticide used in kg

2. Click **Predict Yield** button

3. View the predicted yield in tons/hectare

## Model Details

- **Algorithm**: Random Forest Regressor
- **Features**: Crop type, State, Season, Year, Area, Production, Rainfall, Fertilizer, Pesticide
- **Target**: Crop Yield (tons/hectare)
- **Performance**: R² Score ~0.99
- **Training**: 300 estimators, 80-20 train-test split

## Technologies Used

- **Backend**: Flask (Python web framework)
- **ML**: scikit-learn (Random Forest)
- **Data Processing**: pandas, numpy
- **Frontend**: HTML5, CSS3, JavaScript
- **Model Persistence**: joblib

## API Endpoint

### POST /predict

Accepts form data and returns yield prediction.

**Request**: Form data with all crop parameters

**Response**: 
```json
{
    "success": true,
    "prediction": 2.45,
    "unit": "tons/hectare"
}
```

## Troubleshooting

**Model not found error:**
- Make sure you've run `python save_model.py` first to train and save the model

**Import errors:**
- Ensure all dependencies are installed: `pip install -r requirements.txt`

**Port already in use:**
- Change the port in app.py: `app.run(debug=True, port=5001)`

## Future Enhancements

- Add data visualization of predictions
- Historical prediction tracking
- Export predictions to CSV/PDF
- Add more ML models for comparison
- RESTful API for mobile applications

## License

This project is for educational purposes.

---

**Made with ❤️ using Flask and Machine Learning**
