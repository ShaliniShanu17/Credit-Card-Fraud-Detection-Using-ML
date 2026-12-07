from flask import Flask, request, jsonify
from keras.models import load_model
import joblib
import numpy as np

app = Flask(__name__)

# Load model and preprocessing objects
model = load_model('model.h5')
vectorization_components = joblib.load('vectorize.pkl')
robust_scaler = vectorization_components['robust_scaler']
time_min = vectorization_components['time_min']
time_max = vectorization_components['time_max']

# Root route
@app.route('/')
def home():
    return "Credit Fraud Detection API is live. Use POST /predict with JSON."

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        # Extract features V1 to V28
        features = [data[f'V{i}'] for i in range(1, 29)]
        amount = float(data['Amount'])
        time = float(data['Time'])

        # Scale features
        scaled_amount = robust_scaler.transform(np.array([[amount]]))
        scaled_time = (time - time_min) / (time_max - time_min)

        # Combine all features
        input_features = np.concatenate((features, scaled_amount.flatten(), [scaled_time]))

        # Make prediction
        prediction = model.predict(np.array([input_features]))

        return jsonify({'fraud_probability': float(prediction[0][0])})
    except Exception as e:
        return jsonify({'error': str(e)})
