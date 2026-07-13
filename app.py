from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pandas as pd
import joblib

app = Flask(__name__)
CORS(app)
# Load model
model = joblib.load("model.pkl")

# Home route
@app.route('/')
def home():
    return "Smart Parking Prediction API Running"

# Serve frontend
@app.route('/frontend')
def frontend():
    return send_from_directory('.', 'index.html')

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    data = request.json

    hour = data['hour']
    day = data['day']
    occupied = data['occupied_slots']
    entry = data['entry']
    exit = data['exit']

    input_data = pd.DataFrame([[hour, day, occupied, entry, exit]],
        columns=['hour', 'day', 'occupied_slots', 'entry', 'exit'])

    prediction = model.predict(input_data)
    result = "FULL" if prediction[0] == 1 else "AVAILABLE"
    return jsonify({"prediction": result})

# Run app
if __name__ == "__main__":
    app.run(debug=True)