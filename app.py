from flask import Flask, request, jsonify, render_template
import os
import numpy as np
import tensorflow as tf
import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder
from utils import extract_features

app = Flask(__name__)

# -----------------------------
# Load Trained Model Once
# -----------------------------
model = tf.keras.models.load_model("lung_disease_model.h5")

diagnosis_df = pd.read_csv("patient_diagnosis.csv", header=None)
diagnosis_df.columns = ["patient_id", "disease"]

le = LabelEncoder()
le.fit(diagnosis_df["disease"])

# -----------------------------
# Load Scaler (Fix: was missing before)
# -----------------------------
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)


# -----------------------------
# Home Route
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")


# -----------------------------
# Prediction Route
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():

    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"})

    file = request.files['file']

    if file.filename == '':
        return jsonify({"error": "No selected file"})

    # Save uploaded file temporarily
    temp_path = "temp.wav"
    file.save(temp_path)

    # Extract features (136 features)
    features = extract_features(temp_path)

    if features is None:
        return jsonify({"error": "Feature extraction failed"})

    # Apply scaler
    features = scaler.transform(features.reshape(1, -1))

    # Reshape for LSTM (dynamic size)
    features = features.reshape(1, 1, features.shape[1])

    # Predict
    prediction = model.predict(features)
    print("Raw prediction probabilities:", prediction)
    print("Class order:", le.classes_)

    predicted_class = np.argmax(prediction, axis=1)
    predicted_label = le.inverse_transform(predicted_class)

    predicted_disease = predicted_label[0]
    confidence = float(np.max(prediction))

    if predicted_disease == "Healthy":
        message = "You are likely Healthy."
    else:
        message = f"Signs of {predicted_disease} detected. Please consult a doctor."

    # -----------------------------
    # Fix: Cleanup temp file after prediction
    # -----------------------------
    if os.path.exists(temp_path):
        os.remove(temp_path)

    return jsonify({
        "prediction": predicted_disease,
        "confidence": round(confidence * 100, 2),  # Fix: return as percentage
        "message": message
    })


# -----------------------------
# Run App
# -----------------------------
if __name__ == "__main__":
    app.run(debug=False)