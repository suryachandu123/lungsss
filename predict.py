import numpy as np
import librosa
import tensorflow as tf
from utils import extract_mfcc
from sklearn.preprocessing import LabelEncoder
import pandas as pd


# Load trained model
model = tf.keras.models.load_model("lung_disease_model.h5")

# Load diagnosis file (same way as train)
diagnosis_df = pd.read_csv("patient_diagnosis.csv", header=None)
diagnosis_df.columns = ["patient_id", "disease"]

# Prepare label encoder
le = LabelEncoder()
le.fit(diagnosis_df["disease"])


# --------- CHANGE THIS FILE NAME TO TEST ----------
file_path = "audio_and_txt_files/101_1b1_Al_sc_Meditron.wav"
# --------------------------------------------------


# Extract MFCC
features = extract_mfcc(file_path)

if features is None:
    print("Feature extraction failed.")
    exit()

features = features.reshape(1, 1, 40)

# Predict
prediction = model.predict(features)

predicted_class = np.argmax(prediction, axis=1)
predicted_label = le.inverse_transform(predicted_class)

print("Predicted Disease:", predicted_label[0])