import numpy as np
import pandas as pd
import os
import pickle

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, LSTM, BatchNormalization, Bidirectional
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from utils import extract_features


# -----------------------------
# Load Dataset
# -----------------------------

diagnosis_df = pd.read_csv("patient_diagnosis.csv", header=None)
diagnosis_df.columns = ["patient_id", "disease"]

audio_dataset_path = "audio_and_txt_files"

features = []
diagnosis_dict = dict(zip(diagnosis_df["patient_id"], diagnosis_df["disease"]))

print("Extracting features...")

for file in os.listdir(audio_dataset_path):
    if file.endswith(".wav"):
        try:
            patient_id = int(file.split("_")[0])

            if patient_id in diagnosis_dict:
                file_path = os.path.join(audio_dataset_path, file)
                data = extract_features(file_path)

                if data is not None:
                    features.append([data, diagnosis_dict[patient_id], patient_id])

        except:
            continue

if len(features) == 0:
    print("No data loaded.")
    exit()

features_df = pd.DataFrame(features, columns=['feature', 'class', 'patient_id'])

X = np.array(features_df['feature'].tolist())
y = np.array(features_df['class'].tolist())
patient_ids = np.array(features_df['patient_id'].tolist())

print("Total samples:", len(X))
print("Class distribution:")
print(pd.Series(y).value_counts())


# -----------------------------
# Encode Labels
# -----------------------------

le = LabelEncoder()
y_encoded = le.fit_transform(y)

print("\nClasses:", le.classes_)


# -----------------------------
# Patient-Based Train/Test Split (Fix: guarantee all classes in train)
# -----------------------------

# Group patients by disease to ensure all classes in train
disease_to_patients = {}
for pid in np.unique(patient_ids):
    disease = y[patient_ids == pid][0]
    if disease not in disease_to_patients:
        disease_to_patients[disease] = []
    disease_to_patients[disease].append(pid)

train_patients = []
test_patients = []
np.random.seed(42)

for disease, pids in disease_to_patients.items():
    pids = np.array(pids)
    np.random.shuffle(pids)
    if len(pids) == 1:
        # Only 1 patient for this disease - keep in train only
        train_patients.extend(pids)
    else:
        split = max(1, int(len(pids) * 0.8))
        train_patients.extend(pids[:split])
        test_patients.extend(pids[split:])

train_mask = np.isin(patient_ids, train_patients)
test_mask = np.isin(patient_ids, test_patients)

X_train, y_train = X[train_mask], y_encoded[train_mask]
X_test, y_test = X[test_mask], y_encoded[test_mask]

print(f"\nTrain samples: {len(X_train)}, Test samples: {len(X_test)}")
print("Train classes present:", np.unique(y_train))


# -----------------------------
# Normalize Features
# -----------------------------

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Save scaler
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
print("Scaler saved.")


# -----------------------------
# SMOTE Oversampling (Fix: balance rare classes)
# -----------------------------

print("\nApplying SMOTE to balance classes...")
print("Before SMOTE:", pd.Series(y_train).value_counts().to_dict())

try:
    # Use k_neighbors based on rarest class count
    min_samples = pd.Series(y_train).value_counts().min()
    k = max(1, min(2, min_samples - 1))
    sm = SMOTE(random_state=42, k_neighbors=k)
    X_train, y_train = sm.fit_resample(X_train, y_train)
    print("After SMOTE:", pd.Series(y_train).value_counts().to_dict())
except Exception as e:
    print("SMOTE failed, continuing without it:", str(e))


# -----------------------------
# Convert Labels to Categorical
# -----------------------------

num_classes = len(le.classes_)
y_train_cat = to_categorical(y_train, num_classes=num_classes)
y_test_cat = to_categorical(y_test, num_classes=num_classes)


# -----------------------------
# Class Weights
# -----------------------------

class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.arange(num_classes),
    y=y_train
)
class_weights_dict = dict(enumerate(class_weights))


# -----------------------------
# Reshape for LSTM
# -----------------------------

feature_size = X_train.shape[1]  # 136 features now

X_train = X_train.reshape(X_train.shape[0], 1, feature_size)
X_test = X_test.reshape(X_test.shape[0], 1, feature_size)


# -----------------------------
# Build Improved Model
# -----------------------------

model = Sequential()

model.add(Bidirectional(LSTM(128, return_sequences=True), input_shape=(1, feature_size)))
model.add(BatchNormalization())

model.add(Bidirectional(LSTM(64)))
model.add(Dropout(0.4))

model.add(Dense(128, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.3))

model.add(Dense(64, activation='relu'))
model.add(Dropout(0.2))

model.add(Dense(num_classes, activation='softmax'))

model.compile(
    loss='categorical_crossentropy',
    optimizer=Adam(learning_rate=0.001),
    metrics=['accuracy']
)

model.summary()


# -----------------------------
# Callbacks
# -----------------------------

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=15,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=7,
    min_lr=0.00001,
    verbose=1
)


# -----------------------------
# Train Model
# -----------------------------

history = model.fit(
    X_train, y_train_cat,
    validation_data=(X_test, y_test_cat),
    epochs=100,
    batch_size=16,
    class_weight=class_weights_dict,
    callbacks=[early_stop, reduce_lr]
)


# -----------------------------
# Evaluate
# -----------------------------

test_loss, test_acc = model.evaluate(X_test, y_test_cat)
print("\n✅ Test Accuracy:", round(test_acc * 100, 2), "%")

# Per-class accuracy
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)

print("\n📊 Per-Class Results:")
for i, cls in enumerate(le.classes_):
    mask = y_test == i
    if mask.sum() > 0:
        correct = (y_pred_classes[mask] == i).sum()
        print(f"  {cls}: {correct}/{mask.sum()} correct")


# -----------------------------
# Save Model
# -----------------------------

model.save("lung_disease_model.h5")
print("\n✅ Model saved successfully!")