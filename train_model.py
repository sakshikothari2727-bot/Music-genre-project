import os
import numpy as np
import tensorflow_hub as hub
import librosa
import joblib
import shutil
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm
from xgboost import XGBClassifier

# ---------------- Configuration ----------------
DATA_DIR = "genres_original"
MODEL_SAVE_PATH = "saved_model/genre_xgb.pkl"
ENCODER_SAVE_PATH = "saved_model/label_encoder.pkl"
YAMNET_MODEL_HANDLE = "https://tfhub.dev/google/yamnet/1"

# ---------------- Load YAMNet ----------------
print("🔄 Loading YAMNet model...")
yamnet_model = hub.load(YAMNET_MODEL_HANDLE)
print("✅ YAMNet loaded successfully!")

# ---------------- Feature Extraction ----------------
def extract_yamnet_features(file_path):
    try:
        wav_data, sr = librosa.load(file_path, sr=16000)
        scores, embeddings, _ = yamnet_model(wav_data)
        return np.mean(embeddings.numpy(), axis=0)
    except Exception as e:
        print(f"❌ Error processing {file_path}: {e}")
        return None

# ---------------- Prepare Dataset ----------------
print("🎵 Extracting features from GTZAN dataset...")
features, labels, file_paths = [], [], []

genres = sorted(os.listdir(DATA_DIR))
for genre in genres:
    genre_path = os.path.join(DATA_DIR, genre)
    if not os.path.isdir(genre_path):
        continue
    for file in tqdm(os.listdir(genre_path), desc=f"Processing {genre}"):
        if file.endswith(".wav"):
            file_path = os.path.join(genre_path, file)
            emb = extract_yamnet_features(file_path)
            if emb is not None:
                features.append(emb)
                labels.append(genre)
                file_paths.append(file_path)

features = np.array(features)
labels = np.array(labels)

# ---------------- Encode Labels ----------------
encoder = LabelEncoder()
y = encoder.fit_transform(labels)

# ---------------- Train-Test Split ----------------
X_train, X_test, y_train, y_test, X_train_files, X_test_files = train_test_split(
    features, y, file_paths, test_size=0.2, random_state=42, stratify=y
)

# ---------------- Save 20% Test Files ----------------
os.makedirs("test_wav", exist_ok=True)
for f in X_test_files:
    shutil.copy(f, os.path.join("test_wav", os.path.basename(f)))
print(f"✅ Copied {len(X_test_files)} test files to 'test_wav/' folder for verification.")

# ---------------- Train XGBoost Classifier ----------------
print("🎯 Training XGBoost model on YAMNet embeddings...")
clf = XGBClassifier(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=8,
    subsample=0.9,
    colsample_bytree=0.9,
    random_state=42,
    n_jobs=-1
)
clf.fit(X_train, y_train)

# ---------------- Evaluate ----------------
accuracy = clf.score(X_test, y_test)
print(f"✅ Model accuracy on test set: {accuracy * 100:.2f}%")

# ---------------- Save Model & Encoder ----------------
os.makedirs("saved_model", exist_ok=True)
joblib.dump(clf, MODEL_SAVE_PATH)
joblib.dump(encoder, ENCODER_SAVE_PATH)

print("💾 Model and encoder saved successfully!")
