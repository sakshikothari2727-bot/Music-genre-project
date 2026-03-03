import os
import librosa
import numpy as np
import joblib
import tensorflow_hub as hub
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import VotingClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# -------------------------------
# YAMNet Cache and Log Configuration
# -------------------------------
# YAMNET_MODEL_HANDLE is the constant for the URL
YAMNET_MODEL_HANDLE = "https://tfhub.dev/google/yamnet/1" 

# Force TF Hub to use the specified cache folder.
os.environ['TFHUB_CACHE_DIR'] = r'D:\music_genre_classifications\tfhub_cache'

# Suppress TensorFlow informational messages and warnings (log level 3 = fatal only)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 

# -------------------------------
# CONFIGURATION
# -------------------------------
DATA_DIR = "genres_original"       # GTZAN dataset path
SAVE_DIR = "saved_model"
TEST_DIR = "test_wav"
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(TEST_DIR, exist_ok=True)

# -------------------------------
# LOAD YAMNet model
# -------------------------------
print("🎵 Loading YAMNet model...")
# This call now respects the TFHUB_CACHE_DIR environment variable
yamnet_model = hub.load(YAMNET_MODEL_HANDLE) 
print("✅ YAMNet model loaded!")
# -------------------------------
# Function to extract embeddings
# -------------------------------
def extract_embedding(waveform):
    """
    Extracts YAMNet embedding from a waveform (assumed 16000Hz).
    """
    try:
        # scores, embeddings, spectrogram = yamnet_model(waveform)
        # To handle potential tensor conversion issues with numpy/librosa array, 
        # ensure the input is converted to a TF tensor before passing to the model.
        scores, embeddings, spectrogram = yamnet_model(waveform)
        
        # Time-average the embeddings to get a single 1024-dim feature vector
        return np.mean(embeddings.numpy(), axis=0)
    except Exception as e:
        print(f"⚠️ Error during embedding extraction: {e}")
        return None

# -------------------------------
# Build dataset with augmentation
# -------------------------------
def build_dataset(data_dir):
    X, y = [], []
    genres = os.listdir(data_dir)
    print(f"🎧 Found genres: {genres}")

    for genre in genres:
        genre_path = os.path.join(data_dir, genre)
        if not os.path.isdir(genre_path):
            continue

        files = os.listdir(genre_path)
        for file in tqdm(files, desc=f"Processing {genre}", ncols=80):
            file_path = os.path.join(genre_path, file)
            
            try:
                # Load audio once for base and augmentation
                audio, sr = librosa.load(file_path, sr=16000, mono=True)
            except Exception as e:
                print(f"⚠️ Could not load audio file {file_path}: {e}")
                continue
            
            # 1. Base Embedding
            emb = extract_embedding(audio)
            if emb is not None:
                X.append(emb)
                y.append(genre)

                # --- Simple Data Augmentation ---
                # Slight pitch shift and time stretch
                
                # 2. Pitch Shift (1 step up)
                shifted = librosa.effects.pitch_shift(audio, sr=sr, n_steps=1)
                emb_shift = extract_embedding(shifted)
                
                # 3. Time Stretch (0.9x speed)
                stretched = librosa.effects.time_stretch(audio, rate=0.9)
                emb_stretch = extract_embedding(stretched)
                
                if emb_shift is not None:
                    X.append(emb_shift)
                    y.append(genre)
                
                if emb_stretch is not None:
                    X.append(emb_stretch)
                    y.append(genre)

    return np.array(X), np.array(y)

# -------------------------------
# Split dataset
# -------------------------------
X, y = build_dataset(DATA_DIR)
print(f"Total features extracted: {X.shape[0]}")
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

# -------------------------------
# Define Ensemble Model (Voting Classifier)
# -------------------------------
# Base classifiers for the ensemble
svm = SVC(kernel='rbf', probability=True, C=10, random_state=42)
rf = RandomForestClassifier(n_estimators=200, random_state=42)
log_reg = LogisticRegression(max_iter=2000, random_state=42)

ensemble = VotingClassifier(
    estimators=[('svm', svm), ('rf', rf), ('lr', log_reg)],
    voting='soft', # Use soft voting for probability-based prediction
    n_jobs=-1
)


# -------------------------------
# Train Ensemble
# -------------------------------
print("🚀 Training Ensemble Model...")
ensemble.fit(X_train, y_train)

# -------------------------------
# Evaluate
# -------------------------------
y_pred = ensemble.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"✅ Ensemble Model Accuracy: {acc * 100:.2f}%")
print("\nDetailed Report:\n", classification_report(y_test, y_pred, target_names=label_encoder.classes_))

# -------------------------------
# Save Models
# -------------------------------
joblib.dump(ensemble, os.path.join(SAVE_DIR, "ensemble_model.pkl"))
joblib.dump(label_encoder, os.path.join(SAVE_DIR, "label_encoder.pkl"))
print(f"💾 Ensemble model and label encoder saved successfully to {SAVE_DIR}/")