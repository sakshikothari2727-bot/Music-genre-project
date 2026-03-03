import streamlit as st
import joblib
import numpy as np
import librosa
import os
import tensorflow_hub as hub
import tempfile
from sklearn.preprocessing import LabelEncoder
# Necessary imports for joblib to successfully load the pickled models
from xgboost import XGBClassifier
from sklearn.ensemble import VotingClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
import warnings

warnings.filterwarnings("ignore") # Suppress librosa and other warnings

# ------------------- GENRE STYLES (Used by both pages) -------------------
GENRE_STYLES = {
    "rock": {"color": "rgb(255, 75, 75)", "icon": "🎸", "desc": "Energetic, guitar-driven sound with strong rhythm sections, often featuring prominent vocals and a fast tempo. Subgenres include hard rock, punk, and alternative."},
    "blues": {"color": "rgb(100, 150, 255)", "icon": "🎷", "desc": "Characterized by specific chord progressions (the 12-bar blues), melancholic lyrics, and expressive techniques like bent notes and vibrato. Foundation of modern popular music."},
    "metal": {"color": "rgb(150, 150, 150)", "icon": "🤘", "desc": "Intensely loud, aggressive, and fast music with heavily distorted guitars, often technically demanding solos, and powerful drumming. Themes are often dark or epic."},
    "pop": {"color": "rgb(255, 100, 255)", "icon": "🎤", "desc": "Commercial and widely popular music designed for mass appeal. Focuses on simple, catchy melodies, a standard song structure, and production quality."},
    "jazz": {"color": "rgb(200, 100, 255)", "icon": "🎺", "desc": "Defined by improvisation, syncopated rhythms, and polyrhythms. Features instruments like saxophone, trumpet, and piano, encouraging complex harmonic and melodic interplay."},
    "classical": {"color": "rgb(100, 255, 100)", "icon": "🎻", "desc": "Art music produced or rooted in the traditions of Western liturgical and secular music. Known for complex forms like the symphony, concerto, and sonata."},
    "hiphop": {"color": "rgb(255, 150, 50)", "icon": "🎧", "desc": "A cultural movement and musical genre characterized by rhythmic and rhyming speech (rapping), rhythmic musical accompaniment, and sampling from other records."},
    "country": {"color": "rgb(150, 100, 50)", "icon": "🤠", "desc": "A blend of traditional folk music, and Western music. Characterized by simple forms, strong narrative lyrics, and instruments like the banjo, fiddle, and acoustic guitar."},
    "disco": {"color": "rgb(255, 255, 100)", "icon": "🕺", "desc": "Rhythmic music dominated by a steady four-on-the-floor beat, syncopated bass lines, and orchestral instrumentation like strings, horns, electric pianos, and synthesizers."},
    "reggae": {"color": "rgb(50, 200, 50)", "icon": "🥁", "desc": "Originating in Jamaica, characterized by a heavy, syncopated rhythm, focusing on the off-beat known as the skank. Often associated with political or social commentary."},
}

# ------------------- MODEL CONSTANTS -------------------
XGB_MODEL_PATH = "saved_model/genre_xgb.pkl"
ENSEMBLE_MODEL_PATH = "saved_model/ensemble_model.pkl"
ENCODER_PATH = "saved_model/label_encoder.pkl"
YAMNET_MODEL_HANDLE = "https://tfhub.dev/google/yamnet/1"

# Configuration for TensorFlow and TF Hub
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TFHUB_CACHE_DIR'] = '/tmp/tfhub_cache' # Removed specific cache setting

# ------------------- LOAD MODELS -------------------
@st.cache_resource
def load_all_models():
    """Load YAMNet, both classifiers, and label encoder only once."""
    
    yamnet_model = None
    xgb_classifier = None
    ensemble_classifier = None
    label_encoder = None
    
    # We use st.empty() for persistent status messages in the sidebar
    model_status_placeholder = st.sidebar.empty()

    try:
        # Load YAMNet
        with st.spinner("Loading YAMNet feature extractor..."):
            yamnet_model = hub.load(YAMNET_MODEL_HANDLE)
    except Exception as e:
        model_status_placeholder.error(f"❌ Error loading YAMNet: {e}")
        return None, None, None, None

    # Load Label Encoder
    try:
        label_encoder = joblib.load(ENCODER_PATH)
    except Exception:
        model_status_placeholder.warning(f"⚠️ Label Encoder not found at {ENCODER_PATH}. Predictions may fail.")
        
    # Load XGBoost Classifier
    try:
        xgb_classifier = joblib.load(XGB_MODEL_PATH)
    except Exception:
        model_status_placeholder.warning(f"⚠️ XGBoost Model not found at {XGB_MODEL_PATH}. Prediction for XGBoost will be skipped.")

    # Load Ensemble Classifier
    try:
        ensemble_classifier = joblib.load(ENSEMBLE_MODEL_PATH)
    except Exception:
        model_status_placeholder.warning(f"⚠️ Ensemble Model not found at {ENSEMBLE_MODEL_PATH}. Prediction for Ensemble will be skipped.")

    if not xgb_classifier and not ensemble_classifier:
        model_status_placeholder.error("🛑 No classifier models could be loaded.")
    else:
        model_status_placeholder.success("✅ All necessary components loaded.")
        
    return yamnet_model, xgb_classifier, ensemble_classifier, label_encoder

# ------------------- FEATURE EXTRACTION -------------------
def extract_yamnet_features(file_path, yamnet_model):
    """Extracts the time-averaged 1024-D YAMNet embedding."""
    try:
        # Load the audio file, resampling to 16kHz which YAMNet expects
        wav_data, sr = librosa.load(file_path, sr=16000)
        # YAMNet returns scores, embeddings, and spectrogram
        _, embeddings, _ = yamnet_model(wav_data)
        # Average the embeddings over time to get a single feature vector
        feature = np.mean(embeddings.numpy(), axis=0)
        return feature.reshape(1, -1)
    except Exception as e:
        st.error(f"Error during feature extraction: {e}")
        return None

# ------------------- PREDICTION -------------------
def predict_genre(features, model, encoder):
    """Performs prediction and returns genre and confidence."""
    if model is None or encoder is None:
        return "Model Not Loaded", 0.0
    
    try:
        # Predict the numerical label
        pred_label = model.predict(features)[0]
        # Convert numerical label back to genre string
        genre = encoder.inverse_transform([pred_label])[0].upper()
        # Get probabilities for confidence score
        probs = model.predict_proba(features)[0]
        confidence = np.max(probs)
        return genre, confidence
    except Exception as e:
        st.error(f"Prediction Error: {e}")
        return "Prediction Failed", 0.0

# ------------------- PAGE 1: DESCRIPTION -------------------
def show_genre_description_page():
    """Renders the music genre description content."""
    st.title("🎵 The World of Music Genres")
    st.markdown("This application classifies music based on **10 common genres** from the GTZAN dataset. Learn a bit about each one below!")

    # --- Genre Display ---
    cols = st.columns(2)
    genre_list = list(GENRE_STYLES.items())

    for i, (genre, style) in enumerate(genre_list):
        with cols[i % 2]:
            html_content = f"""
            <div class="genre-card">
                <div class="genre-title" style="color: {style['color']};">
                    <span style="font-size: 1.5em; margin-right: 10px;">{style['icon']}</span>
                    {genre.upper()}
                </div>
                <p style="color: #8b949e;">{style['desc']}</p>
            </div>
            """
            st.markdown(html_content, unsafe_allow_html=True)
            
# ------------------- PAGE 2: COMPARISON -------------------
def show_model_comparison_page(yamnet_model, xgb_classifier, ensemble_classifier, label_encoder):
    """Renders the model comparison and prediction content."""
    st.title("🎧 Model Prediction Comparison")
    st.markdown("Upload a `.wav` or `.mp3` file to compare predictions from the **Ensemble Model** (Optimized) and the **XGBoost Model** (Baseline).")
    
    if yamnet_model is None or label_encoder is None:
        st.error("Cannot proceed. Essential components (YAMNet/Encoder) failed to load.")
        return

    if xgb_classifier is None and ensemble_classifier is None:
        st.error("No classifier models were successfully loaded. Cannot perform prediction comparison.")
        return
    
    # File uploader
    uploaded_file = st.file_uploader("Upload Audio File", type=['wav', 'mp3'])
    
    if uploaded_file is not None:
        # Save uploaded file to a temporary location for librosa to read
        suffix = os.path.splitext(uploaded_file.name)[1]
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(uploaded_file.read())
            temp_path = tmp_file.name
            
        st.audio(temp_path, format=f'audio/{suffix.lstrip(".")}')

        if st.button("Compare Predictions", type="primary"):
            st.markdown("---")
            try:
                # 1. Feature Extraction
                with st.spinner("Extracting YAMNet features..."):
                    features = extract_yamnet_features(temp_path, yamnet_model)
                
                if features is None:
                    return

                # 2. Prediction Display
                col1, col2 = st.columns(2)
                ensemble_genre = "N/A"
                xgb_genre = "N/A"

                # --- Ensemble Model Prediction ---
                with col1:
                    st.subheader("1. Ensemble Model (High Accuracy)")
                    ensemble_genre, ensemble_confidence = predict_genre(features, ensemble_classifier, label_encoder)
                    
                    style = GENRE_STYLES.get(ensemble_genre.lower(), {"color": "#5b5b5b", "icon": "❓"})
                    
                    # Blue/Primary color scheme
                    box_color = "#1f2a37" if ensemble_classifier else "#374151"
                    border_color = "#3b82f6" if ensemble_classifier else "#6b7280"

                    st.markdown(f"""
                        <div style='background-color:{box_color}; padding:20px; border-radius:10px; border-left:5px solid {border_color};'>
                            <h3>Predicted Genre:</h3>
                            <h1 style='color:{style['color']}; font-size:36px; font-weight:700;'>{style['icon']} {ensemble_genre}</h1>
                            <p>Confidence: <strong>{ensemble_confidence*100:.2f}%</strong></p>
                        </div>
                    """, unsafe_allow_html=True)
                        
                # --- XGBoost Model Prediction ---
                with col2:
                    st.subheader("2. XGBoost Model (Baseline Accuracy)")
                    xgb_genre, xgb_confidence = predict_genre(features, xgb_classifier, label_encoder)
                    
                    style = GENRE_STYLES.get(xgb_genre.lower(), {"color": "#FF9800", "icon": "❓"})
                    
                    # Orange/Secondary color scheme
                    box_color = "#1f2a37" if xgb_classifier else "#374151"
                    border_color = "#f97316" if xgb_classifier else "#6b7280"

                    st.markdown(f"""
                        <div style='background-color:{box_color}; padding:20px; border-radius:10px; border-left:5px solid {border_color};'>
                            <h3>Predicted Genre:</h3>
                            <h1 style='color:{style['color']}; font-size:36px; font-weight:700;'>{style['icon']} {xgb_genre}</h1>
                            <p>Confidence: <strong>{xgb_confidence*100:.2f}%</strong></p>
                        </div>
                    """, unsafe_allow_html=True)

                # --- Agreement/Disagreement Summary ---
                if ensemble_classifier and xgb_classifier:
                    if ensemble_genre == xgb_genre:
                        st.success(f"🎉 **Models Agree!** Both predicted **{ensemble_genre}**.")
                    else:
                        st.warning(f"🧐 **Models Disagree!** The Ensemble Model predicted **{ensemble_genre}** (higher confidence) vs. XGBoost's **{xgb_genre}**.")
                        
            except Exception as e:
                st.error(f"An unexpected error occurred during prediction: {e}")

            finally:
                # Clean up the temporary file
                if os.path.exists(temp_path):
                    os.remove(temp_path)
    else:
        st.info("⬆ Upload a .wav or .mp3 file to start the comparison.")


# ------------------- MAIN APPLICATION LOGIC -------------------
def main_app():
    """Main function to configure the app and handle page routing."""
    
    # 1. Global Page Configuration
    st.set_page_config(
        page_title="Music Genre Classifier", 
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # 2. Global Styling (Dark Mode and Card Styles)
    st.markdown("""
        <style>
            /* General background for a darker canvas */
            .stApp {
                background-color: #0d1117; 
                color: #ffffff;
            }
            /* Style for headers and text (ensuring good contrast) */
            h1, h2, h3, h4, .stMarkdown {
                color: #c9d1d9;
            }
            /* Card-like effect for genre descriptions */
            .genre-card {
                padding: 20px;
                margin-bottom: 15px;
                border-radius: 10px;
                border: 1px solid #30363d;
                background-color: #161b22;
                box-shadow: 0 4px 6px rgba(0, 0, 0, 0.4);
                transition: transform 0.2s;
            }
            .genre-card:hover {
                transform: translateY(-3px);
                border-color: #8b949e;
            }
            .genre-title {
                font-size: 20px;
                font-weight: bold;
                margin-bottom: 5px;
                display: flex;
                align-items: center;
            }
        </style>
    """, unsafe_allow_html=True)

    # 3. Sidebar Navigation
    st.sidebar.title("App Navigation")
    
    # Select box for page selection
    page = st.sidebar.selectbox(
        "Go to",
        ("🎵 Genre Description", "🎧 Model Comparison & Predict")
    )
    
    st.sidebar.markdown("---")
    st.sidebar.header("Model Status")
    
    # Load models globally using st.cache_resource
    yamnet_model, xgb_classifier, ensemble_classifier, label_encoder = load_all_models()

    # 4. Page Routing
    if page == "🎵 Genre Description":
        show_genre_description_page()
    elif page == "🎧 Model Comparison & Predict":
        show_model_comparison_page(yamnet_model, xgb_classifier, ensemble_classifier, label_encoder)

if __name__ == '__main__':
    main_app()