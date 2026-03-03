import os
import tensorflow_hub as hub

# Force TensorFlow Hub to use a known cache folder
os.environ['TFHUB_CACHE_DIR'] = r'D:\music_genre_classifications\tfhub_cache'

try:
    print("🔄 Downloading/loading YAMNet model...")
    yamnet_model = hub.load("https://tfhub.dev/google/yamnet/1")
    print("✅ YAMNet loaded successfully!")
except Exception as e:
    import traceback
    print("❌ Error loading YAMNet model:")
    traceback.print_exc()
