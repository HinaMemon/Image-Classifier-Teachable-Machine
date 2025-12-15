import tensorflow as tf
import numpy as np
from PIL import Image
import os

# ===============================
# CONFIG
# ===============================
IMAGE_SIZE = (224, 224)   # Teachable Machine default
MODEL_FILE = "keras_model.h5"   # Must be in same folder
TEST_IMAGE = "Images/test_images.jpg"  # Test image

# ===============================
# LOAD MODEL
# ===============================
try:
    model_path = os.path.join(os.path.dirname(__file__), MODEL_FILE)
    model = tf.keras.models.load_model(model_path)
    print("✅ Model loaded successfully")
except Exception as e:
    print("❌ Error loading model:", e)
    exit()

# ===============================
# LOAD & PREPROCESS IMAGE
# ===============================
try:
    image = Image.open(TEST_IMAGE).convert("RGB")
    image = image.resize(IMAGE_SIZE)

    img_array = np.array(image, dtype=np.float32)
    img_array = img_array / 255.0  # Normalize
    img_array = np.expand_dims(img_array, axis=0)

    print("✅ Image loaded and preprocessed")
except Exception as e:
    print("❌ Error loading image:", e)
    exit()

# ===============================
# PREDICTION
# ===============================
predictions = model.predict(img_array)

print("\n🔍 Raw Predictions:")
print(predictions)

predicted_index = np.argmax(predictions)
confidence = predictions[0][predicted_index] * 100

print(f"\n🎯 Predicted Class Index: {predicted_index}")
print(f"📊 Confidence: {confidence:.2f}%")

print("\n✅ Classification completed successfully")
