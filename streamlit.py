import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

# Page Configuration
st.set_page_config(page_title="Animal Image Classification", page_icon="🐾", layout="centered")

# Load the Trained CNN Model
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "cnn_model-1.keras"
    return tf.keras.models.load_model(model_path, compile=False)

model = load_model()

# Animal Classes
class_names = ["cat", "chicken", "dog", "horse", "sheep"]

# Application Title
st.title("🐾 Animal Image Classification")
st.write("Upload an animal image and the trained CNN model will predict its category.")
st.info("Supported animals: Cat, Chicken, Dog, Horse, Sheep")

# Upload Image
uploaded_file = st.file_uploader("Choose an animal image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display Uploaded Image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=350)


    # Prediction Button
    if st.button("Classify Animal"):
        # Image Preprocessing
        image_resized = image.resize((128, 128), Image.Resampling.BILINEAR)
        image_array = np.array(image_resized, dtype=np.float32)
        image_array = image_array / 255.0
        image_array = np.expand_dims(image_array, axis=0)

        # Model Prediction
        predictions = model.predict(image_array, verbose=0)
        predicted_index = np.argmax(predictions[0])
        predicted_class = class_names[predicted_index]
        confidence = predictions[0][predicted_index] * 100

        # Display Prediction Results
        st.subheader("Prediction Results")
        st.success(f"Predicted Animal: {predicted_class.capitalize()}")
        st.metric("Confidence Score", f"{confidence:.2f}%")
        st.progress(float(confidence / 100))

# Footer
st.divider()
st.caption("CSDS4208 - Deep Learning Project")
