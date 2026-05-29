import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from utils.feature_extraction import extract_features

model = load_model('model.h5')
classes = np.load('classes.npy')

st.title("Speech Emotion Recognition")

uploaded_file = st.file_uploader("Upload WAV File")

if uploaded_file is not None:
    with open("temp.wav", "wb") as f:
        f.write(uploaded_file.getbuffer())

    features = extract_features("temp.wav")
    features = features.reshape(1, 40, 1)

    prediction = model.predict(features)
    emotion = classes[np.argmax(prediction)]

    st.success(f"Predicted Emotion: {emotion}")