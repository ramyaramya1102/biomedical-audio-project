
import streamlit as st
import librosa
import numpy as np
import pandas as pd
import joblib
import os
import io

st.set_page_config(
    page_title="AI Biomedical Audio System",
    page_icon="🫀",
    layout="wide"
)

BASE = "/content/drive/MyDrive/Biomedical_Audio_Project"
RESULTS = os.path.join(BASE, "Results")

@st.cache_resource
def load_models():
    audio_model = joblib.load(
        os.path.join(RESULTS, "audio_classifier.pkl")
    )
    quality_model = joblib.load(
        os.path.join(RESULTS, "quality_assessment_model.pkl")
    )
    return audio_model, quality_model

def extract_features(audio):
    y, sr = librosa.load(
        io.BytesIO(audio.getvalue()),
        sr=16000,
        mono=True
    )

    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=13
    ).mean(axis=1)

    features = {
        "Duration": len(y) / sr,
        "RMS": float(np.mean(
            librosa.feature.rms(y=y)
        )),
        "ZCR": float(np.mean(
            librosa.feature.zero_crossing_rate(y=y)
        )),
        "Centroid": float(np.mean(
            librosa.feature.spectral_centroid(y=y, sr=sr)
        ))
    }

    for i in range(13):
        features[f"MFCC_{i+1}"] = float(mfcc[i])

    return y, sr, features

st.title("🫀 AI Biomedical Audio Analysis System")

st.write(
    "Cross-Device Biomedical Audio Reliability "
    "Benchmarking and Adaptive Quality Assessment"
)

st.sidebar.title("Navigation")

page = st.sidebar.selectbox(
    "Choose a Module",
    [
        "Home",
        "Audio Analysis",
        "Quality Assessment",
        "Device Benchmarking",
        "Project Results"
    ]
)

if page == "Home":
    st.header("Welcome to AI Biomedical Audio System")
    st.write("Analyze Heart and Lung sounds using AI.")
    st.info("Upload a WAV audio file to begin.")

elif page == "Audio Analysis":
    st.header("Heart and Lung Audio Classification")

    audio = st.file_uploader(
        "Upload Heart or Lung WAV Audio",
        type=["wav"],
        key="audio_file"
    )

    if audio:
        st.audio(audio)

        if st.button("Analyze Audio"):
            try:
                audio_model, quality_model = load_models()
                y, sr, features = extract_features(audio)

                feature_order = [
                    "Duration", "RMS", "ZCR", "Centroid"
                ] + [f"MFCC_{i}" for i in range(1, 14)]

                input_data = pd.DataFrame(
                    [[features[x] for x in feature_order]],
                    columns=feature_order
                )

                prediction = audio_model.predict(input_data)[0]

                st.success(f"Predicted Audio Type: {prediction}")
                st.write("Audio Duration:", round(len(y)/sr, 2), "seconds")
                st.write("Sample Rate:", sr, "Hz")

                st.subheader("Extracted Audio Features")
                st.dataframe(input_data)

            except Exception as e:
                st.error(f"Error: {e}")

elif page == "Quality Assessment":
    st.header("AI Audio Quality Assessment")

    audio = st.file_uploader(
        "Upload WAV Audio for Quality Assessment",
        type=["wav"],
        key="quality_file"
    )

    if audio:
        st.audio(audio)

        if st.button("Check Audio Quality"):
            try:
                audio_model, quality_model = load_models()
                y, sr, features = extract_features(audio)

                quality_data = pd.DataFrame([{
                    "RMS": features["RMS"],
                    "ZCR": features["ZCR"],
                    "Centroid": features["Centroid"]
                }])

                result = quality_model.predict(quality_data)[0]

                st.success(f"Predicted Quality Class: {result}")
                st.dataframe(quality_data)

            except Exception as e:
                st.error(f"Error: {e}")

elif page == "Device Benchmarking":
    st.header("Cross-Device Benchmarking")

    audio = st.file_uploader(
        "Upload WAV Audio",
        type=["wav"],
        key="device_file"
    )

    if audio:
        y, sr = librosa.load(
            io.BytesIO(audio.getvalue()),
            sr=16000,
            mono=True
        )

        results = []

        for device, target_sr in [
            ("Device A", 8000),
            ("Device B", 16000),
            ("Device C", 22050)
        ]:
            if target_sr == sr:
                processed = y
            else:
                processed = librosa.resample(
                    y=y,
                    orig_sr=sr,
                    target_sr=target_sr
                )

            results.append({
                "Device": device,
                "Sample Rate": target_sr,
                "Duration": round(len(processed)/target_sr, 2),
                "RMS": round(float(np.mean(
                    librosa.feature.rms(y=processed)
                )), 5)
            })

        st.subheader("Simulated Device Comparison")
        st.dataframe(pd.DataFrame(results))

        st.info(
            "Device comparison is simulated using audio resampling."
        )

elif page == "Project Results":
    st.header("Project Results")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Audio Files", "4,083")
    col2.metric("Quality Dataset Samples", "16,332")
    col3.metric("Quality Model Accuracy", "95.65%")

    st.subheader("Project Modules")
    st.write("1. Heart and Lung Audio Classification")
    st.write("2. Audio Quality Assessment")
    st.write("3. Cross-Device Benchmarking")
    st.write("4. Adaptive Audio Quality Processing")

st.warning(
    "Research prototype only. Not intended for medical diagnosis."
)
