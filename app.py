import streamlit as st
import pandas as pd
import numpy as np
import joblib
import librosa

# Load model & encoder
model = joblib.load("model_bukatutup.pkl")
encoder = joblib.load("label_encoder.pkl")

st.title("🎙️ Identifikasi Suara Buka/Tutup")
st.write("Aplikasi ini mendeteksi jenis suara berdasarkan fitur statistik audio.")

option = st.radio("Pilih input data:", ["Upload fitur (CSV)", "Upload audio (.wav)"])

if option == "Upload fitur (CSV)":
    uploaded_file = st.file_uploader("Unggah file CSV berisi fitur statistik", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        if "file_name" in df.columns:
            df = df.drop(columns=["file_name"])
        if "class" in df.columns:
            df = df.drop(columns=["class"])
        pred = model.predict(df)
        label_pred = encoder.inverse_transform(pred)
        st.success("✅ Prediksi berhasil!")
        st.write(pd.DataFrame({"Prediksi": label_pred}))

elif option == "Upload audio (.wav)":
    audio_file = st.file_uploader("Unggah file suara (format .wav)", type=["wav"])
    if audio_file is not None:
        st.audio(audio_file, format='audio/wav')
        y, sr = librosa.load(audio_file, sr=None)

        zcr = librosa.feature.zero_crossing_rate(y)[0]
        rmse = librosa.feature.rms(y=y)[0]
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

        features = {
            "zcr_mean": np.mean(zcr),
            "zcr_std": np.std(zcr),
            "rmse_mean": np.mean(rmse),
            "rmse_std": np.std(rmse),
            "centroid_mean": np.mean(centroid),
            "centroid_std": np.std(centroid),
            "bandwidth_mean": np.mean(bandwidth),
            "bandwidth_std": np.std(bandwidth),
            "rolloff_mean": np.mean(rolloff),
            "rolloff_std": np.std(rolloff),
        }
        for i in range(13):
            features[f"mfcc{i+1}_mean"] = np.mean(mfcc[i])
            features[f"mfcc{i+1}_std"] = np.std(mfcc[i])

        df_feat = pd.DataFrame([features])
        pred = model.predict(df_feat)
        label_pred = encoder.inverse_transform(pred)[0]
        st.success(f"🔊 Hasil Prediksi: **{label_pred.upper()}**")
