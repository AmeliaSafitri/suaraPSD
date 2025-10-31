# ==========================================
# train_model.py
# ==========================================
# Melatih model klasifikasi suara buka/tutup
# berdasarkan fitur statistik audio (mean, std, dll)
# ==========================================

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

print("🚀 Mulai proses training model...")

# 1️⃣ Baca dataset
df = pd.read_csv("data/bukatutup.csv")
print(f"✅ Dataset terbaca dengan {df.shape[0]} baris dan kolom: {list(df.columns)}")

# 2️⃣ Deteksi kolom label
label_col = None
for col in ["label", "class", "kategori", "target"]:
    if col in df.columns:
        label_col = col
        break
if label_col is None:
    raise ValueError("❌ Kolom label tidak ditemukan! Harus ada kolom 'class' atau 'label'.")

print(f"🧩 Kolom label terdeteksi: '{label_col}'")

# 3️⃣ Hapus kolom non-numerik
if "file_name" in df.columns:
    df = df.drop(columns=["file_name"])
    print("🧹 Kolom 'file_name' dihapus karena non-numerik.")

# 4️⃣ Pisahkan fitur dan label
X = df.drop(columns=[label_col])
y = df[label_col]

# 5️⃣ Encoding label
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
print(f"🔢 Label unik: {list(encoder.classes_)}")

# 6️⃣ Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# 7️⃣ Training model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# 8️⃣ Evaluasi
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"✅ Akurasi Model: {acc:.4f}")
print("\n📊 Laporan Klasifikasi:\n", classification_report(y_test, y_pred, target_names=encoder.classes_))

# 9️⃣ Simpan model & encoder
joblib.dump(model, "model_bukatutup.pkl")
joblib.dump(encoder, "label_encoder.pkl")
print("💾 Model dan encoder berhasil disimpan!")

print("🎉 Training selesai!")
