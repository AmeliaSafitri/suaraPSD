# Kode untuk membuat file model.pkl
import pandas as pd
from sklearn.linear_model import LogisticRegression
import joblib

# 1. Muat Data
try:
    df = pd.read_csv('bukatutup.csv')
except FileNotFoundError:
    print("Error: File 'bukatutup.csv' tidak ditemukan. Pastikan sudah ada di direktori yang sama.")
    exit()

# 2. Pisahkan Fitur (X) dan Target (y)
# Menghapus kolom 'file_name' dan 'class' dari fitur
X = df.drop(columns=['file_name', 'class'])
y = df['class']

# 3. Latih Model (menggunakan Logistic Regression sebagai contoh)
model = LogisticRegression(max_iter=1000, random_state=42)
print("Melatih model...")
model.fit(X, y)
print("Model selesai dilatih.")

# 4. Simpan Model
joblib.dump(model, 'model.pkl')
print("Model berhasil disimpan sebagai 'model.pkl'.")
