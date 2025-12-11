# =============================================================
# FILE: app/pages/Model_Training.py
# Tujuan: Menerima input dari user dan menampilkan prediksi harga.
# =============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# --- 1. Konfigurasi dan Muat Model/Pipeline ---

# Definisikan jalur ke model (sesuaikan jika berbeda)
MODEL_DIR = 'models'
PIPELINE_FILE = os.path.join(MODEL_DIR, 'full_pipeline.joblib')
MODEL_FILE = os.path.join(MODEL_DIR, 'random_forest_model.joblib')
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT_DIR, 'models')

# Pastikan file ada sebelum dimuat

try:
    full_pipeline = joblib.load(PIPELINE_FILE)
    model = joblib.load(MODEL_FILE)
    MODEL_LOADED = True
except FileNotFoundError:
    st.error("❌ Model atau Pipeline tidak ditemukan. Pastikan Anda sudah menjalankan train_model.py!")
    MODEL_LOADED = False
except Exception as e:
    st.error(f"❌ Terjadi kesalahan saat memuat model: {e}")
    MODEL_LOADED = False

# Daftar kategori yang digunakan di One-Hot Encoder
OCEAN_PROXIMITY_OPTIONS = ['<1H OCEAN', 'INLAND', 'NEAR BAY', 'NEAR OCEAN', 'ISLAND']


# --- 2. Desain Aplikasi Streamlit ---

def main():
    st.title("🏠 Prediksi Harga Rumah California")
    st.markdown("Masukkan karakteristik distrik perumahan untuk mendapatkan perkiraan nilai median rumah.")

    if not MODEL_LOADED:
        return

    # Buat Form Input dalam dua kolom
    col1, col2 = st.columns(2)

    with col1:
        # Input Fitur Utama (Numerik)
        median_income = st.slider("Median Income (per $10,000)", min_value=0.5, max_value=15.0, value=3.5, step=0.1)
        housing_median_age = st.slider("Median Usia Rumah (Tahun)", min_value=1, max_value=52, value=30, step=1)
        total_rooms = st.number_input("Total Jumlah Kamar", min_value=10, max_value=20000, value=2500, step=50)
        total_bedrooms = st.number_input("Total Jumlah Kamar Tidur", min_value=1, max_value=5000, value=500, step=10)
        
    with col2:
        # Input Fitur Lainnya
        population = st.number_input("Populasi Distrik", min_value=10, max_value=50000, value=1500, step=50)
        households = st.number_input("Total Rumah Tangga", min_value=1, max_value=10000, value=450, step=10)
        
        # Input Lokasi (Passthrough Features)
        longitude = st.number_input("Longitude", min_value=-125.0, max_value=-114.0, value=-120.0, step=0.01)
        latitude = st.number_input("Latitude", min_value=32.0, max_value=42.0, value=35.0, step=0.01)
        
        # Input Fitur Kategorikal
        ocean_proximity = st.selectbox("Kedekatan dengan Laut", options=OCEAN_PROXIMITY_OPTIONS)

    # Tombol Prediksi
    if st.button("Hitung Prediksi Harga"):
        # --- 3. Siapkan Data Input untuk Pipeline ---
        
        # Buat DataFrame dari input pengguna (PENTING: Urutan kolom harus SAMA dengan X_train)
        input_data = pd.DataFrame({
            'housing_median_age': [housing_median_age],
            'total_rooms': [total_rooms],
            'total_bedrooms': [total_bedrooms],
            'population': [population],
            'households': [households],
            'median_income': [median_income],
            'longitude': [longitude],
            'latitude': [latitude],
            'ocean_proximity': [ocean_proximity]
        })
        
        # Pastikan tipe data benar (terutama untuk kolom yang diimputasi/diskala)
        # Gunakan kolom numerik yang digunakan di pipeline
        NUMERIC_COLS = ['housing_median_age', 'total_rooms', 'total_bedrooms', 
                        'population', 'households', 'median_income', 
                        'longitude', 'latitude']
        
        for col in NUMERIC_COLS:
            input_data[col] = pd.to_numeric(input_data[col])
            
        # --- 4. Transformasi dan Prediksi ---
        try:
            # Terapkan Pipeline (Transformasi: Imputasi, Scaling, Encoding)
            # Karena model.joblib berisi hanya classifier, kita transform dulu
            # Catatan: Kita memanggil .transform(), bukan .fit_transform()
            X_input_prepared = full_pipeline.transform(input_data)
            
            # Lakukan Prediksi
            prediction = model.predict(X_input_prepared)
            
            # Tampilkan Hasil
            st.markdown("---")
            st.subheader("🎉 Hasil Prediksi")
            st.success(f"Harga Median Rumah yang Diprediksi:")
            st.metric(label="Nilai (USD)", value=f"${int(prediction[0]):,}")
            
            st.markdown("""
                <small>Angka ini adalah perkiraan nilai median rumah untuk distrik yang dimasukkan.</small>
            """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"❌ Gagal melakukan prediksi. Cek kembali input atau konfigurasi model: {e}")

if __name__ == '__main__':
    main()