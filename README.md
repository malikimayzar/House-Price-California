🏡 Proyek Prediksi Harga Rumah California
✨ Ringkasan Proyek
Proyek ini adalah implementasi end-to-end dari alur kerja Machine Learning Regresi, mulai dari eksplorasi data, feature engineering, pelatihan model, hingga deployment interaktif.

Tujuan utamanya adalah membangun model untuk memprediksi harga median rumah (median house value) di berbagai distrik di California, menggunakan dataset California Housing yang klasik. Proyek ini sangat berfokus pada praktik Data Science profesional dan reproduktifitas menggunakan struktur standar Cookiecutter.

🎯 Hasil dan Performa Model Terbaik
Model terbaik dipilih melalui cross-validation dan dievaluasi menggunakan Root Mean Squared Error (RMSE).
Metrik,Model Terbaik: Random Forest Regressor
RMSE (Final),"$49,043.19"
Model Stability,Sangat Stabil

Interpretasi: Model dapat memprediksi harga rumah dengan kesalahan rata-rata sekitar $49,043. Kestabilan tinggi (RMSE Cross-Validation hampir sama dengan RMSE Testing) menunjukkan bahwa model tidak overfitting dan bekerja baik pada data baru.

💻 Deployment: Aplikasi Streamlit
Model yang sudah dilatih di-deploy sebagai aplikasi web interaktif menggunakan Streamlit.

Aplikasi memungkinkan pengguna untuk:

Dashboard Interaktif: Melihat visualisasi data, termasuk peta interaktif persebaran harga rumah di California.

Prediksi Real-time: Memasukkan parameter distrik rumah (jumlah kamar, populasi, pendapatan, dll.) dan mendapatkan hasil prediksi harga secara instan.

⚙️ Struktur Proyek (Cookiecutter Data Science Standard)
Struktur folder ini memastikan modularitas dan kemudahan untuk dipertahankan.
house-price-prediction/
├── app/                      # Aplikasi Web Streamlit untuk Deployment
│   ├── Home.py               # Halaman Utama & Ringkasan Proyek
│   └── pages/
│       ├── Dashboard.py      # Visualisasi Data Interaktif (Peta Harga)
│       └── Model_Training.py # Form Input & Prediksi Harga Real-time
├── data/                     # Data Proyek
│   └── raw/                  # Data Mentah (housing.csv)
├── models/                   # Artefak Model yang Sudah Dilatih
│   ├── full_pipeline.joblib  # Pipeline Preprocessing (Scaler, Imputer, Encoder)
│   └── random_forest_model.joblib # Model Random Forest Regressor
├── src/                      # Kode Sumber Modular untuk DS Pipeline
│   ├── data/                 # Skrip pembersihan dan persiapan data
│   └── models/               # Skrip pelatihan dan evaluasi model (train_test.py)
├── .gitignore                # File yang harus diabaikan oleh Git
├── README.md                 # Dokumen ini
└── requirements.txt          # Daftar semua Library dan Dependensi

🚀 Cara Menjalankan Proyek
Ikuti langkah-langkah di bawah untuk mengaktifkan dan menjalankan aplikasi Streamlit secara lokal.

1. Prasyarat
Python: Disarankan versi 3.8+

Data: Pastikan file housing.csv berada di data/raw/

2. Instalasi dan Aktivasi Lingkungan Virtual
Disarankan untuk menggunakan lingkungan virtual (venv) untuk mengisolasi dependensi.
# Membuat environment bernama 'maliki' (opsional, bisa diganti)
python -m venv maliki

# Mengaktifkan environment:
# Windows (Command Prompt/PowerShell):
.\maliki\Scripts\activate
# Linux/macOS (Git Bash):
source maliki/bin/activate

3. Instalasi Dependensi
Setelah lingkungan virtual aktif, instal semua library yang dibutuhkan:

pip install -r requirements.txt

4. Pelatihan Model (Opsional)
Jika Anda ingin mereplikasi alur pelatihan (membuat ulang file .joblib di folder models/), jalankan skrip berikut:
python -m src.data.train_test

Catatan: Langkah ini akan memuat data, melakukan preprocessing, melatih model, dan menyimpan artefak model yang siap digunakan oleh aplikasi Streamlit.

5. Menjalankan Aplikasi Streamlit
Jalankan aplikasi web dari root folder proyek:
streamlit run app/Home.py

Aplikasi akan terbuka otomatis di browser Anda pada alamat: http://localhost:8501

Nama,Peran
[malikimayzar],Inisiator Proyek & Data Scientist Utama