import os 
import tarfile
import urllib.request
import pandas as pd

DOWNLOAD_ROOT = "https://raw.githubusercontent.com/ageron/handson-ml2/master/"
HOUSING_PATH = os.path.join("dataset", "housing") 
HOUSING_URL = DOWNLOAD_ROOT + "datasets/housing/housing.tgz"

def fetch_housing_data(housing_url=HOUSING_URL, housing_path=HOUSING_PATH):
    if not os.path.isdir(housing_path):
        os.makedirs(housing_path, exist_ok=True) 
        print(f"Direktori '{housing_path}' berhasil dibuat.")

    tgz_path = os.path.join(housing_path, "housing.tgz")
    
    # Cek apakah file sudah diunduh
    if not os.path.exists(tgz_path):
        print(f"Mengunduh data dari: {housing_url} ke {tgz_path}...")
        urllib.request.urlretrieve(housing_url, tgz_path)
    else:
        print(f"File {tgz_path} sudah ada, melanjutkan ekstraksi.")

    # Ekstraksi file
    housing_tgz = tarfile.open(tgz_path)
    housing_tgz.extractall(path=housing_path)
    housing_tgz.close()
    print("Ekstraksi data berhasil.")

def load_housing_data(housing_path=HOUSING_PATH):
    csv_path = os.path.join(housing_path, "housing.csv")
    print(f"Memuat data dari: {csv_path}")
    return pd.read_csv(csv_path)

# --- Eksekusi Kode ---
try:
    fetch_housing_data()
    housing = load_housing_data()
    print("\nDataFrame 'housing' berhasil dimuat. Lima baris pertama:")
    print(housing.head())
except Exception as e:
    print(f"\nTerjadi kesalahan saat menjalankan skrip: {e}")