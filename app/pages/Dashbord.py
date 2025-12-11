import streamlit as st
import pandas as pd
import numpy as np
import os
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(ROOT_DIR, 'data', 'raw', 'housing.csv') 

try:
    df_raw = pd.read_csv(DATA_PATH)
    DATA_LOADED = True
except FileNotFoundError:
    st.error(f"❌ File data housing.csv tidak ditemukan di jalur: {DATA_PATH}")
    DATA_LOADED = False
except Exception as e:
    st.error(f"❌ Gagal memuat data: {e}")
    DATA_LOADED = False


def prepare_data(df):
    df = df.rename(columns={'longitude': 'lon', 'latitude': 'lat'})
    df['size'] = df['population'] / 100 
    
    min_val = df['median_house_value'].min()
    max_val = df['median_house_value'].max()
    df['normalized_price'] = (df['median_house_value'] - min_val) / (max_val - min_val)
    df['color_value'] = df['normalized_price'].apply(
        lambda x: [
            int(255 * x),       
            int(255 * (1 - x)), 
            0                  
        ]
    )

    return df


def main():
    st.title("📊 Dashboard Analisis Harga Rumah California")
    st.markdown("Visualisasi Data Eksplorasi (EDA) dari dataset perumahan.")

    if not DATA_LOADED:
        return

    df = prepare_data(df_raw.copy())

    st.header("1. Peta Interaktif Harga Rumah (Longitude & Latitude)")
    st.info("Ukuran lingkaran berdasarkan Populasi, dan warna berdasarkan Harga Median Rumah (Hijau = Murah, Merah = Mahal).")

    st.map(
        df,
        latitude='lat',
        longitude='lon',
        size='size',       
        color='color_value', 
        zoom=5
    )

    st.markdown("---")
    st.header("2. Statistik Deskriptif")
    st.dataframe(df_raw.describe().T.style.format(formatter='{:.2f}'), use_container_width=True)
    
    st.markdown("---")

if __name__ == '__main__':
    main()