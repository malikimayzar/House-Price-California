import streamlit as st
import os

def main():
    st.set_page_config(
        page_title="Proyek Prediksi Harga Rumah ML",
        layout="wide"
    )

    st.title("🏡 Proyek Machine Learning: Prediksi Harga Rumah California")
    st.markdown("---")
    
    st.header("Metodologi dan Hasil Proyek")
    st.markdown("""
    Proyek ini bertujuan memprediksi harga median rumah di distrik California menggunakan berbagai fitur geografis dan sosioekonomi.
    
    Kami menggunakan pendekatan Machine Learning profesional yang terstruktur (Cookiecutter Data Science). 
    """)

    st.subheader("1. Pembersihan dan Persiapan Data")
    st.info("Data melalui pipeline preprocessing (Imputasi, Standard Scaling, dan One-Hot Encoding) untuk kesiapan model.")
    
    st.subheader("2. Performa Model")
    st.markdown(f"""
    Kami melatih model *Random Forest Regressor* yang menunjukkan performa yang stabil dan akurat:
    * *Root Mean Squared Error (RMSE) Final: **$49,043.19* """)
    st.caption("Ini berarti model kami memiliki kesalahan rata-rata sekitar $49,043 dalam memprediksi nilai rumah.")
    
    st.subheader("3. Navigasi Aplikasi")
    st.markdown("""
    Silakan gunakan menu di sisi kiri (sidebar) untuk:
    * *Dashboard*: Melihat sebaran geografis data dan korelasi harga/populasi.
    * *Model_Training*: Memasukkan parameter distrik dan mendapatkan prediksi harga secara instan.
    """)

if __name__ == '__main__':
    main()

st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        👨‍💻 Dibuat oleh <b>Paa Meyy</b><br><br>
        <a href="https://github.com/malikimayzar" target="_blank" style="margin-right: 15px;">
            <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/github/github-original.svg" 
            width="40" height="40">
        </a>
        <a href="https://instagram.com/malikimayzar" target="_blank">
            <img src="https://upload.wikimedia.org/wikipedia/commons/a/a5/Instagram_icon.png" 
            width="40" height="40">
        </a>
    </div>
    """,
    unsafe_allow_html=True
)