
import streamlit as st
import pandas as pd
import pickle
import numpy as np
import sklearn

# Konfigurasi Tema Halaman
st.set_page_config(
    page_title="Telco Churn Predictor",
    page_icon="📊",
    layout="wide"
)

# Mengatur judul utama aplikasi
st.markdown("""
    <div style='text-align: center; padding: 15px;'>
        <h1 style='color: #1E88E5;'>📊 Aplikasi Analisis & Prediksi Customer Churn</h1>
        <p style='font-size: 16px; color: #555;'>Deteksi potensi kehilangan pelanggan secara instan menggunakan algoritma Machine Learning Ensemble</p>
    </div>
""", unsafe_allow_html=True)
st.markdown("--- ")

# Load Model dan Fitur Pengenal dengan Penanganan Error Versi
@st.cache_resource
def load_model_data():
    try:
        with open('model_churn.pkl', 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        st.error(f"❌ Gagal memuat model karena ketidakcocokan versi library (Version Mismatch).\nVersi scikit-learn di server Anda saat ini: {sklearn.__version__}")
        st.info("💡 Solusi: Pastikan file `requirements.txt` Anda mencantumkan `scikit-learn==1.6.1` dan deploy ulang aplikasi Anda di Streamlit Cloud.")
        st.stop()

data_deployment = load_model_data()
model = data_deployment['model']
model_features = data_deployment['features']

# Pembagian Grid Dashboard Aplikasi
col1, col2 = st.columns([1, 2])

with col1:
    st.markdown("### ⚙️ Formulir Data Pelanggan")

    # Masukan data Demografis & Layanan dasar
    gender = st.selectbox("Jenis Kelamin", ["Male", "Female"])
    senior_citizen = st.selectbox("Apakah Senior Citizen (Lansia)?", ["No", "Yes"])
    partner = st.selectbox("Memiliki Pasangan?", ["No", "Yes"])
    dependents = st.selectbox("Memiliki Tanggungan?", ["No", "Yes"])

    # Layanan Internet & Tambahan
    internet_service = st.selectbox("Jenis Layanan Internet", ["DSL", "Fiber optic", "No"])
    online_security = st.selectbox("Layanan Keamanan Online", ["No", "Yes", "No internet service"])
    online_backup = st.selectbox("Layanan Backup Online", ["No", "Yes", "No internet service"])
    device_protection = st.selectbox("Layanan Proteksi Perangkat", ["No", "Yes", "No internet service"])
    tech_support = st.selectbox("Layanan Tech Support", ["No", "Yes", "No internet service"])

    # Informasi Kontrak & Finansial
    contract = st.selectbox("Durasi Kontrak", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Menggunakan Tagihan Paperless?", ["No", "Yes"])
    payment_method = st.selectbox("Metode Pembayaran", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ])

    # Slider Keuangan
    tenure = st.slider("Tenure (Lama Berlangganan dalam Bulan)", 1, 72, 12)
    monthly_charges = st.number_input("Biaya Bulanan ($)", min_value=10.0, max_value=150.0, value=65.0, step=1.0)
    total_charges = st.number_input("Total Biaya Terbayar ($)", min_value=10.0, max_value=10000.0, value=float(tenure * monthly_charges))

with col2:
    st.markdown("### 🧠 Hasil Analisis Kecerdasan Buatan")
    st.write("Silakan isi formulir di samping kiri dan klik tombol di bawah untuk mendeteksi status loyalitas pelanggan.")

    if st.button("Analisis Potensi Churn", type="primary"):
        # Inisialisasi Dataframe input dengan kolom yang sesuai dengan model latih
        input_df = pd.DataFrame(columns=model_features)
        input_df.loc[0] = 0.0  # Set default value

        # 1. Memasukkan Nilai Numerik & Feature Engineering
        input_df['SeniorCitizen'] = 1.0 if senior_citizen == "Yes" else 0.0
        input_df['tenure'] = float(tenure)
        input_df['MonthlyCharges'] = float(monthly_charges)
        input_df['TotalCharges'] = float(total_charges)

        # Rasio rekayasa fitur
        input_df['ChargesRatio'] = float(monthly_charges) / (float(total_charges) + 1.0)
        input_df['TenureByCharges'] = float(tenure) * float(monthly_charges)

        # 2. Pemetaan One-Hot Encoding Manual untuk Kategori
        if gender == "Male":
            input_df['gender_Male'] = 1.0
        if partner == "Yes":
            input_df['Partner_Yes'] = 1.0
        if dependents == "Yes":
            input_df['Dependents_Yes'] = 1.0

        # Layanan Internet
        if internet_service == "Fiber optic":
            input_df['InternetService_Fiber optic'] = 1.0
        elif internet_service == "No":
            input_df['InternetService_No'] = 1.0

        # Layanan Keamanan & Backup
        if online_security == "Yes":
            input_df['OnlineSecurity_Yes'] = 1.0
        elif online_security == "No internet service":
            input_df['OnlineSecurity_No internet service'] = 1.0

        if online_backup == "Yes":
            input_df['OnlineBackup_Yes'] = 1.0
        elif online_backup == "No internet service":
            input_df['OnlineBackup_No internet service'] = 1.0

        if device_protection == "Yes":
            input_df['DeviceProtection_Yes'] = 1.0
        elif device_protection == "No internet service":
            input_df['DeviceProtection_No internet service'] = 1.0

        if tech_support == "Yes":
            input_df['TechSupport_Yes'] = 1.0
        elif tech_support == "No internet service":
            input_df['TechSupport_No internet service'] = 1.0

        # Kontrak & Metode Pembayaran
        if contract == "One year":
            input_df['Contract_One year'] = 1.0
        elif contract == "Two year":
            input_df['Contract_Two year'] = 1.0

        if paperless_billing == "Yes":
            input_df['PaperlessBilling_Yes'] = 1.0

        if payment_method == "Credit card (automatic)":
            input_df['PaymentMethod_Credit card (automatic)'] = 1.0
        elif payment_method == "Electronic check":
            input_df['PaymentMethod_Electronic check'] = 1.0
        elif payment_method == "Mailed check":
            input_df['PaymentMethod_Mailed check'] = 1.0

        # Jalankan Prediksi
        prediksi = model.predict(input_df)[0]
        probabilitas = model.predict_proba(input_df)[0][1] * 100

        st.write("---")

        # Penampilan Hasil secara Visual & Interaktif
        if prediksi == 1:
            st.error(f"🚨 RISIKO TINGGI: Pelanggan Diprediksi CHURN! (Probabilitas Churn: {probabilitas:.2f}%)")
            st.markdown("""
                **Rekomendasi Strategi Penyelamatan Pelanggan:**
                1. Berikan penawaran diskon khusus pada tagihan bulan berikutnya.
                2. Tawarkan migrasi kontrak dari *Month-to-month* menjadi kontrak tahunan dengan bonus gratis kuota.
                3. Prioritaskan layanan bantuan pelanggan (*Tech Support*) untuk menyelesaikan keluhan teknis mereka.
            """)
        else:
            st.success(f"✅ STATUS AMAN: Pelanggan Diprediksi TETAP LOYAL (Probabilitas Churn: {probabilitas:.2f}%)")
            st.markdown("""
                **Saran Tindakan Penjagaan:**
                1. Teruskan kualitas layanan internet yang stabil.
                2. Kirimkan program apresiasi loyalitas berkala tanpa mengganggu kenyamanan pelanggan.
            """)
