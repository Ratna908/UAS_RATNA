import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("model_uas.pkl")

st.title("Prediksi Model UAS MPML")
st.write("Aplikasi ini menggunakan model machine learning yang sudah dilatih.")

# Form input sesuai fitur model
# Pastikan urutannya sama seperti saat training di notebook
# Misal: fitur = ['age', 'income', 'gender']
age = st.number_input("Age", min_value=0, max_value=120, step=1)
income = st.number_input("Income", min_value=0, step=100)
gender = st.selectbox("Gender", ["Male", "Female"])

# Ubah kategori ke bentuk numerik sesuai preprocessing
gender_encoded = 1 if gender == "Male" else 0

if st.button("Prediksi"):
    # Buat DataFrame sesuai urutan fitur
    data = pd.DataFrame([[age, income, gender_encoded]],
                        columns=['age', 'income', 'gender'])

    prediction = model.predict(data)
    st.success(f"Hasil Prediksi: {prediction[0]}")