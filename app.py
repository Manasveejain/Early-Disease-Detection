import streamlit as st
import joblib
import pandas as pd

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Early Disease Detection")

age = st.number_input("Age", 1, 100)
weight = st.number_input("Weight")
height = st.number_input("Height")
ap_hi = st.number_input("Systolic BP")
ap_lo = st.number_input("Diastolic BP")
cholesterol = st.selectbox("Cholesterol", [1,2,3])
glucose = st.selectbox("Glucose", [1,2,3])
smoke = st.selectbox("Smoke", [0,1])
alco = st.selectbox("Alcohol", [0,1])
active = st.selectbox("Active", [0,1])

if st.button("Predict"):

    data = pd.DataFrame({
        "age":[age],
        "weight":[weight],
        "height":[height],
        "ap_hi":[ap_hi],
        "ap_lo":[ap_lo],
        "cholesterol":[cholesterol],
        "gluc":[glucose],
        "smoke":[smoke],
        "alco":[alco],
        "active":[active]
    })
    scaled = scaler.transform(data)
    prediction = model.predict(data)

    if prediction[0]==1:
        st.error("Disease Detected")
    else:
        st.success("Healthy")