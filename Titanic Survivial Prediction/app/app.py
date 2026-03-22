# app.py

import streamlit as st
import joblib
import numpy as np
import os

# Load model
model_path = os.path.join("models", "model.pkl")
model = joblib.load(model_path)

st.set_page_config(page_title="Titanic Survival Predictor")

st.title("🚢 Titanic Survival Prediction")
st.write("Enter passenger details to predict survival")

# User Inputs
pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.slider("Age", 1, 80, 25)
fare = st.number_input("Fare", 0.0, 500.0, 50.0)

sibsp = st.number_input("Siblings/Spouse", 0, 5, 0)
parch = st.number_input("Parents/Children", 0, 5, 0)

embarked = st.selectbox("Embarked", ["S", "C", "Q"])

# Convert inputs (same as training)
sex = 1 if sex == "female" else 0
family_size = sibsp + parch

embarked_Q = 1 if embarked == "Q" else 0
embarked_S = 1 if embarked == "S" else 0

input_data = np.array([[pclass, sex, age, fare, family_size, embarked_Q, embarked_S]])

# Predict button
if st.button("Predict"):
    result = model.predict(input_data)[0]

    if result == 1:
        st.success("🎉 Passenger Survived")
    else:
        st.error("❌ Passenger Did Not Survive")