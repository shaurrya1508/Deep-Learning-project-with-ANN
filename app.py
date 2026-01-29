import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
import pickle
import pandas as pd
import numpy as np

# ===============================
# Load model and preprocessors
# ===============================

model = load_model('churn_model.h5')

with open('labelencodergender.pkl', 'rb') as f:
    label_encoder_gender = pickle.load(f)

with open('onehotencoder_geography.pkl', 'rb') as f:
    onehotencoder_geo = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

st.title("Customer Churn Prediction (ANN)")

# ===============================
# User Inputs
# ===============================

credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=600)
geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
gender = st.selectbox("Gender", ["Male", "Female"])
age = st.number_input("Age", min_value=18, max_value=100, value=40)
tenure = st.number_input("Tenure", min_value=0, max_value=10, value=3)
balance = st.number_input("Balance", value=60000.0)
num_products = st.number_input("Number of Products", min_value=1, max_value=4, value=2)
has_card = st.selectbox("Has Credit Card", [0, 1])
is_active = st.selectbox("Is Active Member", [0, 1])
salary = st.number_input("Estimated Salary", value=50000.0)

# ===============================
# Predict Button
# ===============================

if st.button("Predict Churn"):

    input_df = pd.DataFrame([{
        'CreditScore': credit_score,
        'Geography': geography,
        'Gender': gender,
        'Age': age,
        'Tenure': tenure,
        'Balance': balance,
        'NumOfProducts': num_products,
        'HasCrCard': has_card,
        'IsActiveMember': is_active,
        'EstimatedSalary': salary
    }])

    # Encode Gender
    input_df['Gender'] = label_encoder_gender.transform(input_df['Gender'])

    # One-hot encode Geography
    geo_encoded = onehotencoder_geo.transform(input_df[['Geography']])
    geo_encoded_df = pd.DataFrame(
        geo_encoded.toarray(),
        columns=onehotencoder_geo.get_feature_names_out(['Geography'])
    )

    input_df = pd.concat(
        [input_df.drop('Geography', axis=1), geo_encoded_df],
        axis=1
    )

    # Scale
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled)
    churn_probability = prediction[0][0]

    if churn_probability > 0.5:
        st.error(f"🚨 Customer is likely to churn (Probability: {churn_probability:.2f})")
    else:
        st.success(f"✅ Customer is not likely to churn (Probability: {churn_probability:.2f})")
