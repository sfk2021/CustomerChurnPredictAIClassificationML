import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="ChurnPredict AI",
    page_icon="📊",
    layout="wide"
)

# Load files
model = joblib.load("churn_model.pkl")
contract_encoder = joblib.load("contract_encoder.pkl")
internet_encoder = joblib.load("internet_encoder.pkl")

# Header
st.markdown("""
# 📊 ChurnPredict AI

### Customer Churn Prediction Using Machine Learning
""")

st.divider()

# About
st.markdown("""
## About the App

ChurnPredict AI helps businesses identify customers who may leave their service.

The model analyzes customer account information and predicts churn risk using Machine Learning.
""")

# How It Works
st.markdown("""
## ⚙️ How It Works

1. Enter customer information.
2. Click Predict Churn.
3. AI evaluates customer risk.
4. Receive churn prediction instantly.
""")

st.divider()

st.markdown("## 👤 Customer Information")

col1, col2 = st.columns(2)

with col1:

    tenure = st.slider(
        "Tenure (Months)",
        0,
        72,
        12
    )

    monthly = st.number_input(
        "Monthly Charges ($)",
        0.0,
        500.0,
        70.0
    )

    total = st.number_input(
        "Total Charges ($)",
        0.0,
        10000.0,
        1000.0
    )

with col2:

    contract = st.selectbox(
        "Contract Type",
        [
            "Month-to-month",
            "One year",
            "Two year"
        ]
    )

    internet = st.selectbox(
        "Internet Service",
        [
            "DSL",
            "Fiber optic",
            "No"
        ]
    )

if st.button("Predict Churn Risk"):

    contract_encoded = contract_encoder.transform(
        [contract]
    )[0]

    internet_encoded = internet_encoder.transform(
        [internet]
    )[0]

    data = pd.DataFrame({
        "tenure":[tenure],
        "MonthlyCharges":[monthly],
        "TotalCharges":[total],
        "Contract":[contract_encoded],
        "InternetService":[internet_encoded]
    })

    prediction = model.predict(data)[0]

    st.divider()

    st.markdown("## Prediction Result")

    if prediction == 1:

        st.error(
            "⚠️ High Churn Risk"
        )

    else:

        st.success(
            "✅ Customer Likely To Stay"
        )

st.divider()

st.markdown("""
## 🤖 AI Model Information

- Algorithm: Random Forest Classifier
- Problem Type: Classification
- Dataset: Telco Customer Churn
- Framework: Scikit-Learn
- Deployment: Streamlit
""")

st.divider()

st.markdown("""
<center>

Built with Python • Scikit-Learn • Streamlit

</center>
""",
unsafe_allow_html=True)