import streamlit as st
import requests

# =========================
# Streamlit App Settings
# =========================
st.set_page_config(page_title="Spam/Toxic Classifier", layout="centered")
st.title("Spam / Toxic Message Classifier 🚨")

# =========================
# User Input
# =========================
user_text = st.text_area("Enter message to classify:")

# =========================
# API Call
# =========================
API_URL = "http://127.0.0.1:5001/predict"  # your Flask API URL

if st.button("Classify Message"):
    if not user_text.strip():
        st.warning("Please enter some text to classify.")
    else:
        try:
            response = requests.post(API_URL, json={"text": user_text})
            result = response.json()

            if "error" in result:
                st.error(f"API Error: {result['error']}")
            else:
                label = result["label"]
                prob = result["probability"]
                st.success(f"Prediction: {label.upper()}")
                st.info(f"Spam Probability: {prob * 100:.2f}%")
        except requests.exceptions.RequestException as e:
            st.error(f"Failed to reach API: {e}")
