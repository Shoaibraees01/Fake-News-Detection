import streamlit as st
import joblib
import os

# Paths to models
MODEL_DIR = "models"
MODEL_FILE = os.path.join(MODEL_DIR, "lr_tfidf.pkl")
VECTORIZER_FILE = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")

# Load vectorizer and model
@st.cache_resource(show_spinner=True)
def load_model():
    vectorizer = joblib.load(VECTORIZER_FILE)
    model = joblib.load(MODEL_FILE)
    return vectorizer, model

vectorizer, model = load_model()

# Streamlit app
st.set_page_config(page_title="Fake News Detector", layout="centered")

# 🔴 Custom CSS → Red background
st.markdown(
    """
    <style>
    .stApp {
        background-color: #ff4d4d; /* Red */
    }
    .stTextArea textarea {
        background-color: #fff0f0;
        color: black;
    }
    .stButton button {
        background-color: #660000;
        color: white;
        border-radius: 8px;
        font-size: 16px;
        font-weight: bold;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("📰 Fake News Detection App")
st.write("Enter any news article text below and check if it is **Fake** or **Real**.")

# Input text
user_input = st.text_area("Paste news content here:", height=200)

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some news text for prediction.")
    else:
        # Transform input
        input_features = vectorizer.transform([user_input])
        
        # Predict
        prediction = model.predict(input_features)[0]
        prob = model.predict_proba(input_features)[0]
        
        if prediction == 0:
            st.error(f"🚨 Prediction: **Fake News** (Confidence: {prob[0]*100:.2f}%)")
        else:
            st.success(f"✅ Prediction: **Real News** (Confidence: {prob[1]*100:.2f}%)")
