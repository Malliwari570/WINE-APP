import streamlit as st
import pickle
import numpy as np
import base64

# ---------- BACKGROUND IMAGE ----------
def set_bg(image_file):
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()

    st.markdown(
        f"""
        <style>
        header {{
            visibility: hidden;
            height: 0px;
        }}

        .block-container {{
            padding-top: 0rem !important;
        }}

        .stApp {{
            background-image: url("data:image/png;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
        }}

        /* BIG TEXT */
        .big-text {{
            font-size: 22px;
            font-weight: 600;
            color: white;
        }}

        /* WINE COLOR SLIDERS 🍷 */
        .stSlider > div > div > div > div {{
            background: linear-gradient(90deg, #6f1d1b, #a4133c);
            border-radius: 10px;
        }}

        .stSlider > div > div > div > div > div {{
            background-color: #6f1d1b;
        }}

        /* RED BUTTON */
        div.stButton > button {{
            background-color: #a4133c;
            color: white;
            font-size: 18px;
            font-weight: bold;
            border-radius: 12px;
            padding: 10px 30px;
        }}

        div.stButton > button:hover {{
            background-color: #6f1d1b;
            color: white;
        }}

        /* RESULT TEXT */
        .result {{
            font-size: 26px;
            font-weight: bold;
            color: black;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

set_bg("wine_bg.png")

# ---------- LOAD MODEL ----------
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

try:
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
except:
    scaler = None

# ---------- UI ----------
st.title("🍷 Wine Quality Prediction")

st.markdown(
    "<p class='big-text'>Enter the wine chemical properties to predict quality</p>",
    unsafe_allow_html=True
)

# ---------- SLIDERS (NO NUMBER INPUTS) ----------
fixed_acidity = st.slider("Fixed Acidity", 4.0, 15.0, 7.4)
volatile_acidity = st.slider("Volatile Acidity", 0.1, 1.5, 0.7)
citric_acid = st.slider("Citric Acid", 0.0, 1.0, 0.3)
residual_sugar = st.slider("Residual Sugar", 0.9, 15.0, 1.9)
chlorides = st.slider("Chlorides", 0.01, 0.2, 0.07)
free_sulfur = st.slider("Free Sulfur Dioxide", 1, 72, 15)
total_sulfur = st.slider("Total Sulfur Dioxide", 6, 289, 46)
density = st.slider("Density", 0.990, 1.005, 0.997)
ph = st.slider("pH", 2.5, 4.5, 3.3)
sulphates = st.slider("Sulphates", 0.3, 2.0, 0.6)
alcohol = st.slider("Alcohol", 8.0, 15.0, 10.0)

# ---------- PREDICTION ----------
if st.button("Predict"):
    input_data = np.array([[fixed_acidity, volatile_acidity, citric_acid,
                             residual_sugar, chlorides, free_sulfur,
                             total_sulfur, density, ph, sulphates, alcohol]])

    if scaler is not None:
        input_data = scaler.transform(input_data)

    prediction = model.predict(input_data)

    st.markdown(
        f"<div class='result'>Predicted Wine Quality: {prediction[0]}</div>",
        unsafe_allow_html=True
    )
