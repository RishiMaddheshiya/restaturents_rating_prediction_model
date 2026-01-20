import streamlit as st
import numpy as np
import joblib
import time

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Restaurant Rating Prediction",
    page_icon="🍽️",
    layout="centered"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #1c1c1c, #2b2b2b);
}

.fade-in {
    animation: fadeIn 1.5s ease-in;
}

@keyframes fadeIn {
    from {
        opacity: 0;
        transform: translateY(20px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

.stButton>button {
    background-color: #ff4b4b;
    color: white;
    border-radius: 12px;
    height: 3em;
    width: 100%;
    font-size: 18px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODELS ----------------
scaler = joblib.load("scaler.pkl")
model = joblib.load("mlmodel.pkl")

# ---------------- TYPING TITLE ----------------
title_text = "🍽️ Restaurant Rating Prediction App"
title_placeholder = st.empty()

for i in range(len(title_text) + 1):
    title_placeholder.markdown(
        f"<h1 class='fade-in'>{title_text[:i]}</h1>",
        unsafe_allow_html=True
    )
    time.sleep(0.04)

# ---------------- FADE-IN CAPTION ----------------
st.markdown(
    "<p class='fade-in'>Predict restaurant review class using Machine Learning</p>",
    unsafe_allow_html=True
)

st.divider()

# ---------------- INPUT SECTION ----------------
st.markdown("<div class='fade-in'>", unsafe_allow_html=True)

averagecost = st.number_input(
    "💰 Estimated average cost for two",
    min_value=50,
    max_value=999999,
    value=1000,
    step=200
)

tablebooking = st.selectbox("🪑 Table booking available?", ["Yes", "No"])
onlinedelivery = st.selectbox("🚚 Online delivery available?", ["Yes", "No"])
pricerange = st.selectbox("💵 Price range (1 = Cheapest, 4 = Most Expensive)", [1, 2, 3, 4])

st.markdown("</div>", unsafe_allow_html=True)

st.divider()

predictbutton = st.button("🔮 Predict the Review")

# ---------------- PREDICTION ----------------
if predictbutton:

    st.markdown("<div class='fade-in'>", unsafe_allow_html=True)
    st.write("⏳ Predicting rating...")

    bookingstatus = 1 if tablebooking == "Yes" else 0
    deliverystatus = 1 if onlinedelivery == "Yes" else 0

    values = [[averagecost, bookingstatus, deliverystatus, pricerange]]
    X = scaler.transform(np.array(values))

    prediction = model.predict(X)

    st.markdown(
        f"""
        <h3 class='fade-in'>
            ⭐ Predicted Review Class: {prediction[0]}
        </h3>
        """,
        unsafe_allow_html=True
    )

    st.markdown("</div>", unsafe_allow_html=True)
