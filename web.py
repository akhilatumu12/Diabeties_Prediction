import streamlit as st
import pickle
import numpy as np

# Load your trained model
try:
    model = pickle.load(open("diabetes_best_model.pkl", "rb"))
except FileNotFoundError:
    st.error("Model file 'diabetes_best_model.pkl' not found. Please make sure it's in the same folder as this script.")
    st.stop()

# Set page config
st.set_page_config(page_title="Diabetes Predictor", page_icon="🩺", layout="centered")

# Main Title
st.markdown("<h1 style='text-align: center; color: teal;'>🩺 Diabetes Prediction App</h1>", unsafe_allow_html=True)
st.markdown("This application predicts whether a person is diabetic based on health parameters provided.")

# Sidebar Inputs
st.sidebar.header("Enter Patient Details")

pregnancies = st.sidebar.number_input("Pregnancies", 0, 20, step=1)
glucose = st.sidebar.number_input("Glucose Level (mg/dL)", 0, 200, step=1)
bp = st.sidebar.number_input("Blood Pressure (mm Hg)", 0, 150, step=1)
skin_thickness = st.sidebar.number_input("Skin Thickness (mm)", 0, 100, step=1)
insulin = st.sidebar.number_input("Insulin (μU/mL)", 0, 900, step=1)
bmi = st.sidebar.number_input("BMI", 0.0, 70.0, format="%.1f", help="Body Mass Index")
dpf = st.sidebar.number_input("Diabetes Pedigree Function", 0.0, 3.0, format="%.3f", help="Likelihood of diabetes based on family history")
age = st.sidebar.number_input("Age", 10, 100, step=1)

# Prediction Button
if st.sidebar.button("🔍 Predict"):
    input_data = np.array([[pregnancies, glucose, bp, skin_thickness, insulin, bmi, dpf, age]])

    try:
        prediction = model.predict(input_data)[0]
        proba = model.predict_proba(input_data)[0] if hasattr(model, "predict_proba") else [0.0, 0.0]
        result = "🩸 Diabetic" if prediction == 1 else "✅ Not Diabetic"

        st.success(f"### Prediction: {result}")
        st.write(f"**Model Confidence:** {proba[prediction]*100:.2f}%")

        # Detailed advice
        if prediction == 1:
            st.warning("⚠️ Based on your input, there's a high chance you may have diabetes.")
            st.markdown("""
            **Health Guidelines:**
            - 🍽️ Follow a balanced, low-sugar, high-fiber diet.
            - 🚶 Engage in regular physical activity (e.g., 30 mins walking).
            - 🩺 Schedule a full medical checkup with a doctor.
            - 💧 Stay hydrated and maintain a healthy weight.
            - 🚭 Avoid smoking and limit alcohol consumption.
            """)
        else:
            st.success("🎉 You are likely **not diabetic** based on the input provided.")
            st.markdown("""
            **Healthy Lifestyle Tips:**
            - 🥗 Continue a balanced diet to maintain good health.
            - 🏃‍♀️ Exercise regularly to prevent lifestyle diseases.
            - 👨‍⚕️ Have periodic health screenings, especially if you have family history.
            - 💡 Maintain mental well-being and good sleep hygiene.
            """)

        # Footer note
        st.markdown("""
        <hr>
        <p style='text-align: center; font-size: 13px; color: gray;'>
        This prediction does not replace professional medical advice. 
        Please consult a healthcare provider for an accurate diagnosis.
            HAVE A NICE DAY.
        </p>
        """, unsafe_allow_html=True)

    except Exception as e:
        st.error(f"Prediction failed: {e}")
