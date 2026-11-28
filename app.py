
import streamlit as st
import numpy as np
import pandas as pd
import pickle

# --------------------------------
# Load the trained model
# --------------------------------

with open("rock_mine_model.pkl", "rb") as file:
    model = pickle.load(file)

# --------------------------------
# Web App Configuration
# --------------------------------

st.set_page_config(
    page_title="Rock vs Mine Predictor",
    page_icon="🪨",
    layout="centered"
)

st.title("🪨 Rock vs Mine Prediction")
st.write(
    "Machine Learning Prediction using Logistic Regression"
)

st.markdown("---")

st.subheader("Enter Sonar Measurements")

st.info(
    "Enter exactly 60 numerical measurements, "
    "or upload a CSV file containing one row with 60 values."
)

# --------------------------------
# Input method
# --------------------------------

input_method = st.radio(
    "Choose input method:",
    ["Enter measurements", "Upload CSV"]
)

input_data = None

if input_method == "Enter measurements":

    measurements = st.text_area(
        "Enter 60 values separated by commas:",
        placeholder="0.0388, 0.0324, 0.0688, ..."
    )

    if st.button("Predict Result"):

        try:
            values = [
                float(x.strip())
                for x in measurements.split(",")
                if x.strip()
            ]

            if len(values) != 60:
                st.error(
                    f"Expected 60 values, but received {len(values)}."
                )

            else:
                input_data = np.array(values).reshape(1, -1)

        except ValueError:
            st.error("Please enter valid numerical values.")

else:

    uploaded_file = st.file_uploader(
        "Upload your sonar CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            data = pd.read_csv(uploaded_file, header=None)

            if data.shape != (1, 60):
                st.error(
                    "CSV must contain exactly one row "
                    "and 60 numerical columns."
                )
            else:
                input_data = data.to_numpy(dtype=float)

        except Exception as e:
            st.error(f"Unable to read CSV: {e}")

    if st.button("Predict Result") and input_data is None:
        st.warning("Please upload a valid CSV file.")

# --------------------------------
# Prediction
# --------------------------------

if input_data is not None:

    prediction = model.predict(input_data)

    st.markdown("---")
    st.subheader("Prediction Result")

    if prediction[0] == "R":

        st.success("🪨 ROCK DETECTED")

        st.write("The predicted object is a Rock.")

    else:

        st.error("💣 MINE DETECTED")

        st.write("The predicted object is a Mine.")

    # Display prediction probability
    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(input_data)[0]

        st.write("Prediction Confidence")

        for label, probability in zip(
            model.classes_, probabilities
        ):

            name = "Rock" if label == "R" else "Mine"

            st.write(
                f"{name}: {probability * 100:.2f}%"
            )

            st.progress(float(probability))

st.markdown("---")

st.caption(
    "Powered by Logistic Regression | Sonar Dataset"
)
