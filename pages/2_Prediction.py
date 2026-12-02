import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Anomaly Prediction",
    page_icon="🔍",
    layout="wide"
)


BASE_DIR = Path(__file__).resolve().parent.parent #cd .. going to above directory


@st.cache_data
def load_data():
    return pd.read_csv(BASE_DIR / "equipment_anomaly_data.csv")


@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "anamoly_model.pkl")


df = load_data()

# Load trained model and preprocessing objects
model_load = load_model()

model = model_load["model"]
scaler = model_load["scaler"]
encoder = model_load["encoder"]
feature = model_load["feature"]


st.title("Equipment Anomaly Prediction")
st.write(
    "Enter the sensor readings below to check whether the equipment "
    "shows signs of a potential fault."
)

st.divider()


total_records = len(df)
faulty_records = int(df["faulty"].sum())
normal_records = total_records - faulty_records

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", total_records)
col2.metric("Normal Records", normal_records)
col3.metric("Faulty Records", faulty_records)

st.divider()

# Anomaly detection
st.subheader("Equipment Anomaly Detection")

col1, col2 = st.columns(2)

with col1:
    temperature = st.number_input("Temperature (°C)", value=70.0)
    pressure = st.number_input("Pressure (bar)", value=35.0)

with col2:
    vibration = st.number_input(
        "Vibration", value=1.5, min_value=0.01
    )
    humidity = st.number_input("Humidity (%)", value=50.0)

equipment = st.selectbox(
    "Equipment Type",
    ["Turbine", "Compressor", "Pump"]
)

if st.button("Detect Anomaly"):

    input_data = pd.DataFrame([{
        "temperature": temperature,
        "pressure": pressure,
        "vibration": vibration,
        "humidity": humidity,
        "equipment": equipment
    }])

    input_data["equipment"] = encoder.transform(input_data["equipment"])

    # Keep the same column order used during training
    input_data = input_data.reindex(columns=feature)

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]

    if prediction == -1:
        st.error("Potential Equipment Anomaly Detected!")
    else:
        st.success("Equipment Operating Normally")

    score = model.decision_function(input_scaled)[0]
    st.caption(f"Anomaly score: {score:.3f} (lower = more abnormal)")
