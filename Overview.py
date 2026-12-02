import streamlit as st

st.set_page_config(
    page_title="Project Overview",
    page_icon="🧰",
    layout="wide"
)

st.title("Industrial Equipment Anomaly Monitoring")

st.write(
    "This project focuses on identifying unusual patterns "
    "in industrial equipment using sensor readings."
)

st.divider()

st.subheader("About the Project")

st.write(
    "Temperature, pressure, vibration and humidity readings "
    "are used to monitor equipment behaviour and identify "
    "potential anomalies before they lead to equipment failure."
)

st.subheader("Project Objectives")

st.markdown("""
- Monitor important equipment sensor readings.
- Identify unusual patterns in sensor data.
- Detect potential equipment anomalies using machine learning.
- Display results through an interactive dashboard.
""")

st.subheader("Technology Used")

st.markdown("""
**Python** · **Pandas** · **Scikit-learn** · **Streamlit** · **Joblib**
""")

st.divider()

st.subheader("Model Performance")

st.caption("LOF performance on the test dataset")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", "98%")
col2.metric("Faulty Recall", "88%")
col3.metric("Faulty Precision", "92%")
col4.metric("Faulty F1-Score", "90%")

st.subheader("Anomaly Detection")

st.write(
    "The project uses Local Outlier Factor (LOF) to identify "
    "sensor readings that differ from normal operating patterns. "
    "The model is trained only on normal records, so any reading "
    "that looks very different from them is flagged as a potential fault."
)
