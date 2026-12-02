import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

st.set_page_config(
    page_title="Data Analytics",
    page_icon="📊",
    layout="wide"
)


BASE_DIR = Path(__file__).resolve().parent.parent # like cd ..
SENSORS = ["temperature", "pressure", "vibration", "humidity"]


@st.cache_data
def load_data():
    data = pd.read_csv(BASE_DIR / "equipment_anomaly_data.csv")
    return data[data["vibration"] > 0].copy() # no negative values


df_clean = load_data()

st.title("Data Analytics")
st.write("Explore sensor readings and equipment conditions.")

st.divider()
col1, col2 = st.columns(2)

# Graph 1: Normal vs Faulty Records
with col1:
    fig, ax = plt.subplots(figsize=(5, 3))

    sns.countplot(
        data=df_clean,
        x="faulty",
        palette=["green", "red"],
        ax=ax
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Normal", "Faulty"])
    ax.set_xlabel("Equipment Condition")
    ax.set_ylabel("Number of Records")
    ax.set_title("Normal vs Faulty Records")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# Graph 2: Temperature Distribution
with col2:
    fig, ax = plt.subplots(figsize=(5, 3))

    sns.histplot(
        data=df_clean,
        x="temperature",
        bins=30,
        kde=True,
        ax=ax
    )

    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Number of Readings")
    ax.set_title("Temperature Distribution")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# Second row
col3, col4 = st.columns(2)

# Graph 3: Sensor Outlier Distribution
with col3:
    fig, ax = plt.subplots(figsize=(5, 3))

    sns.boxplot(data=df_clean[SENSORS], ax=ax)

    ax.set_title("Sensor Outlier Distribution")
    ax.set_xlabel("Sensor")
    ax.set_ylabel("Reading")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# Graph 4: Sensor Correlation Heatmap
with col4:
    fig, ax = plt.subplots(figsize=(5, 3))

    sns.heatmap(
        df_clean[SENSORS].corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax,
        annot_kws={"size": 8}
    )

    ax.set_title("Sensor Correlation")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# Third row
col5, col6 = st.columns(2)

# Graph 5: Distribution of All Sensor Readings
with col5:
    fig, axes = plt.subplots(2, 2, figsize=(7, 5))

    for column, ax in zip(SENSORS, axes.flatten()):
        ax.hist(df_clean[column], bins=20)
        ax.set_title(column.capitalize())
        ax.set_ylabel("Frequency")

    fig.suptitle("Distribution of Sensor Readings")
    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

st.caption(
    "Most of the outliers seen in the box plots belong to faulty records, "
    "so they are kept in the data - they are the anomalies the model must detect."
)

# Graph 6: Temperature vs Vibration
with col6:
    fig, ax = plt.subplots(figsize=(5, 3))

    sns.scatterplot(
        data=df_clean,
        x="temperature",
        y="vibration",
        hue="faulty",
        palette={0: "green", 1: "red"},
        ax=ax
    )

    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Vibration")
    ax.set_title("Temperature vs Vibration")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

