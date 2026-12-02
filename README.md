# Industrial Equipment Anomaly Monitoring

A machine learning project that identifies potentially faulty industrial equipment using sensor readings.

## Project Overview

The notebook explores equipment sensor data and compares three unsupervised anomaly-detection algorithms:

- Isolation Forest
- One-Class SVM
- Local Outlier Factor (LOF)

#Note: For StreamLit Preview Run Overview.py file.

## Dataset

CSV file used `equipment_anomaly_data.csv`.

The data includes sensor readings such as temperature, pressure, vibration and humidity, along with equipment and location information. The `location` column is excluded from model training, and the `equipment` column is label-encoded.

## Project Workflow

1. Load and explore the dataset.
2. Clean the data by filtering records with non-positive vibration values.
3. Prepare features and encode the equipment column.
4. Explore sensor distributions and relationships.
5. Split the data into training and testing sets.
6. Train and evaluate Isolation Forest, One-Class SVM and Local Outlier Factor.
7. Save the LOF model and preprocessing objects using Joblib.

## Files

- `analysis.ipynb` — data analysis, preprocessing, model training and evaluation.
- `requirements.txt` — Python dependencies.
- `anamoly_model.pkl` — saved LOF model and preprocessing objects.
