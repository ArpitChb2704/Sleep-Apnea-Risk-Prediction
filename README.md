# Sleep-Apnea-Risk-Prediction

This project predicts the risk of Sleep Apnea using health and lifestyle data with the help of Machine Learning and Explainable AI (XAI) techniques. The application is built with Streamlit to provide an interactive interface for risk assessment and interpretation.

## 🚀 Features

### Input Form: 
Collects demographic and lifestyle details (Age, Gender, BMI, Smoking, Alcohol, Physical Activity, Sleep Duration, Snoring, etc.).

### ML Model Prediction: 
Classifies individuals into Low, Moderate, or High Risk of Sleep Apnea.

### Explainability with SHAP:
Provides model interpretability to understand which factors influenced the prediction.

### User-Friendly Streamlit App: 
Simple, interactive, and visually rich interface.

## 🛠️ Tech Stack

Python

Pandas, NumPy, Scikit-learn – Data processing & ML modeling

Random Forest  – Risk classification models

SHAP – Explainable AI (XAI)

Matplotlib, Seaborn, Plotly – Visualization

Streamlit – Web application framework

## ⚙️ Installation & Usage

### 1. Clone the repository
git clone https://github.com/ArpitChb2704/Sleep-Apnea-Risk-Prediction.git
cd Sleep-Apnea-Risk-Prediction

### 2. Install dependencies
pip install -r requirements.txt

### 3. Run the Streamlit app
streamlit run app.py

## 📊 Dataset

### Source: https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset/data

### Features: Age, Gender, BMI, Smoking, Alcohol, Physical Activity, Sleep Duration, Snoring, etc.

### Target: Risk classification (Low / Moderate / High Sleep Apnea Risk).

## 🔍 Explainability (XAI)

SHAP Summary Plots: Show the most influential features.

Feature Importance: Highlights lifestyle factors contributing to risk.

## 🌟 Future Improvements

Add larger and more diverse datasets.

Deploy app on Streamlit Cloud / Hugging Face Spaces.

Enhance interpretability with LIME and other XAI methods.

Provide lifestyle recommendations based on risk level.

## 📜 License

This project is licensed under the MIT License – feel free to use, modify, and distribute.
