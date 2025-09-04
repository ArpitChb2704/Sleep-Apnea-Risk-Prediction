import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import seaborn as sns

# Load trained model
model = joblib.load("sleep_apnea_rf_model.pkl")

# Custom CSS for colored labels
st.markdown("""
    <style>
    .low-risk {color: green; font-weight: bold; font-size: 20px;}
    .moderate-risk {color: orange; font-weight: bold; font-size: 20px;}
    .high-risk {color: red; font-weight: bold; font-size: 20px;}
    </style>
""", unsafe_allow_html=True)

# App Title
st.title("😴 Sleep Apnea Risk Prediction")

st.markdown("## 🛌 Learn About Sleep Apnea")

with st.expander("What is Sleep Apnea?"):
    st.write("""
    Sleep apnea is a serious sleep disorder in which breathing repeatedly stops and starts during sleep.
    It can lead to poor sleep quality, daytime fatigue, and increase the risk of heart disease, 
    high blood pressure, diabetes, and other health issues.
    """)

with st.expander("Why Early Detection Matters"):
    st.write("""
    Detecting sleep apnea early allows for timely interventions, such as lifestyle changes, 
    use of CPAP devices, or medical treatment. Early detection improves sleep quality and 
    reduces the risk of long-term health complications.
    """)

with st.expander("Tips to Reduce Risk"):
    st.write("""
    - Maintain a healthy weight and exercise regularly.  
    - Avoid alcohol and smoking, especially before bedtime.  
    - Sleep on your side rather than your back.  
    - Keep a consistent sleep schedule.  
    - Consult a doctor if you experience loud snoring, pauses in breathing, or excessive daytime sleepiness.
    """)




st.write("Enter lifestyle and health details to predict your Sleep Apnea risk.")

# Input Form
with st.form("user_input_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", 18, 100, 30)
        gender = st.selectbox("Gender", ["Female", "Male"])
        bmi = st.number_input("BMI", 10.0, 50.0, 24.0)
        sleep_hours = st.slider("Sleep Duration (hours)", 3, 12, 7)
        occupation = st.selectbox(
            "Occupation",
            ["Accountant", "Doctor", "Engineer", "Lawyer", "Manager",
             "Nurse", "Sales Representative", "Salesperson", "Scientist",
             "Software Engineer", "Teacher"]
        )

    with col2:
        smoking = st.selectbox("Smoking", ["No", "Yes"])
        alcohol = st.selectbox("Alcohol Consumption", ["No", "Yes"])
        physical_activity = st.slider("Physical Activity (hours/week)", 0, 20, 5)
        snoring = st.selectbox("Snoring", ["No", "Yes"])
        blood_pressure = st.number_input("Blood Pressure (systolic mmHg)", 80, 200, 120)
        heart_rate = st.number_input("Heart Rate (bpm)", 40, 180, 70)
        stress = st.slider("Stress Level (1 = Low, 10 = High)", 1, 10, 5)

    submitted = st.form_submit_button("Predict")

# Prediction
if submitted:
    # ✅ Encoding mappings (consistent with LabelEncoder)
    gender_map = {"Female": 0, "Male": 1}
    smoking_map = {"No": 0, "Yes": 1}
    alcohol_map = {"No": 0, "Yes": 1}
    snoring_map = {"No": 0, "Yes": 1}
    occ_map = {
        "Accountant": 0,
        "Doctor": 1,
        "Engineer": 2,
        "Lawyer": 3,
        "Manager": 4,
        "Nurse": 5,
        "Sales Representative": 6,
        "Salesperson": 7,
        "Scientist": 8,
        "Software Engineer": 9,
        "Teacher": 10
    }

    # Apply encodings
    gender_val = gender_map[gender]
    smoking_val = smoking_map[smoking]
    alcohol_val = alcohol_map[alcohol]
    snoring_val = snoring_map[snoring]
    occ_val = occ_map[occupation]

    # Final input vector (12 features)
    input_data = np.array([[age, gender_val, bmi, sleep_hours,
                            smoking_val, alcohol_val, physical_activity, snoring_val,
                            occ_val, blood_pressure, heart_rate, stress]])

    # Model prediction
    prediction = model.predict(input_data)[0]
    prediction_proba = model.predict_proba(input_data)[0]

    # Risk classification
    if prediction_proba.max() < 0.4:
        st.markdown("<p class='low-risk'>🟢 Low Risk</p>", unsafe_allow_html=True)
    elif prediction_proba.max() < 0.8:
        st.markdown("<p class='moderate-risk'>🟠 Moderate Risk</p>", unsafe_allow_html=True)
    else:
        st.markdown("<p class='high-risk'>🔴 High Risk</p>", unsafe_allow_html=True)

    # Progress bar
    st.progress(int(prediction_proba.max() * 100))

    # Show probabilities
    classes = ['Low Risk', 'Moderate Risk', 'High Risk']
    df = pd.DataFrame({"Risk Level": classes, "Probability": prediction_proba})
    import plotly.express as px
    fig = px.bar(df, x='Probability', y='Risk Level', orientation='h',
                text=df['Probability'].apply(lambda x: f"{x*100:.1f}%"),
                range_x=[0, 1], color='Risk Level',
                color_discrete_map={'Low Risk':'green', 'Moderate Risk':'orange', 'High Risk':'red'})

    st.plotly_chart(fig)

    # Visualization
    st.subheader("📊 Sleep Hours vs Risk (Sample Data)")
    sample_df = pd.DataFrame({
        "Sleep Hours": np.random.randint(4, 10, 50),
        "Risk": np.random.choice(["Low", "Moderate", "High"], 50)
    })
    fig, ax = plt.subplots()
    sns.scatterplot(data=sample_df, x="Sleep Hours", y="Risk", hue="Risk", s=100, ax=ax)
    st.pyplot(fig)

    # SHAP Explanation
    from streamlit_shap import st_shap
    import shap
    # Ensure we have feature names
    feature_names = joblib.load("feature_names.pkl")

    # Convert user input into DataFrame with correct columns
    input_df = pd.DataFrame(input_data, columns=feature_names)

    # Make sure the column order matches training exactly
    input_df = input_df.reindex(columns=feature_names)

    # SHAP
    st.header("SHAP Feature Importance")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_df)
    pred_class = model.predict(input_df)[0]  

    class_mapping = {label: idx for idx, label in enumerate(model.classes_)}
    class_idx = class_mapping[pred_class]
    shap_row = shap_values[0, :, class_idx]


    st_shap(
    shap.force_plot(
        explainer.expected_value[class_idx],  # base value for that class
        shap_row,                             # SHAP values for predicted class
        input_df.iloc[0]                      # feature names & values
        )
    )

    # Optional: add SHAP bar summary plot
    import matplotlib.pyplot as plt

    shap_values_class = shap_values[:, :, class_idx]
    fig, ax = plt.subplots()
    shap.summary_plot(shap_values_class, input_df, plot_type="bar", show=False)
    st.pyplot(fig)
