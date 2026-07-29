import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# Load artifacts
model = pickle.load(open('best_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
pca = pickle.load(open('pca.pkl', 'rb'))

st.set_page_config(page_title="Preeclampsia Screening", page_icon="🤰")
st.title("Preeclampsia Screening Tool")
st.markdown("""
This tool screens preeclampsia risk based on clinical markers.
**Disclaimer:** This is a screening assistant for educational purposes, not a definitive medical diagnosis.
""")

# Sidebar Inputs
with st.sidebar:
    st.header("Patient Clinical Data")
    age = st.number_input("Maternal Age", 15, 50, 28)
    bmi = st.number_input("BMI", 15.0, 50.0, 25.0)
    sbp = st.number_input("Systolic BP (mmHg)", 80, 200, 120)
    dbp = st.number_input("Diastolic BP (mmHg)", 50, 130, 80)

    st.subheader("History & Lifestyle")
    prev_pre = st.checkbox("Previous Preeclampsia")
    gest_diab = st.checkbox("Gestational Diabetes")
    chr_hyp = st.checkbox("Chronic Hypertension")
    fam_hist = st.checkbox("Family History")
    smoking = st.checkbox("Smoking")
    alcohol = st.checkbox("Alcohol")
    activity = st.checkbox("Regular Physical Activity")
    employment = st.checkbox("Employed")

    st.subheader("Laboratory Results")
    hemo = st.number_input("Hemoglobin (g/dL)", 8.0, 18.0, 12.0)
    platelet = st.number_input("Platelet Count (10^3/µL)", 100.0, 600.0, 250.0)
    creat = st.number_input("Creatinine (mg/dL)", 0.1, 2.0, 0.8)

# Prediction Logic
def predict():
    input_data = {
        'maternal_age': age, 'bmi': bmi, 'systolic_bp': sbp, 'diastolic_bp': dbp,
        'previous_preeclampsia': int(prev_pre), 'gestational_diabetes': int(gest_diab),
        'chronic_hypertension': int(chr_hyp), 'family_history': int(fam_hist),
        'smoking': int(smoking), 'alcohol': int(alcohol), 'physical_activity': int(activity),
        'dietary_quality': 2, 'education_level': 2, 'employment_status': int(employment),
        'number_of_prenatal_visits': 8, 'hemoglobin_level': hemo,
        'platelet_count': platelet, 'creatinine_level': creat,
        'placental_position_1': 0, 'placental_position_2': 0,
        'urine_protein_1': 0, 'urine_protein_2': 0
    }
    
    df_in = pd.DataFrame([input_data])
    cols = ['maternal_age', 'bmi', 'systolic_bp', 'diastolic_bp', 'dietary_quality', 'education_level', 'number_of_prenatal_visits', 'hemoglobin_level', 'platelet_count', 'creatinine_level']
    df_in[cols] = scaler.transform(df_in[cols])

    # Feature Engineering (must match training)
    df_in['MAP'] = (df_in['systolic_bp'] + 2 * df_in['diastolic_bp']) / 3
    df_in['bp_bmi_index'] = df_in['systolic_bp'] * df_in['bmi']
    df_in['risk_factor_count'] = df_in[['previous_preeclampsia', 'gestational_diabetes', 'chronic_hypertension', 'family_history', 'smoking', 'alcohol', 'physical_activity', 'employment_status']].sum(axis=1)
    df_in['age_bmi'] = df_in['maternal_age'] * df_in['bmi']

    # Dimensionality Reduction
    x_pca = pca.transform(df_in)
    # Get Probability
    prob = model.predict_proba(x_pca)[0][1]
    return prob

# UI Results
if st.button("Run Screening", type="primary"):
    risk_pct = predict()
    
    st.divider()
    st.subheader("Screening Analysis")
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.metric("Risk Probability", f"{risk_pct:.1%}")
    
    with col2:
        if risk_pct < 0.30:
            st.success("**Category: Low Risk**\nClinical profile is consistent with normal pregnancy.")
        elif risk_pct < 0.70:
            st.warning("**Category: Moderate Risk**\nPatient shows several clinical indicators. Increased monitoring is recommended.")
        else:
            st.error("**Category: High Risk**\nHigh correlation with historical preeclampsia cases. Immediate specialist review recommended.")

st.markdown("---")
st.info("**Interpretation Guide:** This percentage reflects the model's confidence based on the patient's combined markers (BP, BMI, and Labs). High Creatinine and MAP often drive higher risk scores in this specific model.")
