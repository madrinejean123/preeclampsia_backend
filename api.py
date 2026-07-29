"""
HTTP wrapper around the existing screening model (best_model.pkl / scaler.pkl / pca.pkl).

This does not change the model or its preprocessing in any way — the request payload,
feature engineering, and PCA/predict_proba call below are copied verbatim from app.py's
predict() function so the Flutter app gets identical results to the Streamlit tool.
"""
import pickle

import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

model = pickle.load(open('best_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
pca = pickle.load(open('pca.pkl', 'rb'))

app = Flask(__name__)
CORS(app)

SCALED_COLS = [
    'maternal_age', 'bmi', 'systolic_bp', 'diastolic_bp', 'dietary_quality',
    'education_level', 'number_of_prenatal_visits', 'hemoglobin_level',
    'platelet_count', 'creatinine_level',
]

REQUIRED_FIELDS = [
    'maternal_age', 'bmi', 'systolic_bp', 'diastolic_bp',
    'hemoglobin_level', 'platelet_count', 'creatinine_level',
]


def predict(payload):
    input_data = {
        'maternal_age': payload['maternal_age'],
        'bmi': payload['bmi'],
        'systolic_bp': payload['systolic_bp'],
        'diastolic_bp': payload['diastolic_bp'],
        'previous_preeclampsia': int(payload.get('previous_preeclampsia', False)),
        'gestational_diabetes': int(payload.get('gestational_diabetes', False)),
        'chronic_hypertension': int(payload.get('chronic_hypertension', False)),
        'family_history': int(payload.get('family_history', False)),
        'smoking': int(payload.get('smoking', False)),
        'alcohol': int(payload.get('alcohol', False)),
        'physical_activity': int(payload.get('physical_activity', False)),
        'dietary_quality': 2,
        'education_level': 2,
        'employment_status': int(payload.get('employment_status', False)),
        'number_of_prenatal_visits': 8,
        'hemoglobin_level': payload['hemoglobin_level'],
        'platelet_count': payload['platelet_count'],
        'creatinine_level': payload['creatinine_level'],
        'placental_position_1': 0,
        'placental_position_2': 0,
        'urine_protein_1': 0,
        'urine_protein_2': 0,
    }

    df_in = pd.DataFrame([input_data])
    df_in[SCALED_COLS] = scaler.transform(df_in[SCALED_COLS])

    # Feature Engineering (must match training)
    df_in['MAP'] = (df_in['systolic_bp'] + 2 * df_in['diastolic_bp']) / 3
    df_in['bp_bmi_index'] = df_in['systolic_bp'] * df_in['bmi']
    df_in['risk_factor_count'] = df_in[[
        'previous_preeclampsia', 'gestational_diabetes', 'chronic_hypertension',
        'family_history', 'smoking', 'alcohol', 'physical_activity', 'employment_status',
    ]].sum(axis=1)
    df_in['age_bmi'] = df_in['maternal_age'] * df_in['bmi']

    x_pca = pca.transform(df_in)
    return float(model.predict_proba(x_pca)[0][1])


def categorize(probability):
    if probability < 0.30:
        return 'low'
    if probability < 0.70:
        return 'moderate'
    return 'high'


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


@app.route('/predict', methods=['POST'])
def predict_route():
    payload = request.get_json(force=True, silent=True) or {}
    missing = [f for f in REQUIRED_FIELDS if f not in payload]
    if missing:
        return jsonify({'error': f'Missing fields: {", ".join(missing)}'}), 400

    probability = predict(payload)
    return jsonify({'probability': probability, 'category': categorize(probability)})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001)
