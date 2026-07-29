"""
HTTP wrapper around the existing screening model (best_model.pkl / scaler.pkl / pca.pkl),
plus persistence for patients, assessments, and clinical notes.

The prediction logic below is unchanged from app.py's predict() function so the Flutter
app gets identical results to the Streamlit tool — only the request/response shape and
the database layer are new.
"""
import os
import pickle
from datetime import date

import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

from models import Assessment, ClinicalNote, Patient, db

model = pickle.load(open('best_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
pca = pickle.load(open('pca.pkl', 'rb'))

app = Flask(__name__)
CORS(app)

db_url = os.environ.get('DATABASE_URL', 'sqlite:///local.db')
# Render/Heroku-style Postgres URLs use the old "postgres://" scheme; SQLAlchemy needs "postgresql://".
if db_url.startswith('postgres://'):
    db_url = db_url.replace('postgres://', 'postgresql://', 1)
app.config['SQLALCHEMY_DATABASE_URI'] = db_url
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db.init_app(app)

with app.app_context():
    db.create_all()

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
    category = categorize(probability)
    response = {'probability': probability, 'category': category}

    patient_id = payload.get('patient_id')
    if patient_id is not None:
        patient = db.session.get(Patient, patient_id)
        if patient is None:
            return jsonify({'error': f'No patient with id {patient_id}'}), 404

        assessment = Assessment(
            patient_id=patient_id,
            maternal_age=payload['maternal_age'],
            bmi=payload['bmi'],
            systolic_bp=payload['systolic_bp'],
            diastolic_bp=payload['diastolic_bp'],
            previous_preeclampsia=bool(payload.get('previous_preeclampsia', False)),
            gestational_diabetes=bool(payload.get('gestational_diabetes', False)),
            chronic_hypertension=bool(payload.get('chronic_hypertension', False)),
            family_history=bool(payload.get('family_history', False)),
            smoking=bool(payload.get('smoking', False)),
            alcohol=bool(payload.get('alcohol', False)),
            physical_activity=bool(payload.get('physical_activity', False)),
            employment_status=bool(payload.get('employment_status', False)),
            hemoglobin_level=payload['hemoglobin_level'],
            platelet_count=payload['platelet_count'],
            creatinine_level=payload['creatinine_level'],
            protein_urine=payload.get('protein_urine'),
            oedema=payload.get('oedema'),
            danger_signs=payload.get('danger_signs'),
            probability=probability,
            category=category,
        )
        db.session.add(assessment)
        db.session.commit()
        response['assessment'] = assessment.to_dict()

    return jsonify(response)


@app.route('/patients', methods=['GET'])
def list_patients():
    patients = Patient.query.order_by(Patient.created_at.desc()).all()
    return jsonify([p.to_dict() for p in patients])


@app.route('/patients', methods=['POST'])
def create_patient():
    payload = request.get_json(force=True, silent=True) or {}
    if not payload.get('name'):
        return jsonify({'error': 'Missing field: name'}), 400

    edd_raw = payload.get('edd')
    patient = Patient(
        name=payload['name'],
        age=payload.get('age'),
        gestational_week=payload.get('gestational_week'),
        edd=date.fromisoformat(edd_raw) if edd_raw else None,
        gravida=payload.get('gravida'),
        para=payload.get('para'),
    )
    db.session.add(patient)
    db.session.commit()
    return jsonify(patient.to_dict()), 201


@app.route('/patients/<int:patient_id>', methods=['GET'])
def get_patient(patient_id):
    patient = db.session.get(Patient, patient_id)
    if patient is None:
        return jsonify({'error': f'No patient with id {patient_id}'}), 404

    data = patient.to_dict()
    data['assessments'] = [a.to_dict() for a in patient.assessments]
    data['notes'] = [n.to_dict() for n in patient.notes]
    return jsonify(data)


@app.route('/patients/<int:patient_id>/notes', methods=['POST'])
def add_note(patient_id):
    patient = db.session.get(Patient, patient_id)
    if patient is None:
        return jsonify({'error': f'No patient with id {patient_id}'}), 404

    payload = request.get_json(force=True, silent=True) or {}
    missing = [f for f in ('author', 'text') if f not in payload]
    if missing:
        return jsonify({'error': f'Missing fields: {", ".join(missing)}'}), 400

    note = ClinicalNote(patient_id=patient_id, author=payload['author'], text=payload['text'])
    db.session.add(note)
    db.session.commit()
    return jsonify(note.to_dict()), 201


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001)
