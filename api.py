"""
HTTP wrapper around the existing screening model (best_model.pkl / scaler.pkl / pca.pkl),
plus persistence for users, patients, assessments, and clinical notes.

The prediction logic below is unchanged from app.py's predict() function so the Flutter
app gets identical results to the Streamlit tool — only the request/response shape, auth,
and the database layer are new.
"""
import functools
import os
import pickle
from datetime import date, datetime, timedelta, timezone

import jwt
import pandas as pd
from flask import Flask, g, jsonify, request
from flask_cors import CORS
from werkzeug.security import check_password_hash, generate_password_hash

from models import Assessment, ClinicalNote, Patient, User, db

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

# In production, set SECRET_KEY as a real env var on the host — this fallback is dev-only.
SECRET_KEY = os.environ.get('SECRET_KEY', 'dev-secret-change-me')
TOKEN_TTL = timedelta(days=30)

STAFF_ROLES = ('admin', 'clinician')

SCALED_COLS = [
    'maternal_age', 'bmi', 'systolic_bp', 'diastolic_bp', 'dietary_quality',
    'education_level', 'number_of_prenatal_visits', 'hemoglobin_level',
    'platelet_count', 'creatinine_level',
]

REQUIRED_FIELDS = [
    'maternal_age', 'bmi', 'systolic_bp', 'diastolic_bp',
    'hemoglobin_level', 'platelet_count', 'creatinine_level',
]

PATIENT_STATUS_MESSAGES = {
    'low': 'Your latest check-in shows a pattern consistent with a normal pregnancy. Keep up with your regular antenatal visits.',
    'moderate': 'Your care team is watching some changes in your recent check-ins a bit more closely. Please attend your next scheduled visit.',
    'high': 'Your care team would like to see you soon for a closer review. Please contact the clinic to arrange your next visit as soon as possible.',
}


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


def _issue_token(user_id):
    payload = {'sub': str(user_id), 'exp': datetime.now(timezone.utc) + TOKEN_TTL}
    return jwt.encode(payload, SECRET_KEY, algorithm='HS256')


def login_required(view):
    @functools.wraps(view)
    def wrapped(*args, **kwargs):
        header = request.headers.get('Authorization', '')
        if not header.startswith('Bearer '):
            return jsonify({'error': 'Missing or invalid Authorization header'}), 401
        token = header.removeprefix('Bearer ').strip()
        try:
            payload = jwt.decode(token, SECRET_KEY, algorithms=['HS256'])
        except jwt.ExpiredSignatureError:
            return jsonify({'error': 'Token expired'}), 401
        except jwt.InvalidTokenError:
            return jsonify({'error': 'Invalid token'}), 401

        user = db.session.get(User, int(payload['sub']))
        if user is None:
            return jsonify({'error': 'Invalid token'}), 401
        g.user = user
        return view(*args, **kwargs)
    return wrapped


def roles_required(*roles):
    def decorator(view):
        @functools.wraps(view)
        @login_required
        def wrapped(*args, **kwargs):
            if g.user.role not in roles:
                return jsonify({'error': 'Not permitted for this account type'}), 403
            return view(*args, **kwargs)
        return wrapped
    return decorator


staff_required = roles_required(*STAFF_ROLES)
admin_required = roles_required('admin')


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


@app.route('/auth/register', methods=['POST'])
def register():
    payload = request.get_json(force=True, silent=True) or {}
    missing = [f for f in ('name', 'email', 'password') if not payload.get(f)]
    if missing:
        return jsonify({'error': f'Missing fields: {", ".join(missing)}'}), 400

    if User.query.filter_by(email=payload['email']).first() is not None:
        return jsonify({'error': 'An account with that email already exists'}), 409

    # Public self-registration only ever creates clinician accounts — admin and
    # patient accounts are created deliberately (by an admin), never self-served.
    user = User(
        name=payload['name'],
        email=payload['email'],
        password_hash=generate_password_hash(payload['password']),
        role='clinician',
    )
    db.session.add(user)
    db.session.commit()
    return jsonify({'token': _issue_token(user.id), 'user': user.to_dict()}), 201


@app.route('/auth/login', methods=['POST'])
def login():
    payload = request.get_json(force=True, silent=True) or {}
    missing = [f for f in ('email', 'password') if not payload.get(f)]
    if missing:
        return jsonify({'error': f'Missing fields: {", ".join(missing)}'}), 400

    user = User.query.filter_by(email=payload['email']).first()
    if user is None or not check_password_hash(user.password_hash, payload['password']):
        return jsonify({'error': 'Invalid email or password'}), 401

    return jsonify({'token': _issue_token(user.id), 'user': user.to_dict()})


@app.route('/me', methods=['GET'])
@login_required
def me():
    response = {'user': g.user.to_dict()}

    if g.user.role == 'patient':
        patient = db.session.get(Patient, g.user.patient_id) if g.user.patient_id else None
        if patient is None:
            response['patient'] = None
        else:
            latest = patient.assessments[-1] if patient.assessments else None
            response['patient'] = {
                'id': patient.id,
                'name': patient.name,
                'gestational_week': patient.gestational_week,
                'edd': patient.edd.isoformat() if patient.edd else None,
                'status_message': PATIENT_STATUS_MESSAGES[latest.category] if latest else
                    'No check-ins recorded yet. Your care team will add these after your next visit.',
                'vitals': [
                    {
                        'date': a.created_at.isoformat(),
                        'gestational_week': a.gestational_week,
                        'systolic_bp': a.systolic_bp,
                        'diastolic_bp': a.diastolic_bp,
                    }
                    for a in patient.assessments
                ],
            }

    return jsonify(response)


@app.route('/predict', methods=['POST'])
@staff_required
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
            gestational_week=payload.get('gestational_week'),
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
        # Keep the patient's headline gestational week in sync with their latest visit.
        if payload.get('gestational_week') is not None:
            patient.gestational_week = payload['gestational_week']
        db.session.commit()
        response['assessment'] = assessment.to_dict()

    return jsonify(response)


@app.route('/patients', methods=['GET'])
@staff_required
def list_patients():
    patients = Patient.query.order_by(Patient.created_at.desc()).all()
    return jsonify([p.to_dict(include_latest=True) for p in patients])


@app.route('/patients', methods=['POST'])
@staff_required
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
@staff_required
def get_patient(patient_id):
    patient = db.session.get(Patient, patient_id)
    if patient is None:
        return jsonify({'error': f'No patient with id {patient_id}'}), 404

    data = patient.to_dict()
    data['assessments'] = [a.to_dict() for a in patient.assessments]
    data['notes'] = [n.to_dict() for n in patient.notes]
    return jsonify(data)


@app.route('/patients/<int:patient_id>/notes', methods=['POST'])
@staff_required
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


@app.route('/stats', methods=['GET'])
@staff_required
def stats():
    patients = Patient.query.all()
    active_patients = len(patients)
    total_assessments = Assessment.query.count()

    now = datetime.now(timezone.utc)
    week_ago = now - timedelta(days=7)
    assessments_this_week = Assessment.query.filter(Assessment.created_at >= week_ago).count()

    distribution = {'low': 0, 'moderate': 0, 'high': 0}
    for p in patients:
        if p.assessments:
            distribution[p.assessments[-1].category] += 1

    # Bucket every assessment from the last 8 weeks by week-of, oldest first.
    weekly = [{'low': 0, 'moderate': 0, 'high': 0} for _ in range(8)]
    horizon_start = now - timedelta(weeks=8)
    recent = Assessment.query.filter(Assessment.created_at >= horizon_start).all()
    for a in recent:
        created = a.created_at
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        weeks_ago = int((now - created).days // 7)
        bucket = 7 - weeks_ago
        if 0 <= bucket < 8:
            weekly[bucket][a.category] += 1

    return jsonify({
        'active_patients': active_patients,
        'total_assessments': total_assessments,
        'assessments_this_week': assessments_this_week,
        'high_risk_count': distribution['high'],
        'risk_distribution': distribution,
        'weekly_assessments': weekly,
    })


@app.route('/debug/db-info', methods=['GET'])
def debug_db_info():
    # Temporary: confirms which DB the running process is actually connected to.
    url = db.engine.url
    return jsonify({
        'dialect': url.drivername,
        'host': url.host,
        'database': url.database,
        'user_count': User.query.count(),
    })


# ---- Admin-only ----

@app.route('/admin/users', methods=['GET'])
@admin_required
def list_staff():
    users = User.query.filter(User.role.in_(STAFF_ROLES)).order_by(User.created_at.desc()).all()
    return jsonify([u.to_dict() for u in users])


@app.route('/admin/users', methods=['POST'])
@admin_required
def create_staff():
    payload = request.get_json(force=True, silent=True) or {}
    missing = [f for f in ('name', 'email', 'password') if not payload.get(f)]
    if missing:
        return jsonify({'error': f'Missing fields: {", ".join(missing)}'}), 400

    role = payload.get('role', 'clinician')
    if role not in STAFF_ROLES:
        return jsonify({'error': f'role must be one of {STAFF_ROLES}'}), 400

    if User.query.filter_by(email=payload['email']).first() is not None:
        return jsonify({'error': 'An account with that email already exists'}), 409

    user = User(
        name=payload['name'],
        email=payload['email'],
        password_hash=generate_password_hash(payload['password']),
        role=role,
    )
    db.session.add(user)
    db.session.commit()
    return jsonify(user.to_dict()), 201


@app.route('/admin/users/<int:user_id>', methods=['DELETE'])
@admin_required
def delete_staff(user_id):
    if user_id == g.user.id:
        return jsonify({'error': "Can't remove your own account"}), 400

    user = db.session.get(User, user_id)
    if user is None or user.role not in STAFF_ROLES:
        return jsonify({'error': f'No staff account with id {user_id}'}), 404

    db.session.delete(user)
    db.session.commit()
    return '', 204


@app.route('/admin/patients/<int:patient_id>/login', methods=['POST'])
@admin_required
def create_patient_login(patient_id):
    patient = db.session.get(Patient, patient_id)
    if patient is None:
        return jsonify({'error': f'No patient with id {patient_id}'}), 404

    payload = request.get_json(force=True, silent=True) or {}
    missing = [f for f in ('email', 'password') if not payload.get(f)]
    if missing:
        return jsonify({'error': f'Missing fields: {", ".join(missing)}'}), 400

    if User.query.filter_by(email=payload['email']).first() is not None:
        return jsonify({'error': 'An account with that email already exists'}), 409

    user = User(
        name=patient.name,
        email=payload['email'],
        password_hash=generate_password_hash(payload['password']),
        role='patient',
        patient_id=patient.id,
    )
    db.session.add(user)
    db.session.commit()
    return jsonify(user.to_dict()), 201


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001)
