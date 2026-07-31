from datetime import datetime, timezone

from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


def _utcnow():
    return datetime.now(timezone.utc)


class User(db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(190), nullable=False, unique=True)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), nullable=False, default="clinician")  # admin | clinician | patient
    patient_id = db.Column(db.Integer, db.ForeignKey("patients.id"), nullable=True)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False)

    def to_dict(self):
        return {
            "id": self.id,
            "name": self.name,
            "email": self.email,
            "role": self.role,
            "patient_id": self.patient_id,
        }


class Patient(db.Model):
    __tablename__ = "patients"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    age = db.Column(db.Integer)
    gestational_week = db.Column(db.Integer)
    edd = db.Column(db.Date)
    gravida = db.Column(db.Integer)
    para = db.Column(db.Integer)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False)

    assessments = db.relationship(
        "Assessment", backref="patient", cascade="all, delete-orphan", order_by="Assessment.created_at"
    )
    notes = db.relationship(
        "ClinicalNote", backref="patient", cascade="all, delete-orphan", order_by="ClinicalNote.created_at.desc()"
    )

    def to_dict(self, include_latest=False):
        data = {
            "id": self.id,
            "name": self.name,
            "age": self.age,
            "gestational_week": self.gestational_week,
            "edd": self.edd.isoformat() if self.edd else None,
            "gravida": self.gravida,
            "para": self.para,
            "created_at": self.created_at.isoformat(),
        }
        if include_latest:
            latest = self.assessments[-1] if self.assessments else None
            data["latest_assessment"] = latest.to_dict() if latest else None
        return data


class Assessment(db.Model):
    __tablename__ = "assessments"

    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.Integer, db.ForeignKey("patients.id"), nullable=False)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False)
    gestational_week = db.Column(db.Integer)

    # Model inputs — same fields api.py sends into predict().
    maternal_age = db.Column(db.Float, nullable=False)
    bmi = db.Column(db.Float, nullable=False)
    systolic_bp = db.Column(db.Float, nullable=False)
    diastolic_bp = db.Column(db.Float, nullable=False)
    previous_preeclampsia = db.Column(db.Boolean, default=False)
    gestational_diabetes = db.Column(db.Boolean, default=False)
    chronic_hypertension = db.Column(db.Boolean, default=False)
    family_history = db.Column(db.Boolean, default=False)
    smoking = db.Column(db.Boolean, default=False)
    alcohol = db.Column(db.Boolean, default=False)
    physical_activity = db.Column(db.Boolean, default=False)
    employment_status = db.Column(db.Boolean, default=False)
    hemoglobin_level = db.Column(db.Float, nullable=False)
    platelet_count = db.Column(db.Float, nullable=False)
    creatinine_level = db.Column(db.Float, nullable=False)

    # Clinical-notes-only fields (not sent to the model, kept for the record).
    protein_urine = db.Column(db.String(20))
    oedema = db.Column(db.String(40))
    danger_signs = db.Column(db.String(40))

    # Result.
    probability = db.Column(db.Float, nullable=False)
    category = db.Column(db.String(20), nullable=False)

    def to_dict(self):
        return {
            "id": self.id,
            "patient_id": self.patient_id,
            "created_at": self.created_at.isoformat(),
            "gestational_week": self.gestational_week,
            "maternal_age": self.maternal_age,
            "bmi": self.bmi,
            "systolic_bp": self.systolic_bp,
            "diastolic_bp": self.diastolic_bp,
            "previous_preeclampsia": self.previous_preeclampsia,
            "gestational_diabetes": self.gestational_diabetes,
            "chronic_hypertension": self.chronic_hypertension,
            "family_history": self.family_history,
            "smoking": self.smoking,
            "alcohol": self.alcohol,
            "physical_activity": self.physical_activity,
            "employment_status": self.employment_status,
            "hemoglobin_level": self.hemoglobin_level,
            "platelet_count": self.platelet_count,
            "creatinine_level": self.creatinine_level,
            "protein_urine": self.protein_urine,
            "oedema": self.oedema,
            "danger_signs": self.danger_signs,
            "probability": self.probability,
            "category": self.category,
        }


class ClinicalNote(db.Model):
    __tablename__ = "clinical_notes"

    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.Integer, db.ForeignKey("patients.id"), nullable=False)
    author = db.Column(db.String(120), nullable=False)
    text = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False)

    def to_dict(self):
        return {
            "id": self.id,
            "patient_id": self.patient_id,
            "author": self.author,
            "text": self.text,
            "created_at": self.created_at.isoformat(),
        }
