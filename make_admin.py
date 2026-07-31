"""
One-time bootstrap: promote an existing user to admin by email.

Usage (against the deployed database):
    DATABASE_URL=<your Render Postgres external connection string> \
        .venv/bin/python make_admin.py you@clinic.org

Usage (against your local dev database):
    .venv/bin/python make_admin.py you@clinic.org
"""
import sys

from api import app
from models import User, db

if __name__ == '__main__':
    if len(sys.argv) != 2:
        print('Usage: python make_admin.py <email>')
        sys.exit(1)

    email = sys.argv[1]
    with app.app_context():
        user = User.query.filter_by(email=email).first()
        if user is None:
            print(f'No account found with email {email}. Register that account first, then rerun this.')
            sys.exit(1)
        user.role = 'admin'
        db.session.commit()
        print(f'{email} is now an admin.')
