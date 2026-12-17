
"""
app.py
------
Main Flask application for the AI Smart Attendance System.

Browser-based face registration:
    /register          - Registration page with browser webcam
    /register/capture  - Receives browser-captured face images

Other routes:
    /login
    /logout
    /
    /train
    /recognize
    /attendance
    /dashboard
    /people
    /rfid
    /settings
"""

import csv
import io
import shutil
import os

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    jsonify,
    Response,
    session
)

from flask_login import (
    LoginManager,
    UserMixin,
    login_user,
    login_required,
    logout_user
)

from werkzeug.security import check_password_hash

import database as db
import voice_auth

from capture_faces import save_uploaded_faces
from train_model import train_model
from recognize import recognize_frame, check_duplicate_face
from voice_assistant import run_voice_attendance
from rfid_reader import process_rfid_scan
from enroll import enroll_voice


# --------------------------------------------------
# Flask configuration
# --------------------------------------------------

app = Flask(__name__)

app.secret_key = os.environ.get(
    "SECRET_KEY",
    "change-this-secret-key-in-production"
)

# Maximum request size: 20 MB
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

# Initialize database when Gunicorn starts the application
db.init_db()


# --------------------------------------------------
# Login configuration
# --------------------------------------------------

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"


class Account(UserMixin):

    def __init__(self, row):
        self.id = row["id"]
        self.username = row["username"]


@login_manager.user_loader
def load_user(user_id):

    conn = db.get_connection()
    cur = conn.cursor()

    cur.execute(
        "SELECT * FROM accounts WHERE id = ?",
        (user_id,)
    )

    row = cur.fetchone()
    conn.close()

    return Account(row) if row else None


# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def annotate_late(records):
    """
    Attach an is_late flag to attendance records
    based on the configured late-arrival cutoff.
    """

    cutoff = db.get_setting("late_cutoff_time", "09:30")

    enriched = []

    for r in records:

        r = dict(r)

        r["is_late"] = (
            bool(r.get("check_in"))
            and r["check_in"] > f"{cutoff}:00"
        )

        enriched.append(r)

    return enriched


# --------------------------------------------------
# Authentication
# --------------------------------------------------

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        username = request.form.get(
            "username", ""
        ).strip()

        password = request.form.get(
            "password", ""
        )

        account_row = db.get_account_by_username(username)

        if (
            account_row
            and check_password_hash(
                account_row["password_hash"],
                password
            )
        ):

            login_user(Account(account_row))

            return redirect(url_for("dashboard"))

        else:

            flash(
                "Invalid username or password.",
                "error"
            )

    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():

    logout_user()

    return redirect(url_for("login"))


# --------------------------------------------------
# Core pages
# --------------------------------------------------

@app.route("/")
def index():

    return render_template("index.html")


# --------------------------------------------------
# Person registration
# Browser webcam replaces server-side webcam
# --------------------------------------------------

@app.route("/register", methods=["GET"])
@login_required
def register():

    return render_template("register.html")


@app.route("/register/capture", methods=["POST"])
@login_required
def register_capture():

    person_code = request.form.get(
        "person_code", ""
    ).strip()

    name = request.form.get(
        "name", ""
    ).strip()

    uploaded_files = request.files.getlist("frames")

    # Validate input
    if not person_code or not name:

        return jsonify({
            "success": False,
            "message": "Person code and name are required."
        }), 400

    # Prevent unsafe directory names
    if (
        "/" in person_code + name
        or "\\" in person_code + name
        or ".." in person_code + name
    ):

        return jsonify({
            "success": False,
            "message": "Invalid person code or name."
        }), 400

    # Check existing registration
    if db.get_person_by_code(person_code):

        return jsonify({
            "success": False,
            "message": "This person is already registered."
        }), 400

    # Check uploaded images
    if not uploaded_files:

        return jsonify({
            "success": False,
            "message": "No camera images received."
        }), 400

    folder = os.path.join(
        "dataset",
        f"{person_code}_{name}"
    )

    try:

        # Process browser-uploaded images using OpenCV
        num_captured = save_uploaded_faces(
            person_code,
            name,
            uploaded_files
        )

        # Check duplicate face
        duplicate_code = check_duplicate_face(
            person_code,
            folder
        )

        if duplicate_code:

            existing = db.get_person_by_code(
                duplicate_code
            )

            shutil.rmtree(
                folder,
                ignore_errors=True
            )

            existing_label = (
                existing["name"]
                if existing
                else duplicate_code
            )

            return jsonify({
                "success": False,
                "message": (
                    f"This face is already registered as "
                    f"{existing_label} ({duplicate_code}). "
                    "Registration cancelled."
                )
            }), 400

        # Save person in database
        db.add_person(
            person_code,
            name
        )

        return jsonify({
            "success": True,
            "message": (
                f"Successfully captured {num_captured} "
                f"face images for {name}. "
                "Now click Train Model."
            ),
            "count": num_captured
        })

    except Exception as e:

        # Remove incomplete dataset on failure
        shutil.rmtree(
            folder,
            ignore_errors=True
        )

        app.logger.exception(
            "Face registration failed"
        )

        return jsonify({
            "success": False,
            "message": str(e)
        }), 500


# --------------------------------------------------
# Train recognition model
# --------------------------------------------------

@app.route("/train", methods=["POST"])
@login_required
def train():

    try:

        train_model()

        flash(
            "Model trained successfully.",
            "success"
        )

    except Exception as e:

        app.logger.exception(
            "Model training failed"
        )

        flash(
            f"Training failed: {e}",
            "error"
        )

    return redirect(url_for("dashboard"))


# --------------------------------------------------
# Browser-based face recognition and attendance
# --------------------------------------------------

@app.route("/recognize", methods=["GET"])
@login_required
def recognize():
    """Display the attendance page with browser-based camera scanning."""
    records = annotate_late(db.get_attendance_by_date())

    return render_template(
        "attendance.html",
        marked=[],
        records=records,
        date_filter=""
    )


@app.route("/recognize/start", methods=["POST"])
@login_required
def start_recognition():
    """Start a new browser scanning session."""
    session["scan_marked_codes"] = []

    return jsonify({
        "success": True,
        "message": "Scanner started."
    })


@app.route("/recognize/frame", methods=["POST"])
@login_required
def recognize_frame_route():
    """Recognize faces in one JPEG frame uploaded by the browser."""
    uploaded_frame = request.files.get("frame")

    if uploaded_frame is None:
        return jsonify({
            "success": False,
            "message": "No camera frame received."
        }), 400

    try:
        image_bytes = uploaded_frame.read()
        faces = recognize_frame(image_bytes)

        # Flask's signed session cookie keeps this list for this browser session.
        marked_codes = session.get("scan_marked_codes", [])
        marked_this_frame = []
        messages = []

        for face in faces:
            if not face.get("recognized"):
                continue

            person_code = face["person_code"]
            name = face["name"]

            # Avoid toggling check-in/check-out on every camera frame.
            if person_code in marked_codes:
                continue

            person = db.get_person_by_code(person_code)

            if not person:
                messages.append(
                    f"{name} ({person_code}) is not in the people database."
                )
                # Don't add to marked_codes; a later frame can retry.
                continue

            result = db.mark_attendance(person["id"])
            marked_codes.append(person_code)

            marked_this_frame.append({
                "person_code": person_code,
                "name": name,
                "attendance": result
            })

            if result == "checked_in":
                messages.append(f"Arrival marked for {name}.")
            elif result == "checked_out":
                messages.append(f"Departure marked for {name}.")
            else:
                messages.append(
                    f"{name} has already completed attendance today."
                )

        session["scan_marked_codes"] = marked_codes

        return jsonify({
            "success": True,
            "faces": faces,
            "marked": marked_this_frame,
            "messages": messages,
            "marked_count": len(marked_codes)
        })

    except Exception as e:
        app.logger.exception("Browser face recognition failed")

        return jsonify({
            "success": False,
            "message": str(e)
        }), 500


# --------------------------------------------------
# Attendance
# --------------------------------------------------

@app.route("/attendance")
@login_required
def attendance():

    date_filter = request.args.get("date")

    if date_filter:

        records = db.get_attendance_by_date(
            date_filter
        )

    else:

        records = db.get_all_attendance()

    records = annotate_late(records)

    return render_template(
        "attendance.html",
        records=records,
        marked=[],
        date_filter=date_filter or ""
    )


# --------------------------------------------------
# Voice attendance
# --------------------------------------------------

@app.route("/voice-attendance", methods=["POST"])
@login_required
def voice_attendance():

    try:

        success, message = run_voice_attendance()

        flash(
            message,
            "success" if success else "error"
        )

    except Exception as e:

        app.logger.exception(
            "Voice attendance failed"
        )

        flash(
            f"Voice attendance failed: {e}",
            "error"
        )

    records = annotate_late(
        db.get_attendance_by_date()
    )

    return render_template(
        "attendance.html",
        marked=[],
        records=records,
        date_filter=""
    )


# --------------------------------------------------
# Export attendance CSV
# --------------------------------------------------

@app.route("/attendance/export")
@login_required
def export_attendance_csv():

    date_filter = request.args.get("date")

    if date_filter:

        records = db.get_attendance_by_date(
            date_filter
        )

    else:

        records = db.get_all_attendance()

    output = io.StringIO()

    writer = csv.writer(output)

    writer.writerow([
        "Person Code",
        "Name",
        "Date",
        "Arrival",
        "Departure"
    ])

    for r in records:

        writer.writerow([
            r["person_code"],
            r["name"],
            r["date"],
            r["check_in"] or "",
            r["check_out"] or ""
        ])

    filename = (
        f"attendance_{date_filter or 'all'}.csv"
    )

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={
            "Content-Disposition":
            f"attachment; filename={filename}"
        }
    )


# --------------------------------------------------
# Dashboard
# --------------------------------------------------

@app.route("/dashboard")
@login_required
def dashboard():

    people = db.get_all_people()

    todays_attendance = annotate_late(
        db.get_attendance_by_date()
    )

    trend = db.get_attendance_counts_last_n_days(7)

    return render_template(
        "dashboard.html",

        people_count=len(people),

        people=people,

        todays_attendance=todays_attendance,

        trend_labels=[
            d for d, _ in trend
        ],

        trend_values=[
            c for _, c in trend
        ],

        late_cutoff=db.get_setting(
            "late_cutoff_time",
            "09:30"
        )
    )


# --------------------------------------------------
# Manage registered people
# --------------------------------------------------

@app.route("/people")
@login_required
def people():

    return render_template(
        "people.html",
        people=db.get_all_people()
    )


@app.route("/people/<int:person_id>/edit", methods=["POST"])
@login_required
def edit_person(person_id):

    new_name = request.form.get(
        "name", ""
    ).strip()

    if not new_name:

        flash(
            "Name cannot be empty.",
            "error"
        )

    else:

        db.update_person(
            person_id,
            new_name
        )

        flash(
            "Name updated.",
            "success"
        )

    return redirect(url_for("people"))


@app.route("/people/<int:person_id>/delete", methods=["POST"])
@login_required
def delete_person(person_id):

    person = db.get_person_by_id(person_id)

    if not person:

        flash(
            "Person not found.",
            "error"
        )

        return redirect(url_for("people"))

    # Remove face images
    folder = os.path.join(
        "dataset",
        f"{person['person_code']}_{person['name']}"
    )

    if os.path.isdir(folder):

        shutil.rmtree(
            folder,
            ignore_errors=True
        )

    # Remove voiceprint
    voice_auth.delete_voiceprint(
        person["person_code"]
    )

    db.delete_person(person_id)

    flash(
        f"Removed {person['name']}. "
        "Click Train Model to update the recognizer.",
        "success"
    )

    return redirect(url_for("people"))


# --------------------------------------------------
# RFID assignment
# --------------------------------------------------

@app.route(
    "/people/<int:person_id>/assign-rfid",
    methods=["POST"]
)
@login_required
def assign_rfid(person_id):

    rfid_tag = request.form.get(
        "rfid_tag", ""
    ).strip()

    person = db.get_person_by_id(person_id)

    if not person:

        flash(
            "Person not found.",
            "error"
        )

        return redirect(url_for("people"))

    result = db.assign_rfid(
        person_id,
        rfid_tag
    )

    if result == "already_taken":

        flash(
            "That card is already linked to a different person.",
            "error"
        )

    elif rfid_tag:

        flash(
            f"Linked card to {person['name']}.",
            "success"
        )

    else:

        flash(
            f"Removed card link for {person['name']}.",
            "success"
        )

    return redirect(url_for("people"))


# --------------------------------------------------
# Voice enrollment
# --------------------------------------------------

@app.route(
    "/people/<int:person_id>/enroll-voice",
    methods=["POST"]
)
@login_required
def enroll_voice_route(person_id):

    person = db.get_person_by_id(person_id)

    if not person:

        flash(
            "Person not found.",
            "error"
        )

        return redirect(url_for("people"))

    try:

        count = enroll_voice(
            person["person_code"]
        )

        flash(
            f"Voiceprint saved for {person['name']} "
            f"({count} samples recorded). "
            "Voice attendance will now verify it's actually them speaking.",
            "success"
        )

    except Exception as e:

        app.logger.exception(
            "Voice enrollment failed"
        )

        flash(
            f"Voice enrollment failed: {e}",
            "error"
        )

    return redirect(url_for("people"))


# --------------------------------------------------
# RFID scanning
# --------------------------------------------------

@app.route("/rfid")
@login_required
def rfid_scan_page():

    return render_template("rfid.html")


@app.route("/rfid/scan", methods=["POST"])
@login_required
def rfid_scan():

    rfid_tag = request.form.get(
        "rfid_tag", ""
    ).strip()

    success, message = process_rfid_scan(
        rfid_tag
    )

    return jsonify({
        "success": success,
        "message": message
    })


# --------------------------------------------------
# Settings
# --------------------------------------------------

@app.route("/settings", methods=["GET", "POST"])
@login_required
def settings():

    if request.method == "POST":

        cutoff = request.form.get(
            "late_cutoff_time", ""
        ).strip()

        db.set_setting(
            "late_cutoff_time",
            cutoff or "09:30"
        )

        flash(
            "Settings saved.",
            "success"
        )

        return redirect(url_for("settings"))

    return render_template(
        "settings.html",
        late_cutoff=db.get_setting(
            "late_cutoff_time",
            "09:30"
        )
    )


# --------------------------------------------------
# JSON API
# --------------------------------------------------

@app.route("/api/attendance/today")
@login_required
def api_attendance_today():

    records = db.get_attendance_by_date()

    return jsonify([
        dict(r) for r in records
    ])


# --------------------------------------------------
# Application entry point
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        debug=True,
        host="0.0.0.0",
        port=5000
    )
