"""
app.py
------
Flask web application for Student Grade Prediction.

Run:
    python app.py
Then open http://127.0.0.1:5000
"""

import json
import numpy as np
from flask import Flask, render_template, request, jsonify
import joblib

app = Flask(__name__)

# Load trained artefacts once at startup
model = joblib.load("model.pkl")
le    = joblib.load("label_encoder.pkl")

FEATURES = [
    "study_hours_per_day", "attendance_percentage", "previous_grades",
    "sleep_hours", "extracurricular_activities", "parental_education_level",
    "internet_access", "part_time_job", "assignments_completed_pct",
    "motivation_score"
]

GRADE_INFO = {
    "A": {"label": "Excellent",    "color": "#34C78A", "emoji": "🏆", "range": "85–100"},
    "B": {"label": "Good",         "color": "#4F8EF7", "emoji": "👍", "range": "70–84"},
    "C": {"label": "Average",      "color": "#F7C948", "emoji": "📘", "range": "55–69"},
    "D": {"label": "Below Average","color": "#F76B4F", "emoji": "⚠️", "range": "40–54"},
    "F": {"label": "Fail",         "color": "#E74C3C", "emoji": "❌", "range": "0–39"},
}


@app.route("/")
def index():
    try:
        with open("static/report.json") as f:
            report = json.load(f)
    except FileNotFoundError:
        report = {}
    return render_template("index.html", report=report)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    try:
        features = np.array([[
            float(data["study_hours_per_day"]),
            float(data["attendance_percentage"]),
            float(data["previous_grades"]),
            float(data["sleep_hours"]),
            int(data["extracurricular_activities"]),
            int(data["parental_education_level"]),
            int(data["internet_access"]),
            int(data["part_time_job"]),
            float(data["assignments_completed_pct"]),
            float(data["motivation_score"]),
        ]])

        pred_encoded = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        grade = le.inverse_transform([pred_encoded])[0]

        # Build all-class probabilities
        grade_probs = {
            le.inverse_transform([i])[0]: round(float(p) * 100, 1)
            for i, p in enumerate(probabilities)
        }

        info = GRADE_INFO.get(grade, {})

        return jsonify({
            "success":     True,
            "grade":       grade,
            "confidence":  round(float(probabilities[pred_encoded]) * 100, 1),
            "label":       info.get("label", ""),
            "color":       info.get("color", "#888"),
            "emoji":       info.get("emoji", ""),
            "range":       info.get("range", ""),
            "grade_probs": grade_probs,
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route("/api/report")
def api_report():
    try:
        with open("static/report.json") as f:
            return jsonify(json.load(f))
    except FileNotFoundError:
        return jsonify({"error": "Report not found — run train_model.py first"}), 404


if __name__ == "__main__":
    app.run(debug=True)
