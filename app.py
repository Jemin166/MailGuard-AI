
from flask import Flask, render_template, request, jsonify
import joblib
import json

from database import (
    initialize_database,
    save_prediction,
    get_statistics,
    get_recent_history
)

app = Flask(__name__)

# Load trained machine learning model
model = joblib.load("models/spam_classifier.pkl")

# Initialize database
initialize_database()


def classify_email(email_text):

    prediction = model.predict([email_text])[0]

    probabilities = model.predict_proba([email_text])[0]

    confidence = round(float(max(probabilities)) * 100, 2)

    result = "SPAM" if prediction == 1 else "NOT SPAM"

    return result, confidence
def load_model_metrics():

    metrics_path = "models/model_metrics.json"

    try:
        with open(metrics_path, "r") as file:
            return json.load(file)

    except (FileNotFoundError, json.JSONDecodeError):
        return {}


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    confidence = None
    email_text = ""
    error = None

    if request.method == "POST":

        email_text = request.form.get("email", "").strip()

        if not email_text:
            error = "Please enter an email to analyze."

        else:

            prediction, confidence = classify_email(email_text)

            save_prediction(
                email_text,
                prediction,
                confidence
            )

    stats = get_statistics()
    history = get_recent_history(10)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        email_text=email_text,
        stats=stats,
        history=history,
        error=error,
        metrics=load_model_metrics()
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({"error": "A JSON object is required"}), 400

    email_text = data.get("email")

    if not isinstance(email_text, str) or not email_text.strip():
        return jsonify({"error": "Please provide valid email text"}), 400

    email_text = email_text.strip()

    prediction, confidence = classify_email(email_text)

    save_prediction(
        email_text,
        prediction,
        confidence
    )

    return jsonify({
        "prediction": prediction,
        "confidence": confidence
    })


@app.route("/api/stats", methods=["GET"])
def api_stats():

    return jsonify(get_statistics())


@app.route("/api/history", methods=["GET"])
def api_history():

    return jsonify(get_recent_history(10))


if __name__ == "__main__":
    app.run(debug=True)
