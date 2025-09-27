import os
import joblib
import csv
from datetime import datetime
from dotenv import load_dotenv
from flask import Flask, request, jsonify

# ==========================
# Load environment variables
# ==========================
load_dotenv()  # loads .env in project root

SPAM_THRESHOLD = float(os.getenv("SPAM_THRESHOLD", 0.55))

# ==========================
# Load ML model, vectorizer, selector
# ==========================
try:
    model = joblib.load("spam_model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    selector = joblib.load("selector.pkl")
except FileNotFoundError:
    raise RuntimeError("Model files not found. Make sure spam_model.pkl, vectorizer.pkl, selector.pkl exist.")

# ==========================
# Logging setup: quarterly CSV
# ==========================
today = datetime.now()
quarter = (today.month - 1) // 4 + 1  # 4-month periods: Jan–Apr Q1, May–Aug Q2, Sep–Dec Q3
LOG_FILE = f"classified_messages_{today.year}_Q{quarter}.csv"

if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "text", "prob_spam", "label"])

# ==========================
# Flask app
# ==========================
app = Flask(__name__)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        text = data.get("text", "").strip()
        if not text:
            return jsonify({"error": "No text provided"}), 400

        # Vectorize and select features
        X = vectorizer.transform([text])
        X_new = selector.transform(X)

        # Predict spam probability
        prob_spam = float(model.predict_proba(X_new)[0, 1])
        label = "spam" if prob_spam >= SPAM_THRESHOLD else "ham"

        # Log to CSV
        with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([datetime.now(), text, prob_spam, label])

        # Return JSON response
        return jsonify({"label": label, "probability": round(prob_spam, 2)})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/status", methods=["GET"])
def status():
    return jsonify({"status": "API running"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)  # changed port to 5001
