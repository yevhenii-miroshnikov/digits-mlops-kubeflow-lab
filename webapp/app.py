from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, render_template

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

model = joblib.load(ARTIFACTS_DIR / "model.joblib")

with np.load(ARTIFACTS_DIR / "test_data.npz") as data:
    X_test = data["X"]
    y_test = data["y"]

model_accuracy = float(model.score(X_test, y_test))


@app.get("/healthz")
def health():
    return jsonify({
        "status": "ok",
        "model": type(model).__name__,
        "test_samples": len(X_test)
    })


@app.get("/api/predict/<int:sample_index>")
def predict(sample_index):
    if not 0 <= sample_index < len(X_test):
        return jsonify({"error": "Invalid sample index"}), 400

    sample = X_test[sample_index].reshape(1, -1)

    predicted_digit = int(model.predict(sample)[0])
    actual_digit = int(y_test[sample_index])

    probabilities = model.predict_proba(sample)[0]
    confidence = float(probabilities.max())

    return jsonify({
        "sample_index": sample_index,
        "actual_digit": actual_digit,
        "predicted_digit": predicted_digit,
        "confidence": confidence,
        "correct": predicted_digit == actual_digit,
        "model_accuracy": model_accuracy,
        "pixels": sample.reshape(8, 8).tolist()
    })


@app.get("/")
def index():
    return render_template(
        "index.html",
        test_samples=len(X_test)
    )
