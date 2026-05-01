from flask import Blueprint, request, jsonify
from app.model import predict_disease
from app.llm import generate_report

bp = Blueprint("routes", __name__)

@bp.route("/", methods=["GET"])
def home():
    return jsonify({
        "app": "LLM-Powered Intelligent Symptom Analyzer",
        "version": "1.0.0",
        "usage": "POST /analyze with JSON body: {symptoms: string}",
        "sdg": "SDG 3 - Good Health and Well-being"
    })

@bp.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "running"})

@bp.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json()

    if not data or "symptoms" not in data:
        return jsonify({"error": "Missing field: symptoms"}), 400

    symptoms = data["symptoms"].strip()

    if len(symptoms) < 5:
        return jsonify({"error": "Please describe your symptoms in more detail"}), 400

    try:
        predictions = predict_disease(symptoms)
        report = generate_report(symptoms, predictions)

        return jsonify({
            "input_symptoms": symptoms,
            "top_predictions": predictions,
            "clinical_report": report,
            "disclaimer": "This is not a substitute for professional medical advice."
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500