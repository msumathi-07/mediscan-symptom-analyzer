# MediScan — LLM-Powered Intelligent Symptom Analyzer

![SDG 3](https://img.shields.io/badge/SDG-3%20Good%20Health-green)
![Docker](https://img.shields.io/badge/Docker-Ready-blue)
![Python](https://img.shields.io/badge/Python-3.10-yellow)

## Overview
MediScan is an AI-powered symptom analysis system that combines a 
Machine Learning classifier with a Large Language Model (LLM) to 
generate structured clinical reports from plain-text symptom input.

## SDG Alignment
**SDG 3 — Good Health and Well-being**
Provides accessible medical guidance to people without access to doctors.

## Tech Stack
- ML Model: Scikit-learn (Logistic Regression + TF-IDF)
- LLM: Groq API (LLaMA 3.3-70b) — Inference Engine
- API: Flask REST API
- Container: Docker

## How to Run

### Option 1 — Using Shell Script
```bash
chmod +x build.sh
export GROQ_API_KEY=your_key_here
./build.sh
```

### Option 2 — Using Docker directly
```bash
docker pull YOURUSERNAME/mediscan-symptom-analyzer:v1.0
docker run -p 5000:5000 -e GROQ_API_KEY=your_key YOURUSERNAME/mediscan-symptom-analyzer:v1.0
```

### Option 3 - Run locally
```bash
pip install -r requirements.txt
python train_model.py
python main.py
```

## API Usage
```bash
POST /analyze
Content-Type: application/json

{
  "symptoms": "fever, headache, body ache, fatigue"
}
```

## Example Output
```json
{
  "input_symptoms": "fever, headache, body ache, fatigue",
  "top_predictions": [
    {"disease": "Influenza", "confidence": 82.4},
    {"disease": "Typhoid", "confidence": 9.1},
    {"disease": "COVID-19", "confidence": 5.2}
  ],
  "clinical_report": "Predicted Condition: Influenza...",
  "disclaimer": "This is not a substitute for professional medical advice."
}
```

## GitHub
https://github.com/msumathi-07/mediscan-symptom-analyzer

## DockerHub
https://hub.docker.com/r/sumathimadhavan/mediscan-symptom-analyzer