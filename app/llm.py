import os
from groq import Groq

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

def generate_report(symptoms: str, predictions: list) -> str:
    top = predictions[0]
    others = [p["disease"] for p in predictions[1:]]

    prompt = f"""
You are a clinical AI assistant. A patient reported the following symptoms:
"{symptoms}"

A disease prediction model returned:
- Primary condition: {top['disease']} (Confidence: {top['confidence']}%)
- Other possibilities: {', '.join(others)}

Generate a structured clinical report in this exact format:

Predicted Condition: [condition name]
Confidence: [{top['confidence']}%]

Clinical Summary:
[2-3 sentence plain-English explanation of the condition]

Possible Causes:
- [cause 1]
- [cause 2]
- [cause 3]

Severity Level: [Mild / Moderate / Severe]

Recommended Actions:
- [action 1]
- [action 2]
- [action 3]

When to See a Doctor:
- [warning sign 1]
- [warning sign 2]
- [warning sign 3]

Note: This is not a medical diagnosis. Please consult a qualified doctor for professional medical advice.
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4
    )
    return response.choices[0].message.content