import pickle
import numpy as np
import os

# Fix: use absolute path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "symptom_model.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

def predict_disease(symptoms: str):
    proba = model.predict_proba([symptoms])[0]
    classes = model.classes_
    import numpy as np
    sorted_indices = np.argsort(proba)[::-1]
    top3 = []
    for i in sorted_indices[:3]:
        top3.append({
            "disease": classes[i],
            "confidence": round(float(proba[i]) * 100, 2)
        })
    return top3