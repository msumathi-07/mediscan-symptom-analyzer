import pickle
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Real symptom-disease training data
training_data = [
    # Influenza
    ("fever headache body ache fatigue chills muscle pain", "Influenza"),
    ("high fever severe headache fatigue body pain", "Influenza"),
    ("sudden fever chills sweating headache fatigue", "Influenza"),
    ("fever muscle ache tiredness headache cold", "Influenza"),
    ("body ache fever fatigue weakness headache", "Influenza"),

    # Common Cold
    ("cough sore throat runny nose sneezing congestion", "Common Cold"),
    ("runny nose sneezing mild fever sore throat", "Common Cold"),
    ("blocked nose cough sore throat cold", "Common Cold"),
    ("sneezing runny nose congestion mild cough", "Common Cold"),
    ("sore throat cough runny nose watery eyes", "Common Cold"),

    # Gastroenteritis
    ("stomach pain nausea vomiting diarrhea cramps", "Gastroenteritis"),
    ("vomiting stomach ache loose motion nausea", "Gastroenteritis"),
    ("diarrhea nausea stomach pain dehydration", "Gastroenteritis"),
    ("nausea vomiting stomach cramps loose stool", "Gastroenteritis"),
    ("abdominal pain vomiting diarrhea weakness", "Gastroenteritis"),

    # Migraine
    ("severe headache nausea light sensitivity throbbing", "Migraine"),
    ("pulsating headache vision disturbance nausea", "Migraine"),
    ("one sided headache light sensitivity nausea vomiting", "Migraine"),
    ("throbbing head pain sensitivity to light sound", "Migraine"),
    ("severe head pain nausea dizziness light sensitivity", "Migraine"),

    # Dengue
    ("high fever rash joint pain eye pain weakness", "Dengue Fever"),
    ("fever rash bleeding joint pain headache", "Dengue Fever"),
    ("sudden high fever severe joint pain rash", "Dengue Fever"),
    ("fever headache pain behind eyes rash dengue", "Dengue Fever"),
    ("high fever chills rash muscle joint pain", "Dengue Fever"),

    # COVID-19
    ("loss of smell loss of taste dry cough fever", "COVID-19"),
    ("dry cough shortness of breath fever fatigue", "COVID-19"),
    ("breathlessness chest pain fever loss of taste", "COVID-19"),
    ("loss of smell fever dry cough body ache", "COVID-19"),
    ("fatigue fever cough difficulty breathing", "COVID-19"),

    # Typhoid
    ("prolonged fever weakness abdominal pain loss of appetite", "Typhoid"),
    ("sustained fever stomach pain weakness constipation", "Typhoid"),
    ("high fever abdominal discomfort fatigue headache", "Typhoid"),
    ("fever weakness loss of appetite stomach ache", "Typhoid"),
    ("continuous fever headache abdominal pain nausea", "Typhoid"),

    # Allergic Rhinitis
    ("sneezing watery eyes itchy nose runny nose allergy", "Allergic Rhinitis"),
    ("itchy eyes runny nose sneezing dust allergy", "Allergic Rhinitis"),
    ("watery eyes sneezing nasal congestion allergy", "Allergic Rhinitis"),
    ("itchy throat sneezing runny nose allergic", "Allergic Rhinitis"),
    ("persistent sneezing itchy nose watery eyes", "Allergic Rhinitis"),
]

symptoms = [d[0] for d in training_data]
labels = [d[1] for d in training_data]

# Train real ML model
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", LogisticRegression(max_iter=1000))
])

model.fit(symptoms, labels)

# Save model
with open("symptom_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained and saved as symptom_model.pkl")
print("Test prediction:", model.predict(["fever headache fatigue body ache"]))