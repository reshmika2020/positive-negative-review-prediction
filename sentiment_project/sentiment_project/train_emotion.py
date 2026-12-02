"""Train the EMOTION model (joy, love, sadness, anger, fear, surprise) and save it to model/emotion_model.pkl
Dataset: data/emotion_reviews.csv with columns  review, emotion
Run:  python train_emotion.py
"""
import re
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


df = pd.read_csv("data/emotion_reviews.csv")
df["clean"] = df["review"].apply(clean_text)

X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["emotion"], test_size=0.2, random_state=42, stratify=df["emotion"])

model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=100000)),
    ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
])
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, pred), 4))
print(classification_report(y_test, pred))

joblib.dump(model, "model/emotion_model.pkl")
print("Saved model/emotion_model.pkl")
