"""Train the sentiment model and save it to model/sentiment_model.pkl
Run:  python train_model.py
Optional: python train_model.py --add-emotion-data
          (adds data/emotion_reviews.csv with joy/love = positive and sadness/anger/fear = negative,
           so sentiment and emotion predictions agree more often with the small sample data)
"""
import re
import sys
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)      # remove HTML tags like <br />
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


df = pd.read_csv("data/reviews.csv")
if "--add-emotion-data" in sys.argv:
    emo = pd.read_csv("data/emotion_reviews.csv")
    emo = emo[emo["emotion"] != "surprise"].copy()
    emo["sentiment"] = emo["emotion"].map(lambda e: "positive" if e in ("joy", "love") else "negative")
    df = pd.concat([df[["review", "sentiment"]], emo[["review", "sentiment"]]], ignore_index=True)
    print("Added emotion data, total rows:", len(df))
df["clean"] = df["review"].apply(clean_text)

X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["sentiment"], test_size=0.2, random_state=42, stratify=df["sentiment"]
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
    ("clf", LogisticRegression(max_iter=1000)),
])
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

joblib.dump(model, "model/sentiment_model.pkl")
print("Model saved to model/sentiment_model.pkl")
