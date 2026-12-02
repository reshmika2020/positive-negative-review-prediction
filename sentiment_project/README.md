# SentiScope - Review Sentiment + Emotion Analyzer (NLP Mini Project)

Predicts the **sentiment** (positive / negative) and the **emotion** (joy, love, sadness, anger, fear, surprise) of a review.
Flask web app with login, user dashboard, admin panel, CSV upload, popups and charts.

## Folder structure
```
sentiment_project/
├── app.py                         # Flask app
├── train_model.py                 # trains the SENTIMENT model  -> model/sentiment_model.pkl
├── train_emotion.py               # trains the EMOTION model    -> model/emotion_model.pkl
├── requirements.txt
├── data/
│   ├── reviews.csv                # small sample sentiment data (review, sentiment)
│   ├── emotion_reviews.csv        # small sample emotion data (review, emotion)
│   └── sample_upload.csv          # try this on the Analyze page
├── model/                         # sentiment_model.pkl + emotion_model.pkl
├── templates/  static/
├── Emotion_Colab.ipynb            # Colab: emotion model (dair-ai/emotion, no token)
├── Sentiment_IMDB_NoToken_Colab.ipynb   # Colab: sentiment model (IMDB 50K, no token)
├── Sentiment_IMDB_Kaggle_Colab.ipynb    # same, using the Kaggle API
└── Sentiment_Colab.ipynb          # Colab: sentiment on the small sample data
```

## Features
- Login / register with hashed passwords
- Analyze a review -> popup with the emotion emoji, sentiment, confidence for all 6 emotions and the words that pointed to the emotion
- Upload a CSV (up to 500 reviews): sentiment + emotion predicted for every row
- Dashboard: stats, top emotion, sentiment split, emotion distribution, emotions over the last 7 days, search + sentiment/emotion filters, CSV export, delete review, clear history
- Admin panel: emotion overview for all users, user list with top emotion, delete user, delete all reviews
- Toast popups and confirm popups

## How to run
```
python -m venv venv
venv\Scripts\activate          (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000 and log in as `admin` / `admin123` (or register a user).
An old `app.db` from the previous version is upgraded automatically.

## Using real models (recommended)
The included models are trained on SMALL SAMPLE data I generated, so their 100% accuracy is not real.
1. Open `Emotion_Colab.ipynb` in Google Colab, run all cells, download `emotion_model.pkl`, put it in `model/`.
2. Open `Sentiment_IMDB_NoToken_Colab.ipynb`, run all cells, download `sentiment_model.pkl`, put it in `model/`.
3. Restart `python app.py`.
If `model/sentiment_model.pkl` is missing, the app derives sentiment from the emotion (joy/love/surprise = positive, sadness/anger/fear = negative).

Or train on your own computer: save a real dataset as `data/emotion_reviews.csv` (columns `review`, `emotion`) and run `python train_emotion.py`.

## Note
The emotion dataset (tweets) and the sentiment dataset (movie reviews) are different, so the two predictions can occasionally disagree (for example "Sadness" with "positive"). This is normal for two separate models.
