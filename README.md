# SentiScope - Review Sentiment Analyzer (NLP Mini Project)

Classifies reviews as **positive** or **negative**, with user login, a modern white/indigo UI, popups and an admin panel.

## Features
- Login / register with password hashing, show/hide password
- Analyze a review -> result popup with emoji, confidence meter and the words that influenced the result
- Upload a CSV (up to 500 reviews) and analyze all at once (`data/sample_upload.csv` is included)
- Dashboard: animated stats, sentiment split chart, last-7-days chart, search + filter, CSV export, delete review, clear history
- Admin panel: user list with review counts, delete user, delete all reviews
- Toast popups (success / error / info) and confirm popups before deleting
- Example buttons (positive / negative / mixed) on the Analyze page

## Folder structure
```
sentiment_project/
├── app.py                  # Flask web app (login, analyze, dashboard)
├── train_model.py          # trains and saves the model
├── requirements.txt
├── data/reviews.csv        # dataset (review, sentiment)
├── model/sentiment_model.pkl   # trained TF-IDF + Logistic Regression
├── templates/              # HTML pages
├── static/style.css
├── Sentiment_Colab.ipynb   # Colab notebook (small sample data)
└── Sentiment_IMDB_Kaggle_Colab.ipynb   # Colab notebook for the Kaggle IMDB 50K dataset
```

## How to run
1. Install Python 3.9+.
2. In this folder run: `pip install -r requirements.txt`
3. (Optional) retrain: `python train_model.py`
4. Start the app: `python app.py`
5. Open http://127.0.0.1:5000
6. Login as admin (`admin` / `admin123`) or register a new user.

## Roles
- **User:** analyze reviews, see own history and charts.
- **Admin:** sees all users' reviews and total user count.

## Using a real dataset
The included `data/reviews.csv` is a small sample (521 rows), so accuracy looks perfect.
For real results, replace it with a bigger dataset (IMDB, Amazon, Flipkart reviews)
keeping the two columns `review` and `sentiment` (positive/negative), then run `python train_model.py`.

## Kaggle dataset
IMDB Dataset of 50K Movie Reviews: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
Train it with `Sentiment_IMDB_Kaggle_Colab.ipynb`, then replace `model/sentiment_model.pkl` with the downloaded file.
Or save its `IMDB Dataset.csv` as `data/reviews.csv` and run `python train_model.py`.

No Kaggle token? Use `Sentiment_IMDB_NoToken_Colab.ipynb` (downloads the same IMDB 50K data from Hugging Face).
