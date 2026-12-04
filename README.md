# Positive/Negative Review Prediction

A web application that analyzes a review and predicts whether its sentiment is **positive** or **negative**. It includes user registration and login, a review analysis page, and a dashboard that shows the results.

## Features

- User registration and login
- Sentiment analysis of any review text (positive / negative)
- Dashboard to view analysis results
- Model trained on the IMDB movie reviews dataset
- Colab notebooks included for training the model

## Screenshots

### Register
![Register](Register.png)

### Login
![Login](Login.png)

### Dashboard
![Dashboard](Dashboard.png)

### Analyze Page
![Analyze Page](Analyze%20Page.png)

### Positive Prediction
![Positive](Positive.png)

### Negative Prediction
![Negative](Negative.png)

## Tech Stack

- **Language:** Python
- **Backend:** Flask
- **Database:** SQLite
- **Machine Learning / NLP:** scikit-learn, NLTK (text preprocessing)
- **Frontend:** HTML, CSS (Flask templates)

## Project Structure

```
positive-negative-review-prediction/
├── app.py                              # Flask web application
├── train_model.py                      # Script to train the sentiment model
├── requirements.txt                    # Python dependencies
├── app.db                              # SQLite database (users and results)
├── templates/                          # HTML pages
├── static/                             # CSS, JS and images
├── Sentiment_Colab.ipynb               # Colab notebook for training
├── Sentiment_IMDB_Kaggle_Colab.ipynb   # Colab notebook using the Kaggle IMDB dataset
├── Sentiment_IMDB_NoToken_Colab.ipynb  # Colab notebook (no Kaggle token needed)
└── *.png                               # Screenshots used in this README
```

## Installation and Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/reshmika2020/positive-negative-review-prediction.git
   cd positive-negative-review-prediction
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv

   # Windows
   venv\Scripts\activate

   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Train the model** (only if no trained model file is present)
   ```bash
   python train_model.py
   ```

5. **Run the application**
   ```bash
   python app.py
   ```

6. **Open in your browser**
   ```
   http://127.0.0.1:5000
   ```

## How to Use

1. Register a new account.
2. Log in with your username and password.
3. Go to the **Analyze** page and type or paste a review.
4. Click **Analyze** to see whether the review is positive or negative.
5. Open the **Dashboard** to view your results.

## Model Training

The sentiment model is trained on the IMDB movie reviews dataset. Steps:

1. Clean the text (lowercase, remove punctuation and stop words)
2. Convert the text to numerical features (TF-IDF)
3. Train a classifier to predict positive or negative sentiment
4. Save the trained model for use in the web app

You can also train the model online using the Colab notebooks in this repository.

## Future Improvements

- Add neutral sentiment and emotion prediction (joy, sadness, anger, etc.)
- Support analysis of many reviews at once from a CSV file
- Add charts of sentiment trends on the dashboard
- Deploy the app online

## Author

**reshmika2020**
GitHub: [@reshmika2020](https://github.com/reshmika2020)
