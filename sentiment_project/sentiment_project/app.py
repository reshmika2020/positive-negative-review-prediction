"""SentiScope - Review Sentiment + Emotion Analyzer (Flask).
Predicts sentiment (positive/negative) AND emotion (joy, love, sadness, anger, fear, surprise).
Run:  python app.py   then open http://127.0.0.1:5000
Default admin login: admin / admin123
"""
import csv
import io
import re
import sqlite3
from collections import Counter
from datetime import datetime, timedelta, timezone
from functools import wraps

import joblib
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from flask import (Flask, Response, flash, g, redirect, render_template, request,
                   session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

app = Flask(__name__)
app.secret_key = "change-this-secret-key"
DB = "app.db"
MAX_BATCH = 500

EMOTIONS = {
    "joy":      {"emoji": "😊", "color": "#f59e0b"},
    "love":     {"emoji": "❤️", "color": "#ec4899"},
    "sadness":  {"emoji": "😢", "color": "#3b82f6"},
    "anger":    {"emoji": "😡", "color": "#ef4444"},
    "fear":     {"emoji": "😨", "color": "#8b5cf6"},
    "surprise": {"emoji": "😮", "color": "#14b8a6"},
}
# only used if model/sentiment_model.pkl is missing
EMOTION_TO_SENTIMENT = {"joy": "positive", "love": "positive", "surprise": "positive",
                        "sadness": "negative", "anger": "negative", "fear": "negative"}

emotion_model = joblib.load("model/emotion_model.pkl")
try:
    sentiment_model = joblib.load("model/sentiment_model.pkl")
except FileNotFoundError:
    sentiment_model = None


@app.context_processor
def inject_globals():
    return {"EMOTIONS": EMOTIONS}


# ---------------- database ----------------
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_):
    db = g.pop("db", None)
    if db:
        db.close()


def init_db():
    db = sqlite3.connect(DB)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user');
        CREATE TABLE IF NOT EXISTS reviews(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            text TEXT NOT NULL,
            sentiment TEXT NOT NULL,
            confidence REAL NOT NULL,
            emotion TEXT DEFAULT '',
            emotion_conf REAL DEFAULT 0,
            created TEXT DEFAULT CURRENT_TIMESTAMP);
    """)
    # upgrade an older database that has no emotion columns
    cols = [r[1] for r in db.execute("PRAGMA table_info(reviews)")]
    if "emotion" not in cols:
        db.execute("ALTER TABLE reviews ADD COLUMN emotion TEXT DEFAULT ''")
    if "emotion_conf" not in cols:
        db.execute("ALTER TABLE reviews ADD COLUMN emotion_conf REAL DEFAULT 0")
    if not db.execute("SELECT 1 FROM users WHERE username='admin'").fetchone():
        db.execute("INSERT INTO users(username,password,role) VALUES(?,?,?)",
                   ("admin", generate_password_hash("admin123"), "admin"))
    db.commit()
    db.close()


# ---------------- NLP helpers ----------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)      # remove HTML tags like <br />
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def analyze(texts):
    """Predict sentiment + emotion for a list of texts."""
    cleaned = [clean_text(t) for t in texts]
    e_probs = emotion_model.predict_proba(cleaned)
    e_classes = list(emotion_model.classes_)
    if sentiment_model is not None:
        s_labels = sentiment_model.predict(cleaned)
        s_conf = sentiment_model.predict_proba(cleaned).max(axis=1)
    out = []
    for i, c in enumerate(cleaned):
        idx = int(e_probs[i].argmax())
        emo = e_classes[idx]
        emo_conf = round(float(e_probs[i][idx]) * 100, 1)
        if sentiment_model is not None:
            sent, sent_conf = str(s_labels[i]), round(float(s_conf[i]) * 100, 1)
        else:
            sent, sent_conf = EMOTION_TO_SENTIMENT.get(emo, "positive"), emo_conf
        out.append({"cleaned": c, "sentiment": sent, "sent_conf": sent_conf,
                    "emotion": emo, "emo_conf": emo_conf,
                    "probs": [(e_classes[j], float(e_probs[i][j])) for j in range(len(e_classes))]})
    return out


def explain(model, cleaned, target, top=8):
    """Words that pushed the prediction towards `target` (TF-IDF + LogisticRegression pipeline)."""
    try:
        tfidf, clf = model.named_steps["tfidf"], model.named_steps["clf"]
        vec = tfidf.transform([cleaned])
        names = tfidf.get_feature_names_out()
        classes = list(clf.classes_)
        if len(classes) == 2:
            coef = clf.coef_[0] if target == classes[1] else -clf.coef_[0]
        else:
            coef = clf.coef_[classes.index(target)]
        items = [(names[i], float(vec[0, i] * coef[i])) for i in vec.nonzero()[1]]
        # keep single meaningful words only (skip bigrams and filler words like "the", "am")
        items = [x for x in items if " " not in x[0] and x[0] not in ENGLISH_STOP_WORDS]
        items = sorted([x for x in items if x[1] > 0], key=lambda x: -x[1])
        return [w for w, _ in items[:top]]
    except Exception:
        return []


def save_reviews(rows):
    """rows: list of (text, analysis_dict)"""
    get_db().executemany(
        "INSERT INTO reviews(user_id,text,sentiment,confidence,emotion,emotion_conf) VALUES(?,?,?,?,?,?)",
        [(session["user_id"], t, a["sentiment"], a["sent_conf"], a["emotion"], a["emo_conf"]) for t, a in rows])
    get_db().commit()


# ---------------- auth helpers ----------------
def login_required(f):
    @wraps(f)
    def wrapper(*a, **kw):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return f(*a, **kw)
    return wrapper


def admin_required(f):
    @wraps(f)
    @login_required
    def wrapper(*a, **kw):
        if session.get("role") != "admin":
            flash("Admin access only.", "error")
            return redirect(url_for("predict"))
        return f(*a, **kw)
    return wrapper


def fetch_reviews(sentiment="all", emotion="all", q="", limit=None):
    is_admin = session["role"] == "admin"
    sql = ("SELECT r.id, r.text, r.sentiment, r.confidence, r.emotion, r.emotion_conf, r.created, u.username "
           "FROM reviews r JOIN users u ON u.id=r.user_id WHERE 1=1")
    args = []
    if not is_admin:
        sql += " AND r.user_id=?"
        args.append(session["user_id"])
    if sentiment in ("positive", "negative"):
        sql += " AND r.sentiment=?"
        args.append(sentiment)
    if emotion in EMOTIONS:
        sql += " AND r.emotion=?"
        args.append(emotion)
    if q:
        sql += " AND r.text LIKE ?"
        args.append(f"%{q}%")
    sql += " ORDER BY r.id DESC"
    if limit:
        sql += f" LIMIT {int(limit)}"
    return get_db().execute(sql, args).fetchall()


# ---------------- routes: auth ----------------
@app.route("/")
def home():
    return redirect(url_for("predict" if "user_id" in session else "login"))


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"]
        if len(username) < 3 or len(password) < 4:
            flash("Username needs 3+ characters and password 4+ characters.", "error")
        else:
            try:
                get_db().execute("INSERT INTO users(username,password) VALUES(?,?)",
                                 (username, generate_password_hash(password)))
                get_db().commit()
                flash("Account created! Please log in.", "success")
                return redirect(url_for("login"))
            except sqlite3.IntegrityError:
                flash("That username is already taken.", "error")
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        user = get_db().execute("SELECT * FROM users WHERE username=?",
                                (request.form["username"].strip(),)).fetchone()
        if user and check_password_hash(user["password"], request.form["password"]):
            session.update(user_id=user["id"], username=user["username"], role=user["role"])
            flash(f"Welcome back, {user['username']}!", "success")
            return redirect(url_for("predict"))
        flash("Invalid username or password.", "error")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("login"))


# ---------------- routes: analyze ----------------
@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    result = None
    if request.method == "POST":
        text = request.form["review"].strip()
        if text:
            a = analyze([text])[0]
            save_reviews([(text, a)])
            probs = sorted(a["probs"], key=lambda x: -x[1])
            result = {"text": text, "sentiment": a["sentiment"], "sent_conf": a["sent_conf"],
                      "emotion": a["emotion"], "emo_conf": a["emo_conf"],
                      "bars": [{"emotion": e, "pct": round(p * 100, 1)} for e, p in probs],
                      "words": explain(emotion_model, a["cleaned"], a["emotion"])}
    return render_template("predict.html", result=result)


@app.route("/batch", methods=["POST"])
@login_required
def batch():
    file = request.files.get("file")
    if not file or not file.filename.lower().endswith(".csv"):
        flash("Please choose a .csv file.", "error")
        return redirect(url_for("predict"))
    raw = file.read().decode("utf-8", errors="replace")
    try:
        df = pd.read_csv(io.StringIO(raw))
        col = "review" if "review" in df.columns else df.columns[0]
        texts = [str(t).strip() for t in df[col].dropna().tolist() if str(t).strip()]
    except Exception:
        # messy CSV (e.g. unquoted commas): treat every line as one review
        lines = [ln.strip().strip('"') for ln in raw.splitlines() if ln.strip()]
        texts = lines[1:] if lines and lines[0].lower() == "review" else lines
    texts = texts[:MAX_BATCH]
    if not texts:
        flash("The CSV has no reviews.", "error")
        return redirect(url_for("predict"))
    results = analyze(texts)
    save_reviews(list(zip(texts, results)))
    top = Counter(r["emotion"] for r in results).most_common(1)[0][0]
    flash(f"Analyzed {len(texts)} reviews. Most common emotion: {EMOTIONS[top]['emoji']} {top}.", "success")
    return redirect(url_for("dashboard"))


# ---------------- routes: dashboard ----------------
@app.route("/dashboard")
@login_required
def dashboard():
    sentiment = request.args.get("sentiment", "all")
    emotion = request.args.get("emotion", "all")
    q = request.args.get("q", "").strip()
    everything = fetch_reviews()
    total = len(everything)
    pos = sum(1 for r in everything if r["sentiment"] == "positive")
    neg = total - pos
    avg_conf = round(sum(r["confidence"] for r in everything) / total, 1) if total else 0

    emo_counts = Counter(r["emotion"] for r in everything if r["emotion"] in EMOTIONS)
    top_emotion = emo_counts.most_common(1)[0][0] if emo_counts else None

    days = [(datetime.now(timezone.utc) - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(6, -1, -1)]
    trend = {d: Counter() for d in days}
    for r in everything:
        d = (r["created"] or "")[:10]
        if d in trend and r["emotion"] in EMOTIONS:
            trend[d][r["emotion"]] += 1
    chart = {"days": [d[5:] for d in days],
             "emotions": list(EMOTIONS.keys()),
             "colors": [v["color"] for v in EMOTIONS.values()],
             "emo_split": [emo_counts.get(e, 0) for e in EMOTIONS],
             "series": {e: [trend[d][e] for d in days] for e in EMOTIONS},
             "split": [pos, neg]}

    rows = fetch_reviews(sentiment, emotion, q, limit=100)
    users = get_db().execute("SELECT COUNT(*) FROM users").fetchone()[0] if session["role"] == "admin" else None
    return render_template("dashboard.html", rows=rows, total=total, pos=pos, neg=neg,
                           avg_conf=avg_conf, chart=chart, users=users, top_emotion=top_emotion,
                           sentiment=sentiment, emotion=emotion, q=q, is_admin=session["role"] == "admin")


@app.route("/export")
@login_required
def export():
    rows = fetch_reviews(request.args.get("sentiment", "all"), request.args.get("emotion", "all"),
                         request.args.get("q", "").strip())
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["user", "review", "sentiment", "sentiment_confidence", "emotion", "emotion_confidence", "date"])
    for r in rows:
        w.writerow([r["username"], r["text"], r["sentiment"], r["confidence"],
                    r["emotion"], r["emotion_conf"], r["created"]])
    return Response(out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=reviews_export.csv"})


@app.route("/delete_review/<int:rid>", methods=["POST"])
@login_required
def delete_review(rid):
    if session["role"] == "admin":
        get_db().execute("DELETE FROM reviews WHERE id=?", (rid,))
    else:
        get_db().execute("DELETE FROM reviews WHERE id=? AND user_id=?", (rid, session["user_id"]))
    get_db().commit()
    flash("Review deleted.", "info")
    return redirect(request.referrer or url_for("dashboard"))


@app.route("/clear_history", methods=["POST"])
@login_required
def clear_history():
    get_db().execute("DELETE FROM reviews WHERE user_id=?", (session["user_id"],))
    get_db().commit()
    flash("Your review history was cleared.", "info")
    return redirect(url_for("dashboard"))


# ---------------- routes: admin ----------------
@app.route("/admin")
@admin_required
def admin():
    db = get_db()
    users = db.execute("""
        SELECT u.id, u.username, u.role, COUNT(r.id) AS n,
               COALESCE(SUM(r.sentiment='positive'),0) AS pos,
               COALESCE(SUM(r.sentiment='negative'),0) AS neg
        FROM users u LEFT JOIN reviews r ON r.user_id=u.id
        GROUP BY u.id ORDER BY u.id""").fetchall()
    per_user = {}
    for r in db.execute("SELECT user_id, emotion, COUNT(*) c FROM reviews WHERE emotion!='' GROUP BY user_id, emotion"):
        per_user.setdefault(r["user_id"], Counter())[r["emotion"]] = r["c"]
    top_by_user = {uid: c.most_common(1)[0][0] for uid, c in per_user.items()}
    overall = Counter()
    for c in per_user.values():
        overall.update(c)
    total = db.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
    chart = {"emotions": list(EMOTIONS.keys()), "colors": [v["color"] for v in EMOTIONS.values()],
             "counts": [overall.get(e, 0) for e in EMOTIONS]}
    return render_template("admin.html", users=users, total=total, top_by_user=top_by_user, chart=chart)


@app.route("/admin/delete_user/<int:uid>", methods=["POST"])
@admin_required
def delete_user(uid):
    user = get_db().execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
    if not user or user["role"] == "admin":
        flash("That user cannot be deleted.", "error")
    else:
        get_db().execute("DELETE FROM reviews WHERE user_id=?", (uid,))
        get_db().execute("DELETE FROM users WHERE id=?", (uid,))
        get_db().commit()
        flash(f"User '{user['username']}' and their reviews were deleted.", "info")
    return redirect(url_for("admin"))


@app.route("/admin/clear_all", methods=["POST"])
@admin_required
def clear_all():
    get_db().execute("DELETE FROM reviews")
    get_db().commit()
    flash("All reviews were deleted.", "info")
    return redirect(url_for("admin"))


if __name__ == "__main__":
    init_db()
    app.run(debug=True)
