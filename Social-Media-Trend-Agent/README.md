# Social-Media-Trend-Agent

A **Social Media Trend Monitoring Agent** built with **Python, Streamlit, Machine Learning, and PostgreSQL**.

This project was built for **CDAC Mid Evaluation** purposes — it is intentionally kept simple and modular, with no authentication, deployment, or Docker setup.

---

## 📌 Project Description

The agent performs two core analytical tasks and stores the results in a PostgreSQL database, all viewable through an interactive Streamlit dashboard:

1. **Sentiment Analysis** — Classifies tweets as Positive / Negative / Neutral / Irrelevant using a TF-IDF + Logistic Regression model trained on the Twitter dataset.
2. **Trend Detection** — Identifies the most frequently occurring keywords (trending topics) from news article titles using word-frequency analysis.
3. **Database Storage** — Processed news records and predicted tweet sentiments are stored in PostgreSQL tables.
4. **Dashboard** — A Streamlit web app lets you preview datasets, run the analysis, view charts, and check database record counts.

---

## 📁 Folder Structure

```
Social-Media-Trend-Agent/
│
├── data/                       # Place all CSV datasets here
│   ├── news_dataset.csv
│   ├── twitter_training.csv
│   └── twitter_validation.csv
│
├── notebooks/                  # (optional) Jupyter notebooks for experimentation
│
├── src/                        # All core logic, modularized
│   ├── __init__.py
│   ├── data_collection.py      # Loads datasets, handles missing values
│   ├── preprocessing.py        # Text cleaning (lowercase, stopwords, etc.)
│   ├── sentiment_analysis.py   # TF-IDF + Logistic Regression sentiment model
│   ├── trend_detection.py      # Keyword frequency-based trend detection
│   └── database.py             # PostgreSQL connection & table operations
│
├── app.py                      # Streamlit dashboard (entry point)
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation (this file)
└── documents/                  # (optional) Reports, diagrams, evaluation docs
```

---

## 📊 Dataset Details

### 1. News Dataset (`data/news_dataset.csv`)
Used for **trend detection**. Required columns:

| Column | Description                  |
|--------|-------------------------------|
| title  | The headline/title of the news article |
| source | The publisher/source of the article     |

### 2. Twitter Datasets (`twitter_training.csv`, `twitter_validation.csv`)
Used for **sentiment analysis**. Based on the standard Kaggle "Twitter Entity Sentiment Analysis" dataset format (no header row), with 4 columns:

| Column    | Description                          |
|-----------|---------------------------------------|
| id        | Tweet ID                              |
| entity    | Topic/entity the tweet refers to      |
| sentiment | Label: Positive / Negative / Neutral / Irrelevant |
| text      | The raw tweet text                    |

> Place all three CSV files inside the `data/` folder before running the app.
> If your news dataset has a different filename, update `NEWS_FILE` in
> `src/data_collection.py` or pass the path directly to `load_news_data()`.

---

## 🗄️ PostgreSQL Setup Instructions

1. **Install PostgreSQL** (if not already installed):
   - Windows/Mac: download from https://www.postgresql.org/download/
   - Linux: `sudo apt install postgresql postgresql-contrib`

2. **Start the PostgreSQL service** and open `psql` or pgAdmin.

3. **Create the database** used by this project:
   ```sql
   CREATE DATABASE social_media_trend_db;
   ```

4. **Update credentials** in `src/database.py` to match your local setup:
   ```python
   DB_CONFIG = {
       "host": "localhost",
       "port": "5432",
       "database": "social_media_trend_db",
       "user": "postgres",
       "password": "your_password"   # <-- change this
   }
   ```

5. The required tables (`news_data` and `twitter_sentiment`) are created
   automatically by the app — just click **"Create Tables"** on the
   **Database Status** page, or run:
   ```bash
   python -m src.database
   ```

---

## ⚙️ Installation Commands

```bash
# 1. Clone / unzip the project, then move into the project folder
cd Social-Media-Trend-Agent

# 2. (Recommended) Create a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux

# 3. Install all dependencies
pip install -r requirements.txt

# 4. Download NLTK stopwords (only needed once)
python -c "import nltk; nltk.download('stopwords')"
```

---

## ▶️ How to Run

Make sure your datasets are placed inside the `data/` folder and PostgreSQL
is running with the correct credentials set in `src/database.py`, then run:

```bash
streamlit run app.py
```

The app will open in your browser (usually at `http://localhost:8501`).

### Dashboard Pages
- **Home** — Project overview
- **Dataset Preview** — View raw News & Twitter datasets
- **Sentiment Analysis** — Train the model, view accuracy, classification report & sentiment distribution chart
- **Trend Detection** — View top trending keywords & bar chart
- **Database Status** — Create tables, insert processed data, and view stored record counts

---

## 🛠️ Tech Stack

| Component        | Technology                          |
|-------------------|---------------------------------------|
| Language          | Python 3.x                           |
| Dashboard         | Streamlit                             |
| ML Model          | TF-IDF Vectorizer + Logistic Regression (scikit-learn) |
| Text Preprocessing| NLTK (stopwords removal)              |
| Visualization     | Matplotlib                            |
| Database          | PostgreSQL (via psycopg2)             |

---

## 📝 Notes

- This is an educational/evaluation project — no authentication, Docker, or
  cloud deployment has been added, as per project scope.
- The Logistic Regression model can easily be swapped with `MultinomialNB`
  in `src/sentiment_analysis.py` if needed.
- All code is modular and commented section-by-section for clarity during
  evaluation/demo.
