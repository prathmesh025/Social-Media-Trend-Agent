"""
app.py
--------------------------------------------------------------------
Streamlit Dashboard for the Social Media Trend Monitoring Agent.

SIDEBAR PAGES:
    1. Home               -> Project description
    2. Dataset Preview     -> View News & Twitter datasets
    3. Sentiment Analysis  -> Train model, show accuracy & report
    4. Trend Detection     -> Show trending keywords from news
    5. Database Status     -> Create tables / insert data / show counts

RUN WITH:
    streamlit run app.py
--------------------------------------------------------------------
"""

import streamlit as st
import matplotlib.pyplot as plt

from src.data_collection import load_news_data, load_twitter_training, load_twitter_validation
from src.sentiment_analysis import train_sentiment_model
from src.trend_detection import trending_topics_to_dataframe
from src.database import create_tables, insert_news_data, insert_twitter_data, get_table_counts


# ------------------------------------------------------------------
# Page configuration (must be the first Streamlit command)
# ------------------------------------------------------------------
st.set_page_config(page_title="Social Media Trend Agent", layout="wide")


# ------------------------------------------------------------------
# Cached data-loading functions
# (st.cache_data avoids re-reading CSV files on every interaction)
# ------------------------------------------------------------------
@st.cache_data
def get_news_data():
    return load_news_data()


@st.cache_data
def get_twitter_data():
    train_df = load_twitter_training()
    val_df = load_twitter_validation()
    return train_df, val_df


@st.cache_resource
def get_sentiment_results(train_df, val_df):
    # st.cache_resource avoids retraining the ML model on every click
    return train_sentiment_model(train_df, val_df)


# ------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ------------------------------------------------------------------
st.sidebar.title("📊 Social Media Trend Agent")
page = st.sidebar.radio(
    "Navigate",
    ["Home", "Dataset Preview", "Sentiment Analysis", "Trend Detection", "Database Status"]
)


# ==================================================================
# PAGE 1: HOME
# ==================================================================
if page == "Home":
    st.title("Social Media Trend Monitoring Agent")
    st.markdown("""
    ### Project Overview
    This project is a **Social Media Trend Monitoring Agent** built using
    **Python, Streamlit, Machine Learning, and PostgreSQL**.

    **Key Features**
    - 🐦 **Sentiment Analysis** on Twitter data using TF-IDF + Logistic Regression
    - 📰 **Trend Detection** on News data using keyword frequency analysis
    - 🗄️ **PostgreSQL Storage** for processed records
    - 📈 **Interactive Dashboard** built with Streamlit

    **Datasets Used**
    - News Dataset (`title`, `source`) — used for trend detection
    - `twitter_training.csv` and `twitter_validation.csv` — used for sentiment analysis

    **How it works**
    1. Raw datasets are loaded and cleaned (`data_collection.py`, `preprocessing.py`)
    2. A Logistic Regression model is trained on tweet text to predict sentiment
       (`sentiment_analysis.py`)
    3. Trending keywords are extracted from news titles using word-frequency
       counting (`trend_detection.py`)
    4. Processed results are stored in PostgreSQL (`database.py`)
    5. Everything is visualized through this Streamlit dashboard (`app.py`)

    👈 Use the sidebar to explore each module of the application.
    """)


# ==================================================================
# PAGE 2: DATASET PREVIEW
# ==================================================================
elif page == "Dataset Preview":
    st.title("📂 Dataset Preview")

    st.subheader("News Dataset")
    try:
        news_df = get_news_data()
        st.write(f"Shape: {news_df.shape}")
        st.dataframe(news_df.head(20))
    except Exception as e:
        st.error(f"Could not load news dataset. Make sure 'news_dataset.csv' "
                 f"is present inside the data/ folder.\n\nDetails: {e}")

    st.subheader("Twitter Training Dataset")
    try:
        train_df, val_df = get_twitter_data()
        st.write(f"Training shape: {train_df.shape}")
        st.dataframe(train_df.head(20))

        st.subheader("Twitter Validation Dataset")
        st.write(f"Validation shape: {val_df.shape}")
        st.dataframe(val_df.head(20))
    except Exception as e:
        st.error(f"Could not load twitter datasets. Make sure "
                 f"'twitter_training.csv' and 'twitter_validation.csv' are "
                 f"present inside the data/ folder.\n\nDetails: {e}")


# ==================================================================
# PAGE 3: SENTIMENT ANALYSIS
# ==================================================================
elif page == "Sentiment Analysis":
    st.title("🐦 Sentiment Analysis")

    try:
        train_df, val_df = get_twitter_data()

        with st.spinner("Training sentiment model... please wait"):
            results = get_sentiment_results(train_df, val_df)

        st.success("Model trained successfully!")

        # ---- Show accuracy ----
        st.metric("Model Accuracy", f"{results['accuracy'] * 100:.2f}%")

        # ---- Show classification report ----
        st.subheader("Classification Report")
        st.text(results["report"])

        # ---- Show sentiment distribution graph ----
        st.subheader("Predicted Sentiment Distribution")
        sentiment_counts = results["predictions_df"]["predicted_sentiment"].value_counts()

        fig, ax = plt.subplots()
        ax.bar(sentiment_counts.index, sentiment_counts.values, color="skyblue")
        ax.set_xlabel("Sentiment")
        ax.set_ylabel("Count")
        ax.set_title("Distribution of Predicted Sentiments")
        st.pyplot(fig)

        # ---- Show sample predictions table ----
        st.subheader("Sample Predictions")
        st.dataframe(results["predictions_df"].head(20))

        # Save predictions in session state so the Database page can use them
        st.session_state["predictions_df"] = results["predictions_df"]

    except Exception as e:
        st.error(f"Sentiment analysis failed: {e}")


# ==================================================================
# PAGE 4: TREND DETECTION
# ==================================================================
elif page == "Trend Detection":
    st.title("📰 Trend Detection")

    try:
        news_df = get_news_data()
        top_n = st.slider("Number of top keywords to display", 5, 30, 15)

        trends_df = trending_topics_to_dataframe(news_df, top_n=top_n)

        st.subheader("Top Trending Keywords")
        st.dataframe(trends_df)

        st.subheader("Trending Keywords - Bar Chart")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(trends_df["keyword"], trends_df["frequency"], color="orange")
        ax.set_xlabel("Frequency")
        ax.set_ylabel("Keyword")
        ax.invert_yaxis()  # highest frequency keyword appears at the top
        ax.set_title("Top Trending Keywords from News Titles")
        st.pyplot(fig)

        # Save news_df in session state so the Database page can use it
        st.session_state["news_df"] = news_df

    except Exception as e:
        st.error(f"Trend detection failed: {e}")


# ==================================================================
# PAGE 5: DATABASE STATUS
# ==================================================================
elif page == "Database Status":
    st.title("🗄️ Database Status")

    st.markdown(
        "Use the buttons below to create tables and insert processed data "
        "into PostgreSQL. Make sure your database credentials in "
        "`src/database.py` are correct before proceeding."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("Create Tables"):
            success = create_tables()
            if success:
                st.success("Tables created (or already exist).")
            else:
                st.error("Failed to create tables. Check the PostgreSQL "
                          "connection settings in src/database.py")

    with col2:
        if st.button("Insert News Data"):
            news_df = get_news_data()
            success = insert_news_data(news_df)
            if success:
                st.success(f"Inserted {len(news_df)} news records.")
            else:
                st.error("Failed to insert news data.")

    with col3:
        if st.button("Insert Twitter Sentiment Data"):
            if "predictions_df" in st.session_state:
                success = insert_twitter_data(st.session_state["predictions_df"])
                if success:
                    st.success("Twitter sentiment data inserted.")
                else:
                    st.error("Failed to insert twitter data.")
            else:
                st.warning("Please visit the 'Sentiment Analysis' page first "
                           "to generate predictions before inserting them.")

    st.subheader("Current Record Counts")
    counts = get_table_counts()
    st.write(f"📰 News records stored: **{counts['news_data']}**")
    st.write(f"🐦 Twitter sentiment records stored: **{counts['twitter_sentiment']}**")
