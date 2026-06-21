"""
trend_detection.py
--------------------------------------------------------------------
PURPOSE:
    Detects trending topics/keywords from the News dataset by analyzing
    word frequency in news titles.

    PIPELINE:
        1. Clean each news title (lowercase, remove punctuation/urls/numbers)
        2. Remove stopwords
        3. Tokenize the cleaned title into individual words
        4. Count word frequencies across ALL titles using Counter
        5. Return the top N most frequent keywords (the "trends")
--------------------------------------------------------------------
"""

import pandas as pd
from collections import Counter

from src.preprocessing import clean_text_pipeline


# ==================================================================
# MAIN FUNCTION: Extract top trending keywords
# ==================================================================
def extract_trending_topics(news_df: pd.DataFrame, title_col: str = "title", top_n: int = 15):
    """
    Extract the top N trending keywords from news titles.

    Parameters
    ----------
    news_df   : pd.DataFrame containing a column with news titles
    title_col : name of the column containing the news titles
    top_n     : number of top keywords to return

    Returns
    -------
    list of tuples -> [(keyword, frequency), (keyword, frequency), ...]
    """
    all_words = []

    for title in news_df[title_col].astype(str):
        # Clean the title: lowercase, remove urls/punctuation/numbers/stopwords
        cleaned = clean_text_pipeline(title)

        # Tokenize into words
        words = cleaned.split()

        # Ignore very short words (length <= 2) since they add noise (e.g. "to", "in")
        words = [w for w in words if len(w) > 2]

        all_words.extend(words)

    # Count frequency of every word using Counter
    word_counts = Counter(all_words)

    # Get the top N most common keywords
    top_keywords = word_counts.most_common(top_n)

    return top_keywords


# ==================================================================
# HELPER: Convert trending topics into a DataFrame
# (useful for displaying tables / bar charts in Streamlit)
# ==================================================================
def trending_topics_to_dataframe(news_df: pd.DataFrame, title_col: str = "title", top_n: int = 15) -> pd.DataFrame:
    """
    Same as extract_trending_topics() but returns the result as a
    pandas DataFrame with columns: ['keyword', 'frequency'].
    """
    top_keywords = extract_trending_topics(news_df, title_col, top_n)
    df = pd.DataFrame(top_keywords, columns=["keyword", "frequency"])
    return df


# ==================================================================
# Quick manual test
# ==================================================================
if __name__ == "__main__":
    from src.data_collection import load_news_data

    news_data = load_news_data()
    trends = trending_topics_to_dataframe(news_data, top_n=10)
    print(trends)
