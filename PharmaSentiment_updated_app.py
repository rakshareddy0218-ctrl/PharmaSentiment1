import re
from collections import Counter

import matplotlib.pyplot as plt
import nltk
import pandas as pd
import streamlit as st
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

try:
    from wordcloud import WordCloud
    WORDCLOUD_AVAILABLE = True
except ImportError:
    WORDCLOUD_AVAILABLE = False


st.set_page_config(
    page_title="PharmaSentiment",
    page_icon="💊",
    layout="wide"
)

st.title("💊 PharmaSentiment")
st.subheader("Pharmaceutical Industry Sentiment Analysis")
st.write(
    "Analyse pharmaceutical feedback using TF-IDF, K-Means clustering "
    "and VADER sentiment analysis."
)

st.info(
    "Upload a CSV containing a 'review' column. A 'category' column is "
    "recommended for pharmaceutical category comparisons."
)

uploaded_file = st.file_uploader(
    "Upload pharmaceutical reviews CSV",
    type=["csv"]
)


def clean_text(text):
    """Basic text cleaning for TF-IDF."""
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def get_sentiment(score):
    if score >= 0.05:
        return "Positive"
    if score <= -0.05:
        return "Negative"
    return "Neutral"


def most_common_words(text, number=10):
    words = re.findall(r"\b[a-zA-Z]{3,}\b", str(text).lower())
    ignored = {
        "the", "and", "for", "with", "was", "were", "are", "this",
        "that", "but", "not", "have", "has", "had", "from", "they",
        "them", "you", "your", "very", "its", "into", "about"
    }
    words = [word for word in words if word not in ignored]
    return Counter(words).most_common(number)


if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as error:
        st.error(f"Could not read the CSV file: {error}")
        st.stop()

    if "review" not in df.columns:
        st.error(
            "Your CSV must contain a column named 'review'. "
            "Rename your review-text column to 'review' and upload again."
        )
        st.stop()

    # Keep a clean copy and prepare optional category values.
    df = df.dropna(subset=["review"]).copy()
    df["review"] = df["review"].astype(str).str.strip()
    df = df[df["review"] != ""]
    df = df.drop_duplicates(subset=["review"]).reset_index(drop=True)

    if "category" not in df.columns:
        df["category"] = "Unspecified"
    else:
        df["category"] = df["category"].fillna("Unspecified").astype(str)

    df["clean_review"] = df["review"].apply(clean_text)
    df = df[df["clean_review"].str.len() > 0].reset_index(drop=True)

    st.subheader("Dataset overview")
    st.write(f"Usable reviews after cleaning: **{len(df):,}**")
    st.write("Columns:", ", ".join(map(str, df.columns)))

    with st.expander("Preview uploaded dataset"):
        st.dataframe(df.head(10), use_container_width=True)

    if len(df) < 3:
        st.error("Please upload at least 3 valid, non-empty reviews.")
        st.stop()

    # TF-IDF vectorization
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=2000,
        ngram_range=(1, 2)
    )

    try:
        X = vectorizer.fit_transform(df["clean_review"])
    except ValueError:
        st.error("The reviews do not contain enough usable words for TF-IDF.")
        st.stop()

    if X.nnz == 0:
        st.error("The uploaded reviews contain no usable text.")
        st.stop()

    # Sentiment analysis
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)

    sia = SentimentIntensityAnalyzer()
    df["sentiment_score"] = df["review"].apply(
        lambda review: sia.polarity_scores(review)["compound"]
    )
    df["sentiment"] = df["sentiment_score"].apply(get_sentiment)

    # K-Means settings
    max_clusters = min(8, len(df) - 1)
    default_clusters = min(3, max_clusters)

    selected_k = st.sidebar.slider(
        "Number of K-Means clusters",
        min_value=2,
        max_value=max_clusters,
        value=default_clusters
    )

    kmeans = KMeans(
        n_clusters=selected_k,
        random_state=42,
        n_init=10
    )
    df["cluster"] = kmeans.fit_predict(X)

    # Give each cluster a descriptive sentiment summary.
    cluster_summary = df.groupby("cluster")["sentiment_score"].mean()

    def cluster_name(score):
        if score >= 0.05:
            return "Mostly Positive"
        if score <= -0.05:
            return "Mostly Negative"
        return "Neutral / Mixed"

    cluster_labels = cluster_summary.apply(cluster_name)
    df["cluster_sentiment"] = df["cluster"].map(cluster_labels)

    st.success("Analysis completed successfully!")

    # KPI cards
    total = len(df)
    positive = int((df["sentiment"] == "Positive").sum())
    negative = int((df["sentiment"] == "Negative").sum())
    neutral = int((df["sentiment"] == "Neutral").sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Reviews", f"{total:,}")
    c2.metric("Positive", f"{positive:,}")
    c3.metric("Negative", f"{negative:,}")
    c4.metric("Neutral", f"{neutral:,}")

    st.divider()

    # Sentiment charts
    st.subheader("Sentiment Distribution")
    sentiment_counts = (
        df["sentiment"]
        .value_counts()
        .reindex(["Positive", "Negative", "Neutral"], fill_value=0)
    )
    st.bar_chart(sentiment_counts)

    st.subheader("Sentiment Percentage")
    fig, ax = plt.subplots(figsize=(6, 4))
    sentiment_counts[sentiment_counts > 0].plot(
        kind="pie",
        autopct="%1.1f%%",
        ax=ax
    )
    ax.set_ylabel("")
    st.pyplot(fig)
    plt.close(fig)

    # K-Means cluster distribution
    st.subheader("K-Means Cluster Distribution")
    cluster_counts = df["cluster"].value_counts().sort_index()
    st.bar_chart(cluster_counts)

    st.subheader("Cluster Summary")
    summary_table = df.groupby("cluster").agg(
        review_count=("review", "count"),
        average_sentiment_score=("sentiment_score", "mean")
    )
    summary_table["cluster_sentiment"] = cluster_labels
    st.dataframe(summary_table, use_container_width=True)

    # Elbow method
    st.subheader("Elbow Method")
    st.caption(
        "The elbow graph helps compare cluster counts. Look for the point "
        "where the reduction in inertia starts slowing down."
    )
    elbow_ks = list(range(2, min(9, len(df))))
    inertias = []

    for candidate_k in elbow_ks:
        candidate_model = KMeans(
            n_clusters=candidate_k,
            random_state=42,
            n_init=10
        )
        candidate_model.fit(X)
        inertias.append(candidate_model.inertia_)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(elbow_ks, inertias, marker="o")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Inertia")
    ax.set_title("K-Means Elbow Method")
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)

    # Silhouette score for selected K
    st.subheader("Silhouette Score")
    if X.shape[0] > 1 and len(set(df["cluster"])) > 1:
        sample_size = min(2000, X.shape[0])
        score = silhouette_score(
            X,
            df["cluster"],
            sample_size=sample_size if sample_size < X.shape[0] else None,
            random_state=42
        )
        st.metric("Silhouette Score for selected K", f"{score:.3f}")
        st.caption(
            "A higher score generally indicates better-separated clusters. "
            "Use this together with the elbow graph and review the clusters."
        )

    # Category-wise sentiment
    st.subheader("Category-wise Sentiment")
    category_table = pd.crosstab(df["category"], df["sentiment"])
    st.dataframe(category_table, use_container_width=True)
    st.bar_chart(category_table)

    # Word cloud
    st.subheader("Pharmaceutical Review Word Cloud")
    all_reviews = " ".join(df["clean_review"].astype(str))

    if WORDCLOUD_AVAILABLE and all_reviews.strip():
        wordcloud = WordCloud(
            width=1000,
            height=450,
            background_color="white",
            stopwords=set(WordCloud().stopwords)
        ).generate(all_reviews)

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.imshow(wordcloud, interpolation="bilinear")
        ax.axis("off")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.warning(
            "WordCloud is not installed. Add 'wordcloud' to "
            "requirements.txt and redeploy the app."
        )

    # Common positive and negative words
    st.subheader("Common Positive and Negative Words")
    positive_text = " ".join(
        df.loc[df["sentiment"] == "Positive", "clean_review"].astype(str)
    )
    negative_text = " ".join(
        df.loc[df["sentiment"] == "Negative", "clean_review"].astype(str)
    )

    word_col1, word_col2 = st.columns(2)
    with word_col1:
        st.write("**Positive review keywords**")
        st.dataframe(
            pd.DataFrame(
                most_common_words(positive_text),
                columns=["Word", "Frequency"]
            ),
            use_container_width=True
        )

    with word_col2:
        st.write("**Negative review keywords**")
        st.dataframe(
            pd.DataFrame(
                most_common_words(negative_text),
                columns=["Word", "Frequency"]
            ),
            use_container_width=True
        )

    # Detailed review table
    st.subheader("Detailed Review Analysis")
    display_columns = [
        "review",
        "category",
        "cluster",
        "cluster_sentiment",
        "sentiment",
        "sentiment_score"
    ]
    st.dataframe(df[display_columns], use_container_width=True)

    # Download analysed data
    st.subheader("Download Analysis Results")
    csv_data = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Analysis as CSV",
        data=csv_data,
        file_name="pharma_sentiment_results.csv",
        mime="text/csv"
    )

    st.caption(
        "Academic project note: VADER provides general-purpose text "
        "sentiment estimates. It is not a medical safety classifier and "
        "does not establish whether a medicine is clinically effective "
        "or safe."
    )

else:
    st.info("Upload a CSV file to start the analysis.")
    st.write("Required CSV format:")
    st.code(
        "review,category\n"
        "The medicine was helpful,Effectiveness\n"
        "The package arrived damaged,Packaging\n"
        "The product was difficult to find,Availability"
    )
