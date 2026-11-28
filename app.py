
import streamlit as st
import pandas as pd
import re
import nltk
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from nltk.sentiment import SentimentIntensityAnalyzer

nltk.download("vader_lexicon", quiet=True)

st.set_page_config(
    page_title="PharmaSentiment",
    page_icon="💊",
    layout="wide"
)

st.title("💊 PharmaSentiment")
st.subheader(
    "Pharmaceutical Industry Sentiment Analysis"
)

st.write(
    "Analyse pharmaceutical feedback using "
    "TF-IDF, K-Means clustering and sentiment analysis."
)

uploaded_file = st.file_uploader(
    "Upload pharmaceutical reviews CSV",
    type=["csv"]
)

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\\S+", "", text)
    text = re.sub(r"[^a-z\\s]", "", text)
    text = re.sub(r"\\s+", " ", text)
    return text.strip()

def get_sentiment(score):
    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    return "Neutral"

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    if "review" not in df.columns:
        st.error("CSV must contain a 'review' column.")

    else:
        df = df.dropna(subset=["review"])
        df = df.drop_duplicates(subset=["review"])
        df["review"] = df["review"].astype(str)
        df["clean_review"] = df["review"].apply(clean_text)

        df = df[df["clean_review"].str.len() > 0]

        if len(df) < 3:
            st.error("Please upload at least 3 valid reviews.")

        else:
            vectorizer = TfidfVectorizer(
                stop_words="english",
                max_features=1000,
                ngram_range=(1, 2)
            )

            X = vectorizer.fit_transform(df["clean_review"])

            if X.nnz == 0:
                st.error("The uploaded reviews contain no usable text.")
                st.stop()

            k = min(3, len(df))

            kmeans = KMeans(
                n_clusters=k,
                random_state=42,
                n_init=10
            )

            df["cluster"] = kmeans.fit_predict(X)

            sia = SentimentIntensityAnalyzer()

            df["sentiment_score"] = df["review"].apply(
                lambda x: sia.polarity_scores(x)["compound"]
            )

            df["sentiment"] = df["sentiment_score"].apply(
                get_sentiment
            )

            summary = df.groupby("cluster").agg(
                average_score=("sentiment_score", "mean")
            )

            def cluster_name(score):
                if score >= 0.05:
                    return "Positive"
                elif score <= -0.05:
                    return "Negative"
                return "Neutral / Mixed"

            summary["cluster_sentiment"] = (
                summary["average_score"].apply(cluster_name)
            )

            df["cluster_sentiment"] = df["cluster"].map(
                summary["cluster_sentiment"]
            )

            st.success("Analysis completed successfully!")

            # KPI cards
            total = len(df)
            positive = (df["sentiment"] == "Positive").sum()
            negative = (df["sentiment"] == "Negative").sum()
            neutral = (df["sentiment"] == "Neutral").sum()

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Total Reviews", total)
            c2.metric("Positive", positive)
            c3.metric("Negative", negative)
            c4.metric("Neutral", neutral)

            st.divider()

            # Sentiment chart
            st.subheader("Sentiment Distribution")

            counts = df["sentiment"].value_counts()

            st.bar_chart(counts)

            # Pie chart
            st.subheader("Sentiment Percentage")

            fig, ax = plt.subplots()

            counts.plot(
                kind="pie",
                autopct="%1.1f%%",
                ax=ax
            )

            ax.set_ylabel("")
            st.pyplot(fig)
            plt.close(fig)

            # Clustering
            st.subheader("K-Means Cluster Distribution")

            st.bar_chart(df["cluster"].value_counts().sort_index())

            # Category analysis
            if "category" in df.columns:

                st.subheader("Category-wise Sentiment")

                category_table = pd.crosstab(
                    df["category"],
                    df["sentiment"]
                )

                st.dataframe(category_table)

                st.bar_chart(category_table)

            # Review table
            st.subheader("Detailed Review Analysis")

            st.dataframe(
                df[[
                    "review",
                    "cluster",
                    "cluster_sentiment",
                    "sentiment",
                    "sentiment_score"
                ]],
                use_container_width=True
            )

            # Download
            csv = df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Analysis Results",
                data=csv,
                file_name="pharma_sentiment_results.csv",
                mime="text/csv"
            )

else:
    st.info("Upload a CSV file to start the analysis.")

    st.write("Required CSV format:")

    st.code(
        "review,category\n"
        "Product quality is excellent,Quality\n"
        "Delivery was delayed,Delivery"
    )
