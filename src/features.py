import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def fit_vectorizers(
    df: pd.DataFrame,
) -> tuple[TfidfVectorizer, TfidfVectorizer]:

    tfidf_word = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
    )

    tfidf_char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
    )

    corpus = pd.concat([
        df["query"].fillna(""),
        df["title"].fillna(""),
    ], ignore_index=True)

    tfidf_word.fit(corpus)
    tfidf_char.fit(corpus)

    del corpus

    return tfidf_word, tfidf_char


def add_text_features(
    full_df: pd.DataFrame,
    tfidf_word: TfidfVectorizer,
    tfidf_char: TfidfVectorizer,
    batch_size: int = 50_000,
) -> pd.DataFrame:

    text_features = [
        "tfidf_word_similarity",
        "tfidf_char_similarity",
        "common_words_count",
        "query_coverage",
    ]

    parts = []

    for start in range(0, len(full_df), batch_size):
        df = full_df.iloc[start:start + batch_size][["query", "title"]].copy()

        tfidf_query = df["query"].fillna("")
        tfidf_title = df["title"].fillna("")
        query_words = tfidf_query.str.lower().str.split().map(set)
        title_words = tfidf_title.str.lower().str.split().map(set)

        query_word = tfidf_word.transform(tfidf_query)
        title_word = tfidf_word.transform(tfidf_title)

        df["tfidf_word_similarity"] = (
            query_word.multiply(title_word).sum(axis=1).A1
        )

        query_char = tfidf_char.transform(tfidf_query)
        title_char = tfidf_char.transform(tfidf_title)

        df["tfidf_char_similarity"] = (
            query_char.multiply(title_char).sum(axis=1).A1
        )

        df["common_words_count"] = [
            len(q & t)
            for q, t in zip(query_words, title_words)
        ]

        df["query_coverage"] = (
                df["common_words_count"]
                / query_words.map(len).clip(lower=1)
        )

        parts.append(df[text_features])

    full_df[text_features] = pd.concat(parts)

    return full_df
