# =======================================
#  TEXT FEATURE EXTRACTION MODULE 
# =======================================

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack


class TextVectorizer:
    """
    Converts cleaned text into numerical features using TF-IDF.
    Optionally fuses handcrafted numerical features for richer representation.
    """

    def __init__(self, df: pd.DataFrame, text_col: str = 'clean_text'):
        self.df = df
        self.text_col = text_col
        self.vectorizer = None
        self.X_text = None
        self.feature_names = []

    def vectorize_text(self, max_features: int = 5000, ngram_range: tuple = (1, 2)):
        """Generates TF-IDF vectors from cleaned text."""
        print(" Creating TF-IDF features...")

        # Initialize vectorizer
        self.vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)

        # Fit + transform the text
        self.X_text = self.vectorizer.fit_transform(self.df[self.text_col])
        self.feature_names = self.vectorizer.get_feature_names_out()

        print(f" TF-IDF complete: {self.X_text.shape[0]} samples × {self.X_text.shape[1]} features.")
        return self.X_text

    def add_extra_features(self, feature_cols=None):
        """
        Concatenates extra numeric features (e.g., sentiment, word_count, lexical_diversity)
        with TF-IDF text features.
        """
        if feature_cols is None:
            feature_cols = [
                'word_count',
                'lexical_diversity',
                'first_person_ratio',
                'absolutist_ratio',
                'neg_emotion_ratio',
                'vader_sentiment'
            ]

        print(f" Adding extra features: {feature_cols}")

        # Extract numeric feature values
        X_extra = self.df[feature_cols].fillna(0).values

        # Combine sparse TF-IDF matrix with dense numeric array
        X_combined = hstack([self.X_text, X_extra])

        print(f" Combined feature shape: {X_combined.shape}")
        return X_combined
