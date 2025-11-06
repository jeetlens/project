# =======================================
#   TEXT PREPROCESSING MODULE (Step 1)
# =======================================

import re
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK resources (only first time)
# nltk.download('stopwords')
# nltk.download('wordnet')
# nltk.download('omw-1.4')


class TextPreprocessor:
    """
    Cleans raw text data for machine learning models.
    Steps:
      1. Lowercasing
      2. Removing URLs, mentions, hashtags, digits, and punctuation
      3. Removing stopwords
      4. Lemmatizing words (convert to base form)
    """

    def __init__(self, df: pd.DataFrame, text_col: str = 'statement'):
        self.df = df
        self.text_col = text_col
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()

    # ---------- Core cleaning method ----------
    def clean_text(self, text: str) -> str:
        """Applies regex-based and word-level cleaning."""
        if not isinstance(text, str):
            return ""

        # Remove URLs, mentions, hashtags
        text = re.sub(r"http\S+|www\S+|@\S+|#\S+", "", text)

        # Keep only letters (remove digits & punctuation)
        text = re.sub(r"[^a-zA-Z\s]", "", text)

        # Lowercase
        text = text.lower()

        # Tokenize & remove stopwords
        words = [w for w in text.split() if w not in self.stop_words]

        # Lemmatize (convert to base form)
        lemmatized = [self.lemmatizer.lemmatize(w) for w in words]

        return " ".join(lemmatized)

    # ---------- Batch processing ----------
    def preprocess(self):
        """Applies cleaning to the entire DataFrame column."""
        print(" Cleaning text data...")
        self.df['clean_text'] = self.df[self.text_col].apply(self.clean_text)

        print(" Text cleaning complete. Sample cleaned text:")
        print(self.df[['statement', 'clean_text']].head(5))

        return self.df
