# =======================================
#   TEXT PREPROCESSING MODULE (Improved)
# =======================================

import re
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Required once:
# nltk.download('stopwords')
# nltk.download('wordnet')
# nltk.download('omw-1.4')


class TextPreprocessor:
    """
    Improved Preprocessing for Mental-Health Text Classification.
    Preserves psychologically meaningful tokens:
      - Negations ("not", "never")
      - First-person pronouns ("i", "me", "my")
      - Emotional and contextual hashtags (converted, not removed)
    """

    def __init__(self, df: pd.DataFrame, text_col: str = 'statement'):
        self.df = df
        self.text_col = text_col

        # Base stopword set
        base_sw = set(stopwords.words('english'))

        # Words to PRESERVE (do NOT remove)
        preserve = {"i", "me", "my", "mine", "myself", "not", "no", "never", "nothing"}

        # Final stopword set
        self.stop_words = base_sw - preserve

        self.lemmatizer = WordNetLemmatizer()

    def clean_text(self, text: str) -> str:
        if not isinstance(text, str):
            return ""

        # Convert hashtags → keep the word (e.g., "#sad" → "sad")
        text = re.sub(r"#(\w+)", r"\1", text)

        # Remove URLs and mentions
        text = re.sub(r"http\S+|www\S+|@\S+", "", text)

        # Keep only letters and spaces
        text = re.sub(r"[^a-zA-Z\s]", " ", text)

        text = text.lower()

        # Tokenize
        words = text.split()

        # Selective stopword removal
        words = [w for w in words if w not in self.stop_words]

        # Lemmatization
        words = [self.lemmatizer.lemmatize(w) for w in words]

        return " ".join(words)

    def preprocess(self):
        print(" Cleaning text data (with psychological preservation)...")
        self.df['clean_text'] = self.df[self.text_col].apply(self.clean_text)

        print(" Done. Sample cleaned rows:")
        print(self.df[['statement', 'clean_text']].head(5))

        return self.df
