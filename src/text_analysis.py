# ========================
# TEXT EDA WITH CLINICAL LINGUISTIC FEATURES
# ========================

# --- Import necessary libraries ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from collections import Counter
from abc import abstractmethod, ABC

from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
stop_words = set(stopwords.words('english'))

# Initialize VADER sentiment tool
vader = SentimentIntensityAnalyzer()

# ============================
# Lexicons for psychological feature extraction
# ============================

FIRST_PERSON_PRONOUNS = {"i", "me", "my", "mine", "myself"}

ABSOLUTIST_WORDS = {
    "always", "never", "completely", "entirely", "nothing", "none",
    "totally", "forever", "absolutely", "every", "must", "perfect"
}

NEGATIVE_EMOTION_WORDS = {
    "sad", "angry", "upset", "hurt", "tired", "empty", "scared", "alone",
    "worthless", "pointless", "hopeless", "hate", "die", "suicide", "kill"
}


# ============================
# Base Abstract Class
# ============================
class TextAnalyzerStrategy(ABC):
    def __init__(self, df: pd.DataFrame):
        self.df = df

    @abstractmethod
    def analyze(self):
        pass


# ============================
# Main Text Analyzer Class
# ============================
class TextAnalyzer(TextAnalyzerStrategy):

    def analyze(self):
        print("Running: Text Length Metrics")
        self.text_len_word_count()

        print("\nRunning: Linguistic Psychological Feature Extraction")
        self.psycholinguistic_features()

        print("\nRunning: Lexical Diversity")
        self.lexical_diversity()

        print("\nRunning: Sentiment Analysis")
        self.sentiment_analysis()

        print("\nRunning: Top Words per Class")
        self.top_words_per_class()

        print("\nRunning: Class Summary")
        self.class_summary()

        return self.df



    # ======================================================
    # 1. LENGTH METRICS
    # ======================================================
    def text_len_word_count(self):
        df = self.df

        df['char_count'] = df['statement'].astype(str).apply(len)
        df['word_count'] = df['statement'].astype(str).apply(lambda x: len(x.split()))
        df['avg_word_length'] = df['statement'].astype(str).apply(
            lambda x: np.mean([len(w) for w in x.split()]) if len(x.split()) > 0 else 0
        )

        print(df[['char_count', 'word_count', 'avg_word_length']].describe())


    # ======================================================
    # 2. KEY PSYCHOLOGICAL LINGUISTIC MARKERS
    # ======================================================
    def psycholinguistic_features(self):
        df = self.df

        def extract_features(text):
            words = re.findall(r'\b[a-zA-Z]{2,}\b', text.lower())
            wc = len(words) if len(words) > 0 else 1

            fp = sum(1 for w in words if w in FIRST_PERSON_PRONOUNS) / wc
            ab = sum(1 for w in words if w in ABSOLUTIST_WORDS) / wc
            ne = sum(1 for w in words if w in NEGATIVE_EMOTION_WORDS) / wc

            return pd.Series([fp, ab, ne])

        df[['first_person_ratio', 'absolutist_ratio', 'neg_emotion_ratio']] = \
            df['statement'].astype(str).apply(extract_features)

        print(df[['first_person_ratio', 'absolutist_ratio', 'neg_emotion_ratio']].describe())


    # ======================================================
    # 3. SENTIMENT (VADER)
    # ======================================================
    def sentiment_analysis(self):
        df = self.df
        df['vader_sentiment'] = df['statement'].astype(str).apply(lambda x: vader.polarity_scores(x)['compound'])
        print(df['vader_sentiment'].describe())


    # ======================================================
    # 4. TOP WORDS PER CLASS
    # ======================================================
    def top_words_per_class(self, n=10):
        df = self.df

        def get_words(corpus):
            words = []
            for text in corpus:
                for word in re.findall(r'\b[a-zA-Z]{2,}\b', str(text).lower()):
                    if word not in stop_words:
                        words.append(word)
            return Counter(words).most_common(n)

        for category in df['status'].unique():
            print(f"\n--- Top {n} Words for '{category}' ---")
            print(get_words(df[df['status'] == category]['statement']))


    # ======================================================
    # 5. LEXICAL DIVERSITY
    # ======================================================

    def lexical_diversity(self):
        df = self.df

        def diversity(text):
            words = re.findall(r'\b[a-zA-Z]{2,}\b', text.lower())
            return len(set(words)) / (len(words) + 1)

        df['lexical_diversity'] = df['statement'].astype(str).apply(diversity)

        print(df['lexical_diversity'].describe())


    # ======================================================
    # 5. CLASS SUMMARY
    # ======================================================
    def class_summary(self):
        df = self.df
        summary = df.groupby('status')[
            ['char_count','word_count','avg_word_length',
             'first_person_ratio','absolutist_ratio','neg_emotion_ratio','vader_sentiment']
        ].mean().round(3)

        print("\n--- Class-wise Linguistic Feature Summary ---")
        print(summary)



'''
Purpose of each feature is structural and psychological.

1. char_count / word_count
Measures length of expression. Distressed users talk more, explain more, and vent more. Normal users produce shorter, functional text. Length becomes a behavioral marker of emotional load.

2. avg_word_length
Detects simplification vs elaboration in language. Depressive cognition often leads to simpler, repetitive vocabulary. Anxious text stays more varied but fragmented.

3. lexical_diversity
= unique_words / total_words.
Low values indicate repetitive cognition loops → rumination and fixation (common in depression).
Higher values indicate branching thought and cognitive spread.

4. first_person_ratio
= frequency("I","me","my") / total words.
Depression shifts attention inward → self-referential focus.
Anxiety spreads attention outward → external threat scanning.

5. absolutist_ratio
= frequency of words like always / never / completely / nothing.
Marks cognitive distortion and rigid emotional interpretation.
Suicidal ideation correlates with absolutist thinking spikes.

6. neg_emotion_ratio
= frequency of negative emotional terms.
Direct measure of emotional valence intensity.
Depression and suicidal classes consistently show elevated density of negative emotional vocabulary.

7. vader_sentiment
Compound sentiment polarity.
Captures overall emotional direction (negative vs neutral vs positive).
Normal baseline stays around neutral-positive. Depressed + suicidal shift negative.
'''