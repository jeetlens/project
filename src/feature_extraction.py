# =======================================
#   FEATURE EXTRACTION MODULE
# =======================================

import re
import numpy as np
from nltk.sentiment.vader import SentimentIntensityAnalyzer

vader = SentimentIntensityAnalyzer()

FIRST_PERSON = {"i", "me", "my", "mine", "myself"}
ABSOLUTIST = {"always","never","nothing","none","completely","totally","absolutely","entirely","forever"}
NEG_WORDS = {"sad","tired","hurt","empty","alone","worthless","hopeless","die","suicide","kill"}

class FeatureExtractor:

    def __init__(self, df):
        self.df = df

    def add_length_features(self):
        self.df['word_count'] = self.df['clean_text'].apply(lambda x: len(x.split()))
        return self

    def add_lexical_diversity(self):
        def diversity(text):
            words = text.split()
            return len(set(words)) / (len(words) + 1)
        self.df['lexical_diversity'] = self.df['clean_text'].apply(diversity)
        return self

    def add_psycholinguistic_features(self):
        def extract(text):
            words = text.split()
            wc = len(words) if len(words) > 0 else 1
            fp = sum(w in FIRST_PERSON for w in words) / wc
            ab = sum(w in ABSOLUTIST for w in words) / wc
            ne = sum(w in NEG_WORDS for w in words) / wc
            return fp, ab, ne

        self.df[['first_person_ratio', 'absolutist_ratio', 'neg_emotion_ratio']] = \
            self.df['clean_text'].apply(lambda x: extract(x)).tolist()

        return self

    def add_sentiment(self):
        self.df['vader_sentiment'] = self.df['clean_text'].apply(lambda x: vader.polarity_scores(x)['compound'])
        return self

    def run(self):
        return (self.add_length_features()
                    .add_lexical_diversity()
                    .add_psycholinguistic_features()
                    .add_sentiment()
                    .df)
