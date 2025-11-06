# ========================
# TEXT EDA WITH SENTIMENT ANALYSIS
# ========================

# --- Import necessary libraries ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import string
from collections import Counter
from abc import abstractmethod, ABC
from textblob import TextBlob   # for calculating sentiment polarity
from nltk.corpus import stopwords
stop_words = set(stopwords.words('english'))

# ============================
# Base Abstract Class (for flexibility)
# ============================
class TextAnalyzerStrategy(ABC):
    """Abstract class — allows multiple types of analyzers (e.g., Text, Image, Hashtag)."""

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
        """Runs all analysis steps sequentially."""
        print("Running: Text Length & Word Count Analysis")
        self.text_len_word_count()

        print("\nRunning: Punctuation & Uppercase Analysis")
        self.punctuation_analysis()

        print("\nRunning: Lexical Diversity Analysis")
        self.lexical_diversity_analysis()

        print("\nRunning: Sentiment Analysis")
        self.sentiment_analysis()

        print("\nRunning: Top Words per Class")
        self.top_words_per_class()

        print("\nRunning: Sentence-Level Analysis")
        self.sentence_level_analysis()

        print("\nRunning: Feature Correlation")
        self.feature_correlation()

        print("\nRunning: Class Summary")
        self.class_summary()

    # ======================================================
    # 1️ TEXT LENGTH AND WORD COUNT
    # ======================================================
    def text_len_word_count(self):
        df = self.df

        # Character count: total number of characters in each statement
        df['char_count'] = df['statement'].astype(str).apply(len)

        # Word count: total words in each statement
        df['word_count'] = df['statement'].astype(str).apply(lambda x: len(x.split()))

        # Average word length: sum of lengths of all words / total number of words
        df['avg_word_length'] = df['statement'].astype(str).apply(
            lambda x: np.mean([len(w) for w in x.split()]) if len(x.split()) > 0 else 0
        )

        # Display basic descriptive statistics for these features
        print(df[['char_count', 'word_count', 'avg_word_length']].describe())

        # --- Plot 1: Distribution of word counts ---
        plt.figure(figsize=(10, 5))
        sns.histplot(df['word_count'], bins=60, kde=True)
        plt.title("Distribution of Word Count per Post")
        plt.xlabel("Word Count")
        plt.ylabel("Frequency")
        plt.show()

        # --- Plot 2: Word count variation by mental health status ---
        plt.figure(figsize=(10, 5))
        sns.boxplot(data=df, x='status', y='word_count')
        plt.title("Word Count by Status")
        plt.show()

    # ======================================================
    # 2️ PUNCTUATION & UPPERCASE USAGE
    # ======================================================
    def punctuation_analysis(self):
        df = self.df

        # Count number of punctuation marks in each text
        def count_punctuations(text):
            return len([c for c in text if c in string.punctuation])

        df['punct_count'] = df['statement'].astype(str).apply(count_punctuations)

        # Uppercase ratio = proportion of uppercase letters in total text length
        df['upper_case_ratio'] = df['statement'].astype(str).apply(
            lambda x: sum(1 for c in x if c.isupper()) / len(x) if len(x) > 0 else 0
        )

        print("\n--- Punctuation and Uppercase Analysis ---")
        print(df[['punct_count', 'upper_case_ratio']].describe())

        # Plot punctuation usage distribution
        plt.figure(figsize=(10, 4))
        sns.histplot(df['punct_count'], bins=40, kde=True, color='orange')
        plt.title("Punctuation Usage Distribution")
        plt.show()

    # ======================================================
    # 3️ LEXICAL DIVERSITY
    # ======================================================
    def lexical_diversity_analysis(self):
        df = self.df

        # Lexical diversity = unique words / total words
        def lexical_diversity(text):
            words = re.findall(r'\b\w+\b', text.lower())  # extract all words
            return len(set(words)) / len(words) if len(words) > 0 else 0

        # Apply lexical diversity calculation for each statement
        df['lexical_diversity'] = df['statement'].astype(str).apply(lexical_diversity)

        # Boxplot to visualize diversity differences among classes
        plt.figure(figsize=(10, 5))
        sns.boxplot(data=df, x='status', y='lexical_diversity', palette='viridis')
        plt.title("Lexical Diversity by Status")
        plt.show()

    # ======================================================
    # 4️ SENTIMENT ANALYSIS 
    # ======================================================
    def sentiment_analysis(self):
        df = self.df

        # Calculate sentiment polarity using TextBlob
        # Range: -1 (very negative) to +1 (very positive)
        df['sentiment_polarity'] = df['statement'].astype(str).apply(
            lambda x: TextBlob(x).sentiment.polarity
        )

        # Display summary statistics for sentiment polarity
        print("\n--- Sentiment Polarity Summary ---")
        print(df['sentiment_polarity'].describe())

        # --- Plot 1: Overall sentiment distribution ---
        plt.figure(figsize=(10, 5))
        sns.histplot(df['sentiment_polarity'], bins=40, kde=True, color='purple')
        plt.title("Sentiment Polarity Distribution")
        plt.xlabel("Sentiment Polarity (-1 = Negative, +1 = Positive)")
        plt.show()

        # --- Plot 2: Sentiment by class (e.g., normal vs depressed) ---
        plt.figure(figsize=(10, 5))
        sns.boxplot(data=df, x='status', y='sentiment_polarity', palette='coolwarm')
        plt.title("Sentiment Polarity by Status")
        plt.show()

    # ======================================================
    # 5️ MOST COMMON WORDS PER CLASS
    # ======================================================
    def top_words_per_class(self, n=10):
        df = self.df

        #Clean and extract top words excluding stopwords and single characters
        def get_top_n_words(corpus, n=None):
            words = []
            for text in corpus:
                if isinstance(text, str):
                    # Extract only words (alphabetic)
                    for word in re.findall(r'\b[a-zA-Z]{2,}\b', text.lower()):
                        if word not in stop_words:  # Remove stopwords
                            words.append(word)
            counter = Counter(words)
            return counter.most_common(n)

        # Loop through each class/category
        for category in df['status'].unique():
            print(f"\n--- Top {n} Words for '{category}' ---")
            top_words = get_top_n_words(df[df['status'] == category]['statement'], n)

            # Print the top words
            for word, freq in top_words:
                print(f"  {word}: {freq}")

    # ======================================================
    # 6️ SENTENCE-LEVEL ANALYSIS
    # ======================================================
    def sentence_level_analysis(self):
        df = self.df

        # Count number of sentences (split by '.', '!', or '?')
        df['sentence_count'] = df['statement'].astype(str).apply(
            lambda x: len(re.split(r'[.!?]+', x)) if isinstance(x, str) else 0
        )

        # Average sentence length = total words / total sentences
        df['avg_sentence_length'] = df['word_count'] / df['sentence_count'].replace(0, np.nan)

        # Plot distribution of average sentence length
        plt.figure(figsize=(10, 5))
        sns.histplot(df['avg_sentence_length'].dropna(), bins=40, kde=True, color='green')
        plt.title("Average Sentence Length Distribution")
        plt.show()

    # ======================================================
    # 7️ FEATURE CORRELATION HEATMAP
    # ======================================================
    def feature_correlation(self):
        df = self.df

        # Select numerical columns for correlation
        corr_matrix = df[
            ['char_count', 'word_count', 'avg_word_length',
             'punct_count', 'lexical_diversity', 'sentiment_polarity']
        ].corr()

        # Heatmap to visualize correlation between features
        plt.figure(figsize=(8, 6))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')
        plt.title("Feature Correlation Heatmap")
        plt.show()

    # ======================================================
    # 8️ CLASS-WISE SUMMARY TABLE
    # ======================================================
    def class_summary(self):
        df = self.df

        # Group data by status and calculate mean values of selected features
        class_summary = df.groupby('status')[
            ['char_count', 'word_count', 'avg_word_length',
             'lexical_diversity', 'sentiment_polarity']
        ].mean().round(2)

        print("\n--- Class-wise Text Statistics ---")
        print(class_summary)
