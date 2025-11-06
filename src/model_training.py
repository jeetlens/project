# =======================================
#   MODEL TRAINING MODULE (CLASS-BASED + SAVE)
# =======================================

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight

from feature_extraction import FeatureExtractor
from text_preprocessing import TextPreprocessor
from text_vectorization import TextVectorizer

import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

class ModelTrainer:
    """
    Handles:
      - Preprocessing
      - Vectorization + Feature Fusion
      - Class Weight Calculation
      - Cross-validation model selection
      - Final training and evaluation
    """
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.best_model = None
        self.model_name = None

    def prepare_data(self):
        """
        Runs TextPreprocessor + TextVectorizer + Train/Test split.
        Stores X_train, X_test, y_train, y_test.
        """

        pre = TextPreprocessor(self.df, text_col='statement')
        df_clean = pre.preprocess()
        df_clean = FeatureExtractor(df_clean).run()

        vec = TextVectorizer(df_clean, text_col='clean_text')
        vec.vectorize_text(max_features=5000, ngram_range=(1, 2))

        X = vec.add_extra_features(feature_cols=[
            'word_count',
            'lexical_diversity',
            'first_person_ratio',
            'absolutist_ratio',
            'neg_emotion_ratio',
            'vader_sentiment'
        ])

        y = df_clean['status']

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

    def compute_class_weights(self):
        classes = sorted(self.y_train.unique())
        weights = compute_class_weight(class_weight='balanced', classes=classes, y=self.y_train)
        return {c: w for c, w in zip(classes, weights)}

    def cross_validate_models(self):
        class_weights = self.compute_class_weights()

        lr = LogisticRegression(max_iter=5000, class_weight=class_weights)
        svm = LinearSVC(class_weight=class_weights)

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        print("\nRunning Cross-Validation (Logistic Regression)...")
        lr_cv = cross_val_score(
            lr, self.X_train, self.y_train,
            scoring='f1_macro', cv=skf,
            verbose=3, n_jobs=-1
        ).mean()

        print("\nRunning Cross-Validation (SVM)...")
        svm_cv = cross_val_score(
            svm, self.X_train, self.y_train,
            scoring='f1_macro', cv=skf,
            verbose=3, n_jobs=-1
        ).mean()

        print(f"\nLR Avg F1-macro:  {lr_cv:.4f}")
        print(f"SVM Avg F1-macro: {svm_cv:.4f}")

        if svm_cv > lr_cv:
            self.best_model = svm
            self.model_name = "svm_model.pkl"
        else:
            self.best_model = lr
            self.model_name = "logistic_model.pkl"


    def train_final(self):
        """
        Train selected model on full training set.
        """
        self.best_model.fit(self.X_train, self.y_train)

    def evaluate(self):
        """
        Evaluate on held-out test set.
        """
        preds = self.best_model.predict(self.X_test)
        return {
            "f1_macro": f1_score(self.y_test, preds, average='macro'),
            "report": classification_report(self.y_test, preds)
        }

    def save_model(self, path="saved_models"):
        import os, joblib
        os.makedirs(path, exist_ok=True)
        filepath = os.path.join(path, self.model_name)
        joblib.dump(self.best_model, filepath)
        print(f"[+] Model saved to {filepath}")


    def load_model(self, filepath: str):
        self.best_model = joblib.load(filepath)
        print(f"Loaded model from {filepath}")
