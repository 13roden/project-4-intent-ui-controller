"""
nlp_engine.py

Contains the AI architecture for predicting UI intents from natural language.
Instead of a heavy LLM, we use a fast, lightweight scikit-learn pipeline
(TF-IDF + Logistic Regression) which is ideal for structured UI command spaces.
We also include a simple heuristic entity extractor for identifying targets
like "dark" or "light" mode, or specific reports.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import re
from typing import Dict, Any, Tuple

class UIIntentClassifier:
    def __init__(self):
        """Initializes the lightweight NLP pipeline."""
        # Using a simple TF-IDF and Logistic Regression for fast, reliable classification
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
            ('clf', LogisticRegression(random_state=42, class_weight='balanced'))
        ])
        self.is_trained = False
        
    def train(self, X: list[str], y: list[str]):
        """Trains the pipeline on the provided utterances and intents."""
        self.pipeline.fit(X, y)
        self.is_trained = True
        
    def predict_intent(self, text: str) -> str:
        """Predicts the UI intent for a given natural language string."""
        if not self.is_trained:
            raise ValueError("Classifier must be trained before predicting.")
        
        # Predict the intent
        prediction = self.pipeline.predict([text])[0]
        return prediction


class EntityExtractor:
    """
    A lightweight entity extractor using heuristics and regex to pull
    specific variables out of the text (e.g., date ranges, themes, reports).
    """
    @staticmethod
    def extract_entities(text: str) -> Dict[str, Any]:
        text_lower = text.lower()
        entities = {}
        
        # 1. Extract Theme
        if "dark" in text_lower:
            entities["theme"] = "dark"
        elif "light" in text_lower:
            entities["theme"] = "light"
            
        # 2. Extract Report Type
        if "sales" in text_lower:
            entities["report_type"] = "sales"
        elif "marketing" in text_lower:
            entities["report_type"] = "marketing"
        elif "conversion" in text_lower:
            entities["report_type"] = "conversion"
            
        # 3. Extract Timeframe/Date Filters
        if "q1" in text_lower:
            entities["date_filter"] = "Q1"
        elif "q2" in text_lower:
            entities["date_filter"] = "Q2"
        elif "q3" in text_lower:
            entities["date_filter"] = "Q3"
        elif "q4" in text_lower:
            entities["date_filter"] = "Q4"
        elif "last month" in text_lower:
            entities["date_filter"] = "last_30_days"
        elif "last week" in text_lower:
            entities["date_filter"] = "last_7_days"
        elif "year" in text_lower:
            entities["date_filter"] = "ytd"
            
        return entities


def process_command(text: str, classifier: UIIntentClassifier) -> Tuple[str, Dict[str, Any]]:
    """
    Orchestrates the NLP pipeline: predicts intent and extracts entities.
    Returns a tuple of (intent_string, entities_dictionary).
    """
    intent = classifier.predict_intent(text)
    entities = EntityExtractor.extract_entities(text)
    return intent, entities
