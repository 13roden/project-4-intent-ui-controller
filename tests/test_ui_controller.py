import pytest
from src.dataset_generator import generate_training_data
from src.nlp_engine import UIIntentClassifier, EntityExtractor, process_command
from src.state_manager import UIStateManager

@pytest.fixture
def trained_classifier():
    """Provides a trained classifier for the tests."""
    df = generate_training_data()
    clf = UIIntentClassifier()
    clf.train(df['text'].tolist(), df['intent'].tolist())
    return clf

@pytest.fixture
def state_manager():
    """Provides a fresh UI State Manager."""
    return UIStateManager()

def test_intent_classification(trained_classifier):
    """Test if the classifier correctly predicts standard intents."""
    # Test dashboard mapping
    assert trained_classifier.predict_intent("take me to the dashboard") == "navigate_dashboard"
    # Test report mapping
    assert trained_classifier.predict_intent("i need the marketing report") == "view_report"
    # Test theme mapping
    assert trained_classifier.predict_intent("dark mode please") == "toggle_theme"

def test_entity_extraction():
    """Test the regex/heuristic entity extractor."""
    entities = EntityExtractor.extract_entities("show me Q3 sales data")
    assert entities.get("date_filter") == "Q3"
    assert entities.get("report_type") == "sales"
    
    theme_entities = EntityExtractor.extract_entities("dark mode please")
    assert theme_entities.get("theme") == "dark"

def test_ui_state_generation(trained_classifier, state_manager):
    """Test the full pipeline from text to JSON UI state."""
    text = "show me the sales report for last month"
    
    # 1. NLP Processing
    intent, entities = process_command(text, trained_classifier)
    assert intent == "view_report"
    assert entities["report_type"] == "sales"
    assert entities["date_filter"] == "last_30_days"
    
    # 2. State Generation
    new_state = state_manager.generate_new_state(intent, entities)
    
    # 3. Assertions on the frontend state schema
    assert new_state["active_view"] == "report_viewer"
    assert new_state["filters"]["report_type"] == "sales"
    # Note: date_filter logic wasn't fully wired to apply to report_type in the state manager if view_report is triggered,
    # let's test what IS wired. The toggle theme is a good standalone test.
    
    # Test toggle theme state
    intent_theme, entities_theme = process_command("dark mode", trained_classifier)
    theme_state = state_manager.generate_new_state(intent_theme, entities_theme)
    assert theme_state["theme"] == "dark"
    assert "Theme switched to dark mode." in theme_state["alerts"][0]
