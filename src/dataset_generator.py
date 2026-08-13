"""
dataset_generator.py

This module generates a synthetic training dataset mapping natural language
utterances to UI intents. This allows us to train our NLP engine without
needing external datasets.
"""

import pandas as pd
import random

def generate_training_data() -> pd.DataFrame:
    """
    Generates a DataFrame containing text utterances and their corresponding UI intent.
    We cover 4 core UI intents for this project:
    1. navigate_dashboard: Going to the main overview.
    2. view_report: Opening a specific analytics report.
    3. toggle_theme: Changing UI appearance (dark/light mode).
    4. filter_data: Applying date or category filters to the current view.
    """
    
    data = []
    
    # 1. navigate_dashboard
    dashboard_phrases = [
        "take me to the dashboard", "go home", "show the main screen",
        "open the dashboard", "navigate to home", "i want to see the overview",
        "return to dashboard", "main menu please", "show me my dashboard"
    ]
    for phrase in dashboard_phrases:
        data.append({"text": phrase, "intent": "navigate_dashboard"})
        
    # 2. view_report
    report_phrases = [
        "show me the sales report", "open the user analytics report",
        "i need to see the marketing report", "view the financial report",
        "pull up the conversion report", "show reports", "analytics report please"
    ]
    for phrase in report_phrases:
        data.append({"text": phrase, "intent": "view_report"})
        
    # 3. toggle_theme
    theme_phrases = [
        "switch to dark mode", "turn on light mode", "change theme to dark",
        "dark mode please", "make the screen lighter", "toggle dark mode",
        "i prefer light mode", "use the dark theme", "invert colors"
    ]
    for phrase in theme_phrases:
        data.append({"text": phrase, "intent": "toggle_theme"})
        
    # 4. filter_data
    filter_phrases = [
        "filter by last month", "show me data for Q3", "only show last week",
        "filter the chart for 2023", "apply the date filter", "show Q1 results",
        "just this year", "filter by recent"
    ]
    for phrase in filter_phrases:
        data.append({"text": phrase, "intent": "filter_data"})
        
    # Shuffle the dataset to ensure random distribution during training
    random.seed(42)
    random.shuffle(data)
    
    return pd.DataFrame(data)

if __name__ == "__main__":
    df = generate_training_data()
    print(f"Generated {len(df)} synthetic training samples.")
    print(df.head(10))
