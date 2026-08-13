"""
state_manager.py

The UX Bridge. This module takes the predicted NLP intent and entities
and translates them into a strict JSON-serializable dictionary representing
the new state of the frontend UI.
"""

from typing import Dict, Any

class UIStateManager:
    def __init__(self):
        """
        Initializes the default UI state. This mimics the state management
        layer of a frontend framework like React or Vue.
        """
        self.current_state = {
            "active_view": "home",
            "theme": "light",
            "filters": {
                "date_range": "all_time",
                "report_type": None
            },
            "alerts": []
        }
        
    def generate_new_state(self, intent: str, entities: Dict[str, Any]) -> Dict[str, Any]:
        """
        Takes the NLP predictions and maps them to concrete UI state changes.
        Returns a dictionary representing the updated UI schema.
        """
        # Start with a clean copy of the current state or reset transient fields
        new_state = self.current_state.copy()
        new_state["alerts"] = [] # Clear previous alerts
        
        # State mapping logic based on Intent
        if intent == "navigate_dashboard":
            new_state["active_view"] = "dashboard"
            new_state["filters"]["report_type"] = None
            new_state["alerts"].append("Navigated to Dashboard.")
            
        elif intent == "view_report":
            new_state["active_view"] = "report_viewer"
            if "report_type" in entities:
                new_state["filters"]["report_type"] = entities["report_type"]
                new_state["alerts"].append(f"Loaded {entities['report_type'].title()} report.")
            else:
                new_state["filters"]["report_type"] = "general"
                new_state["alerts"].append("Loaded General report.")
                
        elif intent == "toggle_theme":
            if "theme" in entities:
                new_state["theme"] = entities["theme"]
                new_state["alerts"].append(f"Theme switched to {entities['theme']} mode.")
            else:
                # Toggle if no specific theme mentioned
                new_state["theme"] = "dark" if new_state["theme"] == "light" else "light"
                new_state["alerts"].append(f"Theme toggled to {new_state['theme']} mode.")
                
        elif intent == "filter_data":
            if "date_filter" in entities:
                new_state["filters"]["date_range"] = entities["date_filter"]
                new_state["alerts"].append(f"Data filtered by: {entities['date_filter']}.")
            else:
                new_state["alerts"].append("Could not determine specific filter criteria.")
                
        # Update the internal state tracking
        self.current_state = new_state
        return new_state
