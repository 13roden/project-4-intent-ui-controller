# Intent-Driven UI State Controller

**Author**: [@13roden](https://github.com/13roden)  
**Role**: AI Solutions Architect (UX Team)

This repository demonstrates how AI can directly reduce user friction by translating natural language commands into strict frontend UI state changes. Rather than a standard "chatbot" that only replies with text, this project features a lightweight, custom Natural Language Processing (NLP) pipeline that acts as a multimodal controller for a web application.

## 🧠 The AI UX Architecture

When navigating complex enterprise dashboards, users often struggle to find specific reports, apply complex filters, or locate nested settings. This project solves that friction using:
1. **Synthetic Training Data**: Programmatically generated utterance-to-intent mappings.
2. **Intent Classification**: A fast, locally-run `scikit-learn` pipeline (TF-IDF + Logistic Regression) that predicts what the user wants to do (e.g., `navigate_dashboard`, `view_report`).
3. **Entity Extraction**: Regex heuristics to pull specific targets (e.g., "sales report", "dark mode", "Q3 filters").
4. **State Manager**: The bridge module that translates the AI predictions into a strict JSON payload representing the exact UI modifications (simulating a React/Vue state update).

By using `scikit-learn` instead of a heavy, latency-prone LLM API, this architecture ensures real-time feedback (<50ms response), zero token costs, and total data privacy—crucial requirements for high-performance UX engineering.

## 🚀 How to Run the Interactive Demo

This project uses `uv` for seamless Python environment management.

```powershell
# 1. Clone the repository and navigate to the folder
cd project-4-intent-ui-controller

# 2. Run the interactive simulation
uv run python main.py
```

### Example Commands to Try:
- *"Take me to the dashboard"*
- *"Show me the sales report"*
- *"Switch to dark mode"*
- *"Filter the data by last month"*

## 🧪 Running Unit Tests

To verify the intent classifier accuracy and state manager schemas, run the pytest suite:

```powershell
uv run --with pytest python -m pytest tests/
```

## 📂 Repository Structure

- `src/dataset_generator.py`: Generates the synthetic NLP training data.
- `src/nlp_engine.py`: The `scikit-learn` classification pipeline and entity extractor.
- `src/state_manager.py`: Maps AI predictions to JSON UI states.
- `main.py`: The interactive CLI application.
- `tests/`: Automated test suite.
