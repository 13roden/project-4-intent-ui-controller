import sys
import json
from src.dataset_generator import generate_training_data
from src.nlp_engine import UIIntentClassifier, process_command
from src.state_manager import UIStateManager

def main():
    # Configure stdout to handle UTF-8 printing gracefully in Windows terminals
    if sys.stdout.encoding != 'utf-8':
        sys.stdout.reconfigure(encoding='utf-8')
        
    print("="*60)
    print("🤖 Intent-Driven UI State Controller 🤖")
    print("="*60)
    print("\n[1/3] Generating synthetic training data...")
    df = generate_training_data()
    
    print("[2/3] Training lightweight NLP engine (TF-IDF + LogisticRegression)...")
    classifier = UIIntentClassifier()
    classifier.train(df['text'].tolist(), df['intent'].tolist())
    
    print("[3/3] Initializing UI State Manager...")
    state_manager = UIStateManager()
    
    print("\n✅ System Ready. Try navigating the 'app' using natural language.")
    print("Example commands:")
    print("  - 'show me the sales report'")
    print("  - 'switch to dark mode'")
    print("  - 'filter data by last month'")
    print("  - 'take me to the dashboard'")
    print("Type 'exit' or 'quit' to close.\n")
    
    while True:
        try:
            user_input = input("🗣️  User Command: ").strip()
            if user_input.lower() in ['exit', 'quit']:
                print("Exiting...")
                break
                
            if not user_input:
                continue
                
            # NLP Processing
            intent, entities = process_command(user_input, classifier)
            print(f"   🧠 NLP Predicted Intent: '{intent}'")
            print(f"   🔎 Extracted Entities: {entities}")
            
            # UI State Generation
            new_state = state_manager.generate_new_state(intent, entities)
            
            # Print the resulting JSON state
            print("\n   🖥️  Resulting UI State JSON:")
            print("   " + "-"*40)
            formatted_json = json.dumps(new_state, indent=4)
            # Indent the JSON block for clean console output
            for line in formatted_json.split('\n'):
                print(f"   {line}")
            print("   " + "-"*40 + "\n")
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"\n❌ Error processing command: {e}\n")

if __name__ == "__main__":
    main()
