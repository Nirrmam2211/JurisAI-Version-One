import ollama

def check_ollama():
    try:
        # Check if the service is reachable
        models = ollama.list()
        print("Ollama is reachable. Available models:")
        for m in (models.models if hasattr(models, 'models') else models['models']):
            name = m.model if hasattr(m, 'model') else m.get('name', 'unknown')
            print(f"- {name}")
        
        # Try a simple generation with one of the models used in rag.py
        # Using a small prompt to test
        model_name = "gpt-oss:120b-cloud"
        print(f"\nTesting generation with model: {model_name}...")
        response = ollama.chat(model=model_name, messages=[
            {'role': 'user', 'content': 'Hello, are you working? Respond with "Yes, Ollama is working!" and nothing else.'},
        ])
        print(f"Response: {response['message']['content']}")
        
    except Exception as e:
        print(f"Error connecting to Ollama: {e}")

if __name__ == "__main__":
    check_ollama()
