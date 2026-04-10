import logging
import sys
import os

# Ensure the parent directory is in the path so we can import rag
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from rag import ChatLaw
    print("[OK] Successfully imported ChatLaw from rag.py")
except ImportError as e:
    print(f"[ERROR] Could not import rag.py: {e}")
    sys.exit(1)

def test_ollama_and_rag():
    print("--- 1. Testing Ollama Connection ---")
    import ollama
    try:
        models = ollama.list()
        print(f"[OK] Ollama is reachable. Found {len(models['models'])} models.")
    except Exception as e:
        print(f"[ERROR] Ollama not reachable: {e}")
        return

    print("\n--- 2. Initializing ChatLaw (RAG) ---")
    try:
        # ChatLaw initializes LLM and Embeddings from Ollama
        assistant = ChatLaw()
        print("[OK] ChatLaw initialized successfully.")
    except Exception as e:
        print(f"[ERROR] ChatLaw initialization failed: {e}")
        return

    print("\n--- 3. Testing RAG Query ---")
    query = "What is the penalty for theft under IPC?"
    print(f"Query: {query}")
    try:
        # This will test both Embeddings (retrieval) and LLM (generation)
        response = assistant.ask(query)
        print(f"\nResponse from JurisAi:\n{response}")
        if "[ERROR]" in response:
             print("\n[FAIL] ChatLaw.ask returned an error.")
        else:
             print("\n[SUCCESS] Ollama and RAG are working correctly!")
    except Exception as e:
        print(f"[ERROR] Query failed: {e}")

if __name__ == "__main__":
    test_ollama_and_rag()
