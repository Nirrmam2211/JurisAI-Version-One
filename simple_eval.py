#!/usr/bin/env python3
"""
Simple evaluation script for testing the Legal RAG system.
"""

import sys
import os

# Add the project root to the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from rag import ChatLaw

def main():
    """Main function to run a simple test."""
    print("Testing Legal RAG System...")
    
    try:
        # Initialize the RAG system
        rag = ChatLaw()
        print("RAG system initialized successfully.")
        
        # Test question
        question = "Both husband and wife consent to divorce after one year of separation – which section applies?"
        print(f"\nQuestion: {question}")
        
        # Get answer
        answer = rag.ask(question)
        print(f"\nAnswer: {answer}")
        
        print("\nTest completed successfully!")
        return 0
            
    except Exception as e:
        print(f"Error during test: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())