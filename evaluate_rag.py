#!/usr/bin/env python3
"""
Evaluation script for the Legal RAG system.
Run this script to evaluate the performance of the RAG system.
"""

import sys
import os

# Add the project root to the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.evaluation import run_legal_rag_evaluation

def main():
    """Main function to run the evaluation."""
    print("Starting Legal RAG System Evaluation...")
    print("This may take a few moments as the system processes each test case.")
    
    try:
        results = run_legal_rag_evaluation()
        print("\nEvaluation completed successfully!")
        
        # Return exit code based on performance
        avg_accuracy = results["aggregate_metrics"]["average_accuracy"]
        if avg_accuracy >= 0.8:
            print("Overall system performance: EXCELLENT")
            return 0
        elif avg_accuracy >= 0.6:
            print("Overall system performance: GOOD")
            return 0
        else:
            print("Overall system performance: NEEDS IMPROVEMENT")
            return 1
            
    except Exception as e:
        print(f"Error during evaluation: {str(e)}")
        return 1

if __name__ == "__main__":
    sys.exit(main())