#!/usr/bin/env python3
"""
Test the evaluation framework with mock data.
"""

import sys
import os

# Add the project root to the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.evaluation import LegalRAGEvaluator

def test_evaluation_framework():
    """Test the evaluation framework with mock data."""
    print("Testing Evaluation Framework with Mock Data...")
    
    # Create a mock evaluator
    evaluator = LegalRAGEvaluator()
    
    # Mock test case
    mock_test_case = {
        "question": "Both husband and wife consent to divorce after one year of separation – which section applies?",
        "expected_keywords": ["section 13", "mutual consent", "divorce", "hma"],
        "expected_answer_snippet": "Section 13 of the Hindu Marriage Act",
        "act": "HMA"
    }
    
    # Mock response
    mock_response = "Based on the Hindu Marriage Act, Section 13 provides for divorce by mutual consent when both husband and wife agree to dissolve their marriage after a period of separation."
    
    # Test individual metrics
    keyword_score = evaluator.keyword_match_score(mock_response, mock_test_case["expected_keywords"])
    relevance_score = evaluator.answer_relevance_score(mock_response, mock_test_case["expected_answer_snippet"])
    accuracy = 1.0 if keyword_score > 0.5 else 0.0
    
    print(f"Mock Question: {mock_test_case['question']}")
    print(f"Mock Response: {mock_response}")
    print(f"Keyword Score: {keyword_score:.3f}")
    print(f"Relevance Score: {relevance_score:.3f}")
    print(f"Accuracy: {accuracy:.3f}")
    
    # Test BLEU score function
    reference = "Section 13 of the Hindu Marriage Act"
    candidate = "Section 13 of Hindu Marriage Act deals with divorce"
    bleu_score = evaluator.calculate_bleu_score(reference, candidate)
    print(f"\nBLEU Score Test:")
    print(f"Reference: {reference}")
    print(f"Candidate: {candidate}")
    print(f"BLEU Score: {bleu_score:.3f}")
    
    print("\nEvaluation framework test completed successfully!")
    return True

if __name__ == "__main__":
    test_evaluation_framework()