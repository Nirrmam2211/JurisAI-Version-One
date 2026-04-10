"""
Evaluation framework for the Legal RAG system.
Provides metrics for assessing the quality of legal question answering.
"""

import json
import re
from typing import List, Dict, Tuple
from rag import ChatLaw
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import nltk

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

class LegalRAGEvaluator:
    """Evaluator for the Legal RAG system."""
    
    def __init__(self):
        """Initialize the evaluator with test cases and RAG system."""
        self.rag_system = ChatLaw()
        self.test_cases = self._load_test_cases()
        
    def _load_test_cases(self) -> List[Dict]:
        """Load predefined test cases for evaluation."""
        # These are example test cases based on the HMA, IPC, and NIA acts
        test_cases = [
            {
                "question": "Both husband and wife consent to divorce after one year of separation – which section applies?",
                "expected_keywords": ["section 13", "mutual consent", "divorce", "hma"],
                "expected_answer_snippet": "Section 13 of the Hindu Marriage Act",
                "act": "HMA"
            },
            {
                "question": "What is the punishment for murder under IPC?",
                "expected_keywords": ["section 302", "ipc", "murder", "imprisonment", "death"],
                "expected_answer_snippet": "Section 302 IPC",
                "act": "IPC"
            },
            {
                "question": "What constitutes custodial torture under NIA?",
                "expected_keywords": ["section 3", "nia", "custodial", "torture", "complaint"],
                "expected_answer_snippet": "Section 3 of the National Investigation Agency Act",
                "act": "NIA"
            },
            {
                "question": "Can a wife file for divorce if husband marries again?",
                "expected_keywords": ["section 13", "bigamy", "marries again", "wife"],
                "expected_answer_snippet": "Section 13",
                "act": "HMA"
            }
        ]
        return test_cases
    
    def calculate_bleu_score(self, reference: str, candidate: str) -> float:
        """Calculate BLEU score between reference and candidate text."""
        # Tokenize sentences
        reference_tokens = [reference.split()]
        candidate_tokens = candidate.split()
        
        # Calculate BLEU score with smoothing
        smoothing = SmoothingFunction().method1
        bleu_score = sentence_bleu(
            reference_tokens, 
            candidate_tokens, 
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=smoothing
        )
        return bleu_score
    
    def keyword_match_score(self, generated_answer: str, expected_keywords: List[str]) -> float:
        """Calculate keyword match score."""
        generated_lower = generated_answer.lower()
        matched_keywords = sum(1 for keyword in expected_keywords if keyword.lower() in generated_lower)
        return matched_keywords / len(expected_keywords) if expected_keywords else 0.0
    
    def answer_relevance_score(self, generated_answer: str, expected_snippet: str) -> float:
        """Calculate relevance score based on expected answer snippet."""
        return self.calculate_bleu_score(expected_snippet, generated_answer)
    
    def evaluate_single_case(self, test_case: Dict) -> Dict:
        """Evaluate a single test case."""
        question = test_case["question"]
        
        # Get response from RAG system
        generated_answer = self.rag_system.ask(question)
        
        # Calculate metrics
        keyword_score = self.keyword_match_score(generated_answer, test_case["expected_keywords"])
        relevance_score = self.answer_relevance_score(generated_answer, test_case["expected_answer_snippet"])
        
        # Simple accuracy based on keyword presence
        accuracy = 1.0 if keyword_score > 0.5 else 0.0
        
        return {
            "question": question,
            "generated_answer": generated_answer,
            "keyword_score": keyword_score,
            "relevance_score": relevance_score,
            "accuracy": accuracy
        }
    
    def run_evaluation(self) -> Dict:
        """Run evaluation on all test cases."""
        results = []
        
        for test_case in self.test_cases:
            result = self.evaluate_single_case(test_case)
            results.append(result)
        
        # Calculate aggregate metrics
        avg_keyword_score = sum(r["keyword_score"] for r in results) / len(results)
        avg_relevance_score = sum(r["relevance_score"] for r in results) / len(results)
        avg_accuracy = sum(r["accuracy"] for r in results) / len(results)
        
        return {
            "individual_results": results,
            "aggregate_metrics": {
                "average_keyword_score": avg_keyword_score,
                "average_relevance_score": avg_relevance_score,
                "average_accuracy": avg_accuracy,
                "total_test_cases": len(results)
            }
        }
    
    def print_results(self, evaluation_results: Dict):
        """Print evaluation results in a readable format."""
        print("=" * 80)
        print("LEGAL RAG SYSTEM EVALUATION RESULTS")
        print("=" * 80)
        
        print("\nINDIVIDUAL TEST CASE RESULTS:")
        print("-" * 80)
        
        for i, result in enumerate(evaluation_results["individual_results"], 1):
            print(f"\nTest Case {i}:")
            print(f"Question: {result['question']}")
            print(f"Generated Answer: {result['generated_answer'][:200]}...")
            print(f"Keyword Score: {result['keyword_score']:.3f}")
            print(f"Relevance Score: {result['relevance_score']:.3f}")
            print(f"Accuracy: {result['accuracy']:.3f}")
        
        print("\n" + "=" * 80)
        print("AGGREGATE METRICS:")
        print("=" * 80)
        
        agg = evaluation_results["aggregate_metrics"]
        print(f"Average Keyword Score: {agg['average_keyword_score']:.3f}")
        print(f"Average Relevance Score: {agg['average_relevance_score']:.3f}")
        print(f"Average Accuracy: {agg['average_accuracy']:.3f}")
        print(f"Total Test Cases: {agg['total_test_cases']}")
        
        print("\n" + "=" * 80)
        print("METRIC EXPLANATIONS:")
        print("=" * 80)
        print("1. Keyword Score: Proportion of expected keywords found in generated answer")
        print("2. Relevance Score: BLEU score measuring similarity to expected answer")
        print("3. Accuracy: Binary measure (1 if keyword score > 0.5, else 0)")

# Example usage function
def run_legal_rag_evaluation():
    """Run the evaluation and print results."""
    evaluator = LegalRAGEvaluator()
    results = evaluator.run_evaluation()
    evaluator.print_results(results)
    return results

if __name__ == "__main__":
    run_legal_rag_evaluation()