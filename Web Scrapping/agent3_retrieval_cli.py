#!/usr/bin/env python3
# agent3_retrieval_cli.py
#
# Terminal-only Retrieval Tool for Agent 3 (BNS, CrPC, IDA).
# This script creates and searches a local index from the JSONL file.
#
# --- HOW TO USE ---
# 1. Make sure 'Agent3_BNS_IDA_CrPC.jsonl' exists in the Agent3 folder.
# 2. Build the search index (only need to do this once):
#    python agent3_retrieval_cli.py --build
#
# 3. Search the index:
#    python agent3_retrieval_cli.py --search "what is a strike" --k 5
#
# 4. Fetch a specific section:
#    python agent3_retrieval_cli.py --section 101 --act BNS
#
# Requirements: scikit-learn, joblib
# Install them using: pip install scikit-learn joblib

import argparse
import json
import os
import re
import traceback
from pathlib import Path
from typing import Any, Dict, List

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# ---------------- CONFIG ----------------
# This script expects the JSONL file with BNS, IDA, and CrPC data
INPUT_JSONL = Path("./Agent3_BNS_IDA_CrPC.jsonl")
OUTPUT_DIR = INPUT_JSONL.parent
INDEX_FILE = OUTPUT_DIR / "agent3_index.joblib"
LOAD_ERROR_LOG = OUTPUT_DIR / "agent3_load_error.log"

TOP_K_DEFAULT = 5

# Custom stop words to ignore during search. These are common in legal texts
# but don't add much search value.
CUSTOM_STOPWORDS = {
    "section", "offence", "punishment", "explanation", "clause", "subsection",
    "act", "said", "schedule", "procedure", "dispute", "code", "chapter"
}
# ----------------------------------------

def normalize_text(text: str) -> str:
    """
    Cleans and standardizes text for TF-IDF vectorization.
    This ensures that searches are case-insensitive and ignore irrelevant characters.
    """
    if not text:
        return ""
    text = text.replace("\xa0", " ")  # Replace non-breaking spaces
    text = re.sub(r"<[^>]+>", " ", text)  # Remove any HTML tags
    text = text.lower()  # Convert to lowercase
    text = re.sub(r"[\r\n]+", " ", text)  # Replace newlines with spaces
    text = re.sub(r"[\u2013\u2014–—]", " ", text)  # Standardize dashes
    text = re.sub(r"[^0-9a-z\s]", " ", text)  # Remove all non-alphanumeric characters
    text = re.sub(r"\s+", " ", text).strip()  # Collapse multiple spaces into one
    return text

def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Loads the JSONL file from the scraper into a list of dictionaries."""
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}. Please make sure Agent3_BNS_IDA_CrPC.jsonl is in the Agent3 folder.")
    
    docs = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            try:
                docs.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"Warning: Skipping malformed JSON on line {i+1}")
    return docs

def build_index(docs: List[Dict[str, Any]]):
    """
    Builds the search index. This involves:
    1. Preparing the text for each document.
    2. Creating a TF-IDF vectorizer to convert text to numbers.
    3. Creating a lookup table for direct section access.
    """
    print("Preparing documents for indexing...")
    texts_for_indexing = []
    metadata_for_retrieval = []

    for rec in docs:
        # Combine multiple fields into one text block for searching.
        # This allows a search for "murder" to match the title or the body text.
        parts = []
        
        # Boost title and act by adding them multiple times to give them more weight in searches.
        if rec.get("section_title"):
            parts.extend([rec["section_title"]] * 3) # Boost title more
        if rec.get("act_abbrev"):
            parts.extend([rec["act_abbrev"]] * 2) # Boost act
        if rec.get("section_text"):
            parts.append(rec["section_text"])

        # Also make metadata keywords (e.g., "bailable", "cognizable") searchable.
        meta = rec.get("meta") or {}
        for v in meta.values():
            if isinstance(v, list):
                parts.extend(v)
            elif v:
                parts.append(str(v))

        full_text = " ".join(parts)
        texts_for_indexing.append(normalize_text(full_text))

        # Store the original, clean data for display after a search.
        metadata_for_retrieval.append({
            "act_abbrev": rec.get("act_abbrev", "N/A"),
            "chapter_title": rec.get("chapter_title"),
            "section_number": str(rec.get("section_number", "")),
            "section_title": rec.get("section_title"),
            "section_text": rec.get("section_text"),
            "section_url": rec.get("section_url"),
            "meta": meta
        })

    # --- TF-IDF Vectorization ---
    # This process converts text into a matrix of numerical features.
    # It weighs words by how important they are to a document.
    print("Starting TF-IDF vectorization...")
    from sklearn.feature_extraction import text as sk_text
    base_stop_words = set(sk_text.ENGLISH_STOP_WORDS)
    final_stop_words = list(base_stop_words.union(CUSTOM_STOPWORDS))

    vectorizer = TfidfVectorizer(
        max_df=0.95,       # Ignore words that appear in >95% of documents
        min_df=2,          # Ignore words that appear in only one document
        ngram_range=(1, 2), # Consider both single words and two-word phrases (e.g., "industrial dispute")
        stop_words=final_stop_words,
    )
    tfidf_matrix = vectorizer.fit_transform(texts_for_indexing)
    print(f"Vectorization complete. Matrix shape: {tfidf_matrix.shape}")

    # Create a fast lookup for direct section access, e.g., ("BNS", "101") -> doc_index
    print("Building section lookup table...")
    section_lookup = {}
    for idx, m in enumerate(metadata_for_retrieval):
        act = m.get("act_abbrev")
        sec_num = m.get("section_number")
        if act and sec_num:
            # Store different variations for easier lookup, e.g., "101A" and "101a"
            section_lookup[(act.upper(), sec_num.lower())] = idx

    return {
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "metadata": metadata_for_retrieval,
        "section_lookup": section_lookup,
    }

def save_index(index_data: Dict[str, Any], path: Path):
    """Saves the completed index to a file using joblib for efficiency."""
    joblib.dump(index_data, path)
    print(f"Agent 3 index saved to: {path}")

def load_index(path: Path):
    """Loads the pre-built index from a file."""
    if not path.exists():
        raise FileNotFoundError(f"Index not found at {path}. Please run with --build first.")
    try:
        return joblib.load(path)
    except Exception as e:
        tb = traceback.format_exc()
        with open(LOAD_ERROR_LOG, "w", encoding="utf-8") as ef:
            ef.write(f"Failed to load index: {e}\n{tb}")
        raise IOError(f"Failed to load index. See {LOAD_ERROR_LOG} for details.")

def search_index(index_data: Dict[str, Any], query: str, top_k: int = TOP_K_DEFAULT):
    """Performs a search on the index and returns top_k results."""
    # 1. Transform the user's query into the same vector format as the index.
    query_vector = index_data["vectorizer"].transform([normalize_text(query)])
    
    # 2. Calculate cosine similarity between the query and all documents.
    cosine_similarities = linear_kernel(query_vector, index_data["tfidf_matrix"]).flatten()
    
    # 3. Get the indices of the most similar documents.
    top_indices = cosine_similarities.argsort()[::-1][:top_k]

    results = []
    for idx in top_indices:
        score = float(cosine_similarities[idx])
        if score <= 0.05:  # Filter out very low-scoring, likely irrelevant results.
            continue
        md = index_data["metadata"][idx].copy()
        md["score"] = score
        results.append(md)
    return results

def get_by_section_number(index_data: Dict[str, Any], number: str, act: str):
    """Retrieves a specific section by its number and act using the lookup table."""
    lookup_key = (act.upper(), str(number).lower())
    idx = index_data["section_lookup"].get(lookup_key)
    if idx is None:
        return None
    return index_data["metadata"][idx]

# ----------------- CLI -----------------
def main():
    """Main function to handle command-line arguments and orchestrate actions."""
    parser = argparse.ArgumentParser(description="Agent 3 Retrieval CLI Tool (BNS, CrPC, IDA)")
    parser.add_argument("--build", action="store_true", help="Build index from Agent3_BNS_IDA_CrPC.jsonl")
    parser.add_argument("--search", type=str, help="Search query text")
    parser.add_argument("--section", type=str, help="Fetch by section number (e.g., '101' or '41A')")
    parser.add_argument("--act", type=str, choices=["BNS", "CrPC", "IDA"], help="Specify the Act for section lookup")
    parser.add_argument("--k", type=int, default=TOP_K_DEFAULT, help="Number of search results to show")
    
    args = parser.parse_args()

    if args.build:
        try:
            print(f"Loading documents from: {INPUT_JSONL}")
            docs = load_jsonl(INPUT_JSONL)
            print(f"Loaded {len(docs)} documents. Building index...")
            idx = build_index(docs)
            save_index(idx, INDEX_FILE)
            print("Index built successfully.")
        except Exception as e:
            print(f"An error occurred during build: {e}")
            traceback.print_exc()
        return

    # For search or section lookup, the index must exist.
    try:
        index = load_index(INDEX_FILE)
    except (FileNotFoundError, IOError) as e:
        print(e)
        return

    if args.section:
        if not args.act:
            print("Error: You must specify an Act using --act [BNS|CrPC|IDA] for section lookup.")
            return
        res = get_by_section_number(index, args.section, args.act)
        if not res:
            print(f"Section {args.section} of {args.act.upper()} not found.")
        else:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    if args.search:
        results = search_index(index, args.search, top_k=args.k)
        if not results:
            print("No results found.")
        else:
            print(f"--- Top {len(results)} results for '{args.search}' ---")
            for r in results:
                print("=" * 70)
                print(f"Act: {r['act_abbrev']} | Section {r['section_number']}: {r['section_title']}")
                print(f"URL: {r.get('section_url', 'N/A')}")
                print(f"Search Score: {r['score']:.4f}")
                text_preview = (r['section_text'] or "").strip().replace('\n', ' ')
                print(f"Text: {text_preview[:400]}...")
        return

    # If no arguments are provided, print the help message.
    parser.print_help()


if __name__ == "__main__":
    main()