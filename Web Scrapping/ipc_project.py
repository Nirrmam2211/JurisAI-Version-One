#!/usr/bin/env python3
# ipc_project.py
#
# Complete IPC Project Pipeline:
#  - Dataset Description
#  - Exploratory Data Analysis (EDA)
#  - Advanced Preprocessing
#  - TF-IDF Retrieval System (CLI)
#
# Usage:
#   python ipc_project.py --eda
#   python ipc_project.py --build
#   python ipc_project.py --search "dacoity punishment" --k 5
#   python ipc_project.py --section 395
#
# Requirements: scikit-learn, joblib, nltk, spacy, matplotlib, seaborn, wordcloud, pandas

import argparse
import json
import os
import re
import traceback
from pathlib import Path
from typing import Any, Dict, List

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
import spacy

# Download NLTK resources if not present
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")

# Load SpaCy model (English)
try:
    nlp = spacy.load("en_core_web_sm")
except:
    import spacy.cli
    spacy.cli.download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

# ---------------- CONFIG ----------------
INPUT_JSONL = Path("ipc_full.jsonl")  # ensure this exists
OUTPUT_DIR = INPUT_JSONL.parent
INDEX_FILE = OUTPUT_DIR / "ipc_index.joblib"
LOAD_ERROR_LOG = OUTPUT_DIR / "ipc_load_error.log"

TOP_K_DEFAULT = 5

CUSTOM_STOPWORDS = {
    "section", "offence", "punishment", "explanation", "clause", "subsection", "act", "said"
}
# ----------------------------------------

def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\xa0", " ")
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.lower()
    text = re.sub(r"[\r\n]+", " ", text)
    text = re.sub(r"[\u2013\u2014–—]", " ", text)
    text = re.sub(r"[^0-9a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    docs = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            docs.append(json.loads(line))
    return docs

# ---------------- DATASET DESCRIPTION & EDA ----------------
def dataset_description(docs):
    print("\n=== Dataset Description ===")
    print(f"Total records: {len(docs)}")

    df = pd.DataFrame(docs)
    print("\nColumns:", df.columns.tolist())
    print("\nSample record:\n", df.iloc[0])

    # Distribution of sections per chapter
    chap_counts = df["chapter_title"].value_counts()
    print("\nChapter coverage (top 10):\n", chap_counts.head(10))

    # Section length distribution
    df["section_length"] = df["section_text"].apply(lambda x: len(x.split()) if isinstance(x, str) else 0)

    print(f"\nAverage section length: {df['section_length'].mean():.2f} words")
    print(f"Max section length: {df['section_length'].max()} words")

    # Visualization
    plt.figure(figsize=(10,5))
    sns.histplot(df["section_length"], bins=50, kde=True)
    plt.title("Distribution of Section Lengths")
    plt.xlabel("Length (words)")
    plt.ylabel("Frequency")
    plt.show()

    plt.figure(figsize=(10,6))
    chap_counts.head(15).plot(kind="bar")
    plt.title("Top 15 Chapters by Number of Sections")
    plt.ylabel("Number of Sections")
    plt.xticks(rotation=70)
    plt.show()

    return df

# ---------------- TEXT PRE-PROCESSING ----------------
def preprocess_text(text):
    if not isinstance(text, str):
        return ""

    text = normalize_text(text)
    tokens = word_tokenize(text)

    stop_words = set(stopwords.words("english")).union(CUSTOM_STOPWORDS)
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]

    # Lemmatization with spaCy
    doc = nlp(" ".join(tokens))
    lemmas = [token.lemma_ for token in doc]

    return " ".join(lemmas)

def analyze_vocabulary(df):
    print("\n=== Vocabulary Insights ===")
    all_text = " ".join(df["section_text"].astype(str).tolist())
    processed = preprocess_text(all_text)
    tokens = processed.split()

    vocab_size = len(set(tokens))
    print(f"Vocabulary size: {vocab_size}")

    freq_dist = nltk.FreqDist(tokens)
    print("\nTop 20 most common words:")
    print(freq_dist.most_common(20))

    # WordCloud
    wc = WordCloud(width=800, height=400, background_color="white").generate(" ".join(tokens))
    plt.figure(figsize=(12,6))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.show()

# ---------------- INDEXING & RETRIEVAL ----------------
def build_index(docs: List[Dict[str, Any]], vectorizer_config: Dict = None):
    texts = []
    metadata = []
    for rec in docs:
        full = f"{rec.get('section_title','')} \n {rec.get('section_text','')}"
        texts.append(preprocess_text(full))
        metadata.append({
            "chapter_title": rec.get("chapter_title"),
            "chapter_url": rec.get("chapter_url"),
            "section_number": rec.get("section_number"),
            "section_title": rec.get("section_title"),
            "section_text": rec.get("section_text"),
            "section_url": rec.get("section_url"),
            "meta": rec.get("meta") or {}
        })

    cfg = {"max_df":0.95,"min_df":2,"ngram_range":(1,2),"max_features":None}
    if vectorizer_config: cfg.update(vectorizer_config)

    vectorizer = TfidfVectorizer(max_df=cfg["max_df"], min_df=cfg["min_df"],
                                 ngram_range=cfg["ngram_range"], max_features=cfg["max_features"])
    tfidf_matrix = vectorizer.fit_transform(texts)

    section_lookup = {}
    for idx, m in enumerate(metadata):
        sn = m.get("section_number")
        try:
            if sn is not None:
                section_lookup[int(sn)] = idx
        except: pass

    return {"vectorizer": vectorizer,"tfidf_matrix": tfidf_matrix,
            "metadata": metadata,"section_lookup": section_lookup}

def save_index(index_data: Dict[str, Any], path: Path):
    joblib.dump(index_data, path)
    print(f"Saved index to: {path}")

def try_load_index(path: Path):
    try: return joblib.load(path)
    except Exception as e:
        tb = traceback.format_exc()
        with open(LOAD_ERROR_LOG, "w", encoding="utf-8") as ef:
            ef.write(f"Failed to load index: {e}\n{tb}")
        return None

def search_index(index_data: Dict[str, Any], query: str, top_k: int = TOP_K_DEFAULT):
    vec = index_data["vectorizer"].transform([preprocess_text(query)])
    cosine_similarities = linear_kernel(vec, index_data["tfidf_matrix"]).flatten()
    top_indices = cosine_similarities.argsort()[::-1][:top_k]
    results = []
    for idx in top_indices:
        score = float(cosine_similarities[idx])
        if score <= 0: continue
        md = index_data["metadata"][idx].copy()
        md["score"] = score
        results.append(md)
    return results

def get_by_section_number(index_data: Dict[str, Any], number: int):
    idx = index_data["section_lookup"].get(int(number))
    return None if idx is None else index_data["metadata"][idx]

# ----------------- CLI -----------------
def main():
    parser = argparse.ArgumentParser(description="IPC Project Pipeline")
    parser.add_argument("--eda", action="store_true", help="Run dataset description + EDA")
    parser.add_argument("--build", action="store_true", help="Build retrieval index")
    parser.add_argument("--search", type=str, help="Search query text")
    parser.add_argument("--section", type=int, help="Fetch by section number")
    parser.add_argument("--k", type=int, default=TOP_K_DEFAULT, help="Number of search results to show")
    args = parser.parse_args()

    if args.eda:
        docs = load_jsonl(INPUT_JSONL)
        df = dataset_description(docs)
        analyze_vocabulary(df)
        return

    if args.build:
        docs = load_jsonl(INPUT_JSONL)
        idx = build_index(docs)
        save_index(idx, INDEX_FILE)
        print("Index built successfully.")
        return

    if not INDEX_FILE.exists():
        print(f"Index not found at {INDEX_FILE}. Please run with --build first.")
        return

    index = try_load_index(INDEX_FILE)
    if index is None:
        print(f"Failed to load index. See {LOAD_ERROR_LOG} for details.")
        return

    if args.section:
        res = get_by_section_number(index, args.section)
        print(json.dumps(res, indent=2, ensure_ascii=False) if res else f"Section {args.section} not found.")
        return

    if args.search:
        results = search_index(index, args.search, top_k=args.k)
        if not results:
            print("No results found.")
        else:
            for r in results:
                print("="*60)
                print(f"Section {r['section_number']}: {r['section_title']}")
                print(f"Score: {r['score']:.4f}")
                print(f"Text: {r['section_text'][:400]}...")
        return

    parser.print_help()

if __name__ == "__main__":
    main()
