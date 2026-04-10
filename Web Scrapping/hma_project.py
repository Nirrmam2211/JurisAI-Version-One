#!/usr/bin/env python3
# hma_project.py
#
# Hindu Marriage Act (HMA) Project Pipeline
# -----------------------------------------
# Complete End-to-End Workflow:
#   1. Web Scraping from devgan.in
#   2. Dataset Creation & Storage (JSONL)
#   3. Dataset Description & Exploratory Data Analysis (EDA)
#   4. Advanced Text Preprocessing:
#        - Tokenization
#        - Stopword Removal
#        - Lemmatization
#        - Vocabulary Statistics
#   5. Information Retrieval System:
#        - TF-IDF Vectorization
#        - Free-text Search (Top-k)
#        - Exact Section Lookup
#
# Command-Line Usage:
#   Scrape dataset:        python hma_project.py --scrape
#   Run EDA & Preprocess:  python hma_project.py --eda
#   Build search index:    python hma_project.py --build
#   Free-text search:      python hma_project.py --search "divorce grounds" --k 5
#   Exact section lookup:  python hma_project.py --section 13
#
# Requirements:
#   - requests, beautifulsoup4, scikit-learn, joblib, nltk, matplotlib, seaborn, wordcloud, pandas
#
# -----------------------------------------

import argparse, json, re, time
from pathlib import Path
from collections import Counter
import requests
from bs4 import BeautifulSoup

# Analysis & NLP
import nltk
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Retrieval
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# ----------------------------------------------------------------
# Config
BASE = "https://devgan.in/hma/"
INDEX = BASE + "index.php"
OUTPUT = Path("hma_full.jsonl")
INDEX_FILE = OUTPUT.with_suffix(".joblib")
TOP_K_DEFAULT = 5

HEADERS = {"User-Agent": "Mozilla/5.0 (JurisAI-HMA-Scraper)"}
DELAY = 0.3

SECTION_RE = re.compile(r"Section\s+(\d+)\s*[–-]\s*(.*)")

# NLTK setup
nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# ----------------------------------------------------------------
# PART 1: SCRAPER
def fetch_soup(url):
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    return BeautifulSoup(resp.text, "html.parser")

def get_chapter_links():
    soup = fetch_soup(INDEX)
    chapters = []
    for a in soup.select("a[href*='chapter_']"):
        href = a["href"]
        title = a.get_text(strip=True)
        m = re.search(r"chapter_(\d+)\.php", href)
        if not m:
            continue
        chapter_num = m.group(1).zfill(2)
        url = f"{BASE}chapter_{chapter_num}.php"
        chapters.append((title, url))
    return chapters

def parse_chapter(title, url):
    soup = fetch_soup(url)
    sections = []
    for h2 in soup.find_all("h2"):
        text = h2.get_text(" ", strip=True)
        m = SECTION_RE.match(text)
        if not m:
            continue
        sec_num = int(m.group(1))
        sec_title = m.group(2).strip()
        div = h2.find_next_sibling("div", class_="sectxt")
        sec_text = div.get_text("\n", strip=True) if div else ""
        sections.append({
            "chapter_title": title,
            "section_number": sec_num,
            "section_title": sec_title,
            "section_text": sec_text,
            "section_url": url + f"#s{sec_num}"
        })
    return sections

def scrape_dataset():
    chapters = get_chapter_links()
    all_secs = []
    print(f"Found {len(chapters)} chapters.")
    for title, url in chapters:
        print(f"Processing chapter: {title}")
        secs = parse_chapter(title, url)
        print(f"  -> found {len(secs)} sections.")
        all_secs.extend(secs)
        time.sleep(DELAY)

    with OUTPUT.open("w", encoding="utf-8") as f:
        for rec in all_secs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Saved {len(all_secs)} sections to {OUTPUT}")

# ----------------------------------------------------------------
# PART 2: DATASET & EDA
def load_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def preprocess(text: str):
    tokens = nltk.word_tokenize(text.lower())
    tokens = [t for t in tokens if t.isalpha() and t not in stop_words]
    lemmas = [lemmatizer.lemmatize(t) for t in tokens]
    return lemmas

def dataset_overview(docs):
    print("\n=== DATASET OVERVIEW ===")
    print(f"Total sections: {len(docs)}")
    chapters = Counter(d["chapter_title"] for d in docs)
    print(f"Chapters: {len(chapters)}")
    print("Sample record:", json.dumps(docs[0], indent=2))

def eda_section_lengths(docs):
    lengths = [len(d["section_text"].split()) for d in docs]
    plt.figure(figsize=(8,5))
    sns.histplot(lengths, bins=30, kde=True)
    plt.title("Distribution of Section Lengths (words)")
    plt.xlabel("Length")
    plt.ylabel("Count")
    plt.show()

def eda_chapter_distribution(docs):
    chapter_counts = Counter(d["chapter_title"] for d in docs)
    plt.figure(figsize=(10,6))
    sns.barplot(x=list(chapter_counts.keys()), y=list(chapter_counts.values()))
    plt.xticks(rotation=45, ha="right")
    plt.title("Number of Sections per Chapter")
    plt.ylabel("Sections")
    plt.show()

def eda_wordcloud(docs, title="Word Cloud"):
    all_text = " ".join(d["section_text"] for d in docs)
    wc = WordCloud(width=800, height=400, background_color="white", stopwords=stop_words).generate(all_text)
    plt.figure(figsize=(10,5))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title(title)
    plt.show()

def vocabulary_stats(docs):
    all_tokens = []
    for d in docs:
        all_tokens.extend(preprocess(d["section_text"]))
    vocab = Counter(all_tokens)
    print("\n=== VOCABULARY STATS ===")
    print(f"Unique words: {len(vocab)}")
    print("Top 20 words:", vocab.most_common(20))

# ----------------------------------------------------------------
# PART 3: RETRIEVAL
def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower()) if text else ""

def build_index(docs):
    texts, metadata = [], []
    for rec in docs:
        full = f"{rec.get('section_title','')} {rec.get('section_text','')}"
        texts.append(normalize_text(full))
        metadata.append(rec)
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1,2))
    tfidf_matrix = vectorizer.fit_transform(texts)
    section_lookup = {rec["section_number"]: i for i, rec in enumerate(metadata) if "section_number" in rec}
    return {"vectorizer": vectorizer, "tfidf_matrix": tfidf_matrix, "metadata": metadata, "section_lookup": section_lookup}

def save_index(index_data, path: Path):
    joblib.dump(index_data, path)
    print(f"Index saved to {path}")

def load_index(path: Path):
    return joblib.load(path)

def search_index(idx, query: str, k: int = TOP_K_DEFAULT):
    vec = idx["vectorizer"].transform([normalize_text(query)])
    sims = linear_kernel(vec, idx["tfidf_matrix"]).flatten()
    ranked = sims.argsort()[::-1][:k]
    return [(idx["metadata"][i], sims[i]) for i in ranked if sims[i] > 0]

def get_section(idx, number: int):
    i = idx["section_lookup"].get(number)
    return idx["metadata"][i] if i is not None else None

# ----------------------------------------------------------------
# MAIN CONTROLLER
def main():
    parser = argparse.ArgumentParser(description="HMA Project: Scrape + EDA + Retrieval")
    parser.add_argument("--scrape", action="store_true", help="Scrape devgan.in and build dataset")
    parser.add_argument("--eda", action="store_true", help="Run dataset overview + EDA")
    parser.add_argument("--build", action="store_true", help="Build TF-IDF search index")
    parser.add_argument("--search", type=str, help="Free-text search query")
    parser.add_argument("--section", type=int, help="Exact section number lookup")
    parser.add_argument("-k", "--k", type=int, default=TOP_K_DEFAULT, help="Top-k results")
    args = parser.parse_args()

    if args.scrape:
        scrape_dataset()

    if args.eda:
        if not OUTPUT.exists():
            print("Dataset not found — run with --scrape first.")
            return
        docs = load_jsonl(OUTPUT)
        dataset_overview(docs)
        eda_section_lengths(docs)
        eda_chapter_distribution(docs)
        eda_wordcloud(docs, "HMA Act Word Cloud")
        vocabulary_stats(docs)

    if args.build:
        docs = load_jsonl(OUTPUT)
        idx = build_index(docs)
        save_index(idx, INDEX_FILE)

    if args.search or args.section:
        if not INDEX_FILE.exists():
            print("Index missing — run with --build first.")
            return
        idx = load_index(INDEX_FILE)
        if args.section:
            rec = get_section(idx, args.section)
            if not rec:
                print(f"Section {args.section} not found.")
            else:
                print(json.dumps(rec, ensure_ascii=False, indent=2))
        if args.search:
            results = search_index(idx, args.search, args.k)
            if not results:
                print("No matches found.")
            else:
                for rec, score in results:
                    print("-"*60)
                    print(f"Section {rec['section_number']}: {rec['section_title']} (Score: {score:.3f})\n{rec['section_text'][:300]}...\n")

if __name__ == "__main__":
    main()
