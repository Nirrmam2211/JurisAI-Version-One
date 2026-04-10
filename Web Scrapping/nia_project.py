#!/usr/bin/env python3
# nia_project.py
#
# End-to-end NIA Project Pipeline (CLI only):
#   1) Web scraping (Devgan NIA)  -> JSONL
#   2) Dataset description & EDA  -> PNGs + JSON report
#   3) Advanced preprocessing     -> tokenization, stopwords, lemmatization, n-grams
#   4) Retrieval system (TF-IDF)  -> build/search/section lookup (joblib index)
#
# Usage (examples):
#   python nia_project.py --scrape
#   python nia_project.py --eda
#   python nia_project.py --build
#   python nia_project.py --search "cheque dishonour" --k 5
#   python nia_project.py --section 138
#
# Notes:
# - Plots & EDA are saved as images; terminal prints text summaries.
# - NLTK downloads are attempted at runtime (with graceful fallbacks if offline).
# - Designed for Windows/Linux/Mac (no hardcoded OS paths).

import argparse
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional, Iterable

# -------------------- Third-party imports --------------------
# Web + parsing
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

# ML / NLP
import joblib
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import linear_kernel

# Visualization (saved to files)
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

# Wordcloud
try:
    from wordcloud import WordCloud
    WORDCLOUD_OK = True
except Exception:
    WORDCLOUD_OK = False

# NLTK (with graceful fallback)
NLTK_AVAILABLE = True
try:
    import nltk
    from nltk.corpus import stopwords as nltk_stopwords
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize
except Exception:
    NLTK_AVAILABLE = False

# -------------------- Global defaults & config --------------------
BASE_URL = "https://devgan.in/nia/"
USER_AGENT = "Mozilla/5.0 (NIA-Project/1.0)"
DELAY = 0.4
REQUEST_RETRIES = 3
TIMEOUT = 20

SECTION_RE = re.compile(r"\bSection[.\s]*(\d+[A-Z]?)\b", re.IGNORECASE)

# Project directories (overridable from CLI)
DEFAULT_OUTPUT_DIR = Path("./data")
DEFAULT_REPORTS_DIR = Path("./reports")
DEFAULT_MODELS_DIR = Path("./models")

DEFAULT_JSONL = DEFAULT_OUTPUT_DIR / "nia_full.jsonl"
DEFAULT_ERROR_LOG = DEFAULT_OUTPUT_DIR / "nia_errors.log"
DEFAULT_INDEX_PATH = DEFAULT_MODELS_DIR / "nia_index.joblib"
DEFAULT_LOAD_ERROR_LOG = DEFAULT_MODELS_DIR / "nia_index_load_error.log"

# Stopwords (legal-domain enriched)
CUSTOM_STOPWORDS = {
    "section", "offence", "offenses", "punishment", "explanation", "clause", "subsection",
    "act", "said", "shall", "herein", "thereof", "therein", "provided", "may", "every",
    "person", "whoever", "means", "include", "includes", "including", "within", "upon",
    "court", "magistrate", "accused", "provision", "provisions", "case", "cases",
    " offence", " offence.", " offence,", " offence;", " offence:"
}

# Vectorizer configuration (tuned for legal text)
VECT_CFG = {
    "max_df": 0.95,
    "min_df": 1,
    "ngram_range": (1, 2),
    "max_features": None
}

TOP_K_DEFAULT = 5
RANDOM_STATE = 42

# -------------------- Utilities --------------------
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def save_json(path: Path, obj: Any):
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("\xa0", " ")).strip()

# -------------------- HTTP helpers (with retry) --------------------
def request_get(url: str, headers: Optional[Dict[str, str]] = None,
                retries: int = REQUEST_RETRIES, timeout: int = TIMEOUT) -> requests.Response:
    headers = headers or {"User-Agent": USER_AGENT}
    last_exc = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            return resp
        except Exception as e:
            last_exc = e
            time.sleep(0.5 + attempt * 0.5)
    raise last_exc

def fetch_soup(url: str) -> BeautifulSoup:
    resp = request_get(url)
    return BeautifulSoup(resp.content, "html.parser")

# -------------------- Scraper --------------------
def get_chapter_links(base_url: str) -> List[Tuple[str, str]]:
    soup = fetch_soup(base_url)
    chapters = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if re.search(r"chapter_\d{2}\.php", href, re.IGNORECASE):
            full = urljoin(base_url, href)
            title = a.get_text(" ", strip=True) or full
            chapters.append((title, full))
    # Sort by chapter number if present
    def _key(t):
        m = re.search(r"chapter_(\d{2})\.php", t[1], re.IGNORECASE)
        return int(m.group(1)) if m else 999
    chapters.sort(key=_key)
    return chapters

def find_inline_section_headers(soup: BeautifulSoup) -> List[Any]:
    headers = soup.find_all(re.compile(r"^h[1-6]$"))
    section_headers = [h for h in headers if SECTION_RE.search(h.get_text(" ", strip=True) or "")]
    if not section_headers:
        for tag in soup.find_all(["p", "div", "strong", "b", "span"]):
            txt = tag.get_text(" ", strip=True)
            if SECTION_RE.search(txt or ""):
                section_headers.append(tag)
    return section_headers

def collect_following_text_until(all_headers: List[Any], start_tag: Any) -> str:
    parts = []
    for sib in start_tag.find_next_siblings():
        if sib in all_headers:
            break
        parts.append(sib.get_text("\n", strip=True))
    return "\n\n".join(p for p in parts if p).strip()

def extract_sections_from_chapter_inline(chap_soup: BeautifulSoup) -> List[Dict[str, Any]]:
    sections = []
    headers = find_inline_section_headers(chap_soup)
    if not headers:
        return sections
    for h in headers:
        title_text = h.get_text(" ", strip=True)
        content = collect_following_text_until(headers, h)
        if not content:
            nxt = h.find_next_sibling()
            if nxt:
                content = nxt.get_text(" ", strip=True)
        sec_no = None
        m = SECTION_RE.search(title_text or "")
        if m:
            sec_no = m.group(1)
        sections.append({
            "section_number": sec_no,
            "section_title": title_text or "",
            "section_text": content or "",
            "section_url": None
        })
    return sections

def scrape_to_jsonl(base_url: str, out_jsonl: Path, error_log: Path):
    ensure_dir(out_jsonl.parent)
    ensure_dir(error_log.parent)

    chapters = get_chapter_links(base_url)
    print(f"[SCRAPE] Found {len(chapters)} chapter links.")
    all_rows, errors = [], []

    for chap_title, chap_url in chapters:
        print(f"[SCRAPE] Chapter: {chap_title} — {chap_url}")
        try:
            chap_soup = fetch_soup(chap_url)
        except Exception as e:
            err = f"ERROR fetching chapter {chap_url}: {e}"
            print(err)
            errors.append(err)
            continue

        inline_sections = extract_sections_from_chapter_inline(chap_soup)
        if inline_sections:
            print(f"  → {len(inline_sections)} inline sections found")
            for sec in inline_sections:
                all_rows.append({
                    "chapter_title": chap_title,
                    "chapter_url": chap_url,
                    "section_number": sec.get("section_number"),
                    "section_title": sec.get("section_title"),
                    "section_text": sec.get("section_text"),
                    "section_url": None,
                })
            time.sleep(DELAY)
            continue

        # Fallback: save whole chapter if no sections detected
        whole = chap_soup.get_text("\n", strip=True)
        print("  → No sections detected; saving fallback.")
        errors.append(f"NO SECTIONS FOUND in {chap_url}")
        all_rows.append({
            "chapter_title": chap_title,
            "chapter_url": chap_url,
            "section_number": None,
            "section_title": "CHAPTER_TEXT_FALLBACK",
            "section_text": whole[:3000],
            "section_url": chap_url,
        })
        time.sleep(DELAY)

    # Write JSONL
    try:
        with out_jsonl.open("w", encoding="utf-8") as f:
            for r in all_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[SCRAPE] Saved JSONL to: {out_jsonl.resolve()}")
    except Exception as e:
        err = f"ERROR saving JSONL to {out_jsonl}: {e}"
        print(err)
        errors.append(err)

    if errors:
        try:
            with error_log.open("w", encoding="utf-8") as ef:
                ef.write("\n".join(map(str, errors)))
            print(f"[SCRAPE] Saved error log to: {error_log.resolve()}")
        except Exception as e:
            print(f"ERROR saving error log: {e}")

    print(f"[SCRAPE] Total sections saved: {len(all_rows)}")
    if errors:
        print(f"[SCRAPE] There were {len(errors)} logged issues; see the error log.")

# -------------------- NLP Preprocessing --------------------
def try_nltk_setup():
    """Attempt NLTK resource downloads (silent if offline)."""
    if not NLTK_AVAILABLE:
        return False
    ok = True
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        try:
            nltk.download("punkt", quiet=True)
        except Exception:
            ok = False
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        try:
            nltk.download("stopwords", quiet=True)
        except Exception:
            ok = False
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        try:
            nltk.download("wordnet", quiet=True)
        except Exception:
            ok = False
    return ok

def get_stopwords() -> set:
    base = set()
    if NLTK_AVAILABLE:
        try:
            base = set(nltk_stopwords.words("english"))
        except Exception:
            base = set()
    # merge with sklearn English stopwords inside vectorizers later; here we enrich for preprocessing
    return base.union(CUSTOM_STOPWORDS)

def simple_tokenize(text: str) -> List[str]:
    text = normalize_ws(text.lower())
    # remove punctuation to tokens
    tokens = re.findall(r"[a-z0-9]+", text)
    return tokens

def preprocess_text(text: str, use_lemmatize: bool = True) -> List[str]:
    tokens: List[str]
    if NLTK_AVAILABLE:
        try:
            tokens = word_tokenize(text)
            tokens = [t.lower() for t in tokens]
        except Exception:
            tokens = simple_tokenize(text)
    else:
        tokens = simple_tokenize(text)

    sw = get_stopwords()
    tokens = [t for t in tokens if t not in sw and not t.isdigit() and len(t) > 1]

    if use_lemmatize and NLTK_AVAILABLE:
        try:
            lemmatizer = WordNetLemmatizer()
            tokens = [lemmatizer.lemmatize(t) for t in tokens]
        except Exception:
            pass
    return tokens

def preprocess_corpus(docs: Iterable[str], use_lemmatize: bool = True) -> List[List[str]]:
    return [preprocess_text(d or "", use_lemmatize=use_lemmatize) for d in docs]

# -------------------- EDA --------------------
def dataset_description(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n_rows = len(rows)
    chapters = [r.get("chapter_title") for r in rows if r.get("chapter_title")]
    sections = [r.get("section_number") for r in rows if r.get("section_number")]
    n_unique_chapters = len(set(chapters))
    n_sections_with_number = len([s for s in sections if s is not None])
    texts = [normalize_ws(r.get("section_text") or "") for r in rows]
    lengths = [len(t.split()) for t in texts]
    total_tokens = sum(lengths)
    avg_len = float(np.mean(lengths)) if lengths else 0.0
    p50 = float(np.median(lengths)) if lengths else 0.0
    p90 = float(np.percentile(lengths, 90)) if lengths else 0.0

    desc = {
        "dataset_name": "Negotiable Instruments Act (Devgan)",
        "source_url": BASE_URL,
        "n_records": n_rows,
        "n_unique_chapters": n_unique_chapters,
        "n_sections_with_number": n_sections_with_number,
        "total_words_approx": total_tokens,
        "avg_section_length_words": round(avg_len, 2),
        "p50_section_length_words": round(p50, 2),
        "p90_section_length_words": round(p90, 2),
        "fields": ["chapter_title", "chapter_url", "section_number", "section_title", "section_text", "section_url"]
    }
    return desc

def plot_top_unigrams(tokens_list: List[List[str]], out_path: Path, top_n: int = 20):
    all_tokens = [t for toks in tokens_list for t in toks]
    if not all_tokens:
        print("[EDA] No tokens for unigram plot.")
        return
    # Use CountVectorizer on joined tokens to avoid re-tokenization complexities
    texts = [" ".join(toks) for toks in tokens_list]
    vec = CountVectorizer(ngram_range=(1,1), max_df=0.95, min_df=1)
    mat = vec.fit_transform(texts)
    freqs = np.asarray(mat.sum(axis=0)).ravel()
    vocab = np.array(vec.get_feature_names_out())
    idx = np.argsort(freqs)[::-1][:top_n]
    words, counts = vocab[idx], freqs[idx]

    ensure_dir(out_path.parent)
    plt.figure(figsize=(10,6))
    plt.barh(range(len(words))[::-1], counts[::-1])
    plt.yticks(range(len(words))[::-1], words[::-1])
    plt.xlabel("Frequency")
    plt.title(f"Top {top_n} Unigrams")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"[EDA] Saved top unigrams bar chart → {out_path}")

def plot_top_bigrams(tokens_list: List[List[str]], out_path: Path, top_n: int = 20):
    texts = [" ".join(toks) for toks in tokens_list]
    if not any(texts):
        print("[EDA] No tokens for bigram plot.")
        return
    vec = CountVectorizer(ngram_range=(2,2), max_df=0.95, min_df=1)
    mat = vec.fit_transform(texts)
    if mat.shape[1] == 0:
        print("[EDA] No bigrams found.")
        return
    freqs = np.asarray(mat.sum(axis=0)).ravel()
    vocab = np.array(vec.get_feature_names_out())
    idx = np.argsort(freqs)[::-1][:top_n]
    grams, counts = vocab[idx], freqs[idx]

    ensure_dir(out_path.parent)
    plt.figure(figsize=(10,6))
    plt.barh(range(len(grams))[::-1], counts[::-1])
    plt.yticks(range(len(grams))[::-1], grams[::-1])
    plt.xlabel("Frequency")
    plt.title(f"Top {top_n} Bigrams")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"[EDA] Saved top bigrams bar chart → {out_path}")

def plot_length_hist(lengths: List[int], out_path: Path, bins: int = 30):
    if not lengths:
        print("[EDA] No lengths for histogram.")
        return
    ensure_dir(out_path.parent)
    plt.figure(figsize=(10,6))
    plt.hist(lengths, bins=bins)
    plt.xlabel("Section length (words)")
    plt.ylabel("Count")
    plt.title("Distribution of Section Lengths")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"[EDA] Saved section length histogram → {out_path}")

def save_wordcloud(tokens_list: List[List[str]], out_path: Path, max_words: int = 200):
    if not WORDCLOUD_OK:
        print("[EDA] wordcloud package not available; skipping word cloud.")
        return
    text = " ".join(t for toks in tokens_list for t in toks)
    if not text.strip():
        print("[EDA] No tokens for word cloud.")
        return
    ensure_dir(out_path.parent)
    wc = WordCloud(width=1600, height=900, background_color="white", max_words=max_words)
    img = wc.generate(text).to_image()
    img.save(out_path)
    print(f"[EDA] Saved word cloud → {out_path}")

def run_eda(jsonl_path: Path, reports_dir: Path):
    print(f"[EDA] Loading dataset from: {jsonl_path}")
    rows = load_jsonl(jsonl_path)
    print(f"[EDA] Loaded {len(rows)} records.")

    desc = dataset_description(rows)
    ensure_dir(reports_dir)
    save_json(reports_dir / "dataset_summary.json", desc)
    print("[EDA] Dataset summary saved →", (reports_dir / "dataset_summary.json").resolve())

    texts = [normalize_ws(r.get("section_text") or "") for r in rows]
    lengths = [len(t.split()) for t in texts]

    # Preprocess (tokenize + stopwords + lemmatize)
    if NLTK_AVAILABLE:
        try_nltk_setup()
    tokens_list = preprocess_corpus(texts, use_lemmatize=True)

    # Vocabulary size
    vocab = set(t for toks in tokens_list for t in toks)
    vocab_size = len(vocab)
    print(f"[EDA] Approx vocabulary size (after preprocessing): {vocab_size}")

    # Save simple stats too
    stats = {
        "vocab_size_after_preprocessing": vocab_size,
        "num_records": len(rows),
        "avg_length_words": float(np.mean(lengths)) if lengths else 0.0,
        "median_length_words": float(np.median(lengths)) if lengths else 0.0,
        "min_length_words": int(np.min(lengths)) if lengths else 0,
        "max_length_words": int(np.max(lengths)) if lengths else 0
    }
    save_json(reports_dir / "eda_stats.json", stats)

    # Plots
    plot_top_unigrams(tokens_list, reports_dir / "top_unigrams.png", top_n=20)
    plot_top_bigrams(tokens_list, reports_dir / "top_bigrams.png", top_n=20)
    plot_length_hist(lengths, reports_dir / "section_length_hist.png", bins=30)
    save_wordcloud(tokens_list, reports_dir / "wordcloud.png", max_words=250)

    # Also dump top n-grams as JSON for grading
    texts_joined = [" ".join(toks) for toks in tokens_list]
    uni_vec = CountVectorizer(ngram_range=(1,1), max_df=0.95, min_df=1)
    bi_vec  = CountVectorizer(ngram_range=(2,2), max_df=0.95, min_df=1)
    if any(texts_joined):
        uni = uni_vec.fit_transform(texts_joined)
        bi = bi_vec.fit_transform(texts_joined)
        uni_freqs = np.asarray(uni.sum(axis=0)).ravel()
        bi_freqs  = np.asarray(bi.sum(axis=0)).ravel()
        top_u_idx = np.argsort(uni_freqs)[::-1][:50]
        top_b_idx = np.argsort(bi_freqs)[::-1][:50]
        top_unigrams = [{"term": t, "count": int(uni_freqs[i])} for t, i in zip(uni_vec.get_feature_names_out()[top_u_idx], top_u_idx)]
        top_bigrams  = [{"term": t, "count": int(bi_freqs[i])}  for t, i in zip(bi_vec.get_feature_names_out()[top_b_idx], top_b_idx)]
        save_json(reports_dir / "top_unigrams.json", top_unigrams)
        save_json(reports_dir / "top_bigrams.json", top_bigrams)
        print("[EDA] Saved top n-grams JSON →", (reports_dir / "top_unigrams.json").resolve(), "and top_bigrams.json")

    # Friendly terminal summary
    print("\n========== EDA SUMMARY ==========")
    print(json.dumps(desc, indent=2))
    print("Extra stats:", json.dumps(stats, indent=2))
    print("Plots saved to:", reports_dir.resolve())
    print("=================================\n")

# -------------------- Retrieval: index build & search --------------------
def normalize_text_for_vectorizer(text: str) -> str:
    """Light normalization feeding vectorizers; TfidfVectorizer will also apply stopwords/ngrams."""
    return re.sub(r"[^0-9a-z\s]", " ", normalize_ws(text.lower()))

def build_index(docs: List[Dict[str, Any]], vectorizer_config: Dict = None):
    texts: List[str] = []
    metadata: List[Dict[str, Any]] = []

    for rec in docs:
        parts = []
        if rec.get("section_title"):
            parts.append(rec["section_title"])
        if rec.get("section_text"):
            parts.append(rec["section_text"])
        meta = rec.get("meta") or {}
        for v in meta.values():
            if v:
                parts.append(str(v))
        full = " \n ".join(parts)
        texts.append(normalize_text_for_vectorizer(full))
        metadata.append({
            "chapter_title": rec.get("chapter_title"),
            "chapter_url": rec.get("chapter_url"),
            "section_number": rec.get("section_number"),
            "section_title": rec.get("section_title"),
            "section_text": rec.get("section_text"),
            "section_url": rec.get("section_url"),
            "meta": meta
        })

    cfg = dict(VECT_CFG)
    if vectorizer_config:
        cfg.update(vectorizer_config)

    # Build enriched stopwords for vectorizer
    from sklearn.feature_extraction import text as sk_text
    base_stop = set(sk_text.ENGLISH_STOP_WORDS)
    final_stop = list(base_stop.union(CUSTOM_STOPWORDS))

    vectorizer = TfidfVectorizer(
        max_df=cfg["max_df"],
        min_df=cfg["min_df"],
        ngram_range=cfg["ngram_range"],
        stop_words=final_stop,
        max_features=cfg["max_features"]
    )
    tfidf_matrix = vectorizer.fit_transform(texts)

    # Map section number -> row index
    section_lookup = {}
    for idx, m in enumerate(metadata):
        sn = m.get("section_number")
        try:
            if sn is not None:
                # handle alphanumeric like "138A" by keeping as string key too
                key_int = int(re.match(r"(\d+)", str(sn)).group(1)) if re.match(r"(\d+)", str(sn)) else None
                if key_int is not None:
                    section_lookup[key_int] = idx
                section_lookup[str(sn)] = idx
        except Exception:
            section_lookup[str(sn)] = idx

    return {
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "metadata": metadata,
        "section_lookup": section_lookup,
    }

def save_index(index_data: Dict[str, Any], path: Path):
    ensure_dir(path.parent)
    joblib.dump(index_data, path)
    print(f"[BUILD] Saved index → {path.resolve()}")

def try_load_index(path: Path, error_log: Path):
    try:
        idx = joblib.load(path)
        return idx
    except Exception as e:
        tb = traceback.format_exc()
        ensure_dir(error_log.parent)
        with open(error_log, "w", encoding="utf-8") as ef:
            ef.write(f"Failed to load index: {e}\n{tb}")
        return None

def search_index(index_data: Dict[str, Any], query: str, top_k: int = TOP_K_DEFAULT):
    vec = index_data["vectorizer"].transform([normalize_text_for_vectorizer(query)])
    cosine_similarities = linear_kernel(vec, index_data["tfidf_matrix"]).flatten()
    top_indices = cosine_similarities.argsort()[::-1][:top_k]
    results = []
    for idx in top_indices:
        score = float(cosine_similarities[idx])
        if score <= 0:
            continue
        md = dict(index_data["metadata"][idx])
        md["score"] = score
        results.append(md)
    return results

def get_by_section_number(index_data: Dict[str, Any], number: str):
    # support both "138" and "138A"
    key = str(number).strip()
    try:
        key_int = int(re.match(r"(\d+)", key).group(1)) if re.match(r"(\d+)", key) else None
    except Exception:
        key_int = None
    if key in index_data["section_lookup"]:
        idx = index_data["section_lookup"][key]
        return index_data["metadata"][idx]
    if key_int is not None and key_int in index_data["section_lookup"]:
        idx = index_data["section_lookup"][key_int]
        return index_data["metadata"][idx]
    return None

# -------------------- CLI --------------------
def main():
    parser = argparse.ArgumentParser(
        description="NIA End-to-End Project (Scrape, EDA, Preprocess, Retrieval) — CLI"
    )
    # Actions
    parser.add_argument("--scrape", action="store_true", help="Scrape Devgan NIA → JSONL")
    parser.add_argument("--eda", action="store_true", help="Run dataset description + EDA → reports (PNGs/JSON)")
    parser.add_argument("--build", action="store_true", help="Build TF-IDF index (joblib)")
    parser.add_argument("--search", type=str, help="Search query text")
    parser.add_argument("--section", type=str, help="Fetch by section number (e.g., 138 or 138A)")
    parser.add_argument("--k", type=int, default=TOP_K_DEFAULT, help="Number of search results to show")

    # Paths
    parser.add_argument("--base_url", type=str, default=BASE_URL, help="Base URL for scraper")
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR), help="Where to store scraped JSONL/errors")
    parser.add_argument("--reports_dir", type=str, default=str(DEFAULT_REPORTS_DIR), help="Where to save EDA outputs")
    parser.add_argument("--models_dir", type=str, default=str(DEFAULT_MODELS_DIR), help="Where to store joblib index")

    parser.add_argument("--input_jsonl", type=str, default=str(DEFAULT_JSONL), help="Input JSONL for EDA/BUILD")
    parser.add_argument("--index_path", type=str, default=str(DEFAULT_INDEX_PATH), help="Path to joblib index file")

    args = parser.parse_args()

    # Resolve paths
    output_dir = Path(args.output_dir)
    reports_dir = Path(args.reports_dir)
    models_dir = Path(args.models_dir)
    input_jsonl = Path(args.input_jsonl)
    index_path = Path(args.index_path)

    error_log = output_dir / "nia_errors.log"
    load_error_log = models_dir / "nia_index_load_error.log"

    # Orchestrate
    if args.scrape:
        print("[RUN] SCRAPE")
        ensure_dir(output_dir)
        scrape_to_jsonl(args.base_url, out_jsonl=input_jsonl, error_log=error_log)
        # If user wants only scrape, exit after
        if not (args.eda or args.build or args.search or args.section):
            return

    if args.eda:
        print("[RUN] EDA")
        if not input_jsonl.exists():
            print(f"[EDA] Input JSONL not found: {input_jsonl} — run with --scrape or specify --input_jsonl")
            return
        run_eda(input_jsonl, reports_dir)

    if args.build:
        print("[RUN] BUILD")
        if not input_jsonl.exists():
            print(f"[BUILD] Input JSONL not found: {input_jsonl} — run with --scrape or specify --input_jsonl")
            return
        docs = load_jsonl(input_jsonl)
        print(f"[BUILD] Loaded {len(docs)} records. Building index...")
        idx = build_index(docs)
        ensure_dir(models_dir)
        save_index(idx, index_path)
        print("[BUILD] Index built successfully.")

    # At this point, any search/section operations need an index
    if args.search or args.section:
        if not index_path.exists():
            print(f"[INDEX] Not found at {index_path}. Build first with --build.")
            return
        index = try_load_index(index_path, error_log=load_error_log)
        if index is None:
            print(f"[INDEX] Failed to load index. See {load_error_log} for details.")
            return

        if args.section:
            res = get_by_section_number(index, args.section)
            if not res:
                print(f"[SECTION] {args.section} not found.")
            else:
                print(json.dumps(res, indent=2, ensure_ascii=False))
            # if both provided, we continue to search too

        if args.search:
            results = search_index(index, args.search, top_k=args.k)
            if not results:
                print("[SEARCH] No results found.")
            else:
                for r in results:
                    print("=" * 72)
                    print(f"Section {r.get('section_number')}: {r.get('section_title')}")
                    print(f"Score: {r['score']:.4f}")
                    text_snippet = (r.get('section_text') or "")[:800].replace("\n", " ")
                    print(f"Text: {text_snippet}...")
        return

    if not (args.scrape or args.eda or args.build):
        # No action supplied
        parser.print_help()

if __name__ == "__main__":
    main()
