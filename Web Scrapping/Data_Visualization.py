# This is the Code for Data Analysis ,Preprocessing and EDA through JSONL Fill from web scraping.
# Text Cleaning & Normalization
    # Steps:
    # Lowercasing
    # Remove punctuation/numbers
    #Tokenization
    # Stopword removal (standard + legal custom stopwords)
    # Lemmatization (normalize word forms)

# Exploratory Data Analysis (EDA)
        # 4.1. Tokenization Analysis
        # 4.2. Text Statistics
        # 4.3. Visualizations
        # 4.4. Word Cloud Visualization
        # 4.5. Metadata Analysis



# 1. Import Required Libraries
import pandas as pd
import numpy as np
import json
import re
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer
from wordcloud import WordCloud 

# 2. Load and Inspect the Dataset

def load_jsonl(file_path):
    """
    Loads a JSONL (JSON Lines) file into a list of dictionaries.
    Each line in the file is expected to be a valid JSON object.
    """
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            # Ensure the line is not empty before parsing
            if line.strip():
                data.append(json.loads(line))
    return data

# --- Path to the dataset file ---
file_path =  r"Other Parts\Agent3_BNS_IDA_CrPC.jsonl"  

try:
    legal_data = load_jsonl(file_path)
    df = pd.DataFrame(legal_data)
    print(f"\n Dataset successfully loaded from '{file_path}'!")
    print(f"Total Records: {len(legal_data)}")
    print("\nDataset Info:")
    df.info()

except FileNotFoundError:
    print(f" Error: The file '{file_path}' was not found.")
    # Exit or handle the error appropriately if the file is essential
    df = pd.DataFrame() # Create an empty DataFrame to avoid further errors


# 3. Text Pre-processing
# Initialize the lemmatizer for reducing words to their base form
lemmatizer = WordNetLemmatizer()
# Load standard English stop words
stop_words = set(stopwords.words('english'))

# Add custom legal and dataset-specific stop words
custom_stopwords = {
    'section', 'act', 'code', 'shall', 'may', 'provided', 'notwithstanding',
    'thereof', 'hereof', 'aforesaid', 'hereinafter', 'whereas', 'bns',
    'crpc', 'ida', 'evidence', 'procedure', 'sanahita', 'bharatiya', 'nagarik',
    'suraksha', 'adhiniyam'
}
stop_words.update(custom_stopwords)

if not df.empty:

    def preprocess_text(text):
        """
        A comprehensive text cleaning and preprocessing pipeline for legal documents.
        """
        if not isinstance(text, str):
            return ""
        # 1. Convert text to lowercase
        text = text.lower()
        # 2. Remove punctuation and special characters, keeping only words and spaces
        text = re.sub(r'[^\w\s]', '', text)
        # 3. Remove numbers
        text = re.sub(r'\d+', '', text)
        # 4. Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        # 5. Tokenize the text into words
        tokens = word_tokenize(text)
        # 6. Remove stop words and short tokens (less than 3 characters)
        tokens = [token for token in tokens if token not in stop_words and len(token) > 2]
        # 7. Lemmatize tokens to their root form (e.g., 'courts' -> 'court')
        tokens = [lemmatizer.lemmatize(token) for token in tokens]
        return ' '.join(tokens)

    print("\n Applying text preprocessing to 'section_text' and 'section_title'...")
    df['section_text_clean'] = df['section_text'].apply(preprocess_text)
    df['section_title_clean'] = df['section_title'].apply(preprocess_text)
    print(" Preprocessing complete!")


# 4. Exploratory Data Analysis (EDA)
if not df.empty:
    # 4.1. Tokenization Analysis
    def get_all_tokens(text_series):
        """Helper function to get a flat list of all tokens from a series of texts."""
        all_tokens = []
        for text in text_series.dropna():
            tokens = word_tokenize(str(text).lower())
            all_tokens.extend(tokens)
        return all_tokens

    original_tokens = get_all_tokens(df['section_text'])
    clean_tokens = get_all_tokens(df['section_text_clean'])

    print("\n---  Tokenization Analysis ---")
    print(f"Original Tokens: {len(original_tokens):,}")
    print(f"Clean Tokens (after preprocessing): {len(clean_tokens):,}")
    if len(original_tokens) > 0:
        reduction = (1 - len(clean_tokens) / len(original_tokens)) * 100
        print(f"Token Count Reduction: {reduction:.1f}%")

    # 4.2. Text Statistics
    df['word_count'] = df['section_text'].apply(lambda x: len(str(x).split()))
    df['sentence_count'] = df['section_text'].apply(lambda x: len(sent_tokenize(str(x))))
    df['char_count'] = df['section_text'].apply(lambda x: len(str(x)))

    print("\n---  Text Statistics (per section) ---")
    print(f"Average Word Count: {df['word_count'].mean():.1f}")
    print(f"Average Sentence Count: {df['sentence_count'].mean():.1f}")
    print(f"Longest Section: {df['word_count'].max():,} words")

    # 4.3. Visualizations
    print("\n Generating visualizations...")

    # Create a figure for the 2x2 grid of plots
    fig, axes = plt.subplots(2, 2, figsize=(18, 14), constrained_layout=True)
    fig.suptitle('Exploratory Data Analysis of BNS, CrPC, and IDA Acts', fontsize=22, fontweight='bold')

    # Plot 1: Distribution of sections by act
    act_counts = df['act_code'].value_counts()
    sns.barplot(x=act_counts.index, y=act_counts.values, ax=axes[0, 0], palette='viridis')
    axes[0, 0].set_title('Number of Sections per Legal Act', fontsize=16, fontweight='bold')
    axes[0, 0].set_xlabel('Legal Act', fontsize=12)
    axes[0, 0].set_ylabel('Number of Sections', fontsize=12)
    for i, v in enumerate(act_counts.values):
        axes[0, 0].text(i, v + 1, str(v), ha='center', fontweight='bold')

    # Plot 2: Top 15 most common words (after cleaning)
    word_freq = Counter(clean_tokens).most_common(15)
    word_df = pd.DataFrame(data=word_freq, columns=['Word', 'Frequency'])  # type: ignore
    sns.barplot(data=word_df, x='Frequency', y='Word', ax=axes[0, 1], palette='plasma')
    axes[0, 1].set_title('Top 15 Most Common Words (Post-Preprocessing)', fontsize=16, fontweight='bold')
    axes[0, 1].set_xlabel('Frequency', fontsize=12)
    axes[0, 1].set_ylabel('Word', fontsize=12)

    # Plot 3: Distribution of word counts per section
    sns.histplot(data=df, x='word_count', bins=40, ax=axes[1, 0], color='teal')
    mean_wc = df['word_count'].mean()
    axes[1, 0].axvline(mean_wc, color='red', linestyle='--', label=f"Mean: {mean_wc:.1f}")
    axes[1, 0].set_title('Distribution of Word Counts per Section', fontsize=16, fontweight='bold')
    axes[1, 0].set_xlabel('Word Count', fontsize=12)
    axes[1, 0].set_ylabel('Frequency', fontsize=12)
    axes[1, 0].set_xlim(0, 1000) # Sets the x-axis limit from 0 to 2000
    axes[1, 0].legend()


    # Plot 4: Word count distribution by Act
    sns.boxplot(x='act_code', y='word_count', data=df, ax=axes[1, 1], palette='viridis')
    axes[1, 1].set_title('Word Count Distribution by Act', fontsize=16, fontweight='bold')
    axes[1, 1].set_xlabel('Legal Act', fontsize=12)
    axes[1, 1].set_ylabel('Word Count', fontsize=12)
    axes[1, 1].set_ylim(0, df['word_count'].quantile(0.95)) # Limit y-axis for readability
    plt.show()



    # 4.4. Word Cloud Visualization
    def generate_wordcloud(text, stopwords_set, title):
            """Generates and displays a word cloud from a single string of text."""
            wordcloud = WordCloud(
                width=800,
                height=400,
                background_color='white',
                stopwords=stopwords_set, # Use the stopwords from this script
                colormap='viridis',
                max_words=150
            ).generate(text)

            plt.figure(figsize=(12, 8))
            plt.imshow(wordcloud, interpolation='bilinear')
            plt.axis('off')
            plt.title(title, fontsize=18, fontweight='bold', pad=20)
            plt.show()

    print("\n Generating word cloud...")
        # Combine all original (uncleaned) section texts into a single string
    all_section_text = ' '.join(df['section_text'].dropna())

        # Generate the word cloud using the predefined stop_words set from this script
    generate_wordcloud(all_section_text, stop_words, "Most Frequent Words in Legal Texts")




    # 5. Metadata Analysis
    if not df.empty:
        def analyze_metadata(df):
            """Extracts and counts occurrences of each key in the 'meta' column."""
            meta_counts = defaultdict(int)
            for meta_dict in df['meta'].dropna():
                if isinstance(meta_dict, dict):
                    for key in meta_dict.keys():
                        meta_counts[key] += 1
            return meta_counts

        meta_field_counts = analyze_metadata(df)

        print("\n---  Metadata Field Analysis ---")
        if meta_field_counts:
            # Sort fields by count for better presentation
            sorted_meta = sorted(meta_field_counts.items(), key=lambda x: x[1], reverse=True)

            for field, count in sorted_meta:
                percentage = (count / len(df)) * 100
                print(f"- {field:<15}: {count:4} sections ({percentage:.1f}%)")

            # Create a new figure for metadata visualization
            plt.figure(figsize=(14, 8))
            meta_df = pd.DataFrame(data=sorted_meta, columns=['Field', 'Count'])  # type: ignore
            sns.barplot(data=meta_df, x='Count', y='Field', palette='magma')
            plt.title('Metadata Field Coverage Across All Sections', fontsize=18, fontweight='bold')
            plt.xlabel('Number of Sections', fontsize=12)
            plt.ylabel('Metadata Field', fontsize=12)
            plt.tight_layout()
            plt.show()
        else:
            print("No valid metadata found in the 'meta' column.")

print("\n Analysis script finished.")