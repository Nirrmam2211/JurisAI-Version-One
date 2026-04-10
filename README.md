<!-- Improved compatibility of back to top link: See: https://github.com/othneildrew/Best-README-Template/pull/73 -->
<a name="readme-top"></a>

<br />
<div align="center">
  <a href="https://github.com/Isa1asN/local-rag">
    <div style="background-color: white;">
      <img src="images/logoimg.png" alt="Logo">
    </div>
  </a>

<h1 align="center">JurisAI - Legal Research Assistant</h1>

  <p align="center">
    An intelligent legal research assistant for Indian laws (HMA, IPC, NIA) powered by Retrieval-Augmented Generation (RAG)
  </p>
</div>

<!-- TABLE OF CONTENTS -->
<details>
  <summary>Table of Contents</summary>
  <ol>
    <li><a href="#about-the-project">About The Project</a></li>
    <li><a href="#project-phases">Project Phases</a></li>
    <li><a href="#features">Features</a></li>
    <li><a href="#prerequisites">Prerequisites</a></li>
    <li><a href="#installation">Installation</a></li>
    <li><a href="#phase-1-web-scraping">Phase 1: Web Scraping</a></li>
    <li><a href="#phase-2-rag-implementation">Phase 2: RAG Implementation</a></li>
    <li><a href="#usage">Usage</a></li>
    <li><a href="#project-structure">Project Structure</a></li>
    <li><a href="#how-it-works">How It Works</a></li>
    <li><a href="#license">License</a></li>
  </ol>
</details>

## About The Project

JurisAI is a locally-run Legal Research Assistant that leverages Retrieval-Augmented Generation (RAG) to help users research Indian legal statutes. It specializes in three key acts:

* **Hindu Marriage Act (HMA)**
* **Indian Penal Code (IPC)**
* **National Investigation Agency Act (NIA)**

The application allows users to ask natural language questions about these acts and receive accurate, cited responses based on the actual legal text. All processing happens locally - no internet required after initial setup!

## Project Phases

This project is developed in two distinct phases:

1. **Phase 1 - Web Scraping**: Automated collection and structuring of legal acts from online sources
2. **Phase 2 - RAG Implementation**: Building the intelligent question-answering system using the scraped data

## Features

* **Legal Expertise**: Specialized in HMA, IPC, and NIA acts
* **Offline Operation**: Runs completely locally with no external APIs
* **Accurate Responses**: Provides cited answers from actual legal texts
* **Privacy Focused**: All data remains on your machine
* **Extensible**: Ability to add custom PDF documents for analysis
* **Intuitive UI**: Clean chat interface built with Streamlit

## Prerequisites

Before you begin, ensure you have the following installed:

* **Python 3.8+**
* **Ollama** (for local LLM and embeddings)

## Installation

1. **Install Ollama**

   Download and install Ollama from [https://ollama.ai](https://ollama.ai)

2. **Pull Required Models**

    ```bash
    # Pull the main LLM (or use the one configured in rag.py)
    ollama pull gpt-oss:120b-cloud
    
    # Pull the embedding model
    ollama pull mxbai-embed-large
    ```

3. **Create Virtual Environment (Recommended)**

   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On macOS/Linux
   source venv/bin/activate
   ```

4. **Install Python Dependencies**

   ```bash
   pip install -r requirements.txt
   ```

## Phase 1: Web Scraping

The Web Scraping phase is responsible for collecting legal data from online sources and structuring it for use in the RAG system.

### Components

* **Web Scrappers**: Automated scripts that extract legal acts from devgan.in
* **Data Processing Scripts**: Transform raw scraped data into structured JSONL format
* **Analysis Tools**: Jupyter notebooks for data exploration and visualization
* **Pre-built Models**: Index files for fast retrieval (`.joblib`)

### Key Files

* `Agent3_scraper_to_jsonl.py` - Main scraping script for BNS, IDA, and CrPC acts
* `hma_project.py`, `ipc_project.py`, `nia_project.py` - Individual act processing scripts
* `Legal_Acts_Data_Analysis_Project.ipynb` - Data analysis and visualization notebook
* `agent3_retrieval_cli.py` - Command-line interface for legal information retrieval

### Data Sources

The scraper targets legal acts from [devgan.in](https://devgan.in)

### Output

The scraping process generates structured JSONL files in the `Web Scrapping/data/` directory:
* `Agent3_BNS_IDA_CrPC.jsonl` - Combined data from all three acts
* Individual act files for HMA, IPC, and NIA

## Phase 2: RAG Implementation

The RAG (Retrieval-Augmented Generation) phase builds the intelligent question-answering system using the data collected in Phase 1.

### Prepare Legal Data

The application requires vector embeddings of the legal acts to be generated:
   
```bash
..\venv\Scripts\python utils/load_data.py
```
   
This will create embeddings in the `embeddings/legal_db` directory.

## Usage

1. **Run the Application**

   ```bash
   # From the Phase_2 directory:
   ..\venv\Scripts\python -m streamlit run main.py
   ```

2. **Login / Authentication**

   * **First Time User**: Click on the **"📝 Create Account"** tab.
   * Enter a unique username and a secure password.
   * Once created, switch back to **"🔒 Login"** and enter your credentials.
   * All user data is stored locally in `data/users.json` using bcrypt hashing.

3. **Interact with the Assistant**

   * Open your browser to the URL provided by Streamlit (typically `http://localhost:8501`)
   * Ask questions about Indian laws in natural language
   * Examples:
     * "Can husband and wife divorce by mutual consent?"
     * "What is the punishment for theft under IPC?"
     * "Under what circumstances can the NIA investigate a case?"

3. **Customize Settings**

   * Adjust Top-K Results (number of legal sections retrieved) using the slider
   * Control Response Creativity with the temperature setting
   * Clear chat history with the "Clear Chat" button

## Project Structure

```
Juris AI/
├── Web Scrapping/           # Phase 1: Web scraping and data processing
│   ├── data/                # Scraped legal act data (JSONL format)
│   ├── models/              # Pre-built retrieval models
│   ├── *.py                 # Scraping and processing scripts
│   └── *.ipynb              # Jupyter notebooks for analysis
├── data/                    # Legal act data files (JSONL format)
├── embeddings/              # Generated vector embeddings
│   └── legal_db/           # Persistent ChromaDB for legal acts
├── prompts/                 # System prompt templates
│   ├── qa_prompt.txt
│   ├── research_prompt.txt
│   └── system_prompt.txt
├── utils/                   # Utility modules
│   ├── evaluation.py
│   ├── filters.py
│   └── load_data.py
├── main.py                  # Streamlit application entry point
├── rag.py                   # Core RAG implementation
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## How It Works

1. **Data Preparation**: Legal acts are processed from structured JSONL files and converted into vector embeddings using Ollama's `mxbai-embed-large` model.

2. **Vector Storage**: Embeddings are stored in a local ChromaDB vector database for efficient retrieval.

3. **Query Processing**: When a user submits a question:
   * The query is embedded using the same model
   * Similar legal sections are retrieved from the vector database
   * Context and question are passed to the configured LLM (default: `gpt-oss:120b-cloud`) via Ollama
   * Response is formatted with citations and returned to the user

## Troubleshooting

### Build Failures (`py-rust-stemmers`)
If you encounter errors related to `py-rust-stemmers` or `fastembed` during installation, ensure you have a Rust compiler installed. Alternatively, `fastembed` has been removed from the default `requirements.txt` to prioritize local Ollama embeddings, which do not require additional compilers.

### Ollama Connection Errors
If `test_ollama.py` returns a `'name'` error, it is likely due to an update in the `ollama` python library. The code has been updated to handle both dictionary and object-based responses from the Ollama API.

4. **Response Generation**: Answers are generated in a consistent format with:
   * Legal basis and explanations
   * Precise citations to relevant sections
   * Educational disclaimer

## License

This project is licensed under the MIT License - see the [LICENSE.txt](LICENSE.txt) file for details.