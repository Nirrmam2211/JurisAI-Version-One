"""
utils/load_data.py (OLLAMA VERSION)
----------------------------------
Builds unified Chroma vector DB for HMA, IPC, NIA using local Ollama embeddings.
"""

import json
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings

DATA_DIR = Path("data")
EMBED_DIR = Path("embeddings") / "legal_db"
EMBED_DIR.mkdir(parents=True, exist_ok=True)

FILES = [
    DATA_DIR / "hma_full.jsonl",
    DATA_DIR / "ipc_full.jsonl",
    DATA_DIR / "nia_full.jsonl",
]

# --- Change here ---
EMBED_MODEL = "mxbai-embed-large"  # Any Ollama embedding model
# -------------------

def load_jsonl(filepath: Path):
    docs = []
    if not filepath.exists():
        print(f"[WARN] Missing file: {filepath}")
        return docs

    with filepath.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            section_text = record.get("section_text") or record.get("text") or ""
            section_title = record.get("section_title") or ""
            section_number = record.get("section_number") or ""
            chapter = record.get("chapter_title") or ""
            act_name = filepath.stem.replace("_full", "").upper()

            if not section_text.strip():
                continue

            meta = {
                "act": act_name,
                "section_number": section_number,
                "section_title": section_title,
                "chapter_title": chapter,
                "source": filepath.name,
            }

            content = f"{section_title}\n\n{section_text}"
            docs.append(Document(page_content=content, metadata=meta))
    return docs


def build_vectorstore():
    all_docs = []
    for file in FILES:
        all_docs.extend(load_jsonl(file))

    if not all_docs:
        print("[ERROR] No documents found. Check data folder.")
        return

    print(f"[INFO] Loaded {len(all_docs)} legal sections from {len(FILES)} Acts.")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    split_docs = splitter.split_documents(all_docs)
    print(f"[INFO] Split into {len(split_docs)} chunks.")

    # 🧠 Use Ollama for embeddings
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    db = Chroma.from_documents(split_docs, embedding=embeddings, persist_directory=str(EMBED_DIR))
    db.persist()
    print(f"[✅] Persisted Ollama vectorstore to {EMBED_DIR.resolve()}")


if __name__ == "__main__":
    build_vectorstore()
