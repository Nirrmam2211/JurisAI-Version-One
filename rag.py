"""
rag.py — Legal RAG Agent for Streamlit + Ollama
-----------------------------------------------
• Loads prebuilt vectorstore (HMA, IPC, NIA)
• Optional PDF upload ingestion
• Uses Ollama (llama3) for reasoning
• Works offline
"""

import chromadb
from pathlib import Path
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders.pdf import PyPDFLoader
from langchain_community.vectorstores.utils import filter_complex_metadata
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

class ChatLaw:
    """Unified Legal + PDF RAG agent."""
    def __init__(self):
        # Core models
        self.llm = ChatOllama(model="gpt-oss:120b-cloud", temperature=0.1)
        self.embeddings = OllamaEmbeddings(model="mxbai-embed-large")
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

        # Prebuilt legal vector DB (acts)
        self.persist_dir = Path("embeddings/legal_db")
        self.db = None
        self.retriever = None
        self.chain = None

        # Prompt template
        # Prompt template with Persona and Language
        self.prompt = PromptTemplate.from_template(
            """You are JurisAi — an intelligent legal AI assistant.
When asked about Indian laws, answer using the retrieved acts (HMA, IPC, NIA) and any uploaded documents. Always cite the section numbers or act names.
If the question is conversational or unrelated to law, answer it normally and helpfully based on your general knowledge.

You must adopt the persona of an advisor speaking to a: **{persona}**.
- If providing advice to a "Normal Citizen", explain the law simply, practically, and avoid excessive jargon. 
- If advising a "Police Officer", focus on enforcement steps, IPC sections, arrest/FIR procedures, and legal limits.
- If advising a "Legal Professional", use formal legal terminology, cite exact subsections, and focus on jurisprudential nuances.

CRITICAL INSTRUCTION: You MUST translate and write your entire final answer in the following language: **{language}**. Do not provide English unless selected.

Question: {question}
Context: {context}
Answer:"""
        )

        # Try to load existing Acts DB
        self.load_acts()

    # -------------------------------------------------------------
    def format_context(self, docs):
        """Format documents for better readability in the prompt."""
        formatted_docs = []
        for doc in docs:
            # Extract metadata
            act = doc.metadata.get('act', 'Unknown Act')
            section = doc.metadata.get('section_number', 'Unknown Section')
            title = doc.metadata.get('section_title', 'Untitled Section')
            
            # Format the document content
            formatted_doc = f"[{act}, Section {section} - {title}]\n{doc.page_content}"
            formatted_docs.append(formatted_doc)
        
        return "\n\n".join(formatted_docs)

    # -------------------------------------------------------------
    def load_acts(self):
        """Loads prebuilt legal acts vectorstore (hma/ipc/nia)."""
        if not self.persist_dir.exists():
            print("[WARN] Legal DB not found. Run utils/load_data.py first.")
            return
        
        # Create Chroma client with proper settings
        chroma_client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.db = Chroma(client=chroma_client, embedding_function=self.embeddings)
        self.retriever = self.db.as_retriever(search_kwargs={"k": 4})
        print("[OK] Loaded prebuilt Legal Acts DB (HMA + IPC + NIA).")

        # Create chain using the new Langchain approach with context formatting
        self.chain = (
            {
                "context": lambda x: self.format_context(self.retriever.invoke(x["question"])), 
                "question": lambda x: x["question"],
                "persona": lambda x: x["persona"],
                "language": lambda x: x["language"]
            }
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

    # -------------------------------------------------------------
    def ingest(self, pdf_path):
        """Optionally ingest a user-uploaded PDF."""
        loader = PyPDFLoader(file_path=pdf_path)
        docs = loader.load()
        chunks = self.text_splitter.split_documents(docs)
        chunks = filter_complex_metadata(chunks)
        print(f"[INFO] Ingested {len(chunks)} chunks from PDF.")

        # Merge uploaded doc into temporary Chroma store
        temp_db = Chroma.from_documents(chunks, embedding=self.embeddings)
        combined = [self.db, temp_db] if self.db else [temp_db]
        # Use the underlying client from the first db if it exists
        if self.db:
            retriever_db = self.db
        else:
            retriever_db = temp_db
        self.retriever = retriever_db.as_retriever(search_kwargs={"k": 4})

        # Create chain using the new Langchain approach with context formatting
        self.chain = (
            {
                "context": lambda x: self.format_context(self.retriever.invoke(x["question"])), 
                "question": lambda x: x["question"],
                "persona": lambda x: x["persona"],
                "language": lambda x: x["language"]
            }
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

    # -------------------------------------------------------------
    def ask(self, query: str, persona: str = "Normal Citizen", language: str = "English"):
        """Query the system."""
        if not self.chain:
            return "⚠️ Please build or load a legal vectorstore first."
        try:
            res = self.chain.invoke({"question": query, "persona": persona, "language": language})
            return res
        except Exception as e:
            return f"[ERROR] {e}"

    # -------------------------------------------------------------
    def clear(self):
        """Reset state."""
        self.db = None
        self.retriever = None
        self.chain = None
        self.load_acts()
