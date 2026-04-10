"""
utils/filters.py

Simple domain guardrail to allow only legal queries.
Customize LEGAL_KEYWORDS as needed for broader coverage.
"""

LEGAL_KEYWORDS = [
    "law", "act", "statute", "section", "case", "court", "judgment", "judgement",
    "petition", "writ", "crime", "offence", "offense", "contract", "tort",
    "liability", "negligence", "punishment", "sentence", "appeal", "ipc", "nia",
    "hma", "constitution", "clause", "regulation", "rule",
    "divorce", "marriage", "married", "marry", "wife", "husband", "spouse",
    "property", "inheritance", "rights", "legal", "custody", "alimony",
    "maintenance", "separation", "dowry", "complaint", "arrest", "bail",
    "evidence", "witness", "accused", "victim", "prosecutor", "defendant",
    "trial", "hearing", "advocate", "lawyer", "attorney", "injunction"
]

def is_legal_query(query: str) -> bool:
    q = (query or "").lower()
    return any(k in q for k in LEGAL_KEYWORDS)

def filter_non_legal(query: str) -> str:
    if not is_legal_query(query):
        return "⚖️ I can only answer questions related to law, legal rights, statutes, cases, and regulations."
    return None
