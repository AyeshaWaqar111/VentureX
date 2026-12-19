"""Search local Pakistani business cases for the historical agent."""

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore

from .config import DATA_DIR

CORPUS = Path(__file__).resolve().parents[1] / "data" / "cases.json"


def read_cases(database: Path) -> list[dict]:
    """Read the SQLite case library and refresh it when cases.json changes."""
    database.parent.mkdir(parents=True, exist_ok=True)
    content = CORPUS.read_bytes()
    # The file hash changes when a case is edited, so we can reuse unchanged rows.
    version = hashlib.sha256(content).hexdigest()
    connection = sqlite3.connect(database, timeout=15)
    # Commit changes together, then close the database even if a lookup fails.
    with closing(connection), connection:
        connection.execute("CREATE TABLE IF NOT EXISTS cases(id TEXT PRIMARY KEY, version TEXT, document TEXT)")
        saved = connection.execute("SELECT 1 FROM cases WHERE version=? LIMIT 1", (version,)).fetchone()
        if saved is None:
            connection.execute("DELETE FROM cases")
            for case in json.loads(content):
                connection.execute(
                    "INSERT INTO cases VALUES(?, ?, ?)",
                    (case["case_id"], version, json.dumps(case)),
                )

        rows = connection.execute("SELECT document FROM cases ORDER BY id")
        return [json.loads(row[0]) for row in rows]


def terms(text: str) -> set[str]:
    """Standardize searchable words and remove common terms that match most cases."""
    words = re.findall(r"[a-z0-9]+", text.lower().replace("point of sale", "pos"))
    common_words = {"and", "the", "for", "with", "business", "software", "management", "app", "lahore", "pakistan"}
    keywords = set()
    for word in words:
        if len(word) > 2 and word not in common_words:
            keywords.add(word.removesuffix("s"))
    return keywords


class CaseEmbeddings(Embeddings):
    """One coordinate per corpus term. A 1 means that term occurs in the text."""

    def __init__(self, documents):
        """Build one shared vocabulary so the same position always means the same word."""
        vocabulary = set()
        for document in documents:
            vocabulary.update(terms(document.page_content))
        self.vocabulary = sorted(vocabulary)

    def embed_query(self, text):
        """Return a list of ones and zeros showing which vocabulary words appear in the query."""
        present = terms(text)
        return [float(word in present) for word in self.vocabulary]

    def embed_documents(self, texts):
        """Represent every case using the same word positions as the search query."""
        return [self.embed_query(text) for text in texts]


def retrieve(query: str, records: list[dict], limit: int = 5) -> list[dict]:
    """Rank cases by cosine similarity and return up to five matches by default."""
    documents = []
    for case in records:
        fields = [case["name"], case["category"], case["buyers"], case["business_model"], case["tags"]]
        document = Document(page_content=" ".join(fields), metadata=case)
        documents.append(document)

    if not documents:
        return []
    embeddings = CaseEmbeddings(documents)
    # With no shared vocabulary every match would be meaningless.
    if not any(embeddings.embed_query(query)):
        return []
    store = InMemoryVectorStore(embeddings)
    store.add_documents(documents)
    matches = store.similarity_search_with_score(query, k=limit)
    results = []
    for document, score in matches:
        if score > 0:
            case = document.metadata.copy()
            case["retrieval_score"] = round(float(score), 3)
            results.append(case)
    return results


@tool
def find_cases(query: str) -> list[dict]:
    """Find up to five similar Pakistani business cases by sector, buyer and product features."""
    if not query:
        raise ValueError("Provide a case search query.")

    # The tool retrieves documented cases. The historical agent decides which are relevant.
    records = read_cases(DATA_DIR / "cases.sqlite3")
    return retrieve(query[:2400], records)
