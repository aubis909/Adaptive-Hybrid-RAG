"""Disk-backed, batched sparse+dense indexing for local document collections."""
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from threading import Lock

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


class SQLiteBM25Retriever:
    """Persistent lexical retriever using SQLite FTS5's BM25 rank function."""

    def __init__(self, db_path: Path, k: int = 8):
        self.db_path = Path(db_path)
        self.k = k
        self._lock = Lock()

    def invoke(self, query: str):
        # FTS operators and punctuation from natural-language queries are escaped.
        terms = re.findall(r"[\w-]+", query, flags=re.UNICODE)
        if not terms:
            return []
        match_query = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)
        with self._lock, closing(sqlite3.connect(self.db_path, check_same_thread=False)) as conn:
            rows = conn.execute(
                "SELECT content, source, page FROM chunks "
                "WHERE chunks MATCH ? ORDER BY bm25(chunks) LIMIT ?",
                (match_query, self.k),
            ).fetchall()
        return [
            Document(page_content=content, metadata={"source": source, "page": page})
            for content, source, page in rows
        ]


def _source_signature(files, embedding_model_name: str, chunk_size: int, chunk_overlap: int) -> str:
    hasher = hashlib.sha256()
    hasher.update(embedding_model_name.encode("utf-8"))
    hasher.update(f"|index-v2|{chunk_size}|{chunk_overlap}".encode("utf-8"))
    for file in sorted(files, key=lambda p: str(p).lower()):
        stat = file.stat()
        hasher.update(f"{file.resolve()}|{stat.st_size}|{stat.st_mtime_ns}".encode("utf-8"))
    return hasher.hexdigest()[:20]


def _init_fts(db_path: Path, reset: bool):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            if reset:
                conn.execute("DROP TABLE IF EXISTS chunks")
            try:
                conn.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING "
                    "fts5(content, source UNINDEXED, page UNINDEXED, tokenize='unicode61 remove_diacritics 2')"
                )
            except sqlite3.OperationalError as exc:
                if "fts5" in str(exc).lower() or "no such module" in str(exc).lower():
                    raise RuntimeError("This Python SQLite build lacks FTS5, which is required for disk-backed BM25 retrieval.") from exc
                raise


def _add_fts_batch(db_path: Path, documents):
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.executemany(
                "INSERT INTO chunks(content, source, page) VALUES (?, ?, ?)",
                [
                    (doc.page_content, str(doc.metadata.get("source", "")), int(doc.metadata.get("page", 0)))
                    for doc in documents
                ],
            )


def build_or_open_index(
    pdf_files,
    index_root: str = "./rag_index",
    embedding_model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 64,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
):
    """Stream PDFs into a persistent Chroma+FTS index without holding all chunks in RAM."""
    files = [Path(p).resolve() for p in pdf_files]
    if not files:
        raise ValueError("No PDF documents were provided for indexing.")
    if batch_size < 1 or chunk_size < 1 or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Batch and chunk sizes must be positive; overlap must be smaller than chunk size.")
    signature = _source_signature(files, embedding_model_name, chunk_size, chunk_overlap)
    index_dir = Path(index_root).resolve() / signature
    chroma_dir = index_dir / "chroma"
    fts_path = index_dir / "bm25.sqlite3"
    manifest_path = index_dir / "manifest.json"
    embedding_model = HuggingFaceEmbeddings(model_name=embedding_model_name)
    vector_store = Chroma(
        collection_name="pdf_chunks",
        embedding_function=embedding_model,
        persist_directory=str(chroma_dir),
    )

    valid_index = manifest_path.exists() and fts_path.exists()
    if valid_index:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            with closing(sqlite3.connect(fts_path)) as conn:
                lexical_count = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
            valid_index = manifest.get("signature") == signature and vector_store._collection.count() == lexical_count and lexical_count > 0
        except Exception:
            valid_index = False

    if not valid_index:
        index_dir.mkdir(parents=True, exist_ok=True)
        try:
            vector_store.delete_collection()
        except Exception:
            pass
        vector_store = Chroma(
            collection_name="pdf_chunks",
            embedding_function=embedding_model,
            persist_directory=str(chroma_dir),
        )
        _init_fts(fts_path, reset=True)
        splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        batch, batch_number = [], 0

        def flush():
            nonlocal batch_number, batch
            if not batch:
                return
            ids = [
                hashlib.sha256(
                    f"{doc.metadata.get('source')}|{doc.metadata.get('page')}|{doc.page_content}|{batch_number}|{item_number}".encode("utf-8")
                ).hexdigest()
                for item_number, doc in enumerate(batch)
            ]
            vector_store.add_documents(batch, ids=ids)
            _add_fts_batch(fts_path, batch)
            batch_number += 1
            print(f"Indexed batch {batch_number} ({len(batch)} chunks)")
            batch = []

        for pdf_path in files:
            for page in PyPDFLoader(str(pdf_path)).lazy_load():
                batch.extend(splitter.split_documents([page]))
                if len(batch) >= batch_size:
                    flush()
        flush()
        manifest_path.write_text(
            json.dumps({"signature": signature, "source_files": [str(p) for p in files]}, indent=2),
            encoding="utf-8",
        )
    _init_fts(fts_path, reset=False)
    return vector_store, SQLiteBM25Retriever(fts_path, k=8), index_dir
