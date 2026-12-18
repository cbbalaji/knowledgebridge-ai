"""End-to-end index build: zip → parse → clean → SQLite → Chroma.

Replaces the Colab upload/unzip cells. Run with ``kb build-index``.
"""

from __future__ import annotations

import json
import logging
import shutil
import zipfile
from pathlib import Path

import pandas as pd

from ..config import Settings
from ..documents import build_email_documents, build_thread_documents
from ..embeddings import Embedder
from ..storage.sqlite_store import SQLiteStore
from ..storage.vector_store import VectorStore
from .email_parser import parse_all_emails
from .preprocess import build_service_requests, preprocess_emails
from .validation import validate_ingestion

log = logging.getLogger(__name__)


def extract_zip(zip_path: Path, raw_dir: Path) -> None:
    if not zip_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {zip_path}. Put Synthetic_Outlook_Demo.zip in data/ or set KB_DATA_ZIP."
        )
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    raw_dir.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(raw_dir)


def build_index(settings: Settings, embedder: Embedder, raw_dir: Path | None = None, expectations: dict | None = None) -> dict:
    """Build SQLite + Chroma from the dataset. Returns a summary dict.

    If ``raw_dir`` is given the zip step is skipped (used by tests with fixture data).
    """
    settings.ensure_dirs()
    if raw_dir is None:
        extract_zip(settings.data_zip, settings.raw_dir)
        raw_dir = settings.raw_dir

    emails_df, failures = parse_all_emails(raw_dir)
    contacts_df = pd.read_csv(next(raw_dir.rglob("organization_contacts.csv")))
    error_codes_df = pd.read_csv(next(raw_dir.rglob("error_codes.csv")))

    validation = validate_ingestion(emails_df, failures, contacts_df, error_codes_df, expectations)

    applications = contacts_df["application"].dropna().unique().tolist()
    organizations = contacts_df["organization"].dropna().unique().tolist()
    processed = preprocess_emails(emails_df, applications, organizations)
    service_requests = build_service_requests(processed)

    SQLiteStore(settings.db_path).write_tables(processed, service_requests, contacts_df, error_codes_df)

    email_docs = build_email_documents(processed, embedder, settings.chunk_size, settings.chunk_overlap)
    thread_docs = build_thread_documents(service_requests, embedder, settings.chunk_size, settings.chunk_overlap)

    longest = max(embedder.count_tokens(d["text"]) for d in email_docs + thread_docs)
    if longest > embedder.max_seq_length:
        raise ValueError(f"Chunk of {longest} tokens exceeds embedding limit {embedder.max_seq_length}")

    store = VectorStore(settings.vector_db_dir, embedder)
    store.reset()
    n_email = store.populate(store.emails, email_docs)
    n_thread = store.populate(store.threads, thread_docs)

    summary = {
        "emails": len(processed),
        "failed_emails": len(failures),
        "service_requests": len(service_requests),
        "organization_contacts": len(contacts_df),
        "error_codes": len(error_codes_df),
        "email_chunks": n_email,
        "thread_chunks": n_thread,
        "max_chunk_tokens": longest,
        "validation_passed": bool(validation["status"].eq("PASS").all()),
    }

    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    validation.to_csv(settings.processed_dir / "ingestion_validation.csv", index=False)
    (settings.processed_dir / "index_summary.json").write_text(json.dumps(summary, indent=2))

    if not summary["validation_passed"]:
        log.warning("Ingestion validation has failures:\n%s", validation[validation.status == "FAIL"])
    return summary


def index_exists(settings: Settings) -> bool:
    return settings.db_path.exists() and settings.vector_db_dir.exists() and any(settings.vector_db_dir.iterdir())
