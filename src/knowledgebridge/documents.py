"""Turn processed emails and SR threads into chunked, metadata-rich documents (cells 35, 37)."""

from __future__ import annotations

import json

import pandas as pd

from .embeddings import Embedder, chunk_text


def build_email_documents(emails: pd.DataFrame, embedder: Embedder, chunk_size: int, overlap: int) -> list[dict]:
    docs = []
    for _, row in emails.iterrows():
        sr_id = row["service_request_id"] if pd.notna(row["service_request_id"]) else ""
        text = (
            f"Subject: {row['subject']}\n"
            f"Category: {row['category']}\n"
            f"Service Request: {sr_id}\n"
            f"Applications: {', '.join(row['applications'])}\n"
            f"Organizations: {', '.join(row['organizations'])}\n"
            f"Error Codes: {', '.join(row['error_codes'])}\n"
            f"From: {row['sender']}\n"
            f"Date: {row['email_datetime']}\n\n"
            f"{row['cleaned_body']}"
        )
        for i, chunk in enumerate(chunk_text(text, embedder, chunk_size, overlap)):
            docs.append({
                "id": f"{row['message_id']}_chunk_{i}",
                "text": chunk,
                "metadata": {
                    "source_type": "email",
                    "message_id": row["message_id"],
                    "subject": row["subject"],
                    "category": row["category"],
                    "service_request_id": sr_id,
                    "applications": ", ".join(row["applications"]),
                    "organizations": ", ".join(row["organizations"]),
                    "error_codes": ", ".join(row["error_codes"]),
                    "source_file": row["source_file"],
                    "email_datetime": str(row["email_datetime"]),
                    "chunk_index": i,
                },
            })
    return docs


def build_thread_documents(service_requests: pd.DataFrame, embedder: Embedder, chunk_size: int, overlap: int) -> list[dict]:
    docs = []
    for _, row in service_requests.iterrows():
        text = (
            f"Service Request: {row['service_request_id']}\n"
            f"Applications: {', '.join(row['applications'])}\n"
            f"Organizations: {', '.join(row['organizations'])}\n"
            f"Error Codes: {', '.join(row['error_codes'])}\n\n"
            f"{row['thread_text']}"
        )
        for i, chunk in enumerate(chunk_text(text, embedder, chunk_size, overlap)):
            docs.append({
                "id": f"{row['service_request_id']}_chunk_{i}",
                "text": chunk,
                "metadata": {
                    "source_type": "service_request",
                    "service_request_id": row["service_request_id"],
                    "applications": ", ".join(row["applications"]),
                    "organizations": ", ".join(row["organizations"]),
                    "error_codes": ", ".join(row["error_codes"]),
                    "email_count": int(row["email_count"]),
                    "source_files": json.dumps(row["source_files"]),
                    "chunk_index": i,
                },
            })
    return docs
