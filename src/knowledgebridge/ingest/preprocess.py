"""Clean emails, extract identifiers/entities, rebuild SR threads (notebook cells 15–22)."""

from __future__ import annotations

import re

import pandas as pd

SR_PATTERN = r"\b(SR-\d+)\b"
ERROR_CODE_PATTERN = r"\bE\d{4}\b"


def clean_email_body(body) -> str:
    if not isinstance(body, str):
        return ""
    body = re.sub(r"SYNTHETIC DEMO\s*[—–-]\s*fictional information only\.", "", body, flags=re.IGNORECASE)
    body = body.replace("\r\n", "\n")
    body = re.sub(r"[ \t]+", " ", body)
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip()


def extract_entities(text: str, entities: list[str]) -> list[str]:
    """Return the known entity names that appear (whole-word, case-insensitive) in ``text``."""
    return [e for e in entities if re.search(r"\b" + re.escape(e) + r"\b", text, flags=re.IGNORECASE)]


def preprocess_emails(emails_df: pd.DataFrame, applications: list[str], organizations: list[str]) -> pd.DataFrame:
    df = emails_df.copy()
    df["cleaned_body"] = df["body"].apply(clean_email_body)
    df["email_datetime"] = pd.to_datetime(df["date"], format="mixed", utc=True, errors="coerce")

    combined = df["subject"].fillna("") + " " + df["cleaned_body"].fillna("")

    df["service_request_id"] = combined.str.extract(SR_PATTERN, flags=re.IGNORECASE, expand=False).str.upper()
    df["error_codes"] = combined.str.upper().str.findall(ERROR_CODE_PATTERN).apply(lambda c: sorted(set(c)))
    df["applications"] = combined.apply(lambda t: extract_entities(t, applications))
    df["organizations"] = combined.apply(lambda t: extract_entities(t, organizations))
    return df


def build_service_requests(processed: pd.DataFrame) -> pd.DataFrame:
    """Group 'Service Requests' emails by SR id into chronological threads."""
    service_emails = processed[
        (processed["category"] == "Service Requests") & processed["service_request_id"].notna()
    ]

    records = []
    for sr_id, group in service_emails.groupby("service_request_id"):
        group = group.sort_values("email_datetime")
        parts = [
            f"Date: {row['email_datetime']}\n"
            f"From: {row['sender']}\n"
            f"Subject: {row['subject']}\n"
            f"Source: {row['source_file']}\n\n"
            f"{row['cleaned_body']}"
            for _, row in group.iterrows()
        ]
        records.append({
            "service_request_id": sr_id,
            "email_count": len(group),
            "start_date": group["email_datetime"].min(),
            "end_date": group["email_datetime"].max(),
            "applications": sorted({a for items in group["applications"] for a in items}),
            "organizations": sorted({a for items in group["organizations"] for a in items}),
            "error_codes": sorted({c for items in group["error_codes"] for c in items}),
            "thread_text": "\n\n---\n\n".join(parts),
            "source_files": group["source_file"].tolist(),
            "source_type": "service_request",
        })

    columns = [
        "service_request_id", "email_count", "start_date", "end_date", "applications",
        "organizations", "error_codes", "thread_text", "source_files", "source_type",
    ]
    return pd.DataFrame(records, columns=columns)
