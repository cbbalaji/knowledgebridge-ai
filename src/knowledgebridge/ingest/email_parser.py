"""Parse .eml files into flat records (notebook cells 8–10)."""

from __future__ import annotations

from email import policy
from email.parser import BytesParser
from pathlib import Path

import pandas as pd


def parse_email(file_path: Path, raw_dir: Path) -> dict:
    with open(file_path, "rb") as fh:
        msg = BytesParser(policy=policy.default).parse(fh)

    body_part = msg.get_body(preferencelist=("plain", "html"))
    body = body_part.get_content() if body_part else ""
    attachments = list(msg.iter_attachments())

    return {
        "message_id": str(msg.get("Message-ID", "")),
        "subject": str(msg.get("Subject", "")),
        "sender": str(msg.get("From", "")),
        "recipient": str(msg.get("To", "")),
        "cc": str(msg.get("Cc", "")),
        "date": str(msg.get("Date", "")),
        "in_reply_to": str(msg.get("In-Reply-To", "")),
        "references": str(msg.get("References", "")),
        "body": body,
        "category": file_path.parent.name,
        "attachment_count": len(attachments),
        "attachment_names": [a.get_filename() for a in attachments],
        "source_file": str(file_path.relative_to(raw_dir)),
        "source_type": "email",
    }


def parse_all_emails(raw_dir: Path) -> tuple[pd.DataFrame, list[dict]]:
    """Parse every .eml under ``raw_dir``. Returns (emails_df, failures)."""
    records, failures = [], []
    for path in sorted(raw_dir.rglob("*.eml")):
        try:
            records.append(parse_email(path, raw_dir))
        except Exception as err:  # keep going; failures are reported in validation
            failures.append({"file": str(path), "error": str(err)})
    return pd.DataFrame(records), failures
