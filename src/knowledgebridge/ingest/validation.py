"""Data-quality checks run after ingestion (notebook cell 13)."""

from __future__ import annotations

import pandas as pd

# Expected counts for the bundled synthetic dataset. Override if you swap datasets.
DEFAULT_EXPECTATIONS = {"emails": 60, "organization_contacts": 4, "error_codes": 10}


def validate_ingestion(
    emails_df: pd.DataFrame,
    failed_emails: list,
    contacts_df: pd.DataFrame,
    error_codes_df: pd.DataFrame,
    expectations: dict | None = None,
) -> pd.DataFrame:
    exp = {**DEFAULT_EXPECTATIONS, **(expectations or {})}
    body = emails_df["body"].fillna("").str.strip()
    ids = emails_df["message_id"].fillna("").str.strip()

    rows = [
        ("Email count", exp["emails"], len(emails_df)),
        ("Failed email parsing", 0, len(failed_emails)),
        ("Organization contact count", exp["organization_contacts"], len(contacts_df)),
        ("Error code count", exp["error_codes"], len(error_codes_df)),
        ("Empty email bodies", 0, int(body.eq("").sum())),
        ("Missing message IDs", 0, int(ids.eq("").sum())),
        ("Duplicate message IDs", 0, int(emails_df["message_id"].duplicated().sum())),
    ]
    df = pd.DataFrame(rows, columns=["validation", "expected", "actual"])
    df["status"] = (df["expected"] == df["actual"]).map({True: "PASS", False: "FAIL"})
    return df
