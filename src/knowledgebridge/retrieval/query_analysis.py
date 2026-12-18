"""Extract exact identifiers and known entities from a question (notebook cell 54)."""

from __future__ import annotations

import re

from ..ingest.preprocess import extract_entities


def analyze_query(question: str, applications: list[str], organizations: list[str]) -> dict:
    upper = question.upper()
    return {
        "question": question,
        "error_codes": sorted(set(re.findall(r"\bE\d{4}\b", upper))),
        "service_request_ids": sorted(set(re.findall(r"\bSR-\d+\b", upper))),
        "applications": extract_entities(question, applications),
        "organizations": extract_entities(question, organizations),
    }
