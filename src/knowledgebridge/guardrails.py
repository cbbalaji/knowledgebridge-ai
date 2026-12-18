"""Output checks (notebook cell 85)."""

from __future__ import annotations

import re


def validate_citations(result: dict) -> dict:
    """Every [Sn] cited in the answer must be a source that was actually supplied."""
    valid = {s["source_id"] for s in result.get("sources", [])}
    cited = set(re.findall(r"\[(S\d+)\]", result.get("answer", "")))
    invalid = cited - valid

    if invalid:
        status = "FAIL"
    elif cited or not result.get("llm_used"):
        status = "PASS"
    else:
        status = "MISSING CITATIONS"

    return {
        "available_sources": sorted(valid),
        "cited_sources": sorted(cited),
        "invalid_citations": sorted(invalid),
        "status": status,
    }
