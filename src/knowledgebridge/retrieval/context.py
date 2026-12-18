"""Assemble retrieved records into a cited context block (notebook cell 65)."""

from __future__ import annotations

SOURCE_CONFIG = [
    ("error_codes", "Error reference"),
    ("organization_contacts", "Organization contact"),
    ("service_requests", "Historical incident"),
    ("emails", "Email communication"),
]


def build_context(knowledge: dict) -> tuple[str, list[dict]]:
    sections, sources = [], []
    for key, label in SOURCE_CONFIG:
        df = knowledge[key]
        if df is None or df.empty:
            continue
        for _, row in df.iterrows():
            source_id = f"S{len(sources) + 1}"
            if key == "error_codes":
                source, content = f"error_codes.csv — {row['code']}", row.to_json()
            elif key == "organization_contacts":
                source, content = f"organization_contacts.csv — {row['organization']}", row.to_json()
            elif key == "service_requests":
                source, content = f"{row['service_request_id']} — {row['source_files']}", row["thread_text"]
            else:
                source, content = row["source_file"], row["text"]

            sections.append(f"[{source_id}] {label}\nSource: {source}\nContent:\n{content}")
            sources.append({"source_id": source_id, "source_type": key, "source": source})

    return "\n\n---\n\n".join(sections), sources
