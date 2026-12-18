"""Hybrid retrieval: exact identifier lookup first, semantic search second (cells 61, 63).

Priority order for historical incidents:
  1. Explicit SR id in the question  -> exact SQL lookup
  2. Explicit error code             -> SRs whose thread mentions that code
  3. Otherwise                       -> semantic search over SR threads
Then error references, organization contacts and supporting emails are attached.
"""

from __future__ import annotations

import json

import pandas as pd

from ..config import Settings
from ..storage.sqlite_store import SQLiteStore
from ..storage.vector_store import VectorStore
from .query_analysis import analyze_query


class HybridRetriever:
    def __init__(self, sql: SQLiteStore, vectors: VectorStore, settings: Settings):
        self.sql = sql
        self.vectors = vectors
        self.settings = settings
        # Loaded from the DB at runtime (the notebook built these from a DataFrame global).
        self.applications = sql.known_applications()
        self.organizations = sql.known_organizations()

    def analyze(self, question: str) -> dict:
        return analyze_query(question, self.applications, self.organizations)

    # ---- historical incidents ----
    def historical(self, question: str, analysis: dict) -> pd.DataFrame:
        if analysis["service_request_ids"]:
            return self.sql.service_requests(analysis["service_request_ids"])

        if analysis["error_codes"]:
            records = self.sql.service_requests_with_codes(analysis["error_codes"])
        else:
            results = self.vectors.search(question, self.vectors.threads, top_k=self.vectors.threads.count())
            if results.empty:
                return pd.DataFrame()
            results = results[results["similarity"] >= self.settings.min_similarity]
            sr_ids = results["service_request_id"].drop_duplicates().tolist()
            records = self.sql.service_requests(sr_ids)
            if not records.empty:  # keep semantic ranking order
                records = records.set_index("service_request_id").reindex(sr_ids).reset_index()

        if records.empty:
            return records

        for column in ("applications", "organizations"):
            if analysis[column]:
                wanted = set(analysis[column])
                records = records[records[column].apply(lambda v: bool(set(json.loads(v)) & wanted))]

        return records.head(self.settings.top_k_service_requests)

    # ---- full hybrid retrieval ----
    def retrieve(self, question: str) -> dict:
        analysis = self.analyze(question)
        historical = self.historical(question, analysis)

        codes = set(analysis["error_codes"])
        if not historical.empty:
            for value in historical["error_codes"]:
                codes.update(json.loads(value))
        error_records = self.sql.error_codes(sorted(codes))

        apps = set(analysis["applications"])
        if not error_records.empty:
            apps.update(error_records["application"].tolist())
        contacts = self.sql.contacts(application_names=sorted(apps), organization_names=analysis["organizations"])

        emails = self.vectors.search(question, self.vectors.emails, top_k=self.settings.top_k_emails)
        if not emails.empty:
            emails = emails[emails["similarity"] >= self.settings.min_similarity]
            if analysis["error_codes"]:
                wanted = set(analysis["error_codes"])
                emails = emails[emails["error_codes"].apply(lambda v: bool(set(v.split(", ")) & wanted))]
            if analysis["service_request_ids"]:
                emails = emails[emails["service_request_id"].isin(analysis["service_request_ids"])]
            if not historical.empty:  # don't repeat emails already inside a returned thread
                emails = emails[~emails["service_request_id"].isin(historical["service_request_id"].tolist())]
            emails = emails.head(self.settings.max_emails_in_context)

        return {
            "query_analysis": analysis,
            "error_codes": error_records,
            "organization_contacts": contacts,
            "service_requests": historical,
            "emails": emails,
        }
