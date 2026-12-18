"""Structured knowledge base on SQLite (notebook cells 25–29, 56–59).

All queries are parameterised; list/dict columns are stored as JSON strings.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

TABLES = ("emails", "service_requests", "error_codes", "organization_contacts")


def _prepare_for_sql(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        out[col] = out[col].apply(lambda v: json.dumps(v) if isinstance(v, (list, dict)) else v)
    return out


class SQLiteStore:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)

    # ---------- write ----------
    def write_tables(
        self,
        emails: pd.DataFrame,
        service_requests: pd.DataFrame,
        contacts: pd.DataFrame,
        error_codes: pd.DataFrame,
    ) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            _prepare_for_sql(emails).to_sql("emails", conn, if_exists="replace", index=False)
            _prepare_for_sql(service_requests).to_sql("service_requests", conn, if_exists="replace", index=False)
            contacts.to_sql("organization_contacts", conn, if_exists="replace", index=False)
            error_codes.to_sql("error_codes", conn, if_exists="replace", index=False)

    # ---------- read ----------
    def exists(self) -> bool:
        return self.db_path.exists()

    def execute(self, query: str, params: tuple = ()) -> pd.DataFrame:
        with sqlite3.connect(self.db_path) as conn:
            return pd.read_sql_query(query, conn, params=params)

    def stats(self) -> dict[str, int]:
        return {t: int(self.execute(f"SELECT COUNT(*) AS n FROM {t}").iloc[0]["n"]) for t in TABLES}

    def known_applications(self) -> list[str]:
        return self.execute("SELECT DISTINCT application FROM organization_contacts WHERE application IS NOT NULL")[
            "application"
        ].tolist()

    def known_organizations(self) -> list[str]:
        return self.execute("SELECT DISTINCT organization FROM organization_contacts WHERE organization IS NOT NULL")["organization"].tolist()

    def error_codes(self, codes: list[str]) -> pd.DataFrame:
        if not codes:
            return pd.DataFrame()
        ph = ",".join("?" * len(codes))
        return self.execute(f"SELECT * FROM error_codes WHERE code IN ({ph})", tuple(codes))

    def contacts(self, application_names=None, organization_names=None) -> pd.DataFrame:
        conditions, params = [], []
        if application_names:
            conditions.append(f"application IN ({','.join('?' * len(application_names))})")
            params.extend(application_names)
        if organization_names:
            conditions.append(f"organization IN ({','.join('?' * len(organization_names))})")
            params.extend(organization_names)
        if not conditions:
            return pd.DataFrame()
        return self.execute("SELECT * FROM organization_contacts WHERE " + " AND ".join(conditions), tuple(params))

    def service_requests(self, sr_ids: list[str]) -> pd.DataFrame:
        if not sr_ids:
            return pd.DataFrame()
        ph = ",".join("?" * len(sr_ids))
        return self.execute(f"SELECT * FROM service_requests WHERE service_request_id IN ({ph})", tuple(sr_ids))

    def service_requests_with_codes(self, codes: list[str]) -> pd.DataFrame:
        records = self.execute("SELECT * FROM service_requests")
        if records.empty:
            return records
        wanted = set(codes)
        mask = records["error_codes"].apply(lambda v: bool(set(json.loads(v)) & wanted))
        return records[mask]
