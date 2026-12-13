"""Python data layer for retrieving cutoff-filtered campaign evidence."""

from __future__ import annotations

import csv
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class CaseEvidence:
    """All cutoff-filtered evidence for a single marketing request."""

    request: dict[str, Any]
    campaign_brief_path: str
    campaign_brief_text: str
    client_scopes: list[dict[str, Any]]
    peer_scopes: list[dict[str, Any]]
    client_deliveries: list[dict[str, Any]]
    peer_deliveries: list[dict[str, Any]]
    ads: list[dict[str, Any]]
    ad_limits: list[dict[str, Any]]
    outcome_reports: list[dict[str, Any]]
    latest_outcome_reports: dict[tuple[str, str], dict[str, Any]]
    secondary_reports: list[dict[str, Any]]
    latest_secondary_reports: dict[tuple[str, str], dict[str, Any]]
    ab_tests: list[dict[str, Any]]
    video_segment_metrics: list[dict[str, Any]]
    valid_source_ids: set[str] = field(default_factory=set)


class MarketingDataLayer:
    """Loads CSV requests, campaign briefs, and SQLite tables with as_of cutoff."""

    DB_NAMES = (
        "case_scopes",
        "delivery_report",
        "outcome_reports",
        "secondary_reports",
        "ad_limits",
        "ab_tests",
        "video_segment_metrics",
        "ads",
    )

    def __init__(self, dataset_dir: str | Path) -> None:
        self.dataset_dir = Path(dataset_dir)
        self._conns: dict[str, sqlite3.Connection] = {}
        for name in self.DB_NAMES:
            db_path = self.dataset_dir / f"{name}.sqlite"
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
            self._conns[name] = conn
        self._briefs = self._index_campaign_briefs()

    def close(self) -> None:
        """Close all open SQLite connections."""
        for conn in self._conns.values():
            conn.close()
        self._conns.clear()

    def __enter__(self) -> MarketingDataLayer:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _index_campaign_briefs(self) -> dict[str, tuple[str, str]]:
        briefs: dict[str, tuple[str, str]] = {}
        brief_dir = self.dataset_dir / "campaign_briefs"
        for path in sorted(brief_dir.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            match = re.search(r"campaign_\d+", text)
            if match:
                rel_path = f"dataset/campaign_briefs/{path.name}"
                briefs[match.group(0)] = (rel_path, text)
        return briefs

    def load_requests(self, csv_filename: str = "marketing_requests.csv") -> list[dict[str, Any]]:
        """Load requests from a CSV file in dataset_dir."""
        csv_path = self.dataset_dir / csv_filename
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            return [dict(row) for row in csv.DictReader(f)]

    def _query(self, db_name: str, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        cur = self._conns[db_name].execute(sql, params)
        return [dict(row) for row in cur.fetchall()]

    @staticmethod
    def _placeholders(items: list[str] | set[str]) -> str:
        return ",".join("?" for _ in items)

    @staticmethod
    def _latest_by_key(
        rows: list[dict[str, Any]], key_fields: tuple[str, str]
    ) -> dict[tuple[str, str], dict[str, Any]]:
        latest: dict[tuple[str, str], dict[str, Any]] = {}
        for row in rows:
            key = (row[key_fields[0]], row[key_fields[1]])
            prev = latest.get(key)
            if prev is None or row["reported_on"] >= prev["reported_on"]:
                latest[key] = row
        return latest

    def get_case_evidence(self, request: dict[str, Any]) -> CaseEvidence:
        """Retrieve all evidence for a request visible on or before as_of."""
        case_id = request["case_id"]
        campaign_id = request["campaign_id"]
        as_of = request["as_of"]

        brief_path, brief_text = self._briefs.get(campaign_id, ("", ""))

        client_scopes = self._query(
            "case_scopes",
            "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
            (case_id,),
        )
        client_scope_ids = [s["scope_id"] for s in client_scopes]

        ads = self._query(
            "ads",
            "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
            (campaign_id,),
        )
        peer_ad_ids = [a["ad_id"] for a in ads if a["ad_source"] == "peer"]

        client_deliveries: list[dict[str, Any]] = []
        ad_limits: list[dict[str, Any]] = []
        if client_scope_ids:
            ph = self._placeholders(client_scope_ids)
            client_deliveries = self._query(
                "delivery_report",
                f"SELECT * FROM delivery_report WHERE scope_id IN ({ph}) AND delivery_date <= ? ORDER BY delivery_id",
                (*client_scope_ids, as_of),
            )
            ad_limits = self._query(
                "ad_limits",
                f"SELECT * FROM ad_limits WHERE scope_id IN ({ph}) AND effective_on <= ? AND reported_on <= ? ORDER BY limit_id",
                (*client_scope_ids, as_of, as_of),
            )

        peer_deliveries: list[dict[str, Any]] = []
        peer_scopes: list[dict[str, Any]] = []
        if peer_ad_ids:
            ph = self._placeholders(peer_ad_ids)
            peer_deliveries = self._query(
                "delivery_report",
                f"SELECT * FROM delivery_report WHERE ad_id IN ({ph}) AND delivery_date <= ? ORDER BY delivery_id",
                (*peer_ad_ids, as_of),
            )
            peer_scope_ids = sorted({d["scope_id"] for d in peer_deliveries})
            if peer_scope_ids:
                sph = self._placeholders(peer_scope_ids)
                peer_scopes = self._query(
                    "case_scopes",
                    f"SELECT * FROM case_scopes WHERE scope_id IN ({sph}) ORDER BY scope_id",
                    tuple(peer_scope_ids),
                )

        all_delivery_ids = sorted(
            {d["delivery_id"] for d in client_deliveries}
            | {d["delivery_id"] for d in peer_deliveries}
        )

        outcome_reports: list[dict[str, Any]] = []
        secondary_reports: list[dict[str, Any]] = []
        ab_tests: list[dict[str, Any]] = []
        video_segment_metrics: list[dict[str, Any]] = []

        if all_delivery_ids:
            dph = self._placeholders(all_delivery_ids)
            outcome_reports = self._query(
                "outcome_reports",
                f"SELECT * FROM outcome_reports WHERE delivery_id IN ({dph}) AND reported_on <= ? ORDER BY report_id",
                (*all_delivery_ids, as_of),
            )
            secondary_reports = self._query(
                "secondary_reports",
                f"SELECT * FROM secondary_reports WHERE delivery_id IN ({dph}) AND reported_on <= ? ORDER BY report_id",
                (*all_delivery_ids, as_of),
            )
            ab_rows = self._query(
                "ab_tests",
                f"SELECT * FROM ab_tests WHERE delivery_id IN ({dph}) AND reported_on <= ? ORDER BY comparison_id, arm_id",
                (*all_delivery_ids, as_of),
            )
            comp_ids = sorted({r["comparison_id"] for r in ab_rows})
            if comp_ids:
                cph = self._placeholders(comp_ids)
                ab_tests = self._query(
                    "ab_tests",
                    f"SELECT * FROM ab_tests WHERE comparison_id IN ({cph}) AND reported_on <= ? ORDER BY comparison_id, arm_id, delivery_id",
                    (*comp_ids, as_of),
                )
            video_segment_metrics = self._query(
                "video_segment_metrics",
                f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({dph}) AND reported_on <= ? ORDER BY delivery_id, segment_start_ms",
                (*all_delivery_ids, as_of),
            )

        latest_outcomes = self._latest_by_key(outcome_reports, ("delivery_id", "event"))
        latest_secondary = self._latest_by_key(secondary_reports, ("delivery_id", "metric"))

        valid_source_ids: set[str] = {case_id, campaign_id}
        valid_source_ids.update(s["scope_id"] for s in client_scopes)
        valid_source_ids.update(s["scope_id"] for s in peer_scopes)
        valid_source_ids.update(d["delivery_id"] for d in client_deliveries)
        valid_source_ids.update(d["delivery_id"] for d in peer_deliveries)
        valid_source_ids.update(a["ad_id"] for a in ads)
        valid_source_ids.update(lim["limit_id"] for lim in ad_limits)
        valid_source_ids.update(r["report_id"] for r in outcome_reports)
        valid_source_ids.update(r["report_id"] for r in secondary_reports)
        valid_source_ids.update(t["comparison_id"] for t in ab_tests)
        valid_source_ids.update(v["segment_report_id"] for v in video_segment_metrics)

        return CaseEvidence(
            request=request,
            campaign_brief_path=brief_path,
            campaign_brief_text=brief_text,
            client_scopes=client_scopes,
            peer_scopes=peer_scopes,
            client_deliveries=client_deliveries,
            peer_deliveries=peer_deliveries,
            ads=ads,
            ad_limits=ad_limits,
            outcome_reports=outcome_reports,
            latest_outcome_reports=latest_outcomes,
            secondary_reports=secondary_reports,
            latest_secondary_reports=latest_secondary,
            ab_tests=ab_tests,
            video_segment_metrics=video_segment_metrics,
            valid_source_ids=valid_source_ids,
        )
