"""
Persistent Memory Store for the Risk Research Agent.

Stores research history, past reports, and entity knowledge
across sessions using SQLite.
"""

import sqlite3
import json
import hashlib
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Any

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = "data/memory.db"


class ResearchMemoryStore:
    """
    SQLite-backed memory store for persisting:
    - Past research reports
    - Entity/company knowledge base
    - Source credibility history
    """

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        """Initialize database schema."""
        with self._conn() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS reports (
                    id          TEXT PRIMARY KEY,
                    company     TEXT NOT NULL,
                    task        TEXT NOT NULL,
                    report      TEXT NOT NULL,
                    risk_score  REAL,
                    risk_level  TEXT,
                    model       TEXT,
                    created_at  TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_reports_company
                    ON reports(company);

                CREATE TABLE IF NOT EXISTS entity_facts (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    entity      TEXT NOT NULL,
                    fact_key    TEXT NOT NULL,
                    fact_value  TEXT NOT NULL,
                    source_url  TEXT,
                    confidence  REAL DEFAULT 1.0,
                    updated_at  TEXT NOT NULL,
                    UNIQUE(entity, fact_key)
                );

                CREATE INDEX IF NOT EXISTS idx_entity_facts_entity
                    ON entity_facts(entity);

                CREATE TABLE IF NOT EXISTS source_log (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    url         TEXT NOT NULL,
                    title       TEXT,
                    domain      TEXT,
                    used_count  INTEGER DEFAULT 1,
                    last_used   TEXT NOT NULL
                );

                CREATE UNIQUE INDEX IF NOT EXISTS idx_source_log_url
                    ON source_log(url);
            """)

    def _conn(self):
        return sqlite3.connect(self.db_path, detect_types=sqlite3.PARSE_DECLTYPES)

    # ── Reports ────────────────────────────────────────────────────────────

    def save_report(
        self,
        company: str,
        task: str,
        report: str,
        risk_score: Optional[float] = None,
        risk_level: Optional[str] = None,
        model: str = "unknown",
    ) -> str:
        """Save a completed risk report. Returns report ID."""
        report_id = hashlib.md5(f"{company}:{datetime.utcnow().isoformat()}".encode()).hexdigest()[:12]
        with self._conn() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO reports
                   (id, company, task, report, risk_score, risk_level, model, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (report_id, company.lower(), task, report, risk_score, risk_level, model,
                 datetime.utcnow().isoformat()),
            )
        logger.info(f"Report saved: {report_id} for {company}")
        return report_id

    def get_past_reports(self, company: str, limit: int = 5) -> List[Dict]:
        """Retrieve past reports for a company."""
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT id, company, task, risk_score, risk_level, created_at
                   FROM reports
                   WHERE company LIKE ?
                   ORDER BY created_at DESC
                   LIMIT ?""",
                (f"%{company.lower()}%", limit),
            ).fetchall()
        return [
            {
                "id": r[0], "company": r[1], "task": r[2],
                "risk_score": r[3], "risk_level": r[4], "created_at": r[5],
            }
            for r in rows
        ]

    def get_report_by_id(self, report_id: str) -> Optional[str]:
        """Retrieve full report text by ID."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT report FROM reports WHERE id = ?", (report_id,)
            ).fetchone()
        return row[0] if row else None

    # ── Entity Facts ───────────────────────────────────────────────────────

    def upsert_fact(
        self,
        entity: str,
        fact_key: str,
        fact_value: Any,
        source_url: str = "",
        confidence: float = 1.0,
    ):
        """Store or update a fact about an entity."""
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO entity_facts (entity, fact_key, fact_value, source_url, confidence, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(entity, fact_key) DO UPDATE SET
                       fact_value = excluded.fact_value,
                       source_url = excluded.source_url,
                       confidence = excluded.confidence,
                       updated_at = excluded.updated_at""",
                (entity.lower(), fact_key, json.dumps(fact_value), source_url, confidence,
                 datetime.utcnow().isoformat()),
            )

    def get_entity_facts(self, entity: str) -> Dict[str, Any]:
        """Retrieve all known facts about an entity."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT fact_key, fact_value, confidence FROM entity_facts WHERE entity = ?",
                (entity.lower(),),
            ).fetchall()
        return {r[0]: {"value": json.loads(r[1]), "confidence": r[2]} for r in rows}

    # ── Source Tracking ────────────────────────────────────────────────────

    def log_source(self, url: str, title: str = ""):
        """Track usage of a data source."""
        domain = _extract_domain(url)
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO source_log (url, title, domain, used_count, last_used)
                   VALUES (?, ?, ?, 1, ?)
                   ON CONFLICT(url) DO UPDATE SET
                       used_count = used_count + 1,
                       last_used = excluded.last_used""",
                (url, title, domain, datetime.utcnow().isoformat()),
            )

    def get_top_sources(self, limit: int = 10) -> List[Dict]:
        """Return most-used sources (proxy for credibility)."""
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT domain, SUM(used_count) as total, COUNT(*) as urls
                   FROM source_log
                   GROUP BY domain
                   ORDER BY total DESC
                   LIMIT ?""",
                (limit,),
            ).fetchall()
        return [{"domain": r[0], "total_uses": r[1], "unique_urls": r[2]} for r in rows]

    # ── Utilities ──────────────────────────────────────────────────────────

    def stats(self) -> Dict:
        """Return store statistics."""
        with self._conn() as conn:
            n_reports = conn.execute("SELECT COUNT(*) FROM reports").fetchone()[0]
            n_facts = conn.execute("SELECT COUNT(*) FROM entity_facts").fetchone()[0]
            n_sources = conn.execute("SELECT COUNT(*) FROM source_log").fetchone()[0]
        return {
            "total_reports": n_reports,
            "total_entity_facts": n_facts,
            "total_sources_logged": n_sources,
            "db_path": self.db_path,
        }


def _extract_domain(url: str) -> str:
    """Extract domain from URL."""
    try:
        from urllib.parse import urlparse
        return urlparse(url).netloc or url
    except Exception:
        return url
