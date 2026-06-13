"""
Tests for Agentic Risk Research System.

Run: pytest tests/ -v
"""

import pytest
from unittest.mock import MagicMock, patch
from typing import Dict, List


# ── Tool Tests ────────────────────────────────────────────────────────────────

class TestCalculator:
    """Tests for financial ratio calculator."""

    def setup_method(self):
        from src.tools.calculator import compute_financial_ratios, interpret_ratios
        self.compute = compute_financial_ratios
        self.interpret = interpret_ratios

    def test_basic_ratios(self):
        ratios = self.compute(
            revenue=1000.0,
            net_income=100.0,
            total_assets=2000.0,
            total_equity=800.0,
            total_debt=500.0,
            current_assets=400.0,
            current_liabilities=200.0,
            ebitda=200.0,
            interest_expense=40.0,
        )
        assert ratios["net_profit_margin"] == pytest.approx(0.1, rel=1e-3)
        assert ratios["current_ratio"] == pytest.approx(2.0, rel=1e-3)
        assert ratios["debt_to_equity"] == pytest.approx(0.625, rel=1e-3)
        assert ratios["interest_coverage"] == pytest.approx(5.0, rel=1e-3)

    def test_safe_division_by_zero(self):
        ratios = self.compute(
            net_income=100.0,
            total_equity=0.0,  # div by zero
        )
        assert ratios["return_on_equity"] is None

    def test_none_inputs_return_none(self):
        ratios = self.compute()  # all None
        for v in ratios.values():
            assert v is None

    def test_interpret_high_leverage(self):
        ratios = {"debt_to_equity": 4.5}
        interp = self.interpret(ratios)
        assert "red flag" in interp["debt_to_equity"].lower() or "🔴" in interp["debt_to_equity"]

    def test_interpret_strong_coverage(self):
        ratios = {"interest_coverage": 8.0}
        interp = self.interpret(ratios)
        assert "🟢" in interp["interest_coverage"]

    def test_altman_z_score_safe_zone(self):
        from src.tools.calculator import altman_z_score
        result = altman_z_score(
            working_capital=500,
            total_assets=2000,
            retained_earnings=800,
            ebit=300,
            market_cap=5000,
            total_liabilities=1200,
            revenue=3000,
        )
        assert result["z_score"] > 2.99
        assert "Safe" in result["zone"]

    def test_altman_z_score_distress_zone(self):
        from src.tools.calculator import altman_z_score
        result = altman_z_score(
            working_capital=-200,
            total_assets=1000,
            retained_earnings=-500,
            ebit=-100,
            market_cap=100,
            total_liabilities=900,
            revenue=400,
        )
        assert result["z_score"] < 1.81
        assert "Distress" in result["zone"]


class TestWebSearch:
    """Tests for web search tool (mocked)."""

    @patch("src.tools.web_search._ddg_search")
    def test_fallback_to_ddg_when_no_tavily(self, mock_ddg):
        mock_ddg.return_value = [{"title": "Test", "snippet": "A result", "url": "https://example.com"}]
        from src.tools.web_search import web_search
        import os
        os.environ.pop("TAVILY_API_KEY", None)
        results = web_search("Tesla credit risk")
        assert len(results) > 0
        assert "title" in results[0]

    def test_result_format(self):
        from src.tools.web_search import _ddg_search
        # Should always return list of dicts with title, snippet, url
        with patch("duckduckgo_search.DDGS") as mock_ddgs:
            mock_ctx = MagicMock()
            mock_ddgs.return_value.__enter__ = lambda s: mock_ctx
            mock_ddgs.return_value.__exit__ = MagicMock(return_value=False)
            mock_ctx.text.return_value = [
                {"title": "T", "body": "B", "href": "https://example.com"}
            ]
            results = _ddg_search("test", 1)
            assert results[0]["snippet"] == "B"
            assert results[0]["url"] == "https://example.com"


class TestSECFetcher:
    """Tests for SEC EDGAR fetcher (mocked to avoid network calls)."""

    @patch("src.tools.sec_fetcher.requests.get")
    def test_cik_not_found_returns_error(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.text = ""  # No CIK match
        mock_get.return_value = mock_resp
        from src.tools.sec_fetcher import fetch_sec_filing_summary
        result = fetch_sec_filing_summary("NonExistentCorp12345")
        assert "error" in result

    @patch("src.tools.sec_fetcher._get_cik")
    @patch("src.tools.sec_fetcher._get_recent_10k")
    def test_successful_fetch(self, mock_10k, mock_cik):
        mock_cik.return_value = "12345"
        mock_10k.return_value = {
            "company_name": "APPLE INC",
            "cik": "12345",
            "latest_10k_date": "2023-11-03",
            "sic_description": "Electronic Computers",
            "edgar_url": "https://www.sec.gov/...",
        }
        from src.tools.sec_fetcher import fetch_sec_filing_summary
        result = fetch_sec_filing_summary("Apple")
        assert result["company_name"] == "APPLE INC"
        assert result["latest_10k_date"] == "2023-11-03"


# ── Memory Store Tests ────────────────────────────────────────────────────────

class TestMemoryStore:
    """Tests for SQLite memory store."""

    def setup_method(self, tmp_path=None):
        import tempfile, os
        self.db_file = tempfile.mktemp(suffix=".db")

    def teardown_method(self):
        import os
        try:
            os.unlink(self.db_file)
        except Exception:
            pass

    def test_save_and_retrieve_report(self):
        from src.memory.store import ResearchMemoryStore
        store = ResearchMemoryStore(db_path=self.db_file)
        rid = store.save_report(
            company="Test Corp",
            task="Assess credit risk for Test Corp",
            report="# Risk Report\n\nLow risk company.",
            risk_score=3.2,
            risk_level="LOW",
        )
        assert len(rid) == 12
        text = store.get_report_by_id(rid)
        assert "Low risk company" in text

    def test_past_reports_retrieval(self):
        from src.memory.store import ResearchMemoryStore
        store = ResearchMemoryStore(db_path=self.db_file)
        store.save_report("ACME", "task 1", "report 1")
        store.save_report("ACME", "task 2", "report 2")
        past = store.get_past_reports("ACME")
        assert len(past) == 2

    def test_entity_facts_upsert(self):
        from src.memory.store import ResearchMemoryStore
        store = ResearchMemoryStore(db_path=self.db_file)
        store.upsert_fact("Tesla", "revenue_2023", 96.8, confidence=0.95)
        facts = store.get_entity_facts("Tesla")
        assert "revenue_2023" in facts
        assert facts["revenue_2023"]["value"] == 96.8
        assert facts["revenue_2023"]["confidence"] == 0.95

    def test_entity_facts_overwrite(self):
        from src.memory.store import ResearchMemoryStore
        store = ResearchMemoryStore(db_path=self.db_file)
        store.upsert_fact("ACME", "rating", "BB")
        store.upsert_fact("ACME", "rating", "BBB")  # update
        facts = store.get_entity_facts("ACME")
        assert facts["rating"]["value"] == "BBB"

    def test_stats(self):
        from src.memory.store import ResearchMemoryStore
        store = ResearchMemoryStore(db_path=self.db_file)
        store.save_report("X Corp", "task", "report")
        stats = store.stats()
        assert stats["total_reports"] == 1
        assert stats["total_entity_facts"] == 0


# ── Supervisor Routing Tests ──────────────────────────────────────────────────

class TestSupervisor:
    """Tests for rule-based supervisor routing."""

    def setup_method(self):
        from src.agents.supervisor import SupervisorAgent
        self.agent = SupervisorAgent(llm=MagicMock())

    def test_routes_to_researcher_when_no_research(self):
        state = {"raw_research": [], "analysis": None, "report": None, "review_notes": None}
        result = self.agent.decide(state)
        assert result["next_agent"] == "researcher"

    def test_routes_to_analyst_when_research_done(self):
        state = {"raw_research": ["finding 1"], "analysis": None, "report": None, "review_notes": None}
        result = self.agent.decide(state)
        assert result["next_agent"] == "analyst"

    def test_routes_to_report_writer_when_analysis_done(self):
        state = {"raw_research": ["f"], "analysis": "risk score 7", "report": None, "review_notes": None}
        result = self.agent.decide(state)
        assert result["next_agent"] == "report_writer"

    def test_routes_to_reviewer_when_report_done(self):
        state = {"raw_research": ["f"], "analysis": "a", "report": "# Report", "review_notes": None}
        result = self.agent.decide(state)
        assert result["next_agent"] == "reviewer"

    def test_routes_to_end_when_review_done(self):
        state = {"raw_research": ["f"], "analysis": "a", "report": "# Report", "review_notes": "LGTM"}
        result = self.agent.decide(state)
        assert result["next_agent"] == "end"
