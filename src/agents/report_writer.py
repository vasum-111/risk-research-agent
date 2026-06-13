"""
Report Writer Agent — Synthesizes analysis into a professional risk report.
"""

import logging
from typing import List, Dict
from datetime import datetime
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage

logger = logging.getLogger(__name__)

WRITER_SYSTEM = """You are a senior risk analyst writing professional reports for credit committees and executives.

Your reports must be:
- Clear and scannable (use headers, bullets, emoji risk indicators)
- Evidence-based (every claim cites a source)
- Actionable (include specific recommendations)
- Appropriately confident (distinguish what is known vs. estimated)

Format: Executive Summary → Key Metrics → Risk Factors → Recommendation
Use 🔴 HIGH | 🟡 MEDIUM | 🟢 LOW risk indicators."""

REPORT_TEMPLATE = """Write a professional risk assessment report.

Company/Topic: {company}
Original Request: {task}

Analysis from Risk Analyst:
{analysis}

Sources Available:
{sources_summary}

Generate a complete risk report with:
1. EXECUTIVE SUMMARY (3-4 sentences, overall risk level)
2. KEY QUANTITATIVE METRICS (table format)
3. RISK FACTORS (🔴/🟡/🟢 with evidence and source citations)
4. POSITIVE FACTORS / MITIGANTS
5. RECOMMENDATION (specific, actionable)
6. CONFIDENCE & DATA LIMITATIONS

Date: {date}
"""


class ReportWriterAgent:
    def __init__(self, llm: ChatOpenAI):
        self.llm = llm

    def write(
        self,
        company: str,
        task: str,
        analysis: str,
        sources: List[Dict],
    ) -> str:
        """Generate a complete, professional risk report."""
        sources_summary = self._format_sources(sources)

        messages = [
            SystemMessage(content=WRITER_SYSTEM),
            HumanMessage(content=REPORT_TEMPLATE.format(
                company=company,
                task=task,
                analysis=analysis,
                sources_summary=sources_summary,
                date=datetime.now().strftime("%B %d, %Y"),
            )),
        ]

        response = self.llm.invoke(messages)
        report = response.content

        # Add header
        header = (
            f"{'='*60}\n"
            f"RISK ASSESSMENT REPORT\n"
            f"Company/Topic: {company}\n"
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M UTC')}\n"
            f"{'='*60}\n\n"
        )

        return header + report

    def _format_sources(self, sources: List[Dict]) -> str:
        if not sources:
            return "No structured sources available."
        lines = []
        for i, s in enumerate(sources[:10], 1):
            src_type = s.get("type", "Unknown")
            title = s.get("title", s.get("company", "Unknown"))
            url = s.get("url", "")
            lines.append(f"[{i}] {src_type}: {title}" + (f" — {url}" if url else ""))
        return "\n".join(lines)
