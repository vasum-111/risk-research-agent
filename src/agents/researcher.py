"""
Researcher Agent — Gathers raw data from web, SEC EDGAR, and news sources.
"""

import logging
from typing import List, Dict
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage

from src.tools.web_search import web_search
from src.tools.sec_fetcher import fetch_sec_filing_summary

logger = logging.getLogger(__name__)

RESEARCHER_SYSTEM = """You are a financial research specialist. Your job is to gather comprehensive, factual data about a company or financial topic.

For each research task:
1. Identify what specific data points are needed (financials, news, risk events, regulatory issues)
2. Use available tools to gather that information
3. Return structured findings with clear source citations
4. Flag any data gaps or conflicting information

Be thorough. Missing data is noted, not ignored."""


class ResearcherAgent:
    def __init__(self, llm: ChatOpenAI):
        self.llm = llm

    def research(self, company: str, task: str) -> Dict:
        """
        Gather comprehensive research on a company/topic.

        Returns:
            {"findings": List[str], "sources": List[dict]}
        """
        findings = []
        sources = []

        # 1. Web search for recent news and risk events
        logger.info(f"Searching web for: {company}")
        search_results = self._search_web(company, task)
        findings.extend(search_results["findings"])
        sources.extend(search_results["sources"])

        # 2. SEC EDGAR for regulatory filings
        logger.info(f"Fetching SEC filings for: {company}")
        sec_results = self._fetch_sec(company)
        findings.extend(sec_results["findings"])
        sources.extend(sec_results["sources"])

        # 3. LLM-synthesized research summary
        summary = self._synthesize(company, task, findings)
        findings.append(summary)

        return {"findings": findings, "sources": sources}

    def _search_web(self, company: str, task: str) -> Dict:
        queries = [
            f"{company} credit risk financial health 2026",
            f"{company} default risk debt obligations",
            f"{company} regulatory issues lawsuits 2026",
            f"{company} earnings revenue financial results",
        ]
        findings = []
        sources = []
        for q in queries:
            try:
                result = web_search(q, max_results=3)
                for r in result:
                    findings.append(f"[WEB] {r['title']}: {r['snippet']}")
                    sources.append({"type": "web", "title": r["title"], "url": r.get("url", "")})
            except Exception as e:
                logger.warning(f"Web search failed for '{q}': {e}")
        return {"findings": findings, "sources": sources}

    def _fetch_sec(self, company: str) -> Dict:
        try:
            filing = fetch_sec_filing_summary(company)
            findings = [f"[SEC] {k}: {v}" for k, v in filing.items() if v]
            sources = [{"type": "SEC EDGAR", "company": company, "form": "10-K"}]
            return {"findings": findings, "sources": sources}
        except Exception as e:
            logger.warning(f"SEC fetch failed for {company}: {e}")
            return {"findings": [f"[SEC] Filing data not available for {company}"], "sources": []}

    def _synthesize(self, company: str, task: str, findings: List[str]) -> str:
        if not findings:
            return f"No data found for {company}."
        context = "\n".join(findings[:20])  # Limit context
        messages = [
            SystemMessage(content=RESEARCHER_SYSTEM),
            HumanMessage(content=(
                f"Task: {task}\nCompany: {company}\n\n"
                f"Raw findings:\n{context}\n\n"
                "Synthesize these findings into a structured research summary. "
                "Highlight: financial health, key risks, recent events, data gaps."
            )),
        ]
        response = self.llm.invoke(messages)
        return f"[SYNTHESIS] {response.content}"
