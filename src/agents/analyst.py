"""
Analyst Agent — Quantitative analysis and risk scoring from research data.
"""

import re
import logging
from typing import List, Dict
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage

logger = logging.getLogger(__name__)

ANALYST_SYSTEM = """You are a senior credit risk analyst with expertise in financial statement analysis,
credit risk modeling, and regulatory compliance.

Given raw research data, you must:
1. Extract and validate key financial metrics (revenue, debt, ratios)
2. Identify and categorize risk factors (HIGH/MEDIUM/LOW)
3. Compute a risk score (1-10, where 10 = highest risk)
4. Compare metrics against industry benchmarks
5. Identify data gaps that affect confidence

Output a structured JSON analysis followed by narrative insights.
Always cite the source for each data point."""

RISK_SCORE_PROMPT = """Based on this research, provide:

1. RISK_SCORE: A number 1-10 (10=highest risk)
2. RISK_LEVEL: LOW / MEDIUM / MEDIUM-HIGH / HIGH / CRITICAL
3. KEY_METRICS: Extract all financial numbers you find (revenue, debt, ratios, etc.)
4. RISK_FACTORS: List each risk with severity (HIGH/MEDIUM/LOW) and evidence
5. POSITIVE_FACTORS: Mitigating strengths
6. CONFIDENCE: Your confidence in this assessment (0.0-1.0) based on data quality

Research:
{research}

Company: {company}
"""


class AnalystAgent:
    def __init__(self, llm: ChatOpenAI):
        self.llm = llm

    def analyze(self, company: str, research: List[str], sources: List[dict]) -> str:
        """
        Produce structured quantitative risk analysis.

        Returns:
            Structured analysis string with risk score, factors, metrics
        """
        research_text = "\n".join(research[:25])  # Cap context

        messages = [
            SystemMessage(content=ANALYST_SYSTEM),
            HumanMessage(content=RISK_SCORE_PROMPT.format(
                research=research_text, company=company
            )),
        ]

        response = self.llm.invoke(messages)
        analysis_text = response.content

        # Extract risk score for logging
        score_match = re.search(r"RISK_SCORE[:\s]+(\d+(?:\.\d+)?)", analysis_text)
        if score_match:
            logger.info(f"Risk score for {company}: {score_match.group(1)}/10")

        return analysis_text
