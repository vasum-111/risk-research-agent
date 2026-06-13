"""
Supervisor Agent — Routes tasks between specialized agents.
"""

import logging
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage

logger = logging.getLogger(__name__)

SUPERVISOR_SYSTEM = """You are an orchestration supervisor for a risk research team.

Based on the current state, decide which agent should act next:
- "researcher"    → when raw data/research is missing
- "analyst"       → when research is gathered but analysis is missing
- "report_writer" → when analysis is done but report is missing
- "reviewer"      → when report is written and needs fact-checking
- "end"           → when report is complete and reviewed

Respond with ONLY the agent name: researcher | analyst | report_writer | reviewer | end"""


class SupervisorAgent:
    def __init__(self, llm: ChatOpenAI):
        self.llm = llm

    def decide(self, state: dict) -> dict:
        """Determine next agent based on current state."""
        # Rule-based routing (fast, deterministic)
        if not state.get("raw_research"):
            return {"next_agent": "researcher"}
        if not state.get("analysis"):
            return {"next_agent": "analyst"}
        if not state.get("report"):
            return {"next_agent": "report_writer"}
        if not state.get("review_notes"):
            return {"next_agent": "reviewer"}
        return {"next_agent": "end"}
