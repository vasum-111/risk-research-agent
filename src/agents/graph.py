"""
LangGraph Multi-Agent Risk Research System

State machine that orchestrates:
Supervisor → Researcher → Analyst → Report Writer → Reviewer → END
"""

import logging
from typing import TypedDict, Annotated, List, Optional
import operator

from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver

from src.agents.researcher import ResearcherAgent
from src.agents.analyst import AnalystAgent
from src.agents.report_writer import ReportWriterAgent
from src.agents.supervisor import SupervisorAgent

logger = logging.getLogger(__name__)


# --- State Schema ---

class ResearchState(TypedDict):
    """Shared state passed between all agents."""
    task: str                                           # Original user request
    company_name: str                                   # Extracted company/topic
    raw_research: Annotated[List[str], operator.add]   # All gathered data
    analysis: Optional[str]                             # Analyst output
    report: Optional[str]                               # Final report
    review_notes: Optional[str]                         # Reviewer feedback
    next_agent: str                                     # Supervisor routing decision
    iteration: int                                      # Loop guard
    sources: Annotated[List[dict], operator.add]        # All cited sources


# --- Node Functions ---

def supervisor_node(state: ResearchState, supervisor: SupervisorAgent) -> ResearchState:
    """Supervisor decides which agent runs next."""
    decision = supervisor.decide(state)
    logger.info(f"Supervisor → next: {decision['next_agent']}")
    return {**state, "next_agent": decision["next_agent"]}


def researcher_node(state: ResearchState, researcher: ResearcherAgent) -> ResearchState:
    """Researcher gathers data from web, SEC, news."""
    result = researcher.research(state["company_name"], state["task"])
    return {
        **state,
        "raw_research": result["findings"],
        "sources": result["sources"],
        "next_agent": "supervisor",
    }


def analyst_node(state: ResearchState, analyst: AnalystAgent) -> ResearchState:
    """Analyst processes raw research into structured analysis."""
    analysis = analyst.analyze(
        company=state["company_name"],
        research=state["raw_research"],
        sources=state["sources"],
    )
    return {**state, "analysis": analysis, "next_agent": "supervisor"}


def report_writer_node(state: ResearchState, writer: ReportWriterAgent) -> ResearchState:
    """Report writer synthesizes analysis into final report."""
    report = writer.write(
        company=state["company_name"],
        task=state["task"],
        analysis=state["analysis"],
        sources=state["sources"],
    )
    return {**state, "report": report, "next_agent": "supervisor"}


def reviewer_node(state: ResearchState, llm: ChatOpenAI) -> ResearchState:
    """Reviewer fact-checks and flags low-confidence claims."""
    from langchain.schema import HumanMessage, SystemMessage

    if not state.get("report"):
        return {**state, "next_agent": "end"}

    messages = [
        SystemMessage(content=(
            "You are a risk report reviewer. Check the report for:\n"
            "1. Claims without source citations\n"
            "2. Numbers that seem inconsistent\n"
            "3. Overconfident language without data support\n"
            "Add [UNVERIFIED] tags where needed, or confirm the report is sound."
        )),
        HumanMessage(content=f"Review this risk report:\n\n{state['report']}"),
    ]
    response = llm.invoke(messages)
    return {
        **state,
        "review_notes": response.content,
        "next_agent": "end",
    }


def route_agent(state: ResearchState) -> str:
    """Conditional routing based on supervisor decision."""
    next_a = state.get("next_agent", "end")
    if state.get("iteration", 0) > 10:  # Loop guard
        return "end"
    if next_a == "researcher":
        return "researcher"
    elif next_a == "analyst":
        return "analyst"
    elif next_a == "report_writer":
        return "report_writer"
    elif next_a == "reviewer":
        return "reviewer"
    return "end"


# --- Graph Builder ---

def build_graph(
    llm: ChatOpenAI,
    memory_path: str = "data/agent_memory.db",
) -> StateGraph:
    """Assemble the LangGraph multi-agent workflow."""

    supervisor = SupervisorAgent(llm)
    researcher = ResearcherAgent(llm)
    analyst = AnalystAgent(llm)
    writer = ReportWriterAgent(llm)

    workflow = StateGraph(ResearchState)

    # Add nodes
    workflow.add_node("supervisor", lambda s: supervisor_node(s, supervisor))
    workflow.add_node("researcher", lambda s: researcher_node(s, researcher))
    workflow.add_node("analyst", lambda s: analyst_node(s, analyst))
    workflow.add_node("report_writer", lambda s: report_writer_node(s, writer))
    workflow.add_node("reviewer", lambda s: reviewer_node(s, llm))

    # Entry point
    workflow.set_entry_point("supervisor")

    # Routing from supervisor
    workflow.add_conditional_edges(
        "supervisor",
        route_agent,
        {
            "researcher": "researcher",
            "analyst": "analyst",
            "report_writer": "report_writer",
            "reviewer": "reviewer",
            "end": END,
        },
    )

    # All agents return to supervisor after completion
    workflow.add_edge("researcher", "supervisor")
    workflow.add_edge("analyst", "supervisor")
    workflow.add_edge("report_writer", "supervisor")
    workflow.add_edge("reviewer", END)

    # Compile with memory (persists conversation across runs)
    memory = SqliteSaver.from_conn_string(memory_path)
    app = workflow.compile(checkpointer=memory)

    return app
