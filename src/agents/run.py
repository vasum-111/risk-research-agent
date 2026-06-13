"""
CLI Entry Point for the Risk Research Agent

Usage:
    python src/agents/run.py --task "Assess credit risk for Stripe"
    python src/agents/run.py --task "Risk analysis of commercial real estate sector"
"""

import argparse
import logging
import os
import re
import uuid

from langchain_openai import ChatOpenAI
from src.agents.graph import build_graph

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def extract_company(task: str, llm: ChatOpenAI) -> str:
    """Use LLM to extract company/topic name from task."""
    from langchain.schema import HumanMessage
    resp = llm.invoke([HumanMessage(content=(
        f"Extract the company name or topic from this task. "
        f"Reply with ONLY the name, nothing else.\nTask: {task}"
    ))])
    return resp.content.strip()


def run_agent(task: str, model: str = "gpt-4o-mini") -> str:
    """Run the full risk research pipeline and return the final report."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable not set")

    llm = ChatOpenAI(model=model, temperature=0.1)

    # Extract company/topic
    company = extract_company(task, llm)
    logger.info(f"Research target: {company}")

    # Build and run the agent graph
    graph = build_graph(llm)
    thread_id = str(uuid.uuid4())

    initial_state = {
        "task": task,
        "company_name": company,
        "raw_research": [],
        "analysis": None,
        "report": None,
        "review_notes": None,
        "next_agent": "supervisor",
        "iteration": 0,
        "sources": [],
    }

    config = {"configurable": {"thread_id": thread_id}}

    logger.info("Starting agent pipeline...")
    final_state = None
    for step in graph.stream(initial_state, config=config):
        for node, state in step.items():
            logger.info(f"  ✓ {node} completed")
            final_state = state

    report = final_state.get("report", "No report generated.") if final_state else "Pipeline failed."

    return report


def main():
    parser = argparse.ArgumentParser(description="Risk Research Agent")
    parser.add_argument("--task", required=True, help="Research task, e.g. 'Assess credit risk for Stripe'")
    parser.add_argument("--model", default="gpt-4o-mini", help="OpenAI model to use")
    parser.add_argument("--output", help="Optional: save report to file")
    args = parser.parse_args()

    print(f"\n🔍 Starting risk research: {args.task}\n{'='*60}")

    report = run_agent(args.task, model=args.model)

    print("\n" + report)

    if args.output:
        with open(args.output, "w") as f:
            f.write(report)
        print(f"\n📄 Report saved to {args.output}")


if __name__ == "__main__":
    main()
