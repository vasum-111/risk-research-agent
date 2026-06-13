"""
Streamlit UI for the Agentic Risk Research System.

Run:
    streamlit run app/main.py
"""

import os
import sys
import time
import streamlit as st

# Allow imports from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Risk Research Agent",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
.risk-badge-high   { background:#ff4b4b; color:white; padding:4px 12px; border-radius:12px; font-weight:600; }
.risk-badge-medium { background:#ffa500; color:white; padding:4px 12px; border-radius:12px; font-weight:600; }
.risk-badge-low    { background:#00b050; color:white; padding:4px 12px; border-radius:12px; font-weight:600; }
.agent-step        { background:#1e1e2e; border-left:3px solid #7c3aed; padding:8px 12px; margin:4px 0; border-radius:4px; font-family:monospace; }
.report-block      { background:#0d1117; border:1px solid #30363d; border-radius:8px; padding:20px; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/search--v1.png", width=60)
    st.title("Risk Research Agent")
    st.caption("Powered by LangGraph + GPT-4o")

    st.divider()
    st.subheader("⚙️ Configuration")

    openai_key = st.text_input(
        "OpenAI API Key",
        value=os.environ.get("OPENAI_API_KEY", ""),
        type="password",
        help="Required. Get yours at platform.openai.com",
    )

    tavily_key = st.text_input(
        "Tavily API Key (optional)",
        value=os.environ.get("TAVILY_API_KEY", ""),
        type="password",
        help="For better web search. Falls back to DuckDuckGo if blank.",
    )

    model = st.selectbox(
        "LLM Model",
        ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
        help="gpt-4o-mini is fastest and cheapest; gpt-4o gives best reports",
    )

    st.divider()
    st.subheader("📊 Past Reports")

    if st.button("View Report History"):
        try:
            from src.memory.store import ResearchMemoryStore
            store = ResearchMemoryStore()
            stats = store.stats()
            st.metric("Total Reports", stats["total_reports"])
            st.metric("Entity Facts", stats["total_entity_facts"])
        except Exception as e:
            st.error(f"Memory store error: {e}")

    st.divider()
    st.caption("Built with LangGraph · LangChain · SEC EDGAR · Tavily")

# ── Main UI ──────────────────────────────────────────────────────────────────

st.title("🔍 Agentic Risk Research System")
st.caption("Multi-agent pipeline: Researcher → Analyst → Report Writer → Reviewer")

# Task input
col1, col2 = st.columns([4, 1])
with col1:
    task = st.text_area(
        "Research Task",
        placeholder=(
            "Examples:\n"
            "• Assess credit risk for Tesla Inc\n"
            "• Analyze financial risk in commercial real estate sector 2024\n"
            "• Evaluate counterparty risk for JPMorgan Chase"
        ),
        height=100,
        label_visibility="collapsed",
    )
with col2:
    run_btn = st.button("🚀 Run Research", type="primary", use_container_width=True)
    clear_btn = st.button("🗑️ Clear", use_container_width=True)

if clear_btn:
    st.session_state.pop("last_report", None)
    st.session_state.pop("agent_log", None)
    st.rerun()

# ── Pipeline execution ───────────────────────────────────────────────────────

if run_btn:
    if not task.strip():
        st.warning("Please enter a research task.")
    elif not openai_key:
        st.error("OpenAI API Key is required. Enter it in the sidebar.")
    else:
        # Set env vars for submodules
        os.environ["OPENAI_API_KEY"] = openai_key
        if tavily_key:
            os.environ["TAVILY_API_KEY"] = tavily_key

        # Progress display
        progress_placeholder = st.empty()
        log_placeholder = st.empty()
        agent_steps = []

        with st.spinner("Initializing agent pipeline..."):
            try:
                from langchain_openai import ChatOpenAI
                from src.agents.graph import build_graph
                import uuid

                llm = ChatOpenAI(model=model, temperature=0.1, api_key=openai_key)
                graph = build_graph(llm)

                # Extract company name
                from langchain.schema import HumanMessage
                company_resp = llm.invoke([HumanMessage(content=(
                    f"Extract just the company name or topic from: '{task}'. Reply with ONLY the name."
                ))])
                company = company_resp.content.strip()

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

                config = {"configurable": {"thread_id": str(uuid.uuid4())}}

                AGENT_LABELS = {
                    "supervisor": ("🎯", "Supervisor — routing"),
                    "researcher": ("🔬", "Researcher — gathering data"),
                    "analyst": ("📊", "Analyst — scoring risk"),
                    "report_writer": ("✍️", "Report Writer — drafting"),
                    "reviewer": ("✅", "Reviewer — fact-checking"),
                }

                final_state = None
                bar = st.progress(0, text="Starting...")
                step_count = 0
                total_steps = 5

                for stream_step in graph.stream(initial_state, config=config):
                    for node, state in stream_step.items():
                        step_count += 1
                        icon, label = AGENT_LABELS.get(node, ("⚙️", node))
                        agent_steps.append(f"{icon} {label}")
                        final_state = state

                        # Update progress
                        pct = min(int((step_count / total_steps) * 100), 95)
                        bar.progress(pct, text=f"{icon} {label}...")

                        # Live log
                        log_html = "".join(
                            f'<div class="agent-step">{s}</div>' for s in agent_steps
                        )
                        log_placeholder.markdown(log_html, unsafe_allow_html=True)

                bar.progress(100, text="✅ Complete!")
                time.sleep(0.5)
                bar.empty()

                # Extract report
                report_text = (
                    final_state.get("report", "No report generated.")
                    if final_state else "Pipeline failed — check API key and try again."
                )

                # Save to memory
                try:
                    from src.memory.store import ResearchMemoryStore
                    store = ResearchMemoryStore()
                    report_id = store.save_report(
                        company=company,
                        task=task,
                        report=report_text,
                        model=model,
                    )
                    st.session_state["last_report_id"] = report_id
                except Exception:
                    pass

                st.session_state["last_report"] = report_text
                st.session_state["agent_log"] = agent_steps
                st.session_state["last_company"] = company

            except ImportError as e:
                st.error(f"Missing dependency: {e}\n\nRun: `pip install -r requirements.txt`")
            except Exception as e:
                st.error(f"Pipeline error: {e}")

# ── Report Display ────────────────────────────────────────────────────────────

if "last_report" in st.session_state:
    report = st.session_state["last_report"]

    st.divider()

    # Header row
    hcol1, hcol2, hcol3 = st.columns([3, 1, 1])
    with hcol1:
        company_name = st.session_state.get("last_company", "Unknown")
        st.subheader(f"📋 Risk Report: {company_name}")
    with hcol2:
        # Extract risk level from report text
        import re
        risk_match = re.search(r"RISK LEVEL[:\s]+(\w+)", report, re.IGNORECASE)
        if risk_match:
            level = risk_match.group(1).upper()
            css_class = {
                "HIGH": "risk-badge-high",
                "MEDIUM": "risk-badge-medium",
                "MODERATE": "risk-badge-medium",
                "LOW": "risk-badge-low",
            }.get(level, "risk-badge-medium")
            st.markdown(f'<span class="{css_class}">{level} RISK</span>', unsafe_allow_html=True)
    with hcol3:
        st.download_button(
            "⬇️ Download Report",
            data=report,
            file_name=f"risk_report_{company_name.replace(' ', '_')}.md",
            mime="text/markdown",
        )

    # Report body
    with st.container():
        st.markdown(f'<div class="report-block">{report}</div>', unsafe_allow_html=True)

    # Agent execution log
    if "agent_log" in st.session_state:
        with st.expander("🔁 Agent Execution Log", expanded=False):
            for step in st.session_state["agent_log"]:
                st.code(step, language=None)

    # Past reports for same company
    try:
        from src.memory.store import ResearchMemoryStore
        store = ResearchMemoryStore()
        company_name = st.session_state.get("last_company", "")
        past = store.get_past_reports(company_name, limit=5)
        if len(past) > 1:
            with st.expander(f"📁 Past Reports for {company_name} ({len(past)} total)", expanded=False):
                for r in past:
                    col_a, col_b, col_c = st.columns([3, 2, 1])
                    col_a.write(r["task"][:80])
                    col_b.write(r["created_at"][:19])
                    col_c.write(r.get("risk_level") or "—")
    except Exception:
        pass

# ── Empty state ───────────────────────────────────────────────────────────────

else:
    st.divider()
    st.info(
        "👆 Enter a research task and click **Run Research** to start the multi-agent pipeline.\n\n"
        "The system will automatically:\n"
        "1. 🔬 **Search** the web + SEC EDGAR for company data\n"
        "2. 📊 **Analyze** financial risk factors with a 1-10 score\n"
        "3. ✍️ **Generate** a structured risk report\n"
        "4. ✅ **Review** the report for accuracy and completeness"
    )

    # Example tasks
    st.subheader("Example Tasks")
    examples = [
        "Assess credit risk for Tesla Inc",
        "Evaluate financial risk of the US regional banking sector",
        "Analyze counterparty risk for Goldman Sachs",
        "Risk assessment for commercial real estate market 2024",
    ]
    for ex in examples:
        if st.button(f"→ {ex}", key=ex):
            st.session_state["prefill_task"] = ex
            st.rerun()

# Apply prefill if set
if "prefill_task" in st.session_state:
    # Can't set text_area value after render; guide the user
    st.toast(f"Task pre-selected: {st.session_state.pop('prefill_task')}", icon="✅")
