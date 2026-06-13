# 🔗 Agentic Risk Research Assistant

A multi-agent AI system built with **LangGraph** that autonomously researches, analyzes, and generates structured risk reports on companies, sectors, or financial instruments.

> **Built to demonstrate:** LangGraph · Multi-agent orchestration · Tool use · Autonomous reasoning · Persistent memory

---

## 🎬 What It Does

You say: *"Give me a risk assessment of Stripe's credit portfolio"*

The agent does:
1. 🔍 **Researcher Agent** — searches web, pulls SEC filings, news, financial data
2. 📊 **Analyst Agent** — quantifies risks, computes ratios, identifies red flags
3. 📝 **Report Writer Agent** — synthesizes into a structured risk report
4. ✅ **Reviewer Agent** — fact-checks claims, flags low-confidence assertions

You get: A professional, cited risk report in ~60 seconds.

---

## 🏗️ Agent Architecture

```
User Input
    │
    ▼
┌──────────────────────────────────────────┐
│              Supervisor Agent             │
│  Decides which agents to run and in what order │
└──────┬─────────┬──────────┬──────────────┘
       │         │          │
       ▼         ▼          ▼
 Researcher   Analyst   Report Writer
   Agent       Agent       Agent
       │         │          │
       ▼         ▼          ▼
  [web_search] [sql_query] [chart_gen]
  [sec_fetch]  [calc]      [format]
  [news_api]   [stats]
       │         │          │
       └─────────┴──────────┘
                 │
                 ▼
          Reviewer Agent
          (fact-check)
                 │
                 ▼
          Final Report
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/risk-research-agent
cd risk-research-agent
pip install -r requirements.txt

export OPENAI_API_KEY=your_key
export TAVILY_API_KEY=your_key  # free at tavily.com for web search

# Run a research task
python src/agents/run.py --task "Assess credit risk for [company name]"

# Or launch the Streamlit UI
streamlit run app/main.py
```

---

## 📁 Project Structure

```
risk-research-agent/
├── src/
│   ├── agents/
│   │   ├── graph.py           # LangGraph state machine definition
│   │   ├── supervisor.py      # Supervisor agent (routes tasks)
│   │   ├── researcher.py      # Web search + data gathering
│   │   ├── analyst.py         # Quantitative analysis
│   │   ├── report_writer.py   # Report generation
│   │   └── run.py             # CLI entry point
│   ├── tools/
│   │   ├── web_search.py      # Tavily web search
│   │   ├── sec_fetcher.py     # SEC EDGAR API
│   │   ├── calculator.py      # Financial ratio calculations
│   │   └── chart_generator.py # Matplotlib chart generation
│   └── memory/
│       └── store.py           # Persistent research memory
├── app/
│   └── main.py                # Streamlit UI
├── tests/
└── requirements.txt
```

---

## 📋 Example Report Output

```
RISK ASSESSMENT REPORT
Company: Acme Financial Corp
Generated: 2026-06-13 | Confidence: 0.87

EXECUTIVE SUMMARY
─────────────────
Overall Risk Level: MEDIUM-HIGH
Credit Risk Score: 6.8 / 10

KEY RISK FACTORS
────────────────
🔴 HIGH:  Debt-to-equity ratio 4.2x (industry avg: 2.1x) [Source: 10-K, p.42]
🔴 HIGH:  Net charge-off rate increased 180bps YoY to 3.2% [Source: Q4 Earnings, p.8]
🟡 MED:   Regulatory scrutiny from CFPB on lending practices [Source: Reuters, Jun 2026]
🟡 MED:   Concentrated loan book: 62% in commercial real estate [Source: 10-K, p.31]
🟢 LOW:   Tier 1 capital ratio 13.2% (well above 8% requirement)

QUANTITATIVE METRICS
────────────────────
Revenue (TTM):      $2.3B  (+8% YoY)
Net Income (TTM):   $180M  (-22% YoY)
D/E Ratio:          4.2x   (⚠ elevated)
Charge-off Rate:    3.2%   (⚠ rising)
Tier 1 Capital:     13.2%  (✓ adequate)

RECOMMENDATION
──────────────
Exercise caution. Rising charge-offs and elevated leverage warrant closer monitoring.
Recommend quarterly credit review with stress testing at +100bps rate scenario.
```

---

## 🔧 Tech Stack

| Component | Technology |
|-----------|-----------|
| Agent Framework | LangGraph |
| LLM | GPT-4o |
| Web Search | Tavily API |
| SEC Data | EDGAR API |
| Memory | LangGraph Checkpointer (SQLite) |
| UI | Streamlit |
| Charts | Matplotlib |
