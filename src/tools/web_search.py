"""
Web Search Tool using Tavily API (or fallback to DuckDuckGo).
"""

import os
import logging
from typing import List, Dict

logger = logging.getLogger(__name__)


def web_search(query: str, max_results: int = 5) -> List[Dict]:
    """
    Search the web for a query. Uses Tavily if API key is set, else DuckDuckGo.

    Returns:
        List of {"title", "snippet", "url"}
    """
    tavily_key = os.environ.get("TAVILY_API_KEY")

    if tavily_key:
        return _tavily_search(query, max_results, tavily_key)
    else:
        logger.warning("TAVILY_API_KEY not set. Using DuckDuckGo fallback.")
        return _ddg_search(query, max_results)


def _tavily_search(query: str, max_results: int, api_key: str) -> List[Dict]:
    """Tavily search — better for financial/factual queries."""
    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=api_key)
        response = client.search(
            query=query,
            search_depth="advanced",
            max_results=max_results,
            include_answer=False,
        )
        return [
            {
                "title": r.get("title", ""),
                "snippet": r.get("content", "")[:500],
                "url": r.get("url", ""),
            }
            for r in response.get("results", [])
        ]
    except Exception as e:
        logger.error(f"Tavily search failed: {e}")
        return []


def _ddg_search(query: str, max_results: int) -> List[Dict]:
    """DuckDuckGo fallback (no API key needed)."""
    try:
        from duckduckgo_search import DDGS
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append({
                    "title": r.get("title", ""),
                    "snippet": r.get("body", "")[:500],
                    "url": r.get("href", ""),
                })
        return results
    except Exception as e:
        logger.error(f"DuckDuckGo search failed: {e}")
        return [{"title": "Search unavailable", "snippet": f"Could not search: {e}", "url": ""}]
