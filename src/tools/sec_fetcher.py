"""
SEC EDGAR API fetcher for public company filings.
No API key required — EDGAR is a public API.
"""

import re
import logging
import requests
from typing import Dict, Optional

logger = logging.getLogger(__name__)
EDGAR_BASE = "https://efts.sec.gov/LATEST/search-index"
HEADERS = {"User-Agent": "RiskResearchAgent contact@example.com"}


def fetch_sec_filing_summary(company_name: str) -> Dict[str, Optional[str]]:
    """
    Fetch key financial data from SEC EDGAR for a public company.

    Returns:
        Dict with filing summary data (or empty strings if not found)
    """
    try:
        # Search for company CIK
        cik = _get_cik(company_name)
        if not cik:
            return {"error": f"Company '{company_name}' not found in SEC EDGAR"}

        # Get recent 10-K filing
        filing_data = _get_recent_10k(cik)
        return filing_data

    except Exception as e:
        logger.error(f"SEC fetch error for {company_name}: {e}")
        return {"error": str(e)}


def _get_cik(company_name: str) -> Optional[str]:
    """Search SEC EDGAR for company CIK number."""
    try:
        url = f"https://efts.sec.gov/LATEST/search-index?q=%22{requests.utils.quote(company_name)}%22&dateRange=custom&startdt=2024-01-01&forms=10-K"
        resp = requests.get(
            f"https://www.sec.gov/cgi-bin/browse-edgar?company={requests.utils.quote(company_name)}&CIK=&type=10-K&dateb=&owner=include&count=5&search_text=&action=getcompany&output=atom",
            headers=HEADERS,
            timeout=10,
        )
        # Parse CIK from response
        cik_match = re.search(r"CIK=(\d+)", resp.text)
        return cik_match.group(1) if cik_match else None
    except Exception:
        return None


def _get_recent_10k(cik: str) -> Dict:
    """Fetch metadata from the most recent 10-K filing."""
    try:
        url = f"https://data.sec.gov/submissions/CIK{cik.zfill(10)}.json"
        resp = requests.get(url, headers=HEADERS, timeout=10)
        if resp.status_code != 200:
            return {"error": f"Could not fetch filing for CIK {cik}"}

        data = resp.json()
        filings = data.get("filings", {}).get("recent", {})
        forms = filings.get("form", [])
        dates = filings.get("filingDate", [])

        # Find most recent 10-K
        for i, form in enumerate(forms):
            if form == "10-K":
                return {
                    "company_name": data.get("name", "Unknown"),
                    "cik": cik,
                    "latest_10k_date": dates[i] if i < len(dates) else "Unknown",
                    "sic_description": data.get("sicDescription", ""),
                    "state_of_incorporation": data.get("stateOfIncorporation", ""),
                    "fiscal_year_end": data.get("fiscalYearEnd", ""),
                    "edgar_url": f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={cik}&type=10-K",
                }

        return {"company_name": data.get("name", "Unknown"), "note": "No 10-K found"}

    except Exception as e:
        return {"error": str(e)}
