"""
Financial Ratio Calculator Tool
Computes key financial ratios used in credit/risk analysis.
"""

import math
from typing import Dict, Optional


def compute_financial_ratios(
    revenue: Optional[float] = None,
    net_income: Optional[float] = None,
    total_assets: Optional[float] = None,
    total_equity: Optional[float] = None,
    total_debt: Optional[float] = None,
    current_assets: Optional[float] = None,
    current_liabilities: Optional[float] = None,
    ebitda: Optional[float] = None,
    interest_expense: Optional[float] = None,
    operating_cash_flow: Optional[float] = None,
    free_cash_flow: Optional[float] = None,
    market_cap: Optional[float] = None,
) -> Dict[str, Optional[float]]:
    """
    Compute standard financial ratios from raw financials.

    All inputs in consistent units (e.g., millions USD).
    Returns dict of ratio_name -> value (None if data missing).
    """
    ratios: Dict[str, Optional[float]] = {}

    # --- Profitability ---
    ratios["net_profit_margin"] = _safe_div(net_income, revenue)
    ratios["return_on_assets"] = _safe_div(net_income, total_assets)
    ratios["return_on_equity"] = _safe_div(net_income, total_equity)
    ratios["ebitda_margin"] = _safe_div(ebitda, revenue)

    # --- Leverage ---
    ratios["debt_to_equity"] = _safe_div(total_debt, total_equity)
    ratios["debt_to_assets"] = _safe_div(total_debt, total_assets)
    ratios["equity_multiplier"] = _safe_div(total_assets, total_equity)

    # --- Coverage ---
    ratios["interest_coverage"] = _safe_div(ebitda, interest_expense)
    ratios["debt_to_ebitda"] = _safe_div(total_debt, ebitda)
    ratios["operating_cf_to_debt"] = _safe_div(operating_cash_flow, total_debt)

    # --- Liquidity ---
    ratios["current_ratio"] = _safe_div(current_assets, current_liabilities)
    if current_assets is not None and current_liabilities is not None:
        # Quick ratio approximation (assume inventory ~20% of CA)
        ratios["quick_ratio"] = _safe_div(current_assets * 0.8, current_liabilities)
    else:
        ratios["quick_ratio"] = None

    # --- Valuation ---
    ratios["price_to_earnings"] = _safe_div(market_cap, net_income)
    ratios["price_to_sales"] = _safe_div(market_cap, revenue)
    ratios["ev_to_ebitda"] = None  # requires enterprise value input

    # --- Cash Flow ---
    ratios["free_cash_flow_margin"] = _safe_div(free_cash_flow, revenue)
    ratios["fcf_to_debt"] = _safe_div(free_cash_flow, total_debt)

    return ratios


def interpret_ratios(ratios: Dict[str, Optional[float]]) -> Dict[str, str]:
    """
    Provide qualitative interpretation for each computed ratio.
    Returns dict of ratio_name -> interpretation string.
    """
    interpretations = {}

    # Debt-to-Equity
    dte = ratios.get("debt_to_equity")
    if dte is not None:
        if dte < 0.5:
            interpretations["debt_to_equity"] = f"{dte:.2f} — Low leverage (conservative)"
        elif dte < 1.5:
            interpretations["debt_to_equity"] = f"{dte:.2f} — Moderate leverage"
        elif dte < 3.0:
            interpretations["debt_to_equity"] = f"{dte:.2f} — High leverage (elevated risk)"
        else:
            interpretations["debt_to_equity"] = f"{dte:.2f} — Very high leverage (🔴 red flag)"

    # Interest Coverage
    ic = ratios.get("interest_coverage")
    if ic is not None:
        if ic >= 5:
            interpretations["interest_coverage"] = f"{ic:.2f}x — Strong coverage (🟢)"
        elif ic >= 2:
            interpretations["interest_coverage"] = f"{ic:.2f}x — Adequate coverage (🟡)"
        else:
            interpretations["interest_coverage"] = f"{ic:.2f}x — Weak coverage (🔴 distress risk)"

    # Current Ratio
    cr = ratios.get("current_ratio")
    if cr is not None:
        if cr >= 2:
            interpretations["current_ratio"] = f"{cr:.2f} — Strong liquidity (🟢)"
        elif cr >= 1:
            interpretations["current_ratio"] = f"{cr:.2f} — Adequate liquidity (🟡)"
        else:
            interpretations["current_ratio"] = f"{cr:.2f} — Liquidity concern (🔴)"

    # Net Profit Margin
    npm = ratios.get("net_profit_margin")
    if npm is not None:
        if npm >= 0.15:
            interpretations["net_profit_margin"] = f"{npm:.1%} — High profitability (🟢)"
        elif npm >= 0.05:
            interpretations["net_profit_margin"] = f"{npm:.1%} — Moderate profitability"
        elif npm >= 0:
            interpretations["net_profit_margin"] = f"{npm:.1%} — Thin margins (🟡)"
        else:
            interpretations["net_profit_margin"] = f"{npm:.1%} — Unprofitable (🔴)"

    # Debt/EBITDA
    de = ratios.get("debt_to_ebitda")
    if de is not None:
        if de < 2:
            interpretations["debt_to_ebitda"] = f"{de:.2f}x — Low debt burden (🟢)"
        elif de < 4:
            interpretations["debt_to_ebitda"] = f"{de:.2f}x — Manageable debt"
        elif de < 6:
            interpretations["debt_to_ebitda"] = f"{de:.2f}x — Elevated debt (🟡)"
        else:
            interpretations["debt_to_ebitda"] = f"{de:.2f}x — Heavy debt load (🔴)"

    return interpretations


def altman_z_score(
    working_capital: float,
    total_assets: float,
    retained_earnings: float,
    ebit: float,
    market_cap: float,
    total_liabilities: float,
    revenue: float,
) -> Dict[str, float]:
    """
    Compute Altman Z-Score (public company version).

    Z > 2.99 → Safe zone
    1.81 < Z < 2.99 → Grey zone
    Z < 1.81 → Distress zone
    """
    x1 = working_capital / total_assets
    x2 = retained_earnings / total_assets
    x3 = ebit / total_assets
    x4 = market_cap / total_liabilities
    x5 = revenue / total_assets

    z = 1.2 * x1 + 1.4 * x2 + 3.3 * x3 + 0.6 * x4 + 1.0 * x5

    if z > 2.99:
        zone = "Safe (🟢)"
    elif z > 1.81:
        zone = "Grey (🟡)"
    else:
        zone = "Distress (🔴)"

    return {
        "z_score": round(z, 3),
        "zone": zone,
        "x1_working_capital_ratio": round(x1, 4),
        "x2_retained_earnings_ratio": round(x2, 4),
        "x3_ebit_ratio": round(x3, 4),
        "x4_market_equity_ratio": round(x4, 4),
        "x5_asset_turnover": round(x5, 4),
    }


def _safe_div(numerator: Optional[float], denominator: Optional[float]) -> Optional[float]:
    """Safe division returning None if either input is None or denominator is zero."""
    if numerator is None or denominator is None:
        return None
    if denominator == 0:
        return None
    result = numerator / denominator
    # Return None for obviously unreasonable ratios (data error)
    if math.isnan(result) or math.isinf(result):
        return None
    return round(result, 4)
