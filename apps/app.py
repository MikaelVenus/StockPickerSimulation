import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pydantic import BaseModel, Field

# ==============================================================================
# PAGE CONFIG & STYLING
# ==============================================================================
st.set_page_config(
    page_title="The Blind Time-Machine | Stock Picker Simulator",
    page_icon="⏳",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .metric-card {
        background-color: #f8f9fb;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 10px;
    }
    .blind-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background-color: #e0f2fe;
        color: #0369a1;
        margin-right: 6px;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# CORE ENGINE: FRICTION CONFIG & FIFO PORTFOLIO LEDGER (FROM NOTEBOOK 03)
# ==============================================================================
class FrictionConfig(BaseModel):
    initial_cash: float = Field(default=100_000.0, gt=0)
    commission_rate: float = Field(default=0.0015, ge=0.0)
    min_commission_usd: float = Field(default=1.0, ge=0.0)
    platform_vat_rate: float = Field(default=0.07, ge=0.0)
    slippage_bps: float = Field(default=5.0, ge=0.0)
    short_term_tax_rate: float = Field(default=0.20, ge=0.0)
    long_term_tax_rate: float = Field(default=0.15, ge=0.0)


FRICTION_PRESETS = {
    "Standard Realistic (0.15% + 7% VAT + ST/LT Tax)": FrictionConfig(),
    "Low Fee Institutional (0.05% + 2 bps + 15%/10% Tax)": FrictionConfig(
        commission_rate=0.0005, min_commission_usd=0.0, platform_vat_rate=0.07,
        slippage_bps=2.0, short_term_tax_rate=0.15, long_term_tax_rate=0.10,
    ),
    "High Fee Retail (0.30% + $5 min + 15 bps + 25%/15% Tax)": FrictionConfig(
        commission_rate=0.0030, min_commission_usd=5.0, platform_vat_rate=0.07,
        slippage_bps=15.0, short_term_tax_rate=0.25, long_term_tax_rate=0.15,
    ),
    "Zero Friction Baseline (0% Fees, 0% Tax)": FrictionConfig(
        commission_rate=0.0, min_commission_usd=0.0, platform_vat_rate=0.0,
        slippage_bps=0.0, short_term_tax_rate=0.0, long_term_tax_rate=0.0,
    ),
}


class TaxLot(BaseModel):
    ticker: str
    shares: float
    cost_basis_per_share: float
    purchase_date: str


class PortfolioLedger:
    """FIFO tax-lot portfolio accounting engine with commissions, VAT, slippage & tax-loss carryforward."""
    def __init__(self, price_map: Dict[str, pd.Series], config: FrictionConfig, name: str = "Portfolio"):
        self.price_map = price_map
        self.config = config
        self.name = name
        self.cash: float = float(config.initial_cash)
        self.lots: Dict[str, List[TaxLot]] = {}
        self.tax_loss_carryforward: float = 0.0

        self.total_commission_paid: float = 0.0
        self.total_vat_paid: float = 0.0
        self.total_slippage_cost: float = 0.0
        self.total_tax_paid: float = 0.0
        self.total_realized_pnl: float = 0.0
        self.total_turnover_usd: float = 0.0

        self.trade_log: List[dict] = []
        self.equity_history: List[dict] = []

    def get_price(self, ticker: str, as_of_date: str) -> float:
        ts = pd.to_datetime(as_of_date)
        hist = self.price_map[ticker]
        valid = hist[hist.index <= ts].dropna()
        if valid.empty:
            return float(hist.dropna().iloc[0])
        return float(valid.iloc[-1])

    def _calc_fee_and_vat(self, gross_usd: float) -> tuple:
        if gross_usd <= 0:
            return 0.0, 0.0
        comm = max(self.config.min_commission_usd, gross_usd * self.config.commission_rate) if (
            self.config.commission_rate > 0 or self.config.min_commission_usd > 0
        ) else 0.0
        vat = comm * self.config.platform_vat_rate
        return comm, vat

    def get_position_shares(self, ticker: str) -> float:
        return sum(l.shares for l in self.lots.get(ticker, []))

    def total_equity(self, as_of_date: str) -> float:
        val = sum(
            self.get_position_shares(t) * self.get_price(t, as_of_date)
            for t in self.lots
            if self.get_position_shares(t) > 1e-9
        )
        return self.cash + val

    def get_holdings_df(self, as_of_date: str, card_lookup: dict, reveal: bool = False) -> pd.DataFrame:
        eq = self.total_equity(as_of_date)
        rows = []
        for t, lot_list in self.lots.items():
            sh = sum(l.shares for l in lot_list)
            if sh <= 1e-9:
                continue
            mkt_price = self.get_price(t, as_of_date)
            cost_val = sum(l.shares * l.cost_basis_per_share for l in lot_list)
            mkt_val = sh * mkt_price
            pnl = mkt_val - cost_val
            ret_pct = (pnl / cost_val * 100.0) if cost_val > 0 else 0.0
            meta = card_lookup.get(t, {})
            row = {
                "Card ID": meta.get("card_id", t),
                "Sector": meta.get("sector", "N/A"),
                "Weight (%)": round(mkt_val / eq * 100.0, 2) if eq > 0 else 0.0,
                "Market Value ($)": round(mkt_val, 2),
                "Unrealized P&L ($)": round(pnl, 2),
                "Return (%)": round(ret_pct, 2),
            }
            if reveal:
                row["Ticker"] = t
                row["Company"] = meta.get("company_name", t)
            rows.append(row)
        return pd.DataFrame(rows)

    def buy(self, ticker: str, target_usd: float, trade_date: str) -> Optional[dict]:
        if target_usd <= 1.0 or self.cash <= 1.0:
            return None
        mkt_price = self.get_price(ticker, trade_date)
        exec_price = mkt_price * (1.0 + self.config.slippage_bps / 10_000.0)
        fee_factor = 1.0 + self.config.commission_rate * (1.0 + self.config.platform_vat_rate)
        max_affordable = max(0.0, self.cash - self.config.min_commission_usd * (1.0 + self.config.platform_vat_rate))
        gross_usd = min(target_usd, self.cash / fee_factor, max_affordable)
        if gross_usd <= 1.0:
            return None
        comm, vat = self._calc_fee_and_vat(gross_usd)
        total_outflow = gross_usd + comm + vat
        if total_outflow > self.cash:
            gross_usd = max(0.0, self.cash - comm - vat)
            total_outflow = gross_usd + comm + vat
            if gross_usd <= 1.0:
                return None

        shares = gross_usd / exec_price
        slippage_usd = shares * (exec_price - mkt_price)
        self.cash -= total_outflow
        self.total_commission_paid += comm
        self.total_vat_paid += vat
        self.total_slippage_cost += slippage_usd
        self.total_turnover_usd += gross_usd

        self.lots.setdefault(ticker, []).append(
            TaxLot(ticker=ticker, shares=shares, cost_basis_per_share=exec_price, purchase_date=trade_date)
        )
        rec = {
            "date": trade_date, "side": "BUY", "ticker": ticker,
            "gross_usd": round(gross_usd, 2), "commission_usd": round(comm, 2),
            "vat_usd": round(vat, 2), "slippage_usd": round(slippage_usd, 2),
            "realized_pnl_usd": 0.0, "tax_usd": 0.0,
        }
        self.trade_log.append(rec)
        return rec

    def sell(self, ticker: str, shares_to_sell: float, trade_date: str) -> Optional[dict]:
        qty = min(shares_to_sell, self.get_position_shares(ticker))
        if qty <= 1e-9:
            return None
        mkt_price = self.get_price(ticker, trade_date)
        exec_price = mkt_price * (1.0 - self.config.slippage_bps / 10_000.0)
        gross_usd = qty * exec_price
        slippage_usd = qty * (mkt_price - exec_price)
        comm, vat = self._calc_fee_and_vat(gross_usd)

        remaining = qty
        sell_ts = pd.to_datetime(trade_date)
        st_pnl, lt_pnl = 0.0, 0.0
        new_lots = []
        for lot in self.lots.get(ticker, []):
            if remaining <= 1e-9:
                new_lots.append(lot)
                continue
            matched = min(lot.shares, remaining)
            lot_pnl = matched * (exec_price - lot.cost_basis_per_share)
            if (sell_ts - pd.to_datetime(lot.purchase_date)).days >= 365:
                lt_pnl += lot_pnl
            else:
                st_pnl += lot_pnl
            if lot.shares - matched > 1e-9:
                new_lots.append(TaxLot(
                    ticker=lot.ticker, shares=lot.shares - matched,
                    cost_basis_per_share=lot.cost_basis_per_share, purchase_date=lot.purchase_date,
                ))
            remaining -= matched
        self.lots[ticker] = new_lots
        realized_pnl = st_pnl + lt_pnl

        tax_usd = 0.0
        if realized_pnl < 0:
            self.tax_loss_carryforward += abs(realized_pnl)
        elif realized_pnl > 0:
            taxable_st = max(0.0, st_pnl + min(0.0, lt_pnl))
            taxable_lt = max(0.0, lt_pnl + min(0.0, st_pnl))
            if self.tax_loss_carryforward > 0:
                u_st = min(taxable_st, self.tax_loss_carryforward)
                taxable_st -= u_st
                self.tax_loss_carryforward -= u_st
                u_lt = min(taxable_lt, self.tax_loss_carryforward)
                taxable_lt -= u_lt
                self.tax_loss_carryforward -= u_lt
            tax_usd = taxable_st * self.config.short_term_tax_rate + taxable_lt * self.config.long_term_tax_rate

        self.cash += gross_usd - comm - vat - tax_usd
        self.total_commission_paid += comm
        self.total_vat_paid += vat
        self.total_slippage_cost += slippage_usd
        self.total_tax_paid += tax_usd
        self.total_realized_pnl += realized_pnl
        self.total_turnover_usd += gross_usd

        rec = {
            "date": trade_date, "side": "SELL", "ticker": ticker,
            "gross_usd": round(gross_usd, 2), "commission_usd": round(comm, 2),
            "vat_usd": round(vat, 2), "slippage_usd": round(slippage_usd, 2),
            "realized_pnl_usd": round(realized_pnl, 2), "tax_usd": round(tax_usd, 2),
        }
        self.trade_log.append(rec)
        return rec

    def rebalance_to_weights(self, target_weights: Dict[str, float], trade_date: str, min_trade_usd: float = 50.0):
        eq = self.total_equity(trade_date)
        all_t = sorted(set(self.lots.keys()) | set(target_weights.keys()))
        sells, buys = [], []
        for t in all_t:
            target_val = eq * target_weights.get(t, 0.0)
            curr_price = self.get_price(t, trade_date)
            curr_val = self.get_position_shares(t) * curr_price
            diff = target_val - curr_val
            if diff < -min_trade_usd:
                sells.append((t, abs(diff) / curr_price))
            elif diff > min_trade_usd:
                buys.append((t, diff))
        for t, sh in sells:
            self.sell(t, sh, trade_date)
        for t, usd in buys:
            self.buy(t, usd, trade_date)
        self.mark_to_market(trade_date)

    def mark_to_market(self, as_of_date: str) -> dict:
        eq = self.total_equity(as_of_date)
        snap = {
            "date": as_of_date,
            "cash_usd": round(self.cash, 2),
            "total_equity_usd": round(eq, 2),
            "net_return_pct": round((eq / self.config.initial_cash - 1.0) * 100.0, 2),
            "total_drag_usd": round(
                self.total_commission_paid + self.total_vat_paid + self.total_slippage_cost + self.total_tax_paid, 2
            ),
        }
        self.equity_history.append(snap)
        return snap


# ==============================================================================
# BUILT-IN DEMO DECK & PRICE GENERATOR (RUNS OUT-OF-THE-BOX WITH ZERO SETUP)
# ==============================================================================
ROUND_DATES = ["2023-06-30", "2024-01-15", "2024-06-30", "2025-01-15", "2025-06-30"]


def build_builtin_demo_data():
    """Creates a realistic 10-card anonymized deck + 5-round price paths for instant play."""
    demo_specs = [
        ("CARD_001", "MSFT", "Microsoft Corp.", "Information Technology", "Systems Software", "Mega-Cap ($200B+)", 94, "Household Consensus",
         32.4, "2.15x", 0.35, 3.1, 38.4, 42.1, {"1Y": 28.4, "3Y": 72.1}, {"1Y": 31.2, "3Y": 65.0},
         "A global enterprise software and cloud infrastructure powerhouse transitioning its installed base toward AI-assisted productivity subscriptions.",
         "Crowded AI Leader", "High recurring enterprise revenue and unmatched distribution support durable margin expansion.", "Premium valuation leaves little room for error if enterprise cloud spending decelerates.",
         [335.0, 388.0, 446.0, 426.0, 495.0]),
        ("CARD_002", "COST", "Costco Wholesale Corp.", "Consumer Staples", "Consumer Staples Merchandise Retail", "Mega-Cap ($200B+)", 86, "Household Consensus",
         38.2, "3.10x", 0.42, 2.6, 28.9, 3.6, {"1Y": 16.5, "3Y": 78.0}, {"1Y": 6.4, "3Y": 24.5},
         "A membership-driven warehouse club operator generating most of its operating profit from high-renewal annual subscriber fees.",
         "Quality Compounder", "90%+ membership renewal rates and scale purchasing power create a resilient defensive moat.", "Trades at a steep earnings multiple for a low-gross-margin physical retailer.",
         [538.0, 680.0, 850.0, 930.0, 990.0]),
        ("CARD_003", "BRK-B", "Berkshire Hathaway Inc.", "Financials", "Multi-Sector Holdings", "Mega-Cap ($200B+)", 82, "Household Consensus",
         21.5, "1.85x", 0.24, 5.4, 15.2, 21.0, {"1Y": 24.1, "3Y": 88.2}, {"1Y": 11.2, "3Y": 44.1},
         "A decentralized conglomerate combining insurance float, regulated freight rail, energy utilities, and a fortress balance sheet.",
         "Defensive Fortress", "Massive cash reserves and diversified earnings streams thrive in higher-rate environments.", "Succession uncertainty and sheer capital base size constrain future percentage growth.",
         [341.0, 368.0, 407.0, 464.0, 492.0]),
        ("CARD_004", "XOM", "Exxon Mobil Corp.", "Energy", "Integrated Oil & Gas", "Mega-Cap ($200B+)", 74, "Household Consensus",
         10.4, "1.12x", 0.21, 9.2, 24.5, 16.8, {"1Y": 26.8, "3Y": 152.0}, {"1Y": 18.4, "3Y": 120.5},
         "An integrated energy producer focused on low-cost upstream basins, refining scale, and disciplined shareholder buybacks.",
         "Cash-Return Value", "High free cash flow yield and low breakeven production costs fund generous dividends.", "Cyclical commodity price exposure and long-term energy transition headwinds cap multiples.",
         [107.0, 99.0, 115.0, 110.0, 108.0]),
        ("CARD_005", "LIN", "Linde plc", "Materials", "Industrial Gases", "Large-Cap ($10B-$200B)", 48, "Mainstream Institutional",
         29.8, "2.05x", 0.48, 3.8, 17.2, 26.4, {"1Y": 31.2, "3Y": 82.4}, {"1Y": 12.1, "3Y": 41.0},
         "A global industrial gas supplier operating long-term take-or-pay onsite contracts across healthcare, electronics, and manufacturing.",
         "Quiet Compounder", "Inflation-indexed contracts and local network density produce predictable margin expansion.", "Industrial volume softness in Europe and China could slow near-term backlog conversion.",
         [381.0, 408.0, 439.0, 430.0, 468.0]),
        ("CARD_006", "BA", "Boeing Co.", "Industrials", "Aerospace & Defense", "Large-Cap ($10B-$200B)", 79, "Household Consensus",
         None, "N/M (Negative Earnings)", 4.85, -1.8, -14.2, -3.5, {"1Y": 54.0, "3Y": 15.2}, {"1Y": 22.1, "3Y": 56.0},
         "A duopoly commercial aircraft and defense prime contractor working through manufacturing quality resets and a multi-year delivery backlog.",
         "Turnaround Battleground", "Decade-long commercial backlog and global duopoly structure offer substantial cash flow recovery.", "Heavy debt load, regulatory production caps, and execution missteps threaten turnaround timelines.",
         [211.0, 200.0, 182.0, 171.0, 209.0]),
        ("CARD_007", "AMT", "American Tower Corp.", "Real Estate", "Telecom Tower REITs", "Large-Cap ($10B-$200B)", 34, "Under-the-Radar",
         26.5, "2.40x", 3.12, 4.9, 21.4, 34.0, {"1Y": -22.5, "3Y": -18.4}, {"1Y": -6.8, "3Y": 11.2},
         "A communications infrastructure landlord leasing multi-tenant wireless tower space to major telecom carriers under long-term escalators.",
         "Rate-Sensitive Contrarian", "Essential 5G data infrastructure with predictable lease escalators trading at multi-year valuation lows.", "Elevated leverage exposes refinancing costs to higher-for-longer interest rates.",
         [194.0, 206.0, 194.0, 183.0, 221.0]),
        ("CARD_008", "UNP", "Union Pacific Corp.", "Industrials", "Rail Transportation", "Large-Cap ($10B-$200B)", 44, "Mainstream Institutional",
         19.2, "1.95x", 2.45, 4.4, 48.1, 39.2, {"1Y": -4.2, "3Y": 28.5}, {"1Y": 22.1, "3Y": 56.0},
         "A Class I freight railroad controlling an irreplaceable western transcontinental track network serving agriculture, energy, and intermodal cargo.",
         "Operational Reset", "Irreplaceable physical right-of-way and precision scheduled railroading drive industry-leading margins.", "Wage inflation, freight volume cyclicality, and regulatory scrutiny limit near-term upside.",
         [204.0, 241.0, 226.0, 238.0, 231.0]),
        ("CARD_009", "DIS", "Walt Disney Co.", "Communication Services", "Movies & Entertainment", "Large-Cap ($10B-$200B)", 88, "Household Consensus",
         24.8, "2.65x", 0.46, 2.9, 4.8, 11.5, {"1Y": -5.5, "3Y": -20.1}, {"1Y": 19.4, "3Y": 18.2},
         "A legacy media and theme-park franchise pivoting from linear cable networks toward direct-to-consumer streaming profitability.",
         "Skeptical / Transition", "Irreplaceable intellectual property and high-margin theme parks anchor brand monetization.", "Structural decline in traditional TV bundles and intense streaming competition squeeze returns.",
         [89.0, 93.0, 99.0, 108.0, 122.0]),
        ("CARD_010", "NFLX", "Netflix Inc.", "Communication Services", "Movies & Entertainment", "Mega-Cap ($200B+)", 91, "Household Consensus",
         41.5, "1.75x", 0.68, 2.4, 22.6, 20.4, {"1Y": 148.0, "3Y": 2.4}, {"1Y": 19.4, "3Y": 18.2},
         "A global subscription video streaming leader scaling an ad-supported tier and paid-sharing monetization to expand operating margins.",
         "Momentum Rebound", "Global content scale and disciplined spending are converting subscriber growth into surging free cash flow.", "Rich multiple after a sharp rebound leaves the stock vulnerable if subscriber additions normalize.",
         [440.0, 492.0, 675.0, 848.0, 1280.0]),
    ]

    cards = []
    price_map = {}
    dates_idx = pd.to_datetime(ROUND_DATES)
    for spec in demo_specs:
        (cid, tkr, name, sec, sub, cap, pop, pop_tier, pe, peg, de, fcf, roe, opm,
         stk_g, sec_g, story, sent, bull, bear, prices) = spec
        cards.append({
            "hidden_metadata": {
                "card_id": cid, "ticker": tkr, "company_name": name,
                "sector_etf": "SPY", "as_of_date": ROUND_DATES[0],
                "difficulty_tier": "easy", "deck_batch_id": "builtin_demo",
            },
            "card_profile": {
                "sector": sec, "sub_industry": sub, "market_cap_tier": cap,
                "popularity_score": pop, "popularity_tier": pop_tier,
            },
            "pit_fundamentals": {
                "pe_ratio": pe, "peg_display": peg, "de_ratio": de,
                "fcf_yield_pct": fcf, "roe_pct": roe, "operating_margin_pct": opm,
            },
            "trailing_growth_pct": {"stock": stk_g, "latest_sector": sec_g},
            "ai_narrative": {
                "anonymized_backstory": story, "market_sentiment_tag": sent,
                "bull_case": bull, "bear_case": bear,
            },
        })
        price_map[tkr] = pd.Series(prices, index=dates_idx)

    # SPY benchmark over the same 5 dates
    spy_series = pd.Series([443.0, 476.0, 544.0, 592.0, 618.0], index=dates_idx)
    return {"deck_id": "builtin_demo_easy_10", "cards": cards}, price_map, spy_series


def try_load_local_project_data():
    """Attempts to load Notebook 01 prices and Notebook 02 decks if present locally."""
    #root = Path.cwd()
    root = Path(__file__).resolve().parent.parent
    if not (root / "data").exists() and (root.parent / "data").exists():
        root = root.parent
    prices_path = root / "data" / "processed" / "prices_daily.parquet"
    bench_path = root / "data" / "processed" / "benchmarks_daily.parquet"
    decks_dir = root / "data" / "decks"
    if not (prices_path.exists() and decks_dir.exists()):
        return None

    valid_decks = []
    for p in sorted(decks_dir.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("total_cards", 0) >= 6:
            valid_decks.append((p, d))
    if not valid_decks:
        return None

    latest_path, deck = sorted(valid_decks, key=lambda x: x[1].get("created_at", ""))[-1]
    prices_df = pd.read_parquet(prices_path)
    prices_df["date"] = pd.to_datetime(prices_df["date"])
    price_map = {t: g.set_index("date")["adj_close"].sort_index() for t, g in prices_df.groupby("ticker")}

    # Keep only cards whose tickers exist in local prices
    deck["cards"] = [c for c in deck["cards"] if c["hidden_metadata"]["ticker"] in price_map]
    if len(deck["cards"]) < 6:
        return None

    spy_series = None
    if bench_path.exists():
        bdf = pd.read_parquet(bench_path)
        bdf["date"] = pd.to_datetime(bdf["date"])
        if "SPY" in bdf["ticker"].values:
            spy_series = bdf[bdf["ticker"] == "SPY"].set_index("date")["adj_close"].sort_index()
    if spy_series is None:
        spy_series = pd.Series([443.0, 476.0, 544.0, 592.0, 618.0], index=pd.to_datetime(ROUND_DATES))
    return deck, price_map, spy_series, latest_path.name


# ==============================================================================
# MONTE CARLO LUCK TEST & BEHAVIORAL DIAGNOSTICS (PHASES 5 & 6)
# ==============================================================================
def run_monte_carlo_luck_test(tickers: List[str], price_map: dict, start_dt: str, end_dt: str, n_sims: int = 1000, k_picks: int = 4) -> np.ndarray:
    rng = np.random.default_rng(42)
    rets = []
    for t in tickers:
        s = price_map[t]
        p0 = float(s[s.index <= pd.to_datetime(start_dt)].iloc[-1])
        p1 = float(s[s.index <= pd.to_datetime(end_dt)].iloc[-1])
        rets.append((p1 / p0 - 1.0) * 100.0)
    rets = np.array(rets)
    k = min(k_picks, len(rets))
    sim_returns = np.empty(n_sims)
    for i in range(n_sims):
        idx = rng.choice(len(rets), size=k, replace=False)
        w = rng.dirichlet(np.ones(k))
        sim_returns[i] = float(np.dot(w, rets[idx]))
    return sim_returns


def diagnose_behavior(active: PortfolioLedger, shadow: PortfolioLedger, card_lookup: dict, end_date: str) -> List[dict]:
    flags = []
    act_ret = (active.total_equity(end_date) / active.config.initial_cash - 1.0) * 100.0
    shd_ret = (shadow.total_equity(end_date) / shadow.config.initial_cash - 1.0) * 100.0
    turnover_pct = active.total_turnover_usd / active.config.initial_cash * 100.0
    drag_usd = active.total_commission_paid + active.total_vat_paid + active.total_slippage_cost + active.total_tax_paid

    if act_ret < shd_ret and len(active.trade_log) > len(shadow.trade_log):
        flags.append({
            "Tag": "OVERTRADING_DRAG",
            "Severity": "High",
            "Insight": f"Your active trades trailed your own 'Do Nothing' Round 1 picks by {shd_ret - act_ret:.2f}% (Total Drag: ${drag_usd:,.2f}, Turnover: {turnover_pct:.0f}%).",
        })
    elif act_ret > shd_ret + 1.0:
        flags.append({
            "Tag": "VALUE_ADDED_REBALANCING",
            "Severity": "Positive",
            "Insight": f"Your mid-game adjustments beat your own 'Do Nothing' shadow by +{act_ret - shd_ret:.2f}% net of all fees and taxes.",
        })

    # Crowd / Popularity Bias check
    bought_tickers = [t["ticker"] for t in active.trade_log if t["side"] == "BUY"]
    if bought_tickers:
        avg_pop = np.mean([card_lookup[t]["popularity_score"] for t in bought_tickers if t in card_lookup])
        if avg_pop >= 78:
            flags.append({
                "Tag": "CROWDED_CONSENSUS_BIAS",
                "Severity": "Medium",
                "Insight": f"Average Popularity Score of your buys was {avg_pop:.0f}/100. You strongly favored Household Consensus mega-caps over Under-the-Radar names.",
            })
        elif avg_pop <= 55:
            flags.append({
                "Tag": "CONTRARIAN_HUNTER",
                "Severity": "Positive",
                "Insight": f"Average Popularity Score of your buys was {avg_pop:.0f}/100 — disciplined willingness to look away from crowded favorites.",
            })

    if not flags:
        flags.append({
            "Tag": "BALANCED_DISCIPLINE",
            "Severity": "Positive",
            "Insight": "Controlled turnover and balanced exposure across market visibility tiers.",
        })
    return flags


# ==============================================================================
# SESSION STATE INITIALIZATION
# ==============================================================================
local_bundle = try_load_local_project_data()

with st.sidebar:
    st.title("⏳ Blind Time-Machine")
    st.caption("Stock Picker Testing Simulator (v3.0)")

    source_options = ["Built-in Demo Deck (10 Cards)"]
    if local_bundle is not None:
        source_options.insert(0, f"Local Project Deck ({local_bundle[3]})")

    chosen_source = st.selectbox("Deck Source", source_options)
    chosen_preset = st.selectbox("Friction & Tax Regime", list(FRICTION_PRESETS.keys()))
    initial_cash = st.number_input("Starting Capital ($)", min_value=10_000, max_value=1_000_000, value=100_000, step=10_000)

    if st.button("Start / Reset New Game", type="primary", use_container_width=True):
        if chosen_source.startswith("Local") and local_bundle is not None:
            deck_obj, p_map, spy_s, _ = local_bundle
        else:
            deck_obj, p_map, spy_s = build_builtin_demo_data()

        cfg = FRICTION_PRESETS[chosen_preset].model_copy(update={"initial_cash": float(initial_cash)})
        st.session_state["deck"] = deck_obj
        st.session_state["price_map"] = p_map
        st.session_state["spy_series"] = spy_s
        st.session_state["config"] = cfg
        st.session_state["round_idx"] = 0
        st.session_state["active_ledger"] = PortfolioLedger(p_map, cfg, name="Active Player")
        st.session_state["shadow_ledger"] = PortfolioLedger(p_map, cfg, name="Do Nothing Shadow")
        st.session_state["game_started"] = True
        st.session_state["game_finished"] = False
        st.rerun()

if "game_started" not in st.session_state:
    st.title("⏳ Stock Picker Testing: The Blind Time-Machine")
    st.markdown("""
    ### Can You Beat Passive Indexing — Without Knowing Which Companies You're Buying?
    * **Zero Hindsight:** Every ticker, company name, CEO, and flagship brand is masked.
    * **Real-World Friction:** Every trade pays brokerage commissions, **7% platform VAT**, bid-ask slippage, and **FIFO Short-Term / Long-Term capital gains taxes**.
    * **The Ultimate Test:** Your active decisions are graded against your own **"Do Nothing" Shadow Portfolio**, the **S&P 500 (`SPY`)**, and a **1,000-portfolio Monte Carlo Luck Test**.

    👈 Select your **Deck Source** and **Friction Regime** in the sidebar, then click **Start / Reset New Game** to begin!
    """)
    st.stop()

# ==============================================================================
# ACTIVE GAMEPLAY ENGINE
# ==============================================================================
deck = st.session_state["deck"]
price_map = st.session_state["price_map"]
spy_series = st.session_state["spy_series"]
active_ledger: PortfolioLedger = st.session_state["active_ledger"]
shadow_ledger: PortfolioLedger = st.session_state["shadow_ledger"]
round_idx: int = st.session_state["round_idx"]
cards = deck["cards"][:10]  # Keep UI crisp with up to 10 blind dossiers

card_lookup = {
    c["hidden_metadata"]["ticker"]: {
        "card_id": c["hidden_metadata"]["card_id"],
        "company_name": c["hidden_metadata"]["company_name"],
        "sector": c["card_profile"]["sector"],
        "popularity_score": c["card_profile"]["popularity_score"],
    }
    for c in cards
}
id_to_ticker = {c["hidden_metadata"]["card_id"]: c["hidden_metadata"]["ticker"] for c in cards}

# ==============================================================================
# PHASE C: THE BIG REVEAL & POST-MORTEM (FINAL SCREEN)
# ==============================================================================
if st.session_state.get("game_finished", False):
    end_date = ROUND_DATES[-1]
    start_date = ROUND_DATES[0]
    st.title("🏆 The Big Reveal & Behavioral Post-Mortem")
    st.success(f"Simulation Complete: {start_date} → {end_date} | Identities Unmasked!")

    act_eq = active_ledger.total_equity(end_date)
    shd_eq = shadow_ledger.total_equity(end_date)
    init_c = active_ledger.config.initial_cash
    act_ret = (act_eq / init_c - 1.0) * 100.0
    shd_ret = (shd_eq / init_c - 1.0) * 100.0
    spy_p0 = float(spy_series[spy_series.index <= pd.to_datetime(start_date)].iloc[-1])
    spy_p1 = float(spy_series[spy_series.index <= pd.to_datetime(end_date)].iloc[-1])
    spy_ret = (spy_p1 / spy_p0 - 1.0) * 100.0

    # Monte Carlo Luck Test
    all_tickers = [c["hidden_metadata"]["ticker"] for c in cards]
    mc_rets = run_monte_carlo_luck_test(all_tickers, price_map, start_date, end_date, n_sims=1000, k_picks=4)
    pct_rank = float((mc_rets < act_ret).mean() * 100.0)
    top5_cut = float(np.percentile(mc_rets, 95))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Active Net Return", f"{act_ret:+.2f}%", f"${act_eq:,.0f} ending")
    m2.metric("'Do Nothing' Shadow", f"{shd_ret:+.2f}%", f"Delta: {act_ret - shd_ret:+.2f}%")
    m3.metric("S&P 500 (SPY)", f"{spy_ret:+.2f}%", f"Alpha: {act_ret - spy_ret:+.2f}%")
    m4.metric("Monte Carlo Skill Rank", f"{pct_rank:.1f}th %ile", "SKILL (>95th)" if pct_rank >= 95 else f"Top 5% bar: {top5_cut:+.1f}%")

    tab1, tab2, tab3 = st.tabs(["📊 Equity & Luck Test", "🎭 Identity Reveal & Holdings", "🧠 Behavioral Coach & Friction"])

    with tab1:
        col_l, col_r = st.columns(2)
        with col_l:
            eq_df = pd.DataFrame({
                "Date": [x["date"] for x in active_ledger.equity_history],
                "Active Player ($)": [x["total_equity_usd"] for x in active_ledger.equity_history],
                "Do Nothing Shadow ($)": [x["total_equity_usd"] for x in shadow_ledger.equity_history],
            })
            fig_eq = px.line(eq_df, x="Date", y=["Active Player ($)", "Do Nothing Shadow ($)"], markers=True, title="Portfolio Equity Curve (Net of Fees & Tax)")
            st.plotly_chart(fig_eq, use_container_width=True)

        with col_r:
            fig_mc = go.Figure()
            fig_mc.add_trace(go.Histogram(x=mc_rets, nbinsx=35, name="1,000 Random Blind Portfolios", marker_color="#94a3b8"))
            fig_mc.add_vline(x=top5_cut, line_dash="dash", line_color="#f59e0b", annotation_text=f"Top 5% ({top5_cut:+.1f}%)")
            fig_mc.add_vline(x=act_ret, line_width=3, line_color="#10b981", annotation_text=f"You ({act_ret:+.1f}%)")
            fig_mc.update_layout(title="Monte Carlo Luck Test (1,000 Random Portfolios)", xaxis_title="2-Year Return (%)", yaxis_title="Count")
            st.plotly_chart(fig_mc, use_container_width=True)

    with tab2:
        st.subheader("Unmasked Deck Identities & 2-Year Outcomes")
        reveal_rows = []
        for c in cards:
            tkr = c["hidden_metadata"]["ticker"]
            p0 = active_ledger.get_price(tkr, start_date)
            p1 = active_ledger.get_price(tkr, end_date)
            reveal_rows.append({
                "Card ID": c["hidden_metadata"]["card_id"],
                "Ticker": tkr,
                "Company": c["hidden_metadata"]["company_name"],
                "Sector": c["card_profile"]["sector"],
                "Popularity": c["card_profile"]["popularity_score"],
                "2Y Stock Return (%)": round((p1 / p0 - 1.0) * 100.0, 2),
            })
        st.dataframe(pd.DataFrame(reveal_rows).sort_values("2Y Stock Return (%)", ascending=False), use_container_width=True, hide_index=True)

        st.subheader("Your Final Holdings (Unmasked)")
        st.dataframe(active_ledger.get_holdings_df(end_date, card_lookup, reveal=True), use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("Behavioral Diagnostics")
        for f in diagnose_behavior(active_ledger, shadow_ledger, card_lookup, end_date):
            if f["Severity"] == "Positive":
                st.success(f"**{f['Tag']}** — {f['Insight']}")
            elif f["Severity"] == "High":
                st.error(f"**{f['Tag']}** — {f['Insight']}")
            else:
                st.warning(f"**{f['Tag']}** — {f['Insight']}")

        st.subheader("Friction & Tax Drag Breakdown")
        drag_df = pd.DataFrame([
            {
                "Strategy": "Active Player",
                "Trades": len(active_ledger.trade_log),
                "Turnover (%)": round(active_ledger.total_turnover_usd / init_c * 100.0, 1),
                "Commissions ($)": round(active_ledger.total_commission_paid, 2),
                "Platform VAT ($)": round(active_ledger.total_vat_paid, 2),
                "Slippage ($)": round(active_ledger.total_slippage_cost, 2),
                "Realized Tax ($)": round(active_ledger.total_tax_paid, 2),
                "Total Drag ($)": round(active_ledger.total_commission_paid + active_ledger.total_vat_paid + active_ledger.total_slippage_cost + active_ledger.total_tax_paid, 2),
            },
            {
                "Strategy": "Do Nothing Shadow",
                "Trades": len(shadow_ledger.trade_log),
                "Turnover (%)": round(shadow_ledger.total_turnover_usd / init_c * 100.0, 1),
                "Commissions ($)": round(shadow_ledger.total_commission_paid, 2),
                "Platform VAT ($)": round(shadow_ledger.total_vat_paid, 2),
                "Slippage ($)": round(shadow_ledger.total_slippage_cost, 2),
                "Realized Tax ($)": round(shadow_ledger.total_tax_paid, 2),
                "Total Drag ($)": round(shadow_ledger.total_commission_paid + shadow_ledger.total_vat_paid + shadow_ledger.total_slippage_cost + shadow_ledger.total_tax_paid, 2),
            },
        ])
        st.dataframe(drag_df, use_container_width=True, hide_index=True)

        if active_ledger.trade_log:
            with st.expander("View Full Executed Trade Ledger"):
                st.dataframe(pd.DataFrame(active_ledger.trade_log), use_container_width=True, hide_index=True)

    st.stop()

# ==============================================================================
# PHASES A & B: BLIND MULTI-ROUND GAMEPLAY
# ==============================================================================
curr_date = ROUND_DATES[round_idx]
st.title(f"⏳ Round {round_idx + 1} of {len(ROUND_DATES) - 1} — Blind Decision Date: {curr_date}")
st.progress((round_idx) / (len(ROUND_DATES) - 1))

if round_idx > 0:
    eq = active_ledger.total_equity(curr_date)
    ret = (eq / active_ledger.config.initial_cash - 1.0) * 100.0
    drag = active_ledger.total_commission_paid + active_ledger.total_vat_paid + active_ledger.total_slippage_cost + active_ledger.total_tax_paid
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current Blind Equity", f"${eq:,.2f}", f"{ret:+.2f}%")
    c2.metric("Available Cash", f"${active_ledger.cash:,.2f}")
    c3.metric("Cumulative Fees + VAT + Tax", f"${drag:,.2f}")
    c4.metric("Trades Executed", len(active_ledger.trade_log))

    st.subheader("Current Blind Portfolio (Chartless — Identities Masked)")
    st.dataframe(active_ledger.get_holdings_df(curr_date, card_lookup, reveal=False), use_container_width=True, hide_index=True)

st.subheader("Blind Company Dossiers & Target Allocation")
st.caption("Review the Point-in-Time fundamentals and Bull vs. Bear debate below, then set your target portfolio weights (total ≤ 100%; remainder stays in Cash).")

# Default weights: current weights if round > 0, else 0
curr_eq = active_ledger.total_equity(curr_date)
target_weights_pct = {}

for i in range(0, len(cards), 2):
    cols = st.columns(2)
    for col, c in zip(cols, cards[i : i + 2]):
        cid = c["hidden_metadata"]["card_id"]
        tkr = c["hidden_metadata"]["ticker"]
        prof = c["card_profile"]
        fund = c["pit_fundamentals"]
        narr = c["ai_narrative"]
        tr = c["trailing_growth_pct"]

        curr_w = 0
        if round_idx > 0 and curr_eq > 0:
            curr_val = active_ledger.get_position_shares(tkr) * active_ledger.get_price(tkr, curr_date)
            curr_w = int(round(curr_val / curr_eq * 100.0))

        with col:
            with st.container(border=True):
                st.markdown(f"#### 🃏 {cid} — {prof['sector']}")
                st.caption(f"{prof['sub_industry']} | {prof['market_cap_tier']} | Popularity: **{prof['popularity_score']}/100** ({prof['popularity_tier']})")
                pe_str = f"{fund.get('pe_ratio')}x" if fund.get("pe_ratio") is not None else "N/M"
                st.markdown(
                    f"**P/E:** `{pe_str}` | **PEG:** `{fund.get('peg_display', 'N/A')}` | "
                    f"**D/E:** `{fund.get('de_ratio')}` | **FCF Yield:** `{fund.get('fcf_yield_pct')}%` | **ROE:** `{fund.get('roe_pct')}%`"
                )
                st.markdown(
                    f"**Trailing 1Y:** Stock `{tr['stock'].get('1Y')}%` vs. Sector `{tr['latest_sector'].get('1Y')}%` | "
                    f"**3Y:** Stock `{tr['stock'].get('3Y')}%` vs. Sector `{tr['latest_sector'].get('3Y')}%`"
                )
                with st.expander("Read Anonymized Backstory & Bull / Bear Debate"):
                    st.write(narr["anonymized_backstory"])
                    st.markdown(f"**Sentiment:** `{narr['market_sentiment_tag']}`")
                    st.markdown(f"- **Bull Case:** {narr['bull_case']}")
                    st.markdown(f"- **Bear Case:** {narr['bear_case']}")

                target_weights_pct[tkr] = st.slider(
                    f"Target Weight for {cid} (%)",
                    min_value=0, max_value=100, value=min(100, curr_w), step=5,
                    key=f"w_{round_idx}_{cid}",
                )

total_alloc = sum(target_weights_pct.values())
cash_alloc = 100 - total_alloc
st.divider()
b1, b2, b3 = st.columns([2, 1, 1])
with b1:
    if total_alloc > 100:
        st.error(f"Total allocation is **{total_alloc}%** (must be ≤ 100%). Reduce weights by {total_alloc - 100}%.")
    else:
        st.info(f"Total Equity Allocation: **{total_alloc}%** | Cash Reserve: **{cash_alloc}%**")

with b2:
    hold_disabled = (round_idx == 0)
    if st.button("Hold ('Do Nothing') & Jump ⏭️", disabled=hold_disabled, use_container_width=True):
        active_ledger.mark_to_market(curr_date)
        shadow_ledger.mark_to_market(curr_date)
        if round_idx + 1 >= len(ROUND_DATES) - 1:
            active_ledger.mark_to_market(ROUND_DATES[-1])
            shadow_ledger.mark_to_market(ROUND_DATES[-1])
            st.session_state["game_finished"] = True
        else:
            st.session_state["round_idx"] += 1
        st.rerun()

with b3:
    submit_disabled = (total_alloc > 100) or (round_idx == 0 and total_alloc == 0)
    btn_label = "Lock Round 1 Portfolio 🚀" if round_idx == 0 else "Rebalance & Jump ⏭️"
    if st.button(btn_label, type="primary", disabled=submit_disabled, use_container_width=True):
        w_dict = {t: w / 100.0 for t, w in target_weights_pct.items() if w > 0}
        active_ledger.rebalance_to_weights(w_dict, curr_date)
        if round_idx == 0:
            shadow_ledger.rebalance_to_weights(w_dict, curr_date)
        else:
            shadow_ledger.mark_to_market(curr_date)

        if round_idx + 1 >= len(ROUND_DATES) - 1:
            active_ledger.mark_to_market(ROUND_DATES[-1])
            shadow_ledger.mark_to_market(ROUND_DATES[-1])
            st.session_state["game_finished"] = True
        else:
            st.session_state["round_idx"] += 1
        st.rerun()
