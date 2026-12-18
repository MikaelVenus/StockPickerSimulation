import io
import json
import os
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel, Field


# ==============================================================================
# PAGE CONFIG & RETRO 16-BIT ARCADE STYLING (MATCHES app-v6.py / app-v7.py)
# ==============================================================================
st.set_page_config(
    page_title="DECK FACTORY v4 // BLIND TIME-MACHINE",
    page_icon="🃏",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Press+Start+2P&family=VT323&display=swap');

    .stApp {
        background-color: #0b0e1a;
        background-image:
            linear-gradient(rgba(0, 245, 212, 0.03) 1px, transparent 1px),
            linear-gradient(90deg, rgba(0, 245, 212, 0.03) 1px, transparent 1px);
        background-size: 24px 24px;
        color: #e6f1ff;
        font-family: 'VT323', monospace;
        font-size: 1.15rem;
    }

    section[data-testid="stSidebar"] {
        background-color: #111629;
        border-right: 4px solid #2b3560;
    }

    h1, h2, h3, .pixel-font {
        font-family: 'Press Start 2P', monospace !important;
        letter-spacing: 0.4px;
        text-shadow: 3px 3px 0px #000000;
    }
    h1 { color: #ffd166 !important; font-size: 1.35rem !important; line-height: 1.5 !important; }
    h2 { color: #00f5d4 !important; font-size: 0.98rem !important; line-height: 1.5 !important; }
    h3 { color: #ff6b9d !important; font-size: 0.82rem !important; line-height: 1.5 !important; }

    .hud-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 12px;
        margin-bottom: 16px;
    }
    .hud-tile {
        background: #141a33;
        border: 3px solid #2b3560;
        box-shadow: 5px 5px 0px #000000;
        padding: 12px 14px;
    }
    .hud-cyan  { border-color: #00f5d4; }
    .hud-gold  { border-color: #ffd166; }
    .hud-green { border-color: #06d6a0; }
    .hud-pink  { border-color: #ff6b9d; }
    .hud-label {
        font-family: 'Press Start 2P', monospace;
        font-size: 0.52rem;
        color: #94a3b8;
        margin-bottom: 6px;
    }
    .hud-val {
        font-family: 'Press Start 2P', monospace;
        font-size: 0.88rem;
        color: #ffffff;
        text-shadow: 2px 2px 0px #000;
    }

    .cost-box {
        background: #10192e;
        border: 3px solid #06d6a0;
        box-shadow: 4px 4px 0px #000000;
        padding: 12px 14px;
        margin: 10px 0 14px 0;
    }

    .dossier-card {
        background: #151b33;
        border: 3px solid #ffd166;
        box-shadow: 5px 5px 0px #000000;
        padding: 14px 16px;
        margin: 10px 0;
    }
    .px-badge {
        display: inline-block;
        font-family: 'Press Start 2P', monospace;
        font-size: 0.48rem;
        padding: 3px 6px;
        border: 2px solid #000;
        margin-right: 4px;
    }
    .badge-pass { background: #06d6a0; color: #111; }
    .badge-fail { background: #ef476f; color: #fff; }
    .badge-gold { background: #ffd166; color: #111; }
    .badge-cyan { background: #00bbf9; color: #111; }

    .stButton > button {
        font-family: 'Press Start 2P', monospace !important;
        font-size: 0.64rem !important;
        border: 3px solid #000000 !important;
        border-radius: 0px !important;
        box-shadow: 4px 4px 0px #000000 !important;
        padding: 10px 14px !important;
    }
    .stButton > button:hover {
        transform: translate(-2px, -2px);
        box-shadow: 6px 6px 0px #000000 !important;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# GEMINI MODEL CATALOG (NEW MODELS + PRICING PER 1M TOKENS)
# ==============================================================================
GEMINI_MODEL_CATALOG = {
    "gemini-3.1-flash-lite": {
        "label": "Gemini 3.1 Flash-Lite ($0.25 / $1.50 — Cheapest)",
        "in_per_1m": 0.25,
        "out_per_1m": 1.50,
        "supports_thinking_level": False,
    },
    "gemini-3.5-flash-lite": {
        "label": "Gemini 3.5 Flash-Lite ($0.30 / $2.50 — Fast Lite)",
        "in_per_1m": 0.30,
        "out_per_1m": 2.50,
        "supports_thinking_level": False,
    },
    "gemini-3.8-flash": {
        "label": "Gemini 3.8 Flash ($0.75 / $3.75 — Balanced)",
        "in_per_1m": 0.75,
        "out_per_1m": 3.75,
        "supports_thinking_level": False,
    },
    "gemini-4-hydrogen": {
        "label": "Gemini 4 Hydrogen ($1.50 / $7.50 — Optimized Low-Think)",
        "in_per_1m": 1.50,
        "out_per_1m": 7.50,
        "supports_thinking_level": True,
    },
    "gemini-2.5-flash": {
        "label": "Gemini 2.5 Flash (Legacy)",
        "in_per_1m": 0.30,
        "out_per_1m": 2.50,
        "supports_thinking_level": False,
    },
    "gemini-2.5-pro": {
        "label": "Gemini 2.5 Pro (Legacy)",
        "in_per_1m": 1.25,
        "out_per_1m": 10.00,
        "supports_thinking_level": False,
    },
}


# ==============================================================================
# PATHS & NOTEBOOK 01 DATA LOADER
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")
DATA_DIR = PROJECT_ROOT / "data"
DATA_PROCESSED = DATA_DIR / "processed"
DECKS_DIR = DATA_DIR / "decks"
MANUAL_SHEETS_DIR = DATA_DIR / "manual_sheets"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
PLAYED_HISTORY_PATH = DATA_DIR / "played_history.json"

for _folder in [DECKS_DIR, MANUAL_SHEETS_DIR, PROMPTS_DIR]:
    _folder.mkdir(parents=True, exist_ok=True)


@st.cache_data(show_spinner="Loading Notebook 01 PIT Data Store...")
def load_notebook01_store(processed_dir: str):
    p_dir = Path(processed_dir)
    required = ["universe.parquet", "prices_daily.parquet", "benchmarks_daily.parquet", "pit_fundamentals.parquet"]
    missing = [f for f in required if not (p_dir / f).exists()]
    if missing:
        return None, missing

    universe_df = pd.read_parquet(p_dir / "universe.parquet")
    prices_daily = pd.read_parquet(p_dir / "prices_daily.parquet")
    benchmarks_daily = pd.read_parquet(p_dir / "benchmarks_daily.parquet")
    pit_fundamentals = pd.read_parquet(p_dir / "pit_fundamentals.parquet")

    prices_daily["date"] = pd.to_datetime(prices_daily["date"])
    benchmarks_daily["date"] = pd.to_datetime(benchmarks_daily["date"])
    pit_fundamentals["filing_date"] = pd.to_datetime(pit_fundamentals["filing_date"])

    stock_price_map = {
        t: grp.set_index("date")["adj_close"].sort_index()
        for t, grp in prices_daily.groupby("ticker")
    }
    bench_price_map = {
        t: grp.set_index("date")["adj_close"].sort_index()
        for t, grp in benchmarks_daily.groupby("ticker")
    }

    return {
        "universe_df": universe_df,
        "prices_daily": prices_daily,
        "benchmarks_daily": benchmarks_daily,
        "pit_fundamentals": pit_fundamentals,
        "stock_price_map": stock_price_map,
        "bench_price_map": bench_price_map,
    }, []


# ==============================================================================
# STEP 1: FRESHNESS ENGINE & STRICT PYDANTIC SCHEMAS (EXACT COMPATIBILITY)
# ==============================================================================
def load_played_history(path: Path = PLAYED_HISTORY_PATH) -> dict:
    if not path.exists():
        default_hist = {"played_cases": [], "weakness_tags": []}
        path.write_text(json.dumps(default_hist, indent=2), encoding="utf-8")
        return default_hist
    return json.loads(path.read_text(encoding="utf-8"))


def get_excluded_pairs(history: dict) -> set:
    return {(item["ticker"], item["as_of_date"]) for item in history.get("played_cases", [])}


class HiddenMetadata(BaseModel):
    card_id: str
    ticker: str
    company_name: str
    sector_etf: str
    as_of_date: str
    difficulty_tier: Literal["easy", "expert", "super_expert"]
    deck_batch_id: str


class CardProfile(BaseModel):
    sector: str
    sub_industry: str
    market_cap_tier: str
    popularity_score: int = Field(..., ge=1, le=100)
    popularity_tier: str


class PitFundamentals(BaseModel):
    filing_date: str
    pe_ratio: Optional[float] = None
    forward_pe: Optional[float] = None
    peg_ratio: Optional[float] = None
    peg_display: str = "N/A"
    de_ratio: Optional[float] = None
    fcf_yield_pct: Optional[float] = None
    roe_pct: Optional[float] = None
    roic_pct: Optional[float] = None
    gross_margin_pct: Optional[float] = None
    operating_margin_pct: Optional[float] = None
    rev_growth_3y_pct: Optional[float] = None
    eps_growth_3y_pct: Optional[float] = None
    dividend_yield_pct: Optional[float] = 0.0


class TrailingGrowthBlock(BaseModel):
    stock: Dict[str, Optional[float]]
    latest_sector: Dict[str, Optional[float]]
    stock_vs_sector_spread: Dict[str, Optional[float]]
    spy_benchmark: Dict[str, Optional[float]]
    qqq_benchmark: Dict[str, Optional[float]]


class AiNarrative(BaseModel):
    anonymized_backstory: str = Field(..., min_length=20)
    market_sentiment_tag: str
    bull_case: str = Field(..., min_length=15)
    bear_case: str = Field(..., min_length=15)
    round_shift_summary: Optional[str] = None


class PlayableCard(BaseModel):
    hidden_metadata: HiddenMetadata
    card_profile: CardProfile
    pit_fundamentals: PitFundamentals
    trailing_growth_pct: TrailingGrowthBlock
    ai_narrative: AiNarrative
    leakage_audit_passed: bool = False


class PlayableDeck(BaseModel):
    deck_id: str
    created_at: str
    source_path: Literal["path_a_hydrogen_api", "path_a_offline_mock", "path_b_manual_sheets"]
    difficulty_tier: Literal["easy", "expert", "super_expert"]
    total_cards: int
    cards: List[PlayableCard]


class RedTeamOutput(BaseModel):
    anonymized_backstory: str
    market_sentiment_tag: str
    bull_case: str
    bear_case: str
    calibrated_popularity_score: int = Field(..., ge=1, le=100)
    red_team_approved: bool


# Compact batched output schema (1 API call for N cards instead of 3N calls)
class BatchedCardNarrative(BaseModel):
    ticker: str
    anonymized_backstory: str = Field(description="2 sentences max (~40 words). Zero company/ticker/CEO/brand leaks.")
    market_sentiment_tag: str = Field(description="2-4 words.")
    bull_case: str = Field(description="1-2 concise sentences (~30 words).")
    bear_case: str = Field(description="1-2 concise sentences (~30 words).")
    calibrated_popularity_score: int = Field(..., ge=1, le=100)
    # Optional Gemini-generated PIT fundamentals (used when fundamentals_source != parquet_only)
    sector: Optional[str] = Field(default=None, description="Canonical GICS sector.")
    market_cap_tier: Optional[str] = Field(default=None, description="e.g. Mega-Cap ($200B+), Large-Cap ($10B-$200B), Mid-Cap ($2B-$10B).")
    pe_ratio: Optional[float] = Field(default=None, description="Trailing P/E ratio as of target date; null if negative earnings.")
    forward_pe: Optional[float] = Field(default=None, description="Forward P/E ratio as of target date.")
    peg_display: Optional[str] = Field(default=None, description="Formatted PEG e.g. '1.85x' or 'N/M'.")
    de_ratio: Optional[float] = Field(default=None, description="Debt-to-Equity ratio (decimal, e.g. 0.65); null if negative equity.")
    fcf_yield_pct: Optional[float] = Field(default=None, description="Free cash flow yield % (e.g. 4.2).")
    roe_pct: Optional[float] = Field(default=None, description="Return on equity % (e.g. 24.5).")
    roic_pct: Optional[float] = Field(default=None, description="Return on invested capital % (e.g. 16.0).")
    gross_margin_pct: Optional[float] = Field(default=None, description="Gross margin % (e.g. 42.5).")
    operating_margin_pct: Optional[float] = Field(default=None, description="Operating margin % (e.g. 22.1).")
    rev_growth_3y_pct: Optional[float] = Field(default=None, description="3Y annualized revenue growth % (e.g. 11.4).")
    eps_growth_3y_pct: Optional[float] = Field(default=None, description="3Y annualized EPS growth % (e.g. 14.2).")
    dividend_yield_pct: Optional[float] = Field(default=None, description="Dividend yield % (e.g. 1.8 or 0.0).")


class BatchedDeckResponse(BaseModel):
    cards: List[BatchedCardNarrative]


# ==============================================================================
# STEP 2: LOCAL PRICE AUTHORITY & DIFFICULTY SAMPLER
# ==============================================================================
LOOKBACK_WINDOWS = {"5Y": 1825, "3Y": 1095, "1Y": 365, "6M": 182, "3M": 91}

DIFFICULTY_CONFIG = {
    "easy": {"total_cards": 20, "standard_sheets": 1, "high_accuracy_sheets": 2, "desc": "S&P 500 Core (20 cards)"},
    "expert": {"total_cards": 50, "standard_sheets": 2, "high_accuracy_sheets": 5, "desc": "S&P 500 + Nasdaq-100 Mix (50 cards)"},
    "super_expert": {"total_cards": 100, "standard_sheets": 4, "high_accuracy_sheets": 10, "desc": "Full Universe incl. Fallen Names (100 cards)"},
}

REQUIRED_SHEET_COLUMNS = [
    "ticker", "as_of_date", "popularity_score",
    "anonymized_backstory", "market_sentiment_tag", "bull_case", "bear_case",
]


def compute_trailing_growth(price_series: pd.Series, as_of_date: pd.Timestamp) -> dict:
    as_of_date = pd.to_datetime(as_of_date)
    hist = price_series[price_series.index <= as_of_date].dropna()
    if hist.empty:
        return {k: None for k in LOOKBACK_WINDOWS}
    end_price = float(hist.iloc[-1])
    end_date = hist.index[-1]
    first_available = hist.index[0]
    out = {}
    for label, days in LOOKBACK_WINDOWS.items():
        target_start = end_date - timedelta(days=days)
        if first_available > target_start + timedelta(days=10):
            out[label] = None
            continue
        prior = hist[hist.index <= target_start]
        out[label] = round(((end_price / float(prior.iloc[-1])) - 1.0) * 100.0, 2) if not prior.empty else None
    return out


def compute_quant_popularity(store: dict, as_of_date: pd.Timestamp) -> pd.DataFrame:
    as_of_date = pd.to_datetime(as_of_date)
    prices_daily = store["prices_daily"]
    pit_fundamentals = store["pit_fundamentals"]

    win_start = as_of_date - timedelta(days=90)
    recent = prices_daily[(prices_daily["date"] > win_start) & (prices_daily["date"] <= as_of_date)]
    liq = recent.groupby("ticker")["dollar_volume"].mean().rename("avg_dollar_vol")
    pit_valid = pit_fundamentals[pit_fundamentals["filing_date"] <= as_of_date].sort_values("filing_date")
    mcap = pit_valid.groupby("ticker")["market_cap"].last()

    df = pd.concat([liq, mcap], axis=1).dropna(how="all")
    df["vol_pct"] = df["avg_dollar_vol"].rank(pct=True) * 100.0
    df["mcap_pct"] = df["market_cap"].rank(pct=True) * 100.0
    df["popularity_score"] = np.where(
        df["mcap_pct"].notna(),
        0.5 * df["vol_pct"] + 0.5 * df["mcap_pct"],
        df["vol_pct"],
    ).round(0).clip(1, 100)
    df["popularity_tier"] = df["popularity_score"].apply(
        lambda s: "Under-the-Radar" if s <= 35 else ("Mainstream Institutional" if s <= 70 else "Household Consensus")
    )
    return df


def build_local_snapshot(
    store: dict,
    ticker: str,
    as_of_date: str,
    pop_df_cache: Optional[pd.DataFrame] = None,
) -> dict:
    as_of_ts = pd.to_datetime(as_of_date)
    universe_df = store["universe_df"]
    pit_fundamentals = store["pit_fundamentals"]
    stock_price_map = store["stock_price_map"]
    bench_price_map = store["bench_price_map"]

    meta = universe_df[universe_df["ticker"] == ticker].iloc[0]

    def clean_num(v):
        return None if pd.isna(v) else float(v)

    def clean_str(v, default="Unknown"):
        return default if pd.isna(v) or str(v).strip() == "" else str(v).strip()

    sector = clean_str(meta.get("sector"), "Diversified")
    sub_industry = clean_str(meta.get("sub_industry"), "General")
    company_name = clean_str(meta.get("company_name"), ticker)
    sector_etf = clean_str(meta.get("sector_etf"), "SPY")

    pit_sub = pit_fundamentals[
        (pit_fundamentals["ticker"] == ticker) & (pit_fundamentals["filing_date"] <= as_of_ts)
    ].sort_values("filing_date")
    latest_fund = pit_sub.iloc[-1].to_dict() if not pit_sub.empty else {}

    stock_g = compute_trailing_growth(stock_price_map[ticker], as_of_ts)
    sector_etf_key = sector_etf if sector_etf in bench_price_map else "SPY"
    sector_g = compute_trailing_growth(bench_price_map[sector_etf_key], as_of_ts)
    spy_g = compute_trailing_growth(bench_price_map["SPY"], as_of_ts) if "SPY" in bench_price_map else {k: None for k in LOOKBACK_WINDOWS}
    qqq_g = compute_trailing_growth(bench_price_map["QQQ"], as_of_ts) if "QQQ" in bench_price_map else {k: None for k in LOOKBACK_WINDOWS}
    spread_g = {
        k: (round(stock_g[k] - sector_g[k], 2) if (stock_g[k] is not None and sector_g[k] is not None) else None)
        for k in LOOKBACK_WINDOWS
    }

    pop_df = pop_df_cache if pop_df_cache is not None else compute_quant_popularity(store, as_of_ts)
    pop_score = int(pop_df.loc[ticker, "popularity_score"]) if ticker in pop_df.index else 50
    pop_tier = str(pop_df.loc[ticker, "popularity_tier"]) if ticker in pop_df.index else "Mainstream Institutional"

    return {
        "ticker": ticker,
        "company_name": company_name,
        "sector": sector,
        "sub_industry": sub_industry,
        "sector_etf": sector_etf_key,
        "as_of_date": as_of_ts.strftime("%Y-%m-%d"),
        "market_cap_tier": clean_str(latest_fund.get("market_cap_tier"), "Large-Cap ($10B-$200B)"),
        "popularity_score": pop_score,
        "popularity_tier": pop_tier,
        "pit_fundamentals": {
            "filing_date": clean_str(latest_fund.get("filing_date"), as_of_date)[:10],
            "pe_ratio": clean_num(latest_fund.get("pe_ratio")),
            "forward_pe": clean_num(latest_fund.get("forward_pe")),
            "peg_ratio": clean_num(latest_fund.get("peg_ratio")),
            "peg_display": clean_str(latest_fund.get("peg_display"), "N/A"),
            "de_ratio": clean_num(latest_fund.get("de_ratio")),
            "fcf_yield_pct": clean_num(latest_fund.get("fcf_yield_pct")),
            "roe_pct": clean_num(latest_fund.get("roe_pct")),
            "roic_pct": clean_num(latest_fund.get("roic_pct")),
            "gross_margin_pct": clean_num(latest_fund.get("gross_margin_pct")),
            "operating_margin_pct": clean_num(latest_fund.get("operating_margin_pct")),
            "rev_growth_3y_pct": clean_num(latest_fund.get("rev_growth_3y_pct")),
            "eps_growth_3y_pct": clean_num(latest_fund.get("eps_growth_3y_pct")),
            "dividend_yield_pct": clean_num(latest_fund.get("dividend_yield_pct")) or 0.0,
        },
        "trailing_growth_pct": {
            "stock": stock_g,
            "latest_sector": sector_g,
            "stock_vs_sector_spread": spread_g,
            "spy_benchmark": spy_g,
            "qqq_benchmark": qqq_g,
        },
    }


def sample_unplayed_candidates(
    store: dict,
    difficulty: Literal["easy", "expert", "super_expert"] = "easy",
    as_of_date: str = "2025-06-30",
    excluded: set = None,
    limit: Optional[int] = None,
    seed: int = 42,
) -> List[str]:
    excluded = excluded or set()
    target_n = limit or DIFFICULTY_CONFIG[difficulty]["total_cards"]
    tradable = set(store["stock_price_map"].keys())
    universe_df = store["universe_df"]

    pool = universe_df[universe_df["ticker"].isin(tradable)].copy()
    if difficulty == "easy" and "index_source" in pool.columns:
        sp_pool = pool[pool["index_source"] == "SP500"]
        if not sp_pool.empty:
            pool = sp_pool
    pool = pool[~pool["ticker"].apply(lambda t: (t, as_of_date) in excluded)]

    n_sample = min(target_n, len(pool))
    if n_sample == 0:
        return []
    return pool.sample(n=n_sample, random_state=seed)["ticker"].tolist()


# ==============================================================================
# STEP 3: LOCAL LEAKAGE SCANNER
# ==============================================================================
SENSITIVE_BRAND_AND_CEO_TERMS = [
    "iphone", "ipad", "macbook", "ios", "tim cook", "steve jobs",
    "windows", "azure", "xbox", "satya nadella", "bill gates",
    "cuda", "geforce", "jensen huang",
    "aws", "kindle", "prime video", "jeff bezos", "andy jassy",
    "google search", "youtube", "android", "waymo", "sundar pichai",
    "facebook", "instagram", "whatsapp", "mark zuckerberg",
    "model 3", "model y", "cybertruck", "elon musk",
    "warren buffett", "berkshire", "jamie dimon", "big mac", "coca-cola", "pepsi",
    "ozempic", "mounjaro", "zepbound", "disney+", "mickey mouse",
]

CORPORATE_STOPWORDS = {
    "inc", "inc.", "corp", "corp.", "corporation", "co", "co.", "company",
    "holdings", "group", "plc", "ltd", "limited", "international", "technologies",
    "technology", "systems", "solutions", "enterprises", "partners", "bancorp",
    "financial", "financials", "the", "and", "global", "american", "national",
    "united", "general", "first", "public", "capital", "management", "services",
    "energy", "electric", "power", "health", "healthcare", "medical", "life",
    "products", "resources", "industries", "industrial", "materials", "utilities",
    "real", "estate", "properties", "trust", "bank", "banking", "insurance",
    "retail", "consumer", "communications", "media", "software", "hardware",
    "semiconductor", "semiconductors", "pharmaceuticals", "biotechnology",
    "market", "share", "growth", "value", "core", "operating", "enterprise",
}


def scan_card_for_leaks(
    card_text_fields: dict,
    ticker: str,
    company_name: str,
    allowed_context: str = "",
) -> List[str]:
    combined_text = " ".join(str(v or "") for v in card_text_fields.values())
    lower_text = combined_text.lower()
    allowed_tokens = set(re.sub(r"[^a-zA-Z0-9\s]", " ", allowed_context).lower().split())
    violations = []

    if len(ticker) >= 2 and re.search(rf"\b{re.escape(ticker)}\b", combined_text):
        violations.append(f"Ticker leak: '{ticker}'")

    clean_name = re.sub(r"[^a-zA-Z0-9\s]", " ", company_name).lower()
    tokens = [
        tok for tok in clean_name.split()
        if len(tok) >= 4
        and tok not in CORPORATE_STOPWORDS
        and not any(tok in ctx or ctx in tok for ctx in allowed_tokens if len(ctx) >= 4)
    ]
    for tok in tokens:
        if re.search(rf"\b{re.escape(tok)}\b", lower_text):
            violations.append(f"Name token leak: '{tok}'")

    for term in SENSITIVE_BRAND_AND_CEO_TERMS:
        if re.search(rf"\b{re.escape(term)}\b", lower_text):
            violations.append(f"Brand/CEO leak: '{term}'")

    return sorted(set(violations))


def sanitize_filename(raw_name: str, default_ext: str = "") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_\-.]", "_", raw_name.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        cleaned = f"file_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if default_ext and not cleaned.lower().endswith(default_ext.lower()):
        cleaned += default_ext
    return cleaned


# ==============================================================================
# STEP 4: WAY 1 (PROMPT PACK + UPLOAD) & WAY 2 (OPTIMIZED GEMINI API ENGINE)
# ==============================================================================
def build_prompt_pack_blocks(
    store: dict,
    difficulty: Literal["easy", "expert", "super_expert"],
    accuracy: Literal["standard", "high"],
    as_of_date: str,
    excluded: set,
    seed: int = 42,
) -> tuple:
    cfg = DIFFICULTY_CONFIG[difficulty]
    total_cards = cfg["total_cards"]
    n_sheets = cfg["high_accuracy_sheets"] if accuracy == "high" else cfg["standard_sheets"]
    cards_per_sheet = max(1, total_cards // n_sheets)

    candidates = sample_unplayed_candidates(store, difficulty, as_of_date, excluded, limit=total_cards, seed=seed)
    chunks = [candidates[i : i + cards_per_sheet] for i in range(0, len(candidates), cards_per_sheet)]

    blocks = []
    for idx, chunk in enumerate(chunks, 1):
        ticker_list = ", ".join(chunk)
        expected_fname = f"sheet_{idx:02d}_{difficulty}.csv"
        prompt_only = f"""Act as a Financial Historian and Red-Team Anonymizer.
Mode: {difficulty.upper()} | Accuracy: {accuracy.upper()} | Target Date: {as_of_date}

Generate ONE clean Markdown table (ready to Export to Google Sheets) containing ALL {len(chunk)} US stocks below, in the exact order listed, as of {as_of_date}:
Tickers: {ticker_list}

EXACT REQUIRED COLUMNS:
ticker | as_of_date | popularity_score | anonymized_backstory | market_sentiment_tag | bull_case | bear_case

STRICT RULES:
1. Completeness: Output MUST contain exactly {len(chunk)} data rows (one for every ticker above). Do NOT truncate, summarize, use placeholders, or stop early.
2. Point-in-Time Only: Write strictly from the perspective of {as_of_date}. ZERO hints of future performance.
3. Zero Identity Leaks: NEVER mention the company name, ticker, CEO, headquarters city, or flagship product names in anonymized_backstory, bull_case, or bear_case.
4. Popularity Score: Integer 1-100 representing how crowded/well-known the stock was on {as_of_date}.
5. No Invented Metrics: Do NOT invent stock prices or trailing returns (our local Python engine injects verified prices).
6. Cell Length & Formatting: No line breaks or pipe (|) characters inside cells.
   - anonymized_backstory: 2-3 sentences (max 50 words).
   - market_sentiment_tag: 2-4 words (e.g., "Crowded AI Leader").
   - bull_case: 1-2 sentences (max 35 words).
   - bear_case: 1-2 sentences (max 35 words).
7. Output ONLY the Markdown table—no intro text, no code fences, and no closing commentary."""

        full_block = (
            "====================================================================\n"
            "[INSTRUCTION FOR YOU — DO NOT PASTE THIS HEADER INTO GEMINI]\n"
            f"Prompt {idx} of {len(chunks)} | Run in a NEW chat turn | Save export as: {expected_fname}\n"
            "----------------------- COPY BELOW THIS LINE -----------------------\n"
            + prompt_only
        )
        blocks.append({
            "index": idx,
            "total": len(chunks),
            "expected_filename": expected_fname,
            "tickers": chunk,
            "prompt_only": prompt_only,
            "full_block": full_block,
        })

    out_file = PROMPTS_DIR / f"prompt_pack_{difficulty}_{accuracy}_{as_of_date}.txt"
    out_file.write_text("\n\n".join(b["full_block"] for b in blocks), encoding="utf-8")
    return out_file, blocks


def validate_sheet_df(df: pd.DataFrame, filename: str, stock_price_map: dict) -> dict:
    df_clean = df.copy()
    df_clean.columns = [str(c).strip().lower() for c in df_clean.columns]
    missing_cols = sorted(set(REQUIRED_SHEET_COLUMNS) - set(df_clean.columns))
    n_rows = len(df_clean)
    if not missing_cols and n_rows > 0:
        tickers = [str(t).strip().upper() for t in df_clean["ticker"].dropna()]
        matched = [t for t in tickers if t in stock_price_map]
        unmatched = sorted(set(tickers) - set(matched))
        status = "READY" if len(matched) == n_rows else f"PARTIAL ({len(unmatched)} unknown)"
    else:
        matched, unmatched = [], []
        status = f"MISSING COLS: {missing_cols}" if missing_cols else "EMPTY"
    return {
        "File": filename,
        "Rows": n_rows,
        "Matched Tickers": len(matched),
        "Unmatched Tickers": ", ".join(unmatched) if unmatched else "None",
        "Missing Columns": ", ".join(missing_cols) if missing_cols else "None",
        "Status": status,
    }


def build_deck_from_manual_sheets(
    store: dict,
    sheet_paths: List[Path],
    difficulty: Literal["easy", "expert", "super_expert"],
    custom_deck_name: str = "",
) -> tuple:
    dfs = []
    for p in sheet_paths:
        p = Path(p)
        if p.suffix.lower() == ".csv":
            dfs.append(pd.read_csv(p))
        elif p.suffix.lower() in {".xlsx", ".xls"}:
            dfs.append(pd.read_excel(p))
        else:
            raise ValueError(f"Unsupported file format: {p.suffix}")

    merged = pd.concat(dfs, ignore_index=True)
    merged.columns = [str(c).strip().lower() for c in merged.columns]
    missing_cols = set(REQUIRED_SHEET_COLUMNS) - set(merged.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

    merged = merged.drop_duplicates(subset=["ticker", "as_of_date"], keep="first").reset_index(drop=True)
    batch_id = f"manual_{difficulty}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    cards = []
    leak_report = []
    skipped = []
    pop_cache_by_date: Dict[str, pd.DataFrame] = {}

    for _, row in merged.iterrows():
        t = str(row["ticker"]).strip().upper()
        dt = str(row["as_of_date"]).strip()[:10]
        if t not in store["stock_price_map"]:
            skipped.append(t)
            continue

        if dt not in pop_cache_by_date:
            pop_cache_by_date[dt] = compute_quant_popularity(store, pd.to_datetime(dt))

        snap = build_local_snapshot(store, t, dt, pop_df_cache=pop_cache_by_date[dt])
        narrative_dict = {
            "anonymized_backstory": str(row["anonymized_backstory"]).strip(),
            "market_sentiment_tag": str(row["market_sentiment_tag"]).strip(),
            "bull_case": str(row["bull_case"]).strip(),
            "bear_case": str(row["bear_case"]).strip(),
        }
        leaks = scan_card_for_leaks(
            narrative_dict,
            snap["ticker"],
            snap["company_name"],
            allowed_context=f"{snap['sector']} {snap['sub_industry']}",
        )
        pop_score = int(np.clip(int(float(row["popularity_score"])), 1, 100))
        pop_tier = "Under-the-Radar" if pop_score <= 35 else ("Mainstream Institutional" if pop_score <= 70 else "Household Consensus")
        cid = f"CARD_{len(cards) + 1:03d}"

        card = PlayableCard(
            hidden_metadata=HiddenMetadata(
                card_id=cid,
                ticker=snap["ticker"],
                company_name=snap["company_name"],
                sector_etf=snap["sector_etf"],
                as_of_date=snap["as_of_date"],
                difficulty_tier=difficulty,
                deck_batch_id=batch_id,
            ),
            card_profile=CardProfile(
                sector=snap["sector"],
                sub_industry=snap["sub_industry"],
                market_cap_tier=snap["market_cap_tier"],
                popularity_score=pop_score,
                popularity_tier=pop_tier,
            ),
            pit_fundamentals=PitFundamentals(**snap["pit_fundamentals"]),
            trailing_growth_pct=TrailingGrowthBlock(**snap["trailing_growth_pct"]),
            ai_narrative=AiNarrative(**narrative_dict),
            leakage_audit_passed=(len(leaks) == 0),
        )
        cards.append(card)
        if leaks:
            leak_report.append({"Card ID": cid, "Ticker": t, "Leaks": ", ".join(leaks)})

    default_id = f"deck_manual_{difficulty}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    deck_id = sanitize_filename(custom_deck_name).replace(".json", "") if custom_deck_name.strip() else default_id

    deck = PlayableDeck(
        deck_id=deck_id,
        created_at=datetime.now().isoformat(timespec="seconds"),
        source_path="path_b_manual_sheets",
        difficulty_tier=difficulty,
        total_cards=len(cards),
        cards=cards,
    )
    out_path = DECKS_DIR / f"{deck.deck_id}.json"
    out_path.write_text(deck.model_dump_json(indent=2), encoding="utf-8")
    return deck, out_path, leak_report, skipped


# ==============================================================================
# TOKEN-OPTIMIZED GEMINI CALLER, BATCH PROMPT BUILDER & COST ESTIMATOR
# ==============================================================================
def get_model_pricing(model_id: str) -> Tuple[float, float, bool]:
    spec = GEMINI_MODEL_CATALOG.get(model_id)
    if spec:
        return spec["in_per_1m"], spec["out_per_1m"], spec["supports_thinking_level"]
    # Fallback for custom model IDs
    supports_think = "hydrogen" in model_id.lower() or "gemini-4" in model_id.lower()
    return 1.50, 7.50, supports_think


def compact_snapshot_for_prompt(snap: dict) -> dict:
    """Strips null/verbose keys so each card uses ~55 input tokens instead of ~260."""
    f = snap["pit_fundamentals"]
    tr = snap["trailing_growth_pct"]
    row = {
        "t": snap["ticker"],
        "co": snap["company_name"],
        "sec": snap["sector"],
        "sub": snap["sub_industry"],
        "cap": snap["market_cap_tier"].split(" ")[0],
        "pop": snap["popularity_score"],
        "pe": f.get("pe_ratio"),
        "peg": f.get("peg_display") if f.get("peg_display") != "N/A" else None,
        "de": f.get("de_ratio"),
        "fcf": f.get("fcf_yield_pct"),
        "roe": f.get("roe_pct"),
        "om": f.get("operating_margin_pct"),
        "s1y": tr["stock"].get("1Y"),
        "s3y": tr["stock"].get("3Y"),
        "sec1y": tr["latest_sector"].get("1Y"),
    }
    return {k: v for k, v in row.items() if v is not None}


def build_batched_generation_prompt(
    snapshots: List[dict],
    as_of_date: str,
    fundamentals_source: str = "gemini_override",
) -> str:
    """Single compact prompt replacing the verbose 3-Agent chain (Analyst + Historian + Critic)."""
    if fundamentals_source == "gemini_override":
        # Send only identity/sector/trailing-return context so Gemini estimates PIT fundamentals cleanly
        minimal_rows = [
            {
                "t": s["ticker"],
                "co": s["company_name"],
                "sec": s["sector"],
                "sub": s["sub_industry"],
                "pop": s["popularity_score"],
                "s1y": s["trailing_growth_pct"]["stock"].get("1Y"),
                "s3y": s["trailing_growth_pct"]["stock"].get("3Y"),
                "sec1y": s["trailing_growth_pct"]["latest_sector"].get("1Y"),
            }
            for s in snapshots
        ]
        payload = json.dumps(minimal_rows, separators=(",", ":"))
    else:
        payload = json.dumps([compact_snapshot_for_prompt(s) for s in snapshots], separators=(",", ":"))

    fund_instr = ""
    if fundamentals_source != "parquet_only":
        fund_instr = (
            f" ALSO estimate accurate point-in-time historical fundamentals as of {as_of_date} for every stock: "
            "sector (GICS), market_cap_tier, pe_ratio, forward_pe, peg_display (e.g. '1.85x'), de_ratio (decimal), "
            "fcf_yield_pct, roe_pct, roic_pct, gross_margin_pct, operating_margin_pct, rev_growth_3y_pct, "
            "eps_growth_3y_pct, dividend_yield_pct. Use null ONLY if genuinely N/M (e.g., negative earnings or negative equity)."
        )

    return (
        f"Role: PIT Financial Historian & Red-Team Anonymizer as of {as_of_date}. "
        "For EVERY item below, output anonymized_backstory (2 sentences, <=45 words), "
        "market_sentiment_tag (2-4 words), bull_case (1-2 sentences, <=30 words), "
        "bear_case (1-2 sentences, <=30 words), calibrated_popularity_score (1-100)."
        f"{fund_instr} "
        "STRICT: Zero hindsight after target date. NEVER mention company name, ticker, CEO, HQ city, or flagship brand names. "
        f"Data:{payload}"
    )


def estimate_deck_generation_cost(
    n_cards: int,
    model_id: str,
    batch_size: int,
    thinking_level: str = "low",
    pipeline_mode: str = "batched_1pass",
    batch_api_discount: bool = False,
) -> dict:
    in_rate, out_rate, supports_think = get_model_pricing(model_id)
    think_per_call_map = {"minimal": 40, "low": 160, "medium": 650, "high": 2200}
    think_per_call = think_per_call_map.get(thinking_level, 160) if supports_think else 0

    if pipeline_mode == "batched_1pass":
        n_calls = max(1, (n_cards + batch_size - 1) // batch_size)
        in_tokens = n_calls * 115 + n_cards * 65
        out_tokens = n_cards * 165 + n_calls * think_per_call
    else:
        # Legacy 3-agent per card (3N calls + intermediate prose)
        n_calls = n_cards * 3
        in_tokens = n_cards * (210 + 380 + 420)
        out_tokens = n_cards * (140 + 220 + 135) + n_calls * think_per_call

    mult = 0.5 if batch_api_discount else 1.0
    est_cost = ((in_tokens * in_rate) + (out_tokens * out_rate)) / 1_000_000.0 * mult

    # Baseline comparison: Old v1 3-Agent pipeline on Gemini 4 Hydrogen (default 'high' thinking)
    base_calls = n_cards * 3
    base_in = n_cards * 1010
    base_out = n_cards * 495 + base_calls * 2200
    baseline_cost = ((base_in * 1.50) + (base_out * 7.50)) / 1_000_000.0
    savings_pct = max(0.0, (1.0 - est_cost / baseline_cost) * 100.0) if baseline_cost > 0 else 0.0

    return {
        "n_calls": n_calls,
        "in_tokens": in_tokens,
        "out_tokens": out_tokens,
        "est_cost_usd": est_cost,
        "baseline_cost_usd": baseline_cost,
        "savings_pct": savings_pct,
    }


def export_batch_api_jsonl(
    snapshots: List[dict],
    as_of_date: str,
    model_id: str,
    batch_size: int = 10,
    thinking_level: str = "low",
    fundamentals_source: str = "gemini_override",
) -> str:
    """Exports JSONL ready for Gemini Batch API (50% token discount) for large decks."""
    _, _, supports_think = get_model_pricing(model_id)
    lines = []
    for i in range(0, len(snapshots), batch_size):
        chunk = snapshots[i : i + batch_size]
        prompt = build_batched_generation_prompt(chunk, as_of_date, fundamentals_source=fundamentals_source)
        gen_cfg = {
            "response_mime_type": "application/json",
            "temperature": 0.3,
        }
        if supports_think:
            gen_cfg["thinking_config"] = {"thinking_level": thinking_level}
        req = {
            "key": f"chunk_{i // batch_size + 1:02d}_{len(chunk)}cards",
            "request": {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generation_config": gen_cfg,
            },
        }
        lines.append(json.dumps(req, separators=(",", ":")))
    return "\n".join(lines) + "\n"


def _clean_json_text(raw_text: str) -> str:
    txt = (raw_text or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.IGNORECASE)
        txt = re.sub(r"\s*```$", "", txt)
    return txt.strip()


def call_gemini_optimized(
    client,
    model_id: str,
    prompt: str,
    response_schema=None,
    thinking_level: str = "low",
    max_output_tokens: Optional[int] = None,
) -> Tuple[str, dict]:
    from google.genai import types

    _, _, supports_think = get_model_pricing(model_id)
    config_kwargs = {"temperature": 0.3}
    if response_schema is not None:
        config_kwargs["response_mime_type"] = "application/json"
        config_kwargs["response_schema"] = response_schema
    if max_output_tokens is not None:
        config_kwargs["max_output_tokens"] = int(max_output_tokens)
    if supports_think:
        config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)

    resp = client.models.generate_content(
        model=model_id,
        contents=prompt,
        config=types.GenerateContentConfig(**config_kwargs),
    )

    usage = getattr(resp, "usage_metadata", None)
    meta = {
        "in_tokens": int(getattr(usage, "prompt_token_count", 0) or 0),
        "out_tokens": int(getattr(usage, "candidates_token_count", 0) or 0),
        "thought_tokens": int(getattr(usage, "thoughts_token_count", 0) or 0),
    }

    finish_reason = ""
    if getattr(resp, "candidates", None):
        finish_reason = str(getattr(resp.candidates[0], "finish_reason", "") or "")
    if "MAX_TOKENS" in finish_reason.upper():
        raise ValueError(
            f"Response truncated (MAX_TOKENS) on {model_id}. "
            "Reduce Batch Size or lower Thinking Level."
        )

    text_out = resp.text or ""
    if response_schema is not None:
        text_out = _clean_json_text(text_out)
    return text_out, meta


def make_mock_narrative(snapshot: dict) -> dict:
    sec = snapshot["sector"]
    sub = snapshot["sub_industry"]
    pe = snapshot["pit_fundamentals"].get("pe_ratio")
    peg = snapshot["pit_fundamentals"].get("peg_display")
    de = snapshot["pit_fundamentals"].get("de_ratio")
    s1y = snapshot["trailing_growth_pct"]["stock"].get("1Y")
    sec1y = snapshot["trailing_growth_pct"]["latest_sector"].get("1Y")
    return {
        "anonymized_backstory": (
            f"An established {snapshot['market_cap_tier']} operator in the {sec} ({sub}) industry. "
            "Management focuses on defending core market share while balancing capital allocation between reinvestment and shareholder returns."
        ),
        "market_sentiment_tag": "Cautiously Optimistic" if (s1y or 0) >= 0 else "Skeptical / Contrarian",
        "bull_case": (
            f"Supporters highlight a P/E of {pe}x (PEG: {peg}) and steady cash generation within {sec}, "
            "arguing the business can compound earnings over multi-year horizons."
        ),
        "bear_case": (
            f"Skeptics point to balance-sheet leverage (D/E: {de}) and relative momentum "
            f"(1Y stock {s1y}% vs. sector {sec1y}%), warning of potential multiple compression."
        ),
        "calibrated_popularity_score": snapshot["popularity_score"],
        "red_team_approved": True,
    }


def repair_leaking_card(
    client,
    model_id: str,
    snapshot: dict,
    draft: dict,
    leaks: List[str],
    thinking_level: str = "low",
) -> Tuple[dict, dict]:
    """Targeted micro-call triggered ONLY when local scanner catches a leak."""
    prompt = (
        f"Remove these identity leaks: {leaks}. "
        f"Forbidden company: {snapshot['company_name']} ({snapshot['ticker']}). "
        f"Rewrite strictly as of {snapshot['as_of_date']} keeping identical meaning. "
        f"Draft:{json.dumps(draft, separators=(',', ':'))}"
    )
    raw, meta = call_gemini_optimized(
        client=client,
        model_id=model_id,
        prompt=prompt,
        response_schema=RedTeamOutput,
        thinking_level=thinking_level,
        max_output_tokens=None,
    )
    return json.loads(raw), meta


def run_batched_pipeline_for_snapshots(
    snapshots: List[dict],
    as_of_date: str,
    api_key: str,
    model_id: str,
    batch_size: int = 10,
    thinking_level: str = "low",
    auto_repair_leaks: bool = True,
    use_live_api: bool = True,
    fundamentals_source: str = "gemini_override",
    progress_cb=None,
) -> Tuple[Dict[str, dict], dict]:
    """
    Token-optimized generator:
    - 1 batched structured call per chunk (e.g., 10 cards/call = 2 calls for 20 cards vs 60 calls in v1).
    - Local zero-token leak scanner runs on every card.
    - Targeted Red-Team repair call ONLY for cards that actually fail the leak scan.
    """
    usage_totals = {"calls": 0, "repairs": 0, "in_tokens": 0, "out_tokens": 0, "thought_tokens": 0}
    results_by_ticker: Dict[str, dict] = {}

    if not use_live_api or not api_key:
        for idx, snap in enumerate(snapshots, 1):
            results_by_ticker[snap["ticker"]] = make_mock_narrative(snap)
            if progress_cb:
                progress_cb(idx / len(snapshots), f"Mock generated {idx}/{len(snapshots)} cards...")
        return results_by_ticker, usage_totals

    from google import genai
    client = genai.Client(api_key=api_key)

    def _fetch_chunk_with_autosplit(sub_chunk: List[dict]) -> Dict[str, dict]:
        prompt = build_batched_generation_prompt(sub_chunk, as_of_date, fundamentals_source=fundamentals_source)
        try:
            raw_text, meta = call_gemini_optimized(
                client=client,
                model_id=model_id,
                prompt=prompt,
                response_schema=BatchedDeckResponse,
                thinking_level=thinking_level,
                max_output_tokens=None,
            )
            usage_totals["calls"] += 1
            usage_totals["in_tokens"] += meta["in_tokens"]
            usage_totals["out_tokens"] += meta["out_tokens"]
            usage_totals["thought_tokens"] += meta["thought_tokens"]
            parsed = json.loads(raw_text)
            return {item["ticker"].strip().upper(): item for item in parsed.get("cards", [])}
        except (json.JSONDecodeError, ValueError) as exc:
            if len(sub_chunk) <= 1:
                raise exc
            mid = len(sub_chunk) // 2
            left_map = _fetch_chunk_with_autosplit(sub_chunk[:mid])
            right_map = _fetch_chunk_with_autosplit(sub_chunk[mid:])
            left_map.update(right_map)
            return left_map

    chunks = [snapshots[i : i + batch_size] for i in range(0, len(snapshots), batch_size)]
    completed = 0

    for c_idx, chunk in enumerate(chunks, 1):
        if progress_cb:
            progress_cb(
                completed / len(snapshots),
                f"Batch {c_idx}/{len(chunks)} ({len(chunk)} cards) via {model_id}...",
            )
        returned_map = _fetch_chunk_with_autosplit(chunk)

        for snap in chunk:
            tkr = snap["ticker"].upper()
            item = returned_map.get(tkr)
            if not item:
                item = make_mock_narrative(snap)

            # Local zero-cost leak check + conditional micro-repair
            if auto_repair_leaks:
                leaks = scan_card_for_leaks(
                    {
                        "anonymized_backstory": item["anonymized_backstory"],
                        "market_sentiment_tag": item["market_sentiment_tag"],
                        "bull_case": item["bull_case"],
                        "bear_case": item["bear_case"],
                    },
                    snap["ticker"],
                    snap["company_name"],
                    allowed_context=f"{snap['sector']} {snap['sub_industry']}",
                )
                if leaks:
                    repaired, r_meta = repair_leaking_card(
                        client, model_id, snap, item, leaks, thinking_level=thinking_level
                    )
                    usage_totals["calls"] += 1
                    usage_totals["repairs"] += 1
                    usage_totals["in_tokens"] += r_meta["in_tokens"]
                    usage_totals["out_tokens"] += r_meta["out_tokens"]
                    usage_totals["thought_tokens"] += r_meta["thought_tokens"]
                    item = {**item, **repaired}

            results_by_ticker[snap["ticker"]] = item
            completed += 1

        if progress_cb:
            progress_cb(completed / len(snapshots), f"Completed {completed}/{len(snapshots)} cards...")

    return results_by_ticker, usage_totals


def run_classic_three_agent_for_card(
    client,
    snapshot: dict,
    model_id: str,
    thinking_level: str = "low",
) -> Tuple[dict, dict]:
    """Optional legacy 3-Agent pipeline (kept for comparison, now with thinking_level control)."""
    usage = {"calls": 0, "in_tokens": 0, "out_tokens": 0, "thought_tokens": 0}
    compact_f = compact_snapshot_for_prompt(snapshot)

    p_analyst = (
        f"Agent 1 (Fundamental Analyst) as of {snapshot['as_of_date']}. "
        f"Data:{json.dumps(compact_f, separators=(',', ':'))}. "
        "Write 3 terse bullets (valuation, balance sheet, quality). No company/ticker names."
    )
    analyst_brief, m1 = call_gemini_optimized(client, model_id, p_analyst, thinking_level=thinking_level, max_output_tokens=None)

    p_historian = (
        f"Agent 2 (Market Historian) for {snapshot['company_name']} ({snapshot['ticker']}) as of {snapshot['as_of_date']}. "
        f"Brief:{analyst_brief}\nData:{json.dumps(compact_f, separators=(',', ':'))}\n"
        "Draft anonymized backstory (2 sent), sentiment tag (2-4 words), bull (1-2 sent), bear (1-2 sent), popularity (1-100). Zero leaks/hindsight."
    )
    historian_draft, m2 = call_gemini_optimized(client, model_id, p_historian, thinking_level=thinking_level, max_output_tokens=None)

    p_critic = (
        f"Agent 3 (Red-Team). Scrub any leaks of {snapshot['company_name']} ({snapshot['ticker']}), CEO, brands, or post-{snapshot['as_of_date']} info. "
        f"Draft:{historian_draft}"
    )
    critic_raw, m3 = call_gemini_optimized(
        client, model_id, p_critic, response_schema=RedTeamOutput, thinking_level=thinking_level, max_output_tokens=None
    )

    for m in (m1, m2, m3):
        usage["calls"] += 1
        usage["in_tokens"] += m["in_tokens"]
        usage["out_tokens"] += m["out_tokens"]
        usage["thought_tokens"] += m["thought_tokens"]

    return json.loads(critic_raw), usage


def merge_fundamentals_and_profile(
    snap: dict,
    ai_out: dict,
    fundamentals_source: str,
) -> Tuple[dict, str, str]:
    """Merges local Parquet fundamentals with Gemini-estimated PIT fundamentals."""
    base_f = dict(snap["pit_fundamentals"])
    sector = snap["sector"]
    cap_tier = snap["market_cap_tier"]

    if fundamentals_source == "parquet_only":
        return base_f, sector, cap_tier

    num_fields = [
        "pe_ratio", "forward_pe", "de_ratio", "fcf_yield_pct", "roe_pct",
        "roic_pct", "gross_margin_pct", "operating_margin_pct",
        "rev_growth_3y_pct", "eps_growth_3y_pct", "dividend_yield_pct",
    ]

    for k in num_fields:
        ai_val = ai_out.get(k)
        if ai_val is None:
            continue
        if fundamentals_source == "gemini_override":
            base_f[k] = round(float(ai_val), 2)
        elif fundamentals_source == "fill_missing":
            if base_f.get(k) is None or (k == "dividend_yield_pct" and base_f.get(k) == 0.0):
                base_f[k] = round(float(ai_val), 2)

    ai_peg = ai_out.get("peg_display")
    if ai_peg:
        if fundamentals_source == "gemini_override":
            base_f["peg_display"] = str(ai_peg).strip()
        elif fundamentals_source == "fill_missing" and base_f.get("peg_display") in (None, "", "N/A", "N/M (Negative Earnings)"):
            base_f["peg_display"] = str(ai_peg).strip()

    ai_sec = ai_out.get("sector")
    if ai_sec and (fundamentals_source == "gemini_override" or sector in ("Diversified", "Unknown", "")):
        sector = str(ai_sec).strip()

    ai_cap = ai_out.get("market_cap_tier")
    if ai_cap and (fundamentals_source == "gemini_override" or not snap["pit_fundamentals"].get("pe_ratio")):
        cap_tier = str(ai_cap).strip()

    return base_f, sector, cap_tier


# ==============================================================================
# HELPER: RENDER DECK COMPOSITION & SAMPLE DOSSIER
# ==============================================================================
def render_deck_summary(deck_dict: dict):
    cards = deck_dict.get("cards", [])
    if not cards:
        st.warning("This deck contains 0 cards.")
        return

    rows = []
    for c in cards:
        rows.append({
            "Card ID": c["hidden_metadata"]["card_id"],
            "Sector": c["card_profile"]["sector"],
            "Popularity": c["card_profile"]["popularity_score"],
            "Pop Tier": c["card_profile"]["popularity_tier"],
            "P/E": c["pit_fundamentals"].get("pe_ratio"),
            "D/E": c["pit_fundamentals"].get("de_ratio"),
            "1Y Stock (%)": c["trailing_growth_pct"]["stock"].get("1Y"),
            "1Y Sector (%)": c["trailing_growth_pct"]["latest_sector"].get("1Y"),
            "Leak Audit": "PASS" if c.get("leakage_audit_passed", False) else "FLAGGED",
        })
    df = pd.DataFrame(rows)
    pass_rate = (df["Leak Audit"] == "PASS").mean() * 100.0

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### SECTOR EXPOSURE & RELATIVE RETURN")
        sec_df = (
            df.groupby("Sector")
            .agg(
                Cards=("Card ID", "count"),
                Median_PE=("P/E", "median"),
                Avg_1Y_Stock=("1Y Stock (%)", "mean"),
                Avg_1Y_Sector=("1Y Sector (%)", "mean"),
            )
            .round(2)
            .sort_values("Cards", ascending=False)
        )
        st.dataframe(sec_df, use_container_width=True)
    with c2:
        st.markdown("### CROWD / POPULARITY MIX")
        pop_df = (
            df.groupby("Pop Tier")
            .agg(Cards=("Card ID", "count"), Avg_Popularity=("Popularity", "mean"))
            .round(1)
        )
        st.dataframe(pop_df, use_container_width=True)
        st.caption(f"Leakage Audit Pass Rate: **{pass_rate:.1f}%** ({(df['Leak Audit'] == 'PASS').sum()}/{len(df)} cards clean)")

    st.markdown("### BLIND COMPANY DOSSIER PREVIEW")
    card_ids = [c["hidden_metadata"]["card_id"] for c in cards]
    picked_id = st.selectbox("Inspect Card", card_ids, key=f"inspect_{deck_dict.get('deck_id')}")
    sc = next(c for c in cards if c["hidden_metadata"]["card_id"] == picked_id)
    audit_badge = '<span class="px-badge badge-pass">LEAK AUDIT: PASS</span>' if sc.get("leakage_audit_passed") else '<span class="px-badge badge-fail">LEAK AUDIT: FLAGGED</span>'

    st.markdown(f"""
    <div class="dossier-card">
        <div style="margin-bottom:8px;">
            <span class="px-badge badge-gold">{sc['hidden_metadata']['card_id']}</span>
            <span class="px-badge badge-cyan">{sc['card_profile']['sector']} — {sc['card_profile']['sub_industry']}</span>
            {audit_badge}
        </div>
        <div><b>Size:</b> {sc['card_profile']['market_cap_tier']} | <b>Popularity:</b> {sc['card_profile']['popularity_score']}/100 ({sc['card_profile']['popularity_tier']})</div>
        <div><b>Fundamentals:</b> P/E `{sc['pit_fundamentals'].get('pe_ratio')}x` | PEG `{sc['pit_fundamentals'].get('peg_display')}` | D/E `{sc['pit_fundamentals'].get('de_ratio')}` | FCF `{sc['pit_fundamentals'].get('fcf_yield_pct')}%` | ROE `{sc['pit_fundamentals'].get('roe_pct')}%`</div>
        <div><b>Trailing Growth:</b> 1Y Stock `{sc['trailing_growth_pct']['stock'].get('1Y')}%` vs Sector `{sc['trailing_growth_pct']['latest_sector'].get('1Y')}%` | 3Y Stock `{sc['trailing_growth_pct']['stock'].get('3Y')}%` vs Sector `{sc['trailing_growth_pct']['latest_sector'].get('3Y')}%`</div>
        <hr style="border-color:#2b3560; margin:8px 0;"/>
        <div><b>Backstory:</b> {sc['ai_narrative']['anonymized_backstory']}</div>
        <div style="margin-top:6px;"><b>Sentiment:</b> <code>{sc['ai_narrative']['market_sentiment_tag']}</code></div>
        <div><b>🟢 Bull Case:</b> {sc['ai_narrative']['bull_case']}</div>
        <div><b>🔴 Bear Case:</b> {sc['ai_narrative']['bear_case']}</div>
    </div>
    """, unsafe_allow_html=True)


# ==============================================================================
# MAIN APP LAYOUT
# ==============================================================================
store, missing_files = load_notebook01_store(str(DATA_PROCESSED))

st.markdown("# 🃏 BLIND DECK FACTORY v4 // TOKEN-OPTIMIZED GENERATOR")

if store is None:
    st.error(f"Missing Notebook 01 data in `{DATA_PROCESSED}`: {', '.join(missing_files)}")
    st.info("Run **Notebook 01 (`01_universe_pit_fundamentals.ipynb`)** first to build the local Parquet store, then refresh this app.")
    st.stop()

played_history = load_played_history()
excluded_pairs = get_excluded_pairs(played_history)
saved_decks = sorted(DECKS_DIR.glob("*.json"))

with st.sidebar:
    st.markdown("## ⚙️ FACTORY SETTINGS")
    use_freshness = st.checkbox(
        f"Exclude Played History ({len(excluded_pairs)} pairs)",
        value=True,
        help="Uses data/played_history.json so you never generate repeat (ticker, date) cards.",
    )
    random_seed = st.number_input("Sampling Seed", min_value=1, max_value=9999, value=42, step=1)
    st.divider()
    st.caption(f"Project Root: `{PROJECT_ROOT}`")
    st.caption(f"Decks Folder: `data/decks/` ({len(saved_decks)} saved)")
    st.caption("Sheets Folder: `data/manual_sheets/`")
    st.caption("Prompts Folder: `prompts/`")

active_excluded = excluded_pairs if use_freshness else set()

st.markdown(f"""
<div class="hud-grid">
    <div class="hud-tile hud-cyan"><div class="hud-label">NB01 UNIVERSE</div><div class="hud-val">{len(store['universe_df'])} TICKERS</div></div>
    <div class="hud-tile hud-gold"><div class="hud-label">PIT SNAPSHOTS</div><div class="hud-val">{len(store['pit_fundamentals']):,} ROWS</div></div>
    <div class="hud-tile hud-green"><div class="hud-label">SAVED DECKS</div><div class="hud-val">{len(saved_decks)} JSON</div></div>
    <div class="hud-tile hud-pink"><div class="hud-label">FRESHNESS LOG</div><div class="hud-val">{len(excluded_pairs)} PLAYED</div></div>
</div>
""", unsafe_allow_html=True)

tab_way1, tab_way2, tab_inspector = st.tabs([
    "📋 WAY 1: PROMPT PACK + FILE UPLOAD",
    "🤖 WAY 2: GEMINI API AUTO-GEN (OPTIMIZED)",
    "🔍 SAVED DECKS INSPECTOR",
])

# ==============================================================================
# TAB 1 — WAY 1: RUN PROMPT PACK & UPLOAD FILES WITH CUSTOM NAMING
# ==============================================================================
with tab_way1:
    st.markdown("## 📋 WAY 1: GENERATE PROMPT PACK → UPLOAD NAMED FILES → BUILD DECK")
    st.caption("Zero API cost. Generate numbered prompts for Gemini Web, export each table to CSV/XLSX, upload with custom filenames, and verify before building.")

    st.markdown("### STEP 1: CONFIGURE & BUILD PROMPT PACK")
    p1, p2, p3 = st.columns(3)
    with p1:
        w1_diff = st.selectbox(
            "User Difficulty Level",
            ["easy", "expert", "super_expert"],
            format_func=lambda k: f"{k.upper()} — {DIFFICULTY_CONFIG[k]['desc']}",
            key="w1_diff",
        )
    with p2:
        w1_acc = st.selectbox(
            "Prompt Accuracy Mode",
            ["high", "standard"],
            format_func=lambda k: "HIGH (10 stocks/sheet — recommended)" if k == "high" else "STANDARD (20–25 stocks/sheet)",
            key="w1_acc",
        )
    with p3:
        w1_date = st.text_input("Target Historical Date (YYYY-MM-DD)", value="2025-06-30", key="w1_date")

    if st.button("📝 GENERATE PROMPT PACK", type="primary", key="btn_gen_prompt"):
        out_prompt_file, blocks = build_prompt_pack_blocks(
            store, w1_diff, w1_acc, w1_date, active_excluded, seed=int(random_seed)
        )
        st.session_state["w1_prompt_file"] = str(out_prompt_file)
        st.session_state["w1_prompt_blocks"] = blocks
        st.success(f"Generated {len(blocks)} prompt(s) and saved to `{out_prompt_file.name}`!")

    if "w1_prompt_blocks" in st.session_state:
        blocks = st.session_state["w1_prompt_blocks"]
        pfile = Path(st.session_state["w1_prompt_file"])
        st.download_button(
            "⬇️ DOWNLOAD FULL PROMPT PACK (.TXT)",
            data=pfile.read_text(encoding="utf-8"),
            file_name=pfile.name,
            mime="text/plain",
        )
        for b in blocks:
            with st.expander(f"Prompt {b['index']} of {b['total']} — Save export as `{b['expected_filename']}` ({len(b['tickers'])} tickers)", expanded=(b["index"] == 1)):
                st.code(b["prompt_only"], language="text")

    st.divider()

    st.markdown("### STEP 2: UPLOAD CSV / EXCEL SHEETS WITH CUSTOM NAMING")
    uploaded_files = st.file_uploader(
        "Upload one or more exported sheets (.csv, .xlsx, .xls)",
        type=["csv", "xlsx", "xls"],
        accept_multiple_files=True,
        key="w1_uploader",
    )

    if uploaded_files:
        st.caption("Rename each uploaded file below (e.g., `sheet_01_easy.csv`, `sheet_02_easy.csv`) and click **Save Uploaded Files** to store them in `data/manual_sheets/`.")
        rename_map = {}
        for idx, uf in enumerate(uploaded_files, 1):
            ext = Path(uf.name).suffix.lower() or ".csv"
            default_name = uf.name if w1_diff in uf.name.lower() else f"sheet_{idx:02d}_{w1_diff}{ext}"
            c_left, c_right = st.columns([1, 2])
            with c_left:
                st.write(f"Uploaded #{idx}: `{uf.name}`")
            with c_right:
                rename_map[idx] = st.text_input(
                    f"Save filename for #{idx}",
                    value=default_name,
                    key=f"rename_{idx}_{uf.name}",
                    label_visibility="collapsed",
                )

        if st.button("💾 SAVE NAMED FILES TO data/manual_sheets/", key="btn_save_uploads"):
            saved_names = []
            for idx, uf in enumerate(uploaded_files, 1):
                ext = Path(uf.name).suffix.lower() or ".csv"
                target_name = sanitize_filename(rename_map[idx], default_ext=ext)
                dest = MANUAL_SHEETS_DIR / target_name
                dest.write_bytes(uf.getvalue())
                saved_names.append(target_name)
            st.success(f"Saved {len(saved_names)} file(s) to `data/manual_sheets/`: {', '.join(saved_names)}")

    st.divider()

    st.markdown("### STEP 3: PRE-FLIGHT FILE CHECK & GENERATE PLAYABLE DECK")
    existing_sheets = sorted([
        p for p in MANUAL_SHEETS_DIR.glob("*")
        if p.suffix.lower() in {".csv", ".xlsx", ".xls"} and not p.name.startswith("test_sheet_")
    ])

    if not existing_sheets:
        st.info("No real sheet files found in `data/manual_sheets/` yet. Upload and save your CSV/XLSX files in Step 2 above.")
    else:
        check_rows = []
        for p in existing_sheets:
            try:
                df_tmp = pd.read_csv(p) if p.suffix.lower() == ".csv" else pd.read_excel(p)
                check_rows.append(validate_sheet_df(df_tmp, p.name, store["stock_price_map"]))
            except Exception as e:
                check_rows.append({
                    "File": p.name, "Rows": 0, "Matched Tickers": 0,
                    "Unmatched Tickers": "-", "Missing Columns": "-", "Status": f"ERROR: {e}",
                })
        st.dataframe(pd.DataFrame(check_rows), use_container_width=True, hide_index=True)

        default_selected = [p.name for p in existing_sheets if w1_diff in p.name.lower()] or [p.name for p in existing_sheets]
        selected_names = st.multiselect(
            "Select ready files to merge into the deck",
            options=[p.name for p in existing_sheets],
            default=default_selected,
            key="w1_selected_sheets",
        )
        w1_custom_deck_name = st.text_input(
            "Custom Deck Name (optional — leave blank for auto timestamp)",
            placeholder=f"e.g., deck_manual_{w1_diff}_v1",
            key="w1_deck_name",
        )

        if st.button("🚀 BUILD & VALIDATE DECK FROM SHEETS", type="primary", disabled=(len(selected_names) == 0), key="btn_build_w1"):
            try:
                selected_paths = [MANUAL_SHEETS_DIR / n for n in selected_names]
                deck_obj, out_path, leak_report, skipped = build_deck_from_manual_sheets(
                    store, selected_paths, w1_diff, custom_deck_name=w1_custom_deck_name
                )
                st.session_state["last_built_deck"] = json.loads(deck_obj.model_dump_json())
                st.success(f"Saved Deck: `{out_path.name}` ({deck_obj.total_cards} cards)")
                if skipped:
                    st.warning(f"Skipped {len(skipped)} ticker(s) not in Notebook 01 prices: {', '.join(skipped)}")
                if leak_report:
                    st.error(f"Leakage Scanner flagged {len(leak_report)} card(s) — edit those rows in your CSV and re-import:")
                    st.dataframe(pd.DataFrame(leak_report), use_container_width=True, hide_index=True)
                else:
                    st.success("Leakage Audit Pass Rate: 100.0% (Zero identity leaks detected!)")

                st.download_button(
                    f"⬇️ DOWNLOAD {out_path.name}",
                    data=deck_obj.model_dump_json(indent=2),
                    file_name=out_path.name,
                    mime="application/json",
                )
                render_deck_summary(st.session_state["last_built_deck"])
            except Exception as e:
                st.error(f"Failed to build deck: {e}")


# ==============================================================================
# TAB 2 — WAY 2: TOKEN-OPTIMIZED GEMINI AUTO-GENERATOR (WITH HYDROGEN & LITE)
# ==============================================================================
with tab_way2:
    st.markdown("## 🤖 WAY 2: AUTO-GENERATE DECK WITH GEMINI API (TOKEN-OPTIMIZED)")
    st.caption(
        "Replaces the expensive 3-call-per-card chain (60 calls / 20 cards) with a single batched JSON pass "
        "+ local zero-token leak audit + conditional micro-repair only if a leak is detected."
    )

    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    env_model = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite").strip()

    k1, k2 = st.columns([1.2, 1.3])
    with k1:
        api_key_input = st.text_input(
            "Gemini API Key (kept in session memory only)",
            value=env_key,
            type="password",
            placeholder="AIza...",
            key="w2_api_key",
        )
    with k2:
        model_options = list(GEMINI_MODEL_CATALOG.keys()) + ["Custom Model ID..."]
        default_idx = model_options.index(env_model) if env_model in model_options else 0
        chosen_model = st.selectbox(
            "Gemini Model Selection",
            model_options,
            index=default_idx,
            format_func=lambda m: GEMINI_MODEL_CATALOG[m]["label"] if m in GEMINI_MODEL_CATALOG else m,
            key="w2_model_sel",
        )
        if chosen_model == "Custom Model ID...":
            active_model = st.text_input("Enter Custom Model ID", value=env_model or "gemini-4-hydrogen", key="w2_custom_model")
        else:
            active_model = chosen_model

    # Optimization Controls Row
    opt1, opt2, opt3 = st.columns(3)
    with opt1:
        pipeline_mode = st.selectbox(
            "Pipeline Architecture",
            ["batched_1pass", "classic_3agent"],
            format_func=lambda m: "⚡ Optimized 1-Pass Batched + Auto-Repair (90%+ Cheaper)" if m == "batched_1pass" else "🐢 Legacy 3-Agent Per Card (3N Calls)",
            key="w2_pipe_mode",
        )
    with opt2:
        batch_size = st.slider(
            "Cards per API Call (Batch Size)",
            min_value=2,
            max_value=20,
            value=10,
            step=2,
            disabled=(pipeline_mode != "batched_1pass"),
            help="Higher batch size pays system prompt instructions once per batch instead of per card.",
            key="w2_batch_size",
        )
    with opt3:
        _, _, supports_think = get_model_pricing(active_model)
        if supports_think:
            thinking_level = st.select_slider(
                "Hydrogen Thinking Level",
                options=["minimal", "low", "medium", "high"],
                value="low",
                help="Default 'high' burns ~2,200 output tokens/call ($7.50/M). 'low' keeps quality at a fraction of the cost.",
                key="w2_think_lvl",
            )
        else:
            thinking_level = "low"
            st.info("Thinking-level control applies to `gemini-4-hydrogen` (selected model runs direct fast inference).")

    l1, l2, l3 = st.columns(3)
    with l1:
        w2_diff = st.selectbox(
            "User Level (Difficulty Tier)",
            ["easy", "expert", "super_expert"],
            format_func=lambda k: f"{k.upper()} — {DIFFICULTY_CONFIG[k]['desc']}",
            key="w2_diff",
        )
    with l2:
        tier_max = DIFFICULTY_CONFIG[w2_diff]["total_cards"]
        w2_limit = st.slider(
            "Number of Cards to Generate",
            min_value=4,
            max_value=tier_max,
            value=min(20, tier_max),
            step=2,
            key="w2_limit",
        )
    with l3:
        w2_date = st.text_input("Target Historical Date (YYYY-MM-DD)", value="2025-06-30", key="w2_date")

    f_col1, f_col2 = st.columns([1.4, 1.6])
    with f_col1:
        fundamentals_source = st.selectbox(
            "Fundamentals Source (P/E, D/E, ROE, FCF)",
            ["gemini_override", "fill_missing", "parquet_only"],
            index=0,
            format_func=lambda k: {
                "gemini_override": "🤖 Gemini Generates All Fundamentals (Ignore Parquet)",
                "fill_missing": "🧩 Parquet First + Gemini Fills Nulls",
                "parquet_only": "📦 Local Parquet Only (Strict)",
            }[k],
            disabled=(pipeline_mode != "batched_1pass"),
            help="Choose whether Gemini estimates PIT fundamentals (P/E, D/E, ROE, FCF, margins) instead of relying on Parquet.",
            key="w2_fund_source",
        )
    with f_col2:
        w2_custom_deck_name = st.text_input(
            "Custom Deck Name (optional)",
            placeholder=f"e.g., deck_{active_model}_{w2_diff}_v4",
            key="w2_deck_name",
        )

    m2, m3 = st.columns(2)
    with m2:
        auto_repair = st.checkbox(
            "Auto-Repair Leaked Cards Only",
            value=True,
            disabled=(pipeline_mode != "batched_1pass"),
            help="Runs a tiny Red-Team fix ONLY if the local scanner detects a leak.",
            key="w2_auto_repair",
        )
    with m3:
        w2_mock_mode = st.checkbox(
            "Offline Mock Test Mode (0 API cost)",
            value=(not bool(api_key_input)),
            help="Uncheck to call the live Gemini API using your key above.",
            key="w2_mock_mode",
        )

    # Live Pre-Flight Cost Estimator Box
    est = estimate_deck_generation_cost(
        n_cards=w2_limit,
        model_id=active_model,
        batch_size=batch_size,
        thinking_level=thinking_level,
        pipeline_mode=pipeline_mode,
    )
    est_batch_api = estimate_deck_generation_cost(
        n_cards=w2_limit,
        model_id=active_model,
        batch_size=batch_size,
        thinking_level=thinking_level,
        pipeline_mode="batched_1pass",
        batch_api_discount=True,
    )
    st.markdown(f"""
    <div class="cost-box">
        <div class="pixel-font" style="font-size:0.62rem; color:#06d6a0; margin-bottom:6px;">
            💰 PRE-FLIGHT TOKEN &amp; COST ESTIMATE ({w2_limit} CARDS // {active_model})
        </div>
        <div>
            <b>API Calls:</b> {est['n_calls']} call(s) &nbsp;|&nbsp;
            <b>Est. Tokens:</b> ~{est['in_tokens']:,} in / ~{est['out_tokens']:,} out &nbsp;|&nbsp;
            <b>Est. Standard Cost:</b> <code>${est['est_cost_usd']:.5f}</code> &nbsp;|&nbsp;
            <b>Batch API (50% off):</b> <code>${est_batch_api['est_cost_usd']:.5f}</code>
        </div>
        <div style="color:#ffd166; margin-top:4px;">
            <b>vs. Old v1 3-Agent Hydrogen (High Thinking):</b> ~${est['baseline_cost_usd']:.4f} →
            <b>Estimated Savings: -{est['savings_pct']:.1f}%</b>
        </div>
    </div>
    """, unsafe_allow_html=True)

    btn_ready = w2_mock_mode or bool(api_key_input.strip())
    if not btn_ready:
        st.warning("Enter your **Gemini API Key** above (or check **Offline Mock Test Mode**) to enable generation.")

    act1, act2 = st.columns([2, 1])
    with act1:
        run_gen_clicked = st.button("⚡ AUTO-GENERATE DECK NOW", type="primary", disabled=(not btn_ready), use_container_width=True, key="btn_build_w2")
    with act2:
        # Prepare offline Batch API JSONL export for 50% off large decks
        preview_tickers = sample_unplayed_candidates(store, w2_diff, w2_date, active_excluded, limit=w2_limit, seed=int(random_seed))
        if preview_tickers:
            pop_cache_prev = compute_quant_popularity(store, pd.to_datetime(w2_date))
            prev_snaps = [build_local_snapshot(store, t, w2_date, pop_df_cache=pop_cache_prev) for t in preview_tickers]
            jsonl_data = export_batch_api_jsonl(prev_snaps, w2_date, active_model, batch_size=batch_size, thinking_level=thinking_level, fundamentals_source=fundamentals_source)
            st.download_button(
                "⬇️ EXPORT BATCH JSONL (50% OFF)",
                data=jsonl_data,
                file_name=f"batch_{active_model}_{w2_diff}_{w2_limit}cards.jsonl",
                mime="application/jsonl",
                use_container_width=True,
            )

    if run_gen_clicked:
        tickers = sample_unplayed_candidates(store, w2_diff, w2_date, active_excluded, limit=w2_limit, seed=int(random_seed))
        if not tickers:
            st.error("No unplayed candidate tickers available for this date/tier. Try unchecking 'Exclude Played History' in the sidebar.")
        else:
            batch_id = f"batch_{w2_diff}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            cards = []
            leak_report = []
            progress_bar = st.progress(0, text="Building local PIT snapshots...")
            status_box = st.empty()

            try:
                use_live = (not w2_mock_mode) and bool(api_key_input.strip())
                pop_cache = compute_quant_popularity(store, pd.to_datetime(w2_date))
                snapshots = [build_local_snapshot(store, t, w2_date, pop_df_cache=pop_cache) for t in tickers]

                if pipeline_mode == "batched_1pass":
                    def _prog(pct, msg):
                        progress_bar.progress(min(1.0, max(0.0, pct)), text=msg)
                        status_box.info(msg)

                    ai_by_ticker, usage_totals = run_batched_pipeline_for_snapshots(
                        snapshots=snapshots,
                        as_of_date=w2_date,
                        api_key=api_key_input.strip(),
                        model_id=active_model,
                        batch_size=batch_size,
                        thinking_level=thinking_level,
                        auto_repair_leaks=auto_repair,
                        use_live_api=use_live,
                        fundamentals_source=fundamentals_source,
                        progress_cb=_prog,
                    )
                else:
                    ai_by_ticker = {}
                    usage_totals = {"calls": 0, "repairs": 0, "in_tokens": 0, "out_tokens": 0, "thought_tokens": 0}
                    client = None
                    if use_live:
                        from google import genai
                        client = genai.Client(api_key=api_key_input.strip())
                    for idx, snap in enumerate(snapshots, 1):
                        status_box.info(f"[{idx}/{len(snapshots)}] Running Legacy 3-Agent via {active_model} for CARD_{idx:03d}...")
                        if use_live:
                            out_d, u = run_classic_three_agent_for_card(client, snap, active_model, thinking_level=thinking_level)
                            for k in ("calls", "in_tokens", "out_tokens", "thought_tokens"):
                                usage_totals[k] += u[k]
                        else:
                            out_d = make_mock_narrative(snap)
                        ai_by_ticker[snap["ticker"]] = out_d
                        progress_bar.progress(idx / len(snapshots), text=f"Completed {idx}/{len(snapshots)} cards...")

                for idx, snap in enumerate(snapshots, 1):
                    ai_out = ai_by_ticker[snap["ticker"]]
                    narrative_dict = {
                        "anonymized_backstory": ai_out["anonymized_backstory"],
                        "market_sentiment_tag": ai_out["market_sentiment_tag"],
                        "bull_case": ai_out["bull_case"],
                        "bear_case": ai_out["bear_case"],
                    }
                    leaks = scan_card_for_leaks(
                        narrative_dict,
                        snap["ticker"],
                        snap["company_name"],
                        allowed_context=f"{snap['sector']} {snap['sub_industry']}",
                    )
                    pop_score = int(np.clip(int(ai_out.get("calibrated_popularity_score", snap["popularity_score"])), 1, 100))
                    pop_tier = "Under-the-Radar" if pop_score <= 35 else ("Mainstream Institutional" if pop_score <= 70 else "Household Consensus")
                    cid = f"CARD_{idx:03d}"

                    merged_fund, merged_sector, merged_cap = merge_fundamentals_and_profile(
                        snap, ai_out, fundamentals_source if (use_live and pipeline_mode == "batched_1pass") else "parquet_only"
                    )
                    card = PlayableCard(
                        hidden_metadata=HiddenMetadata(
                            card_id=cid,
                            ticker=snap["ticker"],
                            company_name=snap["company_name"],
                            sector_etf=snap["sector_etf"],
                            as_of_date=snap["as_of_date"],
                            difficulty_tier=w2_diff,
                            deck_batch_id=batch_id,
                        ),
                        card_profile=CardProfile(
                            sector=merged_sector,
                            sub_industry=snap["sub_industry"],
                            market_cap_tier=merged_cap,
                            popularity_score=pop_score,
                            popularity_tier=pop_tier,
                        ),
                        pit_fundamentals=PitFundamentals(**merged_fund),
                        trailing_growth_pct=TrailingGrowthBlock(**snap["trailing_growth_pct"]),
                        ai_narrative=AiNarrative(**narrative_dict),
                        leakage_audit_passed=(len(leaks) == 0),
                    )
                    cards.append(card)
                    if leaks:
                        leak_report.append({"Card ID": cid, "Ticker": snap["ticker"], "Leaks": ", ".join(leaks)})

                source_mode = "path_a_hydrogen_api" if use_live else "path_a_offline_mock"
                default_id = f"deck_{w2_diff}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                deck_id = sanitize_filename(w2_custom_deck_name).replace(".json", "") if w2_custom_deck_name.strip() else default_id

                deck = PlayableDeck(
                    deck_id=deck_id,
                    created_at=datetime.now().isoformat(timespec="seconds"),
                    source_path=source_mode,
                    difficulty_tier=w2_diff,
                    total_cards=len(cards),
                    cards=cards,
                )
                out_path = DECKS_DIR / f"{deck.deck_id}.json"
                out_path.write_text(deck.model_dump_json(indent=2), encoding="utf-8")

                status_box.empty()
                in_r, out_r, _ = get_model_pricing(active_model)
                actual_cost = (
                    (usage_totals["in_tokens"] * in_r)
                    + ((usage_totals["out_tokens"] + usage_totals["thought_tokens"]) * out_r)
                ) / 1_000_000.0

                st.success(
                    f"Generated & Saved `{out_path.name}` ({deck.total_cards} cards | Source: `{source_mode}`) — "
                    f"Calls: **{usage_totals['calls']}** (Repairs: {usage_totals['repairs']}) | "
                    f"Tokens: **{usage_totals['in_tokens']:,}** in, **{usage_totals['out_tokens']:,}** out, "
                    f"**{usage_totals['thought_tokens']:,}** think | Actual Cost: **${actual_cost:.5f}**"
                )
                if leak_report:
                    st.warning(f"Leakage Scanner flagged {len(leak_report)} card(s):")
                    st.dataframe(pd.DataFrame(leak_report), use_container_width=True, hide_index=True)
                else:
                    st.success("Leakage Audit Pass Rate: 100.0% (Zero identity leaks detected!)")

                st.download_button(
                    f"⬇️ DOWNLOAD {out_path.name}",
                    data=deck.model_dump_json(indent=2),
                    file_name=out_path.name,
                    mime="application/json",
                )
                render_deck_summary(json.loads(deck.model_dump_json()))

            except Exception as e:
                status_box.empty()
                st.error(f"API / Pipeline Error: {e}")


# ==============================================================================
# TAB 3 — SAVED DECKS INSPECTOR
# ==============================================================================
with tab_inspector:
    st.markdown("## 🔍 SAVED DECKS IN `data/decks/`")
    current_decks = sorted(DECKS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not current_decks:
        st.info("No saved JSON decks found in `data/decks/` yet. Use **Way 1** or **Way 2** to create your first deck!")
    else:
        meta_rows = []
        for p in current_decks:
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                n_cards = d.get("total_cards", len(d.get("cards", [])))
                n_pass = sum(1 for c in d.get("cards", []) if c.get("leakage_audit_passed", False))
                meta_rows.append({
                    "File": p.name,
                    "Difficulty": d.get("difficulty_tier", "?"),
                    "Source": d.get("source_path", "?"),
                    "Cards": n_cards,
                    "Leak Pass (%)": round(n_pass / max(1, n_cards) * 100.0, 1),
                    "Created At": d.get("created_at", ""),
                })
            except Exception:
                meta_rows.append({"File": p.name, "Difficulty": "ERR", "Source": "ERR", "Cards": 0, "Leak Pass (%)": 0.0, "Created At": ""})
        st.dataframe(pd.DataFrame(meta_rows), use_container_width=True, hide_index=True)

        chosen_file = st.selectbox("Select a saved deck to inspect", [p.name for p in current_decks], key="insp_file")
        chosen_path = DECKS_DIR / chosen_file
        chosen_dict = json.loads(chosen_path.read_text(encoding="utf-8"))

        dl_col, del_col = st.columns([1, 1])
        with dl_col:
            st.download_button(
                f"⬇️ DOWNLOAD {chosen_file}",
                data=chosen_path.read_text(encoding="utf-8"),
                file_name=chosen_file,
                mime="application/json",
            )
        with del_col:
            if st.button(f"🗑️ DELETE {chosen_file}", key="btn_del_deck"):
                chosen_path.unlink(missing_ok=True)
                st.rerun()

        render_deck_summary(chosen_dict)
