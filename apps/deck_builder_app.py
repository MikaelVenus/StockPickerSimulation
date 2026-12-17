import io
import json
import os
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Literal, Optional

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel, Field



# ==============================================================================
# PAGE CONFIG & RETRO 16-BIT ARCADE STYLING (MATCHES app-v5.py)
# ==============================================================================
st.set_page_config(
    page_title="DECK FACTORY // BLIND TIME-MACHINE",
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
# PATHS & NOTEBOOK 01 DATA LOADER
# ==============================================================================
# load_dotenv()

# PROJECT_ROOT = Path("..").resolve() if Path.cwd().name == "notebooks" else Path.cwd()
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
# STEP 1: FRESHNESS ENGINE & STRICT PYDANTIC SCHEMAS (REUSED FROM NOTEBOOK 02)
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


def build_local_snapshot(store: dict, ticker: str, as_of_date: str) -> dict:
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

    pop_df = compute_quant_popularity(store, as_of_ts)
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
# STEP 4: WAY 1 (PROMPT PACK + UPLOAD) & WAY 2 (GEMINI HYDROGEN API) ENGINES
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

    for _, row in merged.iterrows():
        t = str(row["ticker"]).strip().upper()
        dt = str(row["as_of_date"]).strip()[:10]
        if t not in store["stock_price_map"]:
            skipped.append(t)
            continue

        snap = build_local_snapshot(store, t, dt)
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


def call_gemini_hydrogen(api_key: str, model_id: str, prompt: str, response_schema=None) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    config_kwargs = {"temperature": 0.3}
    if response_schema is not None:
        config_kwargs["response_mime_type"] = "application/json"
        config_kwargs["response_schema"] = response_schema

    resp = client.models.generate_content(
        model=model_id,
        contents=prompt,
        config=types.GenerateContentConfig(**config_kwargs),
    )
    return resp.text


def run_three_agent_for_card(snapshot: dict, api_key: str, model_id: str, use_live_api: bool = True) -> dict:
    if not use_live_api or not api_key:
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

    # Agent 1: Fundamental Analyst
    p_analyst = f"""You are Agent 1 (Fundamental Analyst). Analyze ONLY these Point-in-Time metrics as of {snapshot['as_of_date']}.
Do NOT mention the company name, ticker, or any event after {snapshot['as_of_date']}.
Sector: {snapshot['sector']} ({snapshot['sub_industry']}) | Size: {snapshot['market_cap_tier']}
Fundamentals: {json.dumps(snapshot['pit_fundamentals'])}
Provide a concise 3-bullet objective assessment of valuation (P/E, PEG), balance sheet (D/E), and cash-flow/margin quality."""
    analyst_brief = call_gemini_hydrogen(api_key, model_id, p_analyst)

    # Agent 2: Market Historian
    p_historian = f"""You are Agent 2 (Market Historian). Reconstruct the anonymized business backstory and authentic Bull vs. Bear market debate
for {snapshot['company_name']} ({snapshot['ticker']}) STRICTLY as of {snapshot['as_of_date']}.
Analyst Brief: {analyst_brief}
Stock Trailing Growth (%): {json.dumps(snapshot['trailing_growth_pct']['stock'])}
Parent Sector Trailing Growth (%): {json.dumps(snapshot['trailing_growth_pct']['latest_sector'])}
Quantitative Popularity Proxy: {snapshot['popularity_score']}/100 ({snapshot['popularity_tier']})
CRITICAL RULES:
- NEVER mention the company name, ticker, CEO, headquarters city, or trademarked flagship product names.
- NEVER hint at future stock performance after {snapshot['as_of_date']}.
Draft: Anonymized Backstory (2-3 sentences), Market Sentiment Tag (2-4 words), Bull Case (2 sentences), Bear Case (2 sentences), and Calibrated Popularity Score (1-100)."""
    historian_draft = call_gemini_hydrogen(api_key, model_id, p_historian)

    # Agent 3: Red-Team Anonymizer (Critic)
    p_critic = f"""You are Agent 3 (Red-Team Anonymizer). Audit the draft below for ANY identity leaks (company name, ticker, CEO, flagship products,
unique milestones) or hindsight leaks after {snapshot['as_of_date']}.
Target Hidden Company: {snapshot['company_name']} ({snapshot['ticker']})
Draft to Audit:
{historian_draft}

Rewrite and sanitize any leaking phrases so a skilled investor CANNOT guess the company name, while preserving the exact financial and sector debate.
Return strict JSON matching the schema."""
    critic_raw = call_gemini_hydrogen(api_key, model_id, p_critic, response_schema=RedTeamOutput)
    return json.loads(critic_raw)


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

st.markdown("# 🃏 BLIND DECK FACTORY // DUAL-PATH GENERATOR")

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
    st.caption(f"Sheets Folder: `data/manual_sheets/`")
    st.caption(f"Prompts Folder: `prompts/`")

active_excluded = excluded_pairs if use_freshness else set()

# Top HUD Bar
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
    "🤖 WAY 2: GEMINI HYDROGEN API AUTO-GEN",
    "🔍 SAVED DECKS INSPECTOR",
])

# ==============================================================================
# TAB 1 — WAY 1: RUN PROMPT PACK & UPLOAD FILES WITH CUSTOM NAMING
# ==============================================================================
with tab_way1:
    st.markdown("## 📋 WAY 1: GENERATE PROMPT PACK → UPLOAD NAMED FILES → BUILD DECK")
    st.caption("Zero API cost. Generate numbered prompts for Gemini Web, export each table to CSV/XLSX, upload with custom filenames, and verify before building.")

    # --- STEP 1: GENERATE PROMPT PACK ---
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

    # --- STEP 2: UPLOAD FILES WITH CUSTOM NAMING ---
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

    # --- STEP 3: FILE READINESS CHECK & GENERATE DECK ---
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
# TAB 2 — WAY 2: GEMINI HYDROGEN API AUTO-GENERATOR (3-AGENT PIPELINE)
# ==============================================================================
with tab_way2:
    st.markdown("## 🤖 WAY 2: AUTO-GENERATE DECK WITH GEMINI HYDROGEN API")
    st.caption("Enter your Gemini API Key, pick your level (`easy` / `expert` / `super_expert`), and let the 3-Agent pipeline (Analyst → Historian → Red-Team Critic) build & audit every card automatically.")

    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    env_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

    k1, k2 = st.columns([1.4, 1])
    with k1:
        api_key_input = st.text_input(
            "Gemini API Key (kept in session memory only)",
            value=env_key,
            type="password",
            placeholder="AIza...",
            key="w2_api_key",
        )
    with k2:
        model_presets = ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash", "Custom Model ID..."]
        default_idx = model_presets.index(env_model) if env_model in model_presets else 0
        chosen_model = st.selectbox("Gemini Hydrogen Model", model_presets, index=default_idx, key="w2_model_sel")
        if chosen_model == "Custom Model ID...":
            active_model = st.text_input("Enter Custom Model ID", value=env_model or "gemini-2.5-flash", key="w2_custom_model")
        else:
            active_model = chosen_model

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
            help="Start with 4–6 cards to test speed/quota, or slide to the full tier size.",
            key="w2_limit",
        )
    with l3:
        w2_date = st.text_input("Target Historical Date (YYYY-MM-DD)", value="2025-06-30", key="w2_date")

    m1, m2 = st.columns([2, 1])
    with m1:
        w2_custom_deck_name = st.text_input(
            "Custom Deck Name (optional)",
            placeholder=f"e.g., deck_hydrogen_{w2_diff}_v1",
            key="w2_deck_name",
        )
    with m2:
        w2_mock_mode = st.checkbox(
            "Offline Mock Test Mode (0 API cost)",
            value=(not bool(api_key_input)),
            help="Uncheck to call the live Gemini API using your key above.",
            key="w2_mock_mode",
        )

    btn_ready = w2_mock_mode or bool(api_key_input.strip())
    if not btn_ready:
        st.warning("Enter your **Gemini API Key** above (or check **Offline Mock Test Mode**) to enable generation.")

    if st.button("⚡ AUTO-GENERATE DECK NOW", type="primary", disabled=(not btn_ready), key="btn_build_w2"):
        tickers = sample_unplayed_candidates(store, w2_diff, w2_date, active_excluded, limit=w2_limit, seed=int(random_seed))
        if not tickers:
            st.error("No unplayed candidate tickers available for this date/tier. Try unchecking 'Exclude Played History' in the sidebar.")
        else:
            batch_id = f"batch_{w2_diff}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            cards = []
            leak_report = []
            progress_bar = st.progress(0, text="Initializing 3-Agent pipeline...")
            status_box = st.empty()

            try:
                use_live = (not w2_mock_mode) and bool(api_key_input.strip())
                for idx, t in enumerate(tickers, 1):
                    mode_lbl = f"Gemini ({active_model})" if use_live else "Offline Mock"
                    status_box.info(f"[{idx}/{len(tickers)}] Running 3-Agent Pipeline via **{mode_lbl}** for card `CARD_{idx:03d}`...")
                    snap = build_local_snapshot(store, t, w2_date)
                    ai_out = run_three_agent_for_card(snap, api_key_input.strip(), active_model, use_live_api=use_live)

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

                    progress_bar.progress(idx / len(tickers), text=f"Completed {idx}/{len(tickers)} cards...")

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
                st.success(f"Generated & Saved `{out_path.name}` ({deck.total_cards} cards | Source: `{source_mode}`)")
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
