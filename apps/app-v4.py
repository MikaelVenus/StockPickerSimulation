import base64
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pydantic import BaseModel, Field

# ==============================================================================
# PAGE CONFIG & RETRO PIXEL-GAME CSS
# ==============================================================================
st.set_page_config(
    page_title="BLIND TIME-MACHINE // 16-BIT STOCK RPG",
    page_icon="🕹️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Press+Start+2P&family=VT323&display=swap');

    /* Global Arcade Dark Background & CRT Grid */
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

    /* Sidebar Arcade Cabinet */
    section[data-testid="stSidebar"] {
        background-color: #111629;
        border-right: 4px solid #2b3560;
    }

    /* Pixel Headings */
    h1, h2, h3, .pixel-font {
        font-family: 'Press Start 2P', monospace !important;
        letter-spacing: 0.4px;
        text-shadow: 3px 3px 0px #000000;
    }
    h1 { color: #ffd166 !important; font-size: 1.4rem !important; line-height: 1.5 !important; }
    h2 { color: #00f5d4 !important; font-size: 1.0rem !important; line-height: 1.5 !important; }
    h3 { color: #ff6b9d !important; font-size: 0.85rem !important; line-height: 1.5 !important; }

    /* Retro Pixel Card Frame */
    .pixel-card {
        background: #151b33;
        border: 3px solid #3c4a82;
        box-shadow: 5px 5px 0px #000000;
        padding: 9px;
        margin-bottom: 6px;
        position: relative;
        transition: transform 0.1s ease;
    }
    .pixel-card:hover {
        transform: translate(-2px, -2px);
        box-shadow: 7px 7px 0px #000000;
    }
    .rarity-legendary { border-color: #ffd166; }
    .rarity-rare      { border-color: #00bbf9; }
    .rarity-mythic    { border-color: #b565ff; }

    /* Pixel Badges */
    .px-badge {
        display: inline-block;
        font-family: 'Press Start 2P', monospace;
        font-size: 0.44rem;
        padding: 3px 5px;
        border: 2px solid #000000;
        box-shadow: 2px 2px 0px #000000;
        margin-right: 2px;
        margin-bottom: 3px;
        text-transform: uppercase;
    }
    .badge-gold   { background: #ffd166; color: #111; }
    .badge-cyan   { background: #00bbf9; color: #111; }
    .badge-purple { background: #b565ff; color: #fff; }
    .badge-green  { background: #06d6a0; color: #111; }
    .badge-red    { background: #ef476f; color: #fff; }

    /* Live Stock Jump Ticker Banner on Card */
    .jump-banner {
        font-family: 'Press Start 2P', monospace;
        font-size: 0.50rem;
        padding: 4px 5px;
        text-align: center;
        border: 2px solid #000;
        margin: 5px 0;
        box-shadow: 2px 2px 0px #000;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .jump-up   { background: #064e3b; color: #34d399; border-color: #10b981; }
    .jump-down { background: #4c0519; color: #fb7185; border-color: #f43f5e; }
    .jump-flat { background: #1e293b; color: #cbd5e1; border-color: #64748b; }

    /* Stat Grid inside Pixel Card (all stats always preserved) */
    .stat-box {
        background: #0d1224;
        border: 2px solid #2b3560;
        padding: 6px 7px;
        margin: 5px 0 2px 0;
        font-family: 'VT323', monospace;
        line-height: 1.22;
        word-break: break-word;
    }
    .stat-row {
        display: flex;
        justify-content: space-between;
        gap: 4px;
        border-bottom: 1px dotted #1e2948;
        padding: 1px 0;
    }
    .stat-row:last-child { border-bottom: none; }
    .stat-label { color: #8b9dc3; }
    .stat-val   { color: #00f5d4; font-weight: bold; }
    .stat-up    { color: #06d6a0; font-weight: bold; }
    .stat-down  { color: #ef476f; font-weight: bold; }

    /* Cash Allocation Pill under Slider */
    .alloc-pill {
        background: #0f172a;
        border: 2px solid #ffd166;
        padding: 3px 6px;
        margin-top: -6px;
        margin-bottom: 10px;
        text-align: center;
        font-family: 'VT323', monospace;
        font-size: 1.02rem;
        color: #ffd166;
    }

    /* Retro HUD Bar */
    .hud-bar {
        background: #141a33;
        border: 4px solid #00f5d4;
        box-shadow: 6px 6px 0px #000000;
        padding: 12px 16px;
        margin-bottom: 18px;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        gap: 12px;
    }
    .hud-item {
        font-family: 'Press Start 2P', monospace;
        font-size: 0.62rem;
        color: #8b9dc3;
    }
    .hud-val {
        display: block;
        margin-top: 6px;
        font-size: 0.88rem;
        color: #ffd166;
        text-shadow: 2px 2px 0px #000;
    }

    /* Industry Sprite Tile */
    .sprite-tile {
        background: #151b33;
        border: 3px solid #2e3b6e;
        box-shadow: 4px 4px 0px #000;
        padding: 10px;
        text-align: center;
        margin-bottom: 10px;
    }
    .sprite-title {
        font-family: 'Press Start 2P', monospace;
        font-size: 0.52rem;
        color: #ffd166;
        margin-top: 8px;
        line-height: 1.4;
    }

    /* Chunky Pixel Buttons */
    .stButton > button {
        font-family: 'Press Start 2P', monospace !important;
        font-size: 0.65rem !important;
        border: 3px solid #000000 !important;
        border-radius: 0px !important;
        box-shadow: 4px 4px 0px #000000 !important;
        padding: 10px 14px !important;
        transition: all 0.08s ease !important;
    }
    .stButton > button:hover {
        transform: translate(-2px, -2px);
        box-shadow: 6px 6px 0px #000000 !important;
    }

    .pixel-art-img {
        image-rendering: pixelated;
        image-rendering: crisp-edges;
        border: 2px solid #000000;
        background: #0b0e1a;
        box-shadow: 3px 3px 0px #000000;
    }
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# 16x16 PIXEL-ART INDUSTRY SPRITE ENGINE & SMART SECTOR RESOLVER
# ==============================================================================
SECTOR_PALETTES = {
    "Information Technology": {"bg": "#0c1e35", "accent": "#00f5d4", "label": "CYBER TECH"},
    "Consumer Staples":       {"bg": "#1a2b1c", "accent": "#06d6a0", "label": "SUPPLY GUILD"},
    "Financials":             {"bg": "#2e240c", "accent": "#ffd166", "label": "GOLD VAULT"},
    "Energy":                 {"bg": "#33160c", "accent": "#ff7b00", "label": "POWER CORE"},
    "Materials":              {"bg": "#241336", "accent": "#c77dff", "label": "CRYSTAL FORGE"},
    "Industrials":            {"bg": "#242838", "accent": "#90e0ef", "label": "MECHA WORKS"},
    "Real Estate":            {"bg": "#152538", "accent": "#4cc9f0", "label": "TOWER KEEP"},
    "Communication Services": {"bg": "#331026", "accent": "#ff4d8d", "label": "SIGNAL RELAY"},
    "Health Care":            {"bg": "#331018", "accent": "#ff595e", "label": "BIO ALCHEMY"},
    "Consumer Discretionary": {"bg": "#2d1438", "accent": "#f72585", "label": "LUXE ARCADE"},
    "Utilities":              {"bg": "#12263a", "accent": "#fee440", "label": "GRID NEXUS"},
    "Diversified":            {"bg": "#1e2238", "accent": "#a5b4fc", "label": "MYSTERY CORP"},
}

SECTOR_SPRITES_8X8 = {
    "Information Technology": [
        "..1111..", ".122221.", "12322321", "12222221",
        "12333321", ".122221.", "..1..1..", ".111111.",
    ],
    "Consumer Staples": [
        "11......", ".1222222", ".1232322", ".1222221",
        "..11111.", "..2...2.", "..3...3.", "........",
    ],
    "Financials": [
        "..1111..", ".122221.", "12311221", "12322221",
        "12222321", "12211321", ".122221.", "..1111..",
    ],
    "Energy": [
        "....11..", "...121..", "..122...", ".122221.",
        "..11221.", "...121..", "..121...", "..11....",
    ],
    "Materials": [
        "...11...", "..1221..", ".123321.", "12322321",
        "12222221", ".122221.", "..1221..", "...11...",
    ],
    "Industrials": [
        "..1..1..", ".121121.", "12233221", ".13..31.",
        ".13..31.", "12233221", ".121121.", "..1..1..",
    ],
    "Real Estate": [
        "...11...", "..1221..", "..1331..", ".122221.",
        ".123321.", ".122221.", ".123321.", "11111111",
    ],
    "Communication Services": [
        "1..11..1", ".1.22.1.", "..1331..", "...22...",
        "..1221..", ".12..21.", "12....21", "11111111",
    ],
    "Health Care": [
        "..1111..", "..1221..", "11122111", "12233221",
        "12233221", "11122111", "..1221..", "..1111..",
    ],
    "Consumer Discretionary": [
        "........", ".111111.", "12222221", "12322321",
        "13332231", "12322221", ".11..11.", "........",
    ],
    "Utilities": [
        "...11...", "..1221..", ".112211.", "..1331..",
        ".122221.", "12.11.21", "...11...", "..1111..",
    ],
    "Diversified": [
        ".111111.", "12222221", "12333321", "12223321",
        "12233221", "12222221", "12233221", ".111111.",
    ],
}

# Maps yfinance aliases, Sector ETFs, Sub-Industry keywords, and common tickers to canonical GICS sectors
SECTOR_ALIASES = {
    "information technology": "Information Technology",
    "technology": "Information Technology",
    "tech": "Information Technology",
    "consumer staples": "Consumer Staples",
    "consumer defensive": "Consumer Staples",
    "financials": "Financials",
    "financial services": "Financials",
    "financial": "Financials",
    "energy": "Energy",
    "materials": "Materials",
    "basic materials": "Materials",
    "industrials": "Industrials",
    "industrial": "Industrials",
    "real estate": "Real Estate",
    "communication services": "Communication Services",
    "communications": "Communication Services",
    "telecommunications": "Communication Services",
    "health care": "Health Care",
    "healthcare": "Health Care",
    "consumer discretionary": "Consumer Discretionary",
    "consumer cyclical": "Consumer Discretionary",
    "utilities": "Utilities",
}

ETF_TO_SECTOR = {
    "XLK": "Information Technology",
    "XLP": "Consumer Staples",
    "XLF": "Financials",
    "XLE": "Energy",
    "XLB": "Materials",
    "XLI": "Industrials",
    "XLRE": "Real Estate",
    "XLC": "Communication Services",
    "XLV": "Health Care",
    "XLY": "Consumer Discretionary",
    "XLU": "Utilities",
}

SUB_INDUSTRY_KEYWORDS = [
    ("Information Technology", ["software", "semiconductor", "hardware", "cloud", "it ", "computer", "chip", "cyber", "electronic"]),
    ("Consumer Staples",       ["staples", "beverage", "food", "grocery", "household", "tobacco", "hypermarket", "supercenter", "warehouse club"]),
    ("Financials",             ["bank", "insurance", "asset management", "capital market", "credit", "payment", "multi-sector holdings", "fintech", "exchange"]),
    ("Energy",                 ["oil", "gas exploration", "integrated oil", "refining", "energy", "petroleum", "pipeline"]),
    ("Materials",              ["industrial gas", "chemical", "mining", "metal", "steel", "gold", "copper", "packaging", "material"]),
    ("Industrials",            ["aerospace", "defense", "rail", "freight", "airline", "machinery", "construction", "logistics", "industrial"]),
    ("Real Estate",            ["reit", "tower", "real estate", "property", "prologis", "data center"]),
    ("Communication Services", ["media", "entertainment", "streaming", "interactive", "telecom", "wireless", "broadcast", "movies"]),
    ("Health Care",            ["pharma", "biotech", "health", "medical", "hospital", "life sciences", "diagnostics", "drug"]),
    ("Consumer Discretionary", ["auto", "retail", "broadline", "restaurant", "hotel", "apparel", "luxury", "homebuilding", "e-commerce", "leisure"]),
    ("Utilities",              ["electric", "utility", "water", "power", "renewable", "multi-utilities"]),
]

TICKER_TO_SECTOR_FALLBACK = {
    "AAPL": "Information Technology", "MSFT": "Information Technology", "NVDA": "Information Technology",
    "AVGO": "Information Technology", "AMD": "Information Technology", "QCOM": "Information Technology",
    "ORCL": "Information Technology", "CRM": "Information Technology", "ADBE": "Information Technology",
    "INTC": "Information Technology", "CSCO": "Information Technology", "IBM": "Information Technology",
    "COST": "Consumer Staples", "WMT": "Consumer Staples", "KO": "Consumer Staples",
    "PEP": "Consumer Staples", "PG": "Consumer Staples", "PM": "Consumer Staples",
    "BRK-B": "Financials", "BRK.B": "Financials", "BAC": "Financials", "JPM": "Financials",
    "V": "Financials", "MA": "Financials", "AXP": "Financials", "BLK": "Financials",
    "GS": "Financials", "MS": "Financials", "WFC": "Financials", "C": "Financials",
    "XOM": "Energy", "CVX": "Energy", "COP": "Energy", "SLB": "Energy", "EOG": "Energy",
    "LIN": "Materials", "APD": "Materials", "SHW": "Materials", "FCX": "Materials", "NEM": "Materials",
    "BA": "Industrials", "UNP": "Industrials", "CAT": "Industrials", "HON": "Industrials",
    "UPS": "Industrials", "RTX": "Industrials", "GE": "Industrials", "LMT": "Industrials", "DE": "Industrials",
    "AMT": "Real Estate", "PLD": "Real Estate", "CCI": "Real Estate", "EQIX": "Real Estate", "O": "Real Estate",
    "GOOGL": "Communication Services", "GOOG": "Communication Services", "META": "Communication Services",
    "NFLX": "Communication Services", "DIS": "Communication Services", "T": "Communication Services", "VZ": "Communication Services",
    "LLY": "Health Care", "UNH": "Health Care", "JNJ": "Health Care", "PFE": "Health Care",
    "ABBV": "Health Care", "MRK": "Health Care", "TMO": "Health Care", "AMGN": "Health Care",
    "AMZN": "Consumer Discretionary", "TSLA": "Consumer Discretionary", "HD": "Consumer Discretionary",
    "MCD": "Consumer Discretionary", "NKE": "Consumer Discretionary", "SBUX": "Consumer Discretionary", "LOW": "Consumer Discretionary",
    "NEE": "Utilities", "DUK": "Utilities", "SO": "Utilities", "D": "Utilities", "AEP": "Utilities",
}


def resolve_card_sector(card: dict) -> str:
    """
    Determines the true canonical GICS sector for any card (local or demo),
    so cards never fall back to '?' MYSTERY CORP when sector is 'Diversified' or a yfinance alias.
    """
    prof = card.get("card_profile", {})
    meta = card.get("hidden_metadata", {})

    raw_sec = str(prof.get("sector", "") or "").strip().lower()
    if raw_sec in SECTOR_ALIASES:
        return SECTOR_ALIASES[raw_sec]

    # Try Sector ETF from hidden metadata (e.g. XLK, XLF, XLB)
    etf = str(meta.get("sector_etf", "") or "").strip().upper()
    if etf in ETF_TO_SECTOR:
        return ETF_TO_SECTOR[etf]

    # Try Sub-Industry keyword match (e.g. "Industrial Gases" -> Materials)
    sub = str(prof.get("sub_industry", "") or "").strip().lower()
    if sub:
        for canonical_sec, keywords in SUB_INDUSTRY_KEYWORDS:
            if any(kw in sub for kw in keywords):
                return canonical_sec

    # Final silent fallback via hidden ticker map (never reveals ticker/name on card)
    tkr = str(meta.get("ticker", "") or "").strip().upper()
    if tkr in TICKER_TO_SECTOR_FALLBACK:
        return TICKER_TO_SECTOR_FALLBACK[tkr]

    return "Diversified"


def make_sector_pixel_svg_b64(sector: str, size: int = 56) -> str:
    pal = SECTOR_PALETTES.get(sector, SECTOR_PALETTES["Diversified"])
    grid = SECTOR_SPRITES_8X8.get(sector, SECTOR_SPRITES_8X8["Diversified"])
    bg, c1, c2, c3 = pal["bg"], "#ffffff", pal["accent"], "#ffd166"

    rects = [f'<rect width="10" height="10" fill="{bg}"/>']
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            if ch == "1":
                rects.append(f'<rect x="{c+1}" y="{r+1}" width="1" height="1" fill="{c1}"/>')
            elif ch == "2":
                rects.append(f'<rect x="{c+1}" y="{r+1}" width="1" height="1" fill="{c2}"/>')
            elif ch == "3":
                rects.append(f'<rect x="{c+1}" y="{r+1}" width="1" height="1" fill="{c3}"/>')

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10" '
        f'width="{size}" height="{size}" shape-rendering="crispEdges">'
        + "".join(rects)
        + "</svg>"
    )
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("utf-8")


def get_rarity_style(pop_score: int) -> tuple:
    if pop_score >= 75:
        return "rarity-legendary", "badge-gold", "★ TITAN"
    if pop_score >= 45:
        return "rarity-rare", "badge-cyan", "◆ CORE"
    return "rarity-mythic", "badge-purple", "✦ GEM"


def shorten_cap_tier(raw_cap: str) -> str:
    s = str(raw_cap or "Unknown")
    if "Mega" in s:
        return "Mega-Cap"
    if "Large" in s:
        return "Large-Cap"
    if "Mid" in s:
        return "Mid-Cap"
    if "Small" in s:
        return "Small-Cap"
    return s


# ==============================================================================
# GREEN-TO-RED COLOR GRID STYLER FOR RETURN TABLES
# ==============================================================================
def style_return_color_grid(df: pd.DataFrame, cols: List[str]):
    """Applies a smooth green (positive) to red (negative) heatmap color grid to return columns."""
    valid_cols = [c for c in cols if c in df.columns]
    if df.empty or not valid_cols:
        return df

    def color_cell(val):
        if pd.isna(val) or not isinstance(val, (int, float, np.number)):
            return ""
        scale = 40.0 if abs(val) <= 300 else 25000.0
        norm = max(-1.0, min(1.0, float(val) / scale))
        if norm > 0:
            r = int(16 - 10 * norm)
            g = int(45 + 120 * norm)
            b = int(38 + 40 * norm)
            return f"background-color: rgb({r},{g},{b}); color: #ffffff; font-weight: bold;"
        elif norm < 0:
            intensity = abs(norm)
            r = int(60 + 150 * intensity)
            g = int(20 - 10 * intensity)
            b = int(30 + 15 * intensity)
            return f"background-color: rgb({r},{g},{b}); color: #ffffff; font-weight: bold;"
        return "background-color: #1e293b; color: #cbd5e1;"

    styler = df.style
    if hasattr(styler, "map"):
        styler = styler.map(color_cell, subset=valid_cols)
    else:
        styler = styler.applymap(color_cell, subset=valid_cols)
    return styler


def render_pixel_card_html(
    c: dict,
    cards_per_row: int = 5,
    last_jump_pct: Optional[float] = None,
) -> str:
    """
    Renders a pixel trading card showing the true industry pixel logo and
    ALL financial stats (Size, P/E, PEG, D/E, FCF, ROE, 1Y & 3Y Stock vs Sector)
    at every grid density from 4 to 10 cards per row.
    """
    cid = c["hidden_metadata"]["card_id"]
    prof = c["card_profile"]
    fund = c["pit_fundamentals"]
    tr = c["trailing_growth_pct"]
    narr = c["ai_narrative"]

    # Always resolve the real GICS sector so the true industry logo shows!
    sector = resolve_card_sector(c)
    pop = int(prof.get("popularity_score", 50))
    rarity_cls, badge_cls, rarity_lbl = get_rarity_style(pop)
    pal = SECTOR_PALETTES.get(sector, SECTOR_PALETTES["Diversified"])

    # Responsive typography & sprite sizing so ALL stats stay visible even at 8-10 cards/row
    if cards_per_row <= 5:
        sprite_size = 54
        title_fs = "0.64rem"
        stat_fs = "0.98rem"
        pad_css = "9px 8px"
    elif cards_per_row <= 7:
        sprite_size = 46
        title_fs = "0.55rem"
        stat_fs = "0.88rem"
        pad_css = "7px 6px"
    else:
        sprite_size = 40
        title_fs = "0.48rem"
        stat_fs = "0.80rem"
        pad_css = "6px 5px"

    sprite_src = make_sector_pixel_svg_b64(sector, size=sprite_size)

    cap_lbl = shorten_cap_tier(prof.get("market_cap_tier", "Large-Cap"))
    pe = f"{fund.get('pe_ratio')}x" if fund.get("pe_ratio") is not None else "N/M"
    peg = fund.get("peg_display") or "N/A"
    if len(str(peg)) > 10:
        peg = "N/M"
    de = f"{fund.get('de_ratio')}" if fund.get("de_ratio") is not None else "N/A"
    fcf = f"{fund.get('fcf_yield_pct')}%" if fund.get("fcf_yield_pct") is not None else "N/A"
    roe = f"{fund.get('roe_pct')}%" if fund.get("roe_pct") is not None else "N/A"

    s1y = tr.get("stock", {}).get("1Y")
    sec1y = tr.get("latest_sector", {}).get("1Y")
    s3y = tr.get("stock", {}).get("3Y")
    sec3y = tr.get("latest_sector", {}).get("3Y")
    sent = narr.get("market_sentiment_tag", "Neutral")

    def fmt_ret(v):
        if v is None:
            return '<span class="stat-label">N/A</span>'
        cls = "stat-up" if v >= 0 else "stat-down"
        return f'<span class="{cls}">{v:+.1f}%</span>'

    if last_jump_pct is not None:
        if last_jump_pct > 0:
            jump_html = f'<div class="jump-banner jump-up">▲ {last_jump_pct:+.2f}% JUMP</div>'
        elif last_jump_pct < 0:
            jump_html = f'<div class="jump-banner jump-down">▼ {last_jump_pct:+.2f}% JUMP</div>'
        else:
            jump_html = '<div class="jump-banner jump-flat">■ 0.00% JUMP</div>'
    else:
        jump_html = '<div class="jump-banner jump-flat">⏳ ROUND 1</div>'

    return f"""
    <div class="pixel-card {rarity_cls}" style="padding:{pad_css}; text-align:center;">
        <img src="{sprite_src}" class="pixel-art-img" width="{sprite_size}" height="{sprite_size}" />
        <div class="pixel-font" style="font-size:{title_fs}; color:#ffd166; margin-top:5px;">{cid}</div>
        <div style="color:{pal['accent']}; font-size:{stat_fs}; font-weight:bold; line-height:1.15;">{pal['label']}</div>
        <div style="color:#94a3b8; font-size:0.82rem; line-height:1.1; margin-bottom:4px;">{sector}</div>
        <div>
            <span class="px-badge {badge_cls}">{rarity_lbl} {pop}</span>
            <span class="px-badge badge-green">{sent[:14]}</span>
        </div>
        {jump_html}
        <div class="stat-box" style="text-align:left; font-size:{stat_fs};">
            <div class="stat-row"><span class="stat-label">SIZE</span><span class="stat-val">{cap_lbl}</span></div>
            <div class="stat-row"><span class="stat-label">P/E</span><span class="stat-val">{pe}</span></div>
            <div class="stat-row"><span class="stat-label">PEG</span><span class="stat-val">{peg}</span></div>
            <div class="stat-row"><span class="stat-label">D/E</span><span class="stat-val">{de}</span></div>
            <div class="stat-row"><span class="stat-label">FCF</span><span class="stat-val">{fcf}</span></div>
            <div class="stat-row"><span class="stat-label">ROE</span><span class="stat-val">{roe}</span></div>
            <div class="stat-row"><span class="stat-label">1Y</span><span>{fmt_ret(s1y)} / {fmt_ret(sec1y)}</span></div>
            <div class="stat-row"><span class="stat-label">3Y</span><span>{fmt_ret(s3y)} / {fmt_ret(sec3y)}</span></div>
        </div>
    </div>
    """


# ==============================================================================
# CORE ENGINE: FRICTION CONFIG & FIFO PORTFOLIO LEDGER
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
    "Standard Arcade (0.15% + 7% VAT + ST/LT Tax)": FrictionConfig(),
    "Easy / Low Fee (0.05% + 2 bps + 15%/10% Tax)": FrictionConfig(
        commission_rate=0.0005, min_commission_usd=0.0, platform_vat_rate=0.07,
        slippage_bps=2.0, short_term_tax_rate=0.15, long_term_tax_rate=0.10,
    ),
    "Boss Mode / High Fee (0.30% + $5 + 15 bps + 25%/15%)": FrictionConfig(
        commission_rate=0.0030, min_commission_usd=5.0, platform_vat_rate=0.07,
        slippage_bps=15.0, short_term_tax_rate=0.25, long_term_tax_rate=0.15,
    ),
    "Sandbox / Zero Friction (0% Fees, 0% Tax)": FrictionConfig(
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

    def get_holdings_df(self, as_of_date: str, card_lookup: dict, prev_date: Optional[str] = None, reveal: bool = False) -> pd.DataFrame:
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
                "Cash Held ($)": round(mkt_val, 2),
                "Unrealized P&L ($)": round(pnl, 2),
                "Total Return (%)": round(ret_pct, 2),
            }
            if prev_date is not None:
                p_prev = self.get_price(t, prev_date)
                row["Last Jump (%)"] = round((mkt_price / p_prev - 1.0) * 100.0, 2) if p_prev > 0 else 0.0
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
# BUILT-IN DEMO DECK & LOCAL PROJECT DATA LOADER
# ==============================================================================
ROUND_DATES = ["2023-06-30", "2024-01-15", "2024-06-30", "2025-01-15", "2025-06-30"]


def build_builtin_demo_data():
    demo_specs = [
        ("CARD_001", "MSFT", "Microsoft Corp.", "Information Technology", "Systems Software", "Mega-Cap ($200B+)", 94, "Household Consensus",
         32.4, "2.15x", 0.35, 3.1, 38.4, 42.1, {"1Y": 28.4, "3Y": 72.1}, {"1Y": 31.2, "3Y": 65.0},
         "A global enterprise software and cloud infrastructure powerhouse transitioning its installed base toward AI-assisted productivity subscriptions.",
         "Crowded AI Leader", "High recurring enterprise revenue and unmatched distribution support durable margin expansion.", "Premium valuation leaves little room for error if enterprise cloud spending decelerates.",
         [335.0, 388.0, 446.0, 426.0, 495.0]),
        ("CARD_002", "COST", "Costco Wholesale Corp.", "Consumer Staples", "Merchandise Retail", "Mega-Cap ($200B+)", 86, "Household Consensus",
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
         None, "N/M", 4.85, -1.8, -14.2, -3.5, {"1Y": 54.0, "3Y": 15.2}, {"1Y": 22.1, "3Y": 56.0},
         "A duopoly commercial aircraft and defense prime contractor working through manufacturing quality resets and a multi-year delivery backlog.",
         "Turnaround Battle", "Decade-long commercial backlog and global duopoly structure offer substantial cash flow recovery.", "Heavy debt load, regulatory production caps, and execution missteps threaten turnaround timelines.",
         [211.0, 200.0, 182.0, 171.0, 209.0]),
        ("CARD_007", "AMT", "American Tower Corp.", "Real Estate", "Telecom Tower REITs", "Large-Cap ($10B-$200B)", 34, "Under-the-Radar",
         26.5, "2.40x", 3.12, 4.9, 21.4, 34.0, {"1Y": -22.5, "3Y": -18.4}, {"1Y": -6.8, "3Y": 11.2},
         "A communications infrastructure landlord leasing multi-tenant wireless tower space to major telecom carriers under long-term escalators.",
         "Rate Contrarian", "Essential 5G data infrastructure with predictable lease escalators trading at multi-year valuation lows.", "Elevated leverage exposes refinancing costs to higher-for-longer interest rates.",
         [194.0, 206.0, 194.0, 183.0, 221.0]),
        ("CARD_008", "UNP", "Union Pacific Corp.", "Industrials", "Rail Transportation", "Large-Cap ($10B-$200B)", 44, "Mainstream Institutional",
         19.2, "1.95x", 2.45, 4.4, 48.1, 39.2, {"1Y": -4.2, "3Y": 28.5}, {"1Y": 22.1, "3Y": 56.0},
         "A Class I freight railroad controlling an irreplaceable western transcontinental track network serving agriculture, energy, and intermodal cargo.",
         "Operational Reset", "Irreplaceable physical right-of-way and precision scheduled railroading drive industry-leading margins.", "Wage inflation, freight volume cyclicality, and regulatory scrutiny limit near-term upside.",
         [204.0, 241.0, 226.0, 238.0, 231.0]),
        ("CARD_009", "DIS", "Walt Disney Co.", "Communication Services", "Movies & Entertainment", "Large-Cap ($10B-$200B)", 88, "Household Consensus",
         24.8, "2.65x", 0.46, 2.9, 4.8, 11.5, {"1Y": -5.5, "3Y": -20.1}, {"1Y": 19.4, "3Y": 18.2},
         "A legacy media and theme-park franchise pivoting from linear cable networks toward direct-to-consumer streaming profitability.",
         "Legacy Pivot", "Irreplaceable intellectual property and high-margin theme parks anchor brand monetization.", "Structural decline in traditional TV bundles and intense streaming competition squeeze returns.",
         [89.0, 93.0, 99.0, 108.0, 122.0]),
        ("CARD_010", "NFLX", "Netflix Inc.", "Communication Services", "Movies & Entertainment", "Mega-Cap ($200B+)", 91, "Household Consensus",
         41.5, "1.75x", 0.68, 2.4, 22.6, 20.4, {"1Y": 148.0, "3Y": 2.4}, {"1Y": 19.4, "3Y": 18.2},
         "A global subscription video streaming leader scaling an ad-supported tier and paid-sharing monetization to expand operating margins.",
         "Momentum Rebound", "Global content scale and disciplined spending are converting subscriber growth into surging free cash flow.", "Rich multiple after a sharp rebound leaves the stock vulnerable if subscriber additions normalize.",
         [440.0, 492.0, 675.0, 848.0, 1280.0]),
    ]

    cards, price_map = [], {}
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

    spy_series = pd.Series([443.0, 476.0, 544.0, 592.0, 618.0], index=dates_idx)
    return {"deck_id": "builtin_demo_easy_10", "cards": cards}, price_map, spy_series


def try_load_local_project_data():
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
# MONTE CARLO LUCK TEST & BEHAVIORAL DIAGNOSTICS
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
    sims = np.empty(n_sims)
    for i in range(n_sims):
        idx = rng.choice(len(rets), size=k, replace=False)
        w = rng.dirichlet(np.ones(k))
        sims[i] = float(np.dot(w, rets[idx]))
    return sims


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

    bought_tickers = [t["ticker"] for t in active.trade_log if t["side"] == "BUY"]
    if bought_tickers:
        avg_pop = np.mean([card_lookup[t]["popularity_score"] for t in bought_tickers if t in card_lookup])
        if avg_pop >= 78:
            flags.append({
                "Tag": "CROWDED_CONSENSUS_BIAS",
                "Severity": "Medium",
                "Insight": f"Average Popularity Score of your buys was {avg_pop:.0f}/100. You favored Gold-Tier Crowd Titans over Hidden Gems.",
            })
        elif avg_pop <= 55:
            flags.append({
                "Tag": "CONTRARIAN_HUNTER",
                "Severity": "Positive",
                "Insight": f"Average Popularity Score of your buys was {avg_pop:.0f}/100 — strong willingness to hunt Under-the-Radar Hidden Gems.",
            })

    if not flags:
        flags.append({
            "Tag": "BALANCED_DISCIPLINE",
            "Severity": "Positive",
            "Insight": "Controlled turnover and balanced exposure across market visibility tiers.",
        })
    return flags


# ==============================================================================
# SIDEBAR ARCADE CONTROLS (CARDS PER ROW: 4 TO 10)
# ==============================================================================
local_bundle = try_load_local_project_data()

with st.sidebar:
    st.markdown("## 🕹️ ARCADE MENU")
    st.caption("THE BLIND TIME-MACHINE // v3.2")

    source_options = ["Built-in Demo Deck (10 Cards)"]
    if local_bundle is not None:
        source_options.insert(0, f"Local Deck ({local_bundle[3]})")

    chosen_source = st.selectbox("CARTRIDGE / DECK", source_options)
    chosen_preset = st.selectbox("DIFFICULTY (FEES & TAX)", list(FRICTION_PRESETS.keys()))
    initial_cash = st.number_input("STARTING GOLD ($)", min_value=10_000, max_value=1_000_000, value=100_000, step=10_000)

    st.divider()
    st.markdown("### 🎛️ DISPLAY SETTINGS")
    cards_per_row = st.slider("Cards per Row (4–10)", min_value=4, max_value=10, value=5, help="Display 4 to 10 blind company cards side-by-side without hiding stats.")
    max_cards_shown = st.slider("Deck Hand Size", min_value=6, max_value=20, value=10, step=2)

    st.divider()
    if st.button("▶ INSERT COIN / NEW GAME", type="primary", use_container_width=True):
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

# ==============================================================================
# TITLE SCREEN: SAMPLE PIXEL CARDS + INDUSTRY SPRITE CODEX
# ==============================================================================
if "game_started" not in st.session_state:
    st.markdown("# ⏳ BLIND TIME-MACHINE // 16-BIT STOCK RPG")
    st.markdown("""
    > **MISSION:** Build a winning portfolio across 4 historical time jumps **without knowing which companies you are buying**.  
    > Every trade incurs **brokerage commissions, 7% VAT, slippage, and FIFO capital gains tax**. Survive the **1,000-Portfolio Monte Carlo Luck Test** to prove true skill!
    """)

    demo_deck, _, _ = build_builtin_demo_data()
    sample_cards = demo_deck["cards"]

    tab_sample, tab_codex = st.tabs(["🃏 SAMPLE BLIND CARDS", "🎨 INDUSTRY PIXEL SPRITE CODEX"])

    with tab_sample:
        st.markdown(f"### LIVE CARD PREVIEW ({cards_per_row} PER ROW — ALL STATS VISIBLE)")
        preview_subset = sample_cards[: min(len(sample_cards), cards_per_row)]
        cols = st.columns(cards_per_row)
        for col, c in zip(cols, preview_subset):
            with col:
                st.markdown(render_pixel_card_html(c, cards_per_row=cards_per_row, last_jump_pct=14.2), unsafe_allow_html=True)

    with tab_codex:
        st.markdown("### ALL 12 GICS INDUSTRY PIXEL SPRITES")
        sectors = list(SECTOR_PALETTES.keys())
        sprite_cols = 6
        for i in range(0, len(sectors), sprite_cols):
            cols = st.columns(sprite_cols)
            for col, sec in zip(cols, sectors[i : i + sprite_cols]):
                pal = SECTOR_PALETTES[sec]
                b64 = make_sector_pixel_svg_b64(sec, size=60)
                with col:
                    st.markdown(f"""
                    <div class="sprite-tile" style="border-color:{pal['accent']};">
                        <img src="{b64}" class="pixel-art-img" width="60" height="60" />
                        <div class="sprite-title">{pal['label']}</div>
                        <div style="color:#a5b4fc; font-size:0.9rem;">{sec}</div>
                    </div>
                    """, unsafe_allow_html=True)

    st.info("👈 Ready to play? Pick your **Difficulty** and **Cards per Row (4–10)** in the sidebar, then click **▶ INSERT COIN / NEW GAME**!")
    st.stop()


# ==============================================================================
# ACTIVE GAMEPLAY STATE
# ==============================================================================
deck = st.session_state["deck"]
price_map = st.session_state["price_map"]
spy_series = st.session_state["spy_series"]
active_ledger: PortfolioLedger = st.session_state["active_ledger"]
shadow_ledger: PortfolioLedger = st.session_state["shadow_ledger"]
round_idx: int = st.session_state["round_idx"]
cards = deck["cards"][:max_cards_shown]

card_lookup = {
    c["hidden_metadata"]["ticker"]: {
        "card_id": c["hidden_metadata"]["card_id"],
        "company_name": c["hidden_metadata"]["company_name"],
        "sector": resolve_card_sector(c),
        "popularity_score": c["card_profile"]["popularity_score"],
    }
    for c in cards
}

# ==============================================================================
# FINAL SCREEN: THE BIG REVEAL & COLOR-GRID RETURN TABLES
# ==============================================================================
if st.session_state.get("game_finished", False):
    end_date = ROUND_DATES[-1]
    start_date = ROUND_DATES[0]
    st.markdown("# 🏆 QUEST COMPLETE // THE BIG REVEAL")

    act_eq = active_ledger.total_equity(end_date)
    shd_eq = shadow_ledger.total_equity(end_date)
    init_c = active_ledger.config.initial_cash
    act_ret = (act_eq / init_c - 1.0) * 100.0
    shd_ret = (shd_eq / init_c - 1.0) * 100.0
    spy_p0 = float(spy_series[spy_series.index <= pd.to_datetime(start_date)].iloc[-1])
    spy_p1 = float(spy_series[spy_series.index <= pd.to_datetime(end_date)].iloc[-1])
    spy_ret = (spy_p1 / spy_p0 - 1.0) * 100.0

    all_tickers = [c["hidden_metadata"]["ticker"] for c in cards]
    mc_rets = run_monte_carlo_luck_test(all_tickers, price_map, start_date, end_date, n_sims=1000, k_picks=4)
    pct_rank = float((mc_rets < act_ret).mean() * 100.0)
    top5_cut = float(np.percentile(mc_rets, 95))
    rank_grade = "S-RANK (SKILL!)" if pct_rank >= 95 else ("A-RANK" if pct_rank >= 75 else ("B-RANK" if pct_rank >= 50 else "C-RANK"))

    st.markdown(f"""
    <div class="hud-bar">
        <div class="hud-item">PLAYER NET RETURN<span class="hud-val">{act_ret:+.2f}% (${act_eq:,.0f})</span></div>
        <div class="hud-item">DO NOTHING SHADOW<span class="hud-val">{shd_ret:+.2f}% (Δ {act_ret - shd_ret:+.2f}%)</span></div>
        <div class="hud-item">S&amp;P 500 (SPY)<span class="hud-val">{spy_ret:+.2f}% (α {act_ret - spy_ret:+.2f}%)</span></div>
        <div class="hud-item">LUCK TEST RANK<span class="hud-val">{pct_rank:.1f}th %ILE // {rank_grade}</span></div>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📊 EQUITY & LUCK BOSS", "🎭 IDENTITY UNMASKING (COLOR GRID)", "🧠 BEHAVIORAL & FEE LOG"])

    with tab1:
        col_l, col_r = st.columns(2)
        with col_l:
            eq_df = pd.DataFrame({
                "Date": [x["date"] for x in active_ledger.equity_history],
                "Active Player ($)": [x["total_equity_usd"] for x in active_ledger.equity_history],
                "Do Nothing Shadow ($)": [x["total_equity_usd"] for x in shadow_ledger.equity_history],
            })
            fig_eq = px.line(
                eq_df, x="Date", y=["Active Player ($)", "Do Nothing Shadow ($)"],
                markers=True, title="EQUITY CURVE (NET OF FEES & TAX)",
                color_discrete_sequence=["#00f5d4", "#ffd166"],
            )
            fig_eq.update_layout(template="plotly_dark", paper_bgcolor="#151b33", plot_bgcolor="#0d1224")
            st.plotly_chart(fig_eq, use_container_width=True)

        with col_r:
            fig_mc = go.Figure()
            fig_mc.add_trace(go.Histogram(x=mc_rets, nbinsx=35, name="1,000 Random Portfolios", marker_color="#4c5d99"))
            fig_mc.add_vline(x=top5_cut, line_dash="dash", line_color="#ffd166", annotation_text=f"Top 5% ({top5_cut:+.1f}%)")
            fig_mc.add_vline(x=act_ret, line_width=3, line_color="#00f5d4", annotation_text=f"YOU ({act_ret:+.1f}%)")
            fig_mc.update_layout(
                title="MONTE CARLO LUCK TEST (1,000 RANDOM RUNS)",
                xaxis_title="2-Year Return (%)", yaxis_title="Count",
                template="plotly_dark", paper_bgcolor="#151b33", plot_bgcolor="#0d1224",
            )
            st.plotly_chart(fig_mc, use_container_width=True)

    with tab2:
        st.markdown("### UNMASKED COMPANY IDENTITIES — GREEN-TO-RED RETURN GRID")
        reveal_rows = []
        for c in cards:
            tkr = c["hidden_metadata"]["ticker"]
            p0 = active_ledger.get_price(tkr, start_date)
            p_prev = active_ledger.get_price(tkr, ROUND_DATES[-2])
            p1 = active_ledger.get_price(tkr, end_date)
            reveal_rows.append({
                "Card ID": c["hidden_metadata"]["card_id"],
                "Ticker": tkr,
                "Company": c["hidden_metadata"]["company_name"],
                "Sector": resolve_card_sector(c),
                "Popularity": c["card_profile"]["popularity_score"],
                "Final Jump (%)": round((p1 / p_prev - 1.0) * 100.0, 2),
                "2Y Total Return (%)": round((p1 / p0 - 1.0) * 100.0, 2),
            })
        rev_df = pd.DataFrame(reveal_rows).sort_values("2Y Total Return (%)", ascending=False)
        st.dataframe(
            style_return_color_grid(rev_df, ["Final Jump (%)", "2Y Total Return (%)"]),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("### YOUR FINAL HOLDINGS (GREEN-TO-RED P&L GRID)")
        final_h = active_ledger.get_holdings_df(end_date, card_lookup, prev_date=ROUND_DATES[-2], reveal=True)
        st.dataframe(
            style_return_color_grid(final_h, ["Unrealized P&L ($)", "Total Return (%)", "Last Jump (%)"]),
            use_container_width=True,
            hide_index=True,
        )

    with tab3:
        st.markdown("### BEHAVIORAL COACH DIAGNOSTICS")
        for f in diagnose_behavior(active_ledger, shadow_ledger, card_lookup, end_date):
            if f["Severity"] == "Positive":
                st.success(f"**[{f['Tag']}]** {f['Insight']}")
            elif f["Severity"] == "High":
                st.error(f"**[{f['Tag']}]** {f['Insight']}")
            else:
                st.warning(f"**[{f['Tag']}]** {f['Insight']}")

        st.markdown("### FRICTION & TAX DAMAGE REPORT")
        drag_df = pd.DataFrame([
            {
                "Strategy": "Active Player",
                "Trades": len(active_ledger.trade_log),
                "Turnover (%)": round(active_ledger.total_turnover_usd / init_c * 100.0, 1),
                "Commissions ($)": round(active_ledger.total_commission_paid, 2),
                "VAT ($)": round(active_ledger.total_vat_paid, 2),
                "Slippage ($)": round(active_ledger.total_slippage_cost, 2),
                "Tax ($)": round(active_ledger.total_tax_paid, 2),
                "Total Drag ($)": round(active_ledger.total_commission_paid + active_ledger.total_vat_paid + active_ledger.total_slippage_cost + active_ledger.total_tax_paid, 2),
            },
            {
                "Strategy": "Do Nothing Shadow",
                "Trades": len(shadow_ledger.trade_log),
                "Turnover (%)": round(shadow_ledger.total_turnover_usd / init_c * 100.0, 1),
                "Commissions ($)": round(shadow_ledger.total_commission_paid, 2),
                "VAT ($)": round(shadow_ledger.total_vat_paid, 2),
                "Slippage ($)": round(shadow_ledger.total_slippage_cost, 2),
                "Tax ($)": round(shadow_ledger.total_tax_paid, 2),
                "Total Drag ($)": round(shadow_ledger.total_commission_paid + shadow_ledger.total_vat_paid + shadow_ledger.total_slippage_cost + shadow_ledger.total_tax_paid, 2),
            },
        ])
        st.dataframe(drag_df, use_container_width=True, hide_index=True)

        if active_ledger.trade_log:
            with st.expander("📜 VIEW EXECUTED TRADE LEDGER"):
                st.dataframe(pd.DataFrame(active_ledger.trade_log), use_container_width=True, hide_index=True)
    st.stop()


# ==============================================================================
# ACTIVE GAMEPLAY BOARD (PIXEL HUD + COLOR GRID + FULL STATS AT 4-10 PER ROW)
# ==============================================================================
curr_date = ROUND_DATES[round_idx]
prev_date = ROUND_DATES[round_idx - 1] if round_idx > 0 else None
total_rounds = len(ROUND_DATES) - 1
curr_eq = active_ledger.total_equity(curr_date)
curr_ret = (curr_eq / active_ledger.config.initial_cash - 1.0) * 100.0
curr_drag = active_ledger.total_commission_paid + active_ledger.total_vat_paid + active_ledger.total_slippage_cost + active_ledger.total_tax_paid

st.markdown(f"# ⏳ STAGE {round_idx + 1}/{total_rounds} // DATE: {curr_date}")
st.progress(round_idx / total_rounds)

st.markdown(f"""
<div class="hud-bar">
    <div class="hud-item">GOLD (EQUITY)<span class="hud-val">${curr_eq:,.2f} ({curr_ret:+.2f}%)</span></div>
    <div class="hud-item">CASH RESERVE<span class="hud-val">${active_ledger.cash:,.2f}</span></div>
    <div class="hud-item">FEE + VAT + TAX DMG<span class="hud-val">-${curr_drag:,.2f}</span></div>
    <div class="hud-item">TRADES CAST<span class="hud-val">{len(active_ledger.trade_log)}</span></div>
</div>
""", unsafe_allow_html=True)

# Color-Grid Performance Table after each jump
if round_idx > 0:
    with st.expander("🎒 CURRENT BLIND INVENTORY & LAST-JUMP RETURN GRID (GREEN → RED)", expanded=True):
        hold_df = active_ledger.get_holdings_df(curr_date, card_lookup, prev_date=prev_date, reveal=False)
        if not hold_df.empty:
            st.dataframe(
                style_return_color_grid(hold_df, ["Unrealized P&L ($)", "Total Return (%)", "Last Jump (%)"]),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("100% Cash — no active stock positions held.")

st.markdown(f"## 🃏 BLIND COMPANY CARDS ({cards_per_row} PER ROW)")
st.caption("Each card shows its resolved Industry Pixel Logo, ALL fundamental & trailing stats (1Y/3Y Stock vs Sector), Last-Jump %, and exact Cash ($) held.")

target_weights_pct = {}

for i in range(0, len(cards), cards_per_row):
    cols = st.columns(cards_per_row)
    for col, c in zip(cols, cards[i : i + cards_per_row]):
        cid = c["hidden_metadata"]["card_id"]
        tkr = c["hidden_metadata"]["ticker"]
        narr = c["ai_narrative"]

        # Compute real stock increase/decrease from last jump
        last_jump_pct = None
        if prev_date is not None:
            p_prev = active_ledger.get_price(tkr, prev_date)
            p_curr = active_ledger.get_price(tkr, curr_date)
            if p_prev > 0:
                last_jump_pct = (p_curr / p_prev - 1.0) * 100.0

        curr_w = 0
        if round_idx > 0 and curr_eq > 0:
            curr_val = active_ledger.get_position_shares(tkr) * active_ledger.get_price(tkr, curr_date)
            curr_w = int(round(curr_val / curr_eq * 100.0))

        with col:
            st.markdown(
                render_pixel_card_html(c, cards_per_row=cards_per_row, last_jump_pct=last_jump_pct),
                unsafe_allow_html=True,
            )
            with st.expander(f"📜 LORE ({cid})"):
                st.write(narr["anonymized_backstory"])
                st.markdown(f"- **🟢 BULL:** {narr['bull_case']}")
                st.markdown(f"- **🔴 BEAR:** {narr['bear_case']}")

            w_val = st.slider(
                f"{cid} %",
                min_value=0, max_value=100, value=min(100, curr_w), step=5,
                key=f"w_{round_idx}_{cid}",
            )
            target_weights_pct[tkr] = w_val

            # Show exact cash ($) held in this stock after slider adjustment
            alloc_usd = curr_eq * (w_val / 100.0)
            st.markdown(f'<div class="alloc-pill">💰 HOLD: <b>${alloc_usd:,.0f}</b></div>', unsafe_allow_html=True)

total_alloc = sum(target_weights_pct.values())
cash_alloc = 100 - total_alloc
cash_usd_left = max(0.0, curr_eq * (cash_alloc / 100.0))
st.divider()

b1, b2, b3 = st.columns([2, 1, 1])
with b1:
    if total_alloc > 100:
        st.error(f"⚠️ OVER-ALLOCATED: {total_alloc}% (Must be ≤ 100%). Trim {total_alloc - 100}%.")
    else:
        st.info(f"⚔️ DEPLOYED: **{total_alloc}% (${curr_eq * total_alloc / 100.0:,.0f})** | 🛡️ CASH LEFT: **{cash_alloc}% (${cash_usd_left:,.0f})**")

with b2:
    if st.button("🛡️ HOLD & JUMP ⏭️", disabled=(round_idx == 0), use_container_width=True):
        active_ledger.mark_to_market(curr_date)
        shadow_ledger.mark_to_market(curr_date)
        if round_idx + 1 >= total_rounds:
            active_ledger.mark_to_market(ROUND_DATES[-1])
            shadow_ledger.mark_to_market(ROUND_DATES[-1])
            st.session_state["game_finished"] = True
        else:
            st.session_state["round_idx"] += 1
        st.rerun()

with b3:
    submit_disabled = (total_alloc > 100) or (round_idx == 0 and total_alloc == 0)
    btn_label = "🚀 LOCK PARTY" if round_idx == 0 else "⚔️ REBALANCE & JUMP"
    if st.button(btn_label, type="primary", disabled=submit_disabled, use_container_width=True):
        w_dict = {t: w / 100.0 for t, w in target_weights_pct.items() if w > 0}
        active_ledger.rebalance_to_weights(w_dict, curr_date)
        if round_idx == 0:
            shadow_ledger.rebalance_to_weights(w_dict, curr_date)
        else:
            shadow_ledger.mark_to_market(curr_date)

        if round_idx + 1 >= total_rounds:
            active_ledger.mark_to_market(ROUND_DATES[-1])
            shadow_ledger.mark_to_market(ROUND_DATES[-1])
            st.session_state["game_finished"] = True
        else:
            st.session_state["round_idx"] += 1
        st.rerun()
