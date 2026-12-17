# ⏳ Stock Picker Testing: The Blind Time-Machine

**A retro 16-bit arcade stock-picking simulator that tests whether your investing skill beats passive indexing—without hindsight, tickers, or company names.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

![The Blind Time-Machine Hero Banner](docs/assets/hero_banner.png)

> **Can you beat the S&P 500 (`SPY`) and a 1,000-portfolio Monte Carlo luck test when every ticker, CEO, and brand is hidden?**  
> Analyze real point-in-time fundamentals, manage your capital across 4 historical time jumps, pay realistic brokerage fees/VAT/taxes, and face **The Big Reveal**.

---

## 🎥 Live Demo & Gameplay Preview

![Blind Trading Gameplay](docs/assets/game_play.png)

### Additional Media Paths (`docs/assets/`)
Drop any extra screenshots or GIFs into **`docs/assets/`** using the filenames below:

| Preview | Media Path | Status | Description |
| :--- | :--- | :---: | :--- |
| **Hero Banner** | `docs/assets/hero_banner.png` | ✅ Added | Title screen & 16-bit arcade header. |
| **Blind Gameplay** | `docs/assets/game_play.png` | ✅ Added | Active trading board with blind cards & sliders. |
| **Full Gameplay Demo** | `docs/assets/gameplay_demo.gif` | Optional | Short GIF showing a round from allocation to time jump. |
| **The Big Reveal** | `docs/assets/big_reveal.png` | Optional | Unmasked tickers, green-to-red heatmap & Monte Carlo rank. |
| **Deck Builder Factory** | `docs/assets/deck_builder.png` | Optional | `apps/deck_builder_app.py` (Way 1 Prompt Pack & Way 2 Gemini API). |

---

## ✨ Key Features

- **Zero-Hindsight Blind Gameplay:** Tickers, company names, CEOs, and flagship products are stripped out. You judge each stock strictly by its sector pixel emblem, popularity score, point-in-time (`+60d` filing lag) fundamentals (`P/E`, `PEG`, `D/E`, `FCF Yield`, `ROE`), trailing returns, and Bull/Bear debate.
- **Retro 16-Bit Arcade UI (`apps/app-v6.py`):**
  - Adjustable **4–10 cards per row** layout with all financial stats preserved at every density.
  - **1%-step allocation sliders (`0–100%`)** synced bidirectionally with numeric input boxes and live **`HOLD: $XX,XXX`** pills.
  - **Live Allocation Donut Chart** & **Stage-by-Stage Asset Performance Chart**.
  - **Green-to-Red Performance Heatmaps** showing last-jump and total returns at a glance.
  - **Multi-Deck Selector** that loads every valid JSON deck in `data/decks/` plus a built-in **10-Card Demo Deck** so anyone can play immediately.
- **Realistic Friction & FIFO Tax Ledger:**
  - Models brokerage commissions, **7% platform VAT**, market slippage, **FIFO tax-lot matching**, short-term (`<365d`, 20%) vs. long-term (`>=365d`, 15%) capital gains tax, and **tax-loss carryforward**.
  - 4 configurable difficulty presets: *Standard Arcade*, *Easy / Low Fee*, *Boss Mode / High Fee*, and *Sandbox / Zero Friction*.
- **Dual-Path Deck Builder (`apps/deck_builder_app.py`):**
  - **Way 1 (Zero-API Manual Sheets):** Generates numbered copy-paste Prompt Packs for Gemini Web, lets you upload `.csv`/`.xlsx` exports with custom naming, runs a pre-flight readiness check, and merges verified prices automatically.
  - **Way 2 (Gemini API Auto-Generator):** Runs a 3-agent pipeline (`Analyst → Historian → Red-Team Critic`) with a built-in **Local Leakage Scanner** and strict Pydantic schema validation.
- **Scientific Post-Mortem:**
  - Compares your active trading against your own **"Do Nothing" Shadow Portfolio** and **`SPY`**.
  - Runs a **1,000-Portfolio Monte Carlo Luck Test** to separate genuine skill (`S-RANK`, Top 5%) from luck.
  - Flags behavioral biases: *Overtrading Drag*, *Crowded Consensus Bias*, *Disposition Effect*, and *Sector Concentration*.

---

## 🚀 Quick Start (Play in 60 Seconds)

### 1. Clone the Repository
```bash
git clone https://github.com/MikaelVenus/StockPickerSimulation.git
cd StockPickerSimulation
```

### 2. Create & Activate a Virtual Environment
```bash
python -m venv .venv
# Windows (PowerShell / CMD):
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Core runtime packages: `streamlit`, `pandas`, `numpy`, `plotly`, `pydantic`, `pyarrow`, `python-dotenv`, `google-genai`, `openpyxl`.)*

### 4. Launch the Game!
Run from the **project root** folder:
```bash
streamlit run apps/app-v6.py
```
> **No setup required!** The app includes a **Built-in 10-Card Demo Deck** that runs out of the box—just click **▶ INSERT COIN / NEW GAME** in the sidebar.

### 5. (Optional) Launch the Deck Builder Studio
```bash
streamlit run apps/deck_builder_app.py
```
Any deck you save to `data/decks/` will automatically appear in the **`CARTRIDGE / DECK`** dropdown inside `apps/app-v6.py`.

---

## 🔑 Optional Environment Variables (`.env`)

If you want to use **Way 2 (Live Gemini API)** in `apps/deck_builder_app.py` or Notebook 02, create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```
*(Never commit `.env`—it is already excluded in `.gitignore`.)*

---

## 📁 Project Structure

```text
StockPickerSimulation/
├── apps/                                                # Interactive Streamlit Web Apps
│   ├── app-v6.py                                        # Latest 16-bit game (multi-deck, 1% sliders)
│   ├── deck_builder_app.py                              # Dual-path deck factory UI (Prompt Pack & Gemini API)
│   ├── app.py                                           # Original / v1–v5 iterative history
│   └── app-v2.py ... app-v5.py
├── learning_docs/                                       # Step-by-step educational notebooks (Phases 1–7)
│   ├── 01_universe_pit_fundamentals.ipynb               # Phase 1: Point-in-time prices, benchmarks & fundamentals
│   ├── 02_deck_builder_and_validator.ipynb              # Phase 2: Freshness engine, Pydantic schemas & leakage scanner
│   ├── 03_friction_tax_rebalancing_ledger.ipynb         # Phase 3: FIFO tax-lot accounting & friction engine
│   ├── 04_blind_gameplay_simulation_engine_.ipynb       # Phase 4: Blind multi-round simulation loop & shadow ledger
│   ├── 05_horizon_monte_carlo_luck_test.ipynb           # Phase 5: SPY benchmarking & Monte Carlo skill test
│   ├── 06_behavioral_post_mortem_weakness_coach.ipynb   # Phase 6: Big Reveal & behavioral coaching memo
│   └── 07_modular_src_and_streamlit_app.ipynb           # Phase 7: Capstone audit & modular src/ export
├── src/                                                 # Exported reusable Python modules (ledger.py, analytics.py)
├── data/
│   ├── decks/                                           # Saved playable blind decks (*.json)
│   ├── manual_sheets/                                   # Way 1 uploaded CSV/XLSX narrative sheets
│   ├── processed/                                       # Notebook 01 Parquet stores (gitignored)
│   ├── ledgers/                                         # Exported trade logs (gitignored)
│   └── sessions/                                        # Saved game sessions (gitignored)
├── prompts/                                             # Generated Way 1 copy-paste prompt packs (gitignored)
├── docs/
│   └── assets/                                          # hero_banner.png, game_play.png & optional GIFs
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 🧭 End-to-End Pipeline Documentation

All educational notebooks live inside **`learning_docs/`**:

| Phase | Notebook (`learning_docs/`) | Output | Purpose |
| :--- | :--- | :--- | :--- |
| **1** | `01_universe_pit_fundamentals.ipynb` | `data/processed/*.parquet` | Ingests daily prices, sector ETFs, and `+60d` lagged fundamentals. |
| **2** | `02_deck_builder_and_validator.ipynb` | `data/decks/*.json` | Builds blind decks via Offline Mock, Gemini API, or Manual CSVs with Leakage Audit. |
| **3** | `03_friction_tax_rebalancing_ledger.ipynb` | `data/ledgers/*.csv` | Verifies commissions, 7% VAT, slippage, FIFO lots & tax-loss carryforward. |
| **4** | `04_blind_gameplay_simulation_engine_.ipynb` | `data/sessions/*.json` | Runs multi-round blind gameplay alongside a "Do Nothing" Shadow Portfolio. |
| **5** | `05_horizon_monte_carlo_luck_test.ipynb` | Analytics | Benchmarks against `SPY` and runs 1,000 random blind portfolios. |
| **6** | `06_behavioral_post_mortem_weakness_coach.ipynb` | `data/reports/*.md` | Generates Big Reveal attribution, bias tags, and updates `played_history.json`. |
| **7** | `07_modular_src_and_streamlit_app.ipynb` | `src/` + `apps/` | Packages reusable modules and audits the final Streamlit app. |

---

## 🎮 How to Play

1. Run `streamlit run apps/app-v6.py` from the project root and select your **Cartridge / Deck**, **Difficulty (Fees & Tax)**, and **Starting Gold ($)** in the sidebar.
2. Adjust **Cards per Row (4–10)** and **Deck Hand Size** under *Display Settings*.
3. Click **▶ INSERT COIN / NEW GAME**.
4. For each stage (`2023-06-30` → `2025-06-30`):
   - Inspect each card's **Sector Pixel Emblem**, **Last-Jump %**, **P/E, PEG, D/E, FCF, ROE**, **1Y/3Y growth**, and **Bull/Bear Lore**.
   - Dial your target weight using the **1%-step slider** or **numeric text box** (total ≤ 100%; leftover stays in cash).
   - Review the **Live Allocation Pie Chart** and **Stage Asset Performance Chart**.
   - Click **🚀 LOCK PARTY** (Round 1), **⚔️ REBALANCE & JUMP**, or **🛡️ HOLD & JUMP**.
5. On **The Big Reveal**, inspect your unmasked tickers, **Monte Carlo Skill Rank**, **Friction & Tax Damage Report**, and **Behavioral Coach Diagnostics**.

---

## 📄 License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.