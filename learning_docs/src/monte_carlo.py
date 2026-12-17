"""
src/monte_carlo.py
Production vectorized Horizon Monte Carlo Luck vs. Skill engine.
Auto-exported from notebooks/05_horizon_monte_carlo_luck_test.ipynb.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


class MonteCarloConfig(BaseModel):
    n_simulations: int = Field(default=10_000, ge=100, le=200_000)
    seed: int = Field(default=42)
    alpha_threshold: float = Field(default=0.05, gt=0.0, lt=0.5)
    risk_free_rate_annual: float = Field(default=0.045, ge=0.0, le=0.25)
    commission_bps: float = Field(default=15.0, ge=0.0, le=500.0)
    vat_rate: float = Field(default=0.07, ge=0.0, le=0.30)
    slippage_bps: float = Field(default=5.0, ge=0.0, le=500.0)
    cg_tax_rate: float = Field(default=0.15, ge=0.0, le=0.50)
    short_term_tax_rate: float = Field(default=0.20, ge=0.0, le=0.50)
    cash_yield_annual: float = Field(default=0.0, ge=0.0, le=0.15)
    match_player_cardinality: bool = True
    match_player_cash_buffer: bool = True
    dirichlet_concentration: float = Field(default=1.5, gt=0.1)


class RiskMetrics(BaseModel):
    label: str
    total_return_pct: float
    cagr_pct: float
    annualized_vol_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown_pct: float
    calmar_ratio: float
    final_nav: float


class RoundRegimeCheck(BaseModel):
    round_number: int
    start_date: str
    end_date: str
    player_return_pct: float
    mc_median_return_pct: float
    mc_p95_return_pct: float
    round_percentile: float
    beat_median: bool


class MonteCarloVerdict(BaseModel):
    schema_version: str = "1.1.0"
    generated_at_utc: str
    session_id: str
    player_name: str
    difficulty: str
    start_date: str
    end_date: str
    horizon_trading_days: int
    n_simulations: int
    config: MonteCarloConfig
    player_active: RiskMetrics
    player_shadow_do_nothing: RiskMetrics
    equal_weight_deck: RiskMetrics
    passive_benchmark: Optional[RiskMetrics] = None
    mc_mean_return_pct: float
    mc_median_return_pct: float
    mc_std_return_pct: float
    mc_p05_return_pct: float
    mc_p25_return_pct: float
    mc_p75_return_pct: float
    mc_p95_return_pct: float
    mc_p99_return_pct: float
    mc_median_sharpe: float
    mc_p95_sharpe: float
    return_percentile: float
    return_p_value: float
    return_z_score: float
    sharpe_percentile: float
    sharpe_p_value: float
    active_vs_shadow_spread_pct: float
    passed_top_5pct_return_gate: bool
    passed_top_5pct_sharpe_gate: bool
    passed_strict_skill_gate: bool
    skill_grade: str
    verdict_headline: str
    statistical_interpretation: str
    round_checks: List[RoundRegimeCheck]
    identities_masked: bool = True


def _resolve_trading_index(index: pd.DatetimeIndex, date_str: str) -> int:
    target = pd.Timestamp(date_str)
    pos = index.searchsorted(target, side="left")
    return int(min(max(pos, 0), len(index) - 1))


def _midrank_percentile(dist: np.ndarray, value: float) -> float:
    """Tie-safe percentile rank in [0, 100]: identical distributions return 50.0, not 100.0."""
    below = np.sum(dist < value)
    equal = np.sum(dist == value)
    return float(((below + 0.5 * equal) / max(len(dist), 1)) * 100.0)


def compute_risk_metrics_batch(nav_matrix: np.ndarray, rf_annual: float = 0.045) -> Dict[str, np.ndarray]:
    _, n_days = nav_matrix.shape
    years = max((n_days - 1) / 252.0, 1.0 / 252.0)
    start_nav = nav_matrix[:, 0]
    end_nav = nav_matrix[:, -1]
    total_ret = (end_nav / np.maximum(start_nav, 1e-12)) - 1.0
    cagr = np.power(np.maximum(end_nav / np.maximum(start_nav, 1e-12), 1e-12), 1.0 / years) - 1.0

    daily_ret = (nav_matrix[:, 1:] / np.maximum(nav_matrix[:, :-1], 1e-12)) - 1.0
    rf_daily = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0
    excess = daily_ret - rf_daily

    ann_vol = np.std(daily_ret, axis=1, ddof=1) * np.sqrt(252.0)
    mean_excess_ann = np.mean(excess, axis=1) * 252.0
    sharpe = np.where(ann_vol > 1e-9, mean_excess_ann / ann_vol, 0.0)

    downside = np.minimum(excess, 0.0)
    downside_vol = np.sqrt(np.mean(downside ** 2, axis=1)) * np.sqrt(252.0)
    sortino = np.where(downside_vol > 1e-9, mean_excess_ann / downside_vol, 0.0)

    running_max = np.maximum.accumulate(nav_matrix, axis=1)
    drawdowns = (nav_matrix / np.maximum(running_max, 1e-12)) - 1.0
    max_dd = np.min(drawdowns, axis=1)
    calmar = np.where(np.abs(max_dd) > 1e-9, cagr / np.abs(max_dd), 0.0)

    return {
        "total_return_pct": total_ret * 100.0,
        "cagr_pct": cagr * 100.0,
        "annualized_vol_pct": ann_vol * 100.0,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown_pct": max_dd * 100.0,
        "calmar_ratio": calmar,
        "final_nav": end_nav,
    }


def _metrics_dict_to_model(label: str, batch: Dict[str, np.ndarray], idx: int = 0) -> RiskMetrics:
    return RiskMetrics(
        label=label,
        total_return_pct=round(float(batch["total_return_pct"][idx]), 4),
        cagr_pct=round(float(batch["cagr_pct"][idx]), 4),
        annualized_vol_pct=round(float(batch["annualized_vol_pct"][idx]), 4),
        sharpe_ratio=round(float(batch["sharpe_ratio"][idx]), 4),
        sortino_ratio=round(float(batch["sortino_ratio"][idx]), 4),
        max_drawdown_pct=round(float(batch["max_drawdown_pct"][idx]), 4),
        calmar_ratio=round(float(batch["calmar_ratio"][idx]), 4),
        final_nav=round(float(batch["final_nav"][idx]), 2),
    )


def simulate_multi_round_paths(
    price_matrix: np.ndarray,
    rebal_indices: List[int],
    target_weights_by_round: np.ndarray,
    initial_capital: float,
    config: MonteCarloConfig,
) -> np.ndarray:
    n_days, n_assets = price_matrix.shape
    _, n_paths, _ = target_weights_by_round.shape
    comm_vat_rate = (config.commission_bps / 10_000.0) * (1.0 + config.vat_rate)
    slip_rate = config.slippage_bps / 10_000.0
    eff_trade_cost_rate = comm_vat_rate + slip_rate
    daily_cash_factor = (1.0 + config.cash_yield_annual) ** (1.0 / 252.0)

    shares = np.zeros((n_paths, n_assets), dtype=np.float64)
    cost_basis_total = np.zeros((n_paths, n_assets), dtype=np.float64)
    avg_entry_day = np.zeros((n_paths, n_assets), dtype=np.float64)
    cash = np.full(n_paths, float(initial_capital), dtype=np.float64)
    nav_history = np.zeros((n_paths, n_days), dtype=np.float64)
    rebal_lookup = {day_idx: r_ord for r_ord, day_idx in enumerate(rebal_indices)}

    for day in range(n_days):
        px = price_matrix[day]
        if day > 0 and config.cash_yield_annual > 0.0:
            cash *= daily_cash_factor
        if day in rebal_lookup:
            r_ord = rebal_lookup[day]
            target_w = target_weights_by_round[r_ord]
            holdings_val = shares * px[None, :]
            pre_nav = cash + np.sum(holdings_val, axis=1)
            desired_val = target_w * pre_nav[:, None]
            delta_val = desired_val - holdings_val

            # 1) Sells first: commission + VAT + slippage + ST/LT capital gains tax
            sell_val = np.maximum(-delta_val, 0.0)
            sell_frac = np.where(holdings_val > 1e-12, np.minimum(sell_val / np.maximum(holdings_val, 1e-12), 1.0), 0.0)
            sold_cost = cost_basis_total * sell_frac
            sell_costs = sell_val * eff_trade_cost_rate
            realized_gain = np.maximum((sell_val - sell_costs) - sold_cost, 0.0)

            held_days = day - avg_entry_day
            eff_tax_rate = np.where(held_days >= 252.0, config.cg_tax_rate, config.short_term_tax_rate)
            tax_due = realized_gain * eff_tax_rate

            shares -= shares * sell_frac
            cost_basis_total -= sold_cost
            cash += np.sum(sell_val - sell_costs - tax_due, axis=1)

            # 2) Buys next
            buy_val = np.maximum(delta_val, 0.0)
            gross_buy_needed = np.sum(buy_val, axis=1) * (1.0 + eff_trade_cost_rate)
            scale = np.where(
                gross_buy_needed > np.maximum(cash, 0.0),
                np.maximum(cash, 0.0) / np.maximum(gross_buy_needed, 1e-12),
                1.0,
            )
            actual_buy_val = buy_val * scale[:, None]
            buy_costs = actual_buy_val * eff_trade_cost_rate
            added_shares = actual_buy_val / np.maximum(px[None, :], 1e-12)

            prev_shares = shares
            new_shares = prev_shares + added_shares
            avg_entry_day = np.where(
                new_shares > 1e-12,
                (prev_shares * avg_entry_day + added_shares * float(day)) / np.maximum(new_shares, 1e-12),
                float(day),
            )
            shares = new_shares
            cost_basis_total += actual_buy_val + buy_costs
            cash -= np.sum(actual_buy_val + buy_costs, axis=1)

        nav_history[:, day] = cash + np.sum(shares * px[None, :], axis=1)
    return nav_history


def generate_random_monkey_weights(
    n_simulations: int,
    n_assets: int,
    player_weights_by_round: np.ndarray,
    config: MonteCarloConfig,
) -> np.ndarray:
    rng = np.random.default_rng(config.seed)
    n_rounds = player_weights_by_round.shape[0]
    mc_weights = np.zeros((n_rounds, n_simulations, n_assets), dtype=np.float64)

    for r in range(n_rounds):
        p_w = player_weights_by_round[r]
        invested_target = float(np.clip(np.sum(p_w), 0.0, 1.0)) if config.match_player_cash_buffer else 1.0
        k_active = int(np.sum(p_w > 1e-9)) if config.match_player_cardinality else max(2, min(4, n_assets))
        k_active = max(1, min(k_active, n_assets))
        if invested_target <= 1e-9:
            continue
        rand_scores = rng.random((n_simulations, n_assets))
        selected_idx = np.argpartition(rand_scores, kth=k_active - 1, axis=1)[:, :k_active]
        raw_w = rng.dirichlet(np.full(k_active, config.dirichlet_concentration), size=n_simulations) * invested_target
        row_idx = np.arange(n_simulations)[:, None]
        mc_weights[r, row_idx, selected_idx] = raw_w
    return mc_weights


def run_monte_carlo_skill_test(
    horizon_prices: pd.DataFrame,
    round_schedule: List[dict],
    session_meta: dict,
    initial_capital: float = 100_000.0,
    benchmark_series: Optional[pd.Series] = None,
    config: Optional[MonteCarloConfig] = None,
) -> Tuple[MonteCarloVerdict, Dict[str, Any]]:
    cfg = config or MonteCarloConfig()
    card_ids = list(horizon_prices.columns)
    n_assets = len(card_ids)
    cid_to_col = {cid: i for i, cid in enumerate(card_ids)}
    price_matrix = horizon_prices.to_numpy(dtype=np.float64)
    rebal_indices = [_resolve_trading_index(horizon_prices.index, r["date"]) for r in round_schedule]

    player_w_rounds = np.zeros((len(round_schedule), n_assets), dtype=np.float64)
    for r_idx, r in enumerate(round_schedule):
        for cid, w in r["weights"].items():
            if cid in cid_to_col:
                player_w_rounds[r_idx, cid_to_col[cid]] = float(w)

    if float(np.sum(player_w_rounds)) <= 1e-9:
        raise ValueError(
            "Player weight matrix is all zeros! Check that round_schedule card_ids match horizon_prices columns "
            f"(available columns: {card_ids}, sample round weights: {round_schedule[0] if round_schedule else {}})."
        )

    player_nav = simulate_multi_round_paths(price_matrix, rebal_indices, player_w_rounds[:, None, :], initial_capital, cfg)
    shadow_nav = simulate_multi_round_paths(price_matrix, [rebal_indices[0]], player_w_rounds[0:1, None, :], initial_capital, cfg)
    eq_w = np.full((1, 1, n_assets), 1.0 / n_assets, dtype=np.float64)
    eq_nav = simulate_multi_round_paths(price_matrix, [rebal_indices[0]], eq_w, initial_capital, cfg)

    mc_weights = generate_random_monkey_weights(cfg.n_simulations, n_assets, player_w_rounds, cfg)
    mc_nav = simulate_multi_round_paths(price_matrix, rebal_indices, mc_weights, initial_capital, cfg)

    player_stats = compute_risk_metrics_batch(player_nav, cfg.risk_free_rate_annual)
    shadow_stats = compute_risk_metrics_batch(shadow_nav, cfg.risk_free_rate_annual)
    eq_stats = compute_risk_metrics_batch(eq_nav, cfg.risk_free_rate_annual)
    mc_stats = compute_risk_metrics_batch(mc_nav, cfg.risk_free_rate_annual)

    bmk_metric = None
    bmk_nav_arr = None
    if benchmark_series is not None and len(benchmark_series) == len(horizon_prices):
        bmk_px = benchmark_series.to_numpy(dtype=np.float64)
        bmk_nav_arr = (initial_capital * (bmk_px / max(bmk_px[0], 1e-12)))[None, :]
        bmk_stats = compute_risk_metrics_batch(bmk_nav_arr, cfg.risk_free_rate_annual)
        bmk_metric = _metrics_dict_to_model("Passive Index Benchmark", bmk_stats, 0)

    p_ret = float(player_stats["total_return_pct"][0])
    p_sharpe = float(player_stats["sharpe_ratio"][0])
    mc_rets = mc_stats["total_return_pct"]
    mc_sharpes = mc_stats["sharpe_ratio"]

    mc_mean = float(np.mean(mc_rets))
    mc_std = float(np.std(mc_rets, ddof=1))
    if mc_std <= 1e-9:
        raise ValueError("Degenerate Monte Carlo distribution (std=0). Verify invested weights and price data variance.")

    ret_p_val = float((1 + np.sum(mc_rets >= p_ret)) / (cfg.n_simulations + 1))
    sharpe_p_val = float((1 + np.sum(mc_sharpes >= p_sharpe)) / (cfg.n_simulations + 1))
    ret_pctile = _midrank_percentile(mc_rets, p_ret)
    sharpe_pctile = _midrank_percentile(mc_sharpes, p_sharpe)

    ret_z = (p_ret - mc_mean) / mc_std
    q05, q25, q50, q75, q95, q99 = [float(x) for x in np.percentile(mc_rets, [5, 25, 50, 75, 95, 99])]
    sh_q50, sh_q95 = [float(x) for x in np.percentile(mc_sharpes, [50, 95])]

    passed_ret_gate = ret_p_val < cfg.alpha_threshold
    passed_sharpe_gate = sharpe_p_val < cfg.alpha_threshold
    passed_strict = passed_ret_gate and passed_sharpe_gate

    round_checks = []
    n_days = len(horizon_prices)
    for r_i, start_idx in enumerate(rebal_indices):
        end_idx = rebal_indices[r_i + 1] if (r_i + 1 < len(rebal_indices)) else (n_days - 1)
        p_step = ((player_nav[0, end_idx] / max(player_nav[0, start_idx], 1e-12)) - 1.0) * 100.0
        mc_step = ((mc_nav[:, end_idx] / np.maximum(mc_nav[:, start_idx], 1e-12)) - 1.0) * 100.0
        round_checks.append(
            RoundRegimeCheck(
                round_number=r_i + 1,
                start_date=horizon_prices.index[start_idx].strftime("%Y-%m-%d"),
                end_date=horizon_prices.index[end_idx].strftime("%Y-%m-%d"),
                player_return_pct=round(float(p_step), 2),
                mc_median_return_pct=round(float(np.median(mc_step)), 2),
                mc_p95_return_pct=round(float(np.percentile(mc_step, 95)), 2),
                round_percentile=round(_midrank_percentile(mc_step, float(p_step)), 2),
                beat_median=bool(p_step > float(np.median(mc_step))),
            )
        )

    active_vs_shadow = p_ret - float(shadow_stats["total_return_pct"][0])
    if passed_strict:
        grade = "S — Statistically Significant Skill (Top 5% Return & Sharpe)"
        headline = "PASSED TOP 5% SKILL GATE: Outperformance is statistically unlikely by chance."
    elif passed_ret_gate:
        grade = "A — Top 5% Raw Return (Risk-Adjusted Caution)"
        headline = "PASSED RETURN GATE ONLY: Top 5% return, but volatility kept Sharpe below Top 5%."
    elif ret_pctile >= 75.0:
        grade = "B — Upper Quartile (Promising Edge, Not Yet Significant)"
        headline = "UPPER QUARTILE: Beat 75%+ of random portfolios, short of strict p < 0.05 proof."
    elif ret_pctile >= 45.0:
        grade = "C — Random Parity (Indistinguishable from Dartboard)"
        headline = "LUCK PARITY: Performance sits within the core random distribution."
    else:
        grade = "D — Below Random Median (Negative Active Alpha)"
        headline = "UNDERPERFORMED MONKEY MEDIAN: Random allocation or buy-and-hold beat active picks."

    interp = (
        f"Across {cfg.n_simulations:,} friction-matched random portfolios, your active strategy returned "
        f"{p_ret:+.2f}% (Sharpe {p_sharpe:.2f}), placing at the {ret_pctile:.1f}th percentile "
        f"(p = {ret_p_val:.4f}) against a 95th-percentile skill hurdle of {q95:+.2f}%. "
        f"Compared to your own 'Do Nothing' Round-1 shadow portfolio ({float(shadow_stats['total_return_pct'][0]):+.2f}%), "
        f"active rebalancing contributed {active_vs_shadow:+.2f}% net of commissions, VAT, slippage, and realized taxes."
    )

    verdict = MonteCarloVerdict(
        generated_at_utc=datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        session_id=str(session_meta.get("session_id", "SESSION_01")),
        player_name=str(session_meta.get("player_name", "PM_Candidate")),
        difficulty=str(session_meta.get("difficulty", "easy")),
        start_date=horizon_prices.index[0].strftime("%Y-%m-%d"),
        end_date=horizon_prices.index[-1].strftime("%Y-%m-%d"),
        horizon_trading_days=len(horizon_prices),
        n_simulations=cfg.n_simulations,
        config=cfg,
        player_active=_metrics_dict_to_model("Player Active (Net)", player_stats, 0),
        player_shadow_do_nothing=_metrics_dict_to_model("Do Nothing Shadow", shadow_stats, 0),
        equal_weight_deck=_metrics_dict_to_model("Equal-Weight Deck", eq_stats, 0),
        passive_benchmark=bmk_metric,
        mc_mean_return_pct=round(mc_mean, 4),
        mc_median_return_pct=round(q50, 4),
        mc_std_return_pct=round(mc_std, 4),
        mc_p05_return_pct=round(q05, 4),
        mc_p25_return_pct=round(q25, 4),
        mc_p75_return_pct=round(q75, 4),
        mc_p95_return_pct=round(q95, 4),
        mc_p99_return_pct=round(q99, 4),
        mc_median_sharpe=round(sh_q50, 4),
        mc_p95_sharpe=round(sh_q95, 4),
        return_percentile=round(ret_pctile, 2),
        return_p_value=round(ret_p_val, 5),
        return_z_score=round(ret_z, 3),
        sharpe_percentile=round(sharpe_pctile, 2),
        sharpe_p_value=round(sharpe_p_val, 5),
        active_vs_shadow_spread_pct=round(active_vs_shadow, 4),
        passed_top_5pct_return_gate=passed_ret_gate,
        passed_top_5pct_sharpe_gate=passed_sharpe_gate,
        passed_strict_skill_gate=passed_strict,
        skill_grade=grade,
        verdict_headline=headline,
        statistical_interpretation=interp,
        round_checks=round_checks,
        identities_masked=True,
    )

    artifacts = {
        "dates": horizon_prices.index,
        "player_nav": player_nav[0],
        "shadow_nav": shadow_nav[0],
        "eq_nav": eq_nav[0],
        "bmk_nav": bmk_nav_arr[0] if bmk_nav_arr is not None else None,
        "mc_nav": mc_nav,
        "mc_stats": mc_stats,
    }
    return verdict, artifacts
