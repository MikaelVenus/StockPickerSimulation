from typing import Dict, List
import numpy as np
import pandas as pd


def run_monte_carlo_luck_test(
    tickers: List[str],
    price_map: Dict[str, pd.Series],
    start_dt: str,
    end_dt: str,
    n_sims: int = 1000,
    k_picks: int = 4,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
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
    return {
        "simulations": sims,
        "median_pct": round(float(np.median(sims)), 2),
        "top_5_threshold_pct": round(float(np.percentile(sims, 95)), 2),
    }
