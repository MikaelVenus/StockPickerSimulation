from typing import Dict, List, Optional
import pandas as pd
from pydantic import BaseModel, Field


class FrictionConfig(BaseModel):
    initial_cash: float = Field(default=100_000.0, gt=0)
    commission_rate: float = Field(default=0.0015, ge=0.0)
    min_commission_usd: float = Field(default=1.0, ge=0.0)
    platform_vat_rate: float = Field(default=0.07, ge=0.0)
    slippage_bps: float = Field(default=5.0, ge=0.0)
    short_term_tax_rate: float = Field(default=0.20, ge=0.0)
    long_term_tax_rate: float = Field(default=0.15, ge=0.0)


class TaxLot(BaseModel):
    ticker: str
    shares: float
    cost_basis_per_share: float
    purchase_date: str


def compute_net_return_pct(ending_equity: float, initial_cash: float) -> float:
    return round((ending_equity / initial_cash - 1.0) * 100.0, 2)
