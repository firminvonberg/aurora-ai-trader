"""Performance-Kennzahlen (netto nach Kosten)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    peak = equity.cummax()
    return float((1 - equity / peak).max())


def compute_metrics(trades: pd.DataFrame, equity: pd.Series, periods_per_year: int = 252) -> dict:
    m: dict = {"trades": int(len(trades))}
    if len(trades):
        r = trades["r_multiple"]
        pnl = trades["pnl"]
        wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
        m.update(
            expectancy_r=float(r.mean()),
            hit_rate=float((pnl > 0).mean()),
            avg_win=float(wins.mean()) if len(wins) else 0.0,
            avg_loss=float(losses.mean()) if len(losses) else 0.0,
            profit_factor=float(wins.sum() / -losses.sum()) if losses.sum() < 0 else math.inf,
            net_pnl=float(pnl.sum()),
            total_costs=float(trades["costs"].sum()),
        )
    m["max_drawdown"] = max_drawdown(equity)
    if len(equity) > 1:
        daily = equity.resample("1D").last().dropna()
        rets = daily.pct_change().dropna()
        if len(rets) > 1 and rets.std() > 0:
            m["sharpe"] = float(rets.mean() / rets.std() * np.sqrt(periods_per_year))
            downside = rets[rets < 0]
            dd = np.sqrt((downside**2).mean()) if len(downside) else 0.0
            m["sortino"] = float(rets.mean() / dd * np.sqrt(periods_per_year)) if dd > 0 else math.inf
        m["return"] = float(equity.iloc[-1] / equity.iloc[0] - 1)
    return m
