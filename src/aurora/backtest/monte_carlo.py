"""Monte-Carlo-Analyse der R-Multiples: Bootstrap von Drawdown und Endkapital."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MonteCarloResult:
    dd_p50: float
    dd_p95: float
    final_p05: float
    final_p50: float
    final_p95: float
    prob_kill: float
    n_paths: int


def bootstrap_r(r_multiples, risk_fraction: float = 0.005, n_paths: int = 10_000, n_trades: int | None = None,
                kill_dd: float = 0.12, seed: int = 42) -> MonteCarloResult:
    """Zieht Trades mit Zurücklegen, wendet konstantes Risiko pro Trade (Compounding) an."""
    r = np.asarray(r_multiples, dtype=float)
    if r.size == 0:
        raise ValueError("Keine Trades für Monte Carlo")
    n = n_trades or r.size
    rng = np.random.default_rng(seed)
    draws = rng.choice(r, size=(n_paths, n), replace=True)
    growth = np.maximum(1.0 + risk_fraction * draws, 1e-9)
    equity = np.cumprod(growth, axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.ones((n_paths, 1)), equity], axis=1), axis=1)[:, 1:]
    dd = (1 - equity / peak).max(axis=1)
    final = equity[:, -1]
    return MonteCarloResult(
        dd_p50=float(np.percentile(dd, 50)), dd_p95=float(np.percentile(dd, 95)),
        final_p05=float(np.percentile(final, 5)), final_p50=float(np.percentile(final, 50)),
        final_p95=float(np.percentile(final, 95)), prob_kill=float((dd >= kill_dd).mean()), n_paths=n_paths,
    )


def permutation_pvalue(strategy_r, random_r, n_perm: int = 5000, seed: int = 7) -> float:
    """Einseitiger Permutationstest: Ist der mittlere R der Strategie größer als der von Zufallseinstiegen?"""
    a, b = np.asarray(strategy_r, float), np.asarray(random_r, float)
    obs = a.mean() - b.mean()
    pooled = np.concatenate([a, b])
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        if pooled[: a.size].mean() - pooled[a.size:].mean() >= obs:
            count += 1
    return (count + 1) / (n_perm + 1)
