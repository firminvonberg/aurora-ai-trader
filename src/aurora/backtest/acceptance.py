"""Akzeptanzkriterien vor Paper-Freigabe einer Strategie (Abschnitt 7)."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .monte_carlo import MonteCarloResult


@dataclass
class Criterion:
    name: str
    value: float | None
    threshold: str
    passed: bool


def evaluate(oos: pd.DataFrame, window_positive_share: float, mc: MonteCarloResult | None, kill_dd: float = 0.12,
             random_entry_pvalue: float | None = None) -> list[Criterion]:
    out: list[Criterion] = []
    n = len(oos)
    exp_r = float(oos["r_multiple"].mean()) if n else None
    out.append(Criterion("Netto-E[R] je Trade (OOS)", exp_r, ">= 0,08 R", exp_r is not None and exp_r >= 0.08))
    out.append(Criterion("Anzahl OOS-Trades", n, ">= 200", n >= 200))
    if n:
        wins, losses = oos.loc[oos.pnl > 0, "pnl"].sum(), -oos.loc[oos.pnl <= 0, "pnl"].sum()
        pf = float(wins / losses) if losses > 0 else float("inf")
    else:
        pf = None
    out.append(Criterion("Profit Factor netto", pf, ">= 1,2", pf is not None and pf >= 1.2))
    out.append(Criterion("Walk-Forward-Fenster positiv", window_positive_share, ">= 60 %", window_positive_share >= 0.6))
    if n and "cost_r" in oos and oos["cost_r"].notna().any():
        doubled = float((oos["r_multiple"] - oos["cost_r"].fillna(0)).mean())
    else:
        doubled = None
    out.append(Criterion("E[R] mit doppelten Kosten", doubled, ">= 0", doubled is not None and doubled >= 0))
    if mc is not None:
        out.append(Criterion("95-%-Monte-Carlo-Drawdown", mc.dd_p95, f"<= {kill_dd:.0%}", mc.dd_p95 <= kill_dd))
    if random_entry_pvalue is not None:
        out.append(Criterion("Besser als Zufallseinstiege (p)", random_entry_pvalue, "< 0,05", random_entry_pvalue < 0.05))
    if n:
        by_year = oos.groupby(pd.to_datetime(oos["exit_ts"], utc=True).dt.year)["pnl"].sum()
        total = by_year[by_year > 0].sum()
        share = float(by_year.max() / total) if total > 0 else None
        out.append(Criterion("Größter Jahresanteil am Gewinn", share, "<= 50 %", share is not None and share <= 0.5))
    return out


def format_report(name: str, crits: list[Criterion]) -> str:
    lines = [f"Akzeptanzbericht: {name}", ""]
    for c in crits:
        v = "–" if c.value is None else (f"{c.value:.3f}" if isinstance(c.value, float) else str(c.value))
        lines.append(f"[{'OK ' if c.passed else 'NEIN'}] {c.name}: {v} (Schwelle {c.threshold})")
    verdict = "BESTANDEN" if crits and all(c.passed for c in crits) else "NICHT bestanden"
    lines += ["", f"Ergebnis: {verdict}"]
    return "\n".join(lines)
