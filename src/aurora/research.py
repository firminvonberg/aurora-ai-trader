"""Research-Lauf: Walk-Forward -> Monte Carlo -> Akzeptanzbericht -> Meta-Labeling-Prüfung.

Ergebnisse sind nur so gut wie die Daten. Auf synthetischen Daten haben sie KEINE Aussagekraft.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .backtest.acceptance import evaluate, format_report
from .backtest.engine import Backtester
from .backtest.monte_carlo import bootstrap_r
from .backtest.walk_forward import walk_forward
from .core.config import AuroraConfig
from .intelligence.meta_labeling import MetaLabeler
from .news.event_calendar import EventCalendar
from .strategies.intraday import OpeningRangeBreakout, ORBParams, TrendPullback, VWAPMeanReversion


def default_intraday_strategies():
    return [OpeningRangeBreakout(ORBParams(or_minutes=30)), TrendPullback(), VWAPMeanReversion()]


def run_research(cfg: AuroraConfig, data: dict[str, pd.DataFrame], bar_minutes: float, start_equity: float,
                 train_months: int = 12, test_months: int = 3, calendar: EventCalendar | None = None,
                 out_dir: str | Path = "reports") -> str:
    flat = Backtester.session_flat_fn(cfg, bar_minutes=bar_minutes)
    wf = walk_forward(cfg, data, default_intraday_strategies, train=pd.DateOffset(months=train_months),
                      test=pd.DateOffset(months=test_months), start_equity=start_equity, flat_fn=flat,
                      manager_kwargs={"calendar": calendar} if calendar else None)
    oos = wf.oos_trades()
    lines = ["# AURORA Research-Bericht", "",
             f"Instrumente: {', '.join(data)} | Bars: {bar_minutes} Min | Kapital: {start_equity:.0f} | "
             f"Fenster: {len(wf.windows)} (Training {train_months} M, Test {test_months} M)", ""]
    summary = wf.summary()
    lines += ["## Out-of-Sample gesamt", "", "```", *(f"{k}: {v}" for k, v in summary.items()), "```", ""]
    if oos.empty:
        lines.append("Keine OOS-Trades. Häufigste Gründe: Kostenfilter (Stops zu eng), Regime, Positionsgröße < 1.")
    else:
        for strat, g in oos.groupby("strategy"):
            mc = bootstrap_r(g["r_multiple"], cfg.risk.risk_per_trade, n_paths=5000, kill_dd=cfg.risk.kill_switch_drawdown)
            share = _window_share(wf, strat)
            crits = evaluate(g, share, mc, cfg.risk.kill_switch_drawdown)
            lines += [f"## {strat}", "", "```", format_report(strat, crits), "```", ""]
        feats = wf.oos_features()
        ml = MetaLabeler()
        rep = ml.validate(feats) if not feats.empty else None
        lines += ["## Meta-Labeling", ""]
        if rep is None:
            lines.append("Keine Daten.")
        else:
            lines.append(f"Brier Modell {rep.brier_model:.4f} vs. Baseline {rep.brier_baseline:.4f}; "
                         f"mittlerer R alle {rep.mean_r_all:.3f} vs. gefiltert {rep.mean_r_filtered:.3f}; "
                         f"besser in {rep.folds_better}/{rep.n_folds} Folds; behält {rep.keep_share:.0%} der Signale. "
                         f"Freigabe: {'JA' if rep.accepted else 'NEIN'}. {' '.join(rep.notes)}")
    report = "\n".join(lines)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "research_report.md").write_text(report, encoding="utf-8")
    if not oos.empty:
        oos.to_csv(out / "oos_trades.csv", index=False)
    return report


def _window_share(wf, strat: str) -> float:
    vals = []
    for w in wf.windows:
        t = w.test.trades_frame()
        t = t[t.strategy == strat]
        if not t.empty:
            vals.append(t.pnl.sum() > 0)
    return sum(vals) / len(vals) if vals else 0.0
