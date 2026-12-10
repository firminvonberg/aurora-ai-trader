"""Walk-Forward-Validierung mit Embargo (Abschnitt 7).

Ablauf je Fenster:
1. Trainingsfenster: Strategien laufen mit allen Risiko-/Kostenlimits, aber ohne E[R]-Schwelle
   (`research_skip_expectancy`). Daraus werden p0 und Brutto-E[R] je Strategie geschätzt.
2. Embargo: `embargo` Zeit zwischen Training und Test wird verworfen.
3. Testfenster: Strategien laufen mit voller Risk Engine und den Baselines aus Schritt 1.
Alle Testfenster aneinandergehängt ergeben das Out-of-Sample-Ergebnis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from ..core.config import AuroraConfig
from ..strategies.base import Strategy
from ..strategies.manager import Baseline, StrategyManager, baselines_from_trades
from .engine import Backtester, BacktestResult
from .metrics import compute_metrics


@dataclass
class WindowResult:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    baselines: dict[tuple[str, str], Baseline]
    test: BacktestResult


@dataclass
class WalkForwardResult:
    windows: list[WindowResult] = field(default_factory=list)
    start_equity: float = 5000.0

    def oos_trades(self) -> pd.DataFrame:
        frames = [w.test.trades_frame().assign(window=i) for i, w in enumerate(self.windows)]
        frames = [f for f in frames if not f.empty]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def oos_features(self) -> pd.DataFrame:
        frames = [w.test.features_frame() for w in self.windows]
        frames = [f for f in frames if not f.empty]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def window_returns(self) -> list[float]:
        return [float(w.test.trades_frame()["pnl"].sum()) for w in self.windows]

    def chained_equity(self, start_equity: float) -> pd.Series:
        """OOS-Kapitalkurve: Testfenster werden über die realisierten Gewinne verkettet."""
        parts, offset = [], 0.0
        for w in self.windows:
            eq = w.test.equity
            if eq.empty:
                continue
            parts.append(eq - eq.iloc[0] + start_equity + offset)
            offset += float(eq.iloc[-1] - eq.iloc[0])
        return pd.concat(parts) if parts else pd.Series(dtype=float)

    def summary(self) -> dict:
        t = self.oos_trades()
        start = self.start_equity
        eq = self.chained_equity(start)
        m = compute_metrics(t, eq) if not t.empty else {"trades": 0}
        rets = self.window_returns()
        m["windows"] = len(rets)
        m["windows_positive_share"] = (sum(r > 0 for r in rets) / len(rets)) if rets else 0.0
        return m


def split_windows(index: pd.DatetimeIndex, train: pd.DateOffset, test: pd.DateOffset,
                  embargo: pd.Timedelta = pd.Timedelta(days=1)) -> list[tuple[pd.Timestamp, ...]]:
    start, end = index.min(), index.max()
    out = []
    t0 = start
    while True:
        train_end = t0 + train
        test_start = train_end + embargo
        test_end = test_start + test
        if test_start >= end:
            break
        out.append((t0, train_end, test_start, min(test_end, end + pd.Timedelta(seconds=1))))
        t0 = t0 + test
    return out


def walk_forward(
    config: AuroraConfig,
    data: dict[str, pd.DataFrame],
    strategy_factory: Callable[[], list[Strategy]],
    train: pd.DateOffset = pd.DateOffset(months=12),
    test: pd.DateOffset = pd.DateOffset(months=3),
    embargo: pd.Timedelta = pd.Timedelta(days=1),
    start_equity: float = 5000.0,
    manager_kwargs: dict | None = None,
    flat_fn=None,
    warmup_bars: int = 50,
    min_baseline_trades: int = 30,
) -> WalkForwardResult:
    """`strategy_factory` muss bei jedem Aufruf frische Strategie-Instanzen liefern (kein Zustand
    aus dem Training darf ins Testfenster gelangen)."""
    all_idx = pd.DatetimeIndex(sorted(set().union(*[d.index for d in data.values()])))
    res = WalkForwardResult(start_equity=start_equity)
    for tr0, tr1, te0, te1 in split_windows(all_idx, train, test, embargo):
        train_data = {k: d[(d.index >= tr0) & (d.index < tr1)] for k, d in data.items()}
        train_data = {k: d for k, d in train_data.items() if len(d) > warmup_bars}
        mgr = StrategyManager(config, strategy_factory(), **(manager_kwargs or {}))
        tr_res = Backtester(config, manager=mgr, start_equity=start_equity, force_flat_fn=flat_fn,
                            warmup_bars=warmup_bars, research_skip_expectancy=True).run(train_data) if train_data else None
        baselines = baselines_from_trades(tr_res.trades_frame(), min_baseline_trades) if tr_res else {}

        # Testdaten inkl. Vorlauf für Indikatoren, Signale aber erst ab te0
        lookback_start = te0 - (tr1 - tr0)
        test_data = {k: d[(d.index >= lookback_start) & (d.index < te1)] for k, d in data.items()}
        mgr_t = StrategyManager(config, strategy_factory(), baselines=baselines, **(manager_kwargs or {}))
        gate = _StartGate(te0)
        bt = Backtester(config, manager=mgr_t, start_equity=start_equity,
                        force_flat_fn=gate.wrap(flat_fn), warmup_bars=warmup_bars)
        te_res = bt.run(test_data)
        te_res.equity = te_res.equity[te_res.equity.index >= te0]
        res.windows.append(WindowResult(tr0, tr1, te0, te1, baselines, te_res))
    return res


class _StartGate:
    """Unterdrückt neue Signale vor Beginn des Testfensters (Vorlauf nur für Indikatoren)."""

    def __init__(self, start: pd.Timestamp):
        self.start = start

    def wrap(self, flat_fn):
        def fn(inst, ts):
            if ts < self.start:
                return True
            return flat_fn(inst, ts) if flat_fn else False
        return fn
