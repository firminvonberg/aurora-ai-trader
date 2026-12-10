"""Strategy Manager: verbindet Features, Regime, Event-Blackouts und Baselines.

Er entscheidet NICHT über Mengen. Er liefert der Risk Engine den Kontext
(Regime passend? Stress? Blackout? historische Trefferquote?).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

import pandas as pd

from ..core.config import AuroraConfig
from ..core.types import InstrumentSpec
from ..intelligence.market_regime import ACTIVATION, Regime, RegimeParams, classify
from ..intelligence.technical_analysis import compute_features
from ..news.event_calendar import EventCalendar
from ..risk.risk_engine import MarketContext
from .base import Strategy


@dataclass
class Baseline:
    probability: float | None = None   # Trefferquote (Ziel vor Stop) im Trainingsfenster
    expected_r: float | None = None    # mittleres Brutto-R im Trainingsfenster
    n: int = 0


@dataclass
class StrategyManager:
    config: AuroraConfig
    strategies: list[Strategy]
    regime_params: RegimeParams = field(default_factory=RegimeParams)
    calendar: EventCalendar | None = None
    baselines: dict[tuple[str, str], Baseline] = field(default_factory=dict)
    use_regime_filter: bool = True
    features: dict[str, pd.DataFrame] = field(default_factory=dict)
    regimes: dict[str, pd.Series] = field(default_factory=dict)

    def prepare(self, instrument: str, bars: pd.DataFrame) -> None:
        spec: InstrumentSpec = self.config.instrument(instrument)
        feats = compute_features(bars, spec)
        self.features[instrument] = feats
        self.regimes[instrument] = classify(feats, self.regime_params)
        for s in self.strategies:
            s.prepare(instrument, spec, bars, feats)

    def regime(self, instrument: str, ts) -> Regime:
        r = self.regimes.get(instrument)
        if r is None or ts not in r.index:
            return Regime.UNKNOWN
        return r.loc[ts]

    def context(self, instrument: str, history: pd.DataFrame, strategy: Strategy) -> MarketContext:
        ts = history.index[-1]
        price = float(history["close"].iloc[-1])
        reg = self.regime(instrument, ts)
        if self.use_regime_filter and strategy.timeframe == "intraday":
            regime_ok = reg in ACTIVATION.get(strategy.engine.value, set())
            stress = reg is Regime.STRESS
            high_vol = reg in (Regime.TREND_VOLATILE, Regime.RANGE_VOLATILE)
        else:
            regime_ok, stress, high_vol = True, False, False
        blackout = None
        if self.calendar is not None:
            ev = self.calendar.blackout(ts, instrument, horizon=timedelta(minutes=5))
            blackout = ev.name if ev else None
        base = self.baselines.get((strategy.name, instrument)) or self.baselines.get((strategy.name, "*"))
        return MarketContext(
            price=price, regime_ok=regime_ok, high_volatility=high_vol, stress=stress,
            # Mit Trainings-Baseline wird der gemessene Brutto-E[R] genutzt (enthält Teilverkauf/Trailing);
            # p0 dient dann nur der Dokumentation.
            baseline_probability=None if base else strategy.baseline_probability(instrument),
            baseline_expected_r=base.expected_r if base else None,
            blackout=blackout,
        )


def baselines_from_trades(trades: pd.DataFrame, min_trades: int = 30) -> dict[tuple[str, str], Baseline]:
    """Schätzt p0 und Brutto-E[R] je Strategie aus Trainings-Trades (alle Instrumente gepoolt).

    Brutto-R = netto-R + Gebühren in R. Die Slippage steckt weiterhin in den Preisen und wird von der
    Risk Engine über c_R ein zweites Mal abgezogen: bewusst konservativ.
    """
    out: dict[tuple[str, str], Baseline] = {}
    if trades.empty:
        return out
    for strat, g in trades.groupby("strategy"):
        if len(g) < min_trades:
            continue
        gross_r = (g["pnl"] + g["costs"]) / g["initial_risk"]
        p = float((g["exit_reason"] == "TARGET").mean()) if (g["exit_reason"] == "TARGET").any() else float((g["pnl"] > 0).mean())
        out[(strat, "*")] = Baseline(probability=p, expected_r=float(gross_r.mean()), n=len(g))
    return out
