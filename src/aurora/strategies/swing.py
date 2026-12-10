"""E3: Swing-Trendfolge auf Tagesbars (Donchian-Ausbruch mit Trendfilter).

Grundlage: Time-Series-Momentum (Moskowitz, Ooi, Pedersen 2012). Kein festes Ziel,
Ausstieg über ATR-Trailing-Stop. Große Stops -> niedrige Kosten pro R.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..core.types import Engine, EntryType, Side, Signal
from ..intelligence.technical_analysis import daily_features
from .base import Strategy


@dataclass
class SwingParams:
    stop_atr: float = 3.0
    use_trend_filter: bool = True


class DonchianTrend(Strategy):
    name = "E3_DONCHIAN"
    engine = Engine.E3_SWING_TREND
    timeframe = "daily"

    def __init__(self, params: SwingParams | None = None):
        self.p = params or SwingParams()
        self.features: dict[str, pd.DataFrame] = {}
        self.specs = {}

    def prepare(self, instrument, spec, bars, features):
        self.features[instrument] = daily_features(bars)
        self.specs[instrument] = spec

    def generate_signals(self, instrument, bars):
        f = self.features[instrument].loc[bars.index[-1]]
        if pd.isna(f["donchian_high"]) or not f["atr"] > 0:
            return []
        close = bars["close"].iloc[-1]
        tick = self.specs[instrument].tick_size
        out = []
        trend_up = not self.p.use_trend_filter or (not pd.isna(f["ema_slow"]) and f["ema_fast"] > f["ema_slow"])
        trend_dn = not self.p.use_trend_filter or (not pd.isna(f["ema_slow"]) and f["ema_fast"] < f["ema_slow"])
        if close > f["donchian_high"] and trend_up:
            side = Side.LONG
        elif close < f["donchian_low"] and trend_dn:
            side = Side.SHORT
        else:
            return out
        entry = round(round(close / tick) * tick, 10)
        stop = round(round((entry - side.sign * self.p.stop_atr * f["atr"]) / tick) * tick, 10)
        out.append(Signal(instrument, side, entry, stop, None, self.name, self.engine, EntryType.LIMIT,
                          ts=bars.index[-1], reason="55-Tage-Ausbruch mit Trendfilter",
                          features={k: (None if pd.isna(v) else float(v)) for k, v in f.items()}))
        return out
