"""Intraday-Strategien: E1 (Opening-Range-Breakout, Trend-Pullback) und E2 (Mean Reversion).

Alle Einstiege sind standardmäßig passive Limit-Orders zum Schlusskurs der Signal-Bar
(Hebel 1: Kosten senken). Stops strukturell, begrenzt auf 1–2,5 ATR.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..core.types import Engine, EntryType, InstrumentSpec, Side, Signal
from ..intelligence.technical_analysis import FEATURE_COLUMNS
from .base import Strategy


def _snap(f: pd.Series) -> dict:
    return {k: (None if pd.isna(f.get(k)) else float(f.get(k))) for k in FEATURE_COLUMNS}


def _round_tick(price: float, tick: float) -> float:
    return round(round(price / tick) * tick, 10)


def _bounded_stop(entry: float, structural: float | None, atr: float, side: Side, k: float,
                  lo: float = 1.0, hi: float = 2.5) -> float:
    """Strukturstop, wenn innerhalb [lo, hi] ATR, sonst k*ATR."""
    if structural is not None and not pd.isna(structural):
        dist = (entry - structural) * side.sign
        if lo * atr <= dist <= hi * atr:
            return structural
    return entry - side.sign * k * atr


class _IntradayBase(Strategy):
    timeframe = "intraday"

    def __init__(self) -> None:
        self.features: dict[str, pd.DataFrame] = {}
        self.specs: dict[str, InstrumentSpec] = {}
        self._fired: set[tuple] = set()

    def prepare(self, instrument, spec, bars, features):
        self.features[instrument] = features
        self.specs[instrument] = spec

    def _row(self, instrument: str, bars: pd.DataFrame) -> pd.Series | None:
        f = self.features.get(instrument)
        if f is None:
            return None
        ts = bars.index[-1]
        return f.loc[ts] if ts in f.index else None

    def _once(self, key: tuple) -> bool:
        if key in self._fired:
            return False
        self._fired.add(key)
        return True

    def _session_minutes_left(self, instrument: str, f: pd.Series) -> float:
        spec = self.specs[instrument]
        oh, om = map(int, spec.session_open.split(":"))
        ch, cm = map(int, spec.session_close.split(":"))
        return (ch * 60 + cm) - (oh * 60 + om) - f["minutes_since_open"]


@dataclass
class ORBParams:
    or_minutes: int = 15
    rel_volume_min: float = 1.2
    stop_atr: float = 1.5
    reward_risk: float = 2.0
    last_entry_minutes: int = 120
    entry_type: EntryType = EntryType.LIMIT


class OpeningRangeBreakout(_IntradayBase):
    """E1a: Ausbruch aus der Opening Range mit erhöhtem relativem Volumen."""

    name = "E1_ORB"
    engine = Engine.E1_MOMENTUM

    def __init__(self, params: ORBParams | None = None):
        super().__init__()
        self.p = params or ORBParams()

    def generate_signals(self, instrument, bars):
        f = self._row(instrument, bars)
        if f is None or len(bars) < 2 or pd.isna(f["or_high"]) or pd.isna(f["atr"]) or f["atr"] <= 0:
            return []
        m = f["minutes_since_open"]
        if not (self.p.or_minutes <= m <= self.p.last_entry_minutes):
            return []
        if not pd.isna(f["rel_volume"]) and f["rel_volume"] < self.p.rel_volume_min:
            return []
        close, prev_close = bars["close"].iloc[-1], bars["close"].iloc[-2]
        tick = self.specs[instrument].tick_size
        out = []
        for side, level, opposite in ((Side.LONG, f["or_high"], f["or_low"]), (Side.SHORT, f["or_low"], f["or_high"])):
            broke = (close - level) * side.sign > 0 and (prev_close - level) * side.sign <= 0
            if not broke or not self._once((instrument, f["session"], side)):
                continue
            entry = _round_tick(close, tick)
            stop = _round_tick(_bounded_stop(entry, opposite, f["atr"], side, self.p.stop_atr), tick)
            target = _round_tick(entry + side.sign * self.p.reward_risk * abs(entry - stop), tick)
            out.append(Signal(instrument, side, entry, stop, target, self.name, self.engine, self.p.entry_type,
                              ts=bars.index[-1], reason=f"Ausbruch Opening Range {level:.2f}", features=_snap(f)))
        return out


@dataclass
class PullbackParams:
    min_slope_atr: float = 0.05
    min_adx: float = 20.0
    touch_atr: float = 0.25
    stop_atr: float = 1.5
    reward_risk: float = 2.0
    min_minutes_left: int = 30


class TrendPullback(_IntradayBase):
    """E1b: Rücksetzer an die EMA(20) im bestätigten Trend."""

    name = "E1_PULLBACK"
    engine = Engine.E1_MOMENTUM

    def __init__(self, params: PullbackParams | None = None):
        super().__init__()
        self.p = params or PullbackParams()

    def generate_signals(self, instrument, bars):
        f = self._row(instrument, bars)
        if f is None or len(bars) < 3 or pd.isna(f["ema_slope_atr"]) or pd.isna(f["adx"]) or not f["atr"] > 0:
            return []
        if f["minutes_since_open"] < 0 or self._session_minutes_left(instrument, f) < self.p.min_minutes_left:
            return []
        if f["adx"] < self.p.min_adx or abs(f["ema_slope_atr"]) < self.p.min_slope_atr:
            return []
        side = Side.LONG if f["ema_slope_atr"] > 0 else Side.SHORT
        ema_v, a = self.features[instrument]["ema"].loc[bars.index[-1]], f["atr"]
        last = bars.iloc[-1]
        prev = bars.iloc[-2]
        if side is Side.LONG:
            touched = last["low"] <= ema_v + self.p.touch_atr * a
            resumed = last["close"] > ema_v and last["close"] > prev["close"]
            structural = bars["low"].iloc[-3:].min() - self.specs[instrument].tick_size
        else:
            touched = last["high"] >= ema_v - self.p.touch_atr * a
            resumed = last["close"] < ema_v and last["close"] < prev["close"]
            structural = bars["high"].iloc[-3:].max() + self.specs[instrument].tick_size
        if not (touched and resumed):
            return []
        tick = self.specs[instrument].tick_size
        entry = _round_tick(last["close"], tick)
        stop = _round_tick(_bounded_stop(entry, structural, a, side, self.p.stop_atr), tick)
        target = _round_tick(entry + side.sign * self.p.reward_risk * abs(entry - stop), tick)
        return [Signal(instrument, side, entry, stop, target, self.name, self.engine, EntryType.LIMIT,
                       ts=bars.index[-1], reason="Pullback an EMA20 im Trend", features=_snap(f))]


@dataclass
class MeanReversionParams:
    entry_dist_atr: float = 2.0
    stop_atr: float = 1.5
    min_reward_risk: float = 1.0
    min_minutes_since_open: int = 30
    min_minutes_left: int = 60


class VWAPMeanReversion(_IntradayBase):
    """E2: Rückkehr zum Session-VWAP nach Überdehnung, nur im ruhigen Seitwärtsregime."""

    name = "E2_VWAP_MR"
    engine = Engine.E2_MEAN_REVERSION

    def __init__(self, params: MeanReversionParams | None = None):
        super().__init__()
        self.p = params or MeanReversionParams()

    def generate_signals(self, instrument, bars):
        f = self._row(instrument, bars)
        if f is None or pd.isna(f["vwap_dist_atr"]) or not f["atr"] > 0:
            return []
        if f["minutes_since_open"] < self.p.min_minutes_since_open or self._session_minutes_left(instrument, f) < self.p.min_minutes_left:
            return []
        d = f["vwap_dist_atr"]
        if abs(d) < self.p.entry_dist_atr:
            return []
        side = Side.LONG if d < 0 else Side.SHORT
        tick = self.specs[instrument].tick_size
        close = bars["close"].iloc[-1]
        vwap = self.features[instrument]["vwap"].loc[bars.index[-1]]
        entry = _round_tick(close, tick)
        stop = _round_tick(entry - side.sign * self.p.stop_atr * f["atr"], tick)
        target = _round_tick(vwap, tick)
        if abs(target - entry) / abs(entry - stop) < self.p.min_reward_risk:
            return []
        if not self._once((instrument, f["session"], side, int(f["minutes_since_open"]) // 60)):
            return []
        return [Signal(instrument, side, entry, stop, target, self.name, self.engine, EntryType.LIMIT,
                       ts=bars.index[-1], reason=f"VWAP-Abstand {d:.2f} ATR", features=_snap(f))]
