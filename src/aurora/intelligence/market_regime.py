"""Regime-Erkennung (regelbasiert, Abschnitt 2/M4).

Zustände:
- TREND_CALM      Trend (ADX hoch, EMA-Steigung deutlich), normale Volatilität
- TREND_VOLATILE  Trend bei erhöhter Volatilität
- RANGE_CALM      kein Trend, ruhig
- RANGE_VOLATILE  kein Trend, unruhig (kein Handel für Intraday-Motoren)
- STRESS          Volatilitätsperzentil > 90 % oder Session-Bewegung > 2 Tages-ATR

Ein Wechsel wird erst nach `confirm_bars` aufeinanderfolgenden Bars übernommen
(STRESS sofort). Ein HMM kann später als Vergleich daneben laufen.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import pandas as pd


class Regime(str, Enum):
    TREND_CALM = "TREND_CALM"
    TREND_VOLATILE = "TREND_VOLATILE"
    RANGE_CALM = "RANGE_CALM"
    RANGE_VOLATILE = "RANGE_VOLATILE"
    STRESS = "STRESS"
    UNKNOWN = "UNKNOWN"


@dataclass
class RegimeParams:
    adx_trend: float = 22.0
    slope_trend: float = 0.05      # EMA-Steigung in ATR pro Bar
    vol_high_pct: float = 0.70
    vol_stress_pct: float = 0.90
    stress_move_atr: float = 2.0   # Session-Bewegung in Tages-ATR (falls verfügbar)
    confirm_bars: int = 3


def raw_regime(row: pd.Series, p: RegimeParams) -> Regime:
    adx, slope, pct = row.get("adx"), row.get("ema_slope_atr"), row.get("atr_pct")
    if pd.isna(adx) or pd.isna(slope):
        return Regime.UNKNOWN
    pct = 0.5 if pd.isna(pct) else pct
    if pct >= p.vol_stress_pct or row.get("session_move_atr", 0) >= p.stress_move_atr:
        return Regime.STRESS
    trend = adx >= p.adx_trend and abs(slope) >= p.slope_trend
    volatile = pct >= p.vol_high_pct
    if trend:
        return Regime.TREND_VOLATILE if volatile else Regime.TREND_CALM
    return Regime.RANGE_VOLATILE if volatile else Regime.RANGE_CALM


def classify(features: pd.DataFrame, params: RegimeParams | None = None) -> pd.Series:
    """Bestätigtes Regime je Bar (nur Vergangenheitsdaten)."""
    p = params or RegimeParams()
    raw = [raw_regime(r, p) for _, r in features.iterrows()]
    confirmed: list[Regime] = []
    current, candidate, count = Regime.UNKNOWN, None, 0
    for r in raw:
        if r is Regime.STRESS:
            current, candidate, count = r, None, 0
        elif r != current:
            if r == candidate:
                count += 1
            else:
                candidate, count = r, 1
            if count >= p.confirm_bars or current is Regime.UNKNOWN:
                current, candidate, count = r, None, 0
        else:
            candidate, count = None, 0
        confirmed.append(current)
    return pd.Series(confirmed, index=features.index, name="regime")


# Welche Motoren in welchem Regime aktiv sind (Strategy-Manager-Matrix)
ACTIVATION: dict[str, set[Regime]] = {
    "E1_MOMENTUM": {Regime.TREND_CALM, Regime.TREND_VOLATILE},
    "E2_MEAN_REVERSION": {Regime.RANGE_CALM},
    "E3_SWING_TREND": {Regime.TREND_CALM, Regime.TREND_VOLATILE, Regime.RANGE_CALM, Regime.RANGE_VOLATILE},
}
