"""Technical Intelligence: ein nicht redundantes Feature je Informationsart (Abschnitt 5.1).

| Informationsart      | Feature                                   |
|----------------------|-------------------------------------------|
| Trend/Richtung       | EMA(20)-Steigung, normiert mit ATR        |
| Trendqualität        | ADX(14)                                   |
| Momentum/Überdehnung | Abstand zum Session-VWAP in ATR           |
| Volatilität          | ATR(14) und Perzentil über `vol_lookback` |
| Beteiligung          | Relatives Volumen zur gleichen Uhrzeit    |
| Struktur             | Opening Range, Vortageshoch/-tief         |
| Kalender             | Minuten seit Session-Eröffnung            |

Alle Features nutzen nur Daten bis einschließlich der aktuellen Bar.
"""
from __future__ import annotations

from datetime import time

import numpy as np
import pandas as pd

from ..core.types import InstrumentSpec
from .indicators import atr, ema

FEATURE_COLUMNS = [
    "ema_slope_atr", "adx", "vwap_dist_atr", "atr", "atr_pct", "rel_volume",
    "minutes_since_open", "or_high", "or_low", "prev_high", "prev_low",
]


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    a = 1.0 / period
    tr = pd.concat([df["high"] - df["low"], (df["high"] - df["close"].shift()).abs(),
                    (df["low"] - df["close"].shift()).abs()], axis=1).max(axis=1)
    atr_w = tr.ewm(alpha=a, adjust=False, min_periods=period).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=a, adjust=False, min_periods=period).mean() / atr_w
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=a, adjust=False, min_periods=period).mean() / atr_w
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=a, adjust=False, min_periods=period).mean()


def _hhmm(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def session_labels(index: pd.DatetimeIndex, spec: InstrumentSpec) -> tuple[pd.Series, pd.Series]:
    """Session-Datum und Minuten seit Eröffnung (lokale Börsenzeit)."""
    local = index.tz_convert(spec.session_tz)
    open_t = _hhmm(spec.session_open)
    minutes = (local.hour * 60 + local.minute) - (open_t.hour * 60 + open_t.minute)
    return pd.Series(local.date, index=index), pd.Series(minutes, index=index, dtype=float)


def compute_features(
    df: pd.DataFrame,
    spec: InstrumentSpec,
    opening_range_minutes: int = 15,
    vol_lookback: int = 60 * 78,  # ~60 Handelstage bei 5-Min-Bars (Annahme 78 Bars/Tag)
    rel_volume_days: int = 20,
) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    a = atr(df, 14)
    out["atr"] = a
    e = ema(df["close"], 20)
    out["ema"] = e
    out["ema_slope_atr"] = (e - e.shift(3)) / 3 / a
    out["adx"] = adx(df, 14)
    out["atr_pct"] = a.rolling(vol_lookback, min_periods=min(vol_lookback, 200)).rank(pct=True)

    sess, mins = session_labels(df.index, spec)
    out["session"] = sess
    out["minutes_since_open"] = mins
    in_session = mins >= 0

    # Session-VWAP (Typical Price), Reset je Session-Datum, erst ab Eröffnung
    tp = (df["high"] + df["low"] + df["close"]) / 3
    vol = df["volume"].where(in_session, 0.0)
    cum_pv = (tp * vol).groupby(sess).cumsum()
    cum_v = vol.groupby(sess).cumsum()
    vwap = (cum_pv / cum_v.replace(0, np.nan)).where(in_session)
    out["vwap"] = vwap
    out["vwap_dist_atr"] = (df["close"] - vwap) / a

    # Relatives Volumen: Volumen dieser Uhrzeit vs. Mittel der letzten N Sessions zur gleichen Uhrzeit
    clock = pd.Series(df.index.tz_convert(spec.session_tz).strftime("%H:%M"), index=df.index)
    hist = df["volume"].groupby(clock).transform(lambda s: s.shift(1).rolling(rel_volume_days, min_periods=5).mean())
    out["rel_volume"] = df["volume"] / hist.replace(0, np.nan)

    # Opening Range: erst gültig, wenn sie abgeschlossen ist (kein Look-ahead)
    bar_minutes = _bar_minutes(df.index)
    in_or = (mins >= 0) & (mins + bar_minutes <= opening_range_minutes)
    or_high = df["high"].where(in_or).groupby(sess).cummax()
    or_low = df["low"].where(in_or).groupby(sess).cummin()
    or_high = or_high.groupby(sess).ffill()
    or_low = or_low.groupby(sess).ffill()
    complete = mins + bar_minutes >= opening_range_minutes
    out["or_high"] = or_high.where(complete)
    out["or_low"] = or_low.where(complete)

    # Vortageshoch/-tief (Session-Daten)
    daily = df.groupby(sess).agg(high=("high", "max"), low=("low", "min"))
    prev = daily.shift(1)
    out["prev_high"] = sess.map(prev["high"])
    out["prev_low"] = sess.map(prev["low"])
    return out


def _bar_minutes(index: pd.DatetimeIndex) -> float:
    if len(index) < 2:
        return 5.0
    return float(pd.Series(index).diff().dropna().median().total_seconds() / 60)


def daily_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Features für Swing-Strategien auf Tagesbars."""
    out = pd.DataFrame(index=daily.index)
    out["atr"] = atr(daily, 20)
    out["ema_fast"] = ema(daily["close"], 50)
    out["ema_slow"] = ema(daily["close"], 200)
    out["donchian_high"] = daily["high"].rolling(55).max().shift(1)
    out["donchian_low"] = daily["low"].rolling(55).min().shift(1)
    out["mom_252"] = daily["close"] / daily["close"].shift(252) - 1
    return out
