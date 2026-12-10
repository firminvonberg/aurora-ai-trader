"""Synthetische Intraday-Bars für Tests und Pipeline-Demos.

ACHTUNG: Diese Daten haben keinen echten Edge. Ergebnisse darauf sagen NICHTS über
die Profitabilität einer Strategie aus. Sie dienen nur dazu, Technik zu prüfen.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def synthetic_intraday(days: int = 60, start: str = "2026-01-05", tz: str = "Europe/Berlin",
                       open_time: str = "09:00", close_time: str = "17:30", bar_minutes: int = 5,
                       price: float = 5700.0, daily_vol: float = 0.011, tick: float = 1.0,
                       seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=days)
    oh, om = map(int, open_time.split(":"))
    ch, cm = map(int, close_time.split(":"))
    n_bars = ((ch * 60 + cm) - (oh * 60 + om)) // bar_minutes
    rows = []
    p = price
    drift_state = 0.0
    for d in dates:
        # Regimewechsel: Trendtage und ruhige Tage
        if rng.random() < 0.3:
            drift_state = rng.choice([-1.0, 0.0, 0.0, 1.0])
        vol_mult = rng.choice([0.7, 1.0, 1.0, 1.6])
        sigma = daily_vol * vol_mult / np.sqrt(n_bars)
        mu = drift_state * daily_vol * 0.6 / n_bars
        p *= np.exp(rng.normal(0, daily_vol * 0.3))  # Übernacht-Gap
        t0 = pd.Timestamp(d.date()).tz_localize(tz) + pd.Timedelta(hours=oh, minutes=om)
        for i in range(n_bars):
            o = p
            path = o * np.exp(np.cumsum(rng.normal(mu / 4, sigma / 2, 4)))
            c = path[-1]
            h = max(o, path.max()) * (1 + abs(rng.normal(0, sigma / 4)))
            l = min(o, path.min()) * (1 - abs(rng.normal(0, sigma / 4)))
            u = 1.0 + 1.5 * (np.exp(-i / 6) + np.exp(-(n_bars - i) / 6))  # U-förmiges Volumen
            vol = float(rng.poisson(200 * u * vol_mult))
            rows.append((t0 + pd.Timedelta(minutes=bar_minutes * i), o, h, l, c, vol))
            p = c
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"]).set_index("ts")
    df.index = df.index.tz_convert("UTC")
    for col in ["open", "high", "low", "close"]:
        df[col] = (df[col] / tick).round() * tick
    df["high"] = df[["open", "high", "close"]].max(axis=1)
    df["low"] = df[["open", "low", "close"]].min(axis=1)
    return df


def synthetic_daily(days: int = 900, start: str = "2023-01-02", price: float = 4000.0, vol: float = 0.012,
                    tick: float = 0.1, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=days, tz="UTC")
    trend = np.cumsum(rng.normal(0, 0.0004, days))
    r = rng.normal(trend * 0.5, vol)
    c = price * np.exp(np.cumsum(r))
    o = np.concatenate([[price], c[:-1]]) * np.exp(rng.normal(0, vol / 4, days))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, vol / 2, days)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, vol / 2, days)))
    df = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": 1000.0}, index=idx)
    for col in ["open", "high", "low", "close"]:
        df[col] = (df[col] / tick).round() * tick
    return df
