"""Aggregation von 5-Sekunden-/1-Minuten-Bars zu 5/15-Minuten- oder Tagesbars."""
from __future__ import annotations

import pandas as pd

_AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}


def resample_bars(df: pd.DataFrame, rule: str, drop_incomplete_last: bool = True, source_minutes: float | None = None) -> pd.DataFrame:
    """Aggregiert OHLCV. Bars werden links beschriftet (Startzeit).

    Wenn `drop_incomplete_last` gesetzt ist, wird die letzte Ziel-Bar entfernt, sofern
    sie noch nicht vollständig ist. Strategien dürfen nur abgeschlossene Bars sehen.
    """
    if df.empty:
        return df.copy()
    out = df.resample(rule, label="left", closed="left").agg(_AGG).dropna(subset=["open"])
    if drop_incomplete_last and len(out):
        step = pd.Timedelta(rule)
        src = pd.Timedelta(minutes=source_minutes) if source_minutes else (df.index[-1] - df.index[-2] if len(df) > 1 else pd.Timedelta(0))
        last_src_end = df.index[-1] + src
        if out.index[-1] + step > last_src_end:
            out = out.iloc[:-1]
    return out
