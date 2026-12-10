"""Datenqualität: Lücken, Duplikate, OHLC-Konsistenz, Ausreißer, Datenalter."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd


@dataclass
class ValidationReport:
    n_bars: int
    duplicates: int = 0
    ohlc_errors: int = 0
    non_positive: int = 0
    outliers: list[pd.Timestamp] = field(default_factory=list)
    gaps: list[tuple[pd.Timestamp, pd.Timestamp]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.duplicates or self.ohlc_errors or self.non_positive or self.outliers or self.gaps)

    def summary(self) -> str:
        return (
            f"{self.n_bars} Bars | Duplikate {self.duplicates} | OHLC-Fehler {self.ohlc_errors} | "
            f"Preise<=0 {self.non_positive} | Ausreißer {len(self.outliers)} | Lücken {len(self.gaps)}"
        )


def validate_bars(
    df: pd.DataFrame,
    bar_minutes: float,
    max_gap_minutes: float | None = None,
    outlier_sigma: float = 10.0,
    session_break_minutes: float = 60.0,
) -> ValidationReport:
    """Prüft einen Bar-DataFrame (Index = UTC-Zeitstempel).

    Gemeldet wird jede fehlende Zeitspanne > `max_gap_minutes` (Standard 0 = jede fehlende Bar).
    Abstände ab `session_break_minutes` gelten als Handelspause (Nacht, Wochenende).
    """
    rep = ValidationReport(n_bars=len(df))
    if df.empty:
        return rep
    rep.duplicates = int(df.index.duplicated().sum())
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    rep.ohlc_errors = int(((h < np.maximum(o, c)) | (l > np.minimum(o, c)) | (h < l)).sum())
    rep.non_positive = int(((df[["open", "high", "low", "close"]] <= 0).any(axis=1)).sum())

    rets = np.log(c).diff().dropna()
    if len(rets) > 20:
        med = rets.median()
        mad = (rets - med).abs().median() * 1.4826
        if mad > 0:
            z = (rets - med).abs() / mad
            rep.outliers = list(z[z > outlier_sigma].index)

    tolerance = pd.Timedelta(minutes=max_gap_minutes or 0)
    expected = pd.Timedelta(minutes=bar_minutes)
    brk = pd.Timedelta(minutes=session_break_minutes)
    idx = df.index[~df.index.duplicated()].sort_values()
    for prev, cur in zip(idx[:-1], idx[1:]):
        delta = cur - prev
        missing = delta - expected
        if missing > tolerance and delta < brk:
            rep.gaps.append((prev, cur))
    return rep


def is_stale(last_bar_ts: datetime, bar_minutes: float, max_age_bars: int, now: datetime | None = None) -> bool:
    """True, wenn die letzte Bar älter als `max_age_bars` Bars ist (-> HALT)."""
    now = now or datetime.now(timezone.utc)
    bar_end = last_bar_ts + timedelta(minutes=bar_minutes)
    return now - bar_end > timedelta(minutes=bar_minutes * max_age_bars)
