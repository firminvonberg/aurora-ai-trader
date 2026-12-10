from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from aurora.core.config import DEFAULT_CONFIG_PATH, load_config


@pytest.fixture
def cfg():
    # env={} -> Tests unabhängig von lokalen Umgebungsvariablen
    return load_config(DEFAULT_CONFIG_PATH, env={})


def make_bars(closes, start=datetime(2026, 3, 2, 9, 0, tzinfo=timezone.utc), minutes=5, spread=2.0):
    """Einfache OHLC-Bars: open = vorheriger close, high/low = max/min +/- spread."""
    rows = []
    prev = closes[0]
    for i, c in enumerate(closes):
        o = prev
        rows.append({"ts": start + timedelta(minutes=minutes * i), "open": o, "high": max(o, c) + spread,
                     "low": min(o, c) - spread, "close": c, "volume": 100.0})
        prev = c
    return pd.DataFrame(rows).set_index("ts")
