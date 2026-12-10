"""Historische Daten von IBKR in Blöcken laden und im SQLite-Cache speichern."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from ..broker.ibkr_connector import IBKRConnector
from ..core.types import InstrumentSpec
from .bar_store import BarStore, bars_to_frame
from .validation import validate_bars

log = logging.getLogger("aurora.data")

# Maximale sinnvolle Blockgröße je Bar-Größe (IBKR-Grenzen für Step Size)
_CHUNK = {"1 min": ("1 W", timedelta(days=7)), "5 mins": ("1 M", timedelta(days=30)),
          "15 mins": ("1 M", timedelta(days=30)), "1 day": ("1 Y", timedelta(days=365))}


async def download_history(
    conn: IBKRConnector,
    store: BarStore,
    spec: InstrumentSpec,
    days: int,
    bar_size: str = "1 min",
    expiry: str | None = None,
) -> int:
    """Lädt `days` Tage rückwärts ab jetzt. ContFuture-Kontrakte erlauben kein endDateTime,
    daher wird für Verkettung über Rollen ein konkreter Verfall (expiry) benötigt."""
    duration, step = _CHUNK.get(bar_size, ("1 W", timedelta(days=7)))
    contract = await conn.qualify(spec, expiry)
    end = datetime.now(timezone.utc)
    stop = end - timedelta(days=days)
    total = 0
    while end > stop:
        end_arg = "" if expiry is None else end.strftime("%Y%m%d-%H:%M:%S")
        bars = await conn.historical_bars(contract, duration=duration, bar_size=bar_size, end=end_arg)
        if not bars:
            break
        total += store.upsert(spec.key, bar_size, bars)
        rep = validate_bars(bars_to_frame(bars), bar_minutes=_minutes(bar_size))
        log.info("%s %s bis %s: %s", spec.key, bar_size, end, rep.summary())
        if expiry is None:  # ContFuture: nur ein Block möglich
            break
        end = bars[0].ts - timedelta(seconds=1)
        if end < stop - step:
            break
    return total


def _minutes(bar_size: str) -> float:
    n, unit = bar_size.split()
    n = float(n)
    if unit.startswith("min"):
        return n
    if unit.startswith("hour"):
        return n * 60
    if unit.startswith("day"):
        return n * 1440
    if unit.startswith("sec"):
        return n / 60
    raise ValueError(bar_size)
