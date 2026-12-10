"""Gemeinsame Strategie-Schnittstelle für Backtest und Live-Betrieb."""
from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from ..core.types import Engine, InstrumentSpec, Signal


class Strategy(ABC):
    name: str = "base"
    engine: Engine = Engine.E1_MOMENTUM
    timeframe: str = "intraday"  # intraday | daily

    def prepare(self, instrument: str, spec: InstrumentSpec, bars: pd.DataFrame, features: pd.DataFrame) -> None:
        """Optional: kausale Features einmalig vorberechnen. Nur Werte nutzen, die zum
        Zeitpunkt der jeweiligen Bar bekannt waren (der Look-ahead-Test prüft das)."""

    @abstractmethod
    def generate_signals(self, instrument: str, bars: pd.DataFrame) -> list[Signal]:
        """`bars` enthält ausschließlich abgeschlossene Bars bis einschließlich jetzt.

        Rückgabe: Einstiegsvorschläge. Die Strategie kennt weder Kontostand noch Menge;
        die Größe bestimmt allein die Risk Engine.
        """

    def baseline_probability(self, instrument: str) -> float | None:
        """Historische Trefferquote der Regel (p0) als Baseline, falls kein Modell-p vorliegt."""
        return None
