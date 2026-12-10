"""Kostenmodell: Provision, Gebühren, Slippage – in Kontowährung und in R."""
from __future__ import annotations

from dataclasses import dataclass

from ..core.types import EntryType, InstrumentSpec


@dataclass(frozen=True)
class CostModel:
    market_slippage_ticks: float = 1.0
    stop_slippage_ticks: float = 2.0

    def round_trip_cost(
        self,
        spec: InstrumentSpec,
        fx: float,
        entry_type: EntryType = EntryType.LIMIT,
        exit_via_stop: bool = True,
    ) -> float:
        """Erwartete Kosten je Kontrakt für Ein- und Ausstieg in Kontowährung.

        Konservativ: Ausstieg wird als Stop mit `stop_slippage_ticks` angesetzt.
        Passiver Limit-Einstieg hat keine Slippage (dafür Füllrisiko, siehe Backtester).
        """
        fees = 2 * (spec.commission_per_side + spec.fees_per_side)
        entry_slip = self.market_slippage_ticks if entry_type is EntryType.MARKET else 0.0
        exit_slip = self.stop_slippage_ticks if exit_via_stop else self.market_slippage_ticks
        slip_value = (entry_slip + exit_slip) * spec.tick_size * spec.multiplier
        return (fees + slip_value) * fx

    def fees_only(self, spec: InstrumentSpec, fx: float, sides: int = 1) -> float:
        return sides * (spec.commission_per_side + spec.fees_per_side) * fx

    def cost_in_r(self, spec: InstrumentSpec, fx: float, stop_distance: float, entry_type: EntryType = EntryType.LIMIT) -> float:
        """c_R = Kosten je Kontrakt / Risiko je Kontrakt."""
        risk_per_unit = stop_distance * spec.multiplier * fx
        if risk_per_unit <= 0:
            return float("inf")
        return self.round_trip_cost(spec, fx, entry_type) / risk_per_unit


def expected_r(p: float, reward_risk: float, cost_r: float) -> float:
    """Netto-Erwartungswert in R: E[R] = p*b - (1-p) - c_R (Abschnitt 5.3)."""
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"Wahrscheinlichkeit außerhalb [0,1]: {p}")
    return p * reward_risk - (1.0 - p) - cost_r
