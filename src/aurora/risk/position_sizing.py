"""Positionsgröße nach Abschnitt 5.5 / 9a.

q = floor( min( E*r*f_DD*f_Regime*f_Korr*f_Conf / (d*m*fx + c_u),  q_leverage,  q_margin ) )

Es wird nie aufgerundet. q < 1 -> Trade wird verworfen ("zu klein").
Alle Faktoren liegen in [0, 1]: Nichts kann das Basisrisiko erhöhen.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..core.types import InstrumentSpec


@dataclass
class SizingResult:
    quantity: int
    risk_amount: float
    effective_risk_fraction: float
    limiting_factor: str
    notes: list[str] = field(default_factory=list)


def confidence_scale(confidence: float | None, min_scale: float = 0.5, max_scale: float = 1.0) -> float:
    """Bildet Konfidenz 0..1 linear auf [min_scale, max_scale] ab, max_scale <= 1.

    Ohne Modellwert (None) gilt das Basisrisiko (Faktor 1,0 bzw. max_scale).
    """
    max_scale = min(max_scale, 1.0)
    if confidence is None:
        return max_scale
    if math.isnan(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError(f"Ungültige Konfidenz: {confidence}")
    return min_scale + (max_scale - min_scale) * confidence


def drawdown_factor(drawdown: float, halve_at: float, kill_at: float) -> float:
    if drawdown >= kill_at:
        return 0.0
    if drawdown >= halve_at:
        return 0.5
    return 1.0


def regime_factor(regime_ok: bool, high_vol: bool = False, stress: bool = False) -> float:
    if stress or not regime_ok:
        return 0.0
    return 0.5 if high_vol else 1.0


def size_position(
    equity: float,
    risk_fraction: float,
    stop_distance: float,
    spec: InstrumentSpec,
    fx: float,
    cost_per_unit: float,
    price: float,
    max_leverage: float,
    current_notional_class: float = 0.0,
    max_margin_qty: int | None = None,
    factors: dict[str, float] | None = None,
) -> SizingResult:
    factors = factors or {}
    for name, f in factors.items():
        if not 0.0 <= f <= 1.0:
            raise ValueError(f"Faktor {name}={f} außerhalb [0,1]")
    f_total = math.prod(factors.values()) if factors else 1.0
    eff_r = risk_fraction * f_total
    budget = equity * eff_r
    per_unit = stop_distance * spec.multiplier * fx + cost_per_unit
    notes: list[str] = []
    if per_unit <= 0 or equity <= 0:
        return SizingResult(0, 0.0, eff_r, "invalid", ["Stop-Distanz oder Kapital ungültig"])

    q_risk = budget / per_unit
    notional_per_unit = abs(price) * spec.multiplier * fx
    q_lev = max((equity * max_leverage - current_notional_class) / notional_per_unit, 0.0)
    candidates = {"risk": q_risk, "leverage": q_lev}
    if max_margin_qty is not None:
        candidates["margin"] = float(max_margin_qty)
    limiting = min(candidates, key=candidates.get)
    q = int(math.floor(candidates[limiting] + 1e-9))
    if q < 1:
        notes.append(f"zu klein: q={candidates[limiting]:.2f} (begrenzt durch {limiting})")
        q = 0
    return SizingResult(q, q * stop_distance * spec.multiplier * fx, eff_r, limiting, notes)
