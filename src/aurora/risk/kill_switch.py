"""Kill Switch und sichere Zustände (Abschnitt 8).

HALT bedeutet: keine neuen Orders. Bestehende Brackets bleiben beim Broker aktiv.
Ein Kill (Drawdown-Grenze) kann nur manuell mit Begründung zurückgesetzt werden.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

log = logging.getLogger("aurora.kill_switch")


class HaltReason(str, Enum):
    DRAWDOWN_KILL = "DRAWDOWN_KILL"          # nur manuelle Freigabe
    DAILY_LOSS = "DAILY_LOSS"                # bis zum nächsten Handelstag
    WEEKLY_LOSS = "WEEKLY_LOSS"              # bis zur nächsten Woche
    DISCONNECTED = "DISCONNECTED"
    STALE_DATA = "STALE_DATA"
    INVALID_MODEL_OUTPUT = "INVALID_MODEL_OUTPUT"
    UNKNOWN_ORDER_STATUS = "UNKNOWN_ORDER_STATUS"
    RECONCILIATION_MISMATCH = "RECONCILIATION_MISMATCH"
    STARTUP_UNRECONCILED = "STARTUP_UNRECONCILED"
    MANUAL = "MANUAL"


MANUAL_ONLY = {HaltReason.DRAWDOWN_KILL, HaltReason.RECONCILIATION_MISMATCH, HaltReason.MANUAL,
               HaltReason.UNKNOWN_ORDER_STATUS}


@dataclass
class KillSwitch:
    active: dict[HaltReason, str] = field(default_factory=dict)
    history: list[tuple[datetime, str, HaltReason, str]] = field(default_factory=list)

    @property
    def halted(self) -> bool:
        return bool(self.active)

    def trip(self, reason: HaltReason, detail: str = "") -> None:
        if reason not in self.active:
            log.error("HALT: %s %s", reason.value, detail)
            self.history.append((datetime.now(timezone.utc), "TRIP", reason, detail))
        self.active[reason] = detail

    def clear(self, reason: HaltReason, detail: str = "") -> None:
        """Automatische Aufhebung, nur für nicht-manuelle Gründe."""
        if reason in MANUAL_ONLY:
            raise PermissionError(f"{reason.value} kann nur manuell freigegeben werden (manual_reset)")
        if self.active.pop(reason, None) is not None:
            self.history.append((datetime.now(timezone.utc), "CLEAR", reason, detail))

    def manual_reset(self, reason: HaltReason, operator_note: str) -> None:
        if not operator_note or len(operator_note.strip()) < 10:
            raise ValueError("Manuelle Freigabe braucht eine Begründung (mind. 10 Zeichen)")
        if self.active.pop(reason, None) is not None:
            self.history.append((datetime.now(timezone.utc), "MANUAL_RESET", reason, operator_note))

    # ----------------------------------------------------------- Prüfungen
    def check_losses(self, drawdown: float, daily_loss: float, weekly_loss: float,
                     kill_dd: float, max_daily: float, max_weekly: float) -> None:
        if drawdown >= kill_dd:
            self.trip(HaltReason.DRAWDOWN_KILL, f"Drawdown {drawdown:.2%} >= {kill_dd:.2%}")
        if daily_loss >= max_daily:
            self.trip(HaltReason.DAILY_LOSS, f"Tagesverlust {daily_loss:.2%}")
        elif HaltReason.DAILY_LOSS in self.active:
            self.clear(HaltReason.DAILY_LOSS, "neuer Tag")
        if weekly_loss >= max_weekly:
            self.trip(HaltReason.WEEKLY_LOSS, f"Wochenverlust {weekly_loss:.2%}")
        elif HaltReason.WEEKLY_LOSS in self.active:
            self.clear(HaltReason.WEEKLY_LOSS, "neue Woche")

    def check_model_output(self, p: float | None) -> bool:
        if p is None:
            return True
        if isinstance(p, float) and math.isnan(p) or not 0.0 <= p <= 1.0:
            self.trip(HaltReason.INVALID_MODEL_OUTPUT, f"p={p}")
            return False
        return True
