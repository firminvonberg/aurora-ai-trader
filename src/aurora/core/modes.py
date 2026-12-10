"""Betriebsmodi und harte Sperren.

DATA_ONLY      – Standard. Es wird keine Order-Funktion instanziiert, TWS-Verbindung read-only.
PAPER_TRADING  – Orders nur, wenn Port ein Paper-Port ist und das Konto mit "D" beginnt.
LIVE_TRADING   – In dieser Version im Code gesperrt. Es gibt keinen Schalter, der das ändert.
"""
from __future__ import annotations

from enum import Enum


class TradingMode(str, Enum):
    DATA_ONLY = "DATA_ONLY"
    PAPER_TRADING = "PAPER_TRADING"
    LIVE_TRADING = "LIVE_TRADING"


# Bewusst eine Konstante und kein Konfigurationswert: Echtgeldhandel ist
# ausdrücklich nicht Teil der aktuellen Phase und darf nicht per Config,
# Umgebungsvariable oder CLI-Flag aktivierbar sein.
LIVE_TRADING_ENABLED: bool = False

LIVE_PORTS = frozenset({7496, 4001})


class ModeViolation(RuntimeError):
    """Ein Vorgang ist im aktuellen Modus nicht erlaubt."""


class LiveTradingDisabledError(ModeViolation):
    """LIVE_TRADING ist in dieser Version gesperrt."""


def parse_mode(value: str | TradingMode | None) -> TradingMode:
    if value is None or value == "":
        return TradingMode.DATA_ONLY
    if isinstance(value, TradingMode):
        mode = value
    else:
        try:
            mode = TradingMode(str(value).strip().upper())
        except ValueError as exc:
            raise ModeViolation(f"Unbekannter Modus: {value!r}") from exc
    if mode is TradingMode.LIVE_TRADING and not LIVE_TRADING_ENABLED:
        raise LiveTradingDisabledError(
            "LIVE_TRADING ist gesperrt. Echtgeldorders sind in dieser Version nicht freigegeben."
        )
    return mode


def validate_connection(mode: TradingMode, port: int, allowed_ports: list[int] | tuple[int, ...]) -> None:
    """Prüft vor dem Verbinden, dass nur Paper-Ports genutzt werden."""
    if mode is TradingMode.LIVE_TRADING:
        raise LiveTradingDisabledError("LIVE_TRADING ist gesperrt.")
    if port in LIVE_PORTS:
        raise ModeViolation(
            f"Port {port} ist ein Live-Port von TWS/IB Gateway. Erlaubt sind nur Paper-Ports."
        )
    if port not in allowed_ports:
        raise ModeViolation(f"Port {port} ist nicht in allowed_ports {list(allowed_ports)}.")


def is_paper_account(account: str, prefix: str = "D") -> bool:
    return bool(account) and account.strip().upper().startswith(prefix.upper())


def assert_orders_permitted(mode: TradingMode, account: str, port: int, paper_prefix: str = "D") -> None:
    """Letzte Sperre vor jeder Order. Wird vom Execution-Layer bei JEDER Order aufgerufen."""
    if mode is TradingMode.LIVE_TRADING or LIVE_TRADING_ENABLED is not False:
        raise LiveTradingDisabledError("LIVE_TRADING ist gesperrt.")
    if mode is TradingMode.DATA_ONLY:
        raise ModeViolation("Im Modus DATA_ONLY sind keine Orders erlaubt.")
    if port in LIVE_PORTS:
        raise ModeViolation(f"Orders über Live-Port {port} sind verboten.")
    if not is_paper_account(account, paper_prefix):
        raise ModeViolation(
            f"Konto {account!r} ist kein Paper-Konto (erwartet Präfix {paper_prefix!r})."
        )
