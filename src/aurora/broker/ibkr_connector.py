"""IBKR-Connector (DATA_ONLY, read-only) auf Basis von ib_async.

Dieser Connector enthält bewusst KEINE Order-Funktionen. Orders kommen erst in
Phase 5 über einen separaten OrderManager, der vor jeder Order
`assert_orders_permitted` aufruft.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

from ..core.config import AuroraConfig
from ..core.modes import ModeViolation, TradingMode, is_paper_account, validate_connection
from ..core.types import Bar, InstrumentSpec
from .pacing import HistoricalPacer

log = logging.getLogger("aurora.ibkr")


@dataclass
class AccountSnapshot:
    account: str
    net_liquidation: float | None
    available_funds: float | None
    currency: str | None
    values: dict[str, str]


def make_contract(spec: InstrumentSpec, expiry: str | None = None) -> Any:
    """Erzeugt einen ib_async-Kontrakt. Ohne Verfall: ContFuture (nur für Daten)."""
    from ib_async import ContFuture, Future

    if expiry:
        return Future(
            symbol=spec.symbol,
            lastTradeDateOrContractMonth=expiry,
            exchange=spec.exchange,
            currency=spec.currency,
            multiplier=str(int(spec.multiplier)) if float(spec.multiplier).is_integer() else str(spec.multiplier),
            tradingClass=spec.trading_class,
        )
    return ContFuture(
        symbol=spec.symbol,
        exchange=spec.exchange,
        currency=spec.currency,
        tradingClass=spec.trading_class,
    )


class IBKRConnector:
    """Read-only-Verbindung zu TWS / IB Gateway (Paper-Port)."""

    def __init__(self, config: AuroraConfig, ib: Any | None = None, pacer: HistoricalPacer | None = None):
        self.config = config
        if ib is None:
            from ib_async import IB

            ib = IB()
        self.ib = ib
        self.pacer = pacer or HistoricalPacer()
        self._want_connected = False
        self._reconnect_task: asyncio.Task | None = None
        self.on_connection_change: list[Callable[[bool], None]] = []
        self.ib.disconnectedEvent += self._on_disconnected

    # ------------------------------------------------------------------ Verbindung
    @property
    def readonly(self) -> bool:
        return self.config.mode is TradingMode.DATA_ONLY

    def is_connected(self) -> bool:
        return bool(self.ib.isConnected())

    async def connect(self) -> None:
        c = self.config.ibkr
        validate_connection(self.config.mode, c.port, c.allowed_ports)
        log.info("Verbinde mit %s:%s (clientId=%s, readonly=%s)", c.host, c.port, c.client_id, self.readonly)
        await self.ib.connectAsync(
            c.host,
            c.port,
            clientId=c.client_id,
            timeout=c.connect_timeout_s,
            readonly=self.readonly,
            account=c.account,
        )
        self._want_connected = True
        self._verify_account()
        self._notify(True)

    def _verify_account(self) -> None:
        accounts = list(self.ib.managedAccounts() or [])
        prefix = self.config.ibkr.paper_account_prefix
        non_paper = [a for a in accounts if not is_paper_account(a, prefix)]
        if non_paper:
            self.ib.disconnect()
            self._want_connected = False
            raise ModeViolation(
                f"Verbundene Konten {non_paper} sind keine Paper-Konten. Verbindung getrennt."
            )
        wanted = self.config.ibkr.account
        if wanted and wanted not in accounts:
            self.ib.disconnect()
            self._want_connected = False
            raise ModeViolation(f"Konto {wanted} ist in dieser TWS-Sitzung nicht verfügbar: {accounts}")

    def disconnect(self) -> None:
        self._want_connected = False
        if self._reconnect_task:
            self._reconnect_task.cancel()
        self.ib.disconnect()

    def _notify(self, connected: bool) -> None:
        for cb in self.on_connection_change:
            try:
                cb(connected)
            except Exception:  # pragma: no cover
                log.exception("Callback-Fehler")

    def _on_disconnected(self) -> None:
        log.warning("Verbindung zu TWS verloren")
        self._notify(False)
        if self._want_connected and (self._reconnect_task is None or self._reconnect_task.done()):
            try:
                loop = asyncio.get_event_loop()
                self._reconnect_task = loop.create_task(self._reconnect_loop())
            except RuntimeError:  # kein laufender Loop (z. B. in Tests)
                pass

    async def _reconnect_loop(self) -> None:
        c = self.config.ibkr
        delay = c.reconnect_initial_delay_s
        while self._want_connected and not self.is_connected():
            await asyncio.sleep(delay)
            try:
                await self.connect()
                log.info("Wiederverbunden")
                return
            except ModeViolation:
                raise
            except Exception as exc:  # Netzwerkfehler, TWS-Neustart usw.
                log.warning("Wiederverbindung fehlgeschlagen (%s), nächster Versuch in %.0fs", exc, delay)
                delay = min(delay * 2, c.reconnect_max_delay_s)

    # ------------------------------------------------------------------ Konto (read-only)
    async def account_snapshot(self) -> AccountSnapshot:
        account = self.config.ibkr.account
        values = await self.ib.accountSummaryAsync(account)
        d = {f"{v.tag}:{v.currency}": v.value for v in values}
        net_liq = avail = None
        currency = None
        for v in values:
            if v.tag == "NetLiquidation" and v.currency not in ("", "BASE"):
                net_liq, currency = _to_float(v.value), v.currency
            if v.tag == "AvailableFunds" and v.currency not in ("", "BASE"):
                avail = _to_float(v.value)
        return AccountSnapshot(account or ",".join(self.ib.managedAccounts()), net_liq, avail, currency, d)

    def positions(self) -> list[Any]:
        return list(self.ib.positions(self.config.ibkr.account))

    def open_orders(self) -> list[Any]:
        return list(self.ib.openTrades())

    # ------------------------------------------------------------------ Kontrakte & Daten
    async def qualify(self, spec: InstrumentSpec, expiry: str | None = None) -> Any:
        contract = make_contract(spec, expiry)
        result = await self.ib.qualifyContractsAsync(contract)
        if not result or result[0] is None:
            raise ValueError(f"Kontrakt {spec.key} konnte nicht qualifiziert werden")
        return result[0]

    async def historical_bars(
        self,
        contract: Any,
        duration: str = "2 D",
        bar_size: str = "1 min",
        end: datetime | str | None = "",
        what: str = "TRADES",
        use_rth: bool = False,
    ) -> list[Bar]:
        contract_key = (getattr(contract, "conId", None), getattr(contract, "exchange", None), what)
        request_key = (contract_key, str(end), duration, bar_size, use_rth)
        wait = self.pacer.wait_time(contract_key, request_key)
        if wait > 0:
            log.info("Pacing: warte %.1fs vor historischer Anfrage", wait)
            await asyncio.sleep(wait)
        self.pacer.record(contract_key, request_key)
        raw = await self.ib.reqHistoricalDataAsync(
            contract,
            endDateTime=end if end is not None else "",
            durationStr=duration,
            barSizeSetting=bar_size,
            whatToShow=what,
            useRTH=use_rth,
            formatDate=2,  # UTC
        )
        return [ib_bar_to_bar(b) for b in raw or []]

    def subscribe_realtime(self, contract: Any, on_bar: Callable[[Bar], None], what: str = "TRADES") -> Any:
        """5-Sekunden-Echtzeit-Bars (benötigt Marktdaten-Abo)."""
        bars = self.ib.reqRealTimeBars(contract, 5, what, False)

        def _handler(bar_list: Any, has_new: bool) -> None:
            if has_new and bar_list:
                on_bar(ib_bar_to_bar(bar_list[-1]))

        bars.updateEvent += _handler
        return bars


def _to_float(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def ib_bar_to_bar(b: Any) -> Bar:
    ts = getattr(b, "date", None) or getattr(b, "time", None)
    if isinstance(ts, datetime):
        ts = ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
    else:  # Tagesbars liefern date-Objekte
        ts = datetime(ts.year, ts.month, ts.day, tzinfo=timezone.utc)
    open_ = getattr(b, "open", None)
    if open_ is None:
        open_ = getattr(b, "open_")
    return Bar(ts=ts, open=float(open_), high=float(b.high), low=float(b.low), close=float(b.close),
               volume=float(getattr(b, "volume", 0) or 0))
