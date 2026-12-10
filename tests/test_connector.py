import asyncio
from types import SimpleNamespace

import pytest

from aurora.broker.ibkr_connector import IBKRConnector, ib_bar_to_bar
from aurora.core.modes import ModeViolation


class Event:
    def __init__(self):
        self.handlers = []

    def __iadd__(self, h):
        self.handlers.append(h)
        return self


class FakeIB:
    def __init__(self, accounts):
        self.accounts = accounts
        self.connected = False
        self.kwargs = None
        self.disconnectedEvent = Event()

    async def connectAsync(self, host, port, **kw):
        self.kwargs = dict(host=host, port=port, **kw)
        self.connected = True

    def managedAccounts(self):
        return self.accounts

    def isConnected(self):
        return self.connected

    def disconnect(self):
        self.connected = False

    # Order-Funktionen dürfen vom Connector nie aufgerufen werden
    def placeOrder(self, *a, **k):  # pragma: no cover
        raise AssertionError("placeOrder darf im DATA_ONLY-Connector nicht existieren")


def test_connects_readonly_in_data_only(cfg):
    ib = FakeIB(["DU123"])
    conn = IBKRConnector(cfg, ib=ib)
    asyncio.run(conn.connect())
    assert ib.kwargs["readonly"] is True
    assert ib.kwargs["port"] == 7497
    assert conn.is_connected()


def test_rejects_live_account(cfg):
    ib = FakeIB(["U123456"])
    conn = IBKRConnector(cfg, ib=ib)
    with pytest.raises(ModeViolation):
        asyncio.run(conn.connect())
    assert not ib.connected


def test_rejects_live_port_before_connecting(cfg):
    cfg.ibkr.port = 7496
    ib = FakeIB(["DU1"])
    conn = IBKRConnector(cfg, ib=ib)
    with pytest.raises(ModeViolation):
        asyncio.run(conn.connect())
    assert ib.kwargs is None


def test_connector_has_no_order_methods():
    forbidden = {"place_order", "placeOrder", "submit_order", "cancel_order"}
    assert not forbidden & set(dir(IBKRConnector))


def test_ib_bar_conversion():
    from datetime import datetime, timezone
    b = SimpleNamespace(date=datetime(2026, 1, 2, 10, 0, tzinfo=timezone.utc), open=1, high=2, low=0.5, close=1.5, volume=7)
    bar = ib_bar_to_bar(b)
    assert bar.close == 1.5 and bar.volume == 7
    rt = SimpleNamespace(time=datetime(2026, 1, 2, 10, 0), open_=1, high=2, low=0.5, close=1.5, volume=3)
    assert ib_bar_to_bar(rt).open == 1 and ib_bar_to_bar(rt).ts.tzinfo is not None
