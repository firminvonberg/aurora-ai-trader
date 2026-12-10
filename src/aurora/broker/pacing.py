"""Pacing für historische IBKR-Datenanfragen.

Regeln laut IBKR TWS API (Historical Data Limitations):
- max. 60 Anfragen innerhalb von 10 Minuten
- keine identische Anfrage innerhalb von 15 Sekunden
- max. 6 Anfragen für denselben Kontrakt/Börse/Datentyp innerhalb von 2 Sekunden
  (wir nutzen konservativ 5)
"""
from __future__ import annotations

import time
from collections import deque
from typing import Callable, Hashable


class HistoricalPacer:
    def __init__(
        self,
        max_requests: int = 60,
        window_s: float = 600.0,
        identical_cooldown_s: float = 15.0,
        same_contract_max: int = 5,
        same_contract_window_s: float = 2.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_requests = max_requests
        self.window_s = window_s
        self.identical_cooldown_s = identical_cooldown_s
        self.same_contract_max = same_contract_max
        self.same_contract_window_s = same_contract_window_s
        self._clock = clock
        self._all: deque[float] = deque()
        self._by_contract: dict[Hashable, deque[float]] = {}
        self._last_identical: dict[Hashable, float] = {}

    def wait_time(self, contract_key: Hashable, request_key: Hashable) -> float:
        """Sekunden, die vor dieser Anfrage gewartet werden muss (0 = sofort)."""
        now = self._clock()
        self._prune(now)
        waits = [0.0]
        if len(self._all) >= self.max_requests:
            waits.append(self._all[0] + self.window_s - now)
        last = self._last_identical.get(request_key)
        if last is not None:
            waits.append(last + self.identical_cooldown_s - now)
        dq = self._by_contract.get(contract_key)
        if dq and len(dq) >= self.same_contract_max:
            waits.append(dq[0] + self.same_contract_window_s - now)
        return max(waits)

    def record(self, contract_key: Hashable, request_key: Hashable) -> None:
        now = self._clock()
        self._all.append(now)
        self._by_contract.setdefault(contract_key, deque()).append(now)
        self._last_identical[request_key] = now

    def _prune(self, now: float) -> None:
        while self._all and self._all[0] <= now - self.window_s:
            self._all.popleft()
        for dq in self._by_contract.values():
            while dq and dq[0] <= now - self.same_contract_window_s:
                dq.popleft()
        for key in [k for k, t in self._last_identical.items() if t <= now - self.identical_cooldown_s]:
            del self._last_identical[key]
