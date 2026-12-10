from aurora.broker.pacing import HistoricalPacer


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_identical_request_cooldown():
    c = Clock()
    p = HistoricalPacer(clock=c)
    assert p.wait_time("A", "req1") == 0
    p.record("A", "req1")
    c.t = 5
    assert p.wait_time("A", "req1") == 10
    c.t = 15
    assert p.wait_time("A", "req1") == 0


def test_same_contract_burst():
    c = Clock()
    p = HistoricalPacer(clock=c)
    for i in range(5):
        p.record("A", f"r{i}")
    assert p.wait_time("A", "r9") == 2.0
    assert p.wait_time("B", "x") == 0


def test_sixty_per_ten_minutes():
    c = Clock()
    p = HistoricalPacer(clock=c, same_contract_max=1000)
    for i in range(60):
        c.t = i * 3
        p.record(f"C{i}", f"r{i}")
    c.t = 200
    assert p.wait_time("Z", "new") == 400  # erster Eintrag t=0 läuft bei 600 aus
