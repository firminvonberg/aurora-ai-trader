"""Kommandozeile: aurora check-config | connect | download | research"""
from __future__ import annotations

import argparse
import asyncio
import sys

from .core.config import load_config
from .core.logging import setup_logging
from .core.modes import ModeViolation


def _cmd_check_config(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    print(f"Modus: {cfg.mode.value}")
    print(f"TWS: {cfg.ibkr.host}:{cfg.ibkr.port} clientId={cfg.ibkr.client_id} Konto={cfg.ibkr.account or '(nicht gesetzt)'}")
    r = cfg.risk
    print(f"Risikoprofil {r.profile}: {r.risk_per_trade:.2%} pro Trade, Tag {r.max_daily_loss:.1%}, "
          f"Woche {r.max_weekly_loss:.1%}, Kill {r.kill_switch_drawdown:.0%}")
    print("Instrumente:", ", ".join(cfg.instruments))
    return 0


async def _connect(args: argparse.Namespace) -> int:
    from .broker.ibkr_connector import IBKRConnector

    cfg = load_config(args.config)
    conn = IBKRConnector(cfg)
    await conn.connect()
    try:
        snap = await conn.account_snapshot()
        print(f"Konto {snap.account}: NetLiquidation {snap.net_liquidation} {snap.currency}, "
              f"AvailableFunds {snap.available_funds}")
        for p in conn.positions():
            print(f"Position: {p.contract.localSymbol or p.contract.symbol} {p.position} @ {p.avgCost}")
        for key in args.instruments or []:
            c = await conn.qualify(cfg.instrument(key))
            print(f"Kontrakt {key}: conId={c.conId} {c.localSymbol} {c.exchange} mult={c.multiplier}")
    finally:
        conn.disconnect()
    return 0


async def _download(args: argparse.Namespace) -> int:
    from .broker.ibkr_connector import IBKRConnector
    from .data.bar_store import BarStore
    from .data.historical import download_history

    cfg = load_config(args.config)
    conn = IBKRConnector(cfg)
    store = BarStore(cfg.data.db_path)
    await conn.connect()
    try:
        for key in args.instruments:
            n = await download_history(conn, store, cfg.instrument(key), args.days, args.bar_size, args.expiry)
            print(f"{key}: {n} Bars gespeichert in {cfg.data.db_path}")
    finally:
        conn.disconnect()
        store.close()
    return 0


def _cmd_research(args: argparse.Namespace) -> int:
    from .data.aggregate import resample_bars
    from .data.bar_store import BarStore
    from .news.event_calendar import EventCalendar
    from .research import run_research

    cfg = load_config(args.config)
    data = {}
    if args.synthetic:
        from .data.synthetic import synthetic_intraday
        print("ACHTUNG: synthetische Daten – Ergebnisse haben keine Aussagekraft über Profitabilität.")
        for i, key in enumerate(args.instruments):
            spec = cfg.instrument(key)
            data[key] = synthetic_intraday(days=args.days, bar_minutes=args.bar_minutes, tz=spec.session_tz,
                                           open_time=spec.session_open, close_time=spec.session_close,
                                           tick=spec.tick_size, daily_vol=0.02, seed=i)
    else:
        store = BarStore(cfg.data.db_path)
        for key in args.instruments:
            df = store.load(key, args.source_bar_size)
            if df.empty:
                print(f"Keine Daten für {key} ({args.source_bar_size}) im Cache. Erst 'aurora download' ausführen.")
                return 1
            data[key] = resample_bars(df, f"{args.bar_minutes}min", source_minutes=1)
    cal = EventCalendar.from_csv(args.events) if args.events else None
    report = run_research(cfg, data, args.bar_minutes, args.equity, args.train_months, args.test_months, cal)
    print(report)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="aurora", description="AURORA AI Trader (Paper-Trading)")
    parser.add_argument("--config", default=None, help="Pfad zur YAML-Konfiguration")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check-config", help="Konfiguration und Modus prüfen")
    p_conn = sub.add_parser("connect", help="Read-only-Verbindung testen (Konto, Positionen)")
    p_conn.add_argument("instruments", nargs="*", help="Kontrakte qualifizieren, z. B. MES FDXS")
    p_dl = sub.add_parser("download", help="Historische Bars laden und cachen")
    p_dl.add_argument("instruments", nargs="+")
    p_dl.add_argument("--days", type=int, default=5)
    p_dl.add_argument("--bar-size", default="1 min")
    p_dl.add_argument("--expiry", default=None, help="Kontraktmonat, z. B. 202703 (sonst ContFuture)")
    p_rs = sub.add_parser("research", help="Walk-Forward, Monte Carlo, Akzeptanzbericht, Meta-Labeling")
    p_rs.add_argument("instruments", nargs="+")
    p_rs.add_argument("--bar-minutes", type=int, default=15)
    p_rs.add_argument("--source-bar-size", default="1 min")
    p_rs.add_argument("--equity", type=float, default=5000)
    p_rs.add_argument("--train-months", type=int, default=12)
    p_rs.add_argument("--test-months", type=int, default=3)
    p_rs.add_argument("--events", default=None, help="CSV mit Wirtschaftsterminen (Blackouts)")
    p_rs.add_argument("--synthetic", action="store_true", help="Pipeline-Test mit synthetischen Daten")
    p_rs.add_argument("--days", type=int, default=250, help="Tage synthetischer Daten")
    args = parser.parse_args(argv)
    setup_logging()
    try:
        if args.cmd == "check-config":
            return _cmd_check_config(args)
        if args.cmd == "connect":
            return asyncio.run(_connect(args))
        if args.cmd == "download":
            return asyncio.run(_download(args))
        if args.cmd == "research":
            return _cmd_research(args)
    except ModeViolation as exc:
        print(f"GESPERRT: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    sys.exit(main())
