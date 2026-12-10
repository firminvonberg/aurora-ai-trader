"""Machbarkeits-Check: Welche Instrumente und Stop-Distanzen passen zu Kapital und Risikoregeln?

Beispiel:  python scripts/feasibility.py --equity 5000 --price MES=6800 --price FDXS=24000
Preise sind Annahmen; bitte aktuelle Kurse übergeben.
"""
from __future__ import annotations

import argparse

from aurora.core.config import load_config
from aurora.core.types import EntryType
from aurora.risk.cost_model import CostModel
from aurora.risk.position_sizing import size_position

DEFAULT_PRICES = {"MES": 6800, "MNQ": 25000, "FDXS": 24000, "FSXE": 5700, "MGC": 4000, "MCL": 60}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--equity", type=float, default=5000)
    ap.add_argument("--price", action="append", default=[], help="KEY=Preis")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config, env={})
    prices = dict(DEFAULT_PRICES)
    for kv in args.price:
        k, v = kv.split("=")
        prices[k] = float(v)
    cm = CostModel(cfg.execution.market_slippage_ticks, cfg.execution.stop_slippage_ticks)
    r = cfg.risk
    print(f"Kapital {args.equity:.0f} {cfg.account_currency}, Risiko {r.risk_per_trade:.2%} "
          f"(Ausnahme {r.risk_per_trade_exception:.2%}), c_R <= {r.max_cost_r} R\n")
    print(f"{'Instr.':6} {'Nominal/Kontr.':>14} {'Hebel 1 Kontr.':>14} {'Hebelgrenze':>11}  zulässige Stop-Distanz (Punkte, Limit-Einstieg)")
    for key, spec in cfg.instrument_specs().items():
        price = prices.get(key)
        if price is None:
            continue
        fx = cfg.fx(spec.currency)
        notional = price * spec.multiplier * fx
        lev_cap = r.max_leverage_by_class.get(spec.asset_class, 1.0)
        cost = cm.round_trip_cost(spec, fx, EntryType.LIMIT)
        min_stop = cost / (r.max_cost_r * spec.multiplier * fx)
        max_stop = (args.equity * r.risk_per_trade_exception - cost) / (spec.multiplier * fx)
        lev = notional / args.equity
        if lev > lev_cap:
            verdict = f"NICHT handelbar (Hebel {lev:.1f} > {lev_cap})"
        elif max_stop < min_stop:
            verdict = f"NICHT handelbar (Kosten verlangen >= {min_stop:.2f}, Risiko erlaubt <= {max_stop:.2f})"
        else:
            q = size_position(args.equity, r.risk_per_trade, min_stop, spec, fx, cost, price, lev_cap).quantity
            verdict = f"{min_stop:.2f} bis {max_stop:.2f}" + ("" if q >= 1 else " (nur mit Ausnahme-Risiko)")
        print(f"{key:6} {notional:14,.0f} {lev:14.1f} {lev_cap:11.1f}  {verdict}")


if __name__ == "__main__":
    main()
