# AURORA AI Trader

Modulares, risikokontrolliertes Trading-System für Interactive Brokers (TWS API, Python).
Grundlage ist das Strategiedokument v0.2 (Profil B+, drei Ertragsmotoren, Kostenhebel).

> **Status: Phase 0–3b (Fundament, DATA_ONLY-Anbindung, Risk Engine, Backtester, Strategien, Walk-Forward, Meta-Labeling).**
> Echtgeldorders sind im Code gesperrt. Es gibt in dieser Version keinen Schalter, der das ändert.
> Kein Teil dieses Codes ist ein Beleg für eine profitable Strategie.

## Grundsätze

- **Risk Engine hat das letzte Wort.** Strategien und KI liefern nur Vorschläge (`Signal`); nur die Risk Engine
  bestimmt eine Menge, und sie kann jeden Trade ablehnen.
- **Kein Martingale, kein Nachkaufen, kein Aufstocken.** Eine zweite Order im selben Instrument wird abgelehnt.
- **KI senkt Risiko, erhöht es nie.** Konfidenz skaliert zwischen 50 % und 100 % des Basisrisikos.
- **Kostenfilter:** c_R ≤ 0,10 R und erwarteter Brutto-Gewinn ≥ 3× Kosten; passive Limit-Einstiege als Standard.
- **Nie aufrunden.** Ist die berechnete Menge < 1, wird der Trade verworfen.

## Betriebsmodi

| Modus | Verhalten |
|---|---|
| `DATA_ONLY` (Standard) | Verbindung mit `readonly=True`, keine Order-Funktion vorhanden |
| `PAPER_TRADING` | Orders (ab Phase 5) nur auf Paper-Port **und** Konto mit Präfix `D` |
| `LIVE_TRADING` | gesperrt (`LIVE_TRADING_ENABLED = False`), Konfiguration bricht beim Laden ab |

Live-Ports 7496/4001 werden in jedem Modus abgelehnt. Verbindet die TWS mit einem Nicht-Paper-Konto,
trennt der Connector sofort.

## Risikoprofil B+ (Standardwerte, `config/default.yaml`)

| Parameter | Wert |
|---|---|
| Risiko pro Trade | 0,5 % (Ausnahme 0,75 %, wenn sonst kein Kontrakt passt) |
| Offenes Gesamtrisiko | 2 %, davon max. 1 % Swing (E3) |
| Tages-/Wochenverlust | 2 % / 4 % → HALT bis zum nächsten Tag / zur nächsten Woche |
| Drawdown | ab 6 % Risiko halbieren, ab 12 % Kill Switch (nur manuelle Freigabe) |
| Hebelgrenze | Index 4, Rohstoffe 2, Summe 6 |
| Gewinnreserve | 50 % neuer Equity-Hochs zählen nicht zum Sizing-Kapital |

## Installation (macOS)

```bash
git clone https://github.com/firminvonberg/aurora-ai-trader.git
cd aurora-ai-trader
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env     # Paper-Kontonummer eintragen
pytest                   # alle Tests müssen grün sein
```

## TWS vorbereiten (Paper-Konto)

1. TWS oder IB Gateway mit dem **Paper-Konto** starten.
2. *Global Configuration → API → Settings*: „Enable ActiveX and Socket Clients" an,
   Port **7497** (TWS) bzw. **4002** (Gateway), „Read-Only API" an (für DATA_ONLY empfohlen),
   „Allow connections from localhost only" an.
3. Für Echtzeitdaten im Paper-Konto müssen die Marktdaten-Abos im Live-Konto aktiv und mit dem Paper-Konto geteilt sein.

## Benutzung

```bash
set -a; source .env; set +a
aurora check-config                 # Modus, Profil, Instrumente anzeigen
aurora connect FSXE MES             # read-only: Konto, Positionen, Kontrakte qualifizieren
aurora download FSXE --days 5       # 1-Min-Bars laden, prüfen, in SQLite cachen
python scripts/feasibility.py --equity 5000 --price FDXS=24000   # Welche Instrumente passen zum Kapital?

# Research: Walk-Forward + Monte Carlo + Akzeptanzbericht + Meta-Labeling-Prüfung
aurora download FSXE --days 365 --expiry 202703          # Historie laden (je Kontraktmonat)
aurora research FSXE --bar-minutes 15 --equity 5000 --events config/events.example.csv
aurora research FSXE --synthetic --days 400 --train-months 6 --test-months 2   # nur Pipeline-Test
```

Der Bericht landet in `reports/research_report.md`. Ergebnisse auf synthetischen Daten sagen nichts
über Profitabilität aus.

## Strategien (Phase 3)

| Motor | Strategie | Regime | Einstieg | Ausstieg |
|---|---|---|---|---|
| E1 | `OpeningRangeBreakout` | Trend | Limit zum Schluss der Ausbruchs-Bar, rel. Volumen ≥ 1,2 | Strukturstop (anderes OR-Ende, 1–2,5 ATR), Ziel 2 R, Trailing |
| E1 | `TrendPullback` | Trend | Rücksetzer an EMA(20), Wiederaufnahme | Strukturstop, Ziel 2 R, Trailing |
| E2 | `VWAPMeanReversion` | Seitwärts ruhig | ≥ 2 ATR vom Session-VWAP | Ziel VWAP, Stop 1,5 ATR |
| E3 | `DonchianTrend` | alle außer Stress | 55-Tage-Ausbruch mit EMA50/200-Filter | 3-ATR-Stop, ATR-Trailing |

Validierung: Im Trainingsfenster laufen die Regeln ohne E[R]-Schwelle (alle anderen Limits aktiv);
daraus werden Trefferquote und Brutto-E[R] geschätzt. Im Testfenster entscheidet die Risk Engine mit
diesen Baselines. Meta-Labeling wird nur freigegeben, wenn es in Purged-CV Brier-Score und mittleren R
gegenüber „alle Signale nehmen" verbessert.

## Struktur

```
src/aurora/
  core/          config.py, modes.py (harte Sperren), types.py, logging.py
  broker/        ibkr_connector.py (read-only, Wiederverbindung), pacing.py (IBKR-Pacing-Regeln)
  data/          bar_store.py (SQLite), validation.py, aggregate.py, historical.py
  risk/          cost_model.py, position_sizing.py, risk_engine.py, kill_switch.py
  portfolio/     capital_manager.py (Drawdown, Tages-/Wochenverlust, Reserve)
  backtest/      engine.py (Kosten, Slippage, Limit-Füllmodell, Trailing, Teilverkauf), metrics.py
  backtest/      walk_forward.py, monte_carlo.py, acceptance.py
  intelligence/  indicators.py, technical_analysis.py (Features), market_regime.py, meta_labeling.py
  news/          event_calendar.py (Blackout-Fenster um Top-Events)
  strategies/    base.py, intraday.py (E1, E2), swing.py (E3), manager.py (Regime-Matrix, Baselines)
  research.py    Walk-Forward-Bericht
```

## Fahrplan

| Phase | Inhalt | Stand |
|---|---|---|
| 0 | Konfiguration, Modi, Typen, Logging | ✅ |
| 1 | IBKR DATA_ONLY, Datenpipeline, Cache | ✅ Code + Unit-Tests; Integrationstest gegen Paper-TWS steht aus |
| 2 | Backtest-Kern mit Kosten- und Füllmodell, Metriken | ✅ |
| 4 | Risk Engine + Kill Switch | ✅ Kern (vorgezogen, da Backtester sie nutzt) |
| 3 | Strategien E1/E2/E3, Features, Regime, Walk-Forward, Monte Carlo | ✅ Code; Bericht auf echten Daten steht aus |
| 3b | Meta-Labeling, kalibrierte Größensteuerung | ✅ Code; Freigabe nur bei Nachweis |
| 5 | PAPER_TRADING: Bracket-Orders, Reconciliation, Journal | nach bestandener Validierung |
| 6 | Dashboard, News-LLM, Volatilitätsprognose, Drift-Erkennung | später |

## Wichtiger Befund zum Kapital

Mit 5.000 € und Profil B+ (Hebelgrenze Index 4) sind nur Micro-Euro-Stoxx (FSXE) und Micro-Öl (MCL)
handelbar, und auch das nur mit dem Ausnahme-Risiko von 0,75 % und Stops von etwa 28–34 Punkten bei FSXE.
MES, MNQ, Micro-DAX und Micro-Gold überschreiten mit einem einzigen Kontrakt die Hebelgrenze.
Siehe `scripts/feasibility.py`. Entscheidung (Dez. 2026): Grenzen bleiben, Backtests laufen für alle Instrumente.

## Bekannte Annahmen

- Gebühren in `config/default.yaml` sind Schätzungen (IBKR Pro Tiered + Börse) und müssen mit der aktuellen Preisliste abgeglichen werden.
- Kontraktdaten (Symbol, Trading Class, Multiplikator) vor Nutzung mit `aurora connect <KEY>` gegen IBKR prüfen.
- Wechselkurs USD→EUR ist im Backtest fest (0,87); live kommt er aus den Kontodaten.
