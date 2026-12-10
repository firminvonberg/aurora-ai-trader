"""Meta-Labeling (Abschnitt 9a): Entscheidet je Regel-Signal „nehmen oder verwerfen".

- Label: War der Trade netto profitabel (R > 0)?
- Modell: logistische Regression (stabil bei wenigen tausend Beispielen, gut kalibriert).
- Validierung: zeitlich geordnete Folds mit Purging (überlappende Haltezeiten raus) und Embargo.
- Freigabe nur, wenn das Modell die Baseline „alle Signale nehmen" schlägt:
  besserer Brier-Score UND höherer mittlerer R der gefilterten Trades in der Mehrheit der Folds.
- Die Ausgabe senkt höchstens die Positionsgröße (confidence) oder verwirft ein Signal.
  Sie hebt niemals das Risiko.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..strategies.base import Strategy

DEFAULT_FEATURES = ["ema_slope_atr", "adx", "vwap_dist_atr", "atr_pct", "rel_volume", "minutes_since_open"]


def _logreg(C: float) -> LogisticRegression:
    """scikit-learn >= 1.10 nutzt `alpha` statt `C` (alpha = 1/C)."""
    import inspect

    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return LogisticRegression(alpha=1.0 / C, max_iter=1000)
    return LogisticRegression(C=C, max_iter=1000)


def purged_folds(signal_ts: pd.Series, exit_ts: pd.Series, n_folds: int = 5,
                 embargo: pd.Timedelta = pd.Timedelta(days=1)) -> list[tuple[np.ndarray, np.ndarray]]:
    """Zeitlich zusammenhängende Test-Folds; Training ohne Überlappung mit Testzeitraum ± Embargo."""
    order = np.argsort(signal_ts.values)
    s = pd.to_datetime(signal_ts.values[order], utc=True)
    e = pd.to_datetime(exit_ts.values[order], utc=True)
    folds = np.array_split(np.arange(len(order)), n_folds)
    out = []
    for test_pos in folds:
        if len(test_pos) == 0:
            continue
        t0, t1 = s[test_pos[0]], e[test_pos].max()
        lo, hi = t0 - embargo, t1 + embargo
        train_mask = (e < lo) | (s > hi)
        train_mask[test_pos] = False
        out.append((order[np.where(train_mask)[0]], order[test_pos]))
    return out


@dataclass
class MetaReport:
    brier_model: float
    brier_baseline: float
    mean_r_all: float
    mean_r_filtered: float
    folds_better: int
    n_folds: int
    keep_share: float
    accepted: bool
    notes: list[str] = field(default_factory=list)


class MetaLabeler:
    def __init__(self, features: list[str] | None = None, threshold: float = 0.5, C: float = 0.5,
                 min_samples: int = 200):
        self.features = features or DEFAULT_FEATURES
        self.threshold = threshold
        self.C = C
        self.min_samples = min_samples
        self.model: Pipeline | None = None
        self.report: MetaReport | None = None

    def _pipe(self) -> Pipeline:
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("lr", _logreg(self.C)),
        ])

    def _xy(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X = df.reindex(columns=self.features).astype(float).to_numpy()
        y = (df["r_multiple"].to_numpy() > 0).astype(int)
        return X, y

    def validate(self, df: pd.DataFrame, n_folds: int = 5) -> MetaReport:
        """Purged CV. Setzt `accepted`, wenn das Modell die Baseline schlägt."""
        if len(df) < self.min_samples:
            self.report = MetaReport(np.nan, np.nan, np.nan, np.nan, 0, 0, 1.0, False,
                                     [f"Zu wenige Beispiele ({len(df)} < {self.min_samples})"])
            return self.report
        X, y = self._xy(df)
        r = df["r_multiple"].to_numpy()
        b_model, b_base, r_all, r_filt, better, kept = [], [], [], [], 0, []
        folds = purged_folds(df["signal_ts"], df["exit_ts"], n_folds)
        for tr, te in folds:
            if len(np.unique(y[tr])) < 2 or len(tr) < 50:
                continue
            m = self._pipe().fit(X[tr], y[tr])
            p = m.predict_proba(X[te])[:, 1]
            base_rate = y[tr].mean()
            b_model.append(np.mean((p - y[te]) ** 2))
            b_base.append(np.mean((base_rate - y[te]) ** 2))
            take = p >= self.threshold
            r_all.append(r[te].mean())
            rf = r[te][take].mean() if take.any() else 0.0
            r_filt.append(rf)
            kept.append(take.mean())
            better += int(rf > r[te].mean())
        n = len(b_model)
        if n == 0:
            self.report = MetaReport(np.nan, np.nan, np.nan, np.nan, 0, 0, 1.0, False, ["Keine gültigen Folds"])
            return self.report
        rep = MetaReport(float(np.mean(b_model)), float(np.mean(b_base)), float(np.mean(r_all)),
                         float(np.mean(r_filt)), better, n, float(np.mean(kept)), False)
        rep.accepted = rep.brier_model < rep.brier_baseline and better > n / 2 and rep.mean_r_filtered > rep.mean_r_all
        if not rep.accepted:
            rep.notes.append("Modell schlägt die Baseline nicht – Meta-Filter bleibt AUS")
        self.report = rep
        return rep

    def fit(self, df: pd.DataFrame) -> "MetaLabeler":
        X, y = self._xy(df)
        self.model = self._pipe().fit(X, y)
        return self

    def predict(self, features: dict) -> float:
        if self.model is None:
            raise RuntimeError("Modell nicht trainiert")
        x = np.array([[np.nan if features.get(k) is None else features.get(k) for k in self.features]], dtype=float)
        p = float(self.model.predict_proba(x)[0, 1])
        if not 0.0 <= p <= 1.0 or np.isnan(p):
            raise ValueError(f"Ungültige Modellausgabe {p}")
        return p


class MetaFilteredStrategy(Strategy):
    """Wrapper: Lässt nur Signale mit p >= threshold durch und setzt confidence (senkt nur die Größe)."""

    def __init__(self, base: Strategy, labeler: MetaLabeler, full_confidence_at: float = 0.65):
        self.base = base
        self.labeler = labeler
        self.full_confidence_at = full_confidence_at
        self.name = base.name
        self.engine = base.engine
        self.timeframe = base.timeframe

    def prepare(self, instrument, spec, bars, features):
        self.base.prepare(instrument, spec, bars, features)

    def baseline_probability(self, instrument):
        return self.base.baseline_probability(instrument)

    def generate_signals(self, instrument, bars):
        out = []
        thr = self.labeler.threshold
        for s in self.base.generate_signals(instrument, bars):
            p = self.labeler.predict(s.features)
            if p < thr:
                continue
            span = max(self.full_confidence_at - thr, 1e-9)
            conf = float(min(1.0, max(0.0, (p - thr) / span)))
            out.append(replace(s, confidence=conf, reason=f"{s.reason}; meta p={p:.2f}"))
        return out
