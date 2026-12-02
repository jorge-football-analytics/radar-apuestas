"""Calibración de la cuota de bet365 España cuando no hay cuota directa.

La referencia operable es la mejor cuota real de una casa generalista (value.ref_price). bet365 no paga lo mismo en
todo el rango: en favoritos se queda muy cerca de la mejor cuota (≈ −2 %) y en cuotas altas bastante más lejos
(≈ −5/−7 %), porque concentra su margen en los no favoritos. En vez de un descuento fijo, se usa una curva por rango
de cuota medida con el histórico real de pares (cuota de bet365, mejor cuota del resto) de dos fuentes:

  1. la propia base (tabla odds): bet365 de OddsPapi/football-data frente a la mejor de ≥ 3 casas generalistas;
  2. el histórico de football-data (decenas de miles de partidos): B365 frente al máximo del mercado (Max).

Por tramo: si la base tiene ≥ 30 pares se usa su mediana; si no, la del histórico (≥ 100 pares); si no, la curva
por defecto. Se recalcula una vez al día y se guarda en kv (b365_calib)."""
from __future__ import annotations

from bisect import bisect_right
from datetime import datetime

import pandas as pd

BANDS = [1.0, 1.25, 1.60, 2.00, 2.50, 3.50, 6.00, 1000.0]
# mediana bet365 / mejor cuota del resto medida en la base de producción (noviembre de 2026)
DEFAULT = [0.983, 0.981, 0.982, 0.975, 0.971, 0.952, 0.929]
LABELS = ["≤1,25", "1,25-1,60", "1,60-2,00", "2,00-2,50", "2,50-3,50", "3,50-6,00", ">6,00"]
MIN_DB, MIN_HIST = 30, 100


def band_of(price: float) -> int:
    return max(0, min(len(BANDS) - 2, bisect_right(BANDS, float(price)) - 1))


def ratio(price: float, calib: dict | None = None) -> float:
    """Factor bet365 / mejor cuota de referencia para una cuota dada."""
    r = (calib or {}).get("ratio") or DEFAULT
    return float(r[band_of(price)])


def estimate(ref_price: float, calib: dict | None = None) -> float:
    return round(float(ref_price) * ratio(ref_price, calib), 2)


def _medians(pairs: pd.DataFrame) -> tuple[list, list]:
    if pairs is None or pairs.empty:
        return [None] * (len(BANDS) - 1), [0] * (len(BANDS) - 1)
    p = pairs[(pairs["ref"] > 1.01) & (pairs["b365"] > 1.01)].copy()
    p["r"] = p["b365"] / p["ref"]
    p = p[(p["r"] > 0.75) & (p["r"] < 1.15)]  # pares absurdos (líneas distintas, errores) fuera
    p["band"] = p["ref"].map(band_of)
    med, n = [], []
    for b in range(len(BANDS) - 1):
        g = p.loc[p["band"] == b, "r"]
        med.append(float(g.median()) if len(g) else None)
        n.append(int(len(g)))
    return med, n


def pairs_from_db(odds: pd.DataFrame, exclude: set) -> pd.DataFrame:
    """Pares (bet365, mejor cuota de ≥ 3 casas generalistas) por selección, con la última cuota de cada casa."""
    if odds is None or odds.empty:
        return pd.DataFrame(columns=["ref", "b365"])
    k = ["match_id", "market", "selection", "point"]
    o = odds.sort_values("fetched_at").groupby(k + ["bookmaker"], as_index=False)["price"].last()
    b = o[o["bookmaker"] == "bet365"].set_index(k)["price"].rename("b365")
    soft = o[~o["bookmaker"].isin(exclude | {"bet365"})].groupby(k)["price"].agg(["max", "count"])
    j = soft.join(b, how="inner")
    j = j[j["count"] >= 3]
    return pd.DataFrame({"ref": j["max"].values, "b365": j["b365"].values})


def pairs_from_history(hist: pd.DataFrame) -> pd.DataFrame:
    """Pares (B365, máximo del mercado) del histórico de football-data: 1X2 y más/menos 2,5."""
    if hist is None or hist.empty:
        return pd.DataFrame(columns=["ref", "b365"])
    out = []
    for sel in ("H", "D", "A", "O25", "U25"):
        b, m = f"b365_{sel}", f"max_{sel}"
        if b in hist and m in hist:
            x = hist[[m, b]].dropna()
            out.append(pd.DataFrame({"ref": x[m].values, "b365": x[b].values}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["ref", "b365"])


def fit(db_pairs: pd.DataFrame, hist_pairs: pd.DataFrame) -> dict:
    mdb, ndb = _medians(db_pairs)
    mh, nh = _medians(hist_pairs)
    r, src = [], []
    for i in range(len(BANDS) - 1):
        if ndb[i] >= MIN_DB and mdb[i] is not None:
            r.append(round(mdb[i], 4)); src.append("base")
        elif nh[i] >= MIN_HIST and mh[i] is not None:
            r.append(round(mh[i], 4)); src.append("histórico")
        else:
            r.append(DEFAULT[i]); src.append("defecto")
    r = [float(min(1.02, max(0.85, x))) for x in r]
    return dict(bands=BANDS, labels=LABELS, ratio=r, source=src, n_db=ndb, n_hist=nh)


def calibrate(db, hist: pd.DataFrame | None, now: datetime, exclude: set) -> dict:
    key = f"b365_calib_{now:%Y-%m-%d}"
    cached = db.get(key)
    if cached:
        return cached
    try:
        odds = db.df("SELECT match_id, bookmaker, market, selection, point, price, fetched_at FROM odds")
    except Exception:  # noqa: BLE001
        odds = pd.DataFrame()
    c = fit(pairs_from_db(odds, exclude), pairs_from_history(hist))
    db.set(key, c)
    db.set("b365_calib", c)  # la última, para la web
    return c


__all__ = ["BANDS", "DEFAULT", "LABELS", "band_of", "ratio", "estimate", "fit", "calibrate", "pairs_from_db",
           "pairs_from_history"]
