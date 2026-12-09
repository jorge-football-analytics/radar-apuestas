"""Fase 9: Élite solo con cuotas frescas confirmadas contra la referencia sharp, más valor en NBA y hándicaps,
prioridad a más/menos y cuotas 1,60-2,00, y reparto de créditos por ejecución."""
from datetime import datetime, timedelta, timezone

import pandas as pd

from radar.config import Settings
from radar.value import evaluate_match

NOW = datetime(2026, 12, 7, 18, tzinfo=timezone.utc)
M = dict(id="laliga|x", sport="football", league="laliga", kickoff="2026-12-08T20:00:00+00:00", home="A", away="B")
NBA = dict(id="nba|x", sport="basketball", league="nba", kickoff="2026-12-08T01:00:00+00:00", home="A", away="B")


def rows(book, prices, market="1x2", sels="HDA", point=0.0, hours_ago=0.5):
    t = (NOW - timedelta(hours=hours_ago)).isoformat()
    return [dict(bookmaker=book, market=market, selection=x, point=point, price=p, fetched_at=t, source="oddspapi")
            for x, p in zip(sels, prices)]


def tier(cands, sel):
    c = [x for x in cands if x.selection == sel]
    return c[0].tier if c else None


def test_elite_needs_fresh_price_and_fresh_sharp_reference():
    s = Settings(max_market_gap=0.15)
    fresh = pd.DataFrame(rows("pinnacle", [1.80, 3.80, 4.80]) + rows("bet365", [1.95, 3.60, 4.30]))
    assert tier(evaluate_match(M, fresh, None, {}, s, now=NOW)[0], "H") == "valor"
    # cuotas de hace 5 h (bet365 y Pinnacle a la misma hora): ya no es Élite
    old = pd.DataFrame(rows("pinnacle", [1.80, 3.80, 4.80], hours_ago=5) + rows("bet365", [1.95, 3.60, 4.30], hours_ago=5))
    assert tier(evaluate_match(M, old, None, {}, s, now=NOW)[0], "H") == "verificar"


def test_nba_and_spreads_need_four_percent():
    s = Settings(max_market_gap=0.15)
    # NBA: +3 % sobre el precio justo sharp → antes Élite, ahora no se recomienda
    o = pd.DataFrame(rows("pinnacle", [1.80, 2.10], market="ml", sels="HA") + rows("bet365", [1.91, 1.85], market="ml", sels="HA"))
    c, _ = evaluate_match(NBA, o, None, {}, s, now=NOW)
    h = [x for x in c if x.selection == "H"]
    assert not h or h[0].tier not in ("valor", "moderado", "solida", "cuota_alta")
    # +6,6 % sí
    o2 = pd.DataFrame(rows("pinnacle", [1.80, 2.10], market="ml", sels="HA") + rows("bet365", [1.98, 1.80], market="ml", sels="HA"))
    assert tier(evaluate_match(NBA, o2, None, {}, s, now=NOW)[0], "H") == "valor"


def test_over_under_and_160_200_rank_first():
    from radar import webdata
    base = dict(sport="football", league="laliga", home="A", away="B", point=0.0, label="x", priced=True, n_books=5,
                n_sharp=1, b365_age_h=1.0, derived=0, tier="moderado", p_final=0.55, ev=0.01, selection="H")
    P = pd.DataFrame([dict(base, match_id="a", market="1x2", odds=2.30, kickoff=(NOW + timedelta(hours=3)).isoformat()),
                      dict(base, match_id="b", market="ou", odds=1.85, kickoff=(NOW + timedelta(hours=4)).isoformat())])
    dp = webdata.daily_picks(P, NOW, n_min=1)
    assert list(dp["match_id"])[:1] == ["b"]


def test_odds_api_spreads_daily_credits_across_runs(tmp_path):
    from radar.db import DB
    from radar.sources.odds_api import OddsAPI

    s = Settings(odds_api_key="k", db_path=tmp_path / "o.db")
    db = DB(s.db_path)
    db.set("odds_api_remaining", 485)
    api = OddsAPI(s, db)
    early = datetime(2026, 12, 7, 2, tzinfo=timezone.utc)
    day = api.allowance_now(early)
    assert day == 19  # (485 − 20 de reserva) / 25 días, hacia arriba
    assert 3 <= api.run_budget(early) < day  # de madrugada no se gasta todo el día
    assert api.run_budget(datetime(2026, 12, 7, 22, tzinfo=timezone.utc)) == day
    db.close()
