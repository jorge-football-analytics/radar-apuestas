"""Fase 8: calibración de la cuota de bet365 por rango, prudencia en no favoritos y empates, combinadas más estrictas
y reparto del cupo de OddsPapi."""
from datetime import datetime, timedelta, timezone

import pandas as pd

from radar import calib
from radar.config import Settings
from radar.value import evaluate_match

NOW = datetime(2026, 12, 2, 12, tzinfo=timezone.utc)
T = NOW.isoformat()
M = dict(id="laliga|x", sport="football", league="laliga", kickoff="2026-12-03T20:00:00+00:00", home="Real Madrid",
         away="Getafe")


def rows(book, prices, market="1x2", sels="HDA", point=0.0, t=T):
    return [dict(bookmaker=book, market=market, selection=x, point=point, price=p, fetched_at=t, source="oddspapi")
            for x, p in zip(sels, prices)]


def test_calibration_curve_by_band_from_db_history_or_defaults():
    # bet365 paga −2 % en favoritos y −7 % en cuotas altas
    pairs = pd.DataFrame({"ref": [1.40] * 40 + [3.00] * 40, "b365": [1.372] * 40 + [2.79] * 40})
    c = calib.fit(pairs, pd.DataFrame(columns=["ref", "b365"]))
    assert abs(c["ratio"][calib.band_of(1.40)] - 0.98) < 1e-3 and c["source"][calib.band_of(1.40)] == "base"
    assert abs(c["ratio"][calib.band_of(3.00)] - 0.93) < 1e-3
    assert c["source"][calib.band_of(1.80)] == "defecto" and c["ratio"][calib.band_of(1.80)] == calib.DEFAULT[2]
    assert calib.estimate(3.00, c) == 2.79 and calib.estimate(1.40, c) == 1.37
    # el histórico de football-data cubre los tramos sin pares en la base
    hist = pd.DataFrame({"max_H": [1.90] * 150, "b365_H": [1.84] * 150})
    c2 = calib.fit(pd.DataFrame(columns=["ref", "b365"]), calib.pairs_from_history(hist))
    assert c2["source"][calib.band_of(1.90)] == "histórico" and abs(c2["ratio"][calib.band_of(1.90)] - 1.84 / 1.90) < 1e-3


def test_pairs_from_db_use_best_of_three_soft_books():
    o = pd.DataFrame(rows("bet365", [1.50, 4.0, 6.0]) + rows("williamhill", [1.55, 4.2, 6.5]) +
                     rows("unibet_se", [1.53, 4.1, 6.4]) + rows("betsson", [1.54, 4.1, 6.3]) +
                     rows("pinnacle", [1.58, 4.3, 7.0]))
    o["match_id"] = "m"
    p = calib.pairs_from_db(o, {"pinnacle"})
    assert len(p) == 3 and set(p["ref"]) == {1.55, 4.2, 6.5}  # Pinnacle no es «mejor cuota» de referencia


def test_draws_and_longshots_shrink_to_the_sharp_market():
    s = Settings()
    nba = dict(id="nba|x", sport="basketball", league="nba", kickoff="2026-12-03T01:00:00+00:00", home="A", away="B")
    o = pd.DataFrame(rows("pinnacle", [1.45, 2.90], market="ml", sels="HA") +
                     rows("bet365", [1.43, 2.85], market="ml", sels="HA"))
    model = {("ml", "H", 0.0): 0.60, ("ml", "A", 0.0): 0.40}
    _, preds = evaluate_match(nba, o, model, {"basketball|ml": 0.5}, s, now=NOW)
    p = {x["selection"]: x for x in preds if x["market"] == "ml"}
    assert abs(p["A"]["p_final"] - p["A"]["p_market"]) < 1e-12  # no favorito (justa > 2,20): solo el mercado sharp
    assert abs(p["H"]["p_final"] - (0.5 * 0.60 + 0.5 * p["H"]["p_market"])) < 1e-12  # favorito: mezcla normal
    # sin casa sharp, el consenso blando se recorta en no favoritos y empates
    soft = pd.DataFrame(rows("williamhill", [1.80, 3.70, 4.70]) + rows("unibet_se", [1.82, 3.60, 4.60]) +
                        rows("betsson", [1.81, 3.65, 4.65]))
    _, p2 = evaluate_match(M, soft, None, {}, s, now=NOW)
    p2 = {x["selection"]: x for x in p2 if x["market"] == "1x2"}
    assert abs(p2["D"]["p_final"] - p2["D"]["p_market"] * (1 - s.longshot_haircut)) < 1e-12
    assert abs(p2["A"]["p_final"] - p2["A"]["p_market"] * (1 - s.longshot_haircut)) < 1e-12
    assert p2["H"]["p_final"] == p2["H"]["p_market"]


def test_elite_needs_model_agreement_and_draws_never_high_odds():
    s = Settings(max_market_gap=0.15)
    o = pd.DataFrame(rows("pinnacle", [1.80, 3.80, 4.80]) + rows("bet365", [1.95, 3.60, 4.30]))
    agree = {("1x2", "H", 0.0): 0.55, ("1x2", "D", 0.0): 0.26, ("1x2", "A", 0.0): 0.19}
    c, _ = evaluate_match(M, o, agree, {}, s, now=NOW)
    assert [x for x in c if x.selection == "H"][0].tier == "valor"
    disagree = {("1x2", "H", 0.0): 0.45, ("1x2", "D", 0.0): 0.30, ("1x2", "A", 0.0): 0.25}
    c2, _ = evaluate_match(M, o, disagree, {}, s, now=NOW)
    assert [x for x in c2 if x.selection == "H"][0].tier == "moderado"  # el modelo contradice al mercado
    od = pd.DataFrame(rows("pinnacle", [2.40, 3.00, 3.30]) + rows("bet365", [2.30, 3.40, 3.10]))  # empate +9 %
    c3, _ = evaluate_match(M, od, None, {}, s, now=NOW)
    assert all(x.tier not in ("cuota_alta", "valor") for x in c3 if x.selection == "D")


def test_old_bet365_no_longer_kills_the_market_and_synced_direct_price_wins():
    s = Settings()
    old = (NOW - timedelta(hours=30)).isoformat()
    # bet365 de hace 30 h (football-data del viernes) y el resto de ahora: antes el 1X2 desaparecía entero
    o = pd.DataFrame(rows("pinnacle", [1.80, 3.80, 4.80]) + rows("bet365", [1.95, 3.60, 4.30], t=old) +
                     rows("williamhill", [1.86, 3.70, 4.60]) + rows("unibet_se", [1.84, 3.70, 4.50]))
    _, preds = evaluate_match(M, o, None, {}, s, now=NOW)
    h = [x for x in preds if x["market"] == "1x2" and x["selection"] == "H"][0]
    assert h["price_src"] == "mercado" and h["price"] == round(1.86 * calib.ratio(1.86), 2)  # no compara la vieja
    # todas las cuotas de la misma hora (hace 30 h): se enseña la de bet365, pero sin confirmar ni recomendar
    o2 = pd.DataFrame(rows("pinnacle", [1.80, 3.80, 4.80], t=old) + rows("bet365", [1.95, 3.60, 4.30], t=old))
    c2, _ = evaluate_match(M, o2, None, {}, s, now=NOW)
    h2 = [x for x in c2 if x.selection == "H"][0]
    assert h2.price_src == "bet365_vieja" and h2.tier == "verificar" and h2.verified == 0 and h2.stake == 0


def test_safe_combo_two_low_risk_legs_of_72():
    from radar.combos import build_combos, low_risk

    s = Settings()
    leagues = ["laliga", "premier", "seriea", "bundesliga", "ligue1", "eredivisie"]
    matches = {f"m{i}": {"home": f"H{i}", "away": f"A{i}", "kickoff": "2026-12-03T20:00:00+00:00",
                         "league": leagues[i], "sport": "football"} for i in range(6)}
    legs = [("1x2", "H", 0.0, 0.78, 1.27), ("dc", "1X", 0.0, 0.85, 1.17), ("ou", "O", 1.5, 0.80, 1.25),
            ("btts", "Y", 0.0, 0.74, 1.33), ("ou", "U", 3.5, 0.76, 1.30), ("1x2", "H", 0.0, 0.69, 1.44)]
    preds = pd.DataFrame([dict(match_id=f"m{i}", market=m, selection=sel, point=pt, p_final=p, price=o, verified=1,
                               ev=p * o - 1, tier="solida", label=f"x{i}", n_books=4, n_sharp=1, derived=0, weak=0,
                               b365_age_h=2.0) for i, (m, sel, pt, p, o) in enumerate(legs)])
    combos = build_combos(preds, matches, s)
    seg = [c for c in combos if c["risk"] == "segura"]
    assert seg and all(len(c["legs"]) == 2 for c in seg)
    assert all(low_risk(l) and l["p"] >= 0.72 for c in seg for l in c["legs"])  # ni BTTS, ni menos de 3,5, ni 69 %
    assert all(c["stake"] > 0 for c in seg if c["tier"] == "solida")  # queda registrada


def test_oddspapi_spreads_the_daily_quota_and_matches_loosely(tmp_path):
    from radar.db import DB
    from radar.sources.oddspapi import OddsPapi

    s = Settings(oddspapi_key="k")
    db = DB(tmp_path / "o.db")
    op = OddsPapi(s, db)
    early = datetime(2026, 12, 2, 2, tzinfo=timezone.utc)
    assert op.run_cap(early) < op.allowance(early)  # de madrugada no se gasta todo el día
    late = datetime(2026, 12, 2, 22, tzinfo=timezone.utc)
    assert op.run_cap(late) == op.allowance(late)
    fx = [{"fixtureId": 1, "startTime": "2026-12-03T20:00:00Z", "participant1Name": "Manchester City FC",
           "participant2Name": "Sunderland AFC", "tournamentId": 17}]
    m = {"home": "Man City", "away": "Sunderland", "kickoff": "2026-12-03T20:00:00+00:00", "league": "premier"}
    assert op._match_in(fx, m, "football") is not None
    db.close()
