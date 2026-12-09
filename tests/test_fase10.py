"""Fase 10: suelo de cuota 1,25, una selección por partido, vigencia en portada, filtro anti-cuotas desfasadas, consenso
de The Odds API nunca a 0 con saldo y combinadas que no se quedan vacías."""
from datetime import datetime, timedelta, timezone

import pandas as pd

from radar import webdata
from radar.combos import build_combos
from radar.config import Settings
from radar.db import DB
from radar.pipeline import analysis_rows, persist_combos
from radar.sources.odds_api import OddsAPI
from radar.value import evaluate_match, model_only, off_market, too_short

NOW = datetime(2026, 12, 8, 22, tzinfo=timezone.utc)
KO = (NOW + timedelta(hours=20)).isoformat()
M = dict(id="championship|x", sport="football", league="championship", kickoff=KO, home="Southampton", away="Burnley")


def rows(book, prices, market="1x2", sels="HDA", point=0.0):
    return [dict(bookmaker=book, market=market, selection=x, point=point, price=p, fetched_at=NOW.isoformat(), source="oddspapi")
            for x, p in zip(sels, prices)]


def test_nothing_below_125_is_shown():
    s = Settings()
    o = pd.DataFrame(rows("pinnacle", [1.80, 3.80, 4.80]) + rows("bet365", [1.83, 3.60, 4.30]) +
                     rows("pinnacle", [1.01, 15.0], "ou", "UO", 7.5) + rows("bet365", [1.005, 17.0], "ou", "UO", 7.5))
    cands, preds = evaluate_match(M, o, None, {}, s, now=NOW)
    shown = [p for p in preds if isinstance(p.get("tier"), str)]
    assert shown and all(p["price"] >= 1.25 and 1 / p["p_final"] >= 1.25 for p in shown)
    assert all(c.odds >= 1.25 for c in cands)
    # la probabilidad se conserva para calibrar
    assert any(p["market"] == "ou" and p["point"] == 7.5 and p["selection"] == "U" for p in preds)
    row = analysis_rows(pd.DataFrame(preds), {M["id"]: M}, NOW, s)[0]
    assert row["fair_odds"] >= 1.25
    assert model_only(M, {("1x2", "H", 0.0): 0.86, ("1x2", "D", 0.0): 0.09, ("1x2", "A", 0.0): 0.05}, s)[0][0].selection \
        == "D"
    assert too_short(0.9, None, s) and too_short(0.5, 1.2, s) and not too_short(0.8, 1.25, s)


def test_price_far_above_consensus_goes_to_review_not_elite():
    s = Settings()
    o = pd.DataFrame(rows("pinnacle", [1.65, 4.33, 4.67]) + rows("bet365", [1.90, 4.00, 3.60]))  # +11 % sobre el justo
    h = [c for c in evaluate_match(M, o, None, {}, s, now=NOW)[0] if c.selection == "H"][0]
    assert h.tier == "revisar" and h.stake == 0 and h.elite == 0 and "desfasada" in h.reasons
    ok = pd.DataFrame(rows("pinnacle", [1.65, 4.33, 4.67]) + rows("bet365", [1.76, 4.00, 4.20]))  # +3,7 %
    assert [c for c in evaluate_match(M, ok, None, {}, s, now=NOW)[0] if c.selection == "H"][0].tier == "valor"
    assert off_market(0.589, 1.90, s) and not off_market(0.589, 1.76, s)


def pick(market, sel, point, odds, ev, tier="valor", match="m1", locked=1, active=1):
    return dict(match_id=match, market=market, selection=sel, point=point, odds=odds, current_odds=odds, ev=ev,
                tier=tier, score=ev, locked=locked, active=active, p_final=(1 + ev) / odds, p_market=(1 + ev) / odds)


def test_one_selection_per_match_prefers_active_then_value_then_liquidity():
    P = pd.DataFrame([pick("spread", "H", -0.5, 1.80, 0.055), pick("1x2", "H", 0.0, 1.80, 0.057),
                      pick("dc", "1X", 0.0, 1.30, 0.01, "solida"), pick("ou", "O", 2.5, 1.9, 0.03, match="m2")])
    out = webdata.one_per_match(P)
    assert list(out["match_id"]) == ["m1", "m2"] and list(out["market"]) == ["1x2", "ou"]
    P.loc[1, "active"] = 0  # la de 1X2 ya no cumple: manda la que sigue vigente
    assert list(webdata.one_per_match(P)["market"]) == ["spread", "ou"]


def pool_row(match, market="1x2", sel="H", p=0.57, odds=1.80, tier="valor", p_market=None):
    return dict(match_id=match, market=market, selection=sel, point=0.0, p_final=p, p_market=p_market or p, odds=odds,
                price=odds, price_src="bet365", priced=True, tier=tier, ev=p * odds - 1, n_books=5, n_sharp=1,
                b365_age_h=0.0, derived=0, weak=0, verified=1, sport="football", league="laliga", kickoff=KO,
                home="H" + match, away="A" + match, label="Gana " + match)


def test_home_never_shows_what_no_longer_qualifies():
    s = Settings()
    pool = pd.DataFrame([pool_row("m1"), pool_row("m2"), pool_row("m3", odds=1.90, p=0.589)])  # m3: desfasada
    picks = pd.DataFrame([pick("1x2", "H", 0.0, 1.80, 0.026, match="m1", active=0),
                          pick("1x2", "H", 0.0, 1.80, 0.026, match="m2")])
    sel = pool.drop(columns=["odds", "priced", "sport", "league", "kickoff", "home", "away"])
    d = dict(selections=sel, picks=picks, pool=pool, analysis=pd.DataFrame(), combos=pd.DataFrame(),
             matches=pd.DataFrame(), info={}, tables={})
    out = webdata.sanitize(d, s, NOW)
    assert list(webdata.daily_picks(out["pool"], NOW)["match_id"]) == ["m2"]
    assert out["selections"].set_index("match_id")["tier"]["m3"] == "revisar"


def combo_inputs(legs):
    matches = {f"m{i}": dict(id=f"m{i}", home=f"L{i}", away=f"V{i}", league=lg, sport="football", kickoff=KO)
               for i, lg in enumerate(["laliga", "premier", "seriea"][:len(legs)])}
    preds = pd.DataFrame([dict(pool_row(f"m{i}", p=p, odds=o, tier=t), label="x") for i, (p, o, t) in enumerate(legs)])
    return preds, matches


def test_combos_fall_back_to_recommended_picks_with_min_125():
    # ninguna pata llega al 72 % ni al 65 %: antes no salía nada
    preds, matches = combo_inputs([(0.60, 1.68, "moderado"), (0.58, 1.75, "valor"), (0.55, 1.84, "moderado")])
    combos = build_combos(preds, matches, Settings())
    assert {"segura", "equilibrada", "valor"} <= {c["risk"] for c in combos}
    seg = [c for c in combos if c["risk"] == "segura"][0]
    assert len(seg["legs"]) == 2 and seg["stake"] == 0 and all(l["relaxed"] for l in seg["legs"])
    assert all(l["price"] >= 1.25 for c in combos for l in c["legs"])
    low, m2 = combo_inputs([(0.79, 1.22, "solida"), (0.79, 1.23, "solida")])
    assert not build_combos(low, m2, Settings())


def test_started_combo_does_not_block_the_profile_for_the_whole_day(tmp_path):
    db = DB(tmp_path / "c.db")

    def combo(sig, first):
        return dict(risk="segura", bookmaker="bet365", legs=[], odds=1.7, prob=0.6, ev=0.02, stake=0.5, signature=sig,
                    sports="football", first_kickoff=first, tier="solida")
    t0 = datetime(2026, 12, 8, 8, tzinfo=timezone.utc)
    persist_combos(db, [combo("a", (t0 + timedelta(hours=4)).isoformat())], t0.isoformat(), t0)
    t1 = t0 + timedelta(hours=2)  # aún no ha empezado: sigue la de la mañana
    assert persist_combos(db, [combo("b", KO)], t1.isoformat(), t1) == []
    t2 = t0 + timedelta(hours=6)  # ya empezó: otra jugable, sin stake para no medir dos veces el mismo día
    assert [c["stake"] for c in persist_combos(db, [combo("c", KO)], t2.isoformat(), t2)] == [0.0]
    assert db.conn.execute("SELECT COUNT(*) FROM combos WHERE stake > 0").fetchone()[0] == 1
    db.close()


def _api(tmp_path, monkeypatch, remaining, spent, refreshed_h=None):
    s = Settings(odds_api_key="k", db_path=tmp_path / "o.db")
    db = DB(s.db_path)
    db.set("odds_api_remaining", remaining)
    db.set(f"oa_spent_{NOW:%Y-%m-%d}", spent)
    if refreshed_h is not None:
        for lg in ("nba", "laliga"):
            db.set(f"odds_refresh_{lg}", (NOW - timedelta(hours=refreshed_h)).isoformat())
    api = OddsAPI(s, db)
    start = (NOW + timedelta(hours=5)).isoformat().replace("+00:00", "Z")
    event = dict(commence_time=start, home_team="A", away_team="B", bookmakers=[dict(
        key="pinnacle", markets=[dict(key="h2h", outcomes=[dict(name="A", price=1.9), dict(name="B", price=2.0)])])])
    asked = []
    monkeypatch.setattr(api, "plan", lambda: [("nba", "basketball_nba", "h2h,spreads,totals"),
                                              ("laliga", "soccer_spain_la_liga", "h2h,totals")])
    monkeypatch.setattr(api, "upcoming_events", lambda key, now: [event])
    monkeypatch.setattr(api, "_get", lambda path, **kw: asked.append(path) or [event])
    return api, db, asked


def test_consensus_is_fetched_even_with_the_daily_quota_spent(tmp_path, monkeypatch):
    # caso real del 8-dic: 391 créditos, 15 gastados hoy → quedaban 2 y la primera liga costaba 3 → 0 cuotas
    api, db, asked = _api(tmp_path, monkeypatch, 391, 15)
    assert api.allowance_now(NOW) == 2
    assert len(api.fetch(NOW)) > 0 and asked and "ligas consultadas" in api.note
    db.close()


def test_recently_refreshed_leagues_do_not_leave_consensus_empty(tmp_path, monkeypatch):
    api, db, asked = _api(tmp_path, monkeypatch, 391, 0, refreshed_h=3)
    assert len(api.fetch(NOW)) > 0 and asked
    db.close()


def test_monthly_reserve_is_never_spent(tmp_path, monkeypatch):
    api, db, asked = _api(tmp_path, monkeypatch, 20, 0)
    assert api.fetch(NOW).empty and not asked and "reserva" in api.note
    db.close()


def test_day_table_recommendation_is_short():
    for tier, light in (("valor", "verde"), ("pronostico", "rojo"), ("pronostico", "ambar"), ("verificar", "ambar"),
                        ("solida", "verde"), ("moderado", "verde"), ("revisar", "rojo"), ("modelo", "gris")):
        assert len(webdata.short_rec(tier, light, 1.85, True)) <= 12
