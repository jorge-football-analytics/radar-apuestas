"""Fase 11: solo una cuota de bet365 de API en vivo, de las últimas 4 h y como mucho un 4 % sobre el consenso, está
confirmada. football-data (apertura de martes y viernes) nunca recomienda ni entra en el seguimiento."""
import json
from datetime import datetime, timedelta, timezone

import pandas as pd

from radar import webdata
from radar.combos import build_combos
from radar.config import Settings
from radar.db import DB, TRACKED_TIERS
from radar.learn import settle
from radar.pipeline import analysis_rows, persist_combos, save_analysis, save_picks, save_selections
from radar.value import evaluate_match

NOW = datetime(2026, 12, 9, 12, tzinfo=timezone.utc)
KO = (NOW + timedelta(hours=8)).isoformat()


def match(i=0, home="Castellon", away="Eibar"):
    return dict(id=f"laliga2|2026-12-09|{home}|{away}", sport="football", league="laliga2", kickoff=KO, home=home,
                away=away)


def rows(book, prices, source="the-odds-api", market="ou", sels="OU", point=2.5, hours=0.5):
    t = (NOW - timedelta(hours=hours)).isoformat()
    return [dict(bookmaker=book, market=market, selection=x, point=point, price=p, fetched_at=t, source=source)
            for x, p in zip(sels, prices)]


def castellon(b365_source="football-data", under=2.15, hours=0.5):
    """El caso real: menos de 2,5 a 2,15 en el CSV (hoy 1,95 en bet365) con Pinnacle a 2,00."""
    return pd.DataFrame(rows("pinnacle", [1.88, 2.00]) + rows("williamhill", [1.83, 1.95]) +
                        rows("unibet_se", [1.85, 1.96]) + rows("bet365", [1.67, under], b365_source, hours=hours))


def under(odds, s=None):
    _, preds = evaluate_match(match(), odds, None, {}, s or Settings(), now=NOW)
    return [p for p in preds if p["market"] == "ou" and p["selection"] == "U" and p["point"] == 2.5][0]


def test_football_data_price_is_never_confirmed_nor_recommended():
    p = under(castellon())
    assert p["verified"] == 0 and p["price_src"] == "mercado" and p["price"] != 2.15
    assert p["tier"] not in TRACKED_TIERS
    cands, _ = evaluate_match(match(), castellon(), None, {}, Settings(), now=NOW)
    assert all(c.tier not in TRACKED_TIERS and c.stake == 0 and c.b365_odds is None and c.elite == 0 for c in cands)
    # ni su consenso: un partido que solo está en el CSV no genera ninguna selección con precio
    only_csv = castellon().assign(source="football-data")
    assert evaluate_match(match(), only_csv, None, {}, Settings(), now=NOW) == ([], [])


def test_only_a_recent_live_quote_close_to_the_consensus_is_confirmed():
    ok = under(castellon("oddspapi", 2.08))
    assert ok["verified"] == 1 and ok["price_src"] == "bet365" and ok["tier"] in TRACKED_TIERS
    assert under(castellon("the-odds-api", 2.08))["verified"] == 1
    old = under(castellon("oddspapi", 2.08, hours=4.5))
    assert old["verified"] == 0 and old["tier"] not in TRACKED_TIERS
    high = under(castellon("oddspapi", 2.20))  # +6 % sobre el justo
    assert high["verified"] == 0 and high["tier"] == "revisar"


def test_bet365_block_that_contradicts_the_consensus_is_discarded():
    """Granada-Tenerife: OddsPapi daba favorito al visitante y Pinnacle al local; su menos de 3,5 no es fiable."""
    o = pd.DataFrame(rows("pinnacle", [1.95, 3.42, 4.30], market="1x2", sels="HDA", point=0.0) +
                     rows("bet365", [3.60, 3.30, 1.83], "oddspapi", market="1x2", sels="HDA", point=0.0) +
                     rows("pinnacle", [1.95, 1.90]) +
                     rows("bet365", [3.40, 1.30], "oddspapi", point=3.5))
    cands, preds = evaluate_match(match(1, "Granada", "Tenerife"), o, None, {}, Settings(), now=NOW)
    assert all(p.get("verified", 0) == 0 and p.get("price_src") != "bet365" for p in preds)
    assert all(c.tier not in TRACKED_TIERS for c in cands)


def test_target_price_is_shown_but_never_tracked_nor_settled(tmp_path):
    s, m = Settings(), match()
    # William Hill paga de más: hay «valor» estimado → cuota objetivo, no recomendación
    generous = pd.concat([castellon(), pd.DataFrame(rows("betsson", [1.75, 2.18]) + rows("leovegas", [1.75, 2.18]))])
    cands, preds = evaluate_match(m, generous, None, {}, s, now=NOW)
    target = [c for c in cands if c.tier == "verificar"]
    assert target and all(c.stake == 0 and abs(c.min_odds - 1 / c.p_final) < 0.011 for c in target)
    row = analysis_rows(pd.DataFrame(preds), {m["id"]: m}, NOW, s)[0]
    assert row["recommendation"].startswith("Cuota objetivo") and row["b365_odds"] is None
    assert not build_combos(pd.DataFrame(preds), {m["id"]: m}, s)

    db = DB(tmp_path / "t.db")
    db.execute("INSERT INTO matches (id, league, kickoff, home, away, sport) VALUES (?,?,?,?,?,?)",
               (m["id"], m["league"], m["kickoff"], m["home"], m["away"], m["sport"]))
    save_picks(db, cands, NOW.isoformat(), NOW)
    assert db.conn.execute("SELECT COUNT(*) FROM picks WHERE locked=1 OR stake > 0").fetchone()[0] == 0
    leg = dict(match_id=m["id"], market="ou", selection="U", point=2.5, price=2.07)
    persist_combos(db, [dict(risk="segura", bookmaker="bet365", legs=[leg], odds=2.07, prob=0.5, ev=0.0, stake=0.0,
                             signature="v", sports="football", first_kickoff=KO, tier="verificar")], NOW.isoformat(), NOW)
    result = pd.DataFrame([dict(league=m["league"], date=pd.Timestamp("2026-12-09"), home=m["home"], away=m["away"],
                                hg=1, ag=0)])
    assert settle(db, {"football": result}, NOW + timedelta(hours=24)) == 1
    assert db.conn.execute("SELECT COUNT(*) FROM picks WHERE won IS NOT NULL").fetchone()[0] == 0
    assert db.conn.execute("SELECT COUNT(*) FROM combos WHERE won IS NOT NULL").fetchone()[0] == 0
    db.close()
    d = webdata.load_dashboard(tmp_path / "t.db", NOW + timedelta(hours=24))
    assert d["resolved"].empty and d["resolved_combos"].empty


def test_confirmed_quote_expires_in_the_web_after_4h(tmp_path):
    s, m = Settings(), match()
    _, preds = evaluate_match(m, castellon("oddspapi", 2.08), None, {}, s, now=NOW)
    db = DB(tmp_path / "w.db")
    db.execute("INSERT INTO matches (id, league, kickoff, home, away, sport) VALUES (?,?,?,?,?,?)",
               (m["id"], m["league"], m["kickoff"], m["home"], m["away"], m["sport"]))
    save_selections(db, pd.DataFrame(preds), NOW)
    save_analysis(db, pd.DataFrame(preds), {m["id"]: m}, NOW)
    db.close()
    fresh = webdata.load_dashboard(tmp_path / "w.db", NOW + timedelta(hours=1))
    assert fresh["pool"]["priced"].any() and fresh["analysis"]["price_src"].iloc[0] == "bet365"
    later = webdata.load_dashboard(tmp_path / "w.db", NOW + timedelta(hours=5))
    assert not later["pool"]["priced"].any() and not later["pool"]["tier"].isin(TRACKED_TIERS).any()
    assert later["analysis"]["price_src"].iloc[0] == "bet365_vieja"
    assert later["analysis"]["tier"].iloc[0] not in TRACKED_TIERS


def test_pending_picks_from_csv_or_estimates_leave_the_tracking(tmp_path):
    path = tmp_path / "m.db"
    db = DB(path)
    for mid, source, book in (("csv", "football-data", "bet365"), ("est", "the-odds-api", "williamhill"),
                              ("api", "oddspapi", "bet365"), ("hecho", "football-data", "bet365")):
        db.execute("INSERT INTO odds (match_id, bookmaker, market, selection, point, price, source) VALUES "
                   "(?,?,?,?,?,?,?)", (mid, "bet365", "ou", "U", 2.5, 2.0, source))
        db.execute("INSERT INTO picks (match_id, market, selection, point, bookmaker, tier, stake, locked, won) VALUES "
                   "(?,?,?,?,?,?,?,?,?)", (mid, "ou", "U", 2.5, book, "moderado", 1.0, 1, 1 if mid == "hecho" else None))
        db.execute("INSERT INTO combos (risk, legs, stake, signature, tier, locked) VALUES (?,?,?,?,?,1)",
                   (mid, json.dumps([dict(match_id=mid, market="ou", selection="U", point=2.5)]), 0.5, mid, "solida"))
    db.set("schema_version", 3)
    db.close()
    db = DB(path)
    got = {r["match_id"]: (r["tier"], r["stake"], r["locked"]) for r in db.conn.execute("SELECT * FROM picks")}
    assert got["csv"] == got["est"] == ("verificar", 0, 0)
    assert got["api"] == got["hecho"] == ("moderado", 1.0, 1)  # lo liquidado no se reescribe
    combos = {r["risk"]: r["tier"] for r in db.conn.execute("SELECT * FROM combos")}
    assert combos["csv"] == "verificar" and combos["api"] == "solida"
    save_picks(db, [], NOW.isoformat(), NOW, {"api"})  # su cuota de bet365 resulta estar mal
    assert db.conn.execute("SELECT tier FROM picks WHERE match_id='api'").fetchone()[0] == "verificar"
    db.close()
