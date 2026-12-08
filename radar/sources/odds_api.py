"""The Odds API (v4): consenso del mercado (Pinnacle, Betfair, 1xBet, William Hill...). OJO: no incluye bet365 España.
Plan gratis: 500 créditos/mes; /odds cuesta mercados × regiones. /sports y /events no gastan créditos."""
from __future__ import annotations

import calendar
import math
import logging
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from ..config import FOOTBALL, ODDS_MARKETS, OTHER, Settings, sport_of
from ..db import DB

log = logging.getLogger(__name__)
BASE = "https://api.the-odds-api.com/v4"


class OddsAPI:
    def __init__(self, s: Settings, db: DB):
        self.s, self.db = s, db
        self.note, self.failed = "", False  # resumen de la última consulta (para la página Estado)

    @property
    def enabled(self) -> bool:
        return bool(self.s.odds_api_key)

    def _get(self, path: str, **params):
        params["apiKey"] = self.s.odds_api_key
        r = requests.get(f"{BASE}{path}", params=params, timeout=30)
        rem = r.headers.get("x-requests-remaining")
        if rem is not None:
            self.db.set("odds_api_remaining", float(rem))
        r.raise_for_status()
        return r.json()

    def allowance_now(self, now: datetime) -> int:
        """Créditos que podemos gastar hoy: lo que queda del mes (menos la reserva) repartido entre los días que
        faltan, redondeando hacia arriba. Lo que no se gasta un día se reparte automáticamente entre los siguientes."""
        today = now.strftime("%Y-%m-%d")
        spent = self.db.get(f"oa_spent_{today}", 0)
        remaining = self.db.get("odds_api_remaining", 500) + spent - self.s.odds_reserve
        days_left = calendar.monthrange(now.year, now.month)[1] - now.day + 1
        return int(max(0, math.ceil(remaining / max(days_left, 1)) - spent))

    def run_budget(self, now: datetime) -> int:
        """Créditos de ESTA ejecución: el cupo del día repartido entre las ejecuciones que quedan (cada 3 h), con un
        mínimo de 3 (una liga con 1X2, hándicap y totales). Antes la primera ejecución del día se gastaba todo de
        madrugada y el resto del día quedaba en «0/1»."""
        left = self.allowance_now(now)
        runs_left = max(1, math.ceil((24 - now.astimezone(timezone.utc).hour) / 3))
        return min(left, max(3, math.ceil(left / runs_left)))

    def plan(self) -> list[tuple[str, str, str]]:
        """(liga, clave de The Odds API, mercados) para todo lo que hay que seguir."""
        act = self.s.active_sports
        out = []
        if "football" in act:
            for k, v in FOOTBALL.items():
                cup = v["fd"] is None and not v.get("fdn")
                if v.get("odds") and (cup or self.s.odds_api_football):
                    out.append((k, v["odds"], "h2h" if cup else ODDS_MARKETS["football"]))
        for k, v in OTHER.items():
            if v["sport"] in act:
                out.append((k, v["odds"], ODDS_MARKETS[v["sport"]]))
        if "tennis" in act:
            try:
                for sp in self._get("/sports"):  # gratis
                    key = sp["key"]
                    if sp.get("active") and (key.startswith("tennis_atp_") or key.startswith("tennis_wta_")):
                        out.append((key, key, ODDS_MARKETS["tennis"]))
            except requests.RequestException as e:
                log.warning("sports: %s", e)
        return out

    def upcoming_events(self, sport_key: str, now: datetime) -> list[dict]:
        try:
            evs = self._get(f"/sports/{sport_key}/events")
        except requests.RequestException as e:
            log.warning("events %s: %s", sport_key, e)
            return []
        limit = now + timedelta(hours=self.s.odds_lookahead_h)
        return [e for e in evs if now < datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00")) <= limit]

    def candidates(self, now: datetime, forced: bool = False) -> list[tuple]:
        """Ligas a consultar, por prioridad: juegan en 24 h, sin pedir en 24 h, principales, la que antes empieza.
        forced: ignora los plazos de refresco (salvo la última hora) y mira solo las ligas que juegan en 24 h."""
        out = []
        for league, key, markets in self.plan():
            last = self.db.get(f"odds_refresh_{league}")
            age_h = (now - datetime.fromisoformat(last)).total_seconds() / 3600 if last else 1e9
            if age_h < (1 if forced else self.s.odds_min_refresh_h):
                continue
            evs = self.upcoming_events(key, now)  # gratis
            if not evs:
                continue
            first = min(e["commence_time"] for e in evs)
            to_first = (datetime.fromisoformat(first.replace("Z", "+00:00")) - now).total_seconds() / 3600
            # el presupuesto se gasta donde importa: cada 6 h si la liga juega en las próximas 24 h, si no una vez al día
            if to_first > 24 and (forced or age_h < 24):
                continue
            prio = FOOTBALL.get(league, {}).get("tier", 1)
            out.append((to_first > 24, age_h < 24, prio, first, league, key, markets))
        return sorted(out)

    def fetch(self, now: datetime | None = None) -> pd.DataFrame:
        if not self.enabled:
            return pd.DataFrame()
        now = now or datetime.now(timezone.utc)
        usable = int(max(0, self.db.get("odds_api_remaining", 500) - self.s.odds_reserve))
        # (v10) aunque el cupo del día esté gastado, cada ejecución dispone de ODDS_RUN_MIN créditos: lo que se
        # adelanta hoy se descuenta solo del reparto de los días siguientes y la reserva del mes no se toca
        budget = min(usable, max(self.run_budget(now), self.s.odds_run_min))
        log.info("The Odds API: quedan %s créditos este mes · hoy %s · esta ejecución %s",
                 self.db.get("odds_api_remaining", "?"), self.allowance_now(now), budget)
        if budget <= 0:
            self.note = f"saldo en la reserva de {self.s.odds_reserve} créditos: no se consulta"
            return pd.DataFrame()
        n_regions = len(self.s.odds_regions.split(","))
        cands = self.candidates(now) or self.candidates(now, forced=True)
        rows, spent, asked, errors = [], 0, [], 0
        for *_, league, key, markets in cands:
            cost = len(markets.split(",")) * n_regions
            # la primera liga se pide siempre (nunca consenso a 0 habiendo saldo); el resto, si cabe en el cupo
            if cost > usable - spent or (asked and spent + cost > budget):
                continue
            try:
                data = self._get(f"/sports/{key}/odds", regions=self.s.odds_regions, markets=markets, oddsFormat="decimal")
            except requests.RequestException as e:
                log.warning("odds %s: %s", league, e)
                errors += 1
                continue
            spent += cost
            asked.append(league)
            # /odds devuelve TODOS los partidos de la liga (también los de dentro de 2 semanas). Solo guardamos los de
            # la ventana: lo de más allá se quedaría viejo en la base y contaminaría el consenso días después.
            limit = now + timedelta(hours=self.s.odds_lookahead_h)
            data = [e for e in data if now < datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00")) <= limit]
            rows += parse_odds(data, league, now)
            self.db.set(f"odds_refresh_{league}", now.isoformat())
        today = now.strftime("%Y-%m-%d")
        self.db.set(f"oa_spent_{today}", self.db.get(f"oa_spent_{today}", 0) + spent)
        self.failed = bool(errors) and not asked
        self.note = (f"{len(asked)} ligas consultadas ({spent} créditos)" if asked else
                     f"la consulta falló en {errors} ligas" if errors else
                     "ninguna liga pendiente de refrescar con partidos en 24 h")
        return pd.DataFrame(rows)

    def fetch_scores(self, league: str) -> list[dict]:
        """Resultados de los últimos 3 días (2 créditos). Para ligas sin otra fuente de resultados."""
        if not self.enabled:
            return []
        key = FOOTBALL.get(league, {}).get("odds") or OTHER.get(league, {}).get("odds") or league
        try:
            return self._get(f"/sports/{key}/scores", daysFrom=3)
        except requests.RequestException as e:
            log.warning("scores %s: %s", league, e)
            return []


def parse_odds(events: list[dict], league: str, now: datetime | None = None) -> list[dict]:
    sport = sport_of(league)
    rows = []
    for ev in events:
        base = dict(sport=sport, league=league, kickoff=ev["commence_time"].replace("Z", "+00:00"),
                    home=ev["home_team"], away=ev["away_team"], source="the-odds-api")
        for bk in ev.get("bookmakers", []):
            # hora real de la cuota según la casa (last_update); si no viene, la de la consulta
            stamp = bk.get("last_update") or (now.isoformat() if now else None)
            if stamp:
                base_bk = {**base, "fetched_at": pd.Timestamp(stamp).tz_convert("UTC").isoformat()
                           if pd.Timestamp(stamp).tzinfo else pd.Timestamp(stamp).tz_localize("UTC").isoformat()}
            else:
                base_bk = base
            for m in bk.get("markets", []):
                outs = m.get("outcomes", [])
                three_way = any(o["name"] == "Draw" for o in outs)
                for o in outs:
                    price = o.get("price")
                    if not price or price <= 1:
                        continue
                    side = "H" if o["name"] == ev["home_team"] else "A" if o["name"] == ev["away_team"] else "D"
                    row = {**base_bk, "bookmaker": bk["key"], "price": float(price)}
                    if m["key"] == "h2h":
                        rows.append({**row, "market": "1x2" if three_way else "ml", "selection": side, "point": 0.0})
                    elif m["key"] == "spreads" and o.get("point") is not None and side in "HA":
                        pt = float(o["point"]) if side == "H" else -float(o["point"])  # siempre hándicap del local
                        rows.append({**row, "market": "spread", "selection": side, "point": pt})
                    elif m["key"] == "totals" and o.get("point") is not None:
                        rows.append({**row, "market": "ou", "selection": "O" if o["name"].lower() == "over" else "U",
                                     "point": float(o["point"])})
                    elif m["key"] == "btts":
                        rows.append({**row, "market": "btts", "selection": "Y" if o["name"].lower() == "yes" else "N",
                                     "point": 0.0})
    return rows
