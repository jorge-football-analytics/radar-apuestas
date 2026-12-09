"""Evaluación de cada selección SOLO con la cuota de bet365.

(v11) Cuota CONFIRMADA = bet365 de una API en vivo (OddsPapi o The Odds API), de las últimas B365_CONFIRM_MAX_AGE_H
horas (4) y como mucho un MAX_B365_GAP (+4 %) por encima del precio justo. Solo ella dispara recomendaciones. Los CSV
de football-data (cuotas de apertura de martes y viernes) no entran en la evaluación: son histórico y calibración.

La probabilidad de referencia es el mercado sin margen, calculado SOLO con casas válidas (mercado completo, margen
creíble y cuotas tomadas a la misma hora que la de bet365). Si hay casas sharp (Pinnacle, exchanges) se usan solo
ellas. bet365 nunca entra en su propio consenso. El modelo propio solo pesa en los deportes no congelados.
Niveles (todos con cuota entre MIN_ODDS y MAX_ODDS, por defecto 1,30-2,60):
  valor      → «Élite» en la web. Cuota de bet365 confirmada, reciente y coherente, valor esperado entre MIN_EV y MAX_EV
  solida     → «Sólida». Probabilidad ≥ SOLID_MIN_PROB y bet365 paga al menos el precio justo limpio
               (valor esperado ≥ SOLID_MIN_EV, −0,5 %). No es ventaja: es no regalar margen. Base de las combinadas
  verificar  → «Cuota objetivo»: sin cuota confirmada y el resto del mercado sugiere valor: se indica la cuota mínima
               rentable. Nunca se registra en el seguimiento
  revisar    → valor esperado > MAX_EV: casi siempre es un error de datos. Nunca se apuesta (stake 0)
  pronostico → la mejor opción del partido aunque no tenga ventaja (información, no recomendación)
Telegram (elite=1) → 'valor' + referencia sharp (Pinnacle/exchange) + EV ≥ ALERT_EV + cuota y probabilidad razonables
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from .calib import estimate as calib_estimate, ratio as calib_ratio
from .config import DEFAULT_WEIGHT, SPORTS, Settings, book_name, sport_of
from .model.derived import derived_probs
from .model.markets import GROUPS, SHARP, book_market_ok, label, market_fair_probs, odds_times

EXCLUDE_BOOKS = {"max", "avg"}
LIVE_SOURCES = {"oddspapi", "the-odds-api"}   # únicas fuentes que pueden confirmar una cuota de bet365
STATIC_SOURCES = {"football-data"}            # CSV de apertura: solo histórico y calibración


@dataclass
class Candidate:
    match_id: str
    sport: str
    league: str
    kickoff: str
    home: str
    away: str
    market: str
    selection: str
    point: float
    label: str
    p_model: float | None
    p_market: float
    p_final: float
    odds: float  # cuota de bet365 (o estimada si tier = verificar)
    bookmaker: str
    b365_odds: float | None
    ev: float
    stake: float
    confidence: str
    reasons: str
    n_books: int
    risk: str
    tier: str
    verified: int
    min_odds: float
    elite: int
    score: float
    ev_b365: float | None = None
    n_sharp: int = 0
    price_src: str = "bet365"   # bet365 · mercado (mejor cuota real de otra casa) · bet365_vieja · estimada
    ref_book: str | None = None
    b365_est: float | None = None
    ref_price: float | None = None   # mejor cuota real de la otra casa (la operable es la estimación de bet365)
    ref_age_h: float | None = None

    def as_row(self) -> dict:
        return asdict(self)


def drop_static(odds: pd.DataFrame) -> pd.DataFrame:
    """(v11) Fuera las cuotas de ficheros estáticos: ni cuota de bet365 ni consenso del momento."""
    return odds[~odds["source"].isin(STATIC_SOURCES)] if "source" in odds else odds


def book_mismatch(odds: pd.DataFrame, s: Settings) -> bool:
    """(v11) El 1X2/ganador de bet365 que llega de la API contradice al consenso (probabilidades sin margen que difieren
    más de BOOK_MISMATCH_GAP): los datos de bet365 de ese partido están mal y no se confirma ninguno de sus mercados
    (Granada-Tenerife: favorito el visitante en bet365 y el local en Pinnacle)."""
    fair = market_fair_probs(odds, exclude={s.book}, max_overround=s.max_overround, exchange_band=s.exchange_overround)
    for market in ("1x2", "ml"):
        b = odds[(odds["bookmaker"] == s.book) & (odds["market"] == market)]
        pr = b.drop_duplicates("selection", keep="last").set_index("selection")["price"]
        sels = GROUPS[market]
        if not all(x in pr and (market, x, 0.0) in fair for x in sels):
            continue
        total = sum(1 / float(pr[x]) for x in sels)
        return any(abs(1 / float(pr[x]) / total - fair[(market, x, 0.0)][0]) > s.book_mismatch_gap for x in sels)
    return False


def min_odds_for(tier: str, p: float, s: Settings) -> float:
    """Cuota mínima a exigir en bet365 (redondeada hacia arriba): élite = con la ventaja mínima; resto (incluida la
    cuota objetivo) = precio justo del consenso, la mínima rentable."""
    need = (1 + s.min_ev) / p if tier == "valor" else 1 / p
    return math.ceil(need * 100 - 1e-9) / 100


def too_short(p, price, s: Settings) -> bool:
    """(v10) Mercado irrelevante: la cuota justa o la cuota ofrecida no llegan a MIN_SHOW_ODDS (1,25)."""
    if p is not None and not pd.isna(p) and p > 0 and 1 / p < s.min_show_odds - 1e-9:
        return True
    return price is not None and not pd.isna(price) and float(price) < s.min_show_odds - 1e-9


def off_market(p_mkt, price, s: Settings) -> bool:
    """(v10) La cuota supera en más de MAX_B365_GAP (4 %) al precio justo del consenso: desfasada o mal publicada."""
    if p_mkt is None or price is None or pd.isna(p_mkt) or pd.isna(price):
        return False
    return float(p_mkt) * float(price) - 1 > s.max_market_gap + 1e-9


def risk_of(p: float) -> str:
    return "bajo" if p >= 0.60 else "medio" if p >= 0.40 else "alto"


def kelly_stake(p: float, odds: float, s: Settings) -> float:
    edge = p * odds - 1
    if edge <= 0 or odds <= 1 or edge > s.max_ev:  # un 'valor' enorme es un error de datos: nunca se apuesta
        return 0.0
    f = edge / (odds - 1) * s.kelly_fraction
    return round(min(f, s.max_stake_pct) * s.bankroll, 2)


def rec_stake(tier: str, p: float, odds: float, s: Settings) -> float:
    """Stake recomendado en euros (queda registrado y se liquida solo): Kelly fraccionado si hay ventaja; las sólidas
    a precio justo (sin ventaja) llevan un stake fijo pequeño para poder medirlas; el resto, 0."""
    if tier not in ("valor", "solida", "moderado", "cuota_alta"):
        return 0.0
    k = kelly_stake(p, odds, s)
    if k > 0:
        return k
    if tier == "solida" and p * odds - 1 >= s.solid_min_ev:
        return round(s.flat_stake_pct * s.bankroll, 2)
    return 0.0


def model_weight(sport: str, market: str, weights: dict[str, float], s: Settings) -> float:
    if sport in s.frozen_sports:
        return 0.0
    return float(weights.get(f"{sport}|{market}", DEFAULT_WEIGHT.get(sport, 0.2)))


def _b365_markets(odds: pd.DataFrame, s: Settings) -> tuple[dict, dict]:
    """Por (mercado, línea): ¿el mercado de bet365 está completo y es coherente? y hora de la cuota de bet365."""
    ok, ref = {}, {}
    b = odds[odds["bookmaker"] == s.book]
    if b.empty:
        return ok, ref
    times = odds_times(b)
    for (market, point), g in b.groupby(["market", "point"]):
        pr = g.drop_duplicates("selection", keep="last").set_index("selection")["price"]
        if market == "dc":  # doble oportunidad: las tres suman ~2 (cada resultado está en dos selecciones)
            complete = all(x in pr for x in ("1X", "12", "X2"))
            ok[(market, float(point))] = complete and 1.98 <= sum(1 / float(pr[x]) for x in ("1X", "12", "X2")) <= 2.30
        else:
            sels = GROUPS.get(market) or []
            complete = bool(sels) and all(x in pr for x in sels)
            ok[(market, float(point))] = complete and book_market_ok(
                s.book, [float(pr[x]) for x in sels], s.max_overround_b365, s.exchange_overround)
        if times is not None:
            ref[(market, float(point))] = times.loc[g.index].max()
    return ok, ref


# casas que no operan en Europa o con cuotas poco fiables: nunca sirven de cuota de referencia operable
OFFSHORE = {"gtbets", "mybookieag", "betonlineag", "everygame", "betanysports", "lowvig", "bovada", "betus",
            "onexbet", "max", "avg"}


def ref_price(odds: pd.DataFrame, market: str, sel: str, point: float, s: Settings, now_ts=None,
              exclude: set | None = None) -> dict | None:
    """Mejor cuota REAL disponible en casas generalistas (sin bet365, exchanges ni casas offshore) para usarla como
    precio de referencia operable cuando bet365 no tiene cuota reciente. Solo cuentan casas con el mercado completo,
    margen creíble y cuota de las últimas REF_MAX_AGE_H horas. Protección contra cuotas sueltas: si la mejor supera
    en más de un 4 % a la segunda, se usa la segunda."""
    exclude = (exclude or set()) | {s.book} | set(SHARP) | OFFSHORE
    g = odds[(odds["market"] == market) & (odds["point"] == point) & ~odds["bookmaker"].isin(exclude)]
    if g.empty:
        return None
    times = odds_times(g)
    sels = GROUPS.get(market) or []
    quotes = []
    for bk, gb in g.groupby("bookmaker"):
        pr = gb.drop_duplicates("selection", keep="last").set_index("selection")["price"]
        if sel not in pr or not sels or not all(x in pr for x in sels):
            continue
        if not book_market_ok(bk, [float(pr[x]) for x in sels], s.max_overround, s.exchange_overround):
            continue
        if now_ts is not None and times is not None:
            t = times.loc[gb.index].max()
            if pd.isna(t) or (now_ts - t).total_seconds() / 3600 > s.ref_max_age_h:
                continue
        age = None
        if now_ts is not None and times is not None:
            t = times.loc[gb.index].max()
            age = (now_ts - t).total_seconds() / 3600 if pd.notna(t) else None
        quotes.append((float(pr[sel]), bk, age))
    if not quotes:
        return None
    quotes.sort(key=lambda q: q[0], reverse=True)
    best, book, age = quotes[0]
    if len(quotes) >= 2 and best > quotes[1][0] * 1.04:
        best, book, age = quotes[1]
    return dict(price=best, book=book, n=len(quotes), age_h=age, median=float(np.median([q[0] for q in quotes])))


def evaluate_match(match: dict, odds: pd.DataFrame, model_probs: dict | None, weights: dict[str, float],
                   s: Settings, notes: list[str] | None = None, now: datetime | None = None,
                   context: dict | None = None) -> tuple[list[Candidate], list[dict]]:
    """Devuelve (selecciones a mostrar, todas las predicciones del partido)."""
    sport = match.get("sport") or sport_of(match["league"])
    unit = SPORTS[sport]["unidad"]
    odds = drop_static(odds[~odds["bookmaker"].isin(EXCLUDE_BOOKS)])
    live = odds["source"].isin(LIVE_SOURCES) if "source" in odds else False
    odds = odds[(odds["bookmaker"] != s.book) | live]
    if book_mismatch(odds, s):
        odds = odds[odds["bookmaker"] != s.book]
        notes = (notes or []) + ["La cuota de bet365 recibida no cuadra con el consenso en este partido: descartada"]
    b365_ok, b365_time = _b365_markets(odds, s)
    valid: dict = {}
    fair = market_fair_probs(odds, exclude={s.book}, ref_times=b365_time, max_gap_h=s.max_odds_gap_h,
                             max_overround=s.max_overround, exchange_band=s.exchange_overround, valid_books=valid)
    # (v8) si la cuota de bet365 de un mercado es vieja frente al resto (ninguna referencia a menos de MAX_ODDS_GAP_H),
    # antes se perdía el mercado entero. Ahora el precio justo sale de las cuotas actuales y esa cuota de bet365 no se
    # compara con ellas (no es de la misma hora): se usa la estimación calibrada y la de bet365 queda como dato
    unsynced: set = set()
    sh = odds[odds["bookmaker"].isin(SHARP)]
    sharp_time: dict = {}
    if not sh.empty:
        tt = odds_times(sh)
        if tt is not None:
            for (mk, pt), g in sh.groupby(["market", "point"]):
                sharp_time[(mk, float(pt))] = tt.loc[g.index].max()
    if b365_time:
        valid_all: dict = {}
        fair_all = market_fair_probs(odds, exclude={s.book}, max_overround=s.max_overround,
                                     exchange_band=s.exchange_overround, valid_books=valid_all)
        for k, v in fair_all.items():
            if k not in fair:
                fair[k] = v
                unsynced.add((k[0], float(k[2])))
                if (k[0], k[2]) in valid_all:
                    valid[(k[0], k[2])] = valid_all[(k[0], k[2])]
    # mercados derivados del precio justo (doble oportunidad, más/menos, ambos marcan, hándicap): misma referencia
    # (y mismas casas válidas) que el mercado principal del que salen
    context = context or {}
    lines = {mk: sorted(set(odds.loc[odds["market"] == mk, "point"].astype(float))) for mk in ("ou", "spread")}
    derived = derived_probs(sport, match["league"], fair, lines, context.get("goal_avg"), context.get("model_total"))
    base_key = ("1x2", "H", 0.0) if sport == "football" else ("ml", "H", 0.0)
    derived_keys = set()
    goal_line_known = ("ou", "O", 2.5) in fair  # línea real de goles del mercado (si no, el total es una suposición)
    if derived and base_key in fair:
        _, nb, ns = fair[base_key]
        for k, p_d in derived.items():
            if k not in fair and 0.0 < p_d < 1.0:
                fair[k] = (p_d, nb, ns)
                derived_keys.add(k)
    now_ts = pd.Timestamp(now) if now is not None else None
    if now_ts is not None and now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")
    preds, cands = [], []
    for (market, sel, point), (p_mkt, n_books, n_sharp) in fair.items():
        is_derived = (market, sel, point) in derived_keys
        p_mod = model_probs.get((market, sel, point)) if model_probs else None
        w = model_weight(sport, market, weights, s) if p_mod is not None else 0.0
        # (v8) no favoritos (cuota justa > SHRINK_ODDS) y empates: el modelo propio no pesa (todo hacia el precio
        # sharp) y, si no hay casa sharp, el consenso de casas blandas se recorta un LONGSHOT_HAIRCUT
        risky = sel == "D" or 1 / max(p_mkt, 1e-6) > s.shrink_odds
        if risky:
            w = 0.0
        p_base = p_mkt * (1 - s.longshot_haircut) if risky and n_sharp < 1 else p_mkt
        p = w * p_mod + (1 - w) * p_base if p_mod is not None else p_base
        preds.append(dict(match_id=match["id"], market=market, selection=sel, point=point,
                          p_model=p_mod, p_market=p_mkt, p_final=p))
        g = odds[(odds["market"] == market) & (odds["selection"] == sel) & (odds["point"] == point)]
        b365 = g.loc[g["bookmaker"] == s.book, "price"]
        b365_bad = not b365.empty and not b365_ok.get((market, point), False)
        coherent = not b365.empty and not b365_bad
        age_h = None
        if coherent:
            tm = b365_time.get((market, point))
            if now_ts is not None and tm is not None and pd.notna(tm):
                age_h = (now_ts - tm).total_seconds() / 3600
        # (v11) cuota de bet365 vigente: reciente y de la misma hora que la referencia; confirmada si además no está
        # por encima del consenso más de MAX_B365_GAP
        current = (coherent and (age_h is None or age_h <= s.b365_confirm_max_age_h)
                   and (market, float(point)) not in unsynced)
        off = current and off_market(p_mkt, float(b365.max()), s)
        confirmed = current and not off
        soft = g.loc[~g["bookmaker"].isin(SHARP) & ~g["bookmaker"].isin(OFFSHORE) & (g["bookmaker"] != s.book), "price"]
        ref = None if current or is_derived else ref_price(odds, market, sel, point, s, now_ts)
        ref_book = ref_px = ref_age = None
        if current:
            price, price_src = float(b365.max()), "bet365"
        elif ref:
            # cuota objetivo: lo que pagaría hoy bet365 = la de referencia × factor calibrado por rango de cuota
            ref_px, ref_book, ref_age = ref["price"], ref["book"], ref["age_h"]
            factor = (1 - s.b365_ref_discount) if s.b365_ref_discount > 0 else calib_ratio(ref_px, context.get("b365_calib"))
            price, price_src = round(ref_px * factor, 2), "mercado"
        elif coherent:
            price, price_src = float(b365.max()), "bet365_vieja"
        else:
            if soft.empty and not is_derived and not n_sharp:
                continue
            # estimación de lo que pagaría una casa 'blanda' como bet365 (sin cuotas blandas: precio justo)
            price, price_src = (float(np.median(soft)) if not soft.empty else round(1 / max(p_mkt, 1e-6), 3)), "estimada"
        # (v10) cuota < 1,25: queda la probabilidad (para calibrar) pero sin nivel: no se muestra en ningún sitio
        if too_short(p, price, s):
            continue
        if price_src in ("bet365", "mercado"):
            b365_est = price
        elif coherent:
            b365_est = float(b365.max())
        elif not soft.empty:
            b365_est = calib_estimate(float(soft.max()), context.get("b365_calib"))
        else:
            b365_est = None
        ev = p * price - 1
        ev_mod = (p_mod * price - 1) if p_mod is not None else None
        ev_mkt = p_mkt * price - 1
        if ev_mkt > 0 and n_sharp >= 1 and n_books >= 3 and (ev_mod is None or ev_mod > 0):
            conf = "alta"
        elif ev_mkt > 0 and (n_books >= s.min_books or n_sharp >= 1):
            conf = "media"
        else:
            conf = "baja"
        # referencia suficiente: MIN_BOOKS casas válidas, o Pinnacle válido y a la misma hora (vale por sí solo:
        # es justo lo que trae OddsPapi en la misma consulta que bet365)
        enough = n_books >= s.min_books or "pinnacle" in valid.get((market, point), set())
        in_range = s.min_odds <= price <= s.max_odds
        ok = p >= s.min_prob and in_range and enough
        # un mercado derivado solo puede ser Élite con referencia sharp y, si depende del número de goles, con una
        # línea real de más/menos del mercado (la doble oportunidad sale exacta del 1X2 y no lo necesita)
        # NBA/NFL: el hándicap y el total derivados del moneyline usan una normal sobre el margen, demasiado gruesa
        # para declarar ventaja (en la NFL los márgenes se concentran en 3 y 7): solo información
        goal_guess_now = is_derived and sport == "football" and market in ("ou", "btts", "spread") and not goal_line_known
        weak_derived = is_derived and (n_sharp < 1 or (sport == "football" and market in ("ou", "btts", "spread")
                                                       and not goal_line_known) or sport in ("basketball", "nfl"))
        strict_ok = not weak_derived and not goal_guess_now
        # (v8) consenso para Élite y Cuota alta: referencia sharp y, si hay modelo propio, que no lo contradiga; en no
        # favoritos y empates, además, un valor mínimo mayor (RISKY_MIN_EV)
        agree = p_mod is None or p_mod >= p_mkt - s.consensus_gap
        consensus = n_sharp >= 1 and agree and (not risky or ev >= s.risky_min_ev)
        # (v9) Élite solo con la cuota operable y la referencia sharp recientes (≤ ELITE_MAX_AGE_H) y de la misma hora
        p_age = age_h if confirmed else None
        st_ = sharp_time.get((market, float(point))) or sharp_time.get((base_key[0], 0.0))
        s_age = (now_ts - st_).total_seconds() / 3600 if now_ts is not None and st_ is not None and pd.notna(st_) else None
        fresh_elite = now_ts is None or (p_age is not None and s_age is not None and p_age <= s.elite_max_age_h
                                         and s_age <= s.elite_max_age_h and abs(p_age - s_age) <= s.elite_max_age_h)
        # (v9) NBA y hándicaps: perdían dinero (−18 % / −14 %). Más valor exigido antes de recomendar nada
        hard = sport == "basketball" or market == "spread"
        hard_ok = not hard or ev >= s.hard_min_ev
        if ev >= s.min_ev and ok and weak_derived:
            tier = "verificar" if ev <= s.max_ev else "revisar"
        elif ev >= s.min_ev and ok and not hard_ok and ev <= s.max_ev:
            tier = "pronostico"
        elif ev >= s.min_ev and ok:
            if ev > s.max_ev:
                tier = "revisar"
            elif confirmed and consensus and fresh_elite:
                tier = "valor"
            elif confirmed and not risky:
                tier = "moderado"  # ventaja sin consenso suficiente: solo valor moderado
            else:  # sin cuota confirmada: cuota objetivo; confirmada sin consenso en no favorito: no se recomienda
                tier = "pronostico" if confirmed else "verificar"
        elif ev > s.max_ev and current and enough:
            tier = "revisar"
        elif (confirmed and enough and strict_ok and consensus and sel != "D" and s.high_odds_min <= price <= s.high_odds_max
              and s.high_min_ev <= ev <= s.max_ev and p >= 0.27 and hard_ok):
            tier = "cuota_alta"
        elif (confirmed and enough and s.solid_min_odds <= price <= s.max_odds and strict_ok and p >= s.solid_min_prob
              and s.solid_min_ev <= ev <= s.max_ev and hard_ok):
            tier = "solida"
        elif (confirmed and enough and in_range and strict_ok and 0.0 <= ev < s.min_ev and p >= s.moderate_min_prob
              and not risky and not hard):
            tier = "moderado"
        else:
            tier = "pronostico"
        # (un mercado derivado sin línea del mercado no es un consenso: sin confirmar, pero no es una anomalía)
        if off and not weak_derived:
            tier = "revisar"
        elite = int(tier == "valor" and price_src == "bet365" and not is_derived and conf == "alta" and n_sharp >= 1 and ev >= s.alert_ev
                    and p >= s.alert_min_prob and s.alert_odds_min <= price <= s.alert_odds_max)
        score = ev * (1.0 if conf == "alta" else 0.7 if conf == "media" else 0.4) * min(1.0, n_books / 4)
        # (v9) prioridad a lo que mejor ha funcionado: más/menos y cuotas 1,60-2,00
        score *= (1.15 if market == "ou" else 1.0) * (1.10 if 1.60 <= price <= 2.00 else 1.0)
        reasons = [f"Probabilidad estimada {p:.0%} → cuota justa {1 / p:.2f}"]
        ref_txt = f"{n_sharp} sharp" if n_sharp else "sin casas sharp"
        if is_derived:
            reasons.append(f"Probabilidad derivada del precio justo del {'1X2' if sport == 'football' else 'ganador'}"
                           f"{' y del más/menos' if sport == 'football' else ''} ({n_books} casas válidas, {ref_txt}): "
                           f"{'modelo de goles Poisson' if sport == 'football' else 'normal sobre margen y total'}")
        elif p_mod is not None:
            reasons.append(f"Modelo {p_mod:.0%} · mercado sin margen {p_mkt:.0%} ({n_books} casas válidas, {ref_txt}, "
                           f"peso modelo {w:.0%})")
        else:
            reasons.append(f"Sin modelo propio: mercado sin margen {p_mkt:.0%} ({n_books} casas válidas, {ref_txt})")
        bname = book_name(ref_book) if ref_book else ""
        if price_src == "bet365":
            reasons.append(f"bet365 paga {price:.2f}")
        elif price_src == "mercado":
            reasons.append(f"Cuota ref. mercado {ref_px:.2f} ({bname}) → bet365 estimada {price:.2f} "
                           f"(×{price / ref_px:.3f} calibrado)"
                           + (f" · cuota de referencia de hace {ref_age:.0f} h" if ref_age and ref_age > s.ref_stale_h else ""))
        elif price_src == "bet365_vieja":
            reasons.append(f"bet365 pagaba {price:.2f}" + (f" hace {age_h:.0f} h" if age_h is not None else "")
                           + ": cuota no confirmada")
        elif b365_bad:
            reasons.append(f"La cuota de bet365 es incoherente (mercado incompleto o margen imposible) · "
                           f"casas similares pagan {price:.2f}")
        else:
            reasons.append(f"Sin cuota reciente de bet365 · casas similares pagan {price:.2f}")
        if weak_derived and tier == "verificar":
            reasons.append("Referencia débil para este mercado (sin casa sharp o sin línea de goles del mercado): "
                           "confírmalo antes de apostar")
        if tier == "revisar":
            reasons.append(f"La cuota supera en un {p_mkt * price - 1:.0%} al consenso del mercado: probablemente está "
                           f"desfasada. No apostar" if off and ev <= s.max_ev else
                           f"Valor esperado {ev:+.0%} demasiado alto: casi seguro es un error de datos. No apostar")
        if tier == "moderado":
            reasons.append("Valor moderado: ventaja ligera frente al precio justo limpio")
        if tier == "cuota_alta":
            reasons.append("Cuota alta con riesgo controlado: la cuota supera el precio justo limpio")
        if tier == "solida":
            reasons.append("Sólida: alta probabilidad y la cuota paga el precio justo (sin ventaja, sin regalar margen)")
        if notes:
            reasons += notes
        cands.append(Candidate(
            match["id"], sport, match["league"], match["kickoff"], match["home"], match["away"], market, sel, point,
            label(market, sel, point, match["home"], match["away"], unit), p_mod, p_mkt, p, price, ref_book or s.book,
            price if confirmed else None, ev, rec_stake(tier, p, price, s), conf,
            " | ".join(reasons), n_books, risk_of(p), tier, int(confirmed), min_odds_for(tier, p, s), elite,
            round(score, 4), ev if confirmed else None, n_sharp, price_src, ref_book, b365_est, ref_px, ref_age))
        goal_guess = is_derived and sport == "football" and market in ("ou", "btts", "spread") and not goal_line_known
        preds[-1].update(label=cands[-1].label, price=price, verified=int(confirmed), ev=ev, tier=tier,
                         price_src=price_src, ref_book=ref_book, b365_est=b365_est, ref_price=ref_px, ref_age_h=ref_age, derived=int(is_derived),
                         weak=int(bool(weak_derived or goal_guess)),
                         n_books=n_books, n_sharp=n_sharp, confidence=conf, b365_age_h=age_h,
                         min_odds=cands[-1].min_odds)
    # valor / verificar / revisar: la mejor por mercado. pronóstico: la mejor del partido (si no hay nada mejor)
    out: dict[tuple, Candidate] = {}
    for c in cands:
        if c.tier == "pronostico":
            continue
        k = (c.market, c.point)
        if k not in out or c.ev > out[k].ev:
            out[k] = c
    if not any(c.tier in ("valor", "verificar", "solida", "moderado", "cuota_alta") for c in out.values()):
        pron = [c for c in cands if c.tier == "pronostico" and c.p_final >= 0.35 and c.ev >= -0.06
                and (c.n_books >= s.min_books or c.n_sharp >= 1)]
        if pron:
            best = max(pron, key=lambda c: (c.price_src in ("bet365", "mercado"), c.ev + 0.05 * c.p_final))
            out[("pron",)] = best
    return list(out.values()), preds


def model_only(match: dict, probs: dict, s: Settings, notes: list[str] | None = None) -> tuple[list[Candidate], list[dict]]:
    """Partido sin cuotas todavía: pronóstico con la probabilidad del modelo y la cuota mínima a exigir en bet365."""
    sport = match.get("sport") or sport_of(match["league"])
    unit = SPORTS[sport]["unidad"]
    preds = [dict(match_id=match["id"], market=m, selection=sel, point=pt, p_model=p, p_market=None, p_final=p)
             for (m, sel, pt), p in probs.items()]
    main = {k: v for k, v in probs.items() if k[0] in ("1x2", "ml") and not too_short(v, None, s)}
    if not main:
        return [], preds
    (market, sel, point), p = max(main.items(), key=lambda kv: kv[1])
    fair = 1 / p
    reasons = [f"Aún no hay cuotas: probabilidad del modelo {p:.0%} → cuota justa {fair:.2f}",
               f"Apuesta solo si {s.book} paga {(1 + s.min_ev) / p:.2f} o más"] + (notes or [])
    c = Candidate(match["id"], sport, match["league"], match["kickoff"], match["home"], match["away"], market, sel,
                  point, label(market, sel, point, match["home"], match["away"], unit), p, float("nan"), p,
                  round(fair, 2), s.book, None, 0.0, 0.0, "modelo", " | ".join(reasons), 0, risk_of(p),
                  "pronostico", 0, round((1 + s.min_ev) / p, 2), 0, 0.0)
    return [c], preds
