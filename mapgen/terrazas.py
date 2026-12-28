"""Conjuntos en terraza: un patio amurallado con sus casas sobre un zócalo de mampostería de trece metros.

El zócalo cierra tres lados y está abierto por el cuarto, el de la entrada (+z), porque la pieza se pensó para hincarla en una ladera. Dos reglas:
en llano se entierra hasta que el patio queda a ras de suelo por los cuatro costados; en cuesta, el lado abierto se mete en la montaña y la obra
de piedra solo asoma hacia el valle. Si ninguna de las dos se cumple, ahí no se pone."""
import json
from functools import lru_cache

import numpy as np

from .core import CELL, DATA, bil, near, tangents, pega, smooth01, talud
from .site import bear
from .solid import CHOCA, EDIFICIO, foot, quad, rot

RECINTO = (-10.6, 11., -13.1, 10.9)                            # tapias del patio: x0, x1, z0, z1 respecto al origen
LOSA = (-14., 14.6, -16.4, 16.6)                              # tablero de la terraza
PUERTA = np.array([4.6, 11.3])
LLANO, COTA_VISTA = 1.5, 5.                                    # desnivel bajo el conjunto hasta el que se trata como llano · mampostería que puede asomar


@lru_cache(None)
def _datos():
    d = json.loads((DATA / "edificios.json").read_text("utf8"))["terrazas"]; return d["u0"], d["v0"], np.array(d["piso"]), frozenset(d["conjuntos"])


def es(n): return n in _datos()[3]


def piso(u, v):
    """Altura del pavimento sobre el origen de la pieza."""
    u0, v0, P, _ = _datos(); x = np.clip(np.clip(u, *LOSA[:2]) - u0, 0, P.shape[1] - 1.001); y = np.clip(np.clip(v, *LOSA[2:]) - v0, 0, P.shape[0] - 1.001); i, j = x.astype(int), y.astype(int); a, b = x - i, y - j
    return (P[j, i] * (1 - a) + P[j, i + 1] * a) * (1 - b) + (P[j + 1, i] * (1 - a) + P[j + 1, i + 1] * a) * b


def _a(u, v, r): return np.hypot(np.maximum(np.maximum(r[0] - u, u - r[1]), 0), np.maximum(np.maximum(r[2] - v, v - r[3]), 0))


def forma(H, u, v, cota, llano):
    """Terreno que pide el conjunto: por dentro, bajo el pavimento; por fuera, cubriendo el canto; por el lado abierto, siempre lleno."""
    f = cota + piso(u, v); abierto = _a(u, v, (LOSA[0] - .8, LOSA[1] + .8, LOSA[2] - 1. if llano else RECINTO[3], LOSA[3] + 1.2)); borde = _a(u, v, LOSA); dentro = (u > RECINTO[0]) & (u < RECINTO[1]) & (v > RECINTO[2]) & (v < RECINTO[3]); lo = f + .06 - talud(abierto, .42); hi = f + .06 + talud(borde, .40); hi = np.where(dentro, f - .14, hi); return np.clip(H, np.minimum(lo, hi), hi)


def _ventana(W, p, R=70.):
    lo = np.maximum(((p - R) / CELL).astype(int), 0); hi = np.minimum(((p + R) / CELL).astype(int) + 2, W.n); w = (slice(lo[1], hi[1]), slice(lo[0], hi[0])); Z, X = np.mgrid[w]; return w, X * CELL - p[0], Z * CELL - p[1]


def asienta(S, b, prueba=False):
    """Da al terreno la forma que pide el conjunto. Devuelve el mayor cambio junto a una vía."""
    W = S.W; p = np.array([b["x"], b["z"]]); w, X, Z = _ventana(W, p); R = rot(b["yaw"]); u, v = X * R[0, 0] + Z * R[1, 0], X * R[0, 1] + Z * R[1, 1]; H = W.H[w]; e = S.edge[w]; N = forma(H, u, v, b["cota"], b["llano"]); fijo = (e < 1.) | (W.river_d[w] < 12); d = np.abs(N - H)
    if prueba: return float((d / (.12 + .22 * np.maximum(e, 0)))[e < 9].max(initial=0.)), float(d[W.river_d[w] < 14].max(initial=0.))
    pega(W, w, np.where(fijo, H, H + (N - H) * S.ajeno(w) * smooth01((66 - np.maximum(np.abs(X), np.abs(Z))) / 16)), "terraza"); m = _a(u, v, LOSA) < 3.; S.pad[w] |= m; S.moved[w] |= (d > .02) & ~m; return 0.


def sitio(S, L, i, lado, nombre, retiro, r):
    """Busca junto a la vía cómo asentar el conjunto: de cara a ella en llano, con la espalda abierta contra la montaña en cuesta."""
    W = S.W; t = tangents(L.p)[i]; n = np.array([-t[1], t[0]]) * lado; o = L.p[i]; yaw = bear(-n) + r.normal(0, 3.); esq = np.array([(x, z) for x in LOSA[:2] for z in LOSA[2:]])
    def en(y): ext = float(((rot(y) @ esq.T).T @ -n).max()); return o + n * (S.half(L) + retiro + ext)
    def plano(p, y):
        a, c = np.meshgrid(np.linspace(*LOSA[:2], 9), np.linspace(*LOSA[2:], 9)); a, c = a.ravel(), c.ravel(); q = p + np.c_[a, c] @ rot(y).T; h = bil(W.H, np.clip(q, 0, W.cfg.size - 3)); k = np.linalg.lstsq(np.c_[q - p, np.ones(len(q))], h, rcond=None)[0]; return q, a, c, h, k[:2]
    p = en(yaw); q, a, c, h, g = plano(p, yaw); salto = float(np.linalg.norm(g)) * 33.; llano = salto < LLANO
    if not llano:
        yaw = bear(g) + r.normal(0, 4.); p = en(yaw)
        if rot(yaw)[:, 1] @ -n < -.3: return None               # la vía pasa por abajo: la entrada quedaría de espaldas a ella
        q, a, c, h, g = plano(p, yaw)
    if (q < 30).any() or (q > W.cfg.size - 30).any(): return None
    f = foot(nombre, *p, yaw, 1., 2.); g_ = np.vstack([q, p + np.array([(x, z) for x in np.linspace(-14, 14, 8) for z in (18.5, 20.5)]) @ rot(yaw).T])
    if near(S.occ, g_).any() or bil(S.edge, g_).min() < .8 or bil(S.edge, q[c < 12]).min() < 3. or near(W.H, q).min() < W.alto(1.5) or near(W.river_d, q).min() < 18 or len(S.sol.hits(f, CHOCA[EDIFICIO])): return None
    ref = float(np.median(h)) if llano else float(np.mean(h[c > 10])); b = {"x": float(p[0]), "z": float(p[1]), "yaw": float(yaw) % 360, "cota": ref - .06 - float(np.median(piso(a, c)[c > 10])), "llano": llano}
    if not llano and (np.ptp(h[c > 10]) > 3. or ref - h.min() > COTA_VISTA or ref - np.median(h[c < -12]) < .9): return None
    if llano and np.abs(h - ref).max() > 1.6: return None
    via, rio = asienta(S, b, True); return b if via < 1. and rio < .05 else None


def pone(S, nombre, s, nuc=-1):
    """Da de alta el conjunto en el sitio encontrado."""
    b = S.put(nombre, s["x"], s["z"], s["yaw"], "vivienda", nuc, pad=False, m=3.); b.update(cota=s["cota"], llano=s["llano"]); asienta(S, b); R = rot(s["yaw"]); S.mark(np.array([s["x"], s["z"]]) + np.array([(-15, 11), (15, 11), (15, 19), (-15, 19)]) @ R.T); return b


def repasa(S):
    """Después de los demás movimientos de tierra, el terreno vuelve a su sitio alrededor de cada conjunto."""
    n = [0, 0]
    for b in S.W.buildings:
        if "cota" in b: asienta(S, b); n[b["llano"]] += 1
    S.W.log["conjuntos"] = {"ladera": n[0], "llano": n[1]}


def viste(S, u):
    """El patio ya viene amueblado: fuera, el paso hasta la vía, lo que se arrima a la tapia junto a la puerta y algo de sombra."""
    from .decor import COMP, width
    W, r = S.W, S.r; b = u["builds"][0]; R = rot(b["yaw"]); o = np.array([b["x"], b["z"]]); T = lambda x, z: o + R @ np.array([x, z]); g = T(*PUERTA); a = T(PUERTA[0], PUERTA[1] + 4.2); P = np.vstack([L.p for L in W.roads if L.kind != "sendero"]); v = P[np.argmin(np.linalg.norm(P - a, axis=1))]
    S.path(g, a, 3.); S.path(a, v, 3.); W.wear += [(g, a, 2.6), (a, v, 2.4), (T(-8, 14.5), T(9, 14.5), 1.6)]; u["pasos"] = [(a, 3., R[:, 0])]
    for nm, p in (("haces de leña", .8), ("tinajas", .7), ("abrevadero", .5), ("sacos y pienso", .4), ("leñera", .4)):
        if nm not in COMP or r.random() > p: continue
        lo, hi = width(nm); m = max(-lo, hi)
        for _ in range(6):
            x = r.uniform(-9.6 + m, 1.6 - m) if m < 5.4 else None
            if x is not None and S.comp(nm, T(x, 11.35), bear(R[:, 1]), layer="Detalle", salvo=b["g"]): break
    n = 0
    for _ in range(14):
        if n >= 3: break
        x, z = r.choice([-1, 1]) * r.uniform(15.5, 21), r.uniform(-6, 20); n += S.spot("Árboles", str(r.choice(["t_populus_nigra_3s", "t_prunus_domestica_2s", "t_malus_domestica_2s"])), *T(x, z), r.uniform(0, 360), r.uniform(.8, 1.05), road=1.5) is not None
