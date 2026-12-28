"""Dónde y cómo se cruza un río.

Un puente no sale de donde un camino toca el agua: primero se buscan en cada río los buenos sitios (cauce estrecho y recto, orillas
parejas y firmes, lejos de confluencias) y el trazado solo puede cruzar por ellos. La vía llega recta, cruza perpendicular a la
corriente y apoya los dos estribos en tierra. Un sitio usado se comparte; no se levanta otro puente al lado."""
import cv2
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from .core import CELL, bil, resample, tangents

LARGO = ("ConcreteBridge_01_Narrow_long", 26.0, 5.0)           # pieza, luz, semiancho
CORTO = ("BridgeConcrete_E_01_small", 13.0, 2.3)
VANO = (("ConcreteBridge_01_Narrow_PillarBig", 13.0, 5.0), ("ConcreteBridge_01_Narrow_Long_PillarBig", 26.0, 5.0))          # río ancho: varios vanos sobre pilas; encadenan a 13 y 26 m en las referencias
PILA = ("ConcreteBridge_01_Pillar_narrow", .95, 8.25)          # pieza, corrección a lo largo para centrarla en la junta, cota bajo el tablero
ANCHO = 74.                                                    # cauce más ancho que se salva
TABLERO = {"BridgeConcrete_E_01_small": .59}                  # altura del piso sobre el origen de la pieza: la losa se hunde eso para quedar a ras
DBG = None
SEP = 85.                                                      # distancia mínima entre puentes, m


def sites(W):
    """Sitios de cruce de todos los ríos, con su nota: menor es mejor."""
    out = []; m = W.cfg.size; T = [cKDTree(L.p) for L in W.rivers]
    for k, L in enumerate(W.rivers):
        if len(L.p) < 14: continue
        q = np.c_[nd.gaussian_filter1d(L.p[:, 0], 3., mode="nearest"), nd.gaussian_filter1d(L.p[:, 1], 3., mode="nearest")]; t = tangents(q); n = np.c_[-t[:, 1], t[:, 0]]; cur = np.abs(np.gradient(np.unwrap(np.arctan2(t[:, 1], t[:, 0])))) / 5; cur = nd.maximum_filter1d(nd.gaussian_filter1d(cur, 2.), 7); w = L.w; y = L.y; Z = {(s, d): bil(W.H, L.p + n * s * (w + d)[:, None]) - y for s in (-1, 1) for d in (4., 9., 24., 44.)}
        a, b = Z[-1, 9.], Z[1, 9.]; low = np.minimum(a, b); dif = np.abs(a - b); up = np.maximum(np.abs(Z[-1, 44.] - a), np.abs(Z[1, 44.] - b)) / 35.; conf = np.full(len(L.p), 1e3)
        for j, R in enumerate(W.rivers):
            if j != k: conf = np.minimum(conf, T[j].query(L.p)[0] - R.w[np.minimum(T[j].query(L.p)[1], len(R.w) - 1)])
        dry = np.minimum(bil(W.river_d, L.p + n * (w + 9)[:, None]), bil(W.river_d, L.p - n * (w + 9)[:, None])); own = np.array([np.min(np.where(np.abs(np.arange(len(L.p)) - i) > 14, np.linalg.norm(L.p - L.p[i], axis=1), 1e3)) for i in range(len(L.p))])   # el propio meandro
        ok = (L.p > 70).all(1) & (L.p < m - 70).all(1) & (conf > 48) & (own > 46) & (dry > 8.5) & (low > .5) & (low < 7.5) & (dif < 3.6) & (cur < 1 / 38.) & (2 * w < ANCHO) & (np.arange(len(L.p)) > 5) & (np.arange(len(L.p)) < len(L.p) - 9)
        cost = w / 5. + .7 * dif + 9. * np.maximum(up - .07, 0) + 26. * cur + 30. / conf + .5 * np.maximum(low - 4, 0) + 3. * (2 * w > 23.4); i = np.where(ok)[0]
        for j in i[np.argsort(cost[i])]:
            if all(np.linalg.norm(L.p[j] - s["c"]) > 42 for s in out if s["r"] == k): out.append({"c": L.p[j].copy(), "n": n[j].copy(), "w": float(w[j]), "y": float(y[j]), "cost": float(cost[j]), "r": k, "low": float(low[j]), "used": False, "pieza": None})
    return out


def band(W, S, c, h, extra):
    """Cierra los ríos en la malla del trazado y abre un paso recto en cada sitio. Devuelve coste y relieve corregidos."""
    k = int(c / CELL); rd = nd.minimum_filter(W.river_d, k + 1)[::k, ::k]; shut = rd < 11.; e = extra.copy(); h = h.copy(); e[shut] += 6000.; n = h.shape[0]; own = np.full(h.shape, -1, int)
    for i, s in enumerate(S):
        L = s["w"] + 26.; u = np.arange(-L, L + .1, 1.); p = s["c"] + u[:, None] * s["n"]; q = np.clip(np.rint(p / c).astype(int), 0, n - 1); a, b = h[q[0, 1], q[0, 0]], h[q[-1, 1], q[-1, 0]]; e[q[:, 1], q[:, 0]] = np.where(shut[q[:, 1], q[:, 0]], 3. + 2.2 * s["cost"], extra[q[:, 1], q[:, 0]]); h[q[:, 1], q[:, 0]] = np.interp(u, [-L, L], [a, b]); own[q[:, 1], q[:, 0]] = i; s["cells"] = np.unique(q[:, 1] * n + q[:, 0])
    return e, h, own


def close(S, i, extra):
    """Al estrenar un puente se cierran los sitios vecinos."""
    S[i]["used"] = True; z = extra.ravel()
    for j, s in enumerate(S):
        if j != i and not s["used"] and np.linalg.norm(s["c"] - S[i]["c"]) < SEP: z[np.setdiff1d(s["cells"], S[i]["cells"])] += 6000.; s["used"] = None


def pick(S, p):
    """Sitios que atraviesa un trazado: (índice del sitio, punto del camino, sentido)."""
    out = []; x0, z0 = p.min(0) - 34; x1, z1 = p.max(0) + 34
    for i, s in enumerate(S):
        c = s["c"]
        if s["used"] is None or not (x0 <= c[0] <= x1 and z0 <= c[1] <= z1): continue
        D = np.hypot(p[:, 0] - c[0], p[:, 1] - c[1]); j = int(D.argmin()); d = float(D[j])
        if d > 34: continue
        I = np.arange(max(0, j - 14), min(len(p), j + 15)); v = p[I] - s["c"]; u = v @ s["n"]; o = np.abs(v @ np.array([-s["n"][1], s["n"][0]])); f = np.nonzero((u[:-1] * u[1:] <= 0) & (np.minimum(o[:-1], o[1:]) < 34))[0]
        if len(f): f = f[np.argmin(np.minimum(o[f], o[f + 1]))]; out.append((d, i, int(I[f]), 1. if u[min(f + 1, len(u) - 1)] > u[f] else -1.))
    out.sort(); keep = []
    for q in out:
        if all(np.linalg.norm(S[q[1]]["c"] - S[k[1]]["c"]) > 40 for k in keep): keep.append(q)
    return sorted([(i, j, g) for _, i, j, g in keep], key=lambda q: q[1])


def span(s, kind):
    """Pieza y número de vanos: el puente pequeño para caminos sobre cauces estrechos."""
    if s["pieza"]: return s["pieza"]
    if "via" in s: return ("rails_passing_10", 4.9, 5., 1)
    need = 2 * s["w"] + 2.6
    if need > 26.: k = int(np.ceil(need / 13.)); P = VANO[k % 2 == 0]; return (*P, k if k % 2 else k // 2)          # se ajusta de 13 en 13 m para no meter vanos en tierra
    P = CORTO if kind != "asfalto" and need <= CORTO[1] else LARGO; return (P[0], P[1], P[2], int(np.ceil(need / P[1])))


def straighten(W, S, p, kind):
    """Pone la vía perpendicular al río en cada cruce y la enlaza con curvas amplias. Devuelve (trazado, sitios) o None si no cabe."""
    X = pick(S, p); D0 = {"asfalto": (46, 60, 34, 78, 26), "tierra": (34, 46, 26, 60, 18), "calle": (24, 34, 18, 46)}.get(kind, (28, 40, 20, 54, 15)); used = []
    for i, _, _ in X:
        s = S[i]; q = [x for x in pick(S, p) if x[0] == i]
        if not q: continue
        _, j, g = q[0]; n = s["n"] * g; hl = span(s, kind)[1] * span(s, kind)[3] / 2 + (3.5 if kind != "sendero" else 1.); A, B = s["c"] - n * hl, s["c"] + n * hl; best = None
        for D in D0:
            a = np.nonzero((np.linalg.norm(p[: j + 1] - A, axis=1) > D) & ((p[: j + 1] - A) @ n < -.2 * D))[0]; b = np.nonzero((np.linalg.norm(p[j + 1:] - B, axis=1) > D) & ((p[j + 1:] - B) @ n > .2 * D))[0]; a = int(a[-1]) if len(a) else 0; b = int(b[0]) + j + 1 if len(b) else len(p) - 1; t = tangents(p); u = np.linspace(0, 1, 14)[:, None]; H = lambda P, T, Q, U: (2 * u ** 3 - 3 * u ** 2 + 1) * P + (u ** 3 - 2 * u ** 2 + u) * T + (3 * u ** 2 - 2 * u ** 3) * Q + (u ** 3 - u ** 2) * U
            if (p[a] - A) @ n > 1.5 or (p[b] - B) @ n < -1.5: continue
            la, lb = np.linalg.norm(A - p[a]), np.linalg.norm(p[b] - B); c = np.vstack([p[:a], H(p[a], t[a] * la * 1.05, A, n * la * 1.05), H(B, n * lb * 1.05, p[b], t[b] * lb * 1.05), p[b + 1:]]); v = resample(c, 2.); near = np.linalg.norm(v - s["c"], axis=1) < 95; o = (np.abs((v - s["c"]) @ n) > s["w"] + 4) | (np.abs((v - s["c"]) @ np.array([-n[1], n[0]])) > 3.); wet = float((bil(W.river_d, v)[near & o] < 7.6).sum()); tt = tangents(resample(c, 5.)); turn = np.abs(np.diff(np.unwrap(np.arctan2(tt[:, 1], tt[:, 0])))); turn = float(turn.max()) / 5 if len(turn) else 0.; sc = wet * .2 + max(turn - 1 / 11., 0) * 12; DBG is not None and DBG.append((kind, D, round(wet), round(1 / max(turn, 1e-3)), round(sc, 2)))
            if best is None or sc < best[0] - 1e-6: best = (sc, c)
            if sc < 1e-3: break
        if best is None or best[0] > .9: return None
        p = best[1]; used.append(i)
    return resample(p, 5) if used else p, used


def crossing(S, p):
    """Sitios que una vía ya trazada cruza bien alineada."""
    out = []
    if not len(S): return out
    p = np.asarray(p); t = tangents(p); C = np.array([s["c"] for s in S], float)          # solo se miden los pasos que caen junto a la vía: en 10 km son cientos
    for i in np.nonzero(((C > p.min(0) - 4.3) & (C < p.max(0) + 4.3)).all(1))[0].tolist():
        s = S[i]; d = np.linalg.norm(p - s["c"], axis=1); j = int(np.argmin(d))
        if d[j] < 4.2 and abs(t[j] @ s["n"]) > .97: out.append(i)
    return out


def deck(W, s, kind):
    """Cota del tablero: a ras de las dos orillas y con aire sobre el agua."""
    if s["pieza"] is None:
        s["pieza"] = span(s, kind); s["clase"] = kind
        if "via" in s: return s["cota"]          # el carril ya tiene su cota
        L = s["pieza"][1] * s["pieza"][3] / 2; e = [float(np.median(bil(W.H, s["c"] + s["n"] * g * (L + np.array([1., 3., 6.]))[:, None]))) for g in (-1, 1)]; s["cota"] = max(float(np.mean(e)), max(e) - 1.2, s["y"] + (1.3 if s["pieza"][0] == CORTO[0] else 2.)); s["clase"] = kind
    return s["cota"]


def pasa(L, s):
    """La vía cruza de verdad este paso, de una orilla a la otra."""
    l = s["pieza"][1] * s["pieza"][3] / 2 if s.get("pieza") else s["w"]; q = L.p - s["c"]; d = np.linalg.norm(q, axis=1); u = (q @ s["n"])[d < l + 14]; return bool(d.min() < 6. and len(u) and u.max() > min(l - 2.5, 14.) and u.min() < -min(l - 2.5, 14.))


def vigentes(W):
    """Una vía recortada o movida deja de reclamar los puentes por los que ya no pasa."""
    n = 0
    for L in W.roads:
        x = getattr(L, "x", [])
        if x: L.x = [i for i in x if "via" in W.sites[i] or pasa(L, W.sites[i])]; n += len(x) - len(L.x)
    return n


def check(W):
    """Comprueba cada puente ya puesto: ángulo con el río, apoyos en tierra, tablero a ras, vía alineada y separación."""
    agua = getattr(W, "agua_d", W.river_d)                      # solo el agua: mientras se construye, river_d incluye también el corredor del tren
    bad = []; P = [q for q in getattr(W, "sites", []) if q.get("puesto")]
    for s in P:
        if "via" in s: continue
        L = s["pieza"][1] * s["pieza"][3] / 2; n = s["n"]; R = W.rivers[s["r"]]; j = int(np.argmin(np.linalg.norm(R.p - s["c"], axis=1))); a, b = max(0, j - 3), min(len(R.p) - 1, j + 3); v = R.p[b] - R.p[a]; v /= np.linalg.norm(v); ang = float(np.degrees(np.arccos(min(1., abs(v @ n))))); E = [s["c"] + n * g * (L + .8) for g in (-1, 1)]; z = [float(bil(W.H, e)[0]) - s["cota"] for e in E]; wet = [float(bil(agua, e)[0]) for e in E]; road = min(float(np.linalg.norm(M.p - s["c"], axis=1).min()) for M in W.roads if M.kind != "sendero")
        f = {"ángulo": ang < 68, "apoyo en el agua": min(wet) < 6., "escalón": max(map(abs, z)) > .35, "vía desviada": road > 3.2, "puente vecino": any(q is not s and np.linalg.norm(q["c"] - s["c"]) < 60 for q in P)}
        bad += [(k, *np.round(s["c"], 0).tolist(), round(ang), np.round(z, 2).tolist()) for k, x in f.items() if x]
    for M in W.roads:                                          # ninguna vía pisa el agua fuera de un puente
        if M.kind == "sendero": continue
        on = np.zeros(len(M.p), bool)
        for s in P: on |= np.linalg.norm(M.p - s["c"], axis=1) < s["pieza"][1] * s["pieza"][3] / 2 + 1.5
        i = np.nonzero((bil(agua, M.p) < 5.6) & ~on)[0]
        if len(i): bad.append(("vía en el agua", *np.round(M.p[i[0]], 0).tolist(), len(i), M.kind))
    return bad
