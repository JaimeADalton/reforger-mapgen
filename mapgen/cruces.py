"""Dónde y cómo se cruza un río.

Un puente no sale de donde un camino toca el agua: primero se buscan en cada río los buenos sitios (cauce estrecho y recto, orillas
parejas y firmes, lejos de confluencias) y el trazado solo puede cruzar por ellos. La vía llega recta, cruza perpendicular a la
corriente y apoya los dos estribos en tierra. Un sitio usado se comparte; no se levanta otro puente al lado.

El río no acaba donde acaba su línea: sigue por la ría hasta el mar abierto. Un brazo de mar que se estrecha tanto que un camino lo
cruzaría se trata igual que un río, porque un terraplén ahí deja la ría cortada en dos. Y un sendero también necesita por dónde
pasar: su puente es una pasarela de madera sobre pilotes."""
import cv2
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from .core import CELL, bil, resample, tangents

LARGO = ("ConcreteBridge_01_Narrow_long", 26.0, 5.0)           # pieza, luz, semiancho
CORTO = ("BridgeConcrete_E_01_small", 13.0, 2.3)
VANO = (("ConcreteBridge_01_Narrow_PillarBig", 13.0, 5.0), ("ConcreteBridge_01_Narrow_Long_PillarBig", 26.0, 5.0))          # río ancho: varios vanos sobre pilas; encadenan a 13 y 26 m en las referencias
SENDA = ("PierWooden_01_10m", 10.512, .78)                      # pasarela de los senderos; el paso con que encadena, medido en las referencias
PILA = ("ConcreteBridge_01_Pillar_narrow", .95, 8.25)          # pieza, corrección a lo largo para centrarla en la junta, cota bajo el tablero
ANCHO = 74.                                                    # cauce más ancho que se salva
MAR, HONDO = 130., 12.2                                         # y brazo de mar más ancho que salva un puente de varios vanos; a más de esto bajo el tablero, la pila no llega al fondo
PASARELA = 46.                                                 # lo más que se tiende una pasarela de madera
TABLERO = {"BridgeConcrete_E_01_small": .59, "PierWooden_01_10m": 1.}                  # altura del piso sobre el origen de la pieza: la losa se hunde eso para quedar a ras
EJE = {"PierWooden_01_10m": (-90., .17)}                       # la pasarela se tiende sobre su eje −z: giro que la pone a lo largo del paso, y lo que asoma por detrás de su origen
DBG = None
SEP = 85.                                                      # distancia mínima entre puentes, m


def sites(W):
    """Sitios de cruce de todos los ríos, con su nota: menor es mejor."""
    out = []; m = W.cfg.size; T = [cKDTree(L.p) for L in W.rivers]
    for k, L in enumerate(W.rivers):
        if len(L.p) < 14: continue
        q = np.c_[nd.gaussian_filter1d(L.p[:, 0], 3., mode="nearest"), nd.gaussian_filter1d(L.p[:, 1], 3., mode="nearest")]; t = tangents(q); n = np.c_[-t[:, 1], t[:, 0]]; cur = np.abs(np.gradient(np.unwrap(np.arctan2(t[:, 1], t[:, 0])))) / 5; cur = nd.maximum_filter1d(nd.gaussian_filter1d(cur, 2.), 7); u = np.arange(0., 46.); y = L.y
        w = np.max([np.where((m_ := bil(W.river_d, (L.p[:, None] + g * n[:, None] * u[None, :, None]).reshape(-1, 2)).reshape(len(L.p), -1) > 5.2).any(1), m_.argmax(1), 99.) for g in (-1, 1)], 0); w = np.where(w > np.maximum(L.w, 5.2) + 1.8, w, L.w)          # donde el río entra o sale de un lago el agua es más ancha que su cauce, y el puente ha de salvarla toda
        Z = {(s, d): bil(W.H, L.p + n * s * (w + d)[:, None]) - y for s in (-1, 1) for d in (4., 9., 24., 44.)}
        a, b = Z[-1, 9.], Z[1, 9.]; low = np.minimum(a, b); dif = np.abs(a - b); up = np.maximum(np.abs(Z[-1, 44.] - a), np.abs(Z[1, 44.] - b)) / 35.; conf = np.full(len(L.p), 1e3)
        for j, R in enumerate(W.rivers):
            if j != k: conf = np.minimum(conf, T[j].query(L.p)[0] - R.w[np.minimum(T[j].query(L.p)[1], len(R.w) - 1)])
        dry = np.minimum(bil(W.river_d, L.p + n * (w + 9)[:, None]), bil(W.river_d, L.p - n * (w + 9)[:, None])); own = np.array([np.min(np.where(np.abs(np.arange(len(L.p)) - i) > 14, np.linalg.norm(L.p - L.p[i], axis=1), 1e3)) for i in range(len(L.p))])   # el propio meandro
        ok = (L.p > 70).all(1) & (L.p < m - 70).all(1) & (conf > 48) & (own > 46) & (dry > 8.5) & (low > .5) & (low < 7.5) & (dif < 3.6) & (cur < 1 / 38.) & (2 * w < ANCHO) & (np.arange(len(L.p)) > 5) & (np.arange(len(L.p)) < len(L.p) - 9)
        cost = w / 5. + .7 * dif + 9. * np.maximum(up - .07, 0) + 26. * cur + 30. / conf + .5 * np.maximum(low - 4, 0) + 3. * (2 * w > 23.4); i = np.where(ok)[0]
        for j in i[np.argsort(cost[i])]:
            if all(np.linalg.norm(L.p[j] - s["c"]) > 42 for s in out if s["r"] == k): out.append({"c": L.p[j].copy(), "n": n[j].copy(), "w": float(w[j]), "y": float(y[j]), "cost": float(cost[j]), "r": k, "low": float(low[j]), "used": False, "pieza": None})
    return out


def _abre(m, r):
    """La parte de una mancha por la que pasa un disco de r celdas de radio."""
    d = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5) > r; return cv2.distanceTransform((~d).astype(np.uint8), cv2.DIST_L2, 5) <= r if d.any() else d


def brazos(W, corto=6., ancho=MAR, paso=8.):
    """Los brazos de mar por los que podría pasar una vía: rías, canales entre islas y bocas de laguna. Un sitio de cruce por cada tramo estrecho, tendido de orilla a orilla por donde menos hay
    que salvar, y W.mar_d, la distancia a esa agua con la misma medida que river_d. Un caño de marisma de pocos metros no cuenta: eso lo salva una alcantarilla."""
    from skimage.morphology import skeletonize
    W.mar_d = None; H = W.H; M = H < -.05
    if not M.any(): return []
    fino = M & ~_abre(M, ancho / 2 / CELL) & _abre(M, corto / 2 / CELL)
    eje = skeletonize(M); d = cv2.distanceTransform(M.astype(np.uint8), cv2.DIST_L2, 5) * CELL; T = W.cfg.size; dentro = lambda m, q: (lambda C: C[np.unique(np.rint(C / q).astype(int), axis=0, return_index=True)[1]] if len(C) else C)((lambda C: C[((C > 20) & (C < T - 20)).all(1)])(np.argwhere(m)[:, ::-1] * float(CELL)))
    C = np.vstack([dentro(eje & fino, paso), dentro(eje & ~fino & M & (d <= ancho / 2) & (d > 12.), 2 * paso)])          # y el cuello corto entre dos aguas abiertas, que ningún disco delata porque el de al lado ya lo tapa
    for L in W.rivers:                                         # donde el río aún es río, manda el río
        if len(C) and len(L.p) > 14: C = C[cKDTree(L.p[:-9]).query(C)[0] > float(L.w.max()) + 25.]
    if not len(C): return []
    a = np.radians(np.arange(0, 180, 7.5)); D = np.c_[np.cos(a), np.sin(a)]; t = np.arange(1., ancho + 1.); alto = lambda s: bil(H, np.clip((C[:, None, None] + s * D[None, :, None] * t[None, None, :, None]).reshape(-1, 2), 0, T - 3.)).reshape(len(C), len(D), len(t)) > .05
    P, N = alto(1.), alto(-1.); f = lambda m: np.where(m.any(2), m.argmax(2) + 1., 1e3); tp, tn = f(P), f(N); L_ = tp + tn; borde = ((C <= 70) | (C >= T - 70)).any(1)[:, None] & ~_cabe(C[:, None] + D[None] * ((tp - tn) / 2)[..., None], np.broadcast_to(D[None], (len(C), len(D), 2)), np.minimum(L_ / 2, ancho), T); L_ = np.where(borde, 2e3, L_); k = L_.argmin(1);          # junto al borde del mapa solo vale cruzar a lo largo de él
    i = np.arange(len(C)); w = L_[i, k] / 2; n = D[k]; c = C + n * ((tp - tn)[i, k] / 2)[:, None]; ok = (2 * w >= corto) & (2 * w <= ancho); c, n, w = c[ok], n[ok], w[ok]
    if not len(c): return []
    Z = {(s, d): bil(H, np.clip(c + n * (s * (w + d))[:, None], 0, T - 3.)) for s in (-1, 1) for d in (4., 9., 14., 24., 44.)}; a, b = Z[-1, 9.], Z[1, 9.]; low = np.minimum(a, b); dif = np.abs(a - b); up = np.maximum(np.abs(Z[-1, 44.] - a), np.abs(Z[1, 44.] - b)) / 35.; seco = np.min([Z[s, d] for s in (-1, 1) for d in (4., 9., 14.)], 0)
    corta = np.array([_corta(M, c[j], n[j], float(w[j])) for j in range(len(c))], bool); cost = w / 5. + .7 * dif + 9. * np.maximum(up - .07, 0) + .5 * np.maximum(low - 4, 0) + 3. * (2 * w > 23.4); out = []; r = len(W.rivers); fondo = lambda c, n, w: np.min([bil(H, c + n * (w * u)[:, None]) for u in np.linspace(-.9, .9, 13)], 0); vale = corta & (seco > .02) & (low > .1) & (low < 7.5) & (dif < 3.6) & ((np.maximum(a, b) - fondo(c, n, w) < HONDO) | (2 * w < 23.4))
    firme = (seco > .15) & (low > .35)
    for j, lejos in [(j, lejos) for m, lejos in ((vale & firme, 42.), (vale & ~firme, 150.)) for j in np.nonzero(m)[0][np.argsort(cost[m])]]:          # una playa baja también vale, con el acceso en alto, si no hay orilla mejor cerca
        if all(np.linalg.norm(c[j] - s["c"]) > lejos for s in out): out.append({"c": c[j].copy(), "n": n[j].copy(), "w": float(w[j]), "y": 0., "cost": float(cost[j]), "r": r, "low": float(low[j]), "used": False, "pieza": None, "mar": True})
    _riscos(H, M, c[corta], out, r, ancho)
    if not corta.any(): return out
    k = np.ones(M.shape, bool); u = np.rint(c[corta] / CELL).astype(int).clip(0, W.n - 1); k[u[:, 1], u[:, 0]] = False; q = M & (cv2.distanceTransform(k.astype(np.uint8), cv2.DIST_L2, 5) * CELL < ancho / 2 + 12.); W.mar_d = (5.2 + (cv2.distanceTransform((~q).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(q.astype(np.uint8), cv2.DIST_L2, 5)) * CELL).astype(np.float32); return out


def _corta(M, c, n, w, minimo=150., R=60.):
    """¿Quedaría el agua partida en dos si se cegara este paso? Un entrante que muere ahí mismo no es un paso."""
    lo = np.maximum(((c - R - w) / CELL).astype(int), 0); hi = np.minimum(((c + R + w) / CELL).astype(int) + 2, M.shape[0]); m = M[lo[1]:hi[1], lo[0]:hi[0]].copy(); Z, X = np.mgrid[lo[1]:hi[1], lo[0]:hi[0]]; v = np.stack([X * CELL - c[0], Z * CELL - c[1]], -1); s, t = np.abs(v @ n), v @ np.array([-n[1], n[0]]); m[(np.abs(t) < 3.) & (s < w + 3.)] = False
    l, k = nd.label(m); toca = lambda g: {int(a) for a in np.unique(l[(s < w + 2.) & (t * g > 0) & (t * g < 8.)]) if a}; A, B = toca(1), toca(-1); ar = np.bincount(l.ravel()) * CELL ** 2; return bool(A and B and not A & B and max(ar[a] for a in A) > minimo and max(ar[b] for b in B) > minimo)


def cauce(W, w):
    """Lo mismo, para un trozo de la rejilla."""
    m = getattr(W, "mar_d", None); return W.river_d[w] if m is None else np.minimum(W.river_d[w], m[w])


def _cabe(c, n, w, T):
    """El paso está lejos del borde del mapa o corre a lo largo de él: la vía tiene sitio para entrar y salir por los dos cabos."""
    e = np.stack([c - n * (w + 36.)[..., None], c + n * (w + 36.)[..., None]]); return ((c > 70) & (c < T - 70)).all(-1) | ((c > 20) & (c < T - 20)).all(-1) & ((e > 14) & (e < T - 14)).all((0, -1))


def _riscos(H, M, C, out, r, ancho, lejos=150.):
    """El brazo que en ningún punto tiene las dos orillas a la par se cruza por donde menos cuesta: el tablero sale a la cota de la orilla baja, y la vía sube por el risco de enfrente en desmonte."""
    C = C[[all(np.linalg.norm(q - s["c"]) > lejos for s in out) for q in C]] if len(C) else C
    if not len(C): return
    T = H.shape[0] * CELL; a = np.radians(np.arange(0, 180, 7.5)); D = np.c_[np.cos(a), np.sin(a)]; t = np.arange(1., ancho + 1.); z = lambda p: bil(H, np.clip(p, 0, T - 3.)); f = lambda m: np.where(m.any(2), m.argmax(2) + 1., 1e3)
    P, N = (f(z((C[:, None, None] + g * D[None, :, None] * t[None, None, :, None]).reshape(-1, 2)).reshape(len(C), len(D), len(t)) > .05) for g in (1., -1.)); w = (P + N) / 2; c = C[:, None] + D[None] * ((P - N) / 2)[..., None]
    Z = {(g, d): z((c + D[None] * (g * (w + d))[..., None]).reshape(-1, 2)).reshape(w.shape) for g in (-1, 1) for d in (4., 9., 14., 44.)}; A, B = Z[-1, 9.], Z[1, 9.]; low, alto = np.minimum(A, B), np.maximum(A, B); up = np.maximum(np.abs(Z[-1, 44.] - A), np.abs(Z[1, 44.] - B)) / 35.
    fondo = np.min([z((c + D[None] * (w * u)[..., None]).reshape(-1, 2)).reshape(w.shape) for u in np.linspace(-.9, .9, 13)], 0); ok = (2 * w <= np.minimum(ancho, 3. * w.min(1, keepdims=True))) & (np.min([Z[g, d] for g in (-1, 1) for d in (4., 9., 14.)], 0) > .15) & (low > .35) & (low < 7.5) & (alto - low < 15.) & (np.maximum(low + 1.2, 2.) - fondo < HONDO); ok &= _cabe(c, np.broadcast_to(D[None], c.shape), w, T)
    cost = np.where(ok, w / 5. + .7 * (alto - low) + 9. * np.maximum(up - .07, 0) + 6., 1e9)
    for q in np.argsort(cost, axis=None):
        i, k = divmod(int(q), len(D))
        if cost[i, k] > 1e8: return
        if all(np.linalg.norm(c[i, k] - s["c"]) > lejos for s in out) and _corta(M, c[i, k], D[k], float(w[i, k])): out.append({"c": c[i, k].copy(), "n": D[k].copy(), "w": float(w[i, k]), "y": 0., "cost": float(cost[i, k]), "r": r, "low": float(low[i, k]), "used": False, "pieza": None, "mar": True, "risco": True})


def prevista(W, s):
    """Cota que tendrá el tablero de un paso que aún no se ha construido."""
    if s["pieza"] is not None: return s["cota"]
    m = s["w"] + 9; z = bil(W.H, np.array([s["c"] - s["n"] * m, s["c"] + s["n"] * m])); return max(float(z.min()) + 1.2, s["y"] + 2.) if s.get("risco") else float(z.mean())


def agua(W, q):
    """Distancia de cada punto al agua que solo se cruza por un puente: ríos, lagos y brazos de mar."""
    d = bil(W.river_d, q); m = getattr(W, "mar_d", None); return d if m is None else np.minimum(d, bil(m, q))


def band(W, S, c, h, extra):
    """Cierra los ríos en la malla del trazado y abre un paso recto en cada sitio. Devuelve coste y relieve corregidos."""
    k = int(c / CELL); rd = nd.minimum_filter(W.river_d if getattr(W, "mar_d", None) is None else np.minimum(W.river_d, W.mar_d), k + 1)[::k, ::k]; shut = rd < 11.; e = extra.copy(); h = h.copy(); e[shut] += 6000.; n = h.shape[0]; own = np.full(h.shape, -1, int)
    for i, s in enumerate(S):
        L = s["w"] + 26.; u = np.arange(-L, L + .1, 1.); p = s["c"] + u[:, None] * s["n"]; q = np.clip(np.rint(p / c).astype(int), 0, n - 1); a, b = h[q[0, 1], q[0, 0]], h[q[-1, 1], q[-1, 0]]; e[q[:, 1], q[:, 0]] = np.where(shut[q[:, 1], q[:, 0]], 3. + 2.2 * s["cost"], extra[q[:, 1], q[:, 0]]); h[q[:, 1], q[:, 0]] = np.interp(u, [-L, L], [a, b]) if not s.get("risco") else np.interp(u, [-L, 8. - L, L - 8., L], [a, *[prevista(W, s)] * 2, b]); own[q[:, 1], q[:, 0]] = i; s["cells"] = np.unique(q[:, 1] * n + q[:, 0])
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
    if need > 26. and kind != "sendero": k = int(np.ceil(need / 13.)); P = VANO[k % 2 == 0]; return (*P, k if k % 2 else k // 2)          # se ajusta de 13 en 13 m para no meter vanos en tierra
    if kind == "sendero": return (*SENDA, int(np.ceil(need / SENDA[1])))
    P = CORTO if kind != "asfalto" and need <= CORTO[1] else LARGO; return (P[0], P[1], P[2], int(np.ceil(need / P[1])))


def straighten(W, S, p, kind):
    """Pone la vía perpendicular al río en cada cruce y la enlaza con curvas amplias. Devuelve (trazado, sitios) o None si no cabe."""
    X = pick(S, p); D0 = {"asfalto": (46, 60, 34, 78, 26), "tierra": (34, 46, 26, 60, 18), "calle": (24, 34, 18, 46)}.get(kind, (28, 40, 20, 54, 15)); used = []
    for i, _, _ in X:
        s = S[i]; q = [x for x in pick(S, p) if x[0] == i]
        if not q: continue
        if kind == "sendero" and "via" not in s and 2 * s["w"] > PASARELA: return None
        _, j, g = q[0]; n = s["n"] * g; hl = span(s, kind)[1] * span(s, kind)[3] / 2 + (3.5 if kind != "sendero" else 1.); A, B = s["c"] - n * hl, s["c"] + n * hl; best = None
        for D in D0:
            a = np.nonzero((np.linalg.norm(p[: j + 1] - A, axis=1) > D) & ((p[: j + 1] - A) @ n < -.2 * D))[0]; b = np.nonzero((np.linalg.norm(p[j + 1:] - B, axis=1) > D) & ((p[j + 1:] - B) @ n > .2 * D))[0]; a = int(a[-1]) if len(a) else 0; b = int(b[0]) + j + 1 if len(b) else len(p) - 1; t = tangents(p); u = np.linspace(0, 1, 14)[:, None]; H = lambda P, T, Q, U: (2 * u ** 3 - 3 * u ** 2 + 1) * P + (u ** 3 - 2 * u ** 2 + u) * T + (3 * u ** 2 - 2 * u ** 3) * Q + (u ** 3 - u ** 2) * U
            if (p[a] - A) @ n > 1.5 or (p[b] - B) @ n < -1.5: continue
            la, lb = np.linalg.norm(A - p[a]), np.linalg.norm(p[b] - B); c = np.vstack([p[:a], H(p[a], t[a] * la * 1.05, A, n * la * 1.05), H(B, n * lb * 1.05, p[b], t[b] * lb * 1.05), p[b + 1:]]); v = resample(c, 2.); near = np.linalg.norm(v - s["c"], axis=1) < 95; o = (np.abs((v - s["c"]) @ n) > s["w"] + 4) | (np.abs((v - s["c"]) @ np.array([-n[1], n[0]])) > 3.); wet = float((agua(W, v)[near & o] < 7.6).sum()); tt = tangents(resample(c, 5.)); turn = np.abs(np.diff(np.unwrap(np.arctan2(tt[:, 1], tt[:, 0])))); turn = float(turn.max()) / 5 if len(turn) else 0.; sc = wet * .2 + max(turn - 1 / 11., 0) * 12; DBG is not None and DBG.append((kind, D, round(wet), round(1 / max(turn, 1e-3)), round(sc, 2)))
            if best is None or sc < best[0] - 1e-6: best = (sc, c)
            if sc < 1e-3: break
        if best is None or best[0] > .9: return None
        p = best[1]; used.append(i)
    return resample(p, 5) if used else p, used


def crossing(S, p, kind=""):
    """Sitios que una vía ya trazada cruza bien alineada. Los pasos a nivel del ferrocarril no son cosa de senderos: pasan por encima del balasto."""
    out = []
    if not len(S): return out
    p = np.asarray(p); t = tangents(p); C = np.array([s["c"] for s in S], float)          # solo se miden los pasos que caen junto a la vía: en 10 km son cientos
    for i in np.nonzero(((C > p.min(0) - 4.3) & (C < p.max(0) + 4.3)).all(1))[0].tolist():
        s = S[i]; d = np.linalg.norm(p - s["c"], axis=1); j = int(np.argmin(d))
        if kind == "sendero" and "via" in s: continue
        if d[j] < 4.2 and abs(t[j] @ s["n"]) > .97: out.append(i)
    return out


def deck(W, s, kind):
    """Cota del tablero: a ras de las dos orillas y con aire sobre el agua."""
    if s["pieza"] is None:
        s["pieza"] = span(s, kind); s["clase"] = kind
        if "via" in s: return s["cota"]          # el carril ya tiene su cota
        L = s["pieza"][1] * s["pieza"][3] / 2; e = [float(np.median(bil(W.H, s["c"] + s["n"] * g * (L + np.array([1., 3., 6.]))[:, None]))) for g in (-1, 1)]; s["cota"] = max(min(e) + 1.2 if s.get("risco") else max(float(np.mean(e)), max(e) - 1.2), s["y"] + {CORTO[0]: 1.3, SENDA[0]: 1.}.get(s["pieza"][0], 2.)); s["clase"] = kind
    return s["cota"]


def pasa(L, s):
    """La vía cruza de verdad este paso, de una orilla a la otra."""
    l = s["pieza"][1] * s["pieza"][3] / 2 if s.get("pieza") else s["w"]; q = L.p - s["c"]; d = np.linalg.norm(q, axis=1); u = (q @ s["n"])[d < l + 14]; return bool(d.min() < 6. and len(u) and u.max() > min(l - 2.5, 14.) and u.min() < -min(l - 2.5, 14.))


def reparte(W):
    """El puente es el que pide la vía de más rango que pasa por él. Si por una pasarela acaba pasando un camino, o si del camino solo queda el sendero, se cambia la pieza antes de rehacer las rasantes."""
    from .encuentros import RANGO
    for i, s in enumerate(W.sites):
        if "via" in s or not s.get("pieza"): continue
        k = max((L.kind for L in W.roads if i in getattr(L, "x", ())), key=lambda k: RANGO[k], default=None)
        if k is None or k == s.get("clase"): continue
        if (k == "sendero") != (s["pieza"][0] == SENDA[0]) or k == "asfalto" and s.get("clase") != "asfalto": s["pieza"] = None; deck(W, s, k)


def vigentes(W):
    """Una vía recortada o movida deja de reclamar los puentes por los que ya no pasa."""
    n = 0
    for L in W.roads:
        x = getattr(L, "x", [])
        if x: L.x = [i for i in x if "via" in W.sites[i] or pasa(L, W.sites[i])]; n += len(x) - len(L.x)
    return n


def vadea(d, on, lim=4.6):
    """Los puntos en que un sendero cruza el agua de una orilla a la otra sin puente. El que baja hasta ella y ahí se acaba, a un embarcadero, no la cruza. d, distancia al agua; on, lo que va sobre un puente."""
    l, k = nd.label((d < lim) & ~on); return np.concatenate([np.zeros(0, int)] + [i for i in (np.nonzero(l == j)[0] for j in range(1, k + 1)) if i[0] > 1 and i[-1] < len(d) - 2])


def check(W):
    """Comprueba cada puente ya puesto: ángulo con el río, apoyos en tierra, tablero a ras, vía alineada y separación."""
    agua = getattr(W, "agua_d", W.river_d)                      # solo el agua: mientras se construye, river_d incluye también el corredor del tren
    bad = []; P = [q for q in getattr(W, "sites", []) if q.get("puesto")]
    for s in P:
        if "via" in s: continue
        L = s["pieza"][1] * s["pieza"][3] / 2; n = s["n"]; ang = 90.
        if not s.get("mar"): R = W.rivers[s["r"]]; j = int(np.argmin(np.linalg.norm(R.p - s["c"], axis=1))); a, b = max(0, j - 3), min(len(R.p) - 1, j + 3); v = R.p[b] - R.p[a]; v /= np.linalg.norm(v); ang = float(np.degrees(np.arccos(min(1., abs(v @ n)))))
        E = [s["c"] + n * g * (L + .8) for g in (-1, 1)]; z = [float(bil(W.H, e)[0]) - s["cota"] for e in E]; wet = [float(bil(agua, e)[0]) for e in E]; road = min(float(np.linalg.norm(M.p - s["c"], axis=1).min()) for M in W.roads if M.kind != "sendero" or s["pieza"][0] == SENDA[0])
        f = {"ángulo": ang < 68, "apoyo en el agua": min(wet) < min(6., s["w"] + .8) or bool(s.get("mar")) and min(float(bil(W.H, e)[0]) for e in E) < .3, "escalón": max(map(abs, z)) > .35, "vía desviada": road > 3.2, "puente vecino": any(q is not s and np.linalg.norm(q["c"] - s["c"]) < 60 for q in P)}
        bad += [(k, *np.round(s["c"], 0).tolist(), round(ang), np.round(z, 2).tolist()) for k, x in f.items() if x]
    mar = getattr(W, "mar_d", None)
    for M in W.roads:                                          # ninguna vía pisa el agua fuera de un puente, tampoco un sendero: el que cruza, cruza por su pasarela
        on = np.zeros(len(M.p), bool)
        for s in P: on |= np.linalg.norm(M.p - s["c"], axis=1) < s["pieza"][1] * s["pieza"][3] / 2 + 1.5
        d = bil(agua, M.p) if mar is None else np.minimum(bil(agua, M.p), bil(mar, M.p)); i = np.nonzero((d < 5.6) & ~on)[0] if M.kind != "sendero" else vadea(d, on)
        if len(i): bad.append(("vía en el agua", *np.round(M.p[i[0]], 0).tolist(), len(i), M.kind))
    return bad + diques(W, P)


def diques(W, P, charca=60.):
    """Las vías que cierran el mar de lado a lado sobre un terraplén, por ancho que sea el paso: el agua que era una queda partida en dos. Una escollera que gana unos metros a la orilla no parte nada."""
    if getattr(W, "nat", None) is None or W.nat.shape != W.H.shape or not (antes := W.nat < -.05).any(): return []
    out = []; ahora = W.H < -.05; m = W.n - 1
    for L in W.roads:
        if getattr(L, "interior", False) or len(L.p) < 3: continue
        p = resample(L.p, 2.); u = np.clip(np.rint(p / CELL).astype(int), 0, m); pisa = antes[u[:, 1], u[:, 0]]
        if not pisa.any(): continue
        for s in P: pisa &= np.linalg.norm(p - s["c"], axis=1) >= s["pieza"][1] * s["pieza"][3] / 2 + 2
        l, n = nd.label(pisa)
        for k in range(1, n + 1):
            i = np.nonzero(l == k)[0]; c = u[i].mean(0).astype(int); R = len(i) + 24; a = np.maximum(c - R, 0); w = (slice(a[1], c[1] + R), slice(a[0], c[0] + R)); q = u[i[len(i) // 2]] - a; T = nd.label(antes[w])[0]
            if not T[q[1], q[0]]: continue
            t = np.sort(np.bincount(nd.label(ahora[w] & (T == T[q[1], q[0]]))[0].ravel())[1:])[::-1] * CELL ** 2
            if len(t) > 1 and t[1] > charca: out.append(("dique de lado a lado", *p[i].mean(0).round().tolist(), len(i) * 2, L.kind))
    return out
