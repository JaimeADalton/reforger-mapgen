"""Ferrocarril: una línea que cruza el mapa de borde a borde y pasa por la población mayor.

La vía manda sobre el terreno y sobre las carreteras. Se traza con las piezas reales (recta, 5° y 10° cada 25 m) buscando la cadena
que mejor sigue el corredor más llano; la rampa nunca pasa del 2,2 %, el terreno se desmonta o terraplena a su medida, los ríos se
salvan con vigas de 40 m y las carreteras solo la cruzan por pasos a nivel, en recta y de frente. Geometría de las piezas medida con
sondas en el motor."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from .core import CELL, Line, bil, has, near, resample, rng, slope_deg, smooth01, tangents
from .solid import LOSA, OBJETO, EDIFICIO, RAMAL, foot, pf, quad

NEW = ""                                                       # las piezas viejas son balasto y traviesa de madera
RECTA, LEVE, FUERTE, VIGA = "railsN_25", "railsN_curve_L25_5", "railsN_curve_L25_10", "rails_bridge_40"
GIRO = {RECTA: (0., 25., 0.), LEVE: (5., 25., -.085), FUERTE: (10., 25., -.17), VIGA: (0., 40., 0.), "railsN_curve_L30_20": (10., 20., -.44)}          # giro, desarrollo, eje en los extremos
Z0 = {VIGA: -20., "railsN_curve_L30_20": None}                 # arranque de la pieza sobre su eje z; el resto, −2,45
CARRIL = .783; PASO = ("rails_passing_10", .552, 2.55)         # cabeza del carril; pieza del paso a nivel, su alza y su centro
G, SEPARA, MEDIA = .022, 160., 5.2                             # rampa máxima, distancia mínima entre pasos a nivel, semiancho de la plataforma


def rumbo(v): return float(np.degrees(np.arctan2(v[0], v[1])))


def poner(p, a, n, giro):
    """Pieza n que arranca en p con rumbo matemático a (rad). giro > 0 a la izquierda; una curva a la derecha es la misma pieza recorrida al revés."""
    d, L, x0 = GIRO[n]; h = np.radians(d) / 2; c = L * (np.sin(h) / h if h else 1.); s = np.sign(giro) or 1.; b = a + s * h; v = np.array([np.cos(b), np.sin(b)]); q = p + v * c; z0 = (-c / 2 if Z0.get(n, 0) is None else Z0[n]) if n in Z0 else -2.45 + (L - c) / 2; w = v if s > 0 else -v; r = np.array([w[1], -w[0]])          # w: eje +z de la pieza; r: su derecha
    e = p if s > 0 else q; return n, e - r * x0 - w * z0, rumbo(w), w, q, a + s * 2 * h


def corredor(W, r):
    """Pasillo más llano entre dos bordes, con parada junto a la población mayor."""
    from . import cruces
    from .network import _route
    c = 16.; k = int(c / CELL); H = nd.gaussian_filter(W.H, 6)[::k, ::k].astype(np.float64); n = H.shape[0]; X, Z = np.meshgrid(np.arange(n) * c, np.arange(n) * c); sl = slope_deg(H, c); wd = np.minimum(W.river_d[::k, ::k], 200.); e = .10 * np.maximum(sl - 3, 0) + np.where(nd.minimum_filter(W.H, 9)[::k, ::k] < 2.2, 60., 0) + np.where(wd < 26, 2.2, 0) + np.where(wd < 9, 2., 0) + .9 * np.abs(H - nd.gaussian_filter(H, 7)) / 4
    for N in W.nuclei: d = np.hypot(X - N["p"][0], Z - N["p"][1]); e += 9. * smooth01((N["r"] * .95 + 26 - d) / 40)
    X_ = cruces.sites(W); e, H, _ = cruces.band(W, X_, c, H, e); e = np.minimum(e, 260.)          # los ríos, por sus buenos pasos
    N = max(W.nuclei, key=lambda q: q["size"]); d = np.hypot(X - N["p"][0], Z - N["p"][1]); a = (d > N["r"] * .95 + 30) & (d < N["r"] * 1.2 + 190) & (sl < 6) & (H > 4) & (wd > 60) & (np.minimum.reduce([X, Z, W.cfg.size - X, W.cfg.size - Z]) > 330); f = nd.uniform_filter(sl, 13) + d / 90 + 1.5 * r.random((n, n))
    if not a.any(): return None
    j = np.argmin(np.where(a, f, 99)); st = (int(j % n), int(j // n)); out = []; id_ = lambda q: int(q[1] * n + q[0])
    for lado in range(4):
        i = np.arange(n // 9, n - n // 9); z, x = {0: (i * 0, i), 1: (i * 0 + n - 1, i), 2: (i, i * 0), 3: (i, i * 0 + n - 1)}[lado]; ok = (H[z, x] > 3) & (wd[z, x] > 50)
        if ok.sum() < 12: continue
        for b in np.argsort(np.where(ok, nd.uniform_filter1d(sl[z, x], 7) + np.abs(H[z, x] - H[st[1], st[0]]) / 9 + 2.5 * r.random(len(i)), 99))[:2]:
            ij = _route(H, e, np.ones((n, n)), id_(st), id_((x[b], z[b])), c, .016, .05); p = np.c_[ij % n, ij // n] * c; q = (ij // n, ij % n); out.append((float(e[q].sum() * c + len(ij) * c), lado, p))
    best = None
    for i, A in enumerate(out):
        for B in out[i + 1:]:
            if A[1] == B[1]: continue
            u, v = A[2][min(18, len(A[2]) - 1)] - A[2][0], B[2][min(18, len(B[2]) - 1)] - B[2][0]; ang = u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-6); s = (A[0] + B[0]) * (1 + .8 * max(ang + .55, 0))          # la línea sigue de largo por la estación: no hace horquilla
            if best is None or s < best[0]: best = (s, A, B)
    if best is None: return None
    p = np.vstack([best[1][2][::-1], best[2][2][1:]]).astype(float); q = resample(p, 25.); s_ = 5.; q = np.c_[nd.gaussian_filter1d(q[:, 0], s_, mode="nearest"), nd.gaussian_filter1d(q[:, 1], s_, mode="nearest")]
    st_ = np.array(st, float) * c; j = int(np.argmin(np.linalg.norm(q - st_, axis=1))); a, b = max(j - 7, 0), min(j + 7, len(q) - 1); q[a:b + 1] = q[a] + np.linspace(0, 1, b - a + 1)[:, None] * (q[b] - q[a]); q = np.c_[nd.gaussian_filter1d(q[:, 0], 1.5, mode="nearest"), nd.gaussian_filter1d(q[:, 1], 1.5, mode="nearest")]          # recta de estación
    for s in X_:                                               # y de frente
        u, o = (q - s["c"]) @ s["n"], (q - s["c"]) @ np.array([-s["n"][1], s["n"][0]])
        if np.linalg.norm(q - s["c"], axis=1).min() < 45: w = (1 - smooth01((np.abs(u) - 55) / 95.)) * (np.abs(o) < 130); q = q - (w * o)[:, None] * np.array([-s["n"][1], s["n"][0]])
    v0, v1 = q[0] - q[3], q[-1] - q[-4]; q = np.vstack([q[0] + v0 / np.linalg.norm(v0) * 160, q, q[-1] + v1 / np.linalg.norm(v1) * 160]); return resample(q, 5.), np.array(st, float) * c, N


def cadena(W, q, est):
    """Búsqueda en haz de la sucesión de piezas que sigue el corredor q. Un río solo se pasa en recta, con las dos bocas de la viga en seco."""
    T = cKDTree(q); t = tangents(q); m = W.cfg.size; dentro = np.nonzero((q > 0).all(1) & (q < m).all(1))[0]; i0 = max(dentro[0] - 6, 0); fin = min(dentro[-1] + 6, len(q) - 1); oc = np.array([N["p"] for N in W.nuclei], float).reshape(-1, 2); or2 = np.array([(N["r"] * .75) ** 2 for N in W.nuclei], float); hum = lambda p: bil(W.river_d, np.clip(p, 0, m - 2)) * np.where((p < 0).any(1) | (p > m).any(1), 1e3, 1.) if W.rivers else np.full(len(p), 1e3)
    haz = [(0., 0., q[i0].copy(), float(np.arctan2(t[i0][1], t[i0][0])), 0., i0, None)]; opc = [(RECTA, 0.), (LEVE, 1.), (LEVE, -1.), (FUERTE, 1.), (FUERTE, -1.), (VIGA, 0.)]; done = []
    for _ in range(400):
        nue = []
        for h in haz:
            _, g, p, a, gi, i, _ = h
            moj = hum(p[None])[0] < 1.5                       # junta sobre un pilar en el agua: solo puede seguir otra viga
            for n, s in opc:
                if moj and n != VIGA: continue
                n_, c, yaw, w, e, a2 = poner(p, a, n, s); L = GIRO[n][1]; u = np.array([.15, .4, .65, .9])[:, None]; P = p + (e - p) * u; wd = hum(np.vstack([P, e[None]])); viga = n == VIGA
                if viga and (wd[:4].min() > 7 or moj and wd[-1] < 1.5): continue
                if not viga and wd.min() < 3.: continue
                d, j = T.query(np.vstack([P[1:3], e[None]])); f = a2 - np.arctan2(t[j[-1]][1], t[j[-1]][0]); f = (f + np.pi) % (2 * np.pi) - np.pi
                if j[-1] <= i - 2 or abs(f) > 1.2: continue
                gg = s * GIRO[n][0]; co = float((d ** 2).sum() / 1100.) + 1.6 * f * f + .06 * abs(gg - gi) + .025 * abs(gg) + ((.6 if wd[-1] >= 1.5 else 1.8) if viga else 0) + (.8 * (gg != 0) if np.linalg.norm(e - est) < 125 else 0) + 4. * int((((oc - e) ** 2).sum(1) < or2).sum())
                nue.append((g + co + (fin - j[-1]) * 5 / 25 * .02, g + co, e, a2, gg, int(j[-1]), (h, n, s)))
        if not nue: break
        nue.sort(key=lambda x: x[0]); see = set(); haz = []
        for x in nue:
            k = (int(x[2][0] // 6), int(x[2][1] // 6), int(np.degrees(x[3]) // 5), int(x[4]))
            if k in see: continue
            see.add(k); (done if x[5] >= fin else haz).append(x)
            if len(haz) >= 60: break
        if len(done) > 3 or not haz: break
    if not done: return None
    h = min(done, key=lambda x: x[1]); out = []
    while h[6] is not None: h0, n, s = h[6]; out.append((h0[2], h0[3], n, s)); h = h0
    return out[::-1]


def rasante(W, K):
    """Cota del origen de cada junta: terreno suavizado, rampa limitada y horizontal en las vigas."""
    J = np.array([k[0] for k in K] + [poner(*K[-1])[4]]); L = np.array([GIRO[k[2]][1] for k in K]); s = np.r_[0, np.cumsum(L)]; m = W.cfg.size; g = nd.gaussian_filter(W.H, 5); y = bil(g, np.clip(J, 2, m - 2)); fuera = (J < 0).any(1) | (J > m).any(1); i = np.nonzero(~fuera)[0]; y = np.interp(np.arange(len(y)), i, y[i]); viga = [i for i, k in enumerate(K) if k[2] == VIGA]
    y = nd.gaussian_filter1d(y, 2.2, mode="nearest"); mi = np.full(len(y), 2.2)
    for i in viga: a = min(np.linalg.norm(R.p - (J[i] + J[i + 1]) / 2, axis=1).min() for R in W.rivers); R = min(W.rivers, key=lambda R: np.linalg.norm(R.p - (J[i] + J[i + 1]) / 2, axis=1).min()); j = int(np.argmin(np.linalg.norm(R.p - (J[i] + J[i + 1]) / 2, axis=1))); mi[i:i + 2] = np.maximum(mi[i:i + 2], R.y[j] + 3.4)
    d = np.r_[0, np.cumsum([0. if k[2] == VIGA else GIRO[k[2]][1] for k in K])]; D = np.abs(d[:, None] - d[None]) * G          # sobre la viga, llano
    y = .5 * ((y[None] + D).min(1) + (y[None] - D).max(1)); y = np.maximum(y, (mi[None] - D).max(1))          # la rasante más próxima al terreno que cumple la rampa
    return J, y


def trazar(W):
    """Decide si hay línea, la traza y prepara el terreno. Todo lo demás se construye sabiendo por dónde pasa."""
    W.via = None; W.rail_d = np.full(W.H.shape, 1e3, np.float32); W.agua_d = W.river_d; k = W.ent["cultivos"].get("ferrocarril", 0.); r = rng(W.cfg, "ferrocarril")
    if r.random() >= k and str(W.cfg.mercancias) in ("auto", "no", "0") or not has(RECTA): return
    best = None
    for _ in range(4):                                         # varias líneas posibles: gana la que menos tierra mueve
        C = corredor(W, r); K = cadena(W, C[0], C[1]) if C else None
        if not K: continue
        J, y = rasante(W, K); d_ = np.abs(y - bil(W.H, np.clip(J, 2, W.cfg.size - 4)))[((J > 0) & (J < W.cfg.size)).all(1)]; n_ = float(np.percentile(d_, 98) + 2 * d_.mean())
        if best is None or n_ < best[0]: best = (n_, C, K, J, y, float(np.percentile(d_, 98)))
        if n_ < 7: break
    if best is None or best[5] > 17: W.log["ferrocarril"] = "el relieve no lo admite"; return
    _, C, K, J, y, _ = best; V = []; m = W.cfg.size
    for (p, a, n, s), y0, y1 in zip(K, y, y[1:]):
        n_, c, yaw, w, e, _ = poner(p, a, n, s); L = np.linalg.norm(e - p); g = (y1 - y0) / L * (1 if s >= 0 else -1); u = (c - p) @ (e - p) / L; V.append([n, *c, yaw, float(np.degrees(np.arctan(g))), float(y0 + (y1 - y0) * u / L)])
    ax = [J[0]]; hy = [y[0]]; vg = [False]
    for i, (p, a, n, s) in enumerate(K):                       # eje real cada 5 m
        L = GIRO[n][1]; M = int(round(L / 5)); d = np.radians(GIRO[n][0]) * s
        for j in range(1, M + 1): u = j / M; h = a + d * u / 2; c = L * u * (np.sin(d * u / 2) / (d * u / 2) if d else 1.); ax.append(p + c * np.array([np.cos(h), np.sin(h)])); hy.append(y[i] + (y[i + 1] - y[i]) * u); vg.append(n == VIGA)
    W.via = {"K": K, "V": V, "J": J, "y": y, "p": np.array(ax), "h": np.array(hy), "viga": np.array(vg), "pasos": [], "est": None, "extra": []}; estacion(W, C[1], C[2], r); explanar(W); W.via["pasos"] = pasos(W); W.river_d = np.minimum(W.agua_d, np.maximum(W.rail_d - 3.5, 0)).astype(np.float32)          # para calles, casas y cercas, la vía es tan infranqueable como un río
    km = np.linalg.norm(np.diff(np.clip(W.via["p"], 0, m), axis=0), axis=1).sum() / 1000; W.log["ferrocarril"] = {"km": round(float(km), 2), "vigas": sum(k[2] == VIGA for k in K), "pasos posibles": len(W.via["pasos"]), "estación": bool(W.via["est"]), "desmonte_máx": round(float(np.abs(W.via["dz"]).max()), 1)}


def estacion(W, c, N, r):
    """La recta más larga junto al pueblo: andén, edificio al lado del pueblo y apartadero enfrente si cabe. El andén y su edificio van en seco: si un cauce corre
    pegado a ese lado de la vía, se pasa al otro o a otra recta."""
    def mojado(A, B, lado):
        L = np.linalg.norm(B - A); v = (B - A) / L; n = np.array([-v[1], v[0]]) * lado; k = largo({"L": L})[1] * 2.75 + 8.; u = np.linspace(-k, k, 15)
        P = np.vstack([(A + B) / 2 + v * u[:, None] + n * o for o in (3., 9., 15., 22., 28.)]); return bool(bil(W.agua_d, P).min() < 12. or bil(W.H, P).min() < 1.)
    V = W.via; K = V["K"]; m = W.cfg.size; best = None; i = 0
    while i < len(K):
        j = i
        while j < len(K) and K[j][2] == RECTA and (V["J"][j + 1] > 60).all() and (V["J"][j + 1] < m - 60).all(): j += 1
        if j - i >= 3:
            q = (V["J"][i] + V["J"][j]) / 2; d = V["J"][j] - V["J"][i]; suyo = 1. if (N["p"] - q) @ np.array([-d[1], d[0]]) > 0 else -1.
            for l_ in (suyo, -suyo): s = np.linalg.norm(q - N["p"]) - 40. * min(j - i, 9) + (90. if l_ != suyo else 0.) + (2000. if mojado(V["J"][i], V["J"][j], l_) else 0.); best = min(best or (s, i, j, l_), (s, i, j, l_))
        i = max(j, i + 1)
    if best is None or best[0] > N["r"] + 420: return
    _, i, j, lado = best; A, B = V["J"][i], V["J"][j]; L = np.linalg.norm(B - A); v = (B - A) / L; n = np.array([-v[1], v[0]]); V["est"] = {"i": i, "j": j, "a": A, "v": v, "n": n * lado, "L": L, "N": N, "lado": lado, "c": (A + B) / 2 + n * lado * 22., "desvío": j - i >= 7}
    if V["est"]["desvío"]:                                     # apartadero al lado contrario del pueblo: dos agujas, dos contracurvas y vía paralela
        izq = lado < 0; m_ = -1 if izq else 1; e = V["est"]; V["V"][i][0] = "railsN_turnout_L" if izq else "railsN_turnout_R"; a0 = float(np.arctan2(v[1], v[0])); D = []; f = -n * lado          # f: hacia el apartadero
        def mitad(p0, a, sg):                                  # de la aguja a la paralela
            w = np.array([np.cos(a), np.sin(a)]); s_ = np.array([-w[1], w[0]]) * sg; p = p0 + w * (AGUJA[1] + 2.45) + s_ * AGUJA[0]; b = a + sg * np.radians(20.); o = []
            for _ in range(2): n_, c, yaw, w_, p, b = poner(p, b, "railsN_curve_L30_20", -sg); o.append([n_, *c, yaw, 0.])
            return o, p
        D1, P1 = mitad(A, a0, 1. if izq else -1.); Q = V["V"][j - 1]; yaw2 = rumbo(-v); o = B + v * 2.45; Q[0] = "railsN_turnout_R" if izq else "railsN_turnout_L"; Q[1], Q[2], Q[3], Q[4] = *(B - v * 2.45), yaw2, -Q[4]; D2, P2 = mitad(B, a0 + np.pi, -1. if izq else 1.); D = D1 + D2; l = float((P2 - P1) @ v); k = int(l // 25); s0 = P1
        for x in range(k): D.append([RECTA, *(s0 + v * 2.45), rumbo(v), 0.]); s0 = s0 + v * 25.
        resto = l - 25. * k                                    # el resto no cabe en una pieza: se solapa la última
        if resto > .05: D.append([RECTA, *(P2 - v * 25. + v * 2.45), rumbo(v), 0.])
        yy = lambda p: float(np.interp((np.asarray(p) - A) @ v, np.linalg.norm(V["J"][i:j + 1] - A, axis=1), V["y"][i:j + 1])); gr = lambda p: (yy(np.asarray(p) + v * 5) - yy(np.asarray(p) - v * 5)) / 10
        Q[5] = yy(Q[1:3])
        for q in D: w = np.array([np.sin(np.radians(q[3])), np.cos(np.radians(q[3]))]); q[4] = float(np.degrees(np.arctan(gr(q[1:3]) * (w @ v)))); q.append(yy(q[1:3]))
        V["extra"] = D; sep = float((P1 - A) @ f); e["sep"] = sep; e["ap"] = (P1, P2); u = np.arange(0, L + 1, 5.); of = np.interp(u, [0, 5, (P1 - A) @ v, (P2 - A) @ v, L - 5, L], [0, .3, sep, sep, .3, 0]); V["p2"] = A + v * u[:, None] + f * of[:, None]; V["h2"] = np.array([yy(p) for p in V["p2"]])


AGUJA = (3.45, 21.9)                                           # salida desviada de la aguja: separación y avance desde el origen


BASE, ANCHEN, EJE = .02, 1.029, 3.52                          # origen del andén sobre la explanada (el zócalo queda enterrado), cota de su piso y distancia de su eje al de la vía


def largo(e):
    """Centro del andén en la recta y número de piezas de 5,5 m."""
    return e["L"] / 2, int(np.clip((e["L"] - 60) // 5.5, 6, 14))


def explanar(W, solo=False):
    """Desmonte y terraplén: plataforma llana y taludes que solo tocan lo que hace falta."""
    from .terrain import _stamp
    V = W.via
    if not V: return
    H = W.H; D = np.full(H.shape, 1e3, np.float32); Z = np.zeros(H.shape, np.float32); S = np.zeros(H.shape, np.float32); f = V["viga"]; p, h = V["p"], V["h"]; ini = np.nonzero(np.diff(np.r_[1, f.astype(int), 1]) == -1)[0]; fi = np.nonzero(np.diff(np.r_[1, f.astype(int), 1]) == 1)[0]
    for a, b in zip(ini, fi): a_ = max(a - 0, 0); q = p[a_:b]; len(q) > 1 and _stamp(D, Z, S, q.astype(np.float64), h[a_:b].astype(np.float64), np.zeros(len(q)), 46., CELL)
    for p_, h_ in ([(V["p2"], V["h2"])] if "p2" in V else []) + V.get("ramales", []): _stamp(D, Z, S, p_.astype(np.float64), h_.astype(np.float64), np.zeros(len(p_)), 46., CELL)
    m = D < 46; ancho = np.zeros(H.shape, np.float32)
    if (e := V["est"]):                                        # al lado del andén la explanada es más ancha: ni el zócalo ni quien espera quedan sobre el talud
        mid, k = largo(e); Z_, X_ = np.indices(H.shape) * CELL; dx, dz = X_ - e["a"][0], Z_ - e["a"][1]; u = np.abs(dx * e["v"][0] + dz * e["v"][1] - mid) - k * 2.75 - 7.; ancho = (3.2 * (1 - smooth01(u / 9.)) * (dx * e["n"][0] + dz * e["n"][1] > 0)).astype(np.float32)
    t = np.maximum(D - MEDIA - ancho, 0); lo, hi = Z - .02 - t * .6, Z - .02 + t * .78; new = np.where(m, np.clip(H, lo, hi), H); w = smooth01((46 - D) / 8.); L_ = getattr(getattr(W, "net", None), "lock", None)
    if L_ is not None and L_.any(): w = w * np.maximum(smooth01((nd.distance_transform_edt(~L_) * CELL - .5) / 7.), 1 - smooth01((D - MEDIA) / 3.))          # el talud no se derrama sobre una calzada que ya está a su cota
    new = H + (new - H) * w; mojado = W.agua_d < 1.2; new = np.where(mojado & (new > H), H, new)
    if not solo: V["dz"] = (new - H)[m & (D < 6)] if (m & (D < 6)).any() else np.zeros(1); full = np.full(H.shape, 1e3, np.float32); _stamp(full, Z, S, p.astype(np.float64), h.astype(np.float64), np.zeros(len(p)), 200., CELL); W.rail_d = np.minimum(full, D)
    W.H = new.astype(np.float32)


def rampas(W):
    """En cada paso a nivel usado, el terreno sube con la calzada hasta la cabeza del carril."""
    V = W.via; H = W.H
    for s in W.sites:
        if "via" not in s or not s.get("puesto"): continue
        c = s["c"]; R = 34; lo = np.maximum(((c - R) / CELL).astype(int), 0); hi = np.minimum(((c + R) / CELL).astype(int) + 2, W.n); w = (slice(lo[1], hi[1]), slice(lo[0], hi[0])); Z, X = np.mgrid[w]; d = np.stack([X * CELL - c[0], Z * CELL - c[1]], -1); t = np.abs(d @ s["n"]); u = np.abs(d @ s["v"]); f = (1 - smooth01((u - 4.6) / 5.)) * (1 - smooth01((t - 9.) / 22.)); z = np.where(t < 2.6, s["cota"] - .16, s["cota"] - .02); H[w] += (z - H[w]) * f


def pasos(W):
    """Sitios donde una carretera puede cruzar la vía a nivel."""
    V = W.via; K, J, y = V["K"], V["J"], V["y"]; m = W.cfg.size; e = V["est"]; out = []
    for i, (p, a, n, s) in enumerate(K):
        if n != RECTA or (e and e["i"] <= i < e["j"]): continue
        if any(K[j][2] == VIGA for j in range(max(0, i - 1), min(len(K), i + 2))): continue
        c = (J[i] + J[i + 1]) / 2; v = (J[i + 1] - J[i]) / 25.
        if (c < 75).any() or (c > m - 75).any(): continue
        nn = np.array([-v[1], v[0]]); y0 = (y[i] + y[i + 1]) / 2 + CARRIL; z = np.array([bil(W.H, c + nn * g * np.array([14., 22., 34.])[:, None]) for g in (-1, 1)]); d = np.abs(z - y0); w = bil(W.agua_d, c + nn * np.arange(-40, 41, 8.)[:, None]).min() if W.rivers else 99.
        if d[:, 0].max() > 2.6 or d[:, 2].max() > 5. or w < 18: continue
        out.append({"c": c, "n": nn, "w": 7.8, "y": y0 - 3., "cost": float(.35 + .35 * d.max()), "r": -1, "low": 1., "used": False, "pieza": None, "via": i, "cota": y0, "v": v})
    return out


def tender(S):
    """Coloca carriles, andén, tren y señales antes que ninguna casa."""
    W = S.W; V = getattr(W, "via", None); W.vias = []
    if not V: return
    r = rng(W.cfg, "estación"); m = W.cfg.size; V["cota"] = {}
    def pon(n, x, z, yaw, pitch, y, k=LOSA, occ=True, g=0):
        f = foot(n, x, z, yaw); q = quad(f)
        if (q < .5).any() or (q > m - .5).any(): return False
        W.add("Ferrocarril", n, x, z, yaw, 1., dy=y - float(bil(W.H, np.array([[x, z]]))[0]), pitch=pitch, tag="puente", tr=False); V["cota"][W.items["Ferrocarril"][-1][:4]] = y; S.sol.add(f, k, g); occ and S.mark(quad(foot(n, x, z, yaw, 1., 1.))); return True
    for q in V["V"]: pon(*q)
    for q in V["extra"]: pon(*q, g=RAMAL)
    for s in W.sites:
        if "via" in s and s.get("puesto"): v = s["v"]; c = s["c"] - v * PASO[2]; i = s["via"]; g = (V["y"][i + 1] - V["y"][i]) / 25; pon(PASO[0], *c, rumbo(v), float(np.degrees(np.arctan(g))), s["cota"] - CARRIL + PASO[1] + .012 - g * PASO[2])
    e = V["est"]
    if not e: return
    A, v, n, L = e["a"], e["v"], e["n"], e["L"]; Y = lambda s: float(np.interp(s, np.linalg.norm(V["J"][e["i"]:e["j"] + 1] - A, axis=1), V["y"][e["i"]:e["j"] + 1])); mid, k = largo(e); yaw = rumbo(v); cae = lambda s: float(np.degrees(np.arctan((Y(s + 3) - Y(s - 3)) / 6)))
    for i in range(k): s = mid + (i - (k - 1) / 2) * 5.5; c = A + v * (s + .79) + n * EJE; pon("platform_segment", *c, yaw, cae(s), Y(s + .79) + BASE)
    for i in range(k):                                         # a lo largo del andén alternan farola, banco y maceta, nunca al mismo paso
        s = mid + (i - (k - 1) / 2) * 5.5 + r.uniform(-1.2, 1.2); q = str(r.choice([x for x in ("LampStreet_E_01_4m", "BenchStreet_02", "BenchStreet_01_green", "FlowerpotStreet_01_octa_Tagetes_orange", "FlowerpotStreet_01_rect_short_begonia_red") if has(x)])) if r.random() < .7 else None
        if q: c = A + v * s + n * (EJE + .7); W.add("Ferrocarril", q, *c, rumbo(-n), 1., dy=0., tag="sobre", tr=False); V["cota"][W.items["Ferrocarril"][-1][:4]] = Y(s) + ANCHEN
    for g in (-1, 1): s = mid + g * (k * 5.5 / 2 + 2.95); c = A + v * s + n * EJE; pon("platform_start", *c, yaw + 180 if g > 0 else yaw, -g * cae(s), Y(s) + BASE)          # la losa pega con el andén y la rampa baja hacia fuera
    e["andén"] = (mid - k * 2.75, mid + k * 2.75); o = 25.6 if e["desvío"] else 0.
    def tren(P, w, pza, y):                                    # composición enganchada: máquina y vagones, a tope de enganche
        s = 0.
        for q in pza:
            b = foot(q, 0, 0, 0)[5] * 2; c = P + w * (s + b / 2); cb = foot(q, *c, rumbo(w))[:2] - c
            if not pon(q, *(c - cb), rumbo(w), 0., y(c) + CARRIL - (.16 if "loco" in q else .02), OBJETO, False): break
            s += b + .55
        return s
    col = lambda t, o_: [x for x in (f"{t}_{c}" for c in o_.split()) if has(x)]; caja, llano, cuba = col("wagon_box", "red green blue yellow old plain"), col("wagon_flat", "red green grey black old"), col("wagon_tanker", "black grey green red old"); yy = lambda c: Y((c - A) @ v)
    carga = lambda: [str(r.choice(caja))] * int(r.integers(1, 4)) if r.random() < .5 else [str(r.choice(cuba))] * int(r.integers(1, 4)) if r.random() < .5 else [str(r.choice(llano)) for _ in range(int(r.integers(1, 3)))]
    if e["desvío"]: P1, P2 = e["ap"]; l = float((P2 - P1) @ v); T = sum((carga() for _ in range(4)), []); lim = []; s = r.uniform(3, 12); [lim.append(q) for q in T if sum(foot(x, 0, 0, 0)[5] * 2 + .55 for x in lim + [q]) < l - s - 8]; tren(P1 + v * s, v, lim, yy)
    if r.random() < .75: T = [str(r.choice(col("loco_chme3", "blue green red old")))] + carga() + carga(); s = mid - min(L / 2 - o - 4, 34); tren(A + v * s, v, T[:4], yy)
    for g in (-1, 1):                                          # señal de entrada a cada lado
        s = L / 2 + g * (L / 2 - 4); p = A + v * s - n * (3.4 if not e["desvío"] else 3.4) * (1 if not e["desvío"] else -1); has("Signal") and pon("Signal", *p, rumbo(-v * g), 0., Y(s) + .1, OBJETO)


def _zocalo(W, q, y):
    """Puntos del borde inferior de una pieza de andén cuya cota de apoyo es y: sitio y altura."""
    b = pf(q[0])["bb"]; c = np.array(q[1:3], float); f = foot(q[0], *q[1:4], q[4]); u, n = f[2:4], np.array([-f[3], f[2]]); g = np.array([[a, d] for a in np.linspace(-1, 1, 5) for d in np.linspace(-1, 1, 7)]); P = f[:2] + u * (g[:, :1] * f[4]) + n * (g[:, 1:] * f[5]); w = np.array([np.sin(np.radians(q[3])), np.cos(np.radians(q[3]))])
    return P, y + b[1] + (P - c) @ w * np.tan(np.radians(q[6]))


def en_vilo(W, tope=.03):
    """Piezas del andén con el zócalo por encima del suelo: [(pieza, hueco, x, z)]."""
    from .ribera import malla
    bad = []
    for q in W.items.get("Ferrocarril", []):
        if not q[0].startswith("platform_"): continue
        P, z = _zocalo(W, q, float(bil(W.H, np.array([q[1:3]], float))[0]) + q[5]); h = z - malla(W.H, P)
        if h.max() > tope: bad.append((q[0], round(float(h.max()), 2), round(q[1], 1), round(q[2], 1)))
    return bad


def calza(W):
    """Sube la tierra lo justo hasta el zócalo del andén que haya quedado al aire porque otra obra rebajó su pie. Las piezas no se mueven de su cota."""
    from .ribera import malla
    mal = {t[2:] for t in en_vilo(W)}; L = W.items.get("Ferrocarril", [])
    if not mal: return 0
    C = np.array([q[1:3] for q in L], float); y = bil(W.H, C) + np.array([q[5] for q in L]); H = W.H.astype(float)
    for q, y_ in zip(L, y):
        if (round(q[1], 1), round(q[2], 1)) not in mal: continue
        P, z = _zocalo(W, q, y_); x = P / CELL; i, j = np.floor(x).astype(int).clip(0, W.n - 2).T; u, v = x[:, 0] - i, x[:, 1] - j; b = u + v < 1; J = np.stack([np.where(b, j, j + 1), j, j + 1], 1); I = np.stack([np.where(b, i, i + 1), i + 1, i], 1); c = np.stack([np.where(b, 1 - u - v, u + v - 1), np.where(b, u, 1 - v), np.where(b, v, 1 - u)], 1)
        for _ in range(40):
            g = z + .01 - (c * H[J, I]).sum(1)
            if g.max() < .02: break
            np.maximum.at(H, (J, I), H[J, I] + c * (np.maximum(g, 0) / (c ** 2).sum(1))[:, None])
    W.H = H.astype(np.float32); h = bil(W.H, C)
    for i, q in enumerate(L): L[i] = (*q[:5], float(y[i] - h[i]), *q[6:])
    return len(mal)


def asentar(W):
    """Al final, cada pieza recupera su cota exacta aunque el terreno se haya retocado alrededor."""
    V = getattr(W, "via", None)
    if not V or "cota" not in V: return
    explanar(W, True); rampas(W); L = W.items["Ferrocarril"]; P = np.array([q[1:3] for q in L]).reshape(-1, 2); h = bil(W.H, P)
    for i, q in enumerate(L):                                  # por pieza y sitio, no por orden: por el camino se ha podido retirar alguna
        if q[:4] in V["cota"]: L[i] = (*q[:5], float(V["cota"][q[:4]] - h[i]), *q[6:])
