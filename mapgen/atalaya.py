"""El observatorio en cota: un puesto de verdad en lo alto de una cresta, con un valle, un cruce o un pueblo a sus pies.

Tres trozos, cada uno en su rellano y a la altura que le da el monte: delante, asomado a la cresta militar, el puesto de observación con sus dos nidos de flanco;
detrás, ya en la contrapendiente, el abrigo donde vive la escuadra; y más abajo, a cubierto de vistas, el aparcadero al que llega la pista. Entre uno y otro se sube
por un ramal. Nada de lo que hay detrás se ve desde el objetivo, y la pista se traza por donde menos se la vea."""
import cv2
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from skimage.graph import route_through_array

from . import critica, niveles
from .core import CELL, bil, resample
from .alveolos import amuebla
from .obra import MURO, Obra, box, mio, rot, uno
from .puestos import _servicio, _tienda, _tiendas, ficha, frente, junto, matas, nido, polar
from .site import bear
from .solid import quad

GALIBO = 11.                                 # metros por debajo de la cresta que se da al abrigo como mucho


# ---------------------------------------------------------------- los tres trozos, cada uno en sus ejes: z hacia el objetivo
def mirador(r, O, partido=None):
    """La línea de observación, cerrada como una trinchera: parapeto en quiebros por delante, un nido en cada punta girado a cubrir su flanco, espaldón por detrás
    y un solo paso, el ramal que baja a retaguardia. Todo muro nace en otro y muere en otro."""
    q = partido or str(r.choice(["casamata", "galería", "galería", "torre"])); L = r.uniform(9.5, 12.5); n = int(r.integers(4, 6)); z0 = r.uniform(.2, .9); e = str(r.choice(["sacos medios", "parapeto", "sacos medios"])); com = r.uniform(.012, .022); hueco = 0.
    if q == "casamata":
        N = [k for k in (("Bunker_01_3fp_Camo", "Bunker_01_1fp_Camo") if O.b != "US" else ()) + ("Bunker_01_3fp", "Bunker_01_1fp") if mio(k)]
        if N: nm = str(r.choice(N[:2])); B = box(nm); zc = z0 + 1.2 - (B[5] - B[2]) / 2; O.pon(nm, 0., zc, 0., centro=True, modo="recto", tag="búnker"); hueco = (B[3] - B[0]) / 2 + .1
        else: q = "galería"
    y = z0 - 2.2; nm = O.nombre("torre chica") if q == "torre" else None; zb = zc - 6.4 if q == "casamata" else y - 5.6 if q == "torre" else y - 3.9; NI = {}; P = []; ya = [i for i, k in enumerate(O.Q) if k[5]["tag"] == "búnker"]; G = r.uniform(26., 40.)
    for s in (-1, 1): c = np.array([s * (L + 3.), z0 - com * L ** 2 - .9]); R = r.uniform(2.5, 2.88); g = s * G; ya += nido(O, c, g, R, 210., "curvo", True, r.random() < .75, ()); NI[s] = (c + polar(g - s * 75., R), c + polar(g + s * 75., R), c, g, R); P += [c + [s * 3.8, 3.2], c + [s * 4.2, -4.]]
    x = np.linspace(-1, 1, 2 * n - 1); D = []
    for s in (-1, 1):                                          # el parapeto, de la punta de un nido a la del otro o a la casamata
        a = NI[s][0]; k = np.linspace(abs(a[0]), hueco, n); z = z0 - com * k ** 2 + r.normal(0, .5, n); z[0] = a[1]; z[-1] = z0 - .6 if hueco else z0; D.append(np.c_[s * k, z])
    T = [D[0], D[1][::-1]] if hueco else [np.vstack([D[0], D[1][::-1][1:]])]; ya += [i for Q in T for i in O.cadena(Q, e, False, (), "muro", salvo=ya)]
    for Q in T:                                                # y detrás de él, lo que hace falta a mano
        for a, b in zip(Q, Q[1:]):
            v = uno(b - a); m = np.array([v[1], -v[0]]); m = m if m[1] < 0 else -m; l = float(np.linalg.norm(b - a)); t = str(r.choice(["rejilla", "cajas munición", "cajón", "cajas munición", ""]))
            if t == "rejilla": O.tarima((a + b) / 2 + m * 1.35, float(np.degrees(np.arctan2(-v[1], v[0]))), min(l - 1., 7.7), 1.27)
            elif t: [junto(O, t, a + m * .65, v, m, .9 + 1.35 * k) for k in range(max(int(l // 1.6) - int(r.integers(0, 2)), 1))]
    # espaldón y ramal: la espalda va de nido a nido y solo se abre donde baja el paso
    s = float(r.choice([-1, 1])); xr = s * r.uniform(3.4, 6.); zr = zb - r.uniform(3.4, 5.); dx = r.uniform(-1.4, 1.4); f = r.uniform(.9, 1.6)
    for k in (-1, 1): h = np.array([xr + k * 1.3, zb]); O.cadena(np.array([NI[k][1], [k * (L + .6), zb + f], h, h + [dx, zr - zb]])[::k], "sacos medios" if e == "parapeto" else e, False, (), "muro", salvo=ya)
    for k in (-1, 1):                                          # el ajuar de cada nido, cuando ya están puestos los muros que lo cierran
        _, _, c, g, R = NI[k]
        for t, a, l in (("cajas munición", 180. - 35. * k, R - 1.1), ("silla", 180. + 40. * k, R - 1.2), ("cajas munición" if r.random() < .5 else "cajón", 180. - 5. * k, R - .5)): O.pon(O.nombre(t), *(c + polar(g + a, l)), g + a + r.normal(0, 9), centro=True)
    O.tarima((xr + dx / 2, (zb + zr) / 2 + .2), bear(np.array([dx, zr - zb])), 1.27, max(zb - zr - .6, 1.3))
    if q == "galería":                                         # el puesto cubierto: suelo de rejilla, mesas contra el parapeto y la red por techo
        w = 3.84 * int(r.integers(2, 4)); O.tarima((0., y - .5), 0., w, 2.54); s = float(r.choice([-1, 1])); O.pon(O.nombre("mesa radio"), -s * w * .28, y + .5, 180., centro=True); O.pon(O.nombre("silla"), -s * w * .28, y - .75, r.normal(0, 9), centro=True); j = O.pon(O.nombre("mesa"), s * w * .16, y + .45, 0., centro=True); j is not None and [O.encima(j, t) for t in ("papeles", "cuaderno")]; O.pon(O.nombre("silla"), s * w * .16, y - .7, r.normal(0, 9), centro=True); O.pon(O.nombre("red grande"), 0., y - 1.2, r.normal(0, 2), centro=True, cubre=True)
    elif q == "torre": B = box(nm); d = (B[5] - B[2]) / 2; O.pon(nm, -s * 1.2, y - 1.2 - d, 0., centro=True, modo="recto", tag="torre"); u = -s * 6.4; j = O.pon(O.nombre("mesa radio"), u, y - 1.6, 180., centro=True); O.pon(O.nombre("silla"), u, y - 2.8, r.normal(0, 9), centro=True); O.pon(O.nombre("red chica"), u, y - 2., r.normal(0, 3), centro=True, cubre=True)
    else: u = -s * 2.6; O.pon(O.nombre("mesa radio"), u, zb + 1.3, 0., centro=True); O.pon(O.nombre("silla"), u, zb + 2.5, 180. + r.normal(0, 9), centro=True); O.pon(O.nombre("red chica"), u, zb + 2.2, 0., centro=True, cubre=True)
    if r.random() < .75: frente(O, [(-L - 3, z0 - 1.6), (0., z0 + .6), (L + 3, z0 - 1.6)], "espino", r.uniform(6.5, 9.))
    P += [np.array([xr + dx + k * 3., zr]) for k in (-1, 1)]; return q, cv2.convexHull(np.array(P, np.float32))[:, 0].astype(float), np.array([xr + dx, zr])


def abrigo(r, O, duerme=2):
    """La vida del puesto, en la contrapendiente: las tiendas, la radio y las letrinas de espaldas a un mismo muro que da la vuelta por los costados; delante, dos
    servicios con el paso al ramal entre ellos."""
    w, d = _tiendas(O); n = duerme; p = w + r.uniform(1.4, 2.2); s = float(r.choice([-1, 1])); X = (n - 1) * p / 2 + w / 2; zb = -4.6 - d; WR, WL = 10.6, 8.4; e = str(r.choice(["sacos medios", "sacos", "parapeto"])); m = MURO[e]["t"] + .05; xs = {s: X + 1.6 + WR, -s: X + 1.8 + WL}
    F = {"bando": O.b, "pretil": "sacos medios"}; ala = {k: r.uniform(6., 8.5) for k in (-1, 1)}; O.cadena(np.array([(-xs[-1] - m, zb + ala[-1]), (-xs[-1] - m, zb - m), (xs[1] + m, zb - m), (xs[1] + m, zb + ala[1])]), e, False, (), "muro")
    [_tienda(O, O.nombre("tienda"), ((i - (n - 1) / 2) * p, -4. - d / 2), 0.) for i in range(n)]; amuebla(O, F, {"z": "radio", "o": np.array([s * (xs[s] - WR / 2), zb]), "g": 0., "W": WR, "D": 9.4, "cerrado": (0, 0)}); amuebla(O, F, {"z": "letrinas" if r.random() < .6 else "generador", "o": np.array([-s * (xs[-s] - WL / 2), zb]), "g": 0., "W": WL, "D": 6.4, "cerrado": (0, 0)})
    T = {"descanso": (10., 6.), "cubeto": (9.5, 8.8), "suministros": (12.5, 8.), "agua": (8., 6.4)}; S_ = [str(q) for q in r.permutation(list(T))][:2]; paso = 3.2; a, b = T[S_[0]], T[S_[1]]; x0 = -(a[0] + b[0] + paso) / 2; z = 3.2; top = z + max(a[1], b[1])
    for t, (l, h) in zip(S_, (a, b)): _servicio(O, t, (x0 + l / 2, top - h / 2), 180., l, h); x0 += l + paso
    j = O.pon(O.nombre("hoguera"), s * r.uniform(1., 2.6), .4, r.uniform(0, 360), centro=True)
    if j is not None: h_ = np.array(O.Q[j][1:3], float); [O.pon(O.nombre(str(r.choice(["banco", "cajón", "tronco"]))), *(h_ + polar(g, 1.8)), g + r.normal(0, 7), centro=True) for g in r.permutation([35, 150, 270])[:2]]
    O.pon(O.nombre("red grande"), 0., -4. - d / 2, r.normal(0, 3), centro=True, cubre=True); l = (a[0] + b[0] + paso) / 2 + 1.; x1, x2 = -xs[-1] - 1.8, xs[1] + 1.8; return np.array([(x1, zb - 2.), (x2, zb - 2.), (x2, 1.5), (max(l, 8.), top + 1.6), (min(-l, -8.), top + 1.6), (x1, 1.5)])


def aparcadero(r, O):
    """Donde se dejan los vehículos: la pista entra por z = 0, a un lado espera el centinela y al fondo están las plazas, bajo la red."""
    s = float(r.choice([-1, 1])); W_, D_ = 15., 9.; _servicio(O, "vehículos", (0., 21.5 - D_ / 2), 180., W_, D_, str(r.choice(["sacos medios", "parapeto"]))); O.pon(O.nombre("red grande"), -s * 1.5, 16.6, 90. * int(r.integers(2)), centro=True, cubre=True); O.rodadas.append((np.array([0., 0.]), np.array([0., 14.]), 4.)); nido(O, (s * 6.4, 3.4), 180. - s * 14., 2.5, 160., "curvo", True, r.random() < .6)
    for i, t in enumerate(("bidón lleno", "bidón lleno", "garrafa", "neumático")[:int(r.integers(2, 5))]): O.pon(O.nombre(t), -s * 8.6, 6.4 + 1.1 * i, r.uniform(0, 360), centro=True)
    O.pon(O.nombre("tablón"), -s * 5.4, 1.2, 180., centro=True); return np.array([(-9.8, 0.), (9.8, 0.), (9.8, 23.), (-9.8, 23.)])


# ---------------------------------------------------------------- el sitio
def _plano(W, C, R):
    """Pendiente media y lo que se despega del plano el terreno alrededor de cada punto C."""
    a = np.radians(np.arange(0, 360, 30)); D = np.vstack([[0, 0], .55 * R * np.c_[np.sin(a), np.cos(a)], R * np.c_[np.sin(a), np.cos(a)]]); H = bil(W.H, (C[:, None] + D[None]).reshape(-1, 2)).reshape(len(C), -1); A = np.c_[D, np.ones(len(D))]; k = H @ np.linalg.pinv(A).T; return np.hypot(k[:, 0], k[:, 1]), np.sqrt(((H - k @ A.T) ** 2).mean(1)), k[:, :2]


def _atras(W, p, u, ob, z0, d, abre, R, baja, cuesta, libre):
    """El mejor rellano por detrás de p: más bajo que la cresta, fuera de las vistas del objetivo y sin mucha cuesta. [(nota, punto, hacia arriba)]"""
    from .militar import ve
    g = bear(-u); C = np.array([p + polar(g + a, l) for l in np.arange(d[0], d[1] + 1, 5.) for a in np.arange(-abre, abre + 1, 15.)]); C = C[((C > 50) & (C < W.cfg.size - 50)).all(1)]
    if not len(C): return []
    h = bil(W.H, C); s, e, k = _plano(W, C, R); ok = (h < z0 - baja) & (np.linalg.norm(C - p, axis=1) > libre + np.abs(z0 - h) / .6) & (s < cuesta) & (h > W.alto(3.)) & (bil(W.river_d, C) > 26.); I = np.nonzero(ok)[0]
    if not len(I): return []
    v = ve(W, ob, 2., C[I], 36, 2.4); I = I[~v]; return sorted(((float(e[i] * 1.2 + s[i] * 6. + .035 * np.linalg.norm(C[i] - p) + .12 * max(z0 - h[i] - GALIBO, 0.)), C[i], uno(k[i]) if s[i] > .03 else u) for i in I), key=lambda q: q[0])


def busca(W, net, G, r, tema="pueblo"):
    """Las crestas desde las que se domina algo, ya con su espalda. El tema dice qué pesa más: un pueblo, un cruce de caminos o el fondo de un valle. Devuelve fichas de sitio, la mejor primero."""
    from .militar import GRANDES, objetivos, ve
    ok = (G["sl"] < 21) & (G["agua"] > 44) & (G["mar"] > 40) & (G["borde"] > 130) & (G["pue"] > 130) & (G["via"] > 42) & (G["via"] < 620) & G["firme"] & (G["tren"] > 60) & (G["gran"] > 110) & (net.extra < 300)
    for q in W.pois: ok &= np.hypot(G["X"] - q["p"][0], G["Z"] - q["p"][1]) > (240 if q["kind"] == "base militar" else 90 if q["kind"] in GRANDES else 130)
    w = np.where(ok, (.02 + G["T"]) ** 5, 0.).ravel(); J = objetivos(W)
    f = np.nonzero(((G["T"] < .16) & (G["borde"] > 90) & (G["mar"] > 60) & (G["sl"] < 9)).ravel())[0]; J += [(np.array([G["X"].ravel()[i], G["Z"].ravel()[i]]), .9, "valle") for i in (r.choice(f, min(len(f), 160), False) if len(f) else [])]
    if w.max() <= 0 or not J: return []
    CL = {"pueblo": ("pueblo",), "cruce": ("cruce", "puente"), "valle": ("valle",)}[tema]; K = np.array([q for q, *_ in J]); pe = np.array([v * (2.6 if k in CL else .12 if k == "valle" else .7) for _, v, k in J]); hK = bil(W.H, K); I = np.unique(r.choice(w.size, min(520, int((w > 0).sum())), False, p=w / w.sum())); P = np.c_[G["X"].ravel()[I], G["Z"].ravel()[I]]; hP = bil(W.H, P); Rd = np.vstack([L.p[::4] for L in W.roads if L.kind != "sendero"]); hR = bil(W.H, Rd); tR = cKDTree(Rd); rel = float(np.percentile(W.H[W.H > 1], 97) - np.percentile(W.H[W.H > 1], 10)); dom = float(np.clip(.11 * rel, 7., 34.)); out = []
    for i, p in enumerate(P):
        d = np.linalg.norm(K - p, axis=1); m = np.nonzero((d > 140) & (d < 1150) & (hP[i] - hK > dom * .8))[0]
        if not len(m): continue
        v = m[ve(W, p, 1.8, K[m], 36)]
        if not len(v): continue
        val = pe[v] * np.clip((hP[i] - hK[v]) / dom, .6, 1.8) * np.exp(-((d[v] - 480.) / 460.) ** 2); q = np.array(tR.query_ball_point(p, 800.), int)[::3]; q = q[np.linalg.norm(Rd[q] - p, axis=1) > 90.] if len(q) else q; rv = ve(W, p, 1.8, Rd[q], 24) if len(q) else np.zeros(0, bool); jb = int(v[np.argmax(val)]); u = uno(K[jb] - p); a = bear(u); L_ = np.array([p + polar(a + t, l) for t in (-50, -30, -10, 10, 30, 50) for l in (180., 320., 460.)]); L_ = np.clip(L_, 2, W.cfg.size - 4); valle = float((hP[i] - bil(W.H, L_) > dom * .7).mean()); out.append((float(np.sort(val)[::-1][:4].sum() + 1.5 * (rv.mean() if len(rv) else 0.) + 1.1 * valle + .8 * G["T"].ravel()[I[i]] + r.random() * .2), i, jb, len(v), float(rv.mean()) if len(rv) else 0., valle))
    F = []
    for nota, i, jb, nv, rv, valle in sorted(out, reverse=True)[:26]:
        p = P[i]; u = uno(K[jb] - p); k = _plano(W, p[None], 10.)[2][0]; u = uno(uno(-k) * .55 + u) if np.hypot(*k) > .05 and -k @ u > 0 else u
        A = _atras(W, p, u, K[jb], hP[i] + 1.2, (24., 54.), 55., 11., 1.4, .36, 19.)
        for na, a, ka in A[:3]:
            B = _atras(W, a, uno(p - a), K[jb], float(bil(W.H, a[None])[0]) + .6, (30., 78.), 105., 10., 0., .3, 28.); B = [b for b in B if np.linalg.norm(b[1] - p) > 40. and G["via"][tuple(np.clip((b[1][::-1] / net.c).astype(int), 0, G["via"].shape[0] - 1))] > 20.]
            if B: F.append((nota - 2. * (J[jb][2] not in CL) - .16 * na - .12 * B[0][0], p, u, (a, ka), B[:3], K[jb], J[jb][2], nv, rv, valle, float(hP[i] - hK[jb]))); break
    return sorted(F, key=lambda q: -q[0])


def _trochas(T, Q, paso=.5):
    """Las veredas a pie entre los rellanos: por dentro de cada recinto, rodeando muros y enseres. T, las obras con su giro y su origen; Q, los sitios por los que hay que pasar."""
    L = [(np.asarray(quad(f)) @ rot(a).T + o) for O, a, o in T for f, q in zip(O.F, O.Q) if not q[5]["cubre"] and q[5]["modo"] != "pisa"]; A = np.vstack([*L, Q]); lo = A.min(0) - 5.; n = np.ceil((A.max(0) + 5. - lo) / paso).astype(int); M = np.zeros((n[1], n[0]), np.uint8)
    for q in L: cv2.fillConvexPoly(M, np.rint((q - lo) / paso * 16).astype(np.int32), 1, cv2.LINE_8, 4)
    D = nd.distance_transform_edt(M == 0) * paso; C = np.where(D < .35, 60., 1. + 5. * np.clip(1.3 - D, 0, 1.3)); out = []
    for a, b in zip(Q, Q[1:]): ij = [tuple(int(v) for v in np.rint((np.asarray(p) - lo) / paso))[::-1] for p in (a, b)]; q = np.array(route_through_array(C, *ij, fully_connected=True, geometric=True)[0], float)[:, ::-1] * paso + lo; out.append(np.vstack([a, q[2:-2], b]))
    return out


def _une(Q, C, w=3.2):
    """El contorno del puesto: sus tres recintos y los ramales que los cosen, en un solo polígono. El monte de en medio se queda como está."""
    A = np.vstack(Q); lo = A.min(0) - 6.; k = 4.; n = np.ceil((A.max(0) + 6. - lo) * k).astype(int); M = np.zeros((n[1], n[0]), np.uint8); f = lambda p: np.rint((np.asarray(p) - lo) * k * 16).astype(np.int32)
    for q in Q: cv2.fillPoly(M, [cv2.convexHull(f(q))[:, 0]], 1, cv2.LINE_8, 4)
    for a, b in C: cv2.line(M, tuple(int(v) for v in f(a)), tuple(int(v) for v in f(b)), 1, int(w * k), cv2.LINE_8, 4)
    c = max(cv2.findContours(M, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea); return cv2.approxPolyDP(c, 1.6, True)[:, 0] / k + lo


def _quiebra(W, Q):
    """La cuesta que queda dentro de un rellano ya hecho: el 3 % más empinado."""
    from .militar import mancha
    M = mancha(W, Q); ij = np.argwhere(M); lo, hi = np.maximum(ij.min(0) - 1, 0), ij.max(0) + 2; w = (slice(lo[0], hi[0]), slice(lo[1], hi[1])); a, b = np.gradient(W.H[w].astype(float), CELL); return float(np.quantile(np.hypot(a, b)[M[w]], .97))


def despliega(W, net, r, n):
    """Levanta hasta n observatorios en cota. Cada uno se queda solo si la pista llega a él; si no, el monte vuelve a como estaba."""
    from . import militar as mi
    out = W.log["atalayas"] = []; ya = []
    if n <= 0: return 0
    T = 3 * [str(q) for q in r.permutation(["pueblo", "cruce", "valle"])]; S = None; intentos = 0          # si los puntos sorteados no dan para todos, se sortean otros
    while len(out) < n and intentos < 44:                      # cada uno vigila una cosa distinta, si el mapa la tiene
        if not S:
            if S is not None or not T: T = T[1:]
            if not T: break
            S = busca(W, net, mi._mallas(W, net), r, T[0])
            if not S: S = []; intentos += 1; continue
        nota, p, u, (a, ka), B, ob, que, nv, rv, valle, alto = S.pop(0)
        if ya and min(np.linalg.norm(p - q) for q in ya) < 650.: continue
        intentos += 1; b = W.mil["otro"] if r.random() < mi.CIFRAS["disputa"] else W.mil["bando"]; ag = bear(u); R = rot(ag); loc = lambda q: (np.asarray(q, float) - p) @ R
        O = M = None
        for _ in range(7):                                     # se dibuja varias veces y se queda el que mejor cierra
            o = Obra(r, b); q1 = Obra(r, b); q2 = Obra(r, b); part, P1, sale = mirador(r, o); P2 = abrigo(r, q1, 1 + int(r.random() < .45)); P3 = aparcadero(r, q2); malo = sum(len(x.rendijas()) * 1.5 + len(x.huecos) for x in (o, q1, q2))
            if M is None or malo < M[0]: M = (malo, o, q1, q2, part, P1, P2, P3, sale)
            if malo == 0: break
        malo, O, Q1, Q2, part, P1, P2, P3, sale = M; vuelve = mi.instantánea(W, net); vis = None; hecho = None; cab = len(W.cabos)
        y2 = bear(ka) - ag; c2 = loc(a); en2 = lambda q: c2 + np.asarray(q, float) @ rot(y2).T; P2_ = en2(P2)
        holgado = cv2.convexHull((P1 + np.array([uno(q - P1.mean(0)) for q in P1]) * 1.6).astype(np.float32)); toca = lambda q: cv2.intersectConvexConvex(holgado, cv2.convexHull(q.astype(np.float32)))[0] > .05
        for _ in range(5):                                     # entre el ramal del mirador y el abrigo tiene que caber una persona: si no, el abrigo se aparta un paso
            if not toca(P2_): break
            c2 = c2 + uno(c2) * .7; P2_ = en2(P2)
        if toca(P2_): vuelve(); continue
        X = net.h.shape[0]; zz, xx = np.mgrid[:X, :X] * net.c; cer = np.hypot(xx - p[0], zz - p[1]) < 620.; C_ = np.c_[xx[cer], zz[cer]]; vis = np.zeros((X, X), bool); vis[cer] = mi.ve(W, ob, 2.2, C_, 30, 1.9)
        for nb, c, kc in B:                                    # el aparcadero, con la boca hacia fuera del puesto
            for giro in (0., 40., -40., 80., -80.):
                y3 = bear(uno(a - c)) + giro; R3 = rot(y3); g = c - R3 @ np.array([0., 11.5]); P3m = g + P3 @ R3.T; P3_ = loc(P3m)
                if any(cv2.intersectConvexConvex(cv2.convexHull(np.asarray(q, np.float32)), cv2.convexHull(P3_.astype(np.float32)))[0] > .5 for q in (P1, P2_)): continue
                h = bil(W.H, np.array([g, g - R3[:, 1] * 22.]))
                if abs(h[1] - h[0]) > 5.5: continue
                fin = loc(g + R3 @ np.array([0., 12.])); alta, baja = _trochas([(O, 0., np.zeros(2)), (Q1, y2, c2), (Q2, y3 - ag, loc(g))], [sale, en2((0., 1.4)), fin]); P = _une([P1, P2_, P3_], [s_ for q in (alta, baja) for s_ in zip(q[::4], [*q[4::4], q[-1]])]); mun = p + P @ R.T; mv = [mi.explana(W, net, mi.mancha(W, p + q @ R.T, 1.4), llano=l, cae=(.6, .7)) for q, l in ((P3_, .05), (P2_, .07), (P1, .08))]; tuerce = max(_quiebra(W, p + q @ R.T) for q in (P1, P2_, P3_))
                if tuerce > .2: vuelve(); continue             # el talud de un rellano pisa a otro: allí todo quedaría volcado
                W.cabos.append((mun.mean(0), float(np.ptp(mun, 0).max()) * .6 + 6.)); net.extra += 55. * vis; no = []
                try: L = mi.acceso(W, net, g, -R3[:, 1], 16., "tierra", "op", None, mi.mancha(W, mun, .1), no)
                finally: net.extra -= 55. * vis
                q = None if L is None else L.p[np.linalg.norm(L.p - p, axis=1) < 600.]; oc = 0. if q is None or not len(q) else 1. - float(vis[tuple(np.clip((q[:, ::-1] / net.c).astype(int), 0, X - 1).T)].mean())
                if L is None or oc < (.7 if intentos < 9 else .45): vuelve(); del W.cabos[cab:]; continue          # si desde el objetivo se ve subir a los relevos, no vale
                hecho = (L, y3, g, P, mun, max(mv), alta, baja, oc); break
            if hecho: break
        if not hecho: continue
        L, y3, g, P, mun, mv, alta, baja, oc = hecho; niveles.une(O, Q1, y2, c2); niveles.une(O, Q2, y3 - ag, loc(g)); [O.manchas.append(_senda(q)) for q in (alta, baja)]; F = ficha("OP", "atalaya", b, O, P, "tierra"); F["matas"] = matas(O); o = critica.de_obra(O, P);
        F.update(nota=0., defectos={}, huella=critica.huella(o) if o is not None else np.zeros(1), rendijas=[], a=ag, g=p.copy(), mundo=mun, mirador=part, oculto=round(oc, 2), domina=round(alto, 1)); W.pois.append({"kind": "observatorio", "p": g.copy(), "dir": rot(y3)[:, 1], "road": L, "F": F, "mira": np.asarray(ob, float).copy(), "ve": nv, "claro": 2.}); mi.cierra(net, mun, 6., g, -rot(y3)[:, 1], 16., L); mi.veta(W); ya.append(p); out.append({"mirador": part, "bando": b, "vigila": que, "domina": round(alto, 1), "ve": nv, "vías a la vista": round(rv, 2), "valle": round(valle, 2), "pista oculta": round(oc, 2), "desmonte": round(mv, 1)}); S = []
    return len(out)


def _senda(Q, w=1.5):
    """La trocha que va de un rellano a otro, con las esquinas redondeadas."""
    q = resample(np.asarray(Q, float), 1.5); q = np.vstack([q[:1], nd.gaussian_filter1d(q, 1.6, axis=0, mode="nearest")[1:-1], q[-1:]]); v = np.gradient(q, axis=0); v /= np.maximum(np.linalg.norm(v, axis=1), 1e-6)[:, None]; m = np.c_[-v[:, 1], v[:, 0]]; return [*(q + m * w / 2), *(q - m * w / 2)[::-1]], "tierra"


def despeja(W):
    """Delante de un observatorio no hay árbol que tape lo que vigila: se corta el cono de vistas donde el monte sube hasta los ojos del vigía. La tala
    acaba donde empieza el pueblo: nadie se lleva los árboles de una alameda ni los de los patios."""
    k = 0; C = [b["f"][:2] for b in W.buildings if b["type"] != "anexo"]; casas = cKDTree(np.array(C)) if C else None
    for P in W.pois:
        if P["kind"] != "observatorio" or "mira" not in P: continue
        F = P["F"]; p = np.asarray(F["g"], float); d = float(np.linalg.norm(P["mira"] - p)); z0 = float(bil(W.H, p[None])[0]) + 1.7; z1 = float(bil(W.H, P["mira"][None])[0]) + 1.; u = (P["mira"] - p) / max(d, 1.); n = np.array([-u[1], u[0]])
        for l in ("Árboles", "Arbustos"):
            Q = W.items.get(l, [])
            if not Q: continue
            X = np.array([(q[1], q[2]) for q in Q]) - p; s, t = X @ u, np.abs(X @ n); m = (s > 1.) & (s < min(d * .8, 260.)) & (t < 7. + .15 * s); m &= (s < 25.) | (casas.query(X + p)[0] > 55.) if casas is not None else True; I = np.nonzero(m)[0]
            if not len(I): continue
            h = bil(W.H, X[I] + p) + np.array([box(Q[i][0])[4] * Q[i][4] for i in I]); f = set(I[h > z0 + (z1 - z0) * s[I] / d - .4].tolist()); k += len(f); W.items[l] = [q for i, q in enumerate(Q) if i not in f]
    W.log["talados_por_vistas"] = k; return k
