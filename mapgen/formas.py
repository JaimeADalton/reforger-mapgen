"""Formas del relieve. Cada una es una historia geológica distinta: cambia el levantamiento, la roca, el nivel del mar o el remate, no un ruido por otro.

La erosión fluvial de terrain.py sigue siendo el motor común; una forma solo dice dónde se levanta el terreno, cuánto resiste y qué le ocurre después
(hielo, sequía, sedimentación, inundación)."""
import numpy as np
from scipy import ndimage as nd

from .core import CELL, noise, smooth01

BASE = {"reposo": (34.5, 5.5, 25., 68.), "lam": 2300., "contraste": 1.25, "K": 1., "tal": (33., 6., 22., 46.), "aluvial": ((1.2e5, 9.), (9e5, 20.)), "energía": (1., 1., 1.), "fuerza": 1., "detalle": 1., "nivel": 0., "umbral": 5.2e5, "playa": 70., "caudal": (1.1, 2.4),
        "levanta": None, "remate": None, "directo": None, "trazas": None, "agua": 1., "lagos": 0., "seco": False, "mar": None}


# ---------------------------------------------------------------- levantamiento
def eje(gx, gz, r, amp=.11, a=None):
    """Eje sinuoso que cruza la comarca: distancia al eje y recorrido de 0 (salida) a 1 (cabecera)."""
    a = r.uniform(0, 2 * np.pi) if a is None else a; u, v = np.cos(a), np.sin(a); s = (gx - .5) * u + (gz - .5) * v; t = -(gx - .5) * v + (gz - .5) * u; f1, f2, k1, k2 = r.uniform(1.1, 1.9), r.uniform(2.6, 4.2), *r.uniform(0, 6.3, 2)
    amp = amp * r.uniform(.6, 1.7); eje.a = a; return np.abs(t - amp * np.sin(2 * np.pi * f1 * s + k1) - .3 * amp * np.sin(2 * np.pi * f2 * s + k2) - r.uniform(-.17, .17)), np.clip(s + .7, 0, 1.4) / 1.4


def valle(up, gx, gz, d_sea, r, dx, G):
    """Valle mayor encajado entre dos sierras; los laterales los abre la propia erosión."""
    D, s = eje(gx, gz, r); w0 = r.uniform(.012, .035); c = smooth01((D - w0) / r.uniform(.12, .22)); G["salida"] = salida(D, s); G["rumbo"] = eje.a; return up * (.10 + .90 * c) * (.45 + .55 * smooth01(D / .5)) * c + .012 + .05 * s


def salida(D, s):
    """Único desagüe de la comarca: la boca del valle. Lo demás son divisorias que siguen fuera del mapa."""
    b = np.zeros(D.shape, bool); b[0] = b[-1] = b[:, 0] = b[:, -1] = True; m = b & (s < .5); d = np.where(m, D, 9); return b & m & (D < max(float(d.min()) + .02, .03))


def dos_valles(up, gx, gz, d_sea, r, dx, G):
    """Dos valles separados por una divisoria con puerto."""
    a, sa = eje(gx, gz, r, .08); b, sb = eje(gx, gz, r, .08, eje.a + r.uniform(.5, 1.1) * r.choice([-1, 1])); G["salida"] = salida(a, sa) | salida(b, sb); G["rumbo"] = eje.a; D = np.minimum(a, b + .02); c = smooth01((D - .02) / .17); return up * c + .012 + .05 * np.where(a < b, sa, sb)


def cerros(q):
    """Llano árido con cerros aislados de roca dura (q = fracción de la comarca que ocupan)."""
    def f(up, gx, gz, d_sea, r, dx, G):
        n = noise(up.shape, dx, 1500, r, 3., 260) + .35 * noise(up.shape, dx, 420, r, 2.4, 90); t = np.quantile(n, 1 - q); J = smooth01((n - t) / .34); return .012 + J * (.35 + .65 * np.minimum(up, 2.5))
    return f


def frente(up, gx, gz, d_sea, r, dx, G):
    """Una sierra a un lado y el llano al otro: el piedemonte."""
    a = r.uniform(0, 2 * np.pi); s = (gx - .5) * np.cos(a) + (gz - .5) * np.sin(a) + .055 * noise(up.shape, dx, 1700, r, 3., 300); return up * smooth01((s - r.uniform(-.02, .10)) / .16) + .014 + .03 * smooth01(s + .6)


# ---------------------------------------------------------------- mar
PLANTA = [("espinazo", 1.2), ("media luna", 1.), ("dos lóbulos", 1.), ("tres puntas", .8), ("maciza", .8)]


def _tramo(gx, gz, a, b, Ra, Rb):
    """Distancia hacia dentro de un cabo de grosor variable entre dos puntos (positiva dentro), en fracción del lado."""
    v = b - a; t = np.clip(((gx - a[0]) * v[0] + (gz - a[1]) * v[1]) / max(float(v @ v), 1e-9), 0, 1); return Ra + (Rb - Ra) * t - np.hypot(gx - a[0] - v[0] * t, gz - a[1] - v[1] * t)


def planta_isla(gx, gz, r, tierra):
    """Una isla con planta propia: la semilla elige el tipo, su tamaño, su giro, su sitio y sus golfos."""
    n = [k for k, _ in PLANTA]; w = np.array([q for _, q in PLANTA]); k = n[int(r.choice(len(n), p=w / w.sum()))]; a = r.uniform(0, 2 * np.pi); R = lambda g: np.array([np.cos(a + g), np.sin(a + g)]); f = np.sqrt(tierra / .4); c = np.array([.5, .5]) + r.uniform(-.13, .13, 2) * min(1., 1.15 / f ** 2); d = np.full(gx.shape, -9.); T = []
    if k == "espinazo":                                        # cordillera sumergida: larga, curvada y de grosor desigual
        m = int(r.integers(4, 7)); g = np.cumsum(r.normal(0, .42, m)); g -= g.mean(); P = np.cumsum(np.array([R(q) for q in g]) * (.80 * f / m), 0); P += c - P.mean(0); e = r.uniform(.08, .19, m) * f; T = [(P[i], P[i + 1], e[i], e[i + 1]) for i in range(m - 1)]
    elif k == "media luna":                                    # caldera o bahía grande abierta a un lado
        m = 9; q = np.linspace(-1, 1, m) * np.radians(r.uniform(95, 140)); ro = r.uniform(.22, .28) * f; P = c + np.array([R(x) for x in q]) * ro - R(0) * ro * .25; e = np.interp(np.abs(q), [0, np.abs(q).max()], [r.uniform(.13, .17), r.uniform(.06, .10)]) * f * r.uniform(.85, 1.15, m); T = [(P[i], P[i + 1], e[i], e[i + 1]) for i in range(m - 1)]
    elif k == "dos lóbulos":                                   # dos macizos unidos por un istmo
        l = r.uniform(.21, .27) * f; A, B = c + R(0) * l, c - R(r.uniform(-.5, .5)) * l; m = (A + B) / 2 + R(np.pi / 2) * r.uniform(-.07, .07); T = [(A, A + R(r.uniform(1, 2)) * .07, r.uniform(.15, .20) * f, .12 * f), (B, B + R(r.uniform(-2, -1)) * .09, r.uniform(.11, .17) * f, .09 * f), (A, m, .10 * f, .075), (m, B, .075, .10 * f)]
    elif k == "tres puntas":                                   # tres penínsulas desde un nudo
        q = np.array([0, 2.1, 4.2]) + r.uniform(-.38, .38, 3); T = [(c, c + R(x) * r.uniform(.24, .38) * f, r.uniform(.13, .17) * f, r.uniform(.05, .10) * f) for x in q]
    else:                                                      # maciza, con dos a cuatro golfos que la muerden
        T = [(c - R(0) * .08 * f, c + R(0) * .08 * f, .30 * f, r.uniform(.22, .30) * f)]
    for A, B, x, y in T: d = np.maximum(d, _tramo(gx, gz, A, B, x, y))
    for _ in range(int(r.integers(2, 5)) if k == "maciza" else int(r.integers(0, 2))):
        x = r.uniform(0, 2 * np.pi); A = c + R(x) * r.uniform(.30, .38) * f; d = np.minimum(d, -_tramo(gx, gz, A, c + R(x + r.uniform(-.3, .3)) * r.uniform(.16, .24) * f, r.uniform(.07, .12) * f, .03))
    planta_isla.tipo = k; return d


def costa_islas(n_islas, tierra=.3):
    """Isla mayor, donde cabe la red de carreteras, y otras menores alrededor. «tierra»: parte del mapa que ocupa la mayor."""
    def f(gx, gz, r, dx):
        ruido = .034 * noise(gx.shape, dx, 1100, r, 3., 200) + .015 * noise(gx.shape, dx, 380, r, 2.8, 90); d = planta_isla(gx, gz, r, tierra) + ruido; dentro = (gx >= 0) & (gx <= 1) & (gz >= 0) & (gz <= 1)
        borde = .5 - np.maximum(np.abs(gx - .5), np.abs(gz - .5)) - .03 + ruido * .9          # el mar la rodea entera
        for _ in range(4): d = np.minimum(d - np.quantile(np.minimum(d, borde)[dentro], 1 - tierra), 9.)
        d = np.minimum(d, borde); lb, nl = nd.label(d > 0); d = np.where((d > 0) & (lb != 1 + np.argmax(np.bincount(lb.ravel())[1:])), np.minimum(d, .004) - .008, d); P = []; lejos = nd.distance_transform_edt(d <= 0) * dx / (1. / (gx[0, 1] - gx[0, 0]) * dx)
        for _ in range(500):
            if len(P) >= n_islas: break
            o = r.uniform(.02, .98, 2); R = r.uniform(.035, .11); j, i = int(np.abs(gz[:, 0] - o[1]).argmin()), int(np.abs(gx[0] - o[0]).argmin())
            if lejos[j, i] < R + .035 or any(np.hypot(*(o - b)) < R + S_ + .03 for b, S_ in P): continue
            P.append((o, R)); g = r.uniform(0, np.pi); v = np.array([np.cos(g), np.sin(g)]) * R * r.uniform(.1, .7); d = np.maximum(d, _tramo(gx, gz, o - v, o + v, R * .75, R * r.uniform(.35, .75)) + ruido * .7)
        return d
    return f


def litoral(lado, gx, gz, r):
    """Distancia a una costa de tierra firme: a qué altura del mapa cae, cuánto se tuerce, si hace golfo o cabo y si dobla una esquina."""
    q = {"s": (gz, gx), "n": (1 - gz, gx), "o": (gx, gz), "e": (1 - gx, gz)}[lado]; g = np.radians(r.uniform(-24, 24)); t = q[1] - .5; k = r.uniform(-.75, .75); x0 = r.uniform(-.3, .3)
    d = (q[0] - r.uniform(.07, .25)) * np.cos(g) + t * np.sin(g) + k * ((t - x0) ** 2 - .09); esquina = r.random() < .34
    if esquina: o = (q[1] if r.random() < .5 else 1 - q[1]) - r.uniform(.05, .20) + r.uniform(-.25, .25) * (q[0] - .5); s = .12; h = np.clip(.5 + .5 * (o - d) / s, 0, 1); d = o * (1 - h) + d * h - s * h * (1 - h)
    m = (gx >= 0) & (gx <= 1) & (gz >= 0) & (gz <= 1); a = float((d[m] < 0).mean()); lo, hi = .08, .36; return d + (0 if lo <= a <= hi else np.quantile(d[m], np.clip(a, lo, hi)) * -1)


# ---------------------------------------------------------------- remates a 2 m
def malla(H): n = H.shape[0]; g = np.arange(n, dtype=np.float32) * CELL; return np.meshgrid(g, g)


def inclina(H, cfg, r, caida, a=None):
    X, Z = malla(H); a = r.uniform(0, 2 * np.pi) if a is None else a; s = ((X / cfg.size - .5) * np.cos(a) + (Z / cfg.size - .5) * np.sin(a)) + .5; return H + (s * caida).astype(np.float32)


def dunas(H, cfg, r, alto, parte):
    """Mar de dunas transversales al viento: barlovento tendido, sotavento a unos 32° y crestas que se bifurcan."""
    if parte <= 0: return H, None
    X, Z = malla(H); n = H.shape; a = r.uniform(0, 2 * np.pi); m = noise((n[0] // 8 + 1,) * 2, 16., 1300, r, 3., 260); m = nd.zoom(m, n[0] / m.shape[0], order=1)[:n[0], :n[1]]; m = np.pad(m, ((0, n[0] - m.shape[0]), (0, n[1] - m.shape[1])), mode="edge"); s = nd.gaussian_filter(np.hypot(*np.gradient(nd.gaussian_filter(H, 6), CELL)), 10); m = m - 14 * np.maximum(s - .05, 0); M = smooth01((m - np.quantile(m, 1 - parte)) / .5)
    w = [nd.zoom(noise((n[0] // 4 + 1,) * 2, 8., L, r, 2.8, k), n[0] / (n[0] // 4 + 1), order=1)[:n[0], :n[1]] for L, k in ((420, 70), (170, 30), (700, 120))]; w = [np.pad(q, ((0, n[0] - q.shape[0]), (0, n[1] - q.shape[1])), mode="edge") for q in w]; lam = r.uniform(74, 120); ph = (X * np.cos(a) + Z * np.sin(a)) / lam + .42 * w[0] + .10 * w[1]; f = ph - np.floor(ph); k = .72; d = np.where(f < k, smooth01(f / k * .9 + .02) , np.maximum(0, 1 - (f - k) / (1 - k)) ** 1.15)
    A = alto * np.clip(.62 + .38 * w[2], .12, 1.35); Q = nd.gaussian_filter((A * d * M).astype(np.float32), 1.6); return H + Q, M


def mesas(H, cfg, r, L=None, dureza=.75):
    """Estratos horizontales: cornisas de roca dura y taludes tendidos entre ellas."""
    L = L or r.uniform(42, 64); q = (H + 2.4 * _z(noise((H.shape[0] // 4 + 1,) * 2, 8., 620, r, 3., 80), H.shape)) / L; b = np.floor(q); f = q - b; g = np.where(f < .62, f * .30, np.where(f < .80, .186 + smooth01((f - .62) / .18) * .72, .906 + (f - .80) * .47)); return (H * (1 - dureza) + dureza * (b + g) * L).astype(np.float32)


def _z(a, sh): z = nd.zoom(a, sh[0] / a.shape[0], order=1)[:sh[0], :sh[1]]; return np.pad(z, ((0, sh[0] - z.shape[0]), (0, sh[1] - z.shape[1])), mode="edge")


def cubetas(H, cfg, r, frac=.12, hondo=5.):
    """Cubetas que dejó el hielo: cada una acabará en lago o en turbera."""
    n = _z(noise((H.shape[0] // 4 + 1,) * 2, 8., 520, r, 3., 110), H.shape); s = nd.gaussian_filter(np.hypot(*np.gradient(nd.gaussian_filter(H, 5), CELL)), 8); n = n - 5 * np.maximum(s - .07, 0); t = np.quantile(n, 1 - frac); m = smooth01((n - t + .25) / .7); base = nd.gaussian_filter(H, 24); return (H * (1 - .8 * m) + (base - hondo * smooth01((n - t) / .9)) * .8 * m).astype(np.float32)


def delta(cfg, r, N, ds=None):
    """Llanura de sedimentos a uno o dos metros sobre el mar: motas junto a los brazos y charcas detrás. Sin erosión que resolver."""
    n = (N // 4 + 1,) * 2; h = 1.75 + .42 * noise(n, 8., 1500, r, 3., 200) + .16 * noise(n, 8., 260, r, 2.4, 40); return _z(h, (N, N)).astype(np.float32)


def pitones(H, cfg, r, parte, alto):
    """Cerros de caliza que salen del llano inundado, de paredes casi verticales."""
    if parte <= 0: return H
    n = (H.shape[0] // 4 + 1,) * 2; q = noise(n, 8., 430, r, 2.8, 110) + 1.1 * noise(n, 8., 1900, r, 3., 700); t = np.quantile(q, 1 - parte); m = _z(smooth01((q - t) / .42), H.shape); v = _z(noise(n, 8., 120, r, 2.4, 26), H.shape); return (H + m * alto * np.clip(.8 + .3 * _z(noise(n, 8., 700, r, 3., 200), H.shape), .3, 1.4) + m * 3.2 * v).astype(np.float32)


def brazos(cfg, r):
    """Brazos del delta y canales: [(trazado, escala de anchura, canal)]. El río entra por tierra, se abre camino del mar y entre sus brazos corren caños.
    Ninguno va como una regla: el eje ondula y encima serpentea, según su ancho."""
    from .terrain import AGUA, serpentea
    llano = np.zeros((cfg.size // 2 + 1,) * 2, np.float32); vivo = lambda q, k: serpentea(q, np.full(len(q), 2 * AGUA[0] * (k if k < 1. else max(.6 * k, 1.))), llano, r)          # un brazo ancho se tuerce como uno algo menor: si no, queda recto entre curva y curva
    m = cfg.size; a = {"s": np.pi / 2, "n": -np.pi / 2, "o": 0., "e": np.pi}.get(cfg.sea_side, r.uniform(0, 2 * np.pi)) + np.pi; d = np.array([np.cos(a), np.sin(a)]) * -1.; d = {"s": np.array([0., -1.]), "n": np.array([0., 1.]), "o": np.array([-1., 0.]), "e": np.array([1., 0.])}.get(cfg.sea_side, d); n = np.array([-d[1], d[0]]); C = np.array([m / 2, m / 2]); T = []
    def linea(p, u, L, am, lam, k):
        s = np.arange(0, L, 12.); v = np.array([-u[1], u[0]]); f = r.uniform(0, 6.3); q = p + u * s[:, None] + v * (am * (np.sin(2 * np.pi * s / lam + f) - np.sin(f)) + .35 * am * np.sin(2 * np.pi * s / lam * 2.3 + k) - .35 * am * np.sin(k))[:, None]; return q
    p0 = C - d * m * .56 + n * r.uniform(-.28, .28) * m; k = r.uniform(2.3, 3.4); A = vivo(linea(p0, d, m * 1.2, r.uniform(90, 170), r.uniform(1300, 2100), 1.), k); T.append((A, k, False))
    L = (-1, 1) if r.random() < .7 else (int(r.choice([-1, 1])),); L = L if not str(cfg.brazos).isdigit() else [(-1) ** (i + L[0]) for i in range(int(cfg.brazos))]
    for i, side in enumerate(L):          # difluentes: nacen del brazo mayor en ángulo agudo
        j = int(len(A) * r.uniform(.22, .5)); u = d * np.cos(.62) + n * side * np.sin(.62) * r.uniform(.8, 1.2); u = u / np.linalg.norm(u); k = r.uniform(1.2, 1.9); B = vivo(linea(A[j], u, m * .95, r.uniform(60, 110), r.uniform(900, 1500), 2.), k); T.append((B, k, False))
    esp = r.uniform(330, 520); th = r.uniform(-.12, .12); un, ud = n * np.cos(th) + d * np.sin(th), d * np.cos(th) - n * np.sin(th)          # caños: una malla girada y torcida que no llega a repetirse
    for u, w, o0 in ((un, ud, -.45), (ud, un, -.45)):
        o = o0 * m + r.uniform(0, esp)
        while o < .5 * m:
            if r.random() < .8: a0, a1 = sorted(r.uniform(-.55, .55, 2)); a1 = max(a1, a0 + .35); k = r.uniform(.42, .74); T.append((vivo(linea(C + w * o + u * a0 * m, u, (a1 - a0) * m, r.uniform(45, 95), r.uniform(750, 1500), r.uniform(0, 6.)), k), k, True))
            o += esp * r.uniform(.75, 1.5)
    return T


# ---------------------------------------------------------------- catálogo de formas
def geologia(cfg):
    """Parámetros de la forma elegida, ya con la variación propia de la semilla (cfg.forma: nombre y ajustes)."""
    G = dict(BASE); f = cfg.forma or {}; k = f.get("tipo", "colinas"); G.update({
        "colinas": {}, "valle": {"levanta": valle, "tal": (36., 6., 26., 49.), "aluvial": ((1.6e5, 9.), (1.6e6, 34.)), "caudal": (1.7, 3.6), "energía": (.9, .9, 1.), "fuerza": .35, "contraste": .95},
        "dos valles": {"levanta": dos_valles, "tal": (35., 6., 25., 48.), "aluvial": ((1.6e5, 9.), (1.2e6, 26.)), "caudal": (1.3, 2.8), "fuerza": .35, "contraste": .95},
        "cerros": {"levanta": cerros(f.get("cerros", .16)), "K": .55, "tal": (37., 6., 28., 50.), "aluvial": ((1.5e5, 7.), (1.2e6, 14.)), "fuerza": 0., "detalle": .8},
        "piedemonte": {"levanta": frente, "tal": (36., 6., 27., 49.), "aluvial": ((1.5e5, 8.), (1.2e6, 18.)), "fuerza": .15, "detalle": .8},
        "mesas": {"contraste": .85, "tal": (35., 6., 26., 48.), "aluvial": ((1.4e5, 7.), (1e6, 20.)), "fuerza": .3}, "delta": {"directo": delta, "trazas": brazos, "umbral": 2.2e6, "detalle": .15, "playa": 60., "caudal": (1.7, 3.2)},
        "fiordo": {"levanta": valle, "agua": .34, "reposo": (37., 5.5, 27., 70.), "tal": (37., 6., 27., 50.), "aluvial": ((3e5, 34.), (1.8e6, 80.)), "fuerza": .3, "contraste": 1.}, "suave": {"contraste": .8, "K": .8, "tal": (24., 5., 16., 33.), "energía": (.75, .8, 1.), "fuerza": .6},
        "llanura": {"lam": 3000., "contraste": .8, "tal": (24., 5., 15., 32.), "energía": (.6, .75, 1.), "fuerza": .7, "aluvial": ((1.2e5, 7.), (9e5, 16.)), "caudal": (1.6, 3.4)}}[k])
    G.update({a: b for a, b in f.items() if a in G}); G["mar"] = costa_islas(f["islas"], f.get("tierra", .3)) if f.get("islas") else None; G["f"] = f; G["playa"] *= float(cfg.playas)
    if str(cfg.valles).isdigit() and cfg.valles != "0": G["nivel"] = 0.          # los valles que se piden son de tierra: el mar llega a su boca, no los anega
    if str(cfg.montanas).isdigit(): G.update(energía=(.95, .95, 1.), fuerza=min(G["fuerza"], .25))          # las montañas contadas mandan ellas: el ajuste de la energía no las funde en un mismo macizo
    return G


def remata(H, cfg, r, G, W_=None):
    """Lo que ocurre después de la erosión: buzamiento, estratos, dunas, cubetas de hielo, pitones de caliza."""
    f = G["f"]; D = None
    if f.get("caída"): H = inclina(H, cfg, r, f["caída"])
    elif "rumbo" in G and not cfg.sea_side: H = inclina(H, cfg, r, r.uniform(34, 62), G["rumbo"])          # el fondo del valle cae hacia su boca
    if not cfg.sea_side and not G["mar"] and not G["nivel"]: H = H + r.uniform(12, 30)          # tierra adentro nada queda a ras de mar
    if f.get("estratos"): H = mesas(H, cfg, r, f["estratos"], f.get("dureza", .75))
    if f.get("dunas"): H, D = dunas(H, cfg, r, f.get("duna_alta", 5.), f["dunas"])
    if f.get("cubetas"): H = cubetas(H, cfg, r, f["cubetas"], f.get("hondo", 5.))
    if f.get("pitones"): H = pitones(H, cfg, r, f["pitones"], f.get("pitón", 55.))
    return H, D
