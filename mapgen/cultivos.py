"""El campo que da carácter a un país: bancales con muro de piedra seca, olivares, viñedos, palmerales, plataneras, arrozales inundados…

Los cultivos extensos ocupan parcelas de verdad: siguen la linde o la curva de nivel, tienen marco propio, calvas, reposiciones y márgenes sin labrar."""
import cv2
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from skimage.measure import find_contours

from .core import CELL, bil, has, near, noise, rng, slope_deg, smooth01
from .lots import follow
from .solid import foot, quad

H_ = lambda s: [n for n in s.split() if has(n)]
# suelo, marco (entre filas, entre pies), piezas con su escala, irregularidad, calvas, apoyo cada tantos pies
LISTA = {"cereal": ("Crop_Field_01",), "labrado": ("Crop_Field_02",), "alfalfa": ("Crop_Verde",), "arroz": ("Crop_Arroz",), "rastrojo": ("Crop_Rastrojo",),
         "olivar": ("Dirt_Rossa", (6.6, 6.2), "t_salix_fragilis_2s", (.40, .60), .45, .07, None), "almendros": ("Dirt_Rossa", (5.8, 5.4), "t_prunus_domestica_2s", (.62, .92), .35, .08, None), "viñedo": ("Dirt_Rossa", (2.5, 1.5), "b_rubus_idaeus_1s b_rubus_idaeus_0s b_rubus_idaeus_1s", (.72, .98), .07, .05, "PoleFence_01_Pole"),
         "frutales": ("Grass_02", (5.2, 4.8), "t_malus_domestica_2s t_prunus_domestica_2s", (.7, 1.), .3, .08, None), "palmeral": ("Crop_Verde", (7.6, 7.2), "palm1 palm2 palm3 palm10", (.72, 1.08), .9, .10, None), "platanal": ("Dirt_Barro", (3.3, 2.9), "BananaTree01 BananaTree02", (.42, .66), .3, .07, None), "cocotal": ("Grass_Pasto", (7.8, 7.4), "PalmCoconut01 PalmCoconut03 PalmCoconut05", (.8, 1.12), .5, .08, None), "adormidera": ("Dirt_Parda", (2.2, 2.6), "papaver", (.8, 1.1), .12, .05, None)}
EXTENSO = {"cereal": .55, "labrado": .45}          # reparto de las parcelas de labor; cada entorno trae el suyo
BANCAL = {"olivar": 1.}                            # qué se planta en los bancales
ha = lambda m: float(m.sum()) * CELL ** 2 / 1e4


def tipo(r, W, c, s):
    """Cultivo de una parcela según dónde está: el regadío junto al agua, el secano arriba."""
    d = float(near(W.river_d, c)[0]); k = list(EXTENSO); w = np.array([EXTENSO[a] * ({"alfalfa": 2.2 * np.exp(-d / 160) + .25, "palmeral": 2.6 * np.exp(-d / 110) + .1, "arroz": np.exp(-max(s - 1.6, 0) / 1.4) + .04, "viñedo": 1. + .08 * s, "olivar": .8 + .1 * s, "adormidera": 1.}.get(a, 1.)) for a in k]); w = np.where([len(LISTA[a]) < 3 or bool(H_(LISTA[a][2])) for a in k], w, 0)
    return str(r.choice(k, p=w / w.sum()))


def plantar(W, P, M, t, tp, r, prof=None):
    """Puebla el recorte M (función punto → dentro) con el marco del cultivo; t es la dirección de las filas."""
    e = LISTA[tp]; S = W.site
    if len(e) < 3: return 0
    fila, pie = e[1]; nm = H_(e[2]); c = P.mean(0); n = np.array([-t[1], t[0]]); q = P - c; U, V = np.abs(q @ t).max() + pie, np.abs(q @ n).max() + fila; f = fila * r.uniform(.94, 1.1); p_ = pie * r.uniform(.94, 1.1); v = np.arange(-V, V, f); u = np.arange(-U, U, p_); g = np.stack(np.meshgrid(u, v), -1); X = (c + g[..., :1] * t + g[..., 1:] * n).reshape(-1, 2); fi = np.repeat(np.arange(len(v)), len(u)); co = np.tile(np.arange(len(u)), len(v)); return _pies(W, X, fi, co, M, tp, t, r)


def _pies(W, X, fi, co, M, tp, t, r):
    e = LISTA[tp]; S = W.site; nm = H_(e[2]); ok = M(X); X, fi, co = X[ok], fi[ok], co[ok]
    if not len(X) or not nm: return 0
    arbol = nm[0].startswith(("t_", "palm", "Palm", "Banana")); fija = [str(r.choice(nm))] if r.random() < .55 else nm; falta = r.random(len(X)) < e[5]; J = X + r.normal(0, e[4], X.shape) * (1 if arbol else .5); sc = r.uniform(*e[3], len(X)); joven = r.random(len(X)) < .06; sc = np.where(joven, sc * .62, sc); n = 0; y0 = float(np.degrees(np.arctan2(-t[1], t[0])))
    for p, s, x, a, b in zip(J, sc, falta, fi, co):
        if x: continue
        i = S.spot("Árboles" if arbol else "Cultivos", str(r.choice(fija)), *p, r.uniform(0, 360) if arbol or tp != "viñedo" else y0 + 180 * (int(a) % 2) + r.normal(0, 9), float(s), road=1., slope=40.); n += i is not None
        if e[6] and b % 5 == 0 and has(e[6]): S.spot("Cultivos", e[6], *(p + t * .7), y0, road=1., slope=40., tilt=False)
    return n


# ---------------------------------------------------------------- bancales
def bancales(W):
    """Talla las laderas próximas a los pueblos en escalones que siguen la curva de nivel y las sostiene con muro."""
    S = W.site; W.banc = np.zeros(W.H.shape, np.int16); W.btipo = []; k = W.ent["cultivos"].get("terrazas", 0)
    if not k or not W.nuclei: return
    r = rng(W.cfg, "bancales"); H = W.H; h = nd.gaussian_filter(H, 3.); s = nd.gaussian_filter(slope_deg(h), 2.); occ = nd.distance_transform_edt(S.occ == 0) * CELL; n4 = (W.n // 2 + 1,) * 2; up = lambda a: cv2.resize(a, (W.n, W.n))
    P = np.array([N["p"] for N in W.nuclei]); R = np.array([N["r"] for N in W.nuclei]); X = np.arange(W.n) * CELL; d = np.min([np.hypot(X[None] - p[0], X[:, None] - p[1]) - q for p, q in zip(P, R)], 0); cr = np.ones(H.shape, bool)
    for l, *_ in getattr(W, "crags", []): ij = np.rint(l / CELL).astype(int).clip(0, W.n - 1); cr[ij[:, 1], ij[:, 0]] = False
    cr = nd.distance_transform_edt(cr) * CELL; edge = np.minimum.reduce([np.tile(X, (W.n, 1)), np.tile(X[:, None], (1, W.n)), W.cfg.size - np.tile(X, (W.n, 1)), W.cfg.size - np.tile(X[:, None], (1, W.n))])
    f = (s > 8.) & (s < 25) & (occ > 6) & (S.edge > 5.5) & (W.river_d > 20) & (H > 4) & (cr > 26) & (edge > 30); f = nd.binary_opening(f, iterations=3); nz = up(noise(n4, 4., 260, r, 2.6, 30)); w = np.where(f, np.exp(-np.maximum(d, 0) / 260) * np.exp(.55 * nz) * np.exp(-((s - 15) / 9) ** 2), 0)
    goal = k * (4.5 + 3.2 * len(W.nuclei)) * 1e4 / CELL ** 2; v = np.sort(w[w > 0])[::-1]
    if not len(v): return
    M = w > v[min(int(goal), len(v) - 1)]; M = nd.binary_opening(nd.binary_closing(M, iterations=4) & f, iterations=4); lb, m = nd.label(M); a = np.bincount(lb.ravel()); q_ = r.uniform(1.25, 1.75); total = 0; muros = 0; borde = nd.distance_transform_edt(M) * CELL
    for i, sl in enumerate(nd.find_objects(lb)):
        if a[i + 1] * CELL ** 2 < 2600: continue
        w_ = tuple(slice(max(0, q.start - 3), min(W.n, q.stop + 3)) for q in sl); m_ = lb[w_] == i + 1; q = q_ * r.uniform(.9, 1.15); hh = h[w_]; b = borde[w_] * m_; g = float(np.median(np.tan(np.radians(s[w_][m_])))); q = float(np.clip(q, 7.4 * g, 2.9)); anc = np.clip(2.6 * g / q, .16, .5); u = hh / q + .5 * r.random(); e = np.floor(u); x = u - e; rise = np.where(x > 1 - anc, (x - 1 + anc) / anc, 0); T = q * (e + .06 * x + .94 * rise) + (hh - q * u); fd = smooth01((b - 1.) / 7.); H[w_] = np.where(m_, H[w_] * (1 - fd) + T * fd, H[w_]); cv = lambda lv: [np.c_[c[:, 1] + w_[1].start, c[:, 0] + w_[0].start] * CELL for c in find_contours(u, lv)]; o = np.array([w_[1].start, w_[0].start])
        # cada franja de ladera es de un dueño distinto: lindes verticales cada 45–110 m
        zz, xx = np.nonzero(m_); A = np.c_[xx, zz] * CELL; c0 = A.mean(0); ax = np.linalg.svd(A - c0, full_matrices=False)[2][0] if len(A) < 40000 else np.array([1., 0.]); t_ = (A - c0) @ ax; cut = [t_.min()]
        while cut[-1] < t_.max(): cut.append(cut[-1] + r.uniform(45, 110))
        own = np.digitize(t_, cut); W.banc[zz + o[1], xx + o[0]] = own + len(W.btipo); dueño = [pick_banc(r, W, A[own == j + 1].mean(0) + o * CELL if (own == j + 1).any() else c0 + o * CELL) for j in range(len(cut) + 1)]; W.btipo += dueño; total += int(m_.sum()); inner = lambda p, lim: (near(borde, p) > lim) & (near(lb, p) == i + 1); gz, gx = np.gradient(hh, CELL)
        for lv in np.arange(np.floor(u[m_].min()), np.ceil(u[m_].max()) + 1):
            for c in cv(lv + 1 - anc * .5):                    # el muro va a media contrahuella
                ok = inner(c, 7.5) & (r.random() < .97); lc, nc = nd.label(ok)
                for j in range(1, nc + 1):
                    p = c[lc == j]
                    if len(p) < 7: continue
                    p = np.c_[nd.gaussian_filter1d(p[:, 0], 2.), nd.gaussian_filter1d(p[:, 1], 2.)]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; at = 0.
                    while at < L[-1] - 8:                      # a tramos: con portillos de paso y paños vencidos que hoy son un ribazo
                        ln = min(r.uniform(30, 110), L[-1] - at); ln = L[-1] - at if L[-1] - at - ln < 16 else ln; z = (L >= at) & (L <= at + ln)          # nunca un muñón suelto
                        if z.sum() > 5 and ln > 15 and r.random() < W.ent["cultivos"].get("muro", .86): W.muros.append((p[z], float(lv + 1), q, u, w_)) if hasattr(W, "muros") else setattr(W, "muros", [(p[z], float(lv + 1), q, u, w_)])
                        at += ln + r.uniform(1.6, 3.6)
    S.slope = nd.gaussian_filter(slope_deg(H), 3); W.occ |= W.banc > 0; cv2.dilate((W.banc > 0).astype(np.uint8), np.ones((3, 3), np.uint8)); S.occ[W.banc > 0] = 1
    gz, gx = np.gradient(h, CELL); from .relieve import CORTO, PIEDRA, pared
    for p, lv, q, u, w_ in getattr(W, "muros", []):
        g = np.c_[near(gx, p), near(gz, p)]; g = g / np.maximum(np.linalg.norm(g, axis=1), 1e-6)[:, None]; hi = nd.gaussian_filter1d(bil(H, p + g * 2.6), 3.); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; dn = lambda m_, p=p, g=g: -g[np.argmin(((p - m_) ** 2).sum(1))]
        if bil(S.edge, p).min() < 2: continue
        lo = np.min([bil(H, p - g * m) for m in (.6, 1.6)], 0); pz = pared(W, p.mean(0), float(np.percentile(hi - lo, 92)), True) or CORTO or PIEDRA          # piedra seca hasta donde alcanza; el muro grueso, solo para lo alto
        I = W.items["Contención"] if "Contención" in W.items else W.items.setdefault("Contención", []); n0, g0 = len(I), S.sol.n; at = follow(S, p, pz, "Contención", top=lambda x, L=L, hi=hi: float(np.interp(x, L, hi)) + .07 - .75 * float(1 - smooth01(min(x, L[-1] - x) / 7.)), up=dn, road=.6, dry=.6, tiende=.12)          # corona a ras del bancal y muere en el ribazo
        gr = np.cumsum(np.r_[0, np.diff(at) > 9.5]) if len(at) else np.zeros(0, int); corto = np.bincount(gr)[gr] < 4 if len(at) else gr > 0          # un paño de menos de cuatro piezas, cortado por una vía o una casa, no es un bancal
        for k in np.nonzero(corto)[0][::-1]: del I[n0 + k]; S.sol.drop(g0 + int(k))
        muros += int((~corto).sum())
    from .relieve import tiende_taludes
    tiende_taludes(S, 5., nd.binary_dilation(W.banc > 0, iterations=3), 3.4)          # donde el muro se cayó o no se hizo, el escalón es hoy un ribazo
    S.slope = nd.gaussian_filter(slope_deg(H), 3)
    # plantación por la mitad de cada huella
    n = 0
    for i, sl in enumerate(nd.find_objects(lb)):
        if a[i + 1] * CELL ** 2 < 2600: continue
        for own in np.unique(W.banc[sl][lb[sl] == i + 1]):
            tp = W.btipo[own - 1] if 0 < own <= len(W.btipo) else None
            if tp is None or len(LISTA[tp]) < 3: continue
            zz, xx = np.nonzero((W.banc[sl] == own) & (lb[sl] == i + 1)); A = np.c_[xx + sl[1].start, zz + sl[0].start] * CELL; g = np.array([near(gx, A).mean(), near(gz, A).mean()]); t = np.array([-g[1], g[0]]) / max(np.linalg.norm(g), 1e-6); n += plantar(W, A, lambda x, o_=own: (near(W.banc, x) == o_) & (near(borde, x) > 2.5) & (near(slope_f(W), x) < 21), t, tp, r)
    W.log["bancales"] = {"ha": round(total * CELL ** 2 / 1e4, 1), "muros": muros, "pies": n, "cultivos": {k: W.btipo.count(k) for k in sorted(set(W.btipo))}}


def slope_f(W):
    if getattr(W, "_sf", None) is None: W._sf = slope_deg(W.H)
    return W._sf


def pick_banc(r, W, c):
    k = [a for a in BANCAL if len(LISTA[a]) < 3 or H_(LISTA[a][2])]; w = np.array([BANCAL[a] for a in k], float); return str(r.choice(k, p=w / w.sum()))


# ---------------------------------------------------------------- parcelas
def parcelas(W):
    """Planta las parcelas de labor que llevan marco y deja libres las cabeceras por donde giran la yunta o el tractor."""
    r = rng(W.cfg, "plantíos"); n = 0; b = nd.distance_transform_edt(W.fields > 0) * CELL; g = {}
    for (k, v), s in ((q, None) for q in W.finfo.items()):
        if v["use"] != "cultivo": continue
        g[v["tipo"]] = round(g.get(v["tipo"], 0) + v["ha"], 1)
        if len(LISTA[v["tipo"]]) < 3: continue
        ob = getattr(W, "_ob", None)
        if ob is None: ob = W._ob = nd.find_objects(W.fields)
        sl = ob[k - 1]
        if sl is None: continue
        zz, xx = np.nonzero(W.fields[sl] == k); A = np.c_[xx + sl[1].start, zz + sl[0].start] * CELL; (cx, cz), (w, h), t = cv2.minAreaRect(A.astype(np.float32)); t = np.radians(t if w >= h else t + 90); E = nd.distance_transform_edt(np.pad(W.fields[sl] == k, 1))[1:-1, 1:-1] * CELL; o = np.array([sl[1].start, sl[0].start]) * CELL; n += plantar(W, A, lambda x, E=E, o=o, k=k: (near(W.fields, x) == k) & (near(E, x - o) > 2.2), np.array([np.cos(t), np.sin(t)]), v["tipo"], r)
    W._ob = None; W.log["plantíos"] = {"pies": n, "ha": g}


def arrozales(W):
    """Tablas inundadas entre motas de tierra. Una parcela casi llana comparte lámina; si cae, cada tabla tiene la suya.
    En cuesta, las tablas son bandas que siguen la curva de nivel, como en cualquier ladera de arroz: así ninguna baja a la siguiente con una pared de tierra."""
    q = [(k, v) for k, v in W.finfo.items() if v["use"] == "cultivo" and v.get("tipo") == "arroz"]; W.mota = np.zeros(W.H.shape, np.float32)
    if not q: return
    r = rng(W.cfg, "arrozales"); H = W.H; ob = nd.find_objects(W.fields); fl = 0; Wt = []
    for k, v in q:
        sl = ob[k - 1]; m = W.fields[sl] == k; zz, xx = np.nonzero(m); A = np.c_[xx + sl[1].start, zz + sl[0].start] * CELL; (cx, cz), (w, h), t = cv2.minAreaRect(A.astype(np.float32)); t = np.radians(t if w >= h else t + 90); d = np.array([np.cos(t), np.sin(t)]); n = np.array([-d[1], d[0]]); a, b = (A - [cx, cz]) @ d, (A - [cx, cz]) @ n; la, lb_ = r.uniform(24, 44), r.uniform(15, 27); b = b + 1.2 * np.sin(a / r.uniform(14, 26) + r.uniform(0, 6)); ib = np.floor(b / lb_ + r.random()); a = a + (ib % 2) * la * r.uniform(.2, .8); ia = np.floor(a / la + r.random()); hs = nd.gaussian_filter(H[sl], 2.5, mode="nearest"); hm = hs[zz, xx]; paso = None
        if np.ptp(np.percentile(hm, (4, 96))) > 1.6:
            paso = float(np.clip(11. * np.median(np.hypot(*np.gradient(hs, CELL))[zz, xx]), .5, .95)); f0 = r.random(); ib = np.floor(hm / paso + f0); ia = np.floor(a / (1.7 * la) + .37 * (ib % 3)); base = ib.min()
        C = np.zeros(m.shape, np.int32); C[zz, xx] = ((ia - ia.min()) * 400 + ib - ib.min() + 1).astype(int); e = np.zeros(m.shape, bool); D = np.pad(C, 1); e |= (D[1:-1, 1:-1] != D[2:, 1:-1]) | (D[1:-1, 1:-1] != D[1:-1, 2:]); e |= (D[1:-1, 1:-1] != D[:-2, 1:-1]) & (D[:-2, 1:-1] == 0) | (D[1:-1, 1:-1] != D[1:-1, :-2]) & (D[1:-1, :-2] == 0); e &= m
        ids = np.unique(C[C > 0]); z = nd.median(H[sl], C, ids); llano = np.ptp(z) < .55; fase = str(r.choice(["inundado", "verde", "rastrojo"], p=[.62, .26, .12])); v["fase"] = fase
        if llano: z = np.full(len(ids), float(np.percentile(z, 35)))
        elif paso: z = ((ids - 1) % 400 + base + .5 - f0) * paso
        else: z = np.round(z / .3) * .3
        L = np.zeros(int(ids.max()) + 1, np.float32); L[ids] = z; B = L[C]; H[sl] = np.where(m, np.where(e, B + (.34 if paso else .42), B), H[sl]); W.mota[sl] = np.maximum(W.mota[sl], e * 1.)
        if fase == "inundado":
            if llano: Wt.append({"y": float(z[0]) + .13, "m": m & (B > 0), "o": (sl[1].start, sl[0].start), "clase": "arrozal"}); fl += 1
            else:
                for i, y in zip(ids, z):
                    m1 = (C == i)
                    if m1.sum() > (26 if paso else 50): Wt.append({"y": float(y) + .13, "m": m1, "o": (sl[1].start, sl[0].start), "clase": "arrozal"}); fl += 1
    W.lakes += Wt; W.log["arrozales"] = {"ha": round(sum(v["ha"] for _, v in q), 1), "láminas": fl}


# ---------------------------------------------------------------- nieve
def nieve(W):
    """Dónde aguanta la nieve: en lo alto, en la umbría, en los huecos y al abrigo del viento; nunca en los cantiles. Se despeja en las vías y junto a las casas."""
    c = W.ent["cultivos"]; W.nieve = np.zeros(W.H.shape, np.float32); W.nieva = False; alto, parte = c.get("nieve"), c.get("nieve_%"); pide = None if str(W.cfg.nieve) == "auto" or not (alto or parte) else min(max(float({"ninguna": 0, "poca": 15, "media": 40, "mucha": 70}.get(W.cfg.nieve, W.cfg.nieve)), 0.), 90.) / 100
    if pide == 0.: return
    if not alto and not parte: return
    r = rng(W.cfg, "nieve"); H = W.H; n4 = (W.n // 2 + 1,) * 2; up = lambda a: cv2.resize(a, (W.n, W.n)); h = nd.gaussian_filter(H, 4.); gz, gx = np.gradient(h, CELL); g = np.hypot(gx, gz); umb = np.clip(gz / .25, -1.2, 1.2) if W.ent["clave"] != "sur" else -np.clip(gz / .25, -1.2, 1.2)          # z es el norte: la ladera que sube hacia el sur mira al norte
    hueco = np.clip((nd.gaussian_filter(H, 14.) - nd.gaussian_filter(H, 1.5)) / 1.6, -1.4, 1.4); mid = up(noise(n4, 4., 210, r, 2.2, 12)); fino = up(noise(n4, 4., 34, r, 1.8, 5)); s = np.degrees(np.arctan(g)); rel = max(float(np.percentile(H, 99)), 20.)
    p = -umb * (.5 + .5 * smooth01((s - 3) / 10)) * .55 + .75 * hueco + .5 * mid + .38 * fino - 2.4 * smooth01((s - 33) / 9)
    if pide:
        if parte: parte = pide
        else: alto = float(np.quantile((H + 34 * p)[H > .8], 1 - pide))
    if parte: p = p + 1.5 * H / rel; land = H > .8; u = float(np.quantile(p[land], 1 - parte)); f = smooth01((p - u) / .34 + .5) * land
    else: f = smooth01((H - alto + 34 * p) / 26.)
    W.nieve = nd.gaussian_filter(f.astype(np.float32), .7); W.nieva = bool(W.nieve.any()); W.log["nieve_%"] = round(float((W.nieve[H > .5] > .5).mean()) * 100, 1)


def manto(W):
    """Bajo la nieve no asoma la hierba: solo alguna mata alta."""
    if not getattr(W, "nieve", None) is None and W.nieve.any():
        r = rng(W.cfg, "manto")
        for k, p in (("Plantas", .93), ("Cultivos", .5)):
            Q = W.items.get(k, [])
            if Q: v = near(W.nieve, np.array([(q[1], q[2]) for q in Q])); u = r.random(len(Q)); W.items[k][:] = [q for q, a, b in zip(Q, v, u) if not (a > .5 and b < p)]
