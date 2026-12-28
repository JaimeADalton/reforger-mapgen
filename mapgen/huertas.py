"""El campo trabajado: huertas en mosaico junto a los pueblos, corrales y frutales en los huecos entre casas y cercados a pie de camino.

Todo sale de una misma pieza, el mosaico: bandas de parcelas que comparten lindes. Cada linde se levanta una sola vez y cada
parcela tiene un uso, una entrada y un acceso."""
import cv2
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from . import cultivos
from .core import CELL, bil, has, near, rng, tangents
from .lots import chain, inside
from .site import bear
from .solid import foot, quad, rot

TERRENO = {"col": "Dirt_01", "patata": "Dirt_01", "tomate": "Dirt_01", "pimiento": "Dirt_01", "calabaza": "Dirt_01", "trigo": "Crop_Field_01", "rastrojo": "Crop_Field_01", "barbecho": "Crop_Field_02", "frambuesa": "Dirt_03"}
HUERTA = {"col": 2.4, "patata": 3., "tomate": 1.7, "pimiento": 1.1, "calabaza": 1.8, "trigo": 2.2, "rastrojo": 1.4, "barbecho": 1.8, "frambuesa": 1.2, "frutal": 2.6, "prado": 2., "colmenar": .5, "baldío": .9}
REGADÍO = ()             # cultivos que en un país seco solo se dan cerca del agua
HUECO = {"frutal": 3., "prado": 2., "patata": 1.2, "col": 1., "calabaza": .8, "corral": 2., "tendedero": 1.3, "leñera": 1.6, "baldío": 1.6, "merendero": 1., "frambuesa": .8, "acopio": 1.1}
CERCADO = {"pasto": 3.4, "frutal": 2.6, "barbecho": 1.6, "trigo": 1.6, "rastrojo": 1.3, "patata": .7, "calabaza": .5, "rodal": 1.6, "baldío": 1.5, "heno": 1.6, "colmenar": .5}
VIVO = [n for n in ("b_corylus_avellana_1", "b_corylus_avellana_1l", "b_rosa_canina_1s", "b_sambucus_nigra_1", "b_juniperus_communis_1s") if has(n)]
SOLO = [n for n in ("t_betula_pendula_3s", "t_carpinus_betulus_3s", "t_salix_fragilis_3s", "t_tilia_cordata_3s", "t_carpinus_betulus_2s", "t_sorbus_aucuparia_2s") if has(n)]
ALTA = [n for n in ("c_arrhenatherum_elatius_01", "c_achillea_millefolium_01") if has(n)]; MALA = [n for n in ("p_urtica_dioica_0s", "p_arctium_lappa_0s", "p_artemisia_vulgaris_0s", "p_carduus_acanthoides_0s", "b_rubus_idaeus_1s", "b_rosa_canina_1s", "b_rubus_idaeus_0s") if has(n)]


def pick(r, w): k = list(w); p = np.array([w[a] for a in k], float); return str(r.choice(k, p=p / p.sum()))


def free_map(W, slope):
    S = W.site; k = (S.occ == 0) & (S.edge > 1.7) & (W.river_d > 9) & (S.slope < slope) & (W.H > W.alto(2.2)); m = np.ones(k.shape, np.uint8)
    from . import militar
    m[militar.huellas(W, 6., True)] = 0
    for q in W.pois:
        if "F" in q: continue
        cv2.circle(m, tuple(int(v) for v in np.rint((q["p"] + q["dir"] * 17) / CELL)), int({"granja": 50, "cantera": 48, "puesto militar": 40, "aserradero": 32}.get(q["kind"], 13) / CELL), 0, -1)
    m[:8] = m[-8:] = 0; m[:, :8] = m[:, -8:] = 0; return k & (m > 0)


def sheet(P, step=1.9):
    """Puntos que cubren un cuadrilátero, bordes incluidos."""
    n = max(3, int(max(np.linalg.norm(P[1] - P[0]), np.linalg.norm(P[2] - P[3])) / step) + 1); m = max(3, int(max(np.linalg.norm(P[3] - P[0]), np.linalg.norm(P[2] - P[1])) / step) + 1); u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m)); u, v = u.ravel()[:, None], v.ravel()[:, None]; return (P[0] * (1 - u) + P[1] * u) * (1 - v) + (P[3] * (1 - u) + P[2] * u) * v


def mosaic(W, F, c, t, hu, hv, wu, wv, style, uses, r, path=.35, keep=2, edge=(0., 0.), tag="huerta", rich=1.):
    """c centro, t dirección de las bandas; F, terreno libre. Devuelve las parcelas levantadas."""
    S = W.site; t = t / np.linalg.norm(t); n = np.array([-t[1], t[0]]); L = []; B = []; v = -hv
    line = lambda v: L.append((v, float(np.clip(r.normal(0, .028), -.06, .06)))) or len(L) - 1
    lo = line(v)
    while v < hv - wv[0] * .6:
        w = float(min(r.uniform(*wv), hv - v)); v += w; hi = line(v); B.append((lo, hi)); lo = hi
        if r.random() < path and v < hv - wv[0]: v += 2.7; L.append((v, L[hi][1])); lo = len(L) - 1          # servidumbre de paso
    pt = lambda i, u: c + t * u + n * (L[i][0] + L[i][1] * u); G = {}
    for b, (i, j) in enumerate(B):
        u = -hu + r.uniform(0, wu[0] * .4); k = 0; e = r.normal(0, .8)
        while u < hu - wu[0] * .5:
            w = r.uniform(*wu); e2 = r.normal(0, .8); P = np.array([pt(i, u + e), pt(i, u + w + e2), pt(j, u + w - e2), pt(j, u - e)])
            q = sheet(P)
            if near(F, q).all(): G[b, k] = (P, u + e, u + w + e2, u - e, u + w - e2)
            u += w; e = e2; k += 1
    if not G: return []
    key = list(G); ix = {q: a for a, q in enumerate(key)}; par = list(range(len(key)))          # solo grupos conectados
    def root(a):
        while par[a] != a: a = par[a]
        return a
    for (b, k) in key:
        if (b, k + 1) in ix: par[root(ix[b, k + 1])] = root(ix[b, k])
        for (b2, k2) in key:
            if b2 == b + 1 and G[b2, k2][1] < G[b, k][4] - 3 and G[b2, k2][2] > G[b, k][3] + 3: par[root(ix[b2, k2])] = root(ix[b, k])
    sz = {}
    for a in range(len(key)): sz[root(a)] = sz.get(root(a), 0) + 1
    G = {q: G[q] for a, q in enumerate(key) if sz[root(a)] >= keep}
    if not G: return []
    # entradas: por la banda libre; si no la hay, por la parcela de al lado
    side = {i: [] for i in range(len(L))}; gate = {i: [] for i in range(len(L))}; cross = {}
    for (b, k), (P, a0, a1, b0, b1) in G.items(): i, j = B[b]; side[i].append((a0, a1, 1, b, k)); side[j].append((b0, b1, -1, b, k))
    for (b, k), (P, a0, a1, b0, b1) in G.items():
        o = []
        for i, x0, x1 in ((B[b][0], a0, a1), (B[b][1], b0, b1)):
            opp = [q for q in side[i] if (q[3], q[4]) != (b, k) and q[1] > x0 + 2 and q[0] < x1 - 2 and q[3] != b]
            if not opp: o.append((i, x0, x1))
        w = 2.7 if tag != "huerta" or r.random() < .25 else 1.5
        if o: i, x0, x1 = o[int(r.integers(len(o)))]; g = r.uniform(x0 + w / 2 + 1, x1 - w / 2 - 1) if x1 - x0 > w + 3 else (x0 + x1) / 2; gate[i].append((g, w)); a = pt(i, g); m = P.mean(0); d = (m - a) / np.linalg.norm(m - a); W.wear.append((a - d * 1.6, a + d * 3.4, 1.5)); G[b, k] = (*G[b, k], a, d)
        else: cross[b, k] = r.uniform(.3, .7); G[b, k] = (*G[b, k], P.mean(0), n)
    live = style == "seto vivo"
    def wall(a, b, g=()):
        """Un paño de linde. Los setos vivos se plantan; lo demás se levanta con piezas."""
        ln = np.linalg.norm(b - a)
        if ln < 2.4: return
        if live:
            s = r.uniform(.3, 1.2)
            while s < ln:
                if not any(abs(s - x) < w / 2 + .5 for x, w in g): S.spot("Arbustos", str(r.choice(VIVO, p=None)), *(a + (b - a) * s / ln + r.normal(0, .22, 2)), r.uniform(0, 360), r.uniform(.6, 1.05), road=1.2, slope=40)
                s += r.uniform(1.5, 2.6)
            return
        if style == "roto":                                    # tapial viejo: a tramos, con la piedra caída en los portillos
            s = 0.
            while s < ln - 3:
                m = min(r.uniform(7, 24), ln - s); chain(S, a + (b - a) * s / ln, a + (b - a) * (s + m) / ln, "piedra", (), "Lindes", 2.1, False); s += m; h = r.uniform(2.5, 9)
                for _ in range(int(r.integers(2, 6))):
                    q = a + (b - a) * min(s + r.uniform(0, h), ln) / ln + r.normal(0, .6, 2); S.spot("Rocas", str(r.choice(["GraniteStone_01", "GraniteStone_02", "GraniteStone_03"])), *q, r.uniform(0, 360), r.uniform(.2, .42), road=1.)
                s += h
            return
        chain(S, a, b, style, [(x, w, None) for x, w in g if w / 2 < x < ln - w / 2], "Lindes", 2.1, False)
    for i in range(len(L)):
        I = sorted((q[0], q[1]) for q in side[i]); M = []
        for a, b in I:
            if M and a < M[-1][1] + 1.5: M[-1][1] = max(M[-1][1], b)
            else: M.append([a, b])
        for a, b in M:
            if r.random() < (.10 if tag == "huerta" else .06): continue
            A, Bp = pt(i, a), pt(i, b); f = np.linalg.norm(Bp - A) / (b - a); wall(A, Bp, [((g - a) * f, w) for g, w in gate[i] if a < g < b])
    done = set()
    for (b, k), q in G.items():
        P = q[0]
        for e, (A, Bp) in ((k, (P[0], P[3])), (k + 1, (P[1], P[2]))):
            if (b, e) in done: continue
            done.add((b, e)); g = []
            if (b, k) in cross and e == k and (b, k - 1) in G or (b, k) in cross and e == k + 1 and (b, k - 1) not in G: x = cross[b, k]; ln = np.linalg.norm(Bp - A); g = [(x * ln, 1.6)]
            both = (b, e - 1) in G and (b, e) in G
            if both and r.random() < .16: continue             # dos parcelas del mismo dueño: solo cambia el cultivo
            wall(A, Bp, g)
    out = []; uses = dict(uses)
    for (b, k), q in G.items():
        P = q[0]; g = float(np.exp(-max(float(near(W.river_d, P.mean(0)[None])[0]) - 14., 0.) / 85.)) if REGADÍO and tag != "hueco" else None
        use = pick(r, uses if g is None else {u: w * (.3 + 2.3 * g if u in REGADÍO else 1.7 - 1.35 * g) for u, w in uses.items()}); uses[use] *= .3 if tag == "hueco" else .62          # en un mismo grupo los vecinos no repiten todos lo mismo
        W.plots.append((P, TERRENO.get(use) or cultivos.LISTA.get(use, (None,))[0], use, tag)); S.mark(np.vstack([P])); fill(W, P, use, t, q[5], q[6], r, rich); out.append((P, use))
    for i in range(len(L) - 1):                                # la servidumbre queda pisada
        if 0 < L[i + 1][0] - L[i][0] < 3.2 and side[i] and side[i + 1]: x = [s for q in side[i] + side[i + 1] for s in q[:2]]; m = (pt(i, min(x)) + pt(i + 1, min(x))) / 2, (pt(i, max(x)) + pt(i + 1, max(x))) / 2; W.wear.append((*m, 1.6)); S.mark(np.array([pt(i, min(x)), pt(i, max(x)), pt(i + 1, max(x)), pt(i + 1, min(x))]))
    return out


PLANTIO = ("olivar", "viñedo", "almendros", "palmeral", "platanal", "cocotal")


def rows(P, t, du, dv, m, r, jit=.05):
    """Marco de plantación paralelo a t dentro del cuadrilátero, a m metros del borde."""
    c = P.mean(0); n = np.array([-t[1], t[0]]); q = P - c; U, V = np.abs(q @ t).max(), np.abs(q @ n).max(); u, v = np.arange(-U, U, du), np.arange(-V, V, dv); g = np.stack(np.meshgrid(u, v), -1); X = c + g[..., :1] * t + g[..., 1:] * n; X = X.reshape(-1, 2); X = X[inside(P, X) > m]; return X + r.normal(0, jit, X.shape)


def fill(W, P, use, t, gate, inn, r, rich=1.):
    """Lo que crece y lo que se usa en cada parcela. Se deja libre el paso junto a la entrada."""
    S = W.site; e = P[1] - P[0]; L1, L2 = np.linalg.norm(e), np.linalg.norm(P[3] - P[0]); t = e / L1 if L1 > L2 else (P[3] - P[0]) / L2; y = float(np.degrees(np.arctan2(-t[1], t[0]))); C = P.mean(0); A = L1 * L2; clear = lambda q: np.linalg.norm(q - gate, axis=1) > 2.4
    def comp(name, near_gate=True, tries=6):
        for _ in range(tries):
            u, v = r.uniform(.12, .88, 2); p = gate + inn * r.uniform(2.6, 5.5) + np.array([-inn[1], inn[0]]) * r.choice([-1, 1]) * r.uniform(1.6, 4.5) if near_gate else (P[0] * (1 - u) + P[1] * u) * (1 - v) + (P[3] * (1 - u) + P[2] * u) * v
            if inside(P, p)[0] > 1.2 and S.comp(name, p, bear(-inn) + r.choice([0, 90, 180, 270]), P, free=True, layer="Labranza"): return p
        return None
    if use in ("col", "patata", "tomate", "pimiento", "calabaza", "frambuesa"):
        if r.random() < .55 * rich: comp(str(r.choice(["aperos", "agua de lluvia", "compost", "cubos", "cajas"])))
        if r.random() < .13 * rich and has("Scarecrow_01"): S.spot("Labranza", "Scarecrow_01", *(C + r.normal(0, 1.5, 2)), y + r.uniform(-40, 40), P=P, tilt=False)
    if use in PLANTIO:                                         # el cultivo del país en pequeño: unas pocas filas con su tinaja, sus cajas o su colmena
        n_ = cultivos.plantar(W, P, lambda X: (inside(P, X) > 1.2) & clear(X), t, use, r)
        if n_ and r.random() < .5 * rich: comp(str(r.choice(["escalera", "cajas", "colmenas", "agua de lluvia", "aperos", "carro de heno"])), False)
    elif use in ("col", "tomate", "pimiento"):
        nm, du, dv = {"col": ("CabbageCrop_01", .98, 1.02), "tomate": ("TomatoCrop_01", .98, 1.12), "pimiento": ("CapsicumCrop_01", .9, 1.05)}[use]; q = rows(P, t, du, dv, 1.05, r); q = q[clear(q)]; gap = r.random(len(q)) > .05
        for p in q[gap][:620]: S.spot("Cultivos", nm, *p, r.uniform(0, 360), r.uniform(.82, 1.12), P=P, road=None, slope=40)
    elif use in ("patata", "calabaza"):
        nm, sh, l, w, dv = ("PotatoCrop_01_Longline", "PotatoCrop_01_Shortline", 8.35, 2.35, 1.12) if use == "patata" else ("PumpkinCrop_01_Line", "PumpkinCrop_01", 4.9, 2.75, 2.95); n = np.array([-t[1], t[0]]); V = np.abs((P - C) @ n).max(); U = np.abs((P - C) @ t).max()
        for v in np.arange(-V, V, dv):
            u = np.arange(-U, U, .25); X = C + n * v + t * u[:, None]; k = (inside(P, X) > .85 + (dv - 1) * .35) & clear(X); i = 0
            while i < len(u):
                hit = False
                for a, s in ((nm, l), (sh, w)):
                    m = int(np.ceil(s / .25))
                    if i + m < len(u) and k[i: i + m + 1].all():
                        S.spot("Cultivos", a, *(X[i] + t * s / 2), y + (90 if use == "calabaza" else 0) + r.choice([0, 180]), P=P, road=None, slope=40); i += m; hit = True; break
                if not hit: i += 2
    elif use == "frambuesa":
        q = rows(P, t, 1.15, 2.3, 1.1, r, .12); q = q[clear(q)]
        for p in q: S.spot("Cultivos", "b_rubus_idaeus_1s" if r.random() < .8 else "b_rubus_idaeus_0s", *p, r.uniform(0, 360), r.uniform(.6, .95), P=P, road=None, slope=40)
    elif use == "frutal":
        g = r.uniform(4.8, 6.4); sp = [n for n in ("t_malus_domestica_2s", "t_prunus_domestica_2s") if has(n)]; sp = sp if r.random() < .3 else [str(r.choice(sp))]; q = rows(P, t, g, g * r.uniform(.9, 1.1), 1.5, r, .3); q = q[clear(q) & (r.random(len(q)) > .09)]
        for p in q: S.spot("Árboles", str(r.choice(sp)), *p, r.uniform(0, 360), r.uniform(.72, 1.08), P=P, m=.15)
        if r.random() < .6 * rich: comp(str(r.choice(["escalera", "cajas", "colmenas", "mesa vieja", "carro de heno"])), False)
    elif use in ("prado", "pasto", "heno"):
        q = rows(P, t, 2.6, 2.6, .7, r, .9); q = q[r.random(len(q)) < (.34 if use != "heno" else .12)]; [S.spot("Plantas", str(r.choice(ALTA)), *p, r.uniform(0, 360), r.uniform(.7, 1.1), road=None) for p in q]
        for nm, k in {"prado": (("colmenas", .12), ("tender la ropa", .2), ("almiar", .15), ("mesa de merienda", .12)), "pasto": (("abrevadero", .7), ("almiar", .3), ("sacos y pienso", .2), ("tocón y madera", .2)), "heno": (("balas", .7), ("rollos", .6), ("almiar", .6), ("carro de heno", .5), ("maquinaria", .2))}[use]:
            if r.random() < k: comp(nm, nm in ("abrevadero", "sacos y pienso"))
        if r.random() < .55: S.spot("Árboles", str(r.choice(SOLO)), *(C + (P[int(r.integers(4))] - C) * .72), r.uniform(0, 360), r.uniform(.8, 1.1), P=P, m=.4)
    elif use == "colmenar":
        for _ in range(int(r.integers(2, 5))): comp("colmenas", False)
        q = rows(P, t, 2.4, 2.4, .6, r, .8); [S.spot("Plantas", str(r.choice(ALTA)), *p, r.uniform(0, 360), r.uniform(.7, 1.1), road=None) for p in q[r.random(len(q)) < .5]]
    elif use == "corral":
        for nm, k in (("gallinero", .8), ("conejeras", .5), ("perrera", .35), ("estercolero", .4), ("abrevadero", .5), ("sacos y pienso", .5), ("leña justa", .4)):
            if r.random() < k: comp(nm, False)
    elif use in ("tendedero", "leñera", "merendero", "acopio"):
        for nm, k in {"tendedero": (("tender la ropa", 1.), ("tendedero", .8), ("alfombras", .6), ("banco sencillo", .5), ("columpio", .5)), "leñera": (("troncos", .9), ("tocón y madera", .9), ("leñera", .8), ("tablones", .6), ("carpintero", .5)), "merendero": (("mesa de merienda", 1.), ("mesa de jardín", .7), ("fuego", .6), ("hamacas", .4), ("banco sencillo", .6)), "acopio": (("montón de arena", .8), ("pila de ladrillos", .8), ("tablones", .7), ("obra", .6), ("palés", .6), ("ruedas", .4), ("remolque", .4))}[use]:
            if r.random() < k: comp(nm, False)
        if r.random() < .6: S.spot("Árboles", str(r.choice((SOLO[4:] or SOLO))), *(C + (P[int(r.integers(4))] - C) * .66), r.uniform(0, 360), r.uniform(.8, 1.05), P=P, m=.3)
    elif use == "rodal":
        q = rows(P, t, 3.1, 3.1, 1., r, .8); a = [n for n in ("t_betula_pendula_2s", "t_carpinus_betulus_2s", "t_pinus_sylvestris_2s", "t_picea_abies_2s", "t_betula_pendula_1s", "t_carpinus_betulus_3f") if has(n)]; a = [str(x) for x in r.choice(a, 3, False)]
        for p in q[r.random(len(q)) < .72]: S.spot("Árboles", str(r.choice(a)), *p, r.uniform(0, 360), r.uniform(.7, 1.1), P=P)
        for p in rows(P, t, 3.4, 3.4, .7, r, 1.)[::2]: S.spot("Arbustos", str(r.choice(VIVO)), *p, r.uniform(0, 360), r.uniform(.5, 1.), P=P)
    elif use in ("barbecho", "rastrojo", "trigo", "alfalfa"):
        q = rows(P, t, 3., 3., .5, r, 1.); q = q[(r.random(len(q)) < np.where(inside(P, q) < 2.2, .6, .07 if use != "barbecho" else .2))]; [S.spot("Plantas", str(r.choice(ALTA if r.random() < .7 else MALA)), *p, r.uniform(0, 360), r.uniform(.6, 1.05), road=None) for p in q]
        if use == "rastrojo" and r.random() < .75: comp(str(r.choice(["balas", "rollos", "carro de heno", "maquinaria"])), False)
    if use == "baldío":
        q = rows(P, t, 2.2, 2.2, .7, r, .8); [S.spot("Plantas" if k[0] != "b" else "Arbustos", k, *p, r.uniform(0, 360), r.uniform(.6, 1.1), road=None) for p, k in zip(q, r.choice(MALA, len(q))) if r.random() < .55]
        if r.random() < .6 * rich: comp(str(r.choice(["coche averiado", "furgoneta varada", "pila de ladrillos", "trastero", "ruedas", "montón de arena", "rueda vieja"])), False)
    # orillas de la parcela: hierba al pie del muro
    if use not in ("baldío", "rodal"):
        for i in range(4):
            a, b = P[i], P[(i + 1) % 4]; d = b - a; ln = np.linalg.norm(d); nn = np.array([-d[1], d[0]]) / ln; nn = nn if (C - a) @ nn > 0 else -nn
            for s in np.arange(r.uniform(.4, 2), ln - .4, 1.7):
                if r.random() < .42: S.spot("Plantas", str(r.choice(ALTA + MALA[:4])), *(a + d * s / ln + nn * (.5 + abs(r.normal(0, .25)))), r.uniform(0, 360), r.uniform(.55, .95), P=P, road=None)


def shed(W, F, p, y, r):
    """Caseta de aperos dentro de una huerta grande."""
    S = W.site; nm = [n for n in ("Shed_02_small", "Shed_01", "Shed_02_square") if has(n)]; n = str(r.choice(nm))
    if S.free(n, *p, y, m=1.2, slope=11): b = S.put(n, *p, y, "anexo", -1, m=.6); cv2.fillPoly(W.built, [np.rint(quad(b["f"], .8) / CELL).astype(np.int32)], 1); F[S.occ > 0] = False; return b


def build(W):
    cfg = W.cfg; S = W.site; r = rng(cfg, "huertas"); W.plots = getattr(W, "plots", []); Rd = [L for L in W.roads if L.kind != "sendero"]; A = np.vstack([L.p for L in Rd]); T = np.vstack([tangents(L.p) for L in Rd]); K = np.concatenate([np.full(len(L.p), i) for i, L in enumerate(Rd)]); tr = cKDTree(A); V = [(L.p, tangents(L.p)) for L in W.rivers]; vp, vt = (np.vstack([a for a, _ in V]), np.vstack([b for _, b in V])) if V else (np.full((1, 2), -1e4), np.array([[1., 0.]])); tv = cKDTree(vp); log = {}
    def way(c):
        """Dirección dominante del sitio: la vía o el río más cercanos."""
        a, i = tr.query(c); b, j = tv.query(c); return T[i] if a < b * 1.1 else vt[j]
    F = free_map(W, 11.); homes = [(u["c"], 1) for u in S.units if u["nuc"] < 0 and u["builds"] and u["builds"][0]["type"] in ("vivienda", "agrícola")]
    # 1. vegas y ruedos: huertas grandes en el borde de cada pueblo, mejor si hay río
    for N, size in [(N, N["size"]) for N in sorted(W.nuclei, key=lambda q: -q["size"])] + [({"p": c, "r": 34., "hub": c}, 3) for c, _ in homes]:
        big = size > 6; done = []; goal = max(1, int(round((1.4 + size / 13) * cfg.plots))) if big else int(r.random() < .62); fd = None
        for _ in range(goal):
            th = r.uniform(0, 6.283, 420); rr = N["r"] * np.sqrt(r.uniform(.12, 2.9 if big else 5., 420)); C = N["p"] + np.c_[np.cos(th), np.sin(th)] * rr[:, None]; C = C[(C > 50).all(1) & (C < cfg.size - 50).all(1)]
            if fd is None or done: lo = np.maximum(((N["p"] - N["r"] * 2.4 - 40) / CELL).astype(int), 0); hi = ((N["p"] + N["r"] * 2.4 + 40) / CELL).astype(int); w = (slice(lo[1], hi[1]), slice(lo[0], hi[0])); fd = nd.distance_transform_edt(F[w]) * CELL
            ij = np.rint(C / CELL).astype(int) - lo; ok = (ij >= 0).all(1) & (ij[:, 0] < fd.shape[1]) & (ij[:, 1] < fd.shape[0]); C, ij = C[ok], ij[ok]
            if not len(C): break
            d = fd[ij[:, 1], ij[:, 0]]; s = np.minimum(d, 34) * (1 + 1.1 * np.exp(-np.maximum(near(W.river_d, C) - 20, 0) / 60)) * np.exp(-np.linalg.norm(C - N["p"], axis=1) / (N["r"] * 2.2)) * (d > (15 if big else 11))
            if s.max() <= 0: break
            c = C[np.argmax(s)]; t = way(c); st = pick(r, {"piedra": 5., "roto": 1.2, "seto vivo": 1.4, "palos": 1.2, "estacas": .8}); f = d[np.argmax(s)]; h = (min(f * r.uniform(1.3, 1.9), 62), min(f * r.uniform(1.1, 1.6), 46)) if big else (min(f * 1.2, 24), min(f, 19))
            if big and r.random() < .7: n = np.array([-t[1], t[0]]); shed(W, F, c + t * r.uniform(-.4, .4) * h[0] + n * r.uniform(-.4, .4) * h[1], bear(t) + r.choice([0, 90, 180, 270]), r)
            Q = mosaic(W, F, c, t, *h, (13, 27) if big else (12, 20), (13, 23) if big else (11, 17), st, HUERTA, r, keep=2 if big else 1); done += Q; F &= S.occ == 0; log["huertas"] = log.get("huertas", 0) + len(Q)
    # 2. los huecos entre casas: corral, frutales, tendedero, leña, solar abandonado
    F = free_map(W, 14.); fd = nd.distance_transform_edt(F) * CELL
    for N in W.nuclei:
        yy, xx = np.nonzero((fd > 6.) & (nd.maximum_filter(fd, 7) == fd)); C = np.c_[xx, yy] * CELL; C = C[np.linalg.norm(C - N["p"], axis=1) < N["r"] * 1.2]; k = 0
        for c in C[np.argsort(-near(fd, C) + r.normal(0, 2., len(C)))]:
            if k > 2 + N["size"] * .42: break
            if not near(F, c)[0] or r.random() < .12: continue
            f = float(near(fd, c)[0]); Q = mosaic(W, F, c, way(c), min(f * 1.35, 26), min(f * 1.1, 20), (10, 18), (9.5, 17), pick(r, {"estacas": 2., "tabla": 1.5, "piedra": 2.2, "palos": 1.3, "malla": .3, "madera": 1.2, "seto vivo": 1.6, "chapa": .5}), HUECO, r, path=.12, keep=1, tag="hueco"); k += len(Q); F &= S.occ == 0; log["huecos"] = log.get("huecos", 0) + len(Q)
    # 3. cercados a pie de camino en campo abierto
    F = free_map(W, 13.); hubs = np.array([N["p"] for N in W.nuclei]); rad = np.array([N["r"] for N in W.nuclei]); hc = cKDTree(np.array([c for c, _ in homes])) if homes else None
    for L in sorted(Rd, key=lambda q: {"asfalto": 0, "tierra": 1, "pista forestal": 2}.get(q.kind, 3)):
        if L.kind == "calle" or len(L.p) < 14: continue
        t = tangents(L.p); nn = np.c_[-t[:, 1], t[:, 0]]
        for g in (-1, 1):
            i = int(r.integers(3, 14))
            while i < len(L.p) - 4:
                p = L.p[i]; dn = (np.linalg.norm(hubs - p, axis=1) / rad).min(); dh = hc.query(p)[0] if hc else 1e3; pr = {"asfalto": .5, "tierra": .56, "pista forestal": .26}.get(L.kind, .3) * (1.35 if dn < 2.4 or dh < 160 else .85) * cfg.plots
                if dn < .8 or r.random() > pr: i += int(r.integers(6, 16)); continue
                hu, hv = r.uniform(24, 62), r.uniform(12, 28); c = p + nn[i] * g * (S.half(L) + 2.1 + hv); st = pick(r, {"piedra": 3.2, "roto": 2.4, "palos": 2.6, "madera": 1., "seto vivo": 2.}); Q = mosaic(W, F, c, t[i], hu, hv, (20, 42), (15, 28), st, CERCADO, r, path=.1, keep=1, tag="cercado", rich=.8); F &= S.occ == 0; log["cercados"] = log.get("cercados", 0) + len(Q); i += int(hu / 2.6) if Q else int(r.integers(4, 10))
    W.occ = S.occ > 0; W.log["parcelario"] = log
