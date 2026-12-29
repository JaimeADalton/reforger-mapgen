"""El río de cerca: dónde nace y cómo cambia su orilla.

Nacimiento. El agua no empieza en un corte: mana al pie de unos bloques, en un regato de un par de metros que en cuarenta pasos ya tiene el ancho del río.
Orilla. Lo que hay en ella lo decide el agua. Donde baja deprisa se lleva la tierra y deja bloques; donde se remansa deja limo, y en el limo crecen carrizo,
sauces y helechos. Entre medias queda orilla limpia: un río no es un seto. Cada margen va por su cuenta y nada se reparte a paso fijo."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from .core import CELL, bil, has, near, rng, smooth01, tangents
from .solid import box

REGATO = 38.                                                   # metros que tarda el hilo de agua en ganar su ancho
MARGEN = 25.                                                   # más cerca del borde del mapa el río no nace: viene de fuera
CANTO = ("GraniteStone_01", "GraniteStone_02", "GraniteStone_03", "Granite_BeachStone_01", "Granite_BeachStone_03")
BLOQUE = ("Granite_Boulder_01", "Granite_Boulder_02", "Granite_ForestStone_01", "Granite_ForestStone_03")
HUMEDO = ("c_dryopteris_filix-mas_01", "c_dryopteris_filix-mas_01", "p_urtica_dioica_0s", "p_artemisia_vulgaris_0s", "c_arrhenatherum_elatius_01")          # al pie del agua, si el entorno no dice otra cosa
MADERO = ("T_trunk_debris_01", "T_trunk_debris_03", "T_trunk_debris_05")


def nacen(W):
    """Los ríos que nacen dentro del mapa: ni vienen de fuera, ni salen de un lago, ni se apartan de otro río."""
    if W.geo.get("seco") or W.geo.get("trazas"): return []
    o = []; T = [cKDTree(M.p) for M in W.rivers]; lago = getattr(W, "lake", None)
    for i, L in enumerate(W.rivers):
        q = L.p[0]
        if len(L.p) < 20 or getattr(L, "brazo", False) or getattr(L, "sale", False) or min(q.min(), W.cfg.size - q.max()) < MARGEN or L.y[0] < .6: continue
        if any(t.query(q)[0] < 15. for j, t in enumerate(T) if j != i): continue
        if lago is not None and lago.any() and near(lago, q + np.array([[0, 0], [8, 0], [-8, 0], [0, 8], [0, -8]])).any(): continue
        o.append(L)
    return o


def manantial(W):
    """Estrecha la cabecera de cada río y cierra el terreno a su espalda. La lámina de agua se mete bajo ese terreno, y lo que se ve es su orilla."""
    m = 0
    for L in nacen(W):
        k = min(int(REGATO / 5) + 3, len(L.p)); s = np.arange(len(L.p)) * 5.; f = .44 + .56 * smooth01(s / REGATO); w = np.asarray(L.w, float)
        L.lam = np.asarray(getattr(L, "lam", w), float).copy(); L.w = w * f; L.nace = True
        u = np.arange(0, (k - 1) * 5. + .01, .5); P = np.c_[np.interp(u, s, L.p[:, 0]), np.interp(u, s, L.p[:, 1])]; y, a, a0 = np.interp(u, s, L.y), np.interp(u, s, L.w), np.interp(u, s, w)
        lo = np.maximum(((P.min(0) - 12) / CELL).astype(int), 0); hi = np.minimum(((P.max(0) + 12) / CELL).astype(int) + 2, W.n); v = (slice(lo[1], hi[1]), slice(lo[0], hi[0])); zz, xx = np.mgrid[v]
        d, j = cKDTree(P).query(np.c_[xx.ravel(), zz.ravel()] * CELL); d, j = d.reshape(xx.shape), j.reshape(xx.shape); e = d - a[j]
        alto = np.where(e < 0, .42 * (np.clip(d / a[j], 0, 1) ** 2 - 1), .26 * smooth01(e / 1.1) + .05 * np.maximum(e, 0)) * 1.; quita = 1 - smooth01((d - a0[j] - 2.4) / 3.)          # más allá de la orilla vieja no se toca nada
        fin = 1 - smooth01((u[j] - REGATO + 6.) / 6.); H = W.H[v]; hilo = d < np.maximum(a[j] * .8, 1.05); sube = np.where(hilo, 0., np.maximum(y[j] + alto - H, 0) * quita * fin); m += int((sube > .02).sum()); W.H[v] = (np.where(hilo & (fin > .5), np.minimum(H, y[j] - .34), H) + sube).astype(W.H.dtype)          # la malla es de dos metros: sin vaciarle el medio, el hilo de agua se cerraría
    W.log["manantiales"] = [sum(bool(getattr(L, "nace", False)) for L in W.rivers), m]; return W


def _onda(r, n, s):
    a = nd.gaussian_filter1d(r.normal(size=n + 40), s, mode="wrap")[20:20 + n]; return (a - a.mean()) / max(float(a.std()), 1e-6)


def viste(W):
    """Piedra y planta en las orillas, y el rincón de cada nacimiento."""
    from .cover import FLORA
    if W.geo.get("seco") or not W.rivers: return
    r = rng(W.cfg, "cauce"); H, m = W.H, W.cfg.size; hay = lambda N: [n for n in N if has(n)]
    canto, bloque, bajo, junco, mata, árbol, madero = hay(CANTO), hay(BLOQUE), hay(FLORA.get("orilla", HUMEDO)), hay(FLORA["carrizo"]), hay(FLORA["ribera_b"]), hay(FLORA["ribera_a"]), hay(MADERO) if not FLORA.get("orilla") else []
    crop = np.isin(W.fields, [k for k, v in W.finfo.items() if v["use"] == "cultivo"]); T = cKDTree(np.vstack([np.zeros((1, 2)) - 99.] + W.trees)); n0 = {k: len(W.items.get(k, ())) for k in ("Rocas", "Plantas", "Arbustos", "Árboles", "Restos")}; pies = []
    nieve = getattr(W, "nieve", None); nieve = nieve if nieve is not None and nieve.any() else None; kf = float(np.clip(.4 + .6 * FLORA["k_ribera"], 0, 1.2))
    def libre(p, road=2.6, keep=3.): return 4 < min(p) and max(p) < m - 4 and near(W.keep_d, p[None])[0] > keep and near(W.road_d, p[None])[0] > near(W.road_w, p[None])[0] + road and near(H, p[None])[0] > -.4 and not near(crop, p[None])[0]
    def piedra(p, N, lo, hi, hunde=.12):
        """Una piedra asentada: baja lo que le falte por el lado de la cuesta y nunca queda en vilo."""
        if not N or not libre(p, 3.4) or T.query(p)[0] < 1.1: return False
        n = str(r.choice(N)); B = box(n); sc = float(np.clip(np.exp(r.normal((np.log(lo) + np.log(hi)) / 2, .3)), lo, hi)); a = .36 * sc * max(B[3] - B[0], B[5] - B[2]); g = near(H, p + a * np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])); h = float(bil(H, p[None])[0])
        W.add("Rocas", n, *p, r.uniform(0, 360), sc, dy=-max(h - float(g.min()), 0) * .8 - hunde * sc * B[4], pitch=r.normal(0, 7), roll=r.normal(0, 7)); return True
    def planta(p, N, capa, lo=.7, hi=1.15, keep=3.):
        if not N or not libre(p, 2.4, keep) or nieve is not None and near(nieve, p[None])[0] > .3 or near(H, p[None])[0] < .15: return False
        if capa == "Árboles" and (T.query(p)[0] < 3. or any(np.hypot(*(p - q)) < 3.4 for q in pies)): return False
        W.add(capa, str(r.choice(N)), *p, r.uniform(0, 360), r.uniform(lo, hi)); pies.append(p) if capa == "Árboles" else None; return True
    for L in W.rivers:
        n = len(L.p)
        if n < 12: continue
        t = tangents(L.p); nn = np.c_[-t[:, 1], t[:, 0]]; g = nd.gaussian_filter1d(np.maximum(-np.gradient(np.asarray(L.y, float), 5.), 0), 3.); w = np.asarray(L.w, float); i0 = 6 if getattr(L, "nace", False) else 0
        rap = smooth01((g + .03 * _onda(r, n, 5.) - .06) / .14)          # de remanso (0) a rápido (1)
        for lado in (-1., 1.):
            corro, verde = _onda(r, n, 4.), _onda(r, n, 7.)
            for i in range(i0, n - 1):
                c = lambda e, l=2.5: L.p[i] + t[i] * r.uniform(-l, l) + nn[i] * lado * e          # e: metros desde el eje, hacia esta margen
                if r.random() < (.045 + .17 * rap[i]) * np.exp(.9 * corro[i]):          # un corro de piedra, mayor y más gruesa donde el agua corre
                    o = c(w[i] * r.uniform(.72, 1.05) + r.uniform(0, .7)); gordo = r.random() < .12 + .5 * rap[i]; piedra(o, bloque if gordo else canto, .4 if gordo else .32, .85 if gordo else .6)
                    for _ in range(int(r.integers(2, 6))): piedra(o + r.normal(0, 1.25, 2), canto, .2, .5)
                if rap[i] > .45 and w[i] > 2.4 and r.random() < .1 * rap[i]: piedra(c(w[i] * r.uniform(0, .6)), canto + bloque[:1], .3, .6, .05)          # la que parte la corriente
                if r.random() > kf: continue
                q = (1 - .75 * rap[i]) * float(np.clip(.55 + .6 * verde[i], 0, 1.4))
                if verde[i] > .35 and rap[i] < .55:
                    for _ in range(r.poisson(2.2 * q)): planta(c(w[i] + r.normal(.15, .45)), junco, "Arbustos")
                for _ in range(r.poisson(1.5 * q + .25)): planta(c(w[i] + .4 + abs(r.normal(0, 1.3))), bajo, "Plantas", .75, 1.25)
                if r.random() < .12 * q: planta(c(w[i] + r.uniform(1.2, 3.6)), mata, "Arbustos", .7, 1.05, 4.)
                if r.random() < .006: planta(c(w[i] + r.uniform(-.4, 1.4)), madero, "Restos", .8, 1.)          # lo que dejó la última crecida
        if getattr(L, "nace", False): _rincon(W, L, t, nn, w, r, piedra, planta, canto, bloque, bajo, junco, mata, árbol, madero, kf)
    if pies: W.trees.append(np.array(pies))
    W.log["orillas"] = {k: len(W.items.get(k, ())) - v for k, v in n0.items()}


def _rincon(W, L, t, nn, w, r, piedra, planta, canto, bloque, bajo, junco, mata, árbol, madero, kf):
    """El nacimiento: un murete de bloques a la espalda del agua, cantos que la acompañan ladera abajo, helecho en la sombra y un par de árboles encima."""
    q = L.p[0]; a0 = float(np.arctan2(-t[0][1], -t[0][0])); en = lambda a, d: q + d * np.array([np.cos(a0 + a), np.sin(a0 + a)])
    for a in np.linspace(-1.15, 1.15, int(r.integers(4, 7))) + r.normal(0, .14): piedra(en(a + r.normal(0, .1), w[0] + r.uniform(1., 2.)), bloque, .6, 1.15, .2)
    for _ in range(int(r.integers(14, 22))): piedra(en(r.uniform(-1.9, 1.9), w[0] + .3 + abs(r.normal(0, 2.1))), canto, .28, .75)
    u = 0.
    while u < REGATO:
        i = min(int(u / 5), len(L.p) - 2); f = u / 5 - i; p = L.p[i] + (L.p[i + 1] - L.p[i]) * f; b = w[i] + (w[i + 1] - w[i]) * f; k = 1 - .65 * u / REGATO
        for lado in (-1., 1.):
            if r.random() < .8 * k: piedra(p + nn[i] * lado * (b + r.uniform(-.1, .8)), canto if r.random() < .85 else bloque, .22, .55)
            if r.random() < 1.1 * k * kf: planta(p + nn[i] * lado * (b + .5 + abs(r.normal(0, 1.1))), bajo, "Plantas", .8, 1.25)
            if r.random() < .3 * k * kf: planta(p + nn[i] * lado * (b + r.uniform(0, .5)), junco, "Arbustos", .6, .95)
        if r.random() < .3: piedra(p + nn[i] * r.uniform(-.5, .5) * b, canto, .16, .3, .05)          # el escalón que hace sonar el agua
        u += r.uniform(.9, 2.1)
    for N, capa, cuántos, d0, d1, e in ((bajo, "Plantas", 26, 1.4, 7., (.8, 1.35)), (junco, "Arbustos", 8, .1, 1.8, (.6, 1.)), (mata, "Arbustos", 5, 3.4, 8., (.7, 1.05)), (árbol, "Árboles", 4, 5., 11., (.75, 1.05)), (madero, "Restos", 1, 3., 6., (.8, 1.))):
        for _ in range(int(round(cuántos * r.uniform(.7, 1.25) * kf))): planta(en(r.uniform(-1.9, 1.9), w[0] + r.uniform(d0, d1)), N, capa, *e)
