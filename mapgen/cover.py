"""Usos del suelo: parcelas de cultivo con sus lindes, bosque por rodales, matorral, ribera y superficies del terreno."""
from functools import reduce

import cv2
import numpy as np
from numba import njit, prange, set_num_threads
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from . import lots, monte, suelos
from .core import CELL, bil, catalog, has, near, noise, par, rng, slope_deg, smooth01, tangents
from . import acento, aceras, costa, cultivos, encuentros, ferro
from .solid import convex, foot, pf, rot, vence
from .lots import GATE, chain
from .network import SPEC

BORDE_X = np.array([0, 2, 4, 6, 8, 12, 16, 24, 32, 60.])
RECETAS = {"carpe": ["FG_Forest_Hornbeam", "FG_Forest_Hornbeam2", "FG_Forest_HornBeam3"], "picea": ["FG_Forest_Spruce1", "FG_Forest_Spruce2", "FG_Forest_Spruce3"], "pino": ["FG_Forest_Pine1", "FG_Forest_Pine2", "FG_Forest_Pine3"], "abedul": ["FG_Forest_Birch", "FG_Forest_Birch2"], "mixto": ["FG_Forest_MixedBirchPine", "FG_Forest_PineSpruce1", "FG_Forest_Pioneer_BirchSpruce1"]}
MATORRAL = ["FG_Brushland_Sorbus_Sparse", "FG_Brushland_Dense", "FG_Brushland_Sparse", "FG_Pioneer_Birch1", "FG_Brushland_Sorbus_Dense"]
SUELO = {"carpe": "ForestDeciduous_01_Base", "picea": "ForestConiferous_01_Base", "pino": "ForestPine_01_Base", "abedul": "Forest_Hojarasca", "mixto": "ForestConiferous_02"}

# arbolado de linde, ribera y campo abierto; cada entorno trae el suyo (ver entornos.py)
FLORA = {"linde": ["b_corylus_avellana_1", "b_corylus_avellana_1l", "b_rosa_canina_1s", "b_sambucus_nigra_1"], "ribera_a": ["t_alnus_glutinosa_2s", "t_alnus_glutinosa_2f", "t_salix_fragilis_2s", "t_salix_fragilis_3s", "t_betula_pendula_2s", "t_alnus_glutinosa_1s"], "ribera_b": ["b_salix_cinerea_1", "b_salix_cinerea_1w", "b_corylus_avellana_1", "b_sambucus_nigra_1", "b_rubus_idaeus_1s"], "carrizo": ["b_phragmites_australis_1", "b_phragmites_australis_1b"], "k_ribera": 1., "sueltos": 1., "matorral": 1., "heno": .28}
LINDES = ([.24, .24, .08, .12, .32], ["piedra", "palos", "madera"], [.42, .38, .2])          # muro, seto, hilera, mixto, nada · con qué se levanta el muro
HABITAT = {"carpe": (0, 0, 0, .35), "picea": (0, 0, 0, .25), "pino": (0, 0, 0, .1), "abedul": (0, 0, 0, -.15), "mixto": (0, 0, 0, .05)}          # dónde se da cada rodal: (altura, junto al río, junto al mar, abundancia)


def recipe(name):
    """Receta medida: prefab y pies por hectárea, repartidos en cuatro estratos. Las de los entornos vienen ya escritas."""
    if isinstance(name, dict): return name
    B = catalog()["bosques"]; k = next(p for p in B if p.endswith("/" + name + ".et")); P = catalog()["prefabs"]; out = {"grande": [], "joven": [], "arbusto": [], "resto": [], "roca": []}
    for p, d in B[k]["por_ha"].items():
        e = P.get(p)
        if e is None or d < .5: continue
        n = p.rsplit("/", 1)[-1][:-3]; aut = n.endswith("_aut")
        if aut: continue                                       # el color del otoño lo pone la estación, pie a pie
        c = {"arbusto": "arbusto", "resto_vegetal": "resto", "roca": "roca", "planta": "arbusto"}.get(e["cat"])
        if e["cat"] == "árbol": c = "resto" if any(s in n for s in ("fallen", "stump", "branch", "_stem_", "_3d", "_2d", "_1d")) else "grande" if any(s in n for s in ("_2", "_3")) else "joven"
        if c: out[c].append((n, d))
    return out


def sample(lam, r, c=CELL):
    """Proceso de Poisson con intensidad por hectárea dada en malla."""
    k = r.poisson(np.maximum(lam, 0) * c * c / 1e4); z, x = np.nonzero(k); m = k[z, x]; z, x = np.repeat(z, m), np.repeat(x, m); return np.c_[x, z] * c + r.uniform(-c / 2, c / 2, (len(x), 2))


def thin(p, rad, old, r):
    """Quita los pies que invaden el radio de otro ya puesto; sin ninguna otra regularidad (la separación de las referencias es irregular)."""
    ok = np.ones(len(p), bool)
    for q, R in old:
        if len(q) and len(p): d = cKDTree(q).query(p, distance_upper_bound=R + 1)[0]; ok &= d > R
    p, rad = p[ok], rad[ok]
    if len(p) < 2: return p
    ij = cKDTree(p).query_pairs(float(rad.max()), output_type="ndarray"); d = np.linalg.norm(p[ij[:, 0]] - p[ij[:, 1]], axis=1); ij = ij[d < np.minimum(rad[ij[:, 0]], rad[ij[:, 1]])]; pr = r.permutation(len(p)); kill = np.zeros(len(p), bool); hi = np.where(pr[ij[:, 0]] > pr[ij[:, 1]], ij[:, 0], ij[:, 1]); lo = ij.sum(1) - hi
    for a in np.argsort(pr[lo], kind="stable"):
        if not kill[lo[a]]: kill[hi[a]] = True
    return p[~kill]


def scales(n, r):
    return np.interp(r.random(n), [0, .05, .25, .5, .75, .95, 1], [.58, *par("escala_árbol"), 1.3])


# ---------------------------------------------------------------- parcelas
def split(ix, target, r, out, ang=None):
    """Divide un llano en parcelas alargadas con lindes rectas."""
    a = len(ix) * 16.
    if a < target * 1.5 or len(ix) < 60: out.append(ix); return
    (cx, cz), (w, h), t = cv2.minAreaRect(ix[:, ::-1].astype(np.float32)); t = np.radians(t if w >= h else t + 90)
    if ang is not None: t = ang if max(w, h) / max(min(w, h), 1) < 1.7 else t
    d = np.array([np.sin(t), np.cos(t)]); s = ix @ d; q = np.quantile(s, r.uniform(.36, .64)); m = s < q
    if m.all() or not m.any(): out.append(ix); return
    for k in (m, ~m): split(ix[k], target * r.lognormal(0, .35), r, out)


def fields(W):
    cfg = W.cfg; r = rng(cfg, "parcelas"); k = 2; c = 4.; H = W.H[::k, ::k]; sl = nd.uniform_filter(slope_deg(nd.gaussian_filter(W.H, 3))[::k, ::k], 5); rd, rw = W.road_d[::k, ::k], W.road_w[::k, ::k]; keep = np.zeros(W.H.shape, np.uint8)
    for b in W.buildings:
        if "yard" in b: cv2.fillPoly(keep, [np.rint(b["yard"] / CELL).astype(np.int32)], 1)
    from . import militar
    keep[militar.huellas(W, 4.)] = 1
    for q in W.pois:
        if "F" in q: continue
        cv2.circle(keep, tuple(int(v) for v in np.rint((q["p"] + q["dir"] * 17) / CELL)), int({"granja": 62, "cantera": 46, "puesto militar": 40, "aserradero": 32}.get(q["kind"], 14) / CELL), 1, -1)
    W.keep = (keep > 0) | W.occ;  db = nd.distance_transform_edt(~W.keep) * CELL; W.keep_d = db; farm = (sl < 11.5) & (H > W.alto(2.6)) & (W.river_d[::k, ::k] > 24) & (rd > rw + 4.5) & (db[::k, ::k] > 4); farm = nd.binary_opening(farm, iterations=3); lab, m = nd.label(farm); P = []; A = np.vstack([L.p for L in W.roads]); T = np.vstack([tangents(L.p) for L in W.roads]); tr = cKDTree(A)
    for i, s in enumerate(nd.find_objects(lab)):
        ix = np.argwhere(lab[s] == i + 1) + [s[0].start, s[1].start]
        if len(ix) * 16 < 2600: continue
        t = T[tr.query(ix.mean(0)[::-1] * c)[1]]; split(ix, 1e4 * r.lognormal(np.log(1.35), .75), r, P, np.arctan2(t[1], t[0]))
    F = np.zeros(H.shape, np.int32); info = {}; seeds = np.array([n["p"] for n in W.nuclei] + [q["p"] for q in W.pois if q["kind"] == "granja"] + [(b["x"], b["z"]) for b in W.buildings if b["nuc"] < 0 and b["type"] == "vivienda"]); st = cKDTree(seeds); Q = []
    for ix in P:
        if len(ix) * 16 < 1800: continue
        if rd[ix[:, 0], ix[:, 1]].min() > 26: continue          # sin acceso no hay campo: nadie labra lo que no puede alcanzar
        d = st.query(ix.mean(0)[::-1] * c)[0]; Q.append((d * r.lognormal(0, .45) + 45 * sl[ix[:, 0], ix[:, 1]].mean(), ix))
    Q.sort(key=lambda t: t[0]); goal = cfg.crops * W.land.sum() * CELL ** 2; pl = sum(cv2.contourArea(P_.astype(np.float32)) for P_, m_, *_ in getattr(W, "plots", []) if m_); tot = pl * .85; W.log["huertas_%"] = round(100 * pl / (W.land.sum() * CELL ** 2), 1)
    for j, (_, ix) in enumerate(Q):
        use = "cultivo" if tot < goal else "prado"
        if use == "cultivo" and (r.random() < .16 or any(np.linalg.norm(ix.mean(0)[::-1] * c - N["hub"]) < N["r"] * .75 for N in W.nuclei)): use = "prado"          # entre casas no se ara: prado
        if use == "cultivo": tot += len(ix) * 16
        elif j > len(Q) * .55 and r.random() < .75: continue
        F[ix[:, 0], ix[:, 1]] = j + 1; info[j + 1] = {"use": use, "tipo": cultivos.tipo(r, W, ix.mean(0)[::-1] * c, float(sl[ix[:, 0], ix[:, 1]].mean())), "ha": len(ix) * .0016}
    # separación entre parcelas: 3–5 m de linde
    big = cv2.resize(F.astype(np.float32), (W.n, W.n), interpolation=cv2.INTER_NEAREST).astype(np.int32); e = np.zeros(big.shape, bool); e[:-1] |= big[:-1] != big[1:]; e[1:] |= big[:-1] != big[1:]; e[:, :-1] |= big[:, :-1] != big[:, 1:]; e[:, 1:] |= big[:, :-1] != big[:, 1:]
    big[nd.distance_transform_edt(~e) * CELL < 3.2] = 0; W.fields = big; W.finfo = info; W.log["cultivo_%"] = round(100 * float(np.isin(big, [k for k, v in info.items() if v["use"] == "cultivo"]).sum() / W.land.sum()), 1); W.log["parcelas"] = len(info)


def borders(W):
    """Lindes: muro, valla, seto, hilera de árboles o nada, a pocos metros por fuera del cultivo."""
    S = W.site; r = rng(W.cfg, "lindes"); used = np.zeros((W.n // 2 + 2,) * 2, np.uint8); ob = nd.find_objects(W.fields)
    for i, s in enumerate(ob):
        if s is None or i + 1 not in W.finfo: continue
        o = np.array([s[1].start, s[0].start]); M = np.pad((W.fields[s] == i + 1).astype(np.uint8), 8); M = cv2.dilate(M, np.ones((5, 5), np.uint8)); C, _ = cv2.findContours(M, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); C = max(C, key=len); C = cv2.approxPolyDP(C, 4., True)[:, 0] + o - 8; C = C * CELL; stone = acento.linde(S, C.mean(0), str(r.choice(LINDES[1], p=LINDES[2]))); modo = ["muro", "seto", "hilera", "mixto", ""]; pl = np.array(LINDES[0]) / sum(LINDES[0]); kf = r.choice(modo, p=pl)          # cada finca se cierra a su manera: un lado suelto de muro no cierra nada
        for a, b in zip(C, np.roll(C, -1, 0)):
            L = np.linalg.norm(b - a); 
            if L < 16: continue
            n = max(2, int(L / 4)); q = a + (b - a) * np.linspace(0, 1, n)[:, None]; u = np.clip((q / 4).astype(int), 0, used.shape[0] - 1); prev = used[u[:, 1], u[:, 0]] > 0; cv2.line(used, tuple(int(v) for v in u[0]), tuple(int(v) for v in u[-1]), 1, 3)
            if prev.mean() > .4: continue
            ok = near(W.keep_d, q) >= 3
            if not ok.all():                                   # se corta donde estorba y sigue; no se pierde el lado entero
                z_, m_ = nd.label(ok); t_ = np.bincount(z_.ravel())[1:] if m_ else np.zeros(1); j_ = np.nonzero(z_ == t_.argmax() + 1)[0] if m_ else []
                if len(j_) < 4: continue
                a, b = q[j_[0]], q[j_[-1]]; L = np.linalg.norm(b - a)
                if L < 14: continue
            k = kf if r.random() < (.88 if kf else .7) else r.choice(modo, p=pl)
            u = (b - a) / L; nn_ = np.array([-u[1], u[0]]); M_ = C.mean(0); nn_ = nn_ if (a - M_) @ nn_ > 0 else -nn_
            if k in ("muro", "mixto"):
                g = [(float(s_), 4.4, GATE.get(str(stone))) for s_ in ((L * r.uniform(.3, .7),) if L > 45 else ())]
                for p_, w_ in chain(S, a, b, str(stone), g, par=4.): W.wear.append((p_ - nn_ * 5, p_ + nn_ * 5, 2.4))
            if k in ("seto", "mixto"): row(W, a, b, 2.6 if k == "seto" else 5, FLORA["linde"], "Arbustos", .5 if k == "seto" else .35, r, .25, nn_ * (1.1 if k == "mixto" else 0))
            if k in ("seto", "hilera", "mixto"): row(W, a, b, 9 if k == "hilera" else 24, HEDGE[int(r.integers(len(HEDGE)))], "Árboles", .8, r, .12, nn_ * (1.6 if k == "mixto" else .4))


HEDGE = [["t_betula_pendula_2s", "t_betula_pendula_3f"], ["t_carpinus_betulus_2s", "t_carpinus_betulus_3f"], ["t_sorbus_aucuparia_2s"], ["t_malus_domestica_2s"], ["t_carpinus_betulus_3s", "t_betula_pendula_3s"]]


def row(W, a, b, step, names, layer, jit, r, gap=.1, off=0.):
    L = np.linalg.norm(b - a); n = int(L / step)
    if n < 1: return
    q = a + (b - a) * ((np.arange(n) + r.uniform(.1, .9, n)) / n)[:, None] + r.normal(0, jit / 1.7, (n, 2)) + off; q = q[(near(W.road_d, q) > near(W.road_w, q) + 2.4) & (near(W.H, q) > W.alto(1.6)) & (near(W.river_d, q) > 5) & ~near(W.site.occ, q).astype(bool) & (nd.gaussian_filter1d(r.random(n), 1.5) > gap)]
    names = [x for x in names if has(x)]
    if names: [W.site.spot(layer, str(r.choice(names)), *p, r.uniform(0, 360), s, road=2., tilt=False) for p, s in zip(q, scales(len(q), r))]


# ---------------------------------------------------------------- bosque
RIBERENOS = ("chopera", "ribera", "saucedal")


def forest(W):
    cfg = W.cfg; r = rng(cfg, "bosque"); c = 4.; H = W.H[::2, ::2]; land = H > 0; n = H.shape; crop = nd.distance_transform_edt(~(np.isin(W.fields, list(W.finfo)))[::2, ::2]) * c
    from . import militar
    bad = militar.huellas(W, 6., True)[::2, ::2] | (W.keep_d[::2, ::2] < 9 + 9 * smooth01(noise(n, c, 120, r, 2) + .5)) | (H < W.alto(2.4)) | (W.road_d[::2, ::2] < W.road_w[::2, ::2] + 3.2) | (W.river_d[::2, ::2] < 7) | (crop < 6 + 8 * smooth01(noise(n, c, 90, r, 2) + .3))
    town = np.zeros(n); [np.maximum(town, smooth01(1 - np.hypot(*(np.indices(n)[::-1] * c - q["p"][:, None, None])) / (q["r"] * 1.7)), out=town) for q in W.nuclei]
    s = noise(n, c, 950, r, 3., 130) + .30 * noise(n, c, 190, r, 2.4, 22) - 1.5 * float((W.ent.get("carácter") or {}).get("orla", 1.)) * town + FLORA.get("bosque_agua", 0) * np.exp(-W.river_d[::2, ::2] / 100); s = s + (umbria(W, H, c) if FLORA.get("altura") else 0); ok = land & ~bad; f = cfg.forest * land.sum() / max(1, ok.sum()); M = ok & (s > np.quantile(s[ok], 1 - min(.94, f)))
    lab, m = nd.label(M); sz = np.bincount(lab.ravel()); M &= sz[lab] * 16 > 2600; lab, m = nd.label(~M & ok); sz = np.bincount(lab.ravel()); M |= (lab > 0) & (sz[lab] * 16 < 1200)
    W.log["bosque_%"] = round(100 * float(M.sum() / land.sum()), 1); big = cv2.resize(M.astype(np.float32), (W.n, W.n), interpolation=cv2.INTER_LINEAR) > .5; big &= (W.road_d > W.road_w + 2.6) & (W.keep_d > 3); W.forest = big; din = nd.distance_transform_edt(big).astype(np.float32) * CELL
    # rodales de 64–150 m: teselas de Voronoi deformadas; el tipo se hereda de la comarca
    g = 104.; m = int(cfg.size / g) + 3; sd = (np.stack(np.meshgrid(np.arange(m), np.arange(m)), -1).reshape(-1, 2) + r.uniform(-.1, 1.1, (m * m, 2)) - 1) * g; kinds = list(RECETAS); G_ = [RECETAS[k] if isinstance(RECETAS[k], list) else [RECETAS[k]] for k in kinds]; hab = [HABITAT.get(k, (0, 0, 0, 0)) for k in kinds]; z_ = near(W.H, sd) / max(cfg.relief, 1.) - .35, np.exp(-near(W.river_d, sd) / 70), np.exp(-near(W.sea_d, sd) / 160) if cfg.sea_side else np.zeros(len(sd))
    reg = [noise(n, c, 1500, r, 3., 300) + b[3] for b in hab]; v = np.stack([bil(q, sd, c) + b[0] * z_[0] + b[1] * z_[1] + b[2] * z_[2] for q, b in zip(reg, hab)]) + r.normal(0, .42, (len(kinds), len(sd)))
    lejos = near(W.river_d, sd) > 130
    for q in getattr(W, "lakes", []): z__, x__ = np.nonzero(q["m"]); lejos &= cKDTree((np.c_[x__, z__] + np.asarray(q["o"])) * CELL).query(sd)[0] > 90
    v[[k in RIBERENOS for k in kinds]] -= 6. * lejos          # chopos y sauces no crecen en una ladera seca
    kd = np.argmax(v, 0); rc = np.array([int(r.integers(len(G_[k]))) for k in kd]); propia = isinstance(G_[0][0], dict)
    dens = r.lognormal(0, .22, len(sd)); age = r.random(len(sd)); ed = monte.edades(age); ix = np.indices((W.n // 2 + 1,) * 2)[::-1] * c; wx = np.stack([noise(n, c, 130, r, 2.4, 14) * 13 for _ in range(2)]); st = cKDTree(sd).query((ix + wx).reshape(2, -1).T, workers=4)[1].reshape(n); W.stand = st; W.stand_kind = kd
    R = {k: [recipe(x) for x in v] for k, v in zip(kinds, G_)}; F = [noise(n, c, 60, r, 1.6, 9) for _ in range(6)]; B = par("borde_real_bosque_ha[0,2,4,6,8,12,16,24,32,48-80m]"); clump = np.clip(1 + .5 * cv2.resize(noise(n, c, 45, r, 1.8, 7), (W.n, W.n)), .15, 2.2); sB = cv2.resize(st.astype(np.float32), (W.n, W.n), interpolation=cv2.INTER_NEAREST).astype(np.int32); old = []; W.trees = []
    glade = cv2.resize(noise(n, c, 170, r, 2.6, 26), (W.n, W.n)); glade = 1 - .93 * smooth01((glade - 1.75) / .35)
    base = {q: np.array([sum(d for _, d in R[kinds[k]][j][q]) for k, j in zip(kd, rc)]) for q in ("grande", "joven", "arbusto", "resto", "roca")}
    for q, rad, layer in (("grande", (1.9, 3.6), "Árboles"), ("joven", (1.45, 2.3), "Árboles"), ("arbusto", (1.2, 2.), "Arbustos"), ("resto", (1.6, 2.6), "Restos"), ("roca", (2., 3.), "Rocas")):
        prof = np.array(B[q], float) if q in B else np.full(10, 1.); inner = prof[-3:].mean(); ref = np.median(base[q][base[q] > 0]) if (base[q] > 0).any() else 1.; rel = np.clip(base[q] / ref, .45, 1.9) if not propia else base[q] / max(inner, 1e-6)          # las recetas propias dan pies por hectárea absolutos
        if q == "roca": lam = np.where(big, np.minimum(base[q], 40)[sB] * .55, 0)
        else:
            e = np.interp(din, BORDE_X, prof); stand = rel[sB] * dens[sB] * (np.array(monte.DENSIDAD[q])[ed][sB] if not propia or q != "roca" else 1.); w = smooth01((din - 4) / 14); lam = e * (1 - w + w * stand) * clump * glade * big * (1.12 if q != "arbusto" else 1.3)
        p = sample(lam, r); p = p[(p > 3).all(1) & (p < cfg.size - 3).all(1)]; p = p[(near(W.road_d, p) > near(W.road_w, p) + (2.2 if q == "grande" else 1.3)) & (near(W.H, p) > W.alto(1.8))]; rr = r.uniform(*rad, len(p)); p = thin(p, rr, [(x, y * .75) for x, y in old], r); old.append((p, {"grande": 1.9, "joven": 1.45, "arbusto": 1.35, "resto": 1.2, "roca": 1.}[q])); k = near(st, p, c); sc = scales(len(p), r) * monte.tallas(q, ed[k], r); U = np.stack([near(f_, p, c) for f_ in F]); yaw = r.uniform(0, 360, len(p)); names = np.empty(len(p), object)
        for s_ in np.unique(k):                              # dentro del rodal, corrillos de 10 a 20 m de la misma especie
            i = np.nonzero(k == s_)[0]; T = R[kinds[kd[s_]]][rc[s_]][q] or [("GraniteStone_01", 1.)]; w = np.log([d for _, d in T]); sp = [hash_(x) for x, _ in T]; g_ = -np.log(-np.log(r.random((len(T), len(i))) + 1e-12)); names[i] = np.array([x for x, _ in T], object)[np.argmax(w[:, None] + g_ + 1.35 * U[sp][:, i], 0)]
        [W.add(layer, a, b[0], b[1], y, z) for a, b, y, z in zip(names, p, yaw, sc)]; W.trees.append(p) if q in ("grande", "joven") else None
    monte.viste(W, st, ed, c)
    W.log["bosque_pies"] = {q: len(o[0]) for q, o in zip(("grande", "joven", "arbusto", "resto", "roca"), old)}


def umbria(W, H, c):
    """En la montaña el bosque se agarra a la ladera que no mira al sol y desaparece por encima de su límite."""
    g = nd.gaussian_filter(H, 5); gz, gx = np.gradient(g, c); return np.clip(-gz * 2.6, -1, 1) * .9 - 2.2 * smooth01((H - W.cfg.relief * .66) / (W.cfg.relief * .16)) - .5 * smooth01((W.cfg.relief * .10 - H) / (W.cfg.relief * .08))


def hash_(n):
    return sum(ord(c) for c in n.split("_")[1] if len(n.split("_")) > 1) % 6 if "_" in n else 0


def open_land(W):
    """Fuera del bosque: matorral en manchas, árboles sueltos en corrillos, ribera, carrizo y arboledas de carretera."""
    cfg = W.cfg; r = rng(cfg, "campo"); c = 4.; n = (W.n // 2 + 1,) * 2; crop = np.isin(W.fields, [k for k, v in W.finfo.items() if v["use"] == "cultivo"]); mead = (W.fields > 0) & ~crop; dF = nd.distance_transform_edt(~W.forest) * CELL; free = (W.H > W.alto(2)) & ~W.forest & (W.keep_d > 4) & (W.road_d > W.road_w + 2.5) & (W.river_d > 4) & (nd.distance_transform_edt(~crop) * CELL > 4); up = lambda a: cv2.resize(a, (W.n, W.n))
    old = [(np.vstack(W.trees), 2.2)]; b = noise(n, c, 330, r, 2.6, 24); br = up(smooth01((b - .75) / .7)) * ~mead + .10 * np.exp(-dF / 9); ty = up(noise(n, c, 700, r, 3, 90)); q = np.digitize(ty, [-.7, 0, .6, 1.2]); fine = up(np.exp(.75 * noise(n, c, 50, r, 1.7, 7)))
    for j in range(5):
        T = recipe(MATORRAL[j % len(MATORRAL)])
        for cl, layer in (("arbusto", "Arbustos"), ("joven", "Árboles"), ("grande", "Árboles"), ("roca", "Rocas")):
            if not T[cl]: continue
            w = np.array([d for _, d in T[cl]]); p = sample(np.where(free & (q == j), min(w.sum(), 170) * FLORA["matorral"] * br * fine, 0), r); p = thin(p, r.uniform(1.2, 2.2, len(p)), old, r); nm = r.choice([x for x, _ in T[cl]], len(p), p=w / w.sum()); [W.add(layer, str(a), *z, r.uniform(0, 360), s) for a, z, s in zip(nm, p, scales(len(p), r))]; old.append((p, 1.4)); W.trees.append(p) if cl == "grande" else None
    # árboles sueltos: corrillos de 1 a 6 pies
    sd = sample(np.where(free, 1.9 * FLORA["sueltos"] * (1 + 1.6 * mead), 0) * np.exp(.8 * up(noise(n, c, 420, r, 2.4))), r); P, N = [], []; ph = np.array([.28, .3, .16, .08, .18])[:len(HEDGE)]; ph /= ph.sum()
    for s in sd:
        t = HEDGE[int(r.choice(len(HEDGE), p=ph))]; k = 1 + int(r.geometric(.42)); q_ = s + r.normal(0, 4.8, (k, 2)); P += list(q_); N += [str(r.choice(t)) for _ in range(k)]
    P = np.array(P).reshape(-1, 2); ok = near(free, P) & (cKDTree(np.vstack([o for o, _ in old])).query(P)[0] > 3); [W.add("Árboles", N[i], *P[i], r.uniform(0, 360), s) for i, s in zip(np.nonzero(ok)[0], scales(int(ok.sum()), r))]; W.trees.append(P[ok]); old.append((P[ok], 2.)); W.log["sueltos"] = int(ok.sum())
    # ribera: perfil medido por distancia al cauce
    fr = (W.H > .8) & (W.keep_d > 3) & (W.road_d > W.road_w + 2.4); x = np.array([0, 4, 8, 12, 20, 35, 48.]); tp = np.array([0, 25, 76, 88, 70, 30, 0.]); bp = np.array([0, 70, 90, 88, 60, 25, 0.]); patch = up(np.clip(.75 + .75 * noise(n, c, 110, r, 2., 12), 0, 2.2)); far = np.where(W.forest, .25, 1.) * ~crop
    for prof, names, layer, rad in ((tp * FLORA["k_ribera"], FLORA["ribera_a"], "Árboles", 3.), (bp * FLORA["k_ribera"], FLORA["ribera_b"], "Arbustos", 1.8)):
        names = [a for a in names if has(a)]; p = thin(P_ := sample(np.interp(W.river_d, x, prof, right=0) * patch * far * fr, r), np.full(len(P_), rad), old, r); [W.add(layer, str(r.choice(names)), *z, r.uniform(0, 360), s) for z, s in zip(p, scales(len(p), r))]; old.append((p, 1.5)); W.trees.append(p) if layer == "Árboles" else None
    s = slope_deg(nd.gaussian_filter(W.H, 4)); reed = (W.river_d > 1.6) & (W.river_d < 7) & (s < 9) & (W.H > .1) & up(noise(n, c, 90, r, 2)).__gt__(.35) & (W.road_d > W.road_w + 3); p = thin(P_ := sample(reed * 520. * min(1., .4 + .6 * FLORA["k_ribera"]), r), np.full(len(P_), 1.5), old[-2:], r); nm = [a for a in FLORA["carrizo"] if has(a)]; [W.add("Arbustos", str(r.choice(nm)), *z, r.uniform(0, 360), r.uniform(.75, 1.1)) for z in p]
    # arboledas junto a la carretera en campo abierto
    for L in W.roads:
        if L.kind not in ("asfalto", "tierra") or len(L.p) < 60: continue
        t = tangents(L.p); nn = np.c_[-t[:, 1], t[:, 0]]; i = int(r.integers(5, 40)); 
        while i < len(L.p) - 20:
            m = int(r.integers(20, 70)); j = min(len(L.p) - 6, i + m)
            if r.random() < (.30 if L.kind == "asfalto" else .15):
                nm = HEDGE[int(r.choice([0, 1, 3, 4])) % len(HEDGE)]; both = r.random() < .5; stp = int(r.integers(2, 4)); jj = np.arange(i, j, stp); o = SPEC[L.kind][1] + r.uniform(3.2, 5.5)
                for sd_ in ((-1, 1) if both else (int(r.choice([-1, 1])),)):
                    q_ = L.p[jj] + nn[jj] * sd_ * o + r.normal(0, .5, (len(jj), 2)); g = near(fr, q_) & ~near(W.forest, q_) & (near(W.keep_d, q_) > 8) & (near(W.road_d, q_) > near(W.road_w, q_) + 2.2) & (near(W.river_d, q_) > 12) & (r.random(len(q_)) > .12); [W.add("Árboles", str(nm[0] if r.random() < .8 else nm[-1]), *z, r.uniform(0, 360), v) for z, v in zip(q_[g], scales(int(g.sum()), r))]; W.trees.append(q_[g])
            i = j + int(r.integers(20, 90))
    # balas de heno en prados segados
    for k, v in W.finfo.items():
        if v["use"] == "prado" and v["ha"] > .6 and r.random() < FLORA["heno"]:
            z, x_ = np.nonzero(W.fields == k); a = r.uniform(0, np.pi); R2 = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); q0 = np.array([x_.mean(), z.mean()]) * CELL; g = (np.stack(np.meshgrid(np.arange(-12, 13) * 17., np.arange(-12, 13) * 12.), -1).reshape(-1, 2) + r.normal(0, 1.6, (625, 2))) @ R2 + q0; g = g[(near(W.fields, g) == k) & (r.random(len(g)) < .55) & (g > 5).all(1) & (g < cfg.size - 5).all(1)]; [W.site.spot("Monte", "HayBale_01", *z_, np.degrees(a) + r.normal(0, 25), road=2.) for z_ in g[:40]]


# ---------------------------------------------------------------- superficies
@njit(parallel=True, cache=True)
def mix(S):
    """Mezcla «encima de»: el peso final de cada capa es el suyo por lo que dejan ver las que se pintan después."""
    L, h, w = S.shape
    for z in prange(h):
        for x in range(w):
            rest = np.float32(1.)
            for i in range(L - 1, -1, -1): v = min(max(S[i, z, x], np.float32(0.)), np.float32(1.)); S[i, z, x] = v * rest; rest *= 1 - v
    return S


class Capas(list):
    """Las capas del suelo en el orden en que se pintan, a 32 bits. La que no llega a verse ni se guarda: en un mapa de 10 km cada una son cien megas."""

    def append(s, q):
        if q[1].max() >= .02: list.append(s, (q[0], np.array(q[1], np.float32)))

    def __iadd__(s, Q):
        for q in Q: s.append(q)
        return s


def mezcla(L, alto=256):
    """Mezcla las capas en su sitio, por franjas: el resultado es el de mezclarlas de una vez, sin tenerlas dos veces en memoria."""
    for z in range(0, len(L[0]), alto):
        for w, b in zip(L, mix(np.stack([w[z:z + alto] for w in L]))): w[z:z + alto] = b


def grande(b): return np.pad(np.repeat(np.repeat(b, 32, 0), 32, 1), ((0, 1), (0, 1)), mode="edge")          # de bloques a nodos


FAMILIA = (("Crop",), ("Forest",), ("Grass", "Mountain", "Heather", "Beach"), ("Dirt",), ("Pebbles", "Debris", "Rock", "SeaBed"), ("Asphalt", "Cobble", "Concrete"))
CERCANO = {0: (0, 3, 2, 1, 4, 5), 1: (1, 2, 3, 4, 0, 5), 2: (2, 1, 3, 4, 0, 5), 3: (3, 4, 2, 1, 0, 5), 4: (4, 3, 2, 1, 0, 5), 5: (5, 4, 3, 2, 1, 0)}          # todas, por orden: en un cantil sin hierba propia hereda la roca, no la nieve


def heirs(A, kb, tot, names, H):
    """Quita de A lo que no cabe en cada bloque y lo reparte; devuelve cuánto era. El peso de un material descartado en un bloque pasa al superviviente más parecido, no al que más abunde. La nieve y el fondo del mar solo los pone su regla: en tierra firme no heredan el sitio de otro suelo mientras quede alguno propio."""
    fam = np.array([next((i for i, f in enumerate(FAMILIA) if n.startswith(f)), 2) for n in names]); frio, mar = (np.array([any(x in n for x in q) for n in names]) for q in (("Nieve", "Nevada"), ("SeaBed",)))
    def elige(i, veto):
        best = np.full(tot.shape[1:], -1)
        for apto in (kb & ~veto[:, None, None], kb):
            for f in CERCANO[int(fam[i])]: c = np.where(apto & (fam == f)[:, None, None], tot, -1.); j = c.argmax(0); best = np.where((best < 0) & (c.max(0) >= 0), j, best)
        return grande(best)
    sobra = []; suma = 0.
    for i in range(len(names)): K = grande(kb[i]); D = A[i] * ~K; suma += float(D.sum(dtype=float)); z, x = np.nonzero(D > 1e-3); sobra.append((z, x, D[z, x])); A[i] *= K
    for i, (z, x, d) in enumerate(sobra):
        if not len(z): continue
        nv = frio & (not frio[i]); b = elige(i, nv); b = np.where(H > .3, elige(i, nv | mar), b) if mar.any() and not mar[i] else b; j = b[z, x]; q = j >= 0; np.add.at(A, (j[q], z[q], x[q]), d[q])
    return suma


def motas(V, minimo=6):
    """Una mancha de hojarasca de unos pocos metros no la deja ninguna arboleda: se la queda el suelo que la rodea."""
    H = [k for k in V if k.startswith("Forest")]; O = [k for k in V if k not in H]
    if not H or not O: return
    a, b = (reduce(np.maximum, [V[k] for k in q]) for q in (H, O)); lb, n = nd.label(a > b, np.ones((3, 3), int)); c = np.bincount(lb.ravel()); c[0] = minimo; z, x = np.nonzero(c[lb] < minimo)
    if not len(z): return
    q = np.stack([V[k][z, x] for k in O]).argmax(0); quita = np.zeros(len(z), np.float32)
    for k in H: quita += V[k][z, x] * .85; V[k][z, x] *= .15
    for i, k in enumerate(O): m = q == i; V[k][z[m], x[m]] += quita[m]


def nevado(W):
    """Cuánta nieve hay alrededor, a escala de 30 m."""
    return nd.gaussian_filter(np.asarray(W.nieve, np.float32), 15.) if getattr(W, "nieve", None) is not None else np.zeros(W.H.shape, np.float32)


def surfaces(W):
    """Pesos por material a 2 m. Como mucho cinco materiales por bloque de 64 m, el límite del formato con 8 bits por material."""
    W.paved = [*getattr(W, "paved", []), *aceras.cuñas(W), *encuentros.esquinas(W)]; W.paved += aceras.remata(W)          # el arco de los remates de acera da a pavimento, no a tierra
    cfg = W.cfg; r = rng(cfg, "superficies"); c = 4.; N = W.n; n = (N // 2 + 1,) * 2; up = lambda a: cv2.resize(np.asarray(a, np.float32), (N, N)); s = slope_deg(nd.gaussian_filter(W.H, 1.2)); H = W.H; fine = up(noise(n, c, 40, r, 1.6, 5)); mid = up(noise(n, c, 180, r, 2.2, 15)); lay = Capas()     # (material, cobertura 0..1) pintadas en orden
    a = "_aut" if cfg.autumn else ""; g = up(noise(n, c, 620, r, 2.6, 40)); lay.append(("Grass_01" + a, np.ones((N, N), np.float32))); occ = nd.distance_transform_edt(W.built == 0) * CELL; pv = np.ones((N, N), np.uint8); [cv2.fillPoly(pv, [np.rint(np.asarray(q_) / CELL * 16).astype(np.int32)], 0, cv2.LINE_8, 4) for q_, _ in getattr(W, "paved", [])]; wild = smooth01((np.minimum(occ, nd.distance_transform_edt(pv) * CELL + 4) - 15 + 9 * mid) / 9)          # junto a casas y plazas la hierba está segada o pastada
    lay.append(("Grass_02" + a, smooth01((g + .35 * fine - .15) / .5) * wild)); lay.append(("Grass_03" + a, smooth01((-g + .35 * fine - .75) / .5) * wild))
    if cfg.relief > 300: lay.append(("MountainGrass_01" + a, smooth01((H - cfg.relief * .75 + 12 * mid) / 30) * (smooth01((nevado(W) - .06) / .14) if "Nevada" in str(W.ent["suelos"].get("MountainGrass_01")) else 1.)))          # la hierba escarchada rodea a los neveros; donde no hay ninguno, tundra
    tree = np.ones((N, N), bool); T = np.array([(q[1], q[2]) for q in W.items["Árboles"]], float).reshape(-1, 2) if W.items.get("Árboles") else np.vstack(W.trees); T = T[(T >= 0).all(1) & (T <= cfg.size).all(1)]; ij = np.rint(T / CELL).astype(int); tree[ij[:, 1], ij[:, 0]] = False; dt = nd.distance_transform_edt(tree).astype(np.float32) * CELL; W.tree_d = dt
    junta = nd.gaussian_filter((~tree).astype(np.float32), 4.) * 2 * np.pi * 16; corro = smooth01((junta - 1.5) / 1.6)          # la hojarasca es de la arboleda, no de cada pie suelto
    ff = np.interp(dt + 1.3 * fine, [0, 3, 5, 7, 10, 16], [1, .95, .8, .5, .17, 0]).astype(np.float32); ins = nd.gaussian_filter(W.forest.astype(np.float32), 2.2); kinds = list(RECETAS); kmap = cv2.resize(W.stand_kind[W.stand].astype(np.float32), (N, N), interpolation=cv2.INTER_NEAREST)
    for i, k in enumerate(kinds): lay.append((SUELO[k] + (a if SUELO[k] + a in catalog()["superficies"] else ""), nd.gaussian_filter(ff * np.where(W.forest | (ins > .1), .45 + .55 * ins, .4 * corro), .9) * nd.gaussian_filter((kmap == i).astype(np.float32), 1.6)))
    del wild, g, tree, junta, corro, ff, ins, kmap
    lay.append(("Debris_Rock_01", smooth01((s + 4.5 * mid + 2.5 * fine - 33) / 6) * .9)); lay.append(("Rock_01", smooth01((s + 4 * mid + 3 * fine - 38) / 6)))
    for tp in sorted({v["tipo"] for v in W.finfo.values() if v["use"] == "cultivo"} | set(W.btipo)):          # labor en parcelas y en bancales
        A_ = np.isin(W.fields, [k for k, v in W.finfo.items() if v["use"] == "cultivo" and v["tipo"] == tp]) | np.isin(W.banc, [i + 1 for i, t_ in enumerate(W.btipo) if t_ == tp]); lay.append((cultivos.LISTA[tp][0], nd.gaussian_filter(A_.astype(np.float32), .6)))
    if W.mota.any(): lay.append(("Grass_Humeda", nd.gaussian_filter(W.mota, .5) * 1.5))          # las motas del arrozal crían hierba
    if W.banc.any():                                           # ribazos: ni el talud ni el pie y la coronación del muro se labran
        pie = np.zeros((N, N), np.uint8); cv2.polylines(pie, [np.rint(q[0] / CELL * 16).astype(np.int32).reshape(-1, 1, 2) for q in getattr(W, "muros", []) or []], False, 1, 2, cv2.LINE_8, 4)
        lay.append(("Grass_02", np.maximum((W.banc > 0) * smooth01((slope_deg(W.H) - 17) / 7) * .9, 2.2 * nd.gaussian_filter(pie.astype(np.float32), .5))))
    llano = smooth01((19 - nd.minimum_filter(slope_deg(nd.gaussian_filter(H, .6)), 3)) / 5)          # un talud no se empiedra; el borde de un muelle sí
    raros = {q[1].lstrip("=") for q in W.paved} - set(catalog()["superficies"]) - set(suelos.PROPIOS)
    if raros: raise ValueError(f"suelo desconocido: {', '.join(sorted(raros))}")          # mejor aquí que un parche rojo en el juego
    for m_ in sorted(m_ for m_ in {q[1] for q in W.paved} if m_ != "Cobblestone_01_Wave" and m_[0] != "="):          # firmes del paseo del río
        A_ = np.zeros((N, N), np.uint8); [cv2.fillPoly(A_, [np.rint(P_ / CELL * 16).astype(np.int32)], 255, cv2.LINE_AA, 4) for P_, k_ in W.paved if k_ == m_]; lay.append((m_, nd.gaussian_filter(A_.astype(np.float32) / 255, .4) * .95 * llano))
    for m_ in sorted({q[1] for q in getattr(W, "plots", []) if q[1]}):          # suelo de cada huerta, con el borde ligeramente comido por la hierba
        A_ = np.zeros((N, N), np.uint8); [cv2.fillPoly(A_, [np.rint((P_ + (P_.mean(0) - P_) * .035) / CELL * 16).astype(np.int32)], 1, cv2.LINE_8, 4) for P_, k_, *_ in W.plots if k_ == m_]; lay.append((m_, nd.gaussian_filter(A_.astype(np.float32), .5) * np.clip(.93 + .1 * fine, .7, 1)))
    if W.brezo.any(): lay.append(("Heather_01" + a, W.brezo * smooth01((fine + 1.3) / 1.) * .95))
    if W.marisma.any(): lay.append(("Grass_Humeda", smooth01((W.marisma - .25) / .4))); lay.append(("Dirt_02", W.marisma * smooth01((.35 - H + .12 * fine) / .3) * .9))
    if W.mangle.any(): lay.append(("Dirt_02", smooth01((W.mangle - .1) / .3) * .85))
    [cv2.fillPoly(pv, [np.rint(np.asarray(F_["mundo"]) / CELL * 16).astype(np.int32)], 0, cv2.LINE_8, 4) for F_ in getattr(W, "reservas", []) if "mundo" in F_]          # ni playa en un muelle ni dunas en una base
    coast = nd.distance_transform_edt(H > .2) * CELL; seco_ = np.maximum(smooth01((nd.distance_transform_edt(pv) * CELL - 1.) / 3.), H < .1) * (1 - np.maximum(W.marisma, smooth01(W.mangle * 2)) * (H > -.1)); lay.append(("BeachGrass_01", smooth01((3.4 - H + .5 * fine) / 1.2) * smooth01((70 - coast) / 30) * (H > 0) * seco_)); lay.append(("Pebbles_01", smooth01((1.5 - H + .35 * fine) / .7) * smooth01((60 - coast) / 25) * seco_)); lay.append(("SeaBed_01", smooth01((.15 - H) / .5))); del coast, seco_, pv
    pie_ = np.zeros((N, N), np.uint8)          # el fondo marino trae sus algas: al pie de un muro treparían por la junta hasta el pavimento, así que allí queda en limo
    for B in getattr(W, "quays", []):
        for g in B.seg:
            if g["k"] in ("muelle", "plazuela", "mirador", "paseo") and not B.seco: x_ = np.arange(g["a"], min(g["b"], len(B.q) - 1), 1.); q_ = np.array([np.asarray(B.P(x, g["tw_"][int(x)])) - np.asarray(B.dir(x)) * 1. for x in x_]).reshape(-1, 2); cv2.polylines(pie_, [np.rint(q_ / CELL * 16).astype(np.int32)], False, 1, 4, cv2.LINE_8, 4)
    if pie_.any(): lay.append(("Dirt_02", (pie_ > 0) * smooth01((.6 - H) / .5)))
    bar = nd.gaussian_filter(W.bars.astype(np.float32) / 255, .8); lay.append(("Pebbles_02", bar * (W.river_d > 1) * .95)); lay.append(("Pebbles_02", smooth01((5.2 - W.river_d + .9 * fine) / 2.) * (H > -.4) * .95)); lay.append(("Dirt_02", smooth01((8.5 - W.river_d + 1.5 * fine) / 3.) * smooth01((mid + .2) / .5) * .5 * (H > .3)))
    dirtk = np.zeros((N, N), np.float32); dirtk = np.maximum(dirtk, smooth01((4.2 - occ + 1.6 * fine) / 3.) * .85)     # pisado junto a las paredes
    for L in W.roads:
        L.wear = {"asfalto": .55, "tierra": .95, "calle": .9, "pista forestal": .8, "sendero": .75}[L.kind]
    wear = nd.maximum_filter(raster_wear(W), 5); sh = W.road_d - W.road_w; dirtk = np.maximum(dirtk, wear * smooth01((1.1 - sh + .8 * fine) / 1.9))
    paths = np.zeros((N, N), np.uint8)
    for a_, b_, w_ in W.wear: cv2.line(paths, tuple(int(v) for v in np.rint(np.asarray(a_) / CELL * 16)), tuple(int(v) for v in np.rint(np.asarray(b_) / CELL * 16)), 255, max(1, int(round(w_ / CELL))), shift=4)          # paso de la cancela a la puerta y al garaje
    dirtk = np.maximum(dirtk, nd.gaussian_filter(paths.astype(np.float32) / 255, .45) * .9)
    for q in W.pois:
        if q["kind"] in ("granja", "cantera", "aserradero", "puesto militar", "polígono", "faro"):
            o = q["p"] + q["dir"] * {"granja": 24, "cantera": 26, "aserradero": 20, "polígono": 48}.get(q["kind"], 15); X = np.arange(N) * CELL; d = np.hypot(X[None] - o[0], X[:, None] - o[1]); dirtk = np.maximum(dirtk, smooth01(({"granja": 24, "cantera": 40, "aserradero": 24, "polígono": 46, "faro": 9}.get(q["kind"], 17) - d + 5 * fine + 5 * mid) / 9) * .85)
    if W.nieve.any(): lay.append(("Dirt_Nieve", W.nieve * (1 - .5 * smooth01((3.4 - dt) / 2.) * (W.nieve < .9)) * smooth01((W.river_d - 5.5) / 1.5) * smooth01((H - .5) / .6)))
    from . import obra
    mil = obra.firmes(W, fine, mid); duro = ("Asphalt_01", "Concrete_01"); lay += [q for q in mil if q[0] not in duro]
    lay.append(("Dirt_01", dirtk * (W.river_d > 6))); lay += [q for q in mil if q[0] in duro]
    if W.via: lay.append(("Dirt_02", smooth01((8.6 - W.rail_d + 1.2 * fine) / 2.6) * (W.river_d > 2) * .8)); lay.append(("Pebbles_02", smooth01((6. - W.rail_d + .5 * fine) / 1.6) * (W.river_d > 1)))          # balasto caído y cuneta
    for c_, R_, f_ in getattr(W, "pits", []): X = np.arange(N) * CELL; d = np.hypot(X[None] - c_[0], X[:, None] - c_[1]); lay.append(("Debris_Rock_01", smooth01((R_ + 12 - d + 3 * fine) / 5) * smooth01((.8 + .6 * mid + .5 * fine) / 1.2) * .9))
    if getattr(W, "embudos", None): from . import guerra; lay.append(("Dirt_02", guerra.tierra(W, fine) * .95))
    ind = np.zeros((N, N), np.uint8); [cv2.fillPoly(ind, [np.rint(corner_box(b, 7) / CELL).astype(np.int32)], 1) for b in W.buildings if b["type"] == "industrial"]; lay.append(("Concrete_01", nd.gaussian_filter(ind.astype(np.float32), .8) * .95))
    lay.append(("Rock_01", smooth01((nd.maximum_filter(H, 3) - nd.minimum_filter(H, 3) - 5.) / 1.5) * smooth01((sh - .4) / 1.2)))          # en un cantil no se sostiene otra cosa que la roca
    from .site import REAL
    for m_, ks in (("Dirt_01", ("sendero",)), ("Dirt_01", ("tierra", "pista forestal")), ("Asphalt_01", ("asfalto",))):          # bajo la calzada, un firme donde no brota nada, como en los mapas de referencia más cuidados
        A_ = np.zeros((N, N), np.uint8); [cv2.polylines(A_, [np.rint(q_ / CELL * 16).astype(np.int32)], False, 255, max(1, int(round(2 * REAL[L.kind] / CELL))), cv2.LINE_8, 4) for L in W.roads for q_ in encuentros.visible(L) if (getattr(L, "firme", L.kind) if L.kind == "calle" else L.kind) in ks]; lay.append((m_, nd.gaussian_filter(A_.astype(np.float32) / 255, .35) * .99))
    lay.append(("Dirt_01", (W.built > 0) * 1.))                # nada de hierba dentro de las casas
    emp = empedrado(W) * llano; lay.append(("Cobblestone_01_Wave", emp))
    fijo = {}
    for m_ in sorted({q[1] for q in W.paved if q[1][0] == "="}):          # «=»: el mismo pavimento que la calle, aunque el entorno cambie el de las orillas
        A_ = np.zeros((N * 4, N * 4), np.uint8); [cv2.fillPoly(A_, [np.rint((P_ / CELL * 4 + 1.5) * 16).astype(np.int32)], 255, cv2.LINE_8, 4) for P_, k_ in W.paved if k_ == m_]; w_ = np.clip(np.vstack([cv2.resize(A_[z * 4:(z + 256) * 4].astype(np.float32) / 255, (N, min(256, N - z)), interpolation=cv2.INTER_AREA) for z in range(0, N, 256)]) * 1.8, 0, .97) * llano; lay.append((m_, w_)); fijo[m_[1:]] = w_; del A_
    for L in W.roads:                                          # donde manda el adoquín no hay rodadas de barro: el camino muere al entrar en la plaza y sigue al otro lado
        if getattr(L, "firme", L.kind) in ("asfalto", "adoquín"): continue
        if L.kind != "calle": q = bil(emp, L.p) > .55; lb, m = nd.label(q); q &= np.r_[0, np.bincount(lb.ravel())[1:]][lb] > 3; e = nd.binary_erosion(q, border_value=1); L.tapada = e if e.sum() > 1 else np.zeros(len(L.p), bool)
        encuentros.retira(L, emp)
    I = [e for l in ("Plantas", "Arbustos") for e in W.items.get(l, []) if not e[8]]          # ni hierbajos en mitad de lo empedrado: solo al pie de un muro
    if I and emp.max() > .5:
        P = np.array([e[1:3] for e in I], float); m = np.nonzero(bil(emp, P) > .5)[0]; M = muros_vistos(W)
        G = [np.array(b["f"], float) for b in W.buildings if 4 * b["f"][4] * b["f"][5] > 260]          # un bloque tiene balcones: junto a su huella aún falta para la pared
        def bloque(p): return any(abs((p - g[:2]) @ g[2:4]) < g[4] + 2 and abs((p - g[:2]) @ [-g[3], g[2]]) < g[5] + 2 for g in G)
        if len(m): fuera = {id(I[i]) for i, d in zip(m, cKDTree(M).query(P[m])[0] if len(M) else np.full(len(m), 9.)) if d > .8 and (occ[tuple(np.rint(P[i][::-1] / CELL).astype(int))] > 1.5 or bloque(P[i]))}; W.log["matas_en_adoquín"] = len(fuera); [W.items.__setitem__(l, [e for e in W.items[l] if id(e) not in fuera]) for l in ("Plantas", "Arbustos") if l in W.items]
    sue = W.ent["suelos"]; lay = [((sue.get(k) or sue.get(k.removesuffix("_aut")) or k).lstrip("="), w) for k, w in lay]; mezcla([w for _, w in lay]); V = {}
    while lay: k, w = lay.pop(0); V[k] = V[k] + w if k in V else w
    motas(V)
    # tope de materiales por bloque
    names = list(V); m = (N - 1) // 32; tot = np.stack([cv2.resize(V[k][:-1, :-1], (m, m), interpolation=cv2.INTER_AREA) for k in names]); peso = np.array([4. if k.startswith(("Cobble", "Concrete", "Pebbles_02")) else 1. for k in names])[:, None, None]; rd_ = (sh < .2).astype(np.float32); via = np.stack([cv2.resize((V[k] * rd_)[:-1, :-1], (m, m), interpolation=cv2.INTER_AREA) for k in names]); cuña = np.stack([9. * (cv2.resize(fijo[k][:-1, :-1], (m, m), interpolation=cv2.INTER_AREA) > 5e-4) if k in fijo else np.zeros((m, m), np.float32) for k in names]); keep = np.argsort(np.argsort(-(tot * peso + 6 * via + cuña), 0), 0) < 5; keep &= (tot > .0015) | (tot == tot.max(0)); A = np.empty((len(names), N, N), np.float32)
    for i, k in enumerate(names): A[i] = V.pop(k)
    lost = sum(float(a_.sum(dtype=float)) for a_ in A); lost = heirs(A, keep, tot, names, H) / lost; z0 = A.sum(0) < .02; dm = grande(np.argmax(tot, 0)); A[dm[z0], *np.nonzero(z0)] = 1; A /= np.maximum(A.sum(0), 1e-6); W.surf = {k: (A[i] * 255 + .5).astype(np.uint8) for i, k in enumerate(names)}; W.surf_keep = {k: keep[i] for i, k in enumerate(names)}
    dom = np.argmax(A, 0); W.log["superficies_%"] = {k: round(100 * float(((dom == i) & W.land).sum() / W.land.sum()), 1) for i, k in enumerate(names)}; W.log["superficie_recortada_%"] = round(100 * lost, 2)


def muros_vistos(W, h=.5):
    """Puntos cada medio metro a lo largo de cada muro, valla o cancela."""
    Q = []
    for l in ("Cercados", "Contención", "Lindes"):
        for e in W.items.get(l, []):
            if e[8] == "sobre" or e[0][:2] in ("b_", "t_", "p_"): continue
            f = foot(e[0], *e[1:4], e[4]); u, a = (f[2:4], f[4]) if f[4] > f[5] else (np.array([-f[3], f[2]]), f[5]); t = np.linspace(-a, a, max(2, int(2 * a / h) + 1)); Q.append(f[:2] + np.asarray(u) * t[:, None])
    return np.vstack(Q) if Q else np.zeros((0, 2))


def empedrado(W, k=4):
    """Adoquín de plazas, atrios y orillas de calle, de 0 a 1. Crece desde lo pavimentado y se para en el primer muro: nunca pasa detrás ni rodea su punta."""
    from .encuentros import firme, visible
    from .site import REAL
    N = W.n; m = (N - 1) * k + 1; e = k / CELL; px = lambda p: np.rint(np.asarray(p)[:, :2] * e * 16).astype(np.int32); muro = np.zeros((m, m), np.uint8); M = muros_vistos(W); C = [L for L in W.roads if L.kind == "calle" and firme(L) != "tierra"]; S = [b for b in W.buildings if b["type"] == "servicios" and b["nuc"] >= 0 and W.nuclei[b["nuc"]]["size"] >= 40]; suelo = np.zeros((m, m), np.uint8); cruz = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    if len(M): ij = np.clip(np.rint(M * e).astype(int), 0, m - 1); muro[ij[:, 1], ij[:, 0]] = 1; muro = cv2.dilate(muro, np.ones((3, 3), np.uint8))
    def crece(sem, metros, libre):
        for _ in range(int(round(metros * e))): sem = cv2.dilate(sem, cruz) & libre | sem
        return sem
    calle = np.zeros((m, m), np.uint8); [cv2.polylines(calle, [px(q)], False, 1, max(1, int(round(2 * REAL["calle"] * e))), cv2.LINE_8, 4) for L in C for q in visible(L)]; atrio = np.zeros((m, m), np.uint8); [cv2.fillPoly(atrio, [px(corner_box(b, 0))], 1, cv2.LINE_8, 4) for b in S]
    [cv2.fillPoly(suelo, [px(q)], 1, cv2.LINE_8, 4) for q, m_ in getattr(W, "paved", []) if m_ == "Cobblestone_01_Wave"]; F = []; g = int(round(4. * e)) + 4
    for z in range(0, N, 256):                                 # por franjas, con el margen de lo que puede crecer
        a, b = z * k, min((z + 256) * k, m); a0 = max(a - g, 0); w = slice(a0, min(b + g, m)); libre = 1 - muro[w]; out = suelo[w] | crece(calle[w], 1.25, libre) | crece(atrio[w], 4., libre)
        n = slice(a - a0, b - a0, k); F.append(cv2.blur(out.astype(np.float32), (k - 1, k - 1))[n, ::k] * np.where(out[n, ::k] > 0, .98, .3))          # el nodo que cae detrás del muro apenas tiñe
    return np.vstack(F)


def raster_wear(W):
    A = np.zeros(W.H.shape, np.float32)
    for L in W.roads:
        q = np.rint(L.p / CELL).astype(int); A[np.clip(q[:, 1], 0, W.n - 1), np.clip(q[:, 0], 0, W.n - 1)] = L.wear
    return A


def corner_box(b, m):
    from .site import corners
    return corners(b["pf"], b["x"], b["z"], b["yaw"], m)


def palmeras(W):
    """Una palmera se tumba buscando la luz, y la luz está sobre el agua. En una calle se plantan derechas."""
    T = W.items.get("Árboles", []); V = {n: vence(n) for n in {e[0] for e in T} if n.lower().startswith("palm") and pf(n).get("bb")}; ang = {n: float(np.hypot(*v[:2]) / v[2]) for n, v in V.items()}
    rec = sorted(n for n in V if ang[n] < .12 and V[n][2] > 10); I = [i for i, e in enumerate(T) if ang.get(e[0], 0) > .2]
    if not I or not rec: return
    r = rng(W.cfg, "palmeras"); P = np.array([T[i][1:3] for i in I], float); D = np.minimum(np.minimum(W.agua_d, W.sea_d), 80.); g = np.stack([bil(D, P + [4., 0]) - bil(D, P - [4., 0]), bil(D, P + [0, 4.]) - bil(D, P - [0, 4.])], 1); agua = bil(D, P); calle = bil(W.road_d, P) - bil(W.road_w, P); z = bil(W.H, P); n = {"al agua": 0, "derecha": 0}
    if (M := [np.asarray(B.q, float)[:, :2] for B in getattr(W, "quays", []) if len(B.q)]): calle = np.minimum(calle, cKDTree(np.vstack(M)).query(P)[0] - 4)          # un muelle es calle: un tronco tumbado cortaría el paseo
    ocio = [(p, p.mean(0)) for p in getattr(W, "recreo", ())]; pisa = lambda C: any(np.linalg.norm(c - C[0]) < 60 and max(convex(p, q[None]) for q in C) > 0 for p, c in ocio)          # ni un tronco tumbado a la altura de la cabeza en un parque
    casa = nd.distance_transform_edt(W.built == 0) * CELL; sitio = [s["c"] for s in W.sites if s["used"]] or [np.zeros(2)]
    for q, i in enumerate(I):
        nm, x, y, yaw, sc, *resto = T[i]; ox, oz, h = V[nm]; L = float(np.hypot(ox, oz)) * sc; fuerte = ang[nm] > .5; orilla = agua[q] < 15 and np.linalg.norm(g[q]) > 1.5
        if orilla: yaw = float((aceras.bear_x(-g[q]) - aceras.bear_x((ox, oz)) + r.normal(0, 16)) % 360)
        d = rot(yaw) @ np.array([ox, oz]) * sc; t = np.linspace(.25, 1.15, 7)[:, None]; C = P[q] + d * t          # el tronco y la copa, vistos desde arriba
        cabe = bil(casa, C).min() > 3.5 and (bil(W.road_d, C) - bil(W.road_w, C)).min() > (1.5 if fuerte else -1.) and (not fuerte or (bil(W.H, C) < z[q] + h * sc * .8 * t[:, 0] - .5).all())
        if cabe and calle[q] > 9 and not pisa(C) and (orilla or not fuerte or r.random() < .4): T[i] = (nm, x, y, yaw, sc, *resto); n["al agua"] += int(orilla); continue
        j = int(np.argmin([np.hypot(*(P[q] - c)) for c in sitio])); T[i] = (rec[(j + len(nm)) % len(rec)] if calle[q] < 12 else str(r.choice(rec)), x, y, yaw, sc, *resto); n["derecha"] += 1          # un paseo se planta de una sola especie
    W.log["palmeras"] = n


def ladera(W):
    """Cuanto más empinado el suelo, menos árboles. Los que quedan se hunden lo que cae el terreno bajo su tronco."""
    from .ribera import malla
    r = rng(W.cfg, "ladera"); a = np.linspace(0, 2 * np.pi, 8, endpoint=False); n = {"retirados": 0, "hundidos": 0}
    for l, x, y, pie in (("Árboles", (38, 45, 52, 58, 64), (1., .8, .5, .22, 0.), .34), ("Arbustos", (44, 52, 60, 68), (1., .8, .35, 0.), .16)):
        T = W.items.get(l, [])
        if not T: continue
        P = np.array([e[1:3] for e in T], float); h = np.stack([malla(W.H, np.clip(P + .6 * np.array([np.cos(t), np.sin(t)]), .5, W.cfg.size - 2.5)) for t in a]); m = (h.max(0) - h.min(0)) / 1.2; g = np.degrees(np.arctan(m)); q = r.random(len(T)) < np.interp(g, x, y); s = np.array([e[4] for e in T], float); baja = np.where(g > 12, np.minimum(.75, pie * s * m), 0.)
        T[:] = [(*e[:5], e[5] - float(b), *e[6:]) if b else e for e, b, k in zip(T, baja, q) if k]; n["retirados"] += int((~q).sum()); n["hundidos"] += int((q & (baja > 0)).sum())
    W.log["ladera"] = n


def clear(W):
    W.log["pies_retirados"] = W.site.clear(("Árboles", "Restos", "Arbustos", "Rocas", "Plantas")); F = [(k, e) for k, I in W.items.items() for e in I if str(e[0]).startswith("LampStreet")]
    if len(F) > 1:                                             # dos farolas juntas alumbran lo mismo: sobra una
        mal = set()
        for i, j in sorted(cKDTree(np.array([(e[1], e[2]) for _, e in F], float)).query_pairs(6.5)):
            if i not in mal: mal.add(j)
        if (K := [e for e in W.items.get("Tendido", []) if str(e[0]).startswith("PowerLine")]): mal |= {int(i) for i in np.nonzero(cKDTree(np.array([(e[1], e[2]) for e in K], float)).query(np.array([(e[1], e[2]) for _, e in F], float))[0] < 6.)[0]}          # ni pegada a un poste del tendido
        ids = {id(F[j][1]) for j in mal}; W.log["farolas_retiradas"] = len(ids)
        for k in {F[j][0] for j in mal}: W.items[k][:] = [e for e in W.items[k] if id(e) not in ids]


def steps():
    """Fases del campo, en orden."""
    from . import calcas, detail, huertas, invierno, ladera as piedra, relieve, ribera, street
    from . import guerra
    return (guerra.embudos, cultivos.nieve, cultivos.bancales, huertas.build, fields, cultivos.arrozales, cultivos.parcelas, borders, ribera.banks, relieve.outcrops, invierno.paravientos, forest, open_land, costa.bajas, costa.brezal, detail.barriers, lots.sueltos, palmeras, ladera, clear, cultivos.manto, detail.wayleave, detail.rocks, ribera.despeja, street.airy, invierno.balizas, invierno.pelados, ferro.asentar, lots.reasienta, lots.recimenta, piedra.repasa, lots.asienta, lots.cose, lots.restos, surfaces, calcas.build)          # los asientos, con el terreno ya definitivo


def build(W):
    for f in steps(): f(W)
    W.log["elementos"] = {k: len(v) for k, v in W.items.items()}; return W
