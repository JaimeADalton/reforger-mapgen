"""El bosque tiene edades.

Un monte de verdad no es la misma mezcla repetida en todas partes: hay repoblados tan cerrados que no se ve a diez metros, latizales de fustes rectos, monte maduro que deja
pasar la vista y rodales viejos donde los gigantes caen, abren un claro y en él rebrota todo. Cada rodal toma aquí su edad, y de ella salen lo espeso que es, el tamaño de sus
pies, cuánta madera muerta guarda y qué crece debajo. Al andar por el monte se pasa de un sitio a otro distinto, y eso orienta y sorprende."""
import re

import numpy as np
from scipy.spatial import cKDTree

from .core import has, near, noise, rng, smooth01
from .solid import box

EDAD = ("repoblado", "latizal", "maduro", "viejo"); CORTE = (.17, .40, .73)
DENSIDAD = {"grande": (.14, 1.2, 1., .62), "joven": (2.3, .9, .85, .7), "arbusto": (.55, .5, 1.05, 1.5), "resto": (.4, .6, 1., 2.2), "roca": (1., 1., 1., 1.2)}
TALLA = {"grande": ((.7, .9), (.74, .94), (.9, 1.08), (1.02, 1.26)), "joven": ((.6, 1.), (.75, 1.05), (.8, 1.1), (.55, 1.))}
# pies secos en su sitio y caídos, por especie
SECO = {"betula": "t_betula_pendula_2sd", "picea": "t_picea_abies_2d t_picea_abies_3d t_picea_abies_3d_high", "piceaabies": "t_picea_abies_2d t_picea_abies_3d", "pinus": "T_Pinus_sylvestris_3d", "carpinus": "t_carpinus_betulus_3d"}; SECO = {k: [n for n in v.split() if has(n)] for k, v in SECO.items()}
CAIDO = {"betula": "t_betula_pendula_stem_01 T_trunk_debris_04", "picea": "t_picea_abies_3d_fallen_mossy t_picea_abies_3d_fallen_mossy t_picea_abies_3d_fallen T_trunk_debris_01 T_trunk_debris_03", "pinus": "T_Pinus_sylvestris_3d_fallen T_Pinus_sylvestris_2d_fallen T_trunk_debris_01_dry T_trunk_debris_03_dry", "carpinus": "T_trunk_debris_01 T_trunk_debris_02 T_trunk_debris_03 T_trunk_debris_05"}; CAIDO["piceaabies"] = CAIDO["picea"]; CAIDO = {k: [n for n in v.split() if has(n)] for k, v in CAIDO.items()}
RETOÑO = {"betula": "t_betula_pendula_0 t_betula_pendula_1s", "picea": "t_picea_abies_0 t_picea_abies_1s", "piceaabies": "t_picea_abies_0 t_picea_abies_1s", "pinus": "t_pinus_sylvestris_1s t_pinus_sylvestris_0", "carpinus": "t_carpinus_betulus_0 t_carpinus_betulus_1f"}; RETOÑO = {k: [n for n in v.split() if has(n)] for k, v in RETOÑO.items()}
HELECHO = [n for n in ("c_dryopteris_filix-mas_01", "c_dryopteris_filix-mas_01", "c_pteridium_aquilinum_01") if has(n)]; ARANDANO = [n for n in ("c_vaccinium_myrtillus_01",) if has(n)]; REBROTE = [n for n in ("c_coppice_deciduous_small_01",) if has(n)]; ZARZA = [n for n in ("b_rubus_idaeus_0s", "b_rubus_idaeus_1s", "b_sambucus_nigra_0") if has(n)]
RAICES = [n for n in ("Roots_01_large", "Roots_01_medium") if has(n)]


def edades(age): return np.searchsorted(CORTE, age)


def especie(n): p = str(n).lower().split("_"); return p[1] if p[0] == "t" and len(p) > 1 else ""


def tallas(q, ed, r):
    T = TALLA.get(q)
    if T is None: return np.ones(len(ed))
    T = np.array(T)[ed]; return r.uniform(T[:, 0], T[:, 1]) if len(ed) else np.ones(0)


def tumba(S, n, p, y, sc, capa="Restos"):
    """Un tronco en el suelo, acostado sobre la pendiente que tiene debajo. Si queda como un puente sobre una hondonada gira hasta apoyarse; si no hay postura buena, ahí no cae."""
    if (np.asarray(p) < 16).any() or (np.asarray(p) > S.W.cfg.size - 16).any(): return False
    q = acuesta(S, n, p, y, sc, (0, 8, -8, 16, -16, 24, -24, 34, -34))
    if q is None: return False
    S.W.add(capa, n, *p, q[0], sc, dy=q[3], pitch=q[1], roll=q[2], tr=False); return True


def acuesta(S, n, p, y, sc, giros, tope=.1):
    """Rumbo, cabeceo, balanceo y cota con los que un tronco descansa en el suelo a todo lo largo, probando los giros por orden. None si en todos queda en vilo."""
    b1 = box(n)[1] * sc
    for g in giros:
        a, b, dy = S.seat(n, *p, y + g, sc)
        if max(abs(a), abs(b)) < 26 and dy - .06 + b1 < tope: return y + g, a, b, dy - .06
    return None


def viste(W, st, ed, c):
    """Lo que la edad deja en cada rodal: veteranos con su hueco, árboles secos en pie, gigantes caídos con su claro, y el sotobosque a manchas."""
    cfg, S = W.cfg, W.site; r = rng(cfg, "edades del monte"); A = W.items.get("Árboles", [])
    if not A: return
    P = np.array([q[1:3] for q in A], float); E = ed[near(st, P, c)]; sp = np.array([especie(q[0]) for q in A], object); alto = np.array([bool(re.search(r"_[23][a-z]*(_|$)", q[0])) for q in A]); fuera = np.zeros(len(A), bool); cambia = {}; t = cKDTree(P); dentro = near(W.forest, P).astype(bool); viento = r.uniform(0, 360); n = dict.fromkeys(("veteranos", "secos", "caídos", "retoños", "helecho", "arándano"), 0); u = r.random(len(A)); H, V = [], []
    # veteranos: en el monte viejo, unos pocos pies mandan y no dejan crecer nada a su alrededor
    for i in np.nonzero(dentro & alto & (((E == 3) & (u < .085)) | ((E == 2) & (u < .012))))[0]:
        if fuera[i]: continue
        q = A[i]; g = float(r.uniform(1.18, 1.38)); s = min(q[4] * g, 1.5); nm = q[0]
        if sp[i] == "pinus" and has("T_Pinus_sylvestris_02_Hero_3s") and r.random() < .22: nm, s = "T_Pinus_sylvestris_02_Hero_3s", float(r.uniform(.8, 1.))
        cambia[i] = (nm, *q[1:4], s, *q[5:]); J = [j for j in t.query_ball_point(P[i], 5.2) if j != i and j not in cambia]; fuera[J] = True; n["veteranos"] += 1
    # muertos en pie: uno de cada veinte en lo viejo, alguno en lo maduro
    for i in np.nonzero(dentro & alto & ~fuera & (r.random(len(A)) < np.array([0., .006, .014, .05])[E]))[0]:
        k = SECO.get(sp[i])
        if k and i not in cambia: q = A[i]; cambia[i] = (str(r.choice(k)), *q[1:4], float(r.uniform(.8, 1.05)), *q[5:]); n["secos"] += 1
    # caídos: el temporal los tumba casi todos hacia el mismo lado; se llevan por delante lo que tenían encima, enseñan la raíz y abren un claro donde rebrota el monte
    for i in np.nonzero(dentro & alto & ~fuera & (r.random(len(A)) < np.array([0., .003, .010, .036])[E]))[0]:
        k = CAIDO.get(sp[i])
        if not k or i in cambia: continue
        nm = str(r.choice(k)); y = viento + r.normal(0, 24) + (180 if r.random() < .1 else 0); p = P[i]; from_ = _tendido(nm, p, y); J = [j for j in t.query_ball_point(from_[0], from_[2] + 1.) if j not in cambia and abs((P[j] - from_[0]) @ from_[1]) < from_[2] + .5 and abs((P[j] - from_[0]) @ np.array([-from_[1][1], from_[1][0]])) < 1.5]
        if near(W.road_d, from_[0][None])[0] < near(W.road_w, from_[0][None])[0] + from_[2] + 2 or near(W.keep_d, from_[0][None])[0] < from_[2] + 5: continue
        if not tumba(S, nm, p, y, float(r.uniform(.85, 1.1))): continue
        fuera[J] = True; fuera[i] = True; n["caídos"] += 1; V.append((from_[0], from_[2]))
        if RAICES and from_[2] > 3.5 and r.random() < .6: z = from_[0] - from_[1] * (from_[2] + .4); tumba(S, str(r.choice(RAICES)), z, y + r.uniform(-30, 30), float(r.uniform(.7, 1.)))
        rt = RETOÑO.get(sp[i]) or []
        for _ in range(int(r.poisson(7)) if rt else 0):          # el claro se repuebla solo
            z = from_[0] + from_[1] * r.uniform(-1, 1) * from_[2] + r.normal(0, 3.4, 2)
            if near(W.keep_d, z[None])[0] > 4 and near(W.road_d, z[None])[0] > near(W.road_w, z[None])[0] + 2: W.add("Árboles", str(r.choice(rt)), *z, r.uniform(0, 360), float(r.uniform(.4, .8))); n["retoños"] += 1
    m = len(A) if len(A) == len(fuera) else len(fuera); W.items["Árboles"] = [cambia.get(i, q) for i, q in enumerate(A[:m]) if not fuera[i]] + list(A[m:]); W.trees = [np.array([q[1:3] for q in W.items["Árboles"]], float)]
    # el suelo del monte, a manchas: helecho en lo húmedo y umbrío, arándano bajo pino y abeto, rebrote bajo la hoja ancha, zarza en los claros
    N = W.H[::2, ::2].shape; f = W.forest[::2, ::2]; hum = np.exp(-W.river_d[::2, ::2] / 90.); a = noise(N, c, 74, r, 1.8, 7) + .9 * hum; b = noise(N, c, 60, r, 1.8, 7); e = ed[st]; coni = np.zeros(int(st.max()) + 1, bool); hoja = coni.copy(); k = near(st, P[dentro], c); con = np.isin(sp[dentro], ("picea", "piceaabies", "pinus")); num = np.bincount(k, minlength=len(coni)); coni = np.bincount(k, con, minlength=len(coni)) > .6 * np.maximum(num, 1); hoja = np.bincount(k, ~con, minlength=len(coni)) > .7 * np.maximum(num, 1); hay = num > 0
    from .cover import sample, thin
    for clave, L, lam, g, capa, talla in (("helecho", HELECHO, 620 * smooth01((a - .95) / .5) * np.array([.1, .45, 1., 1.25])[e], 1.05, "Plantas", (.8, 1.45)), ("arándano", ARANDANO, 560 * smooth01((b - .85) / .4) * coni[st] * np.array([.2, .7, 1., 1.])[e], .95, "Plantas", (.75, 1.25)), ("rebrote", REBROTE, 260 * smooth01((-b - .7) / .5) * hoja[st] * np.array([.3, .8, 1., 1.])[e], 1., "Plantas", (.8, 1.4))):
        if not L or not hay.any(): continue
        p = sample(lam * f, r, c); p = p[(p > 4).all(1) & (p < cfg.size - 4).all(1)]; p = p[near(W.forest, p).astype(bool) & (near(W.road_d, p) > near(W.road_w, p) + 1.2) & (near(W.keep_d, p) > 3) & (near(W.H, p) > W.alto(1.6))]; p = thin(p, np.full(len(p), g), [], r); n[clave] = len(p); y = r.uniform(0, 360, len(p)); s = r.uniform(*talla, len(p)); q = r.integers(0, len(L), len(p)); [W.add(capa, L[j], *z, v, w) for j, z, v, w in zip(q, p, y, s)]
    for z, l in V:                                             # al pie de lo caído, lo que busca luz y humedad
        for _ in range(int(r.poisson(2.2 * l ** .5))): L = ZARZA if r.random() < .3 else HELECHO; p = z + r.normal(0, .3 + l * .45, 2); L and near(W.keep_d, p[None])[0] > 3 and near(W.road_d, p[None])[0] > near(W.road_w, p[None])[0] + 1.4 and W.add("Arbustos" if L is ZARZA else "Plantas", str(r.choice(L)), *p, r.uniform(0, 360), float(r.uniform(.7, 1.2)))
    W.log["monte"] = {**n, **{a: round(float((e[f] == i).mean()), 2) for i, a in enumerate(EDAD)}} if f.any() else n


def _tendido(nm, p, y):
    """De un tronco caído: su centro en el suelo, su rumbo y su medio largo."""
    from .solid import foot
    f = foot(nm, *p, y); u = f[2:4] if f[4] >= f[5] else np.array([-f[3], f[2]]); return f[:2].copy(), np.array(u), float(max(f[4], f[5]))
