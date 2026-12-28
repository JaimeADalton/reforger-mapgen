"""El campo habitado: caseríos, granjas y casas sueltas a pie de camino, cada una con su cercado, su acceso y su razón de estar ahí."""
import numpy as np
from scipy.spatial import cKDTree

from . import terrazas
from .core import azar, bil, has, near, rifa, suerte, tangents
from .identidad import CASAS
from .site import bear
from .solid import EDIFICIO, foot, quad, rot

H_ = lambda s: [n for n in s.split() if has(n)]
CASA = H_("FarmHouse_E_1L01 FarmHouse_E_1L01_Green FarmHouse_E_1L01_Wood FarmHouse_USSR_1L01 FarmHouse_USSR_1L01_Wood House_Village_E_1L02t House_Village_E_1I08t House_Village_E_1L03t House_Village_E_1I05s House_Mountain_E_1I01"); GRANERO = H_("Barn_E_01 Barn_E_01_old Barn_E_01_white Barn_E_02 Barn_E_03_open Barn_E_03_closed"); PAJAR = H_("Hayloft_E_01_wood Hayloft_E_01_metal Barn_E_02 Shed_02_big_V1 Shed_02_big_V2"); CUADRA = H_("CowShed_E_01_short CowShed_E_01_long Barn_E_03_open Barn_E_03_closed"); MENOR = H_("Shed_03_wide Shed_03 Shed_01 Shed_02_line Shed_02_square Garage_E_01 Shed_06_grey Shed_06_red Shed_06_blue Greenhouse_01"); SILO = H_("Silo_01 Silo_02_white Silo_02_blue_red Silo_02_red_yellow")


def farmyard(r):
    """Plantas de granja distintas: (edificio, x, z, giro, tipo) alrededor del patio. La entrada queda en −z."""
    c = lambda a: str(r.choice(a)); g = r.choice([-1, 1]); k = str(r.choice(["patio en U", "patio en L", "en hilera", "cerrada", "suelta", "ganadera", "quintería"], p=[.2, .2, .14, .13, .13, .11, .09])); casa = c([n for n in CASA if not terrazas.es(n)] or CASA)
    I = {"patio en U": [(casa, -22 * g, -4, 90 * g, "vivienda"), (c(GRANERO), 24 * g, 8, 0, "agrícola"), (c(PAJAR), 0, 31, 90, "agrícola"), (c(MENOR), 11 * g, -13, 0, "anexo")],
         "patio en L": [(casa, 0, 24, 180, "vivienda"), (c(CUADRA), 26 * g, 6, 0, "agrícola"), (c(MENOR), -15 * g, 8, 90, "anexo"), (c(MENOR), -19 * g, -9, 0, "anexo")],
         "en hilera": [(casa, -20 * g, 10, 180, "vivienda"), (c(PAJAR), 4 * g, 12, 90, "agrícola"), (c(GRANERO), 28 * g, 14, 90, "agrícola")],
         "cerrada": [(casa, 0, 28, 180, "vivienda"), (c(GRANERO), -25 * g, 8, 0, "agrícola"), (c(PAJAR), 24 * g, 9, 0, "agrícola"), (c(MENOR), -12 * g, -13, 90, "anexo"), (c(MENOR), 13 * g, -12, 90, "anexo")],
         "suelta": [(casa, 13 * g, 6, 180, "vivienda"), (c(PAJAR), -23 * g, 24, 60 * g, "agrícola"), (c(MENOR), 25 * g, 27, 20, "anexo"), (c(MENOR), -14 * g, -4, 90, "anexo")],
         "ganadera": [(c(["CowShed_E_01_long"] if has("CowShed_E_01_long") else CUADRA), 26 * g, 20, 0, "agrícola"), (c(CUADRA), -26 * g, 26, 0, "agrícola"), (casa, -19 * g, -9, 90 * g, "vivienda"), (c(GRANERO), 0, 44, 90, "agrícola")] + ([(c(SILO), 8 * g, 6, 0, "agrícola")] if SILO else []),
         "quintería": [(casa, 0, 16, 180, "vivienda"), (c(PAJAR), 23 * g, 17, 180, "agrícola"), (c(MENOR), -17 * g, 17, 180, "anexo")]}[k]
    s = r.uniform(.94, 1.16); return k, [(n, x * s, z * s, y, t) for n, x, z, y, t in I]


def hamlets(S):
    """Casas y caseríos a lo largo de los caminos. Se agrupan de una en una, a veces dos o tres, en rellanos cerca de tierra que se pueda labrar."""
    from .towns import street_house, unit
    W = S.W; P = np.array([n["p"] for n in W.nuclei]); R = np.array([n["r"] for n in W.nuclei]); km2 = float(W.land.mean()) * (W.cfg.size / 1000) ** 2; goal = int(round(W.cfg.scattered * km2)); C = []
    for L in W.roads:
        if L.kind == "sendero" or L.kind == "calle": continue
        for i in 4 + np.nonzero(suerte(L.p[4:-4], azar(W.cfg, "parajes")) < 1 / 3)[0] if len(L.p) > 8 else ():          # uno de cada tres puntos, siempre los mismos aunque al camino le cambie un cabo
            dn = (np.linalg.norm(P - L.p[i], axis=1) / R).min()
            if dn > 1.12: C.append((L, i, dn))
    if not C: return
    A = np.array([L.p[i] for L, i, _ in C]); sl = near(S.slope, A); q = np.exp(-(sl / 9.) ** 2) * np.array([{"asfalto": .8, "tierra": 1.2, "pista forestal": .75}[L.kind] for L, _, _ in C]) * np.array([1.3 if d < 3 else 1. for _, _, d in C]) * (near(W.river_d, A) > 18); done = []; fam = list(CASAS); n = 0; pal = None
    B = [b["f"][:2] for b in W.buildings if b["nuc"] < 0]; papeleta = suerte(A, azar(W.cfg, "caseríos"))          # cada paraje lleva su número: entra por orden, y que en otro valle falte sitio no lo cambia
    md = near(W.mil_d, A); deuda = 0; cerca = 1.
    for _ in range(goal * 9):
        if n >= goal and deuda: goal += deuda; deuda = 0; cerca = md < 650.          # el caserío que habría donde ahora hay una base se levanta en sus alrededores, no en el otro extremo del mapa
        if n >= goal: break
        T = np.array(done + B or [[-1e4, -1e4]]); d = cKDTree(T).query(A)[0]; w = q * cerca * np.clip((d - 70) / 160, 0, 1) ** .7
        if w.sum() <= 0: break
        j = rifa(w, papeleta); r = S.dado("caserío", A[j]); L, i, _ = C[j]; m = 1 + int(r.random() < .38) + int(r.random() < .14); side = int(r.choice([-1, 1])); pal = [str(x) for x in r.choice(CASAS[str(r.choice(fam))], 3, False)] + [str(r.choice(CASA))]; got = 0
        for c in range(m):
            for t in range(7):
                k = i + int(r.integers(-3, 4)) + c * int(r.integers(6, 12)) * (1 if i < len(L.p) / 2 else -1)
                if not 3 < k < len(L.p) - 4: continue
                nm = str(r.choice(pal))
                if terrazas.es(nm):                            # el conjunto en terraza tiene su propia manera de asentarse
                    s = terrazas.sitio(S, L, k, side if r.random() < .7 else -side, nm, float(r.uniform(1.5, 9)), r)
                    if s: b = terrazas.pone(S, nm, s); f_ = rot(s["yaw"]); unit(S, b, -f_[:, 1], f_[:, 0], L, oficio="conjunto", campo=True); done.append(np.array(b["f"][:2])); got += 1; break
                    continue
                h = street_house(S, L, k, side if r.random() < .7 else -side, nm, float(np.clip(r.lognormal(np.log(9), .5), 4.5, 24)), r, .3, slope=12)
                if h and near(S.occ, h[0] + h[5] * 16)[0] == 0: b = S.put(nm, *h[0], h[1], "vivienda", -1); unit(S, b, h[5], h[4], L, oficio="", campo=True); done.append(np.array(b["f"][:2])); got += 1; break
        q[j] = 0; k = 0 if got or md[j] > 60. or np.ndim(cerca) else m; deuda += k; n += got + k
    W.log["casas_sueltas"] = n


def barns(S, u, r):
    """La casa de campo trae detrás lo que da de comer: pajar, cuadra o cobertizo."""
    from .towns import annex
    for kinds, p in (([(a, 1.) for a in PAJAR + GRANERO[1:3]], .62), ([(a, 1.) for a in MENOR], .75), ([(a, 1.) for a in MENOR], .35)): annex(S, u, -1, p, kinds)


def mills(S):
    """El molino, donde el río va encajado y llega un camino."""
    W = S.W; nm = H_("WaterMill_01_old WaterMill_01"); M = next((L for L in W.rivers if L.main), None)
    if not nm or M is None: return
    from .towns import unit
    n = 0
    for i in 10 + np.argsort(suerte(M.p[10:-10], azar(W.cfg, "molinos"))):
        if n >= 1: break
        t = tangents(M.p)[i]
        for g in (-1, 1):
            o = np.array([-t[1], t[0]]) * g; b = foot(nm[0], 0, 0, 0); y = bear(-o); hd = max(b[4], b[5]); p = M.p[i] + o * (M.w[i] + 13.5 + hd)
            if (p < 60).any() or (p > W.cfg.size - 60).any() or not 6 < near(W.road_d, p)[0] < 70: continue
            if S.free(nm[0], *p, y, m=2, slope=16): b = S.put(nm[0], *p, y, "agrícola", -1); unit(S, b, o, t, None, oficio="", campo=True); n += 1; break
    W.log["molinos"] = n
