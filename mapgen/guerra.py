"""La comarca por la que ha pasado el frente: casas hundidas, embudos de artillería y vehículos quemados en la cuneta.

El daño no se reparte a voleo. Hay una línea, con sus quiebros, que pasa por uno de los pueblos; cerca de ella está casi todo destruido y a un kilómetro
apenas falta un tejado. Solo existe en las comarcas de carácter «frente»: en las demás nada de esto tira un dado."""
import re

import cv2
import numpy as np

from .core import CELL, has, near, rng, slope_deg, tangents
from .solid import box, quad, foot

CASAS = ("House_Ruin_1I01_V1", "House_Ruin_1I01_V2", "House_Ruin_1I01_V3", "House_Ruin_1I01_V6", "House_Ruin_2I01_V1", "House_Ruin_2I01_V2", "House_Ruin_2I01_V5", "House_Ruin_2I01_V6")
MADERA = ("House_Wooden_Ruin_1I01", "House_Wooden_Ruin_1I02")
CASCOTE = ("Debris_HouseVillage_01_Pile_V1", "Debris_HouseVillage_01_Pile_V2", "Debris_HouseVillage_01_Pile_V3", "HouseRuin_01_BrickPile_Small", "HouseRuin_01_BrickPile_Big", "HouseRuin_01_WoodPile")
QUEMADOS = {"US": ("M998_wreck_static", "M923A1_wreck_static", "M151A2_wreck_static", "M113_wreck_static", "LAV25_wreck_static"), "URSS": ("BTR70_wreck_static", "BRDM2_wreck_static", "Ural4320_wreck_static"), "FIA": ("S105_wreck_static", "S1203_wreck_static", "Ural4320_wreck_static")}
HUNDIDA = re.compile(r"^House_(Wooden_)?Ruin_|_Ruins$")


def grado(W): return float((W.ent.get("carácter") or {}).get("guerra", 0.))


def _linea(W):
    """Por dónde pasó: recta de lado a lado con quiebros suaves, clavada en un pueblo que no sea siempre el mayor."""
    if getattr(W, "frente", None) is None:
        r = rng(W.cfg, "frente"); m = W.cfg.size; w = np.array([N["size"] for N in W.nuclei], float) ** .5; o = np.asarray(W.nuclei[int(r.choice(len(w), p=w / w.sum()))]["p"], float) if len(w) else np.array([m / 2, m / 2]); a = r.uniform(0, np.pi); W.frente = (o, np.array([np.cos(a), np.sin(a)]), m * r.uniform(.02, .06), r.uniform(700, 1500), r.uniform(0, 6.28))
    return W.frente


def castigo(W, P):
    """De 0 a 1, cuánto le tocó a cada punto."""
    g = grado(W); P = np.atleast_2d(np.asarray(P, float))
    if g <= 0: return np.zeros(len(P))
    o, d, amp, onda, fase = _linea(W); q = P - o; s = q @ d; t = q @ np.array([-d[1], d[0]]) - amp * (np.sin(s / onda * 6.28 + fase) - np.sin(fase)); return g * (.07 + .93 * np.exp(-(t / (260. + .06 * W.cfg.size)) ** 2))


def hundida(W, name, p, r):
    """La casa que habría aquí, si le cayó encima: su propia ruina si existe, o la de una casa parecida. None si sigue en pie."""
    if grado(W) <= 0 or r.random() > .8 * castigo(W, p)[0]: return None
    m = re.match(r"^(House_[A-Z]_\d+_EP)\d", name); q = m and next((x for x in (m[0] + "_Ruins", m[1] + "1_Ruins") if has(x)), None)
    if q: return q
    P = [n for n in (MADERA if "ooden" in name or "Hut" in name or W.cfg.entorno in ("tropical", "sabana") else CASAS) if has(n)]; return str(r.choice(P)) if P else None


def derruida(name): return bool(HUNDIDA.search(name))


def cascotes(S):
    """Lo que falta de la casa está alrededor de la casa."""
    n = 0; P = [x for x in CASCOTE if has(x)]
    for b in [b for b in S.W.buildings if derruida(b["pf"])]:
        r = S.dado("cascotes", b["f"][:2]); f = b["f"]; u, v = np.array(f[2:4], float), np.array([-f[3], f[2]], float); k = 0
        for _ in range(14):
            if k >= 3 or not P: break
            s = r.integers(4); l = r.uniform(-1, 1); x = str(r.choice(P)); e = box(x); m = .45 * max(e[3] - e[0], e[5] - e[2]) + r.uniform(.2, 1.4); q = np.array(f[:2]) + (u * (f[4] + m) * (1 if s else -1) + v * f[5] * l if s < 2 else v * (f[5] + m) * (1 if s == 2 else -1) + u * f[4] * l)
            if S.spot("Restos", x, *q, r.uniform(0, 360), r.uniform(.75, 1.05)) is not None: k += 1
        n += k
    S.W.log["cascotes"] = n


def quemados(S):
    """Vehículos alcanzados en la carretera y apartados a la cuneta para que pase el siguiente. Nunca dentro de la calzada."""
    W = S.W
    if grado(W) <= 0: return
    b = W.mil or {}; bandos = [x for x in (b.get("bando"), b.get("otro")) if x in QUEMADOS] or ["FIA"]; n = 0; puestos = []
    for L in W.roads:
        if L.kind not in ("asfalto", "tierra") or len(L.p) < 16: continue
        t = tangents(L.p)
        for i in range(6, len(L.p) - 6, 14):
            p = L.p[i]; r = S.dado("quemado", p)
            if r.random() > .42 * castigo(W, p)[0] or any(np.linalg.norm(p - q) < 55 for q in puestos): continue
            V = [x for x in QUEMADOS[str(r.choice(bandos))] if has(x)]; lado = r.choice([-1, 1]); hechos = 0
            if not V: continue
            for j in range(1 + int(r.random() < .35) + int(r.random() < .15)):          # a veces cayó la columna entera
                h = min(i + j * int(r.integers(3, 5)), len(L.p) - 2); x = str(r.choice(V)); e = box(x); giro = r.normal(0, 16); w = .5 * (e[3] - e[0]) + .5 * (e[5] - e[2]) * abs(np.sin(np.radians(giro)))
                q = L.p[h] + np.array([-t[h][1], t[h][0]]) * lado * (S.half(L) + 1. + w + r.uniform(0, 1.8)); y = float(np.degrees(np.arctan2(*t[h]))) + giro + 180 * int(r.random() < .3)
                if float(np.ptp(near(W.H, quad(foot(x, *q, y))))) < 1.5 and S.spot("Restos", x, *q, y) is not None: hechos += 1
            if hechos: puestos.append(p); n += hechos
    W.log["quemados"] = n


def embudos(W):
    """Los embudos, en ráfagas: uno grande y otros a su alrededor, en el campo y en el monte. Ni en una calzada, ni bajo una casa, ni dentro de una base."""
    W.embudos = []
    if grado(W) <= 0: return
    S = W.site; r = rng(W.cfg, "embudos"); N = W.n; m = W.cfg.size; km2 = float(W.land.mean()) * (m / 1000) ** 2; P = r.uniform(60, m - 60, (int(620 * km2), 2)); c = castigo(W, P); P = P[r.random(len(P)) < c ** 1.6 * .16]; sl = slope_deg(cv2.GaussianBlur(W.H, (0, 0), 2)); W.built_d = cv2.distanceTransform((W.built == 0).astype(np.uint8), cv2.DIST_L2, 5) * CELL; D = np.zeros_like(W.H)
    for p in P:
        for j in range(int(r.integers(1, 6))):
            q = p + (r.normal(0, 15, 2) if j else 0.); R = float(r.uniform(3.4, 5.2) if j else r.uniform(4.4, 7.)); x, z = q / CELL
            if not (R * 3 < q[0] < m - R * 3 and R * 3 < q[1] < m - R * 3) or any(np.linalg.norm(q - e[0]) < .95 * (R + e[1]) for e in W.embudos[-60:]): continue
            at = lambda A: float(near(A, q[None])[0])
            if at(W.H) < 2.5 or at(sl) > 15 or at(W.road_d) - at(W.road_w) < 2.2 * R or at(W.river_d) < 22 or at(W.keep_d) < R + 6 or at(W.mil_d) < 30 or at(W.built_d) < R + 5: continue
            a, b = int(max(x - 9, 0)), int(max(z - 9, 0)); w = (slice(b, min(b + 20, N)), slice(a, min(a + 20, N)))
            zz, xx = np.mgrid[w]; d = np.hypot(xx * CELL - q[0], zz * CELL - q[1]) / R
            if (S.occ[w][d < 1.5] > 0).any(): continue
            h = R * r.uniform(.2, .29); D[w] += np.where(d < 1, -h * (1 - d ** 2), 0) + .16 * h * np.exp(-((d - 1.18) / .22) ** 2); S.occ[w][d < .95] = 1; W.embudos.append((q, R))
    W.H += D
    if getattr(W, "nat", None) is not None and W.nat.shape == D.shape: W.nat = W.nat + D
    W.log["embudos"] = len(W.embudos)


def tierra(W, fino):
    """La tierra que levantó cada embudo, más ancha que él y deshilachada."""
    A = np.zeros((W.n, W.n), np.float32)
    for q, R in getattr(W, "embudos", ()):
        a, b = (np.maximum(q / CELL - 10, 0)).astype(int); w = (slice(b, b + 21), slice(a, a + 21)); zz, xx = np.mgrid[w]; zz, xx = zz[: A[w].shape[0], : A[w].shape[1]], xx[: A[w].shape[0], : A[w].shape[1]]; d = np.hypot(xx * CELL - q[0], zz * CELL - q[1]) / R; A[w] = np.maximum(A[w], np.clip((1.75 + .3 * fino[w] - d) / .6, 0, 1))
    return A
