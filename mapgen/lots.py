"""Solares y cercados. Cada linde entre dos vecinos es una única recta y se traza una sola vez.

El solar nace como rectángulo paralelo a la casa y se recorta con la mediatriz del hueco que la separa de cada
vecino y con el borde de las vías. Los solares no pueden solaparse porque cada pareja comparte la misma recta."""
import re

import cv2
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from . import acento, umbral
from .core import azar, bil, has, pf, resample, tangents
from .solid import quad, apoyado, CERCA, CHOCA, CONTIENE, EDIFICIO, LOSA, OBJETO, PASO, POSTE, ROCA, SUELO, TRONCO, box, foot, kind, pen, quad as corners

quad_ = corners

L_ = lambda s: [n for n in s.split() if has(n)]
HUNDE = {"mudWall_01": .75, "mudWall_02": .75}          # tapias de adobe de tres metros: enterradas quedan a la altura de un hombre
STYLE = {"seto": L_("Carpinus_betulus_large_01"), "contención": L_("StoneRetainingWall_01_8m StoneRetainingWall_01_8m_V2 StoneRetainingWall_01_4m StoneRetainingWall_01_4m_V2"), "madera": L_("WoodenFence_01_8m WoodenFence_01_4m"), "tabla": L_("WoodenWall_02_8m_A WoodenWall_02_8m_B WoodenWall_02_4m_A WoodenWall_02_4m_B WoodenWall_02_2m"), "tabla verde": L_("WoodenWall_02_8m_A_green WoodenWall_02_8m_B_green WoodenWall_02_4m_A_green WoodenWall_02_4m_B_green WoodenWall_02_2m_green"),
         "estacas": L_("WoodenFence_04_8m WoodenFence_04_4m WoodenFence_04_2m"), "piedra": L_("StoneWall_02_4m_v1 StoneWall_02_4m_v2 StoneWall_02_4m_v3"), "ladrillo": L_("BrickWall_02_weathered_8m BrickWall_02_weathered_4m BrickWall_02_weathered_2m"), "tapia": L_("BrickWallOld_01_8m_A BrickWallOld_01_8m_B BrickWallOld_01_4m_A BrickWallOld_01_4m_B BrickWallOld_01_2m"), "tapia blanca": L_("BrickWallOld_01_white_8m_A BrickWallOld_01_white_8m_B BrickWallOld_01_white_4m_A BrickWallOld_01_white_4m_B BrickWallOld_01_white_2m"), "palos": L_("PoleFence_01_6m PoleFence_01_6m_A PoleFence_01_6m_B PoleFence_01_3m"),
         "malla": L_("NetFence_02_8m NetFence_02_4m NetFence_02_2m"), "chapa": L_("TinWall_01_6m_A_rusty TinWall_01_6m_B_rusty TinWall_01_6m_C_rusty TinWall_01_3m_rusty"), "hormigón": L_("ConcreteWall_01_6m_A ConcreteWall_01_6m_B ConcreteWall_01_3m"), "forja": L_("MetalFenceDecorative_E_02_6m_blue MetalFenceDecorative_E_02_3m_blue"), "industrial": L_("NetFence_04_8m NetFence_04_4m NetFence_04_2m"),
         "muro militar": L_("ConcreteWall_USSR_01_V1 ConcreteWall_USSR_01_V2 ConcreteWall_USSR_01_V3"), "muro militar camuflado": L_("ConcreteWall_01_camo_6m_A ConcreteWall_01_camo_3m"), "alambrada militar": L_("NetFence_USSR_01_6m_V1 NetFence_USSR_01_3m")}
STYLE.update({"tapia parda": L_("BrickWallOld_01_brown_8m_A BrickWallOld_01_brown_8m_B BrickWallOld_01_brown_4m_A BrickWallOld_01_brown_4m_B BrickWallOld_01_brown_2m"), "tapia vieja": L_("BrickWallOld_01_old_8m_A BrickWallOld_01_old_8m_B BrickWallOld_01_old_4m_A BrickWallOld_01_old_4m_B BrickWallOld_01_old_2m"), "tabla lisa": L_("WoodenWall_01_8m WoodenWall_01_4m WoodenWall_01_2m"), "tabla roja": L_("WoodenWall_01_red_8m WoodenWall_01_red_4m WoodenWall_01_red_2m"), "tabla gris": L_("WoodenWall_01_weathered_8m WoodenWall_01_weathered_4m WoodenWall_01_weathered_2m"), "rústica": L_("WoodenRural_01_8m WoodenRural_01_4m"),
              "estacas viejas": L_("WoodenFenceOld_01_8m WoodenFenceOld_01_4m WoodenFenceOld_01_2m"), "pilares": L_("WoodenFence_02_8m WoodenFence_02_4m WoodenFence_02_2m"), "travesaños": L_("PoleFence_02_8m_A PoleFence_02_8m_B PoleFence_02_4m_A"), "piedra alta": L_("StoneWall_03_8m_A StoneWall_03_8m_B StoneWall_03_4m StoneWall_03_2m"), "piedra caída": L_("StoneWall_01_8m StoneWall_01_4m_A StoneWall_01_4m_B StoneWall_01_4m_A_V2 StoneWall_01_4m_B_V2"), "ladrillo visto": L_("BrickWall_01_8m BrickWall_01_4m BrickWall_01_2m"), "ladrillo calado": L_("BrickWall_USSR_04_8m BrickWall_USSR_04_8m_decorative BrickWall_USSR_04_4m BrickWall_USSR_04_4m_decorative BrickWall_USSR_04_2m"),
              "malla azul": L_("NetFence_01_4m_blue NetFence_01_2m_blue"), "malla parda": L_("NetFence_01_4m_brown NetFence_01_2m_brown"), "malla verde": L_("NetFence_01_4m_green NetFence_01_2m_green"), "chapa clara": L_("TinWall_01_6m_A TinWall_01_6m_B TinWall_01_6m_C TinWall_01_3m"), "forja blanca": L_("MetalFenceDecorative_E_02_6m_white MetalFenceDecorative_E_02_3m_white")})          # las maneras de cada pueblo (acento.py)
STYLE = {k: v for k, v in STYLE.items() if v}
END = {"tabla": "WoodenWall_02_Pole", "malla": "NetFence_02_Pole_A", "ladrillo": "BrickWall_02_Pole_weathered", "piedra": "StoneWall_02_pole", "madera": "WoodenFence_01_Pole", "palos": "PoleFence_01_Pole", "hormigón": "ConcreteWall_01_Pole", "chapa": "TinWall_01_6m_Pole_rusty"}
_v = lambda *q: tuple((g if isinstance(g, tuple) else (g,), s, w) for g, s, w in q); _D = "DoorSet_"; _A = lambda n: "BrickGate_01_House_Village_E_" + n; _a = lambda n: "BrickGate_01_small_House_Village_E_" + n; _B2 = ("BrickWall_02_Gate_weathered", _D + "MetalGate_01_Short")
PUERTAS = {          # el portón es de la familia de su cercado: (el de coches y, si no cabe, el estrecho de la misma hechura; el de a pie; peso). Las parejas salen de los mapas oficiales y se han mirado una a una en el motor
    "madera": _v(((), _D + "WoodenFence_01_Gate", 1.)), "estacas": _v((_D + "WoodenFence_04_Gate", _D + "WoodenFence_04_Gate_Small", 1.)), "estacas viejas": _v((_D + "WoodenFence_04_Gate", "WoodenFenceOld_01_gate", 1.)), "rústica": _v((_D + "WoodenFence_04_Gate", _D + "WoodenFence_03_Gate", 1.)), "pilares": _v((_D + "NetFence_01_Gate_02_brown", _D + "NetFence_01_Gate_01_brown", 1.)),
    "tabla": _v((_D + "WoodenWall_02_Gate", "Door_WoodenWall_02_RIGHT_EXT_COV_B", 1.)), "tabla verde": _v((_D + "WoodenWall_02_Gate_green", "Door_WoodenWall_02_RIGHT_EXT_COV_B_green", 1.)), "tabla lisa": _v((_D + "WoodenWall_01_Gate", "Door_WoodenWall_01_RIGHT_EXT_COV_B", 1.)), "tabla roja": _v((_D + "WoodenWall_01_Gate", "Door_WoodenWall_01_RIGHT_EXT_COV_B", 1.)), "tabla gris": _v((_D + "WoodenWall_01_Gate", "Door_WoodenWall_01_RIGHT_EXT_COV_B", 1.)),
    "piedra": _v((_D + "WoodenFence_04_Gate", _D + "WoodenFence_04_Gate_Small", 1.)), "piedra alta": _v((_D + "WoodenWall_02_Gate", "Door_WoodenWall_02_RIGHT_EXT_COV_B", 1.)), "piedra caída": _v(((), None, 1.)), "palos": _v(((), _D + "WoodenFence_03_Gate", 1.)), "travesaños": _v(((), _D + "WoodenFence_03_Gate", 1.)),
    "ladrillo": _v((_B2, _D + "MetalGate_01_Small", .6), (_D + "MetalGate_02_Short", _D + "MetalGate_02_Small", .4)), "ladrillo visto": _v((("BrickWall_01_Gate", _D + "MetalGate_01_Short"), _D + "MetalGate_01_Short_S", .65), (_D + "MetalGate_01_Short", _D + "MetalGate_01_Short_S", .35)), "ladrillo calado": _v((_D + "MetalGate_01_Short", _D + "MetalGate_01_Small", 1.)),
    "tapia": _v((_B2, _D + "MetalGate_01_Small", .6), (_A("1L02"), _a("1L02"), .4)), "tapia blanca": _v(("BrickGate_01", "BrickGate_01_small", .4), (_A("1L03"), _a("1L03"), .35), (_B2, _D + "MetalGate_01_Small", .25)), "tapia parda": _v((_A("1I03"), _a("1I03"), .65), (_A("1L02"), _a("1L02"), .35)), "tapia vieja": _v((_A("1I03"), _a("1I03"), .6), (_A("1L02"), _a("1L02"), .4)),
    "malla": _v(("NetFence_02_Gate_S", _D + "NetFence_02_Gate_Small", 1.)), "industrial": _v(((_D + "NetFence_02_Gate_01", "NetFence_02_Gate_S"), _D + "NetFence_02_Gate_Small", 1.)), "hormigón": _v(((_D + "MetalGate_01_Long", _D + "MetalGate_01_Short"), _D + "MetalGate_01_Small", 1.)), **{f"malla {c}": _v((f"{_D}NetFence_01_Gate_02_{k}", f"{_D}NetFence_01_Gate_01_{k}", 1.)) for c, k in (("azul", "blue"), ("parda", "brown"), ("verde", "green"))},
    "chapa": _v((_D + "TinWall_01_Gate_rusty", _D + "TinWall_01_Gate_Small_rusty", 1.)), "chapa pintada": _v(((_D + "MetalGate_02_Short",), _D + "MetalGate_02_Small", 1.)), "chapa clara": _v((_D + "TinWall_01_Gate", _D + "TinWall_01_Gate_Small", 1.)), "forja": _v(((), None, 1.)), "forja blanca": _v(((), None, 1.))}          # la verja de forja es un pretil de medio metro: se entra por un claro, sin hojas
PUERTAS = {k: tuple((tuple(n for n in g if has(n)), s if s and has(s) else None, w) for g, s, w in v) for k, v in PUERTAS.items()}; END = {k: v for k, v in END.items() if has(v)}
PORTÓN = re.compile("[Gg]ate|Door")                       # así se reconocen, venga el nombre como venga


def cut(P, E, p, n, lab):
    """Recorta un polígono convexo con el semiplano (x−p)·n ≤ 0 y etiqueta el lado nuevo."""
    d = (P - p) @ n
    if (d <= 1e-9).all(): return P, E
    if (d > -1e-9).all(): return P[:0], []
    Q, F = [], []
    for i in range(len(P)):
        j = (i + 1) % len(P); a, b = d[i], d[j]
        if a <= 0:
            Q.append(P[i]); F.append(E[i])
            if b > 0: Q.append(P[i] + (P[j] - P[i]) * a / (a - b)); F.append(lab)
        elif b <= 0: Q.append(P[i] + (P[j] - P[i]) * a / (a - b)); F.append(E[i])
    Q = np.array(Q); k = [i for i in range(len(Q)) if np.linalg.norm(Q[(i + 1) % len(Q)] - Q[i]) > .05]; return Q[k], [F[i] for i in k]


def inside(P, q, m=0.):
    """Distancia mínima hacia dentro de un polígono convexo (positivo dentro)."""
    v = np.roll(P, -1, 0) - P; L = np.linalg.norm(v, axis=1); n = np.c_[-v[:, 1], v[:, 0]] / L[:, None]
    if ((P.mean(0) - P) * n).sum(1).mean() < 0: n = -n
    return (((np.atleast_2d(q)[:, None] - P[None]) * n[None]).sum(-1)).min(1) - m


def separator(A, B):
    """Recta que separa dos conjuntos de huellas: eje con mayor hueco y su punto medio."""
    pa = np.vstack([corners(f) for f in A]); pb = np.vstack([corners(f) for f in B]); best = None
    for f in [*A, *B]:
        for ax in (np.array([f[2], f[3]]), np.array([-f[3], f[2]])):
            a, b = pa @ ax, pb @ ax
            for s in (1, -1):
                g = (b * s).min() - (a * s).max()
                if best is None or g > best[0] + 1e-6: best = (g, ax * s, ((b * s).min() + (a * s).max()) / 2)
    return best


def nearest(H, q):
    """Punto más cercano del polígono convexo H a cada punto exterior q, y su distancia."""
    v = np.roll(H, -1, 0) - H; t = np.clip(((q[:, None] - H[None]) * v[None]).sum(-1) / np.maximum((v ** 2).sum(1), 1e-9), 0, 1); p = H[None] + t[..., None] * v[None]; d = np.linalg.norm(q[:, None] - p, axis=2); j = d.argmin(1); i = np.arange(len(q)); return p[i, j], d[i, j]


def solares(S, units):
    """units: dict(boxes, c, e1, e2, rect=(izq, der, frente, fondo)). Añade el polígono P y la etiqueta E de cada lado."""
    from . import militar
    W = S.W; C = np.array([u["c"] for u in units]); T = cKDTree(C); R = np.vstack([L.p for L in W.roads]); Rt = np.vstack([tangents(L.p) for L in W.roads]); Rk = np.concatenate([np.full(len(L.p), i) for i, L in enumerate(W.roads)])
    Rw = np.concatenate([S.half(L) + np.where(getattr(L, "acera", np.zeros(len(L.p), bool)), 2.95, 1.3 if L.kind == "asfalto" else 1.05) for L in W.roads]); rt = cKDTree(R); tren = [W.via[k] for k in ("p", "p2") if k in W.via] if getattr(W, "via", None) else []; V_ = [(L.p, L.w + 5.8) for L in W.rivers] + [(q.lim, np.full(len(q.lim), 1.)) for q in getattr(W, "quays", [])] + [(p, np.full(len(p), 6.6)) for p in tren] + militar.lindes(W); Vo = np.concatenate([q[1] for q in V_]) if V_ else np.zeros(0); V = np.vstack([q[0] for q in V_]) if V_ else np.zeros((0, 2)); vt = cKDTree(V) if len(V) else None; sep = {}
    for i, u in enumerate(units):
        l, r, f, b = u["rect"]; c, e1, e2 = u["c"], u["e1"], u["e2"]; q = np.vstack([corners(x) for x in u["boxes"]]) - c; l, r, f, b = max(l, 1.5 - (q @ e1).min()), max(r, 1.5 + (q @ e1).max()), max(f, 1.5 - (q @ e2).min()), max(b, 1.5 + (q @ e2).max()); P = np.array([c - e1 * l - e2 * f, c + e1 * r - e2 * f, c + e1 * r + e2 * b, c - e1 * l + e2 * b]); E = [("frente",), ("libre",), ("fondo",), ("libre",)]
        for j in T.query_ball_point(c, max(l, r, f, b) * 1.5 + 90):
            if j == i: continue
            k = (min(i, j), max(i, j))
            if k not in sep: sep[k] = separator(units[k[0]]["boxes"], units[k[1]]["boxes"])
            g, ax, m = sep[k]; s = 1 if i == k[0] else -1
            if g < 0: u["mal"] = True; continue
            P, E = cut(P, E, ax * m, ax * s, ("vecino", k))
            if len(P) < 3: break
        H = cv2.convexHull(np.vstack([corners(f) for f in u["boxes"]]).astype(np.float32))[:, 0].astype(float)
        for t, Q in ((rt, R), (vt, V)):
            q = np.array(t.query_ball_point(c, 80), int) if t is not None else np.zeros(0, int)
            if Q is R and u.get("propia") is not None: q = q[Rk[q] != next((k_ for k_, L in enumerate(W.roads) if L is u["propia"]), -1)]          # su propio acceso entra por la cancela
            if len(q) and len(H) > 2: q = q[inside(H, Q[q]) <= 0]          # lo que ya toca el edificio no puede partir su solar
            if not len(q) or len(P) < 3: continue
            m_, d_ = nearest(H, Q[q]); off = np.minimum(Rw[q] if Q is R else Vo[q], .7 * d_)
            for _ in range(16):
                ok = np.nonzero(inside(P, Q[q]) > (.32 if Q is R else .06) - off)[0]
                if not len(ok) or len(P) < 3: break
                a = ok[np.argmin(d_[ok] - off[ok])]; x = Q[q[a]]; n = (m_[a] - x) / max(d_[a], 1e-6)
                if Q is R:                                     # paralela a la vía si así no toca ningún edificio; si no, perpendicular a la distancia más corta
                    g = np.array([-Rt[q[a]][1], Rt[q[a]][0]]); g = g if (c - x) @ g > 0 else -g; n = g if ((H - x) @ g).min() > off[a] + .3 else n
                P, E = cut(P, E, x + n * off[a], -n, ("vía", int(Rk[q[a]])) if Q is R else ("río",))
        if len(P) > 2 and inside(P, H).min() < -.25: u["mal"] = True          # aquí no cabe una linde: el solar queda abierto
        u["P"], u["E"] = P, E
    return units


def _fill(ps, T, nc=0):
    """Mejor combinación de largos para llenar T con una escala casi igual a 1. Las nc últimas piezas son remates cortos: como mucho dos."""
    own = ps[: len(ps) - nc]; U = sorted({round(float(x), 1) for x in own}, reverse=True)[:3]; U += [None] * (3 - len(U)); best = None; sh = round(float(ps[-1]), 1) if nc else None
    for i in range(int(T / U[0]) + 2):
        for j in range(4 if U[1] else 1):
            for k in range(6 if sh else 4 if U[2] else 1):
                if sh and U[2] is None: o = [U[0]] * i + [U[1]] * j + [sh] * min(k, 2)
                else: o = [U[0]] * i + [U[1]] * j + [U[2]] * min(k, 3)
                t = sum(o)
                if not o: continue
                s = T / t; pen_ = .35 * min(k, 2) if sh and U[2] is None else 0
                if .9 <= s <= 1.09: c = abs(s - 1) * 14 + .05 * len(o) + pen_
                elif .8 <= s < .9: c = 1.4 + (.9 - s) * 20 + pen_
                elif 1.09 < s <= 1.24: c = 1.2 + (s - 1.09) * 9 + pen_
                elif s > 1.24: c, s = 1.5 + 2 * (T - t) + pen_, 1.
                else: continue
                if best is None or c < best[0]: best = (c, o, s)
    return best


OBRA = ("tapia", "tapia blanca", "ladrillo", "hormigón", "contención", "tapia parda", "tapia vieja", "ladrillo visto", "ladrillo calado"); MATA = L_("b_sambucus_nigra_1 b_rosa_canina_1s b_corylus_avellana_1")
CORTA = {"madera": L_("WoodenFence_01_2m")}          # remate corto, siempre de la misma familia: un muro no se acaba con piezas de otro
PARCHE = {}                                             # estilo hermano (misma textura) para los tramos donde no cabe ni una pieza del propio
MONTA = .035                                            # el último paño, si no cabe justo, se monta sobre el anterior por la cara de dentro


def entrada(W, style, p):
    """Las hojas de una casa: el portón de coches (con su suplente estrecho) y el portillo, de la misma mano y a juego con el cercado."""
    v = PUERTAS.get(style)
    if not v: return None, None
    k = 0 if len(v) == 1 else int(azar(W.cfg, "hojas", p).choice(len(v), p=np.array([q[2] for q in v]) / sum(q[2] for q in v))); return v[k][0] or None, v[k][1]


def ajeno(n, muro):
    """¿Es n un portón que no pega con el muro en el que está? Vale el de cualquiera de los cercados a los que puede pertenecer ese muro."""
    if not PORTÓN.search(n) or not muro: return False
    E = [k for k, v in STYLE.items() if k in PUERTAS and any(q in v or q in CORTA.get(k, ()) for q in muro)]; return bool(E) and not any(n in g or n == s for k in E for g, s, _ in PUERTAS[k])


def chain(S, a, b, style, gates=(), layer="Cercados", par=2.4, patch=True):
    """Tiende un cercado de a a b. Descuenta exactamente lo que ya está ocupado y ajusta las piezas al hueco."""
    W, r = S.W, S.r; a, b = np.asarray(a, float), np.asarray(b, float); L = np.linalg.norm(b - a)
    if L < 1.2 or style is None: return []          # linde abierto: nadie lo cercó
    v = (b - a) / L; yaw = float(np.degrees(np.arctan2(-v[1], v[0]))); sho = CORTA.get(style, []) if patch else []; own_ = STYLE[style]; pend = abs(float(np.diff(bil(W.H, np.array([a, b])))[0])) / L; cortas = [n for n in own_ if pf(n)["bb"][3] - pf(n)["bb"][0] < 4.6]; own_ = cortas if pend > .2 and cortas else own_; P = [(n, pf(n)["bb"]) for n in [*own_, *sho]]; ps = np.array([PASO.get(n, q[3] - q[0] - .05) for n, q in P]); ov = max(q[3] - q[0] - p for (_, q), p in zip(P, ps)); th = max(max(q[5], -q[2]) for _, q in P); S.chains = getattr(S, "chains", 0) + 1; g = S.chains; n_ = np.array([-v[1], v[0]]); vuelo = min(max(ov, 0) / 2, .22) if ov > .2 else 0.; bl = [(-1e9, .02 - vuelo), (L - .02 + vuelo, 1e9)]          # nada fuera de los extremos del linde (el zócalo de algunos paños vuela: su cara llega justo a la esquina)
    f = np.array([*(a + b) / 2, v[0], v[1], L / 2 + .3, th + .04]); D = []
    for i in S.sol.near(f, (LOSA,)):                           # donde la acera pisa la línea del muro, el muro se retranquea y sigue entero detrás de ella
        B = S.sol.B[i]; q = corners(B) - a; s, t = q @ v, q @ n_
        if abs(B[2:4] @ v) > .9 and min(s.max(), L) - max(s.min(), 0) > .5 and t.max() > -th - .04 and t.min() < th + .04: D.append((np.sign((B[:2] - a) @ n_) or 1., t.min(), t.max()))
    if D and len({d[0] for d in D}) == 1:
        d = -D[0][0] * (max(t1 for _, _, t1 in D) + th + .06 if D[0][0] < 0 else -min(t0 for _, t0, _ in D) + th + .06); f2 = f.copy(); f2[:2] += n_ * d; f2[4] = max(L / 2 - .4, .3)
        if .02 < abs(d) < 1.6 and not len(S.sol.hits(f2, (EDIFICIO, LOSA), None, .02)): a, b = a + n_ * d, b + n_ * d; f[:2] += n_ * d; S.W.log["muros_tras_la_acera"] = S.W.log.get("muros_tras_la_acera", 0) + 1
    firme = []
    def block(i, half, pad, mete=0., toca=False):
        q = corners(S.sol.B[i]) - a; s, t = q @ v, q @ n_; I = [x for x, y in zip(s, t) if abs(y) <= half]
        for k in range(4):
            t0, t1, s0, s1 = t[k], t[(k + 1) % 4], s[k], s[(k + 1) % 4]
            for e in (-half, half):
                if (t0 - e) * (t1 - e) < 0: I.append(s0 + (s1 - s0) * (e - t0) / (t1 - t0))
        if I:
            m = min(mete, (max(I) - min(I)) / 2 - .01); bl.append((min(I) - pad + max(m, 0), max(I) + pad - max(m, 0)))
            if toca and S.sol.k[i] in (CERCA, EDIFICIO): firme.append(bl[-1])
    def sigue(i):
        """¿Es el cercado que continúa este al otro lado del mismo vértice, con un quiebro suave? Entonces los dos llegan hasta el vértice y se funden."""
        B = S.sol.B[i]
        if S.sol.k[i] != CERCA or B[4] <= B[5] or abs(B[2:4] @ v) < .87: return False
        s = (B[:2] - a) @ v; e = (B[:2] - B[2:4] * B[4], B[:2] + B[2:4] * B[4]); p = a if s < 0 else b
        return (s < 0 or s > L) and min(np.linalg.norm(x - p) for x in e) < .7

    for i in S.sol.near(f, CHOCA[CERCA]):
        if sigue(i): continue
        topa = S.sol.k[i] == CERCA and abs(S.sol.B[i][2:4] @ v) < .87 and S.sol.B[i][4] > S.sol.B[i][5]; block(i, th + (.0 if topa else max(.05, .32 * th) if S.sol.k[i] == EDIFICIO else .05), .0 if topa else .04, (S.sol.B[i][5] * (S.sol.B[i][5] < .7) + vuelo) / max(np.sqrt(1 - (S.sol.B[i][2:4] @ v) ** 2), .3) if topa else 0., True)          # en la esquina, el muro entra hasta el eje del otro
    if par:                                                    # no se levanta una segunda cerca pegada y paralela a otra
        f2 = f.copy(); f2[5] = par
        for i in S.sol.near(f2, (CERCA,)):
            B = S.sol.B[i]; d = B[2:4] if B[4] >= B[5] else np.array([-B[3], B[2]])
            if abs(d @ v) > .9 and not sigue(i): block(i, par, .02)
    x = np.arange(0, L + .01, .5); q = a + v * x[:, None]; bad = (bil(S.edge, q) < .45 + th) | (bil(W.H, q) < 1.) | (bil(W.river_d, q) < 7) | (q < 4).any(1) | (q > W.cfg.size - 4).any(1); hq = bil(W.H, q); cu = np.abs(np.gradient(nd.gaussian_filter1d(hq, 2., mode="nearest"), .5)) if len(hq) > 3 else np.zeros(len(hq)); bad |= nd.maximum_filter1d(cu, 5) > (.75 if style in OBRA else .62); bl += [(s - .3, s + .3) for s in x[bad]]; out = []
    llena = {}
    def cierra_(h):                                            # ¿se levantará muro en un hueco de h metros?
        h = np.floor(float(min(h, 60.)) * 100) / 100; T = h - max(ov, 0) * 1.09 - .002
        if h not in llena: o = _fill(ps, T, len(sho)) if T > ps.min() * .805 else None; t = T - sum(o[1]) if o else 9.; llena[h] = o is not None and (o[2] != 1. or t < .2 or style != "seto" and any(t <= q <= T for q in ps[:len(own_)]))
        return llena[h]
    def sujeto(s, w):
        """Un portón se cuelga de algo: a cada lado tiene un muro, una casa u otra hoja que lo toque, o sitio de sobra para el paño que lo sujete. Que la línea se corte por un bordillo, un hoyo o una cerca paralela no lo sujeta."""
        for e, l in ((s - w / 2, -1), (s + w / 2, 1)):
            if any(p - .06 <= e <= q_ + .1 if l < 0 else p - .1 <= e <= q_ + .06 for p, q_ in firme): continue
            h = e - max((q_ for p, q_ in bl if q_ <= e + 1e-6), default=e) if l < 0 else min((p for p, q_ in bl if p >= e - 1e-6), default=e) - e
            if not cierra_(h): return False
        return True
    def vale(s, w):
        """Y que al ponerlo no deje sin apoyo a la hoja que ya estaba."""
        if not sujeto(s, w): return False
        if not hechas: return True
        z = (s - w / 2, s + w / 2); bl.append(z); firme.append(z); o = all(sujeto(*q) for q in hechas); bl.pop(); firme.pop(); return o
    hechas = []; corre = [sorted(np.round(np.arange(-t, t + .01, .1), 2), key=abs) for t in (2.4, 5.)]          # la puerta de a pie puede irse más lejos: no tiene vado que la espere
    for s, w_, nombres in gates:                               # hueco de paso, con su portón si cabe: el muro llega hasta el marco
        def libre(s): return not any(p < s + w / 2 - 1e-6 and q_ > s - w / 2 + 1e-6 for p, q_ in bl) and not (name and (any(len(S.sol.hits(foot(name, *p, yaw), CHOCA[CERCA], g)) for p in hojas(s)) or len(S.sol.hits(np.array([*(a + v * s), *v, w / 2 - .1, .95]), (EDIFICIO,))) or len(S.sol.hits(np.array([*(a + v * s), *v, w / 2 - .1, .5]), (POSTE,)))))          # ni una puerta que se abra contra una pared o contra una farola
        for name in (nombres if isinstance(nombres, tuple) else (nombres,)):          # si no cabe donde se pensó, un poco más allá, con una hoja menos o con el estrecho de su familia, pero nunca medio portón ni uno sin de qué colgarse
            if name is None: break
            e = pf(name)["bb"]; hoja = e[3] - e[0]; hojas = lambda s: [a + v * (s + (h - (nh - 1) / 2) * hoja - (e[0] + e[3]) / 2) for h in range(nh)]; x = None
            for nh in range(max(1, int(round(w_ / hoja))), 0, -1):
                w = nh * hoja + .04; pie = w_ < 2.5; pega_ = [d for p, q_ in firme for d in (q_ + .02 + w / 2 - s, p - .02 - w / 2 - s) if abs(d) <= (5. if pie else 3.2)]; x = next((s + d for d in sorted([*corre[pie], *pega_], key=abs) if libre(s + d) and vale(s + d, w)), None)
                if x is not None: break
            if x is not None: s = x; break
        else: name = None
        if name is None:
            if hechas: continue                                # ya hay por dónde entrar: el muro no se abre otra vez
            nh = 0
            for w in sorted({w_, *(x for x in (3., 1.8, 1.3) if x < w_)}, reverse=True):          # sin portón también se entra: la abertura se corre o se estrecha, pero la casa no se queda encerrada
                x = next((s + d for d in corre[1] if libre(s + d)), None)
                if x is not None: s = x; break
        if not libre(s): continue
        if name:
            for p in hojas(s): W.add(layer, name, *p, yaw, tag=f"c{g}"); S.sol.add(foot(name, *p, yaw), CERCA, g)
        if name: firme.append((s - w / 2, s + w / 2)); hechas.append((s, w))
        m_ = max(ov / 2 - .2, 0.) if nh else -.03               # donde las puntas del paño adelgazan, el muro entra ese poco en el marco y no queda luz a los lados
        bl.append((s - w / 2 + m_, s + w / 2 - m_)); out.append((a + v * s, w))
    bl.sort(); cur = bl[0][1]; free = []
    for p, q_ in bl[1:]:
        if p > cur: free.append((cur, p))
        cur = max(cur, q_)
    x = np.arange(0, L + .5, .5); raw = bil(W.H, a + v * np.minimum(x, L)[:, None]); alb = style in OBRA; ys = nd.gaussian_filter1d(raw, (5. if alb else 2.6) * 2, mode="nearest") if L > 4 else raw; ys = np.clip(ys, raw - (.5 if alb else .16), raw + (.45 if alb else .16)); alt = lambda s: np.interp(s, x, ys)          # rasante del cercado: sigue la ladera, no cada bache
    def pone(n, q, i_, s, sc, prox=None, lado=0.):
        """Un paño entre s y s + su paso, con la inclinación del terreno: se alarga lo que el giro le quita en planta y lo que se abre la junta con el siguiente."""
        l = ps[i_] * sc; e = alt([s, s + l]); m_ = (e[1] - e[0]) / l; c = 1 / np.hypot(1, m_); m2 = m_ if prox is None else float(np.diff(alt([s + l, s + l + ps[prox] * sc]))[0]) / (ps[prox] * sc); k = (1 + min(max(m_ - m2, 0) * q[4] * sc * .5, .12) / l) / c; p = a + v * (s - q[0] * sc) + n_ * lado
        W.add(layer, n, *p, yaw, sc * k, dy=float(e[0] - m_ * q[0] * sc - bil(W.H, p)[0]) - HUNDE.get(n, 0.), roll=-np.degrees(np.arctan(m_)), tag=f"c{g}"); S.sol.add(foot(n, *p, yaw, sc), CERCA, g); return l
    for s0, s1 in free:
        T = s1 - s0 - max(ov, 0) * 1.09 - .002; best = _fill(ps, T, len(sho)) if T > ps.min() * .8 else None; s = s0; used = False
        if best:
            o = [int(r.choice([i for i in range(len(P)) if abs(ps[i] - l) < .13])) for l in best[1]]; r.shuffle(o); sc = (s1 - s0 - .002) / (ps[o].sum() + max(ov, 0)); justo = best[2] != 1. or sc <= 1.09; sc = sc if justo else 1.          # escala exacta con los largos reales
            dentro = n_ if bil(S.edge, (a + v * (s0 + s1) / 2 + n_)[None])[0] >= bil(S.edge, (a + v * (s0 + s1) / 2 - n_)[None])[0] else -n_          # un paño agrandado engorda hacia el solar, no hacia la acera
            for x_, i in enumerate(o):
                n, q = P[i]
                if s + (q[3] - q[0]) * sc > s1 + 1e-6: break
                s += pone(n, q, i, s, sc, o[x_ + 1] if x_ + 1 < len(o) else None, float(dentro @ n_) * max(sc - 1, 0) * max(q[5], -q[2])); used = True
            falta = s1 - max(ov, 0) - s
            if used and not justo and falta > .25 and style != "seto":          # lo que falta no llega a una pieza: el último paño va a ras del final y se monta sobre el anterior
                C = [i for i in range(len(own_)) if ps[i] >= falta and ps[i] <= T]; i = min(C, key=lambda i: (round(ps[i], 1), i != o[-1])) if C else None          # del mismo dibujo que el que tapa: dos modelos de distinto fondo se atraviesan
                if i is not None: s = s1 - max(ov, 0) - ps[i]; s += pone(*P[i], i, s, 1., None, -MONTA)
        if patch and s1 - s > 1.9 and PARCHE.get(style) in STYLE and not used: chain(S, a + v * s, a + v * s1, PARCHE[style], (), layer, par, False)
        elif patch and .5 < s1 - s - max(ov, 0) <= 1.9 and L > 6: S.spot("Arbustos", str(r.choice(MATA)), *(a + v * (s + max(ov, 0) + s1) / 2), r.uniform(0, 360), r.uniform(.45, .7), road=.3, slope=40)          # el portillo que queda lo cierra una mata
    return out


def reasienta(W, tol=.28):
    """Repaso final: si después de cercar se movió el terreno, el paño vuelve a apoyarse en él."""
    Q = W.items.get("Cercados", []); I = [i for i, q in enumerate(Q) if q[8].startswith("c") and q[8][1:].isdigit()]
    if not I: return
    R = np.array([Q[i][1:8] for i in I]); b = np.array([pf(Q[i][0])["bb"] for i in I]); a = np.radians(R[:, 2]); v = np.c_[np.cos(a), -np.sin(a)]; co = np.cos(np.radians(R[:, 6])); x0, x1 = b[:, 0] * R[:, 3] * co, b[:, 3] * R[:, 3] * co; l = np.maximum(x1 - x0, .1); hu = np.array([HUNDE.get(Q[i][0], 0.) for i in I]); base = bil(W.H, R[:, :2]) + R[:, 4]; t = np.tan(-np.radians(R[:, 6])); h0, h1 = bil(W.H, R[:, :2] + v * x0[:, None]) - hu, bil(W.H, R[:, :2] + v * x1[:, None]) - hu; mal = np.maximum(np.abs(base + t * x0 - h0), np.abs(base + t * x1 - h1)) > tol; m = (h1 - h0) / l; n = 0
    plomo = np.array([b_[1] <= -.62 and not Q[i][0].startswith(("PoleFence", "StoneWall")) for i, b_ in zip(I, b)]); tope = np.tan(np.radians(11))          # un muro no se tumba con la cuesta: se escalona sobre su cimiento
    for k in np.nonzero(plomo & (np.abs(t) > tope + .01) & (l > 1.2))[0]:
        q = Q[I[k]]; m_ = float(np.clip(m[k], -tope, tope)); y_ = (h0[k] + h1[k]) / 2; so = abs(m[k] - m_) * l[k] / 2; y_ -= max(0., so - (-b[k, 1] * R[k, 3] - .12)); c_ = (x0[k] + x1[k]) / 2; Q[I[k]] = (*q[:4], float(q[4] * co[k] * np.hypot(1, m_)), float(y_ - m_ * c_ - (base[k] - R[k, 4])), q[6], float(-np.degrees(np.arctan(m_))), q[8]); mal[k] = False; n += 1
    for k in np.nonzero(mal & (l > 1.2) & (np.abs(m) < .7))[0]:
        q = Q[I[k]]; Q[I[k]] = (*q[:4], float(q[4] * co[k] * np.hypot(1, m[k])), float(h0[k] - m[k] * x0[k] - (base[k] - R[k, 4])), q[6], float(-np.degrees(np.arctan(m[k]))), q[8]); n += 1
    W.log["cercas_reasentadas"] = n


def tramos(Q):
    """Lo que tapa cada pieza de un mismo cercado a lo largo de su línea: origen, dirección y [(desde, hasta, índice, sentido)] por orden."""
    a = np.radians(Q[0][3]); u = np.array([np.cos(a), -np.sin(a)]); o = np.array(Q[0][1:3]); I = []
    for i, q in enumerate(Q):
        b = pf(q[0])["bb"]; g = 1 if abs((q[3] - Q[0][3] + 180) % 360 - 180) < 90 else -1; c = q[4] * np.cos(np.radians(q[7])) * g; s = (np.array(q[1:3]) - o) @ u; m = max(q[4] * (b[3] - b[0]) - PASO.get(q[0], b[3] - b[0]) * q[4], 0) / 2; e = sorted((s + b[0] * c, s + b[3] * c)); I.append((float(e[0] + m), float(e[1] - m), i, g))
    return o, u, sorted(I)


def alcanza(p, d, F):
    """A qué distancia de p, en la dirección d, empieza cada huella de F (infinito si no la toca)."""
    v = F[:, :2] - p; t0, t1 = np.full(len(F), -np.inf), np.full(len(F), np.inf)
    for ax, h in ((F[:, 2:4], F[:, 4]), (np.c_[-F[:, 3], F[:, 2]], F[:, 5])):
        s = (v * ax).sum(1); c = ax @ d; c = np.where(np.abs(c) < 1e-9, 1e-9, c); x, y = (s - h) / c, (s + h) / c; t0 = np.maximum(t0, np.minimum(x, y)); t1 = np.minimum(t1, np.maximum(x, y))
    return np.where((t1 >= t0) & (t1 > 0), t0, np.inf)


def frente(p, d, th, F):
    """Lo mismo para todo el ancho de un muro, no solo para su eje."""
    w = np.array([-d[1], d[0]]) * th * .9; return np.min([alcanza(p + w * k, d, F) for k in (-1, 0, 1)], 0)


def cierra(n):
    """¿Cierra el paso como un muro? Los portones metálicos figuran como objetos, pero forman parte de la cerca."""
    return kind(n) == CERCA or bool(PORTÓN.search(n))


def cabos(W, lo=.12, hi=1.95):
    """Cercados que se quedan a un paso de otro muro o de una casa: (paño, punto, dirección, lo que falta, ancho). Vale para dos cercados que se siguen, para una T y para una esquina que ninguno de los dos cierra."""
    C = W.items.get("Cercados", []); G = {}; F = []; de = []; tope = []
    for l in ("Cercados", "Contención"):
        for i, q in enumerate(W.items.get(l, [])):
            if q[8] == "sobre" or not cierra(q[0]): continue
            F.append(foot(q[0], *q[1:5])[:6]); de.append(q[8] if l == "Cercados" else ""); tope.append(.06 * ("Retaining" in q[0]))
            if l == "Cercados" and q[8][:1] == "c" and q[8][1:].isdigit(): G.setdefault(q[8], []).append(i)
    if not F: return []
    for b in W.buildings: F.append(np.asarray(b["f"][:6], float)); de.append("casa"); tope.append(.06)
    F = np.array(F); de = np.array(de); tope = np.array(tope); t = cKDTree(F[:, :2]); big = np.nonzero(np.hypot(F[:, 4], F[:, 5]) > 6)[0]; L_ = []; o_ = []
    for g, J in G.items():
        Q = [C[i] for i in J]; o, u, I = tramos(Q); w = np.array([-u[1], u[0]]); z = max(I, key=lambda z: z[1])
        if Q[0][0] in STYLE["seto"]: continue                  # un seto no tiene por qué tocar nada
        for x, s, d in ((I[0], I[0][0], -u), (z, z[1], u)):
            f = foot(Q[x[2]][0], *Q[x[2]][1:5]); p = o + u * s + w * float((f[:2] - o) @ w); N = np.array(sorted({*t.query_ball_point(p, 9.), *big}), int); N = N[de[N] != g]
            if not len(N): L_.append((J[x[2]], p, d, np.inf, float(f[5]))); continue
            b_ = pf(Q[x[2]][0])["bb"]; m = max(b_[3] - b_[0] - PASO.get(Q[x[2]][0], b_[3] - b_[0]), 0) / 2; v = p - F[N, :2]; a, b = np.abs((v * F[N, 2:4]).sum(1)) - F[N, 4], np.abs(v[:, 1] * F[N, 2] - v[:, 0] * F[N, 3]) - F[N, 5]
            if np.hypot(np.maximum(a, 0), np.maximum(b, 0)).min() < lo: continue
            L_.append((J[x[2]], p, d, float((frente(p, d, f[5], F[N]) - tope[N] - m * (tope[N] > 0)).min()), float(f[5])))          # contra una casa o un muro de contención solo se arrima
    suelto = [k for k, x in enumerate(L_) if not x[3] < hi]; falta = {}
    if len(suelto) > 1:                                        # esquinas abiertas: los dos muros llegan hasta donde se cortarían sus ejes
        P = np.array([L_[k][1] for k in suelto])
        for a, b in cKDTree(P).query_pairs(hi * 1.4):
            i, j = suelto[a], suelto[b]; p, d, q, e = *L_[i][1:3], *L_[j][1:3]; m = d[0] * -e[1] + e[0] * d[1]
            if abs(m) < .3: continue
            v = q - p; s, r_ = (v[0] * -e[1] + e[0] * v[1]) / m, (d[0] * v[1] - d[1] * v[0]) / m
            if -.05 < s < hi - .2 and -.05 < r_ < hi - .2: falta[i] = min(falta.get(i, 9.), s + L_[j][4]); falta[j] = min(falta.get(j, 9.), r_ + L_[i][4])
    for k, (i, p, d, x, th) in enumerate(L_):
        x = min(falta.get(k, np.inf), x)
        if lo < x < hi: o_.append((i, p, d, x, th))
    return o_


def al_aire(W, tope=.3):
    """Portones con un lado al aire, sin muro ni casa que toque su canto: (índice en la capa, hueco). Junto a una calle tampoco vale: mejor la entrada abierta que un portón plantado solo."""
    C = W.items.get("Cercados", []); F = []; I = []; o = []
    for l in ("Cercados", "Contención", "Aceras"):
        for i, q in enumerate(W.items.get(l, [])):
            if q[8] != "sobre" and (cierra(q[0]) or kind(q[0]) == LOSA and box(q[0])[4] > .45): F.append(foot(q[0], *q[1:5])[:6]); I.append(i if l == "Cercados" else -1)          # una acera pasa por debajo: no sujeta un portón
    if not F: return o
    for b in W.buildings: F.append(np.asarray(b["f"][:6], float)); I.append(-1)
    F = np.array(F); I = np.array(I); t = cKDTree(F[:, :2]); big = np.nonzero(np.hypot(F[:, 4], F[:, 5]) > 6)[0]
    for k in np.nonzero(I >= 0)[0]:
        q = C[I[k]]
        if not PORTÓN.search(q[0]) or not (q[8][:1] == "c" and q[8][1:].isdigit()): continue
        f = F[k]; N = np.array(sorted({*t.query_ball_point(f[:2], 14.), *big} - {k}), int)
        for s in (-1, 1):
            p = f[:2] + f[2:4] * f[4] * s; v = p - F[N, :2]; a, b = np.abs((v * F[N, 2:4]).sum(1)) - F[N, 4], np.abs(v[:, 1] * F[N, 2] - v[:, 0] * F[N, 3]) - F[N, 5]; d = float(np.hypot(np.maximum(a, 0), np.maximum(b, 0)).min()) if len(N) else 9.
            if d > tope: o.append((int(I[k]), d))
    return o


def restos(W, largo=24., junto=6., casa=26.):
    """Un trozo de cerca que se ha quedado solo en mitad del campo no cierra nada: se retira. Se respeta el que sigue a otra cerca, el que cierra un corral, el que está junto a una casa o el que remata un seto."""
    from .repara import _quitar
    C = W.items.get("Cercados", []); J = [i for i, q in enumerate(C) if q[8][:1] == "c" and q[8][1:].isdigit()]
    if not J: return 0
    F = np.array([foot(*C[i][:5])[:6] for i in J]); n = len(F); P = np.arange(n); u = F[:, 2:4]; eje = F[:, 4] >= F[:, 5]; u = np.where(eje[:, None], u, np.c_[-u[:, 1], u[:, 0]]); l, g = np.maximum(F[:, 4], F[:, 5]), np.minimum(F[:, 4], F[:, 5]); E = np.vstack([F[:, :2] - u * l[:, None], F[:, :2] + u * l[:, None]]); de = np.r_[np.arange(n), np.arange(n)]

    def raiz(i):
        while P[i] != i: P[i] = P[P[i]]; i = P[i]
        return i

    t = cKDTree(E); toca = np.zeros(2 * n, bool)
    for i, j in t.query_pairs(junto):
        if de[i] == de[j]: continue
        P[raiz(de[i])] = raiz(de[j])
        if np.hypot(*(E[i] - E[j])) < 1.3: toca[i] = toca[j] = True
    c = cKDTree(F[:, :2])
    for k, I in enumerate(c.query_ball_point(E, float(l.max()) + 1.5)):          # un cabo que muere contra el costado de otra cerca
        d = E[k] - F[I, :2]; a, b = np.abs((d * u[I]).sum(1)), np.abs((d * np.c_[-u[I, 1], u[I, 0]]).sum(1))
        for i in np.array(I)[(a < l[I] + 1.) & (b < g[I] + 1.)]:
            if i != de[k]: P[raiz(de[k])] = raiz(i)
    G = {}
    for i in range(n): G.setdefault(raiz(i), []).append(i)
    B = cKDTree(np.array([b["f"][:2] for b in W.buildings], float)) if W.buildings else None; m = [q[1:3] for q in W.items.get("Arbustos", [])]; m = cKDTree(np.array(m, float)) if m else None; fuera = set()
    for I in G.values():
        if 2 * l[I].sum() >= largo or all(toca[i] and toca[i + n] for i in I) or B is not None and B.query(F[I, :2])[0].min() < casa: continue
        if m is not None and max(len(m.query_ball_point(E[k], 5.)) for i in I for k in (i, i + n)) >= 4: continue
        fuera |= {("Cercados", J[i]) for i in I}
    if fuera: _quitar(W, fuera)
    W.log["cercas_sueltas"] = W.log.get("cercas_sueltas", 0) + len(fuera); return len(fuera)


def cose(W, lo=.12, hi=1.95):
    """Cierra las rendijas de un cercado cuando desaparece lo que lo cortaba: los dos paños se alargan hasta tocarse, entra una pieza corta del mismo tipo o, si nada encaja, crece una mata.
    La farola, la señal o el poste plantados en la misma línea del muro se apartan a un lado, y el muro sigue entero."""
    from .audit import familia
    from .site import paralela
    C = W.items.get("Cercados", []); G = {}; n = [0, 0, 0, 0]; pasa = re.compile("[Gg]ate|Door|Pole_|pole|pillar")
    for i, q in enumerate(C):
        if q[8][:1] == "c" and q[8][1:].isdigit(): G.setdefault(q[8], []).append(i)
    P = []
    for g, J in G.items():                                     # dónde hay rendijas
        o, u, I = tramos([C[i] for i in J]); fin = I[0][1]
        for s, e, _, _ in I[1:]:
            if lo < s - fin < hi: P.append(o + u * (s + fin) / 2)
            fin = max(fin, e)
    libres = cabos(W, lo, hi); P += [x[1] for x in libres]; huecos = getattr(W, "huecos", []); W.huecos = []; P += [x[0] for x in huecos]; P += [np.array(q[1:3]) for q in C if PORTÓN.search(q[0]) and q[8][:1] == "c"]
    if not P: return
    tp = cKDTree(np.array(P)); O = []; F = []; K = []; yerba = []
    for l, Q in W.items.items():                               # qué hay cerca de ellas
        if l in ("Marcas", "Aceras") or not Q: continue
        for i in np.nonzero(tp.query(np.array([q[1:3] for q in Q], float))[0] < 12)[0]:
            q = Q[i]; k = CERCA if l == "Cercados" and cierra(q[0]) else kind(q[0])
            if l in ("Plantas", "Cultivos", "Labranza") or q[0][:2] in ("p_", "c_", "b_"): yerba.append((l, int(i)))
            if q[0][:2] in ("p_", "c_"): continue
            if q[8] != "sobre" and (k in (CERCA, OBJETO, POSTE, TRONCO, ROCA) or l == "Arbustos"): O.append((l, int(i))); K.append(k); F.append(foot(q[0], *q[1:4], q[4])[:6])
    for b in W.buildings:
        if tp.query(b["f"][:2])[0] < 60: O.append(None); K.append(EDIFICIO); F.append(np.asarray(b["f"][:6], float))
    F = np.array(F); K = np.array(K); t = cKDTree(F[:, :2]); big = np.nonzero(np.hypot(F[:, 4], F[:, 5]) > 7)[0]; edge = W.site.edge; matas = []; cam = []; de = []; fila = {c: j for j, c in enumerate(O) if c and c[0] == "Cercados"}

    losas = [foot(q[0], *q[1:4], q[4])[:6] for q in W.items.get("Aceras", []) if tp.query(q[1:3])[0] < 18]; losas = np.array(losas) if losas else np.zeros((0, 6))

    V = getattr(W, "vetos", None); V = cKDTree(np.array(V)) if V else None
    puertas_ = np.array([q[1:3] for q in C if PORTÓN.search(q[0])] or [(-99., -99.)], float); Ab = [(np.asarray(p, float), w) for u in W.site.units for p, w, _ in u.get("pasos") or () if np.linalg.norm(puertas_ - p, axis=1).min() > w / 2 + 3.6]; Ap = np.array([a for a, _ in Ab]).reshape(-1, 2); Aw = np.array([w for _, w in Ab])
    def vetado(p): return V is not None and V.query(p)[0] < 3. or len(Ap) > 0 and bool((np.linalg.norm(Ap - p, axis=1) < Aw / 2 + .5).any())          # la reparación ya quitó de aquí un paño que chocaba, o es la entrada sin cancela de un solar: no se cierra

    def pisa(q, r, d):
        """¿Se montaría en una acera el paño q si se alarga una fracción r hacia d?"""
        f = foot(q[0], *q[1:4], q[4])[:6]; f[:2] += d * f[4] * r; f[4] *= 1 + r; f[5] *= 1 + r; return len(losas) > 0 and bool((pen(f, losas) > .005).any())

    def cerca(p, r=8.): return np.array(sorted({*t.query_ball_point(p, r), *big}), int)

    def aparta(j, p, w, th):
        """Saca de la línea del muro un poste que la pisa, hacia el lado que tenga más a mano."""
        l, i = O[j]; q = W.items[l][i]; c = np.array(q[1:3]); s = float((c - p) @ w); N = cerca(c, 9.); N = N[N != j]
        for d in sorted((x - s for x in (th + .24, -th - .24)), key=abs):
            c2 = c + w * d; f = np.array([*c2, 1., 0., .17, .17])
            if bil(edge, c2[None])[0] < .3 or (pen(f, F[N]) > 0).any() or cam and (pen(f, np.array(cam)) > 0).any(): continue
            for m, Q in W.items.items():                       # con él van su placa, su brazo y sus cables
                for e in ([i] if m == l else []) + [k for k, z in enumerate(Q) if z[8] == "sobre" and abs(z[1] - c[0]) < .5 and abs(z[2] - c[1]) < .5]:
                    z = Q[e]; v = np.array(z[1:3]) + w * d; Q[e] = (z[0], float(v[0]), float(v[1]), *z[3:])
            if q[0].startswith("PowerLine"): W.cables = [tuple((np.asarray(a[0]) + w * d, *a[1:]) if np.hypot(*(np.asarray(a[0]) - c)) < .3 else a for a in ab) for ab in W.cables]; W.hilos = [(*(np.asarray(e) + w * d if np.hypot(*(np.asarray(e) - c)) < .3 else e for e in h[:2]), *h[2:]) for h in getattr(W, "hilos", [])]
            F[j, :2] = c2; return True
        return False

    def mata(p, w, th):
        """Sitio para la mata que tapa el hueco: a un lado del muro, el más lejano a la calzada que esté libre."""
        for c in sorted((p + w * (th + .33), p - w * (th + .33)), key=lambda c: -bil(edge, c[None])[0]):
            N = cerca(c)
            if bil(edge, c[None])[0] > .5 and not (pen(np.array([*c, 1., 0., .32, .32]), F[N]) > 0).any(): return [c]          # .32: la media diagonal, porque la mata va girada
        return []

    def pon(i, s0, s1, o, u):
        """Tiende el paño i (o la pieza nueva i) entre s0 y s1, medido en la línea del cercado."""
        viejo = isinstance(i, int); q = C[i] if viejo else i; b = pf(q[0])["bb"]; a = np.radians(q[3]); g = 1 if np.cos(a) * u[0] - np.sin(a) * u[1] > 0 else -1; w = np.array([-u[1], u[0]]); lat = (np.array(q[1:3]) - o) @ w; L = b[3] - b[0]; m = max(L - PASO.get(q[0], L), 0) / 2; k = (s1 - s0) / (L - 2 * m); org = o + u * ((s0 if g > 0 else s1) - g * (b[0] + m) * k) + w * lat
        if viejo: tr = np.tan(np.radians(-q[7])); y = float(bil(W.H, np.array(q[1:3])[None])[0]) + q[5] + tr * ((org - np.array(q[1:3])) @ (u * g)); ro = q[7]          # el que ya estaba guarda su rasante
        else: A, B = o + u * s0, o + u * s1; h = [float(bil(W.H, p[None])[0]) for p in ((A, B) if g > 0 else (B, A))]; tr = float(np.clip((h[1] - h[0]) / max(s1 - s0, .3), -.6, .6)); y = h[0] - tr * (b[0] + m) * k - HUNDE.get(q[0], 0.); ro = -float(np.degrees(np.arctan(tr)))
        z = (q[0], float(org[0]), float(org[1]), q[3], float(k * np.hypot(1, tr)), float(y - bil(W.H, org[None])[0]), q[6], ro, q[8]); cam.append(foot(z[0], *z[1:4], k)[:6]); de.append(q[8])
        if viejo and ("Cercados", i) in fila: F[fila[("Cercados", i)]] = cam[-1]
        return z

    def dobla(i, d, x):
        """Copia del paño i corrida x en la dirección d, montada sobre él unos centímetros por dentro: cierra lo que no llega a una pieza sin que se note el empalme."""
        q = C[i]; f = foot(q[0], *q[1:5])[:6]; a = np.radians(q[3]); tr = np.tan(np.radians(-q[7])) * (np.array([np.cos(a), -np.sin(a)]) @ d); w = np.array([-d[1], d[0]]); c = np.array(q[1:3]); y = float(bil(W.H, c[None])[0]) + q[5] + tr * x
        if x > 1.75 * f[4]: return False
        w = max((w, -w), key=lambda w: bil(edge, (f[:2] + w)[None])[0]); L = [g_ for g_ in (foot(z[0], *z[1:5])[:6] for z in (C[j] for j in G.get(q[8], ())) if not pasa.search(z[0])) if abs((g_[:2] - f[:2]) @ d - x) < g_[4] + f[4] - .05]
        k = next((k for k in (1., -1., 2., -2.) if all(abs((g_[:2] - f[:2]) @ w - k * MONTA) > .02 for g_ in L)), None)          # nunca dos caras en el mismo plano
        if k is None: return False
        c = c + d * x + w * k * MONTA; f[:2] += d * x + w * k * MONTA
        ed = [j for j in cerca(f[:2], 14.) if K[j] == EDIFICIO]
        if len(ed) and (pen(f, F[ed]) > .02).any() or len(losas) and (pen(f, losas) > .005).any() or paralela(f, [F[j] for j in cerca(f[:2]) if K[j] == CERCA and (O[j] is None or O[j][0] != "Cercados" or C[O[j][1]][8] != q[8])]): return False
        C.append((q[0], float(c[0]), float(c[1]), q[3], q[4], float(y - bil(W.H, c[None])[0]), *q[6:])); cam.append(f); de.append(q[8]); return True

    def rehace(c, v, m, g):
        """Donde se quitó un paño que chocaba, los muros vecinos se prolongan hasta el obstáculo: c es su centro, v su eje y m su medio largo."""
        for i in list(G.get(g, ())):
            q = C[i]
            if pasa.search(q[0]): continue
            f = foot(q[0], *q[1:5])[:6]
            for s in (-1, 1):
                d = f[2:4] * s; p = f[:2] + d * f[4]
                if (c - p) @ d < 0 or np.hypot(*(c - p)) > m + .7 or abs(d @ v) < .8: continue
                N = cerca(p, m * 2 + 9.); N = N[[O[j] is None or not (O[j][0] == "Cercados" and C[O[j][1]][8] == g) for j in N]] if len(N) else N; X = frente(p, d, f[5], F[N]) - np.where(np.isin(K[N], (CERCA, EDIFICIO)), -.02, .06) if len(N) else np.full(1, 9.); x = min(float(X.min()), 1.75 * f[4]); e = bil(edge, p + d * np.arange(0, max(x, .1), .25)[:, None]) if x > 0 else np.zeros(1); x = min(x, .25 * float(np.argmax(e < .45 + f[5]))) if (e < .45 + f[5]).any() else x
                if .4 < x < 2 * m - .2 and dobla(i, d, x): G[g].append(len(C) - 1); n[1] += 1

    for h_ in huecos: rehace(*h_)
    for g, J in G.items():
        if len(J) < 2: continue
        mios = {fila[("Cercados", i)] for i in J if ("Cercados", i) in fila}
        for _ in range(6):
            mm = []; Q = [C[i] for i in J]; o, u, I = tramos(Q); fin, k = I[0][1], 0; w = np.array([-u[1], u[0]]); hecho = False
            for x in range(1, len(I)):
                s, e = I[x][:2]
                if lo < s - fin < hi and vetado(o + u * (s + fin) / 2): mm += mata(o + u * (s + fin) / 2, w, .2)
                elif lo < s - fin < hi and not (pasa.search(Q[I[k][2]][0]) and pasa.search(Q[I[x][2]][0])):
                    A, B = I[k], I[x]; f, f2 = (foot(Q[z[2]][0], *Q[z[2]][1:5]) for z in (A, B)); th = max(f[5], f2[5], .1) * 1.12 + .02; p = o + u * (s + fin) / 2 + w * float((f[:2] - o) @ w); h = np.array([*p, u[0], u[1], (s - fin) / 2 + .06, max(th, .12)]); N = np.array([j for j in cerca(p) if j not in mios], int); N = N[pen(h, F[N]) > .01] if len(N) else N
                    if len(N) and (K[N] == POSTE).all() and all(aparta(j, p, w, th) for j in N): n[3] += 1; N = N[:0]
                    otra = [c for c, d in zip(cam, de) if d != g]          # lo que otro cercado acaba de tender por aquí
                    if not len(N) and not (otra and (pen(h, np.array(otra)) > .02).any()) and bil(edge, p[None])[0] > .45 and bil(W.river_d, p[None])[0] > 6:
                        fijo = [bool(pasa.search(Q[z[2]][0])) for z in (A, B)]; z = Q[(B if fijo[0] else A)[2]]; b = pf(z[0])["bb"]; v = max(b[3] - b[0] - PASO.get(z[0], b[3] - b[0]), 0) / 2 * any(fijo)          # junto al portón cuenta el zócalo que vuela
                        if s - fin - v < lo:
                            fin, k = e, x; continue
                        s0_, s1_ = (fin + v if fijo[0] else fin), (s - v if fijo[1] else s); la, lb = (0. if f_ else z[1] - z[0] for f_, z in zip(fijo, (A, B))); r = (s1_ - s0_) / max(la + lb, .01)
                        if r < .17 and all(f_ or Q[z[2]][4] * np.cos(np.radians(Q[z[2]][7])) * (1 + r) < 1.25 and not pisa(Q[z[2]], r, d_) for f_, z, d_ in zip(fijo, (A, B), (u, -u))):
                            if la: C[J[A[2]]] = pon(J[A[2]], A[0], A[1] + la * r + .01, o, u)
                            if lb: C[J[B[2]]] = pon(J[B[2]], B[0] - lb * r - .01, B[1], o, u)
                            n[0] += 1; hecho = True; break
                        q = Q[(B if fijo[0] else A)[2]]; fam = familia(q[0]); D = [(abs(np.log((s1_ - s0_) / PASO.get(c, pf(c)["bb"][3] - pf(c)["bb"][0]))), c) for c in {c for S_ in STYLE.values() for c in S_ if familia(c) == fam}]
                        if D and min(D)[0] < .22: C.append(pon((min(D)[1], *q[1:]), s0_ - .01, s1_ + .01, o, u)); J.append(len(C) - 1); n[1] += 1; hecho = True; break
                        z, d = (B, -u) if fijo[0] else (A, u)
                        if not all(fijo) and dobla(J[z[2]], d, s1_ - s0_ + .01): J.append(len(C) - 1); n[1] += 1; hecho = True; break
                        mm += mata(p, w, th)
                    elif len(N) and np.isin(K[N], (POSTE, TRONCO)).all(): mm += mata(p, w, th)
                if e > fin: fin, k = e, x
            if not hecho: break
        matas += mm; n[2] += len(mm)
    for i, p, d, x, th in libres:                              # y las que quedan entre un cercado y lo que tiene delante
        q = C[i]; g = q[8]; o, u, I = tramos([q]); s0, s1 = I[0][:2]; delante = d @ u > 0; w = np.array([-d[1], d[0]]); f = foot(q[0], *q[1:5])[:6]; p = p + d * float(((o + u * (s1 if delante else s0)) - p) @ d)
        otra = [c for c, e in zip(cam, de) if e != g]
        if otra: x = min(x, float(frente(p, d, th, np.array(otra)).min()))          # otro cercado ha podido cerrarla ya
        if x < lo: continue
        m = p + d * x / 2; th = th * 1.12 + .02; h = np.array([*m, d[0], d[1], x / 2 + .06, max(th, .12)]); N = cerca(m); N = N[~np.isin(K[N], (CERCA, EDIFICIO))] if len(N) else N; N = N[pen(h, F[N]) > .01] if len(N) else N
        if len(N) and (K[N] == POSTE).all() and all(aparta(j, m, w, th) for j in N): n[3] += 1; N = N[:0]
        if len(N) or min(bil(edge, (p + d * x * k)[None])[0] for k in (0., .5, 1.)) < .45 + th or bil(W.river_d, m[None])[0] < 6:
            if len(N) and np.isin(K[N], (POSTE, TRONCO)).all(): matas += mata(m, w, th)
            continue
        if not pasa.search(q[0]) and not vetado(m):
            r = x / (s1 - s0); x += .03
            if r < .17 and q[4] * np.cos(np.radians(q[7])) * (1 + r) < 1.25 and not pisa(q, r, d): C[i] = pon(i, s0 if delante else s0 - x, s1 + x if delante else s1, o, u); n[0] += 1; continue
            if dobla(i, d, x): n[1] += 1; continue
        y = mata(m, w, th); matas += y; n[2] += len(y)
    muros = [q for l in ("Cercados", "Contención") for q in W.items.get(l, []) if q[8] != "sobre" and cierra(q[0])]
    if muros:                                                  # un portón al que le falta un palmo para tocar lo que tiene al lado se ensancha
        H = np.array([foot(q[0], *q[1:5])[:6] for q in muros] + [np.asarray(b["f"][:6], float) for b in W.buildings]); nm = len(muros); th_ = cKDTree(H[:, :2]); gr = np.nonzero(np.hypot(H[:, 4], H[:, 5]) > 7)[0]; de_ = {id(q): j for j, q in enumerate(muros)}; puertas = sorted((i for i, q in enumerate(C) if PORTÓN.search(q[0]) and q[8][:1] == "c" and q[8][1:].isdigit()), key=lambda i: -foot(C[i][0], *C[i][1:5])[4])
        for i in puertas:
            for s in (-1, 1):
                q = C[i]; f = foot(q[0], *q[1:5])[:6]; j0 = de_[id(q)]; d = f[2:4] * s; p = f[:2] + d * f[4]; N = np.array(sorted({*th_.query_ball_point(p, 9.), *gr} - {j0}), int)
                if not len(N): continue
                v = p - H[N, :2]; toca = np.hypot(np.maximum(np.abs((v * H[N, 2:4]).sum(1)) - H[N, 4], 0), np.maximum(np.abs(v[:, 1] * H[N, 2] - v[:, 0] * H[N, 3]) - H[N, 5], 0)).min()
                if toca < lo: continue
                x = float(frente(p, d, max(f[5], .1), H[N]).min()); r = x / (2 * f[4])
                if not lo * .5 < x < 1. or q[4] * (1 + r) > 1.2 or pisa(q, r, d): continue
                o, u, I = tramos([q]); s0, s1 = I[0][:2]; alante = d @ u > 0; z = pon(i, s0 if alante else s0 - x, s1 + x if alante else s1, o, u); C[i] = z; H[j0] = foot(z[0], *z[1:5])[:6]; de_[id(z)] = j0; n[0] += 1
    if matas:
        mt = [q[1:3] for q in W.items.get("Arbustos", [])]; mt = cKDTree(np.array(mt, float)) if mt else None
        for j, p in enumerate(matas):
            if mt is None or mt.query(p)[0] > .9: W.add("Arbustos", MATA[j % len(MATA)], *p, (j * 137.5) % 360, .55 + .1 * (j % 3), tag="cierre")          # es parte de la cerca, no una mata que haya crecido ahí
    if cam and yerba:                                          # la hierba que quedaba en la rendija
        cam = np.array(cam); fuera = {}
        for l, i in yerba:
            q = W.items[l][i]
            if (pen(foot(q[0], *q[1:4], q[4])[:6], cam) > 0).any(): fuera.setdefault(l, set()).add(i)
        for l, X in fuera.items(): W.items[l] = [q for i, q in enumerate(W.items[l]) if i not in X]
    W.log["rendijas_cerradas"] = [a + b for a, b in zip(W.log.get("rendijas_cerradas", [0, 0, 0, 0]), n)]          # alargadas, con pieza corta, con mata, postes apartados


def cegados(W, X=None, luz=.42):
    """Entradas de solar con algo plantado delante: (qué unidad, punto, dirección de la cerca, medio ancho, fila de la tabla que estorba)."""
    from .audit import table
    R, K, Y, N, T, L = X or table(W); P = [(u, np.asarray(p, float), np.asarray(d, float), float(w)) for u in W.site.units for p, w, d in u.get("pasos") or ()]
    if not P: return []
    i = np.nonzero(np.isin(K, [EDIFICIO, CERCA, OBJETO, POSTE, TRONCO, ROCA]) & (Y[:, 1] > .3) & (T != "sobre") & (T != "puente"))[0]; i = i[[not re.search("[Gg]ate|Door|Stairs|Ramp|Path", str(n)) for n in N[i]]]; t = cKDTree(R[i, :2]); rad = np.hypot(R[i, 4], R[i, 5]); m = float(min(rad.max(initial=1.), 32.)); o = []
    for u, p, d, w in P:
        J = i[np.array(t.query_ball_point(p, m + luz), int)]
        if not len(J): continue
        v = p - R[J, :2]; a = np.abs((v * R[J, 2:4]).sum(1)) - R[J, 4]; b = np.abs(v[:, 1] * R[J, 2] - v[:, 0] * R[J, 3]) - R[J, 5]; o += [(u, p, d, w, int(j)) for j in J[np.hypot(np.maximum(a, 0), np.maximum(b, 0)) < luz]]
    return o


def siega(W, F, tol=.01):
    """Lo que se pone o se corre cuando el campo ya está plantado no aplasta matas: se arrancan las que quedan debajo."""
    if not len(F): return 0
    F = np.asarray(F, float).reshape(-1, 6); t = cKDTree(F[:, :2]); m = float(np.hypot(F[:, 4], F[:, 5]).max()) + 1.5; n = 0; blando = {}
    for l, Q in W.items.items():
        if l == "Marcas" or not Q: continue
        for q in Q:
            if q[0] not in blando: blando[q[0]] = kind(q[0]) == SUELO
        I = [i for i, q in enumerate(Q) if blando[q[0]] and q[8] != "sobre"]
        if not I: continue
        d = t.query(np.array([Q[i][1:3] for i in I], float))[0]; fuera = set()
        for i in (I[k] for k in np.nonzero(d < m)[0]):
            f = foot(*Q[i][:5])[:6]; J = t.query_ball_point(f[:2], m)
            if (pen(f, F[J]) > tol).any(): fuera.add(i)
        if fuera: W.items[l] = [q for i, q in enumerate(Q) if i not in fuera]; n += len(fuera)
    return n


def umbrales(W):
    """Por la entrada de cada casa se pasa: lo que se plantó delante se corre a un lado y, si no tiene sitio, se va."""
    from .audit import table
    X = table(W); R, K, Y, N, T, L = X; C = cegados(W, X)
    corridos = [foot(q[0], *q[1:5])[:6] for q in W.items.get("Militar", ()) if q[8].endswith(":poste")]          # el poste de una alambrada tampoco se clava encima de una mata
    if not C: siega(W, corridos); W.log["umbrales"] = [0, 0]; return
    I = [("casa", i) for i in range(len(W.buildings))] + [("puente", i) for i in range(len(W.bridges))] + [(l, i) for l, Q in W.items.items() if l != "Marcas" for i in range(len(Q))]; duro = np.nonzero(np.isin(K, [EDIFICIO, CERCA, OBJETO, POSTE, TRONCO, ROCA]) & (T != "sobre"))[0]; t = cKDTree(R[duro, :2]); n = [0, 0]; fuera = {}; ya = set()
    for u, p, d, w, j in C:
        l, i = I[j]
        if l in ("casa", "puente", "Cercados", "Contención", "Militar") or j in ya: continue
        ya.add(j); q = W.items[l][i]; c = R[j, :2]; m = float(np.hypot(R[j, 4], R[j, 5])); s0 = float((c - p) @ d); ok = False
        for s in sorted((w / 2 + m + .35, -w / 2 - m - .35), key=lambda s: abs(s - s0)):
            c2 = c + d * (s - s0); f = R[j].copy(); f[:2] = c2; J = duro[np.array(t.query_ball_point(c2, 14.), int)]; J = J[J != j]
            if (len(J) and (pen(f, R[J]) > .0).any()) or bil(W.site.edge, c2[None])[0] < m + .25: continue
            for l_, Q in W.items.items():                      # con lo que lleve encima
                for k, z in enumerate(Q):
                    if (l_ == l and k == i) or (z[8] == "sobre" and np.hypot(z[1] - c[0], z[2] - c[1]) < max(m, .6)): v = np.array(z[1:3]) + (c2 - c); Q[k] = (z[0], float(v[0]), float(v[1]), *z[3:])
            R[j, :2] = c2; n[0] += 1; ok = True; corridos.append(R[j, :6].copy()); break
        if not ok: fuera.setdefault(l, set()).add(i); n[1] += 1
    for l, F in fuera.items(): W.items[l] = [q for i, q in enumerate(W.items[l]) if i not in F]
    siega(W, corridos); W.log["umbrales"] = n


def sueltos(W, corto=26., t=10.):
    """Quita los trozos de cerca que no cierran nada: cortos, sin otra cerca que los continúe y lejos de casas y caminos."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    Q = [(l, i, q) for l in ("Lindes", "Cercados") for i, q in enumerate(W.items.get(l, [])) if kind(q[0]) == CERCA]; n = len(Q)
    if not n: return
    F = np.array([foot(q[0], *q[1:4], q[4])[:6] for _, _, q in Q]); u = F[:, 2:4] * F[:, 4:5]; a, b = F[:, :2] - u, F[:, :2] + u; pr = cKDTree(np.vstack([a, b, F[:, :2]])).query_pairs(t, output_type="ndarray") % n
    lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), (n, n)), False)[1]; L = np.bincount(lab, 2 * F[:, 4]); c = np.full(len(L), 1e9); v = c.copy()
    if W.buildings: np.minimum.at(c, lab, cKDTree(np.array([[x["x"], x["z"]] for x in W.buildings])).query(F[:, :2])[0])
    np.minimum.at(v, lab, cKDTree(np.vstack([x.p for x in W.roads])).query(F[:, :2])[0]); malo = ((L < corto) & (c > 22) & (v > 9))[lab]; M = {}
    for k in np.nonzero(malo)[0]: M.setdefault(Q[k][0], set()).add(Q[k][1])
    for l, x in M.items(): W.items[l] = [q for i, q in enumerate(W.items[l]) if i not in x]
    W.log["cercas_sueltas"] = int(malo.sum())


def redonda(n): return any(w in n for w in ("Boulder", "Stone_", "Cluster", "stump"))


def hueco(W, Q, R=None, m=.85, tierra=False):
    """Cuánto queda en el aire la base de cada pieza: la mayor distancia al suelo entre sus cuatro esquinas, contando giro e inclinación. Negativo: enterrada.

    Con `tierra`, la base es la línea de tierra de la pieza (su origen), no la punta de la raíz que lleva por debajo: rocas y tocones se modelan con un tercio o la mitad para enterrar."""
    R = np.array([q[1:8] for q in Q], float) if R is None else R; B = np.array([pf(q[0])["bb"] for q in Q], float); a, p, r = (np.radians(R[:, k]) for k in (2, 5, 6)); s = R[:, 3]; y = bil(W.H, R[:, :2]) + R[:, 4]; g = []; b1 = np.maximum(B[:, 1], 0.) if tierra else B[:, 1]
    if tierra: m = np.where([redonda(q[0]) for q in Q], .7, m)          # las esquinas de una planta redonda no existen
    for i in (0, 3):
        for j in (2, 5):
            X, Y, Z = B[:, i] * s * m, b1 * s, B[:, j] * s * m; x, h = X * np.cos(r) + Y * np.sin(r), Y * np.cos(r) - X * np.sin(r); h, z = h * np.cos(p) + Z * np.sin(p), Z * np.cos(p) - h * np.sin(p); g.append(y + h - bil(W.H, R[:, :2] + np.c_[x * np.cos(a) + z * np.sin(a), z * np.cos(a) - x * np.sin(a)]))
    return np.max(g, 0)


NATURAL = ("Rocas", "Restos"); OBJETOS = ("Detalle", "Monte", "Labranza", "Militar", "Parque", "Calle", "Cultivos", "Costa", "Infraestructura", "Señales")


def _acuna(W, P, fuera, tope=.12):
    """Un tronco largo atravesado sobre un hoyo toca en las puntas y vuela en medio: se gira hasta que descansa entero. El que no encuentra postura se quita."""
    from .monte import acuesta
    I = [i for i, q in enumerate(P) if i not in fuera and q[8] == "" and (b := pf(q[0]).get("bb")) and max(b[3] - b[0], b[5] - b[2]) * q[4] > 2.5]
    if not I: return set()
    X = np.array([P[i][1:3] for i in I], float); vuela = np.array([P[i][5] + pf(P[i][0])["bb"][1] * P[i][4] for i in I]); no = set()
    for k in np.nonzero(vuela > tope)[0]:
        i = I[k]; q = P[i]; o = acuesta(W.site, q[0], q[1:3], q[3], q[4], (0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75, 90)) if (X[k] > 16).all() and (X[k] < W.cfg.size - 16).all() else None
        if o is None or bil(W.site.edge, X[k][None])[0] < 2.: no.add(i)
        else: P[i] = (*q[:3], float(o[0]) % 360, q[4], o[3], o[1], o[2], q[8])
    return no


def asienta(W):
    """Nada flota en una ladera: rocas y troncos se tumban con la pendiente y se hincan; los objetos sueltos se inclinan lo justo y los postes se clavan más."""
    log = {}
    for l in (*NATURAL, *OBJETOS):
        P = W.items.get(l, []); I = [i for i, q in enumerate(P) if q[8] not in ("sobre", "ladera") and not apoyado(q[8]) and pf(q[0]).get("bb")]
        if l == "Militar": from .obra import _piezas_de_muro; T_ = _piezas_de_muro(); I = [i for i in I if P[i][0] not in T_ or P[i][8].endswith(":corte")]          # sus muros y alambradas ya siguen la cuesta paño a paño
        if not I: continue
        Q = [P[i] for i in I]; R = np.array([q[1:8] for q in Q], float); B = np.array([pf(q[0])["bb"] for q in Q], float); alto = (B[:, 4] - B[:, 1]) * R[:, 3]; nat = l in NATURAL; risco = np.array(["Cliff" in q[0] for q in Q]); fijo = risco | np.array([kind(q[0]) == POSTE for q in Q]); hinca = np.where(risco, .3, .04 + .05 * alto) if nat else np.full(len(Q), -.04); g = hueco(W, Q, R, tierra=nat)
        a = np.radians(R[:, 2]); u, v = np.c_[np.cos(a), -np.sin(a)], np.c_[np.sin(a), np.cos(a)]; at = lambda w, d: bil(W.H, R[:, :2] + w * d[:, None]); x0, x1, z0, z1 = (np.sign(B[:, k]) * np.maximum(np.abs(B[:, k] * R[:, 3]) * .8, .4) for k in (0, 3, 2, 5)); mx, mz = (at(u, x1) - at(u, x0)) / np.maximum(x1 - x0, .5), (at(v, z1) - at(v, z0)) / np.maximum(z1 - z0, .5)
        q_ = np.minimum(1, np.tan(np.radians(42 if nat else 16)) / np.maximum(np.hypot(mx, mz), 1e-6)); mx, mz = mx * q_, mz * q_; cab, alab = np.degrees(np.arctan(mz)), -np.degrees(np.arcsin(mx / np.sqrt(1 + mx ** 2 + mz ** 2))); mueve = ((g > -hinca * .5) if nat else (g > .12)) & ~(alto < .02); t = mueve & ~fijo; k_ = 8. if nat else 1.5
        N = R.copy(); N[t, 5] = (cab + np.clip(R[:, 5] - cab, -k_, k_))[t]; N[t, 6] = (alab + np.clip(R[:, 6] - alab, -k_, k_))[t]; g2 = hueco(W, Q, N, tierra=nat); baja = np.where(mueve, np.maximum(g2 + hinca, 0), 0.); N[:, 4] -= baja; fuera = set()
        if not nat:                                            # lo que sostiene otra cosa encima no se inclina: solo baja, y baja con lo suyo
            T = [(k, q) for k in W.items for q in W.items[k] if q[8] == "sobre"]; tt = cKDTree(np.array([q[1:3] for _, q in T], float)) if T else None; c = np.nonzero(mueve)[0]; carga = [k for k in c if tt is not None and tt.query(R[k, :2])[0] < max(np.abs(B[k, [0, 2, 3, 5]]).max() * R[k, 3], .3)]; N[carga] = R[carga]; mueve[carga] = False
        else: fuera = {I[k] for k in np.nonzero(mueve & (baja > np.where(risco, .55, .72) * alto))[0]}          # habría que enterrarla casi entera: ahí no hay roca
        for k in np.nonzero(mueve)[0]: q = P[I[k]]; P[I[k]] = (*q[:5], float(N[k, 4]), float(N[k, 5]), float(N[k, 6]), q[8])
        if l == "Restos": fuera |= _acuna(W, P, fuera)
        if fuera: W.items[l] = [q for i, q in enumerate(P) if i not in fuera]
        if mueve.any(): log[l] = [int(mueve.sum()), len(fuera)]
    W.log["asentadas"] = log


def cimientos(W, Q):
    """De cada muro de contención: base, coronación y terreno al pie y arriba, tal como está ahora el suelo."""
    B = np.array([pf(q[0])["bb"] for q in Q]); R = np.array([q[1:8] for q in Q], float); a = np.radians(R[:, 2]); u = np.c_[np.cos(a), -np.sin(a)]; v = np.c_[-u[:, 1], u[:, 0]]; g = np.tan(np.radians(-R[:, 6])) * (B[:, 3] - B[:, 0]); y = bil(W.H, R[:, :2]) + R[:, 4] + np.tan(np.radians(-R[:, 6])) * (B[:, 0] + B[:, 3]) / 2          # g: lo que sube el paño inclinado de punta a punta
    G = np.array([[bil(W.H, R[:, :2] + u * (B[:, 0] + (B[:, 3] - B[:, 0]) * f)[:, None] + v * (B[:, 2 if e < 0 else 5] + e * .8)[:, None]) - g * (f - .5) for f in np.linspace(.04, .96, 7)] for e in (-1, 1)]); lado = np.sort(G.mean(1), 0)
    return y + B[:, 1] * R[:, 3], y + B[:, 4] * R[:, 3], G.min((0, 1)), G.max((0, 1)), lado[1] - lado[0]


def sosten(W, Q):
    """Lo que sobresale cada muro de contención por detrás (sobre la tierra que sostiene) y por delante (cara vista)."""
    B = np.array([pf(q[0])["bb"] for q in Q]); R = np.array([q[1:8] for q in Q], float); a = np.radians(R[:, 2]); u = np.c_[np.cos(a), -np.sin(a)]; v = np.c_[-u[:, 1], u[:, 0]]; g = np.tan(np.radians(-R[:, 6])) * (B[:, 3] - B[:, 0]); t = bil(W.H, R[:, :2]) + R[:, 4] + B[:, 4] * R[:, 3] + np.tan(np.radians(-R[:, 6])) * (B[:, 0] + B[:, 3]) / 2
    G = np.array([[bil(W.H, R[:, :2] + u * (B[:, 0] + (B[:, 3] - B[:, 0]) * f)[:, None] + v * (B[:, 2 if e < 0 else 5] + e * .8)[:, None]) - g * (f - .5) for f in np.linspace(.06, .94, 9)] for e in (-1, 1)]); m = np.median(G, 1); j = np.argmax(m, 0); k = np.arange(len(Q))
    return t - np.percentile(G, 70, 1)[j, k], t - m[1 - j, k]


def recimenta(W):
    """Repaso final: el muro de contención baja hasta coronar a ras de la tierra que sostiene; si ya no sostiene nada, sobra."""
    Q = W.items.get("Contención", []); I = [i for i, q in enumerate(Q) if CONTIENE.search(q[0]) and q[8] != "sobre"]
    if not I: return
    b, t, lo, hi, d = cimientos(W, [Q[i] for i in I]); grueso = np.array(["Retaining" in Q[i][0] for i in I]); baja = np.maximum(np.minimum(hi + .35, t), lo + 1.) - t; baja = np.minimum(baja, np.where(b > lo - .1, lo - .1 - b, 0.)) * (b > lo - .1); fuera = set(); M = {}; n = 0; atras, vista = sosten(W, [Q[i] for i in I]); baja = np.where(grueso & (atras + baja > .7), .35 - atras, baja); nada = grueso & ((d < .35) | (atras > .7) & (vista - atras < .3))          # la tapia de jardín se levanta a propósito sobre el talud que lleva detrás: bajarla paño a paño la enterraría          # sobresalía por detrás: corona a ras de lo que sostiene
    for k in np.nonzero(baja < -.02)[0]:
        q = Q[I[k]]; n += 1
        if nada[k]: fuera.add(I[k])
        else: Q[I[k]] = (*q[:5], q[5] + float(baja[k]), *q[6:])
        M[I[k]] = (foot(q[0], *q[1:4], q[4]), float(baja[k]), I[k] in fuera)
    for l, P in W.items.items():                               # lo que va encima acompaña a su muro
        no = set()
        for j, q in enumerate(P):
            if q[8] != "sobre" or not M: continue
            for f, dy, x in M.values():
                e = np.array(q[1:3]) - f[:2]
                if abs(e @ f[2:4]) < f[4] + .3 and abs(e @ np.array([-f[3], f[2]])) < f[5] + .3:
                    if x: no.add(j)
                    else: P[j] = (*q[:5], q[5] + dy, *q[6:])
                    break
        if l == "Contención": no |= fuera
        if no: W.items[l] = [q for j, q in enumerate(P) if j not in no]
    W.log["muros_recimentados"] = [n, len(fuera)]


def _en_acera(W, f, tope=.1):
    """¿Pisa esta huella una losa de acera ya trazada?"""
    F = getattr(W, "losas_plan", None)
    if F is None or not len(F): return False
    F = F[np.abs(F[:, :2] - np.array(f[:2])).max(1) < 9.]; return len(F) > 0 and bool((pen(f, F) > tope).any())


def follow(S, q, names, layer="Cercados", pitch=None, top=None, road=.15, up=None, tag=None, long_=1., dry=None, base=None, sigue=False, tiende=0.):
    """Piezas seguidas por una línea curva, cada una sobre su cuerda. top(s) fija la cota absoluta del borde superior y, con tiende, el paño se inclina con ella hasta esa pendiente: la albardilla corre seguida y solo se escalona la cuesta fuerte; up, el lado hacia el que mira +z; base(s), la cota de apoyo cuando va encima de otra obra (baranda sobre muro)."""
    W, r = S.W, S.r; q = resample(np.asarray(q, float), .25); ss = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; S.chains = getattr(S, "chains", 0) + 1; g = S.chains; tag = tag or f"c{g}"; s = 0.; n = 0; at = lambda x: np.array([np.interp(x, ss, q[:, 0]), np.interp(x, ss, q[:, 1])]); b0 = pf(names[0])["bb"]; l = pitch or PASO.get(names[0], b0[3] - b0[0] - .05); k = kind(names[0]); out = []
    while s + l * .985 < ss[-1]:
        nm = str(names[int(r.integers(len(names)))]); bb = pf(nm)["bb"]; a = at(s); e = at(s + l); v = e - a; c = np.linalg.norm(v); v = v / max(c, 1e-6); z = np.array([-v[1], v[0]]); m = (a + e) / 2
        if up is not None and z @ (up(m) if callable(up) else up) < 0: v = -v; a = e
        p = a - v * (bb[0] + max((bb[3] - bb[0]) - l, 0) / 2); yaw = float(np.degrees(np.arctan2(-v[1], v[0]))); f = foot(nm, *p, yaw); C_ = quad_(f)
        if n and n < 1e9:                                      # en curva las piezas se abren lo justo para no montarse más de lo medido
            o = S.sol.near(f, (k,)); o = o[S.sol.g[o] == g]
            hol = 1.35 * np.arccos(np.clip(np.abs(S.sol.B[o][:, 2:4] @ f[2:4]).min(), 0, 1)) if len(o) and "Retaining" in nm else 0.          # un muro de contención se cierra por la cara vista y se monta por detrás, enterrado
            if len(o) and pen(f, S.sol.B[o]).max() > max((bb[3] - bb[0]) - l, 0) + .015 + min(hol, .3): s += .06; continue
        if layer == "Contención" and base is None and k == CERCA and S.doble(f, g): s += .5; continue          # un bancal no levanta un segundo muro pegado al que ya hay
        if (road is None or bil(S.edge, C_).min() > road) and (C_ > 4).all() and (C_ < W.cfg.size - 4).all() and not (base is None and "Retaining" in nm and _en_acera(W, f)) and (dry is None or bil(W.H, C_).min() > dry) and not len(S.sol.hits(f, CHOCA[k] if base is None else (EDIFICIO,) if sigue and "Retaining" in nm else (EDIFICIO, OBJETO, POSTE, TRONCO), g)):
            if base is not None and sigue:                     # la pieza toma la pendiente de lo que lleva encima o debajo
                o_ = at(s); w_ = at(s + l) - o_; w_ = w_ / max(np.linalg.norm(w_), 1e-6); g_ = (base(s + l) - base(s)) / l; W.add(layer, nm, *p, yaw, 1., dy=float(base(s) + g_ * ((p - o_) @ w_) - bil(W.H, p)[0]), roll=float(-np.degrees(np.arctan(g_ * np.sign(v @ w_)))), tag="sobre"); S.sol.add(f, k, g); n += 1; out.append(s + l / 2); s += l; continue
            if base is not None: W.add(layer, nm, *p, yaw, 1., dy=float(base(s + l / 2) - bil(W.H, p)[0]), tag="sobre"); S.sol.add(f, k, g); n += 1; out.append(s + l / 2); s += l; continue
            h = bil(W.H, np.array([a, a + v * l]))
            if top is None and k == CERCA and abs(h[1] - h[0]) > .65 * l: s += .5; continue          # nadie cerca un cantil: el propio cantil cierra
            if top is not None and tiende and abs(g_ := (top(s + l) - top(s)) / l) <= tiende:
                m_ = g_ * float(np.sign(v @ (at(s + l) - at(s)))); W.add(layer, nm, *p, yaw, 1., dy=float((top(s) + top(s + l)) / 2 - bb[4] - m_ * (bb[0] + bb[3]) / 2 - bil(W.H, p)[0]), roll=float(-np.degrees(np.arctan(m_))), tag=tag); S.sol.add(f, k, g); n += 1; out.append(s + l / 2); s += l; continue
            W.add(layer, nm, *p, yaw, 1., dy=0. if top is None else float(top(s + l / 2) - bb[4] - bil(W.H, p)[0]), roll=0. if top is not None else float(-np.degrees(np.arctan2(h[1] - h[0], l))), tag=tag); S.sol.add(f, k, g); n += 1; out.append(s + l / 2); s += l
        else: s += .5
    return out


def _fondo(S, P, a, b, s, w):
    """Metros libres por dentro de una puerta de ancho w puesta en s: hasta la primera pared, por el peor de tres rayos."""
    l = np.linalg.norm(b - a); u = (b - a) / l; v = np.array([-u[1], u[0]]); m = a + u * l / 2; v = v if cv2.pointPolygonTest(np.asarray(P, np.float32), (float(m[0] + v[0] * .6), float(m[1] + v[1] * .6)), False) >= 0 else -v; c = a + u * s
    B = [np.asarray(quad(x["f"]), np.float32) for x in S.W.buildings if abs(x["f"][0] - c[0]) < 40 and abs(x["f"][1] - c[1]) < 40]; t = np.arange(.1, 7., .3)
    return min([float(d) for q in (-.45, 0, .45) for d in t if any(cv2.pointPolygonTest(K, tuple(float(x) for x in c + u * w * q + v * d), False) >= 0 for K in B)], default=7.)


def _miran(u, a, b, lejos=12.):
    """Puertas de la casa y de sus anexos que dan a la linde ab: [(metros hasta ella, a qué altura de la linde, clase, medio ancho)], de la más cercana a la más lejana."""
    L = np.linalg.norm(b - a); v = (b - a) / L; n = np.array([-v[1], v[0]]); n = n if (a - u["P"].mean(0)) @ n > 0 else -n; o = []
    for x in u["builds"]:
        for c, p, d, w, y, e in umbral.salidas(x):
            m, s = float((a - p) @ n), float((p - a) @ v)
            if d @ n > .8 and 0 < m < lejos and .6 < s < L - .6: o.append((m - e, s, c if y < .15 or c == "puerta" else "puerta", w))
    return sorted(o)


def _enfrenta(u, a, b, G, chica, grande, r):
    """El portón de la cerca, delante del garaje; la cancela, delante de la puerta de casa: siempre si están a cuatro pasos, y casi siempre si hay jardín por medio. Devuelve (los que ya tienen su sitio, los demás)."""
    L = np.linalg.norm(b - a); D = _miran(u, a, b); ya = []; coche = [q for q in G if q[1] > 2.5]; pie = [q for q in G if q[1] <= 2.5]; cabe = lambda s, w: all(abs(s - q[0]) >= (w + q[1]) / 2 + .15 for q in ya)
    for m, s, c, w in [q for q in D if q[2] == "portón" and q[0] < 9.]:
        g = max(4.4, 2 * w + .3)
        if L < g + 1. or any(q[1] > 2.5 for q in ya): continue
        if not coche and m > 4.5 and r.random() < .4: continue          # el que no tiene coche no abre un portón para él
        ya.append((float(np.clip(s, g / 2 + .5, L - g / 2 - .5)), g, grande)); coche = []
    for m, s, c, w in [q for q in D if q[2] == "puerta"]:
        if any(abs(s - q[0]) < q[1] / 2 - .5 for q in ya): continue          # por el portón ya se llega a ella
        if m > 2.6 and (not pie or r.random() < .25 or any(q[1] <= 2.5 for q in ya)): continue
        x = float(np.clip(s, 1.4, L - 1.4)) if L > 2.8 else L / 2; k = next((q for q in ya if abs(x - q[0]) < (1.8 + q[1]) / 2 + .15), None)
        if k: x = k[0] + (np.sign(s - k[0]) or 1.) * ((1.8 + k[1]) / 2 + .15)
        if abs(x - s) > max(w, .8) + .3 or not .9 < x < L - .9 or not cabe(x, 1.8): continue
        ya.append((float(x), 1.8, chica)); pie = pie[1:]
    return ya, [q for q in coche + pie if cabe(q[0], q[1] + 1.1)]


def _con_fondo(S, P, a, b, G, chica, ya=()):
    """Un portón de coches que da a una pared no sirve de entrada: se corre por la fachada hasta donde haya patio detrás; si no lo hay en ningún sitio, queda en puerta de a pie."""
    L = np.linalg.norm(b - a); out = list(ya)
    for s, w, n in G:
        pide = 3.8 if w > 2.5 else 1.3; libre = lambda x, w_: all(abs(x - q[0]) > (w_ + q[1]) / 2 + .7 for q in out)
        if _fondo(S, P, a, b, s, w) < pide or not libre(s, w):
            for w_, n_, p_ in ((w, n, pide), (1.8, chica, 1.3))[:2 if w > 2.5 else 1]:
                C = [x for x in np.arange(w_ / 2 + .5, L - w_ / 2 - .5, .5) if libre(x, w_)]; F = [(x, _fondo(S, P, a, b, x, w_)) for x in C]; F = [q for q in F if q[1] >= p_]
                if F: s, w, n = float(min(F, key=lambda q: abs(q[0] - s))[0]), w_, n_; break
            else:
                if out: continue          # ya hay por dónde entrar
                if w > 2.5 and L > 2.8: w, n = 1.8, chica
        out.append((s, w, n))
    return out


def portones(S, units):
    """Decide las puertas de cada solar antes de levantar nada, para que la calle se construya sabiendo dónde entra el coche y dónde la gente."""
    for u in units:
        r = S.dado("portón", u["c"]); u["puertas"] = []; u["huecos"] = {}; u["principal"] = -1; P, E = u["P"], u["E"]
        if len(P) < 3 or u.get("abierto") or u.get("mal"): continue
        cand = [(np.linalg.norm(P[(k + 1) % len(P)] - P[k]), k) for k, e in enumerate(E) if e[0] in ("vía", "frente")]; k = u["principal"] = max((c for c in cand if c[0] > 5), default=(0, -1), key=lambda t: t[0] * (1.6 if E[t[1]][0] == "vía" and E[t[1]][1] == u.get("via") else 1))[1]
        if k < 0:                                              # casa de fondo, sin calle delante: se entra andando por el lado que da al campo
            lado = [(e[0] == "libre", np.linalg.norm(P[(j + 1) % len(P)] - P[j]), j) for j, e in enumerate(E) if e[0] in ("libre", "fondo") and np.linalg.norm(P[(j + 1) % len(P)] - P[j]) > 5]; u["interior"] = not lado
            if lado: _, L, j = max(lado); st = acento.cerca(S, u, u["fondo"] if E[j][0] == "fondo" else u["lado"]); u["huecos"][j] = [(L / 2, 1.8, entrada(S.W, st, u["c"])[1])] if st else []
            continue
        a, b = P[k], P[(k + 1) % len(P)]; L = np.linalg.norm(b - a); st = acento.cerca(S, u, u["frente"]); ent = entrada(S.W, st, u["c"]); G = []
        if u.get("entrada") is not None and st: gw = u.get("paso", 0) or 4.4; G = [(float(np.clip((u["entrada"] - a) @ (b - a) / L, gw / 2 + .5, max(L - gw / 2 - .5, gw / 2 + .5))), gw, ent[0])]
        elif st is None: G = [(L / 2, 3., None)]
        else:
            gw = u.get("paso", 0) or (4.4 if L > 11 and r.random() < .75 else 0); s = L / 2 if u.get("centro") else L * (r.uniform(.12, .3) if r.random() < .5 else r.uniform(.7, .88)); s = float(np.clip(s, gw / 2 + .5, L - gw / 2 - .5)) if L > gw + 1 else L / 2
            if gw: G.append((s, gw, ent[0]))
            if (L > gw + 7 or not gw) and not u.get("centro"): q = L * .5 if abs(s - L * .5) > gw / 2 + 1.6 else (L * .22 if s > L / 2 else L * .78); G.append((q, 1.8, ent[1]))
        if st is not None and u.get("entrada") is None: ya, G = _enfrenta(u, a, b, G, ent[1], ent[0], r); G = _con_fondo(S, P, a, b, G, ent[1], ya)
        for j, e in enumerate(E):                              # en la esquina, la puerta que da a la otra calle también tiene su cancela
            if j == k or e[0] not in ("vía", "frente"): continue
            p, q = P[j], P[(j + 1) % len(P)]; st_ = acento.cerca(S, u, u["frente"]) if np.linalg.norm(q - p) > 4 else None; H = [t for t in _miran(u, p, q, 6.) if t[0] < (6. if t[2] == "portón" else 2.6)] if st_ is not None else []
            if H: ent_ = entrada(S.W, st_, u["c"]); u["huecos"][j] = _enfrenta(u, p, q, [], ent_[1], ent_[0], r)[0]
        u["huecos"][k] = G; u["puertas"] = [(a + (b - a) * s_ / L, w, "Brick" in str(n)) for s_, w, n in G]


def trace(S, units, shared=None):
    """Levanta los cercados: primero las lindes entre vecinos, una vez por pareja, y luego el resto."""
    pair = {}
    for i, u in enumerate(units):
        u["pasos"] = []; P, E = u["P"], u["E"]
        if len(P) < 3 or u.get("abierto") or u.get("mal"): continue
        for k, e in enumerate(E):
            if e[0] == "vecino": pair.setdefault(e[1], []).append((i, P[k], P[(k + 1) % len(P)]))
    for (i, j), segs in pair.items():
        a, b = max(segs, key=lambda t: np.linalg.norm(t[2] - t[1]))[1:]; v = (b - a) / max(np.linalg.norm(b - a), 1e-9); I = sorted(tuple(sorted(((p - a) @ v, (q - a) @ v))) for _, p, q in segs); m = [list(I[0])]
        for p, q in I[1:]:
            if p <= m[-1][1] + .8: m[-1][1] = max(m[-1][1], q)
            else: m.append([p, q])
        st = next((acento.cerca(S, x, x["lado"]) for x in (units[i], units[j]) if x["lado"]), None)
        S.dado("linde", a)
        dentro = [x for x in (units[i], units[j]) if x.get("interior") and not x["pasos"]]          # rodeada de vecinos por todas partes: tiene paso por el patio de uno de ellos
        for p, q in sorted(m, key=lambda t: t[0] - t[1]):
            o = chain(S, a + v * p, a + v * q, st, [((q - p) / 2, 1.8, entrada(S.W, st, dentro[0]["c"])[1])] if dentro and st and q - p > 5 else ()); [x["pasos"].append((*z, v)) for x in dentro for z in o]; dentro = [] if o else dentro
    for u in units:
        P, E = u["P"], u["E"]
        if len(P) < 3 or u.get("abierto") or u.get("mal"): continue
        main = u["principal"]; S.dado("cerca", u["c"])
        for k, e in sorted(enumerate(E), key=lambda t: t[0] == main):          # la fachada, la última: su portón ya encuentra en pie los muros de los que se cuelga
            if e[0] == "vecino": continue
            a, b = P[k], P[(k + 1) % len(P)]; L = np.linalg.norm(b - a); st = u["frente"] if e[0] in ("vía", "frente") else u["fondo"] if e[0] == "fondo" else u["lado"]
            if k == main and u.get("frente") is None: u["pasos"].append(((a + b) / 2, 3., (b - a) / L)); continue
            if st is None: continue
            st = acento.cerca(S, u, st); G = u["huecos"].get(k, [])
            for p, w in chain(S, a, b, st, G): u["pasos"].append((p, w, (b - a) / L))
    for u in units:                                            # a la casa sin cerca se entra por donde nadie más ha puesto la suya
        k = u.get("principal", -1); P = u["P"]
        if k < 0 or len(P) < 3 or u.get("frente") is not None or len(u["pasos"]) != 1: continue
        a, b = P[k], P[(k + 1) % len(P)]; L = np.linalg.norm(b - a); v = (b - a) / L; p, w, d = u["pasos"][0]; s0 = float((p - a) @ v)
        for s in sorted(np.arange(min(w / 2, L / 2), max(L - w / 2, L / 2) + .01, .5), key=lambda s: abs(s - s0)):
            if not len(S.sol.hits(np.array([*(a + v * s), *v, w / 2 + .1, .5]), (EDIFICIO, CERCA, POSTE))): u["pasos"] = [(a + v * s, w, d)]; break
