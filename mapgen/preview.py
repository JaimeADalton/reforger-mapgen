"""Vista cenital fiel: cada pieza se dibuja con su huella real, girada y a escala, para poder revisar el mapa a ojo."""
import re

import cv2
import numpy as np

from .core import CELL, bil, catalog, near, tangents
from .encuentros import visible
from .site import REAL
from .solid import CERCA, EDIFICIO, LOSA, OBJETO, POSTE, SUELO, TRONCO, foot, kind, quad

SUELOS = {"Grass_01": (112, 130, 72), "Grass_02": (124, 136, 80), "Grass_03": (138, 140, 84), "ForestDeciduous_01_Base": (104, 88, 60), "ForestConiferous_01_Base": (84, 76, 54), "ForestPine_01_Base": (112, 92, 64), "ForestDeciduous_02": (110, 96, 62), "ForestConiferous_02": (92, 84, 58), "Debris_Rock_01": (135, 130, 120), "Rock_01": (150, 148, 142), "Crop_Field_01": (190, 170, 98), "Crop_Field_02": (160, 128, 80), "BeachGrass_01": (170, 165, 110), "Pebbles_01": (196, 186, 160), "SeaBed_01": (70, 110, 130), "Pebbles_02": (120, 130, 130), "Dirt_02": (120, 100, 76), "Dirt_01": (150, 124, 92), "Concrete_01": (170, 170, 168), "Cobblestone_01_Wave": (140, 136, 130)}
TEJADO = {"vivienda": (176, 92, 70), "anexo": (146, 122, 98), "industrial": (122, 132, 150), "servicios": (204, 164, 84), "agrícola": (134, 88, 60)}
PIEZA = [(r"Flowerpot|Flower", (226, 92, 120)), (r"Wood(en)?|Plank|Log|Pallet|Bench|Table|Chair|Barrel|Crate|Ladder", (150, 108, 66)), (r"Hay|Straw", (214, 184, 92)), (r"Wreck|Tire|Tractor|Car_|Truck|Ural|UAZ", (70, 74, 82)), (r"Garbage|Bin|Contain|Dump", (66, 110, 96)), (r"Vegetable|Garden|Bed", (96, 140, 58)), (r"Grave|Calvary|Stone|Brick|Concrete|Gravel", (186, 182, 172)), (r"Cloth|Carpet|Tent|Camo|Canvas|Sandbag", (150, 146, 110)), (r"Lamp|Electric|Trans", (240, 220, 90))]
PIEZA = [(re.compile(a), b) for a, b in PIEZA]
_c = {}


def tone(n):
    if n not in _c: _c[n] = next((c for a, c in PIEZA if a.search(n)), (168, 150, 140))
    return _c[n]


def ground(W, x0, z0, m, k):
    """Suelo pintado y sombreado de un recorte de m metros con k píxeles por metro (norte arriba al final)."""
    n = int(m * k); g = lambda A, o=cv2.INTER_LINEAR: cv2.warpAffine(np.asarray(A, np.float32), np.float32([[1 / (k * CELL), 0, x0 / CELL], [0, 1 / (k * CELL), z0 / CELL]]), (n, n), flags=o | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    I = np.zeros((n, n, 3), np.float32)
    if getattr(W, "surf", None):
        for s, A in W.surf.items():
            a = g(A)
            if a.max() > 1: I += a[..., None] / 255 * np.array(SUELOS.get(s, (118, 130, 84)), np.float32)
    else: I[:] = (118, 130, 84)
    H = g(W.H); gz, gx = np.gradient(H, 1 / k); I *= np.clip(1 - .5 * (gx + gz) / np.sqrt(1 + gx ** 2 + gz ** 2), .45, 1.5)[..., None]; I[H < 0] = I[H < 0] * .4 + np.array([50, 90, 125]) * .6; I[(g(W.river_d) < 5.) & (H > 0)] = (74, 108, 128); return np.ascontiguousarray(np.clip(I, 0, 255).astype(np.uint8))


def render(W, x0, z0, m, k=8, trees=True, names=False):
    I = ground(W, x0, z0, m, k); o = np.array([x0, z0]); P = lambda q: np.rint((np.asarray(q) - o) * k * 16).astype(np.int32); lim = lambda p, r=12: x0 - r < p[0] < x0 + m + r and z0 - r < p[1] < z0 + m + r
    col = {"asfalto": (92, 92, 96), "tierra": (164, 138, 104), "calle": (150, 132, 108), "pista forestal": (140, 116, 84), "sendero": (158, 136, 106)}
    for L in sorted(W.roads, key=lambda q: (getattr(q, "firme", q.kind) in ("asfalto", "adoquín"), -["asfalto", "tierra", "calle", "pista forestal", "sendero"].index(q.kind))):
        if not ((L.p > o - 30) & (L.p < o + m + 30)).all(1).any(): continue
        for p_ in visible(L): t = tangents(p_); w = np.c_[-t[:, 1], t[:, 0]] * REAL[L.kind]; cv2.fillPoly(I, [P(np.vstack([p_[i] - w[i], p_[i + 1] - w[i + 1], p_[i + 1] + w[i + 1], p_[i] + w[i]])) for i in range(len(p_) - 1)], {"adoquín": (134, 126, 122), "empedrado": (150, 144, 136)}.get(getattr(L, "firme", ""), col[L.kind]), cv2.LINE_AA, 4)
    for n, q, w in getattr(W, "pavimento", []):
        for a, b in zip(q, q[1:]): v = (b - a) / max(np.linalg.norm(b - a), 1e-6); u = np.array([-v[1], v[0]]) * (w or .7) / 2; cv2.fillPoly(I, [P(np.array([a - u, b - u, b + u, a + u]))], (176, 174, 168) if w else (226, 200, 60) if "Yellow" in n else (70, 70, 72) if "Skid" in n else (240, 240, 240), cv2.LINE_AA, 4)
    Q = [(q[0], q[1], q[2], q[3], q[4], q[8], l) for l, v in W.items.items() if l != "Marcas" for q in v if lim(q[1:3])]
    for want in (LOSA, SUELO, CERCA, 6, OBJETO, 1, POSTE):
        for n, x, z, y, s, tag, l in Q:
            if kind(n) != want: continue
            f = foot(n, x, z, y, s)
            if want == SUELO:
                if n[1] == "_": cv2.circle(I, tuple(int(v) for v in P((x, z))), int((.55 if n[0] == "b" else .16) * k * 16 * s), (84, 116, 48) if n[0] == "b" else (116, 140, 62), -1, cv2.LINE_AA, 4)
                else: cv2.fillPoly(I, [P(quad(f))], (188, 182, 168), cv2.LINE_AA, 4)
                continue
            c = {1: (150, 176, 196) if "Fountain" in n else (214, 208, 196), LOSA: (178, 176, 172) if "Pavement" in n else (120, 128, 96), CERCA: (64, 48, 40), 6: (150, 150, 146), POSTE: (250, 214, 60)}.get(want, tone(n)); cv2.fillPoly(I, [P(quad(f))], c, cv2.LINE_AA, 4)
            if want in (OBJETO, 1): cv2.polylines(I, [P(quad(f))], True, tuple(int(v * .5) for v in c), 1, cv2.LINE_AA, 4)
            if want == LOSA: cv2.polylines(I, [P(quad(f))], True, (140, 138, 134), 1, cv2.LINE_AA, 4)
    for n, x, z, y, h in getattr(W, "bridges", []):
        if lim((x, z), 40): cv2.fillPoly(I, [P(quad(foot(n, x, z, y)))], (206, 204, 198), cv2.LINE_AA, 4)
    for b in W.buildings:
        if lim((b["x"], b["z"]), 45):
            q = quad(b["f"]); c = TEJADO.get(b["type"], (150, 120, 100)); cv2.fillPoly(I, [P(q)], c, cv2.LINE_AA, 4); f = b["f"]; a = f[:2] - f[2:4] * f[4], f[:2] + f[2:4] * f[4]
            if f[4] < f[5]: v = np.array([-f[3], f[2]]) * f[5]; a = f[:2] - v, f[:2] + v
            cv2.line(I, tuple(int(v) for v in P(a[0])), tuple(int(v) for v in P(a[1])), tuple(int(v * .72) for v in c), 1, cv2.LINE_AA, 4); cv2.polylines(I, [P(q)], True, tuple(int(v * .45) for v in c), 1, cv2.LINE_AA, 4)
    if trees:
        J = I.copy()
        for n, x, z, y, s, tag, l in Q:
            if kind(n) == TRONCO: b = catalog()["por_nombre"].get(n, {}).get("bb"); r = min((b[3] - b[0]) / 2 if b else 2.5, 4.2) * s; cv2.circle(J, tuple(int(v) for v in P((x, z))), int(r * k * 16), (58, 86, 40), -1, cv2.LINE_AA, 4)
        I = cv2.addWeighted(J, .5, I, .5, 0)
        for n, x, z, y, s, tag, l in Q:
            if kind(n) == TRONCO: cv2.circle(I, tuple(int(v) for v in P((x, z))), max(1, int(.22 * k)) * 16, (60, 44, 30), -1, cv2.LINE_AA, 4)
    return I[::-1]


def save(W, path, *a, **kw): cv2.imwrite(str(path), render(W, *a, **kw)[..., ::-1]) if str(path).isascii() else cv2.imencode(".png", render(W, *a, **kw)[..., ::-1])[1].tofile(str(path))
