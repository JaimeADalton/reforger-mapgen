"""Por dónde se entra de verdad a cada edificio y el sitio que hay que dejarle.

Cada casa trae sus puertas y sus portones medidos (data/vanos.json). Delante de cada uno se reserva suelo libre antes de amueblar nada:
el paso de una persona ante una puerta, el morro de un coche ante un garaje. Ni un banco, ni una maceta, ni una mata lo pisan."""
import json
import re

import numpy as np

from .core import DATA, bil
from .solid import CERCA, EDIFICIO, LOSA, OBJETO, POSTE, ROCA, SUELO, TRONCO, box, foot, kind, quad, rot, verde

_V = {}
RASO = re.compile(r"[Dd]ecal|^Litter|^Posters|^Garbage(Generic|Food|Med)|^FallenLeaves|^Cardboard_\d|^Manhole|^DrainChannel|^BranchTrash|^Entry_Block|^Carpet|^(Tile|Asphalt)Pavement|^Blanket|TirePrint|Puddle")          # lo que se pisa sin levantar el pie, y el propio peldaño
FONDO = {"puerta": 1.5, "portón": 3.4}          # metros libres delante de cada una
RESERVA = 1.9          # una mata se mide por donde de verdad estorba, no por la punta de sus hojas


def vanos(n):
    """[(clase, x, z, rumbo hacia fuera, medio ancho, umbral, porche)] en ejes propios; vacío si no se conocen."""
    if not _V: _V.update(json.loads((DATA / "vanos.json").read_text("utf8")))
    return _V.get(n, ())


def salidas(b):
    """Los huecos de un edificio puesto en el mundo: [(clase, punto, dirección hacia fuera, medio ancho, umbral, porche)]."""
    if "yaw" not in b: return []                               # una obra que solo ocupa su sitio, sin casa
    R = rot(b["yaw"]); o = np.array([b["x"], b["z"]]); out = []
    for c, x, z, g, w, y, p in vanos(b["pf"]): a = np.radians(g); out.append((c, o + R @ np.array([x, z]), R @ np.array([np.sin(a), np.cos(a)]), w, y, p))
    return out


def claros(b, corto=0.):
    """El suelo que se reserva delante de cada hueco, como huellas: [(cx, cz, ux, uz, semiancho, semifondo)]."""
    out = []
    for c, p, d, w, y, e in salidas(b): f = FONDO[c] + 1.6 * max(y - .15, 0.) + e - corto; out.append(np.array([*(p + d * (f / 2 + .08)), d[1], -d[0], w + (.12 if c == "puerta" else .05), f / 2]))
    return out


def estorba(q):
    """La huella con la que una pieza cierra el paso, o None si se pasa por encima o por debajo."""
    n = q[0]
    if RASO.search(n): return None
    k = kind(n)
    if k == LOSA: return None
    B = box(n)
    if B[4] * q[4] < .12 or B[1] * q[4] + q[5] > 1.9: return None
    f = foot(n, q[1], q[2], q[3], q[4])
    if k == TRONCO: return f
    if k == SUELO and (verde(n) or n[:2] in ("p_", "c_", "b_")): return np.array([q[1], q[2], 1., 0., *[float(np.clip(.6 * min(B[3] - B[0], B[5] - B[2]) / 2 * q[4], .1, .9))] * 2])          # hasta donde estorban sus hojas, no solo su pie
    return f


def tapadas(W, capas=None):
    """[(edificio, salida, [(capa, índice)])]: huecos con algo delante. Se mira medio palmo menos de lo que se reserva."""
    from scipy.spatial import cKDTree
    from .solid import pen
    I, F = [], []
    for l, Q in W.items.items():
        if l == "Marcas" or capas and l not in capas: continue
        for i, q in enumerate(Q):
            if q[8] != "cierre" and (q[8] != "sobre" or q[5] < 0. and kind(q[0]) == SUELO) and (f := estorba(q)) is not None: I.append((l, i)); F.append(f)
    if not F: return []
    F = np.array(F); t = cKDTree(F[:, :2]); out = []; r = float(np.hypot(F[:, 4], F[:, 5]).max())
    for j, b in enumerate(W.buildings):
        for h, c in enumerate(claros(b, .3)):
            k = np.array(t.query_ball_point(c[:2], min(r, 9.) + float(np.hypot(c[4], c[5]))), int)
            if len(k): k = k[pen(c, F[k]) > .06]
            if len(k): out.append((j, h, [I[x] for x in k]))
    return out


def ruta(T, front, q):
    """Por dónde se va de la puerta de casa a la cancela q: recto si la puerta mira a la calle; si no, doblando la esquina."""
    f = front[3]; t = rot(front[1])[:, 0]; P = [v for v in T if v[0] == "puerta"] or T
    c, p, d, w, y, e = max(P, key=lambda v: 2. * (v[2] @ f > .7) - .04 * float(np.linalg.norm(v[1] - q)))
    a = p + d * (.4 + e); s = p + d * (1.4 + e + 1.6 * max(y - .15, 0.))
    if d @ f > .7 or (q - s) @ d > 0 and (q - s) @ f > 0: return [a, s, q]
    k = np.sign((s - front[0]) @ t) or 1.; return [a, s, front[0] + t * k * (front[2] + 1.1) + f * .9, q] if abs(d @ t) > .7 else [a, s, front[0] + t * k * (front[2] + 1.1) - f * float((front[0] - s) @ f), front[0] + t * k * (front[2] + 1.1) + f * .9, q]


BLANDO = ("Plantas", "Arbustos", "Árboles", "Rocas", "Detalle", "Cultivos", "Labranza", "Calle", "Parque", "Monte", "Restos")          # capas de las que se puede apartar algo sin que caiga nada más


def despeja(W):
    """Último repaso: lo que haya acabado delante de una puerta por no pasar por el tablero se aparta."""
    from .repara import _quitar
    F = {q for *_, Q in tapadas(W, BLANDO) for q in Q}
    if F: _quitar(W, sorted(F))
    W.log["puertas_despejadas"] = len(F)
