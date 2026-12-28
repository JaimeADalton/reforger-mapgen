"""Cuánto se repite cada trasto alrededor de las casas: la vara con la que se midieron las referencias, aplicada al mapa terminado."""
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from .solid import OBJETO, box, kind
from .surtido import CUOTA, LIBRE, NATURAL, familia

FUERA = ("Militar", "Árboles", "Arbustos", "Plantas", "Rocas", "Cultivos", "Marcas", "Tendido", "Electricidad", "Señales", "Muelle", "Restos", "Infraestructura", "Parque", "Cementerio")


def reparto(W, radio=22.):
    """{familia: (parte de las casas que la tienen al lado, piezas por casa)}. Cada pieza cuenta solo para la casa que tiene más cerca."""
    H = np.array([b["f"][:2] for b in W.buildings if b["type"] in ("vivienda", "servicios")])
    if len(H) < 20: return {}
    Q = [q for l, v in W.items.items() if l not in FUERA for q in v if kind(q[0]) == OBJETO and not NATURAL.match(q[0]) and max(box(q[0])[3] - box(q[0])[0], box(q[0])[5] - box(q[0])[2]) < 2.4]
    d, j = cKDTree(H).query(np.array([q[1:3] for q in Q], float).reshape(-1, 2)); C = defaultdict(set); n = defaultdict(int)
    for q, e, i in zip(Q, d, j):
        if e < radio: f = familia(q[0]); C[f].add(int(i)); n[f] += 1
    return {f: (len(c) / len(H), n[f] / len(H)) for f, c in C.items()}


def cansinos(W):
    """Familias que se repiten más de lo que admite su cuota, con holgura para lo que ponen las calles y las huertas."""
    return sorted(((f, round(100 * a), round(b, 2)) for f, (a, b) in reparto(W).items() if a > 1.5 * CUOTA.get(f, LIBRE)[0] + .1), key=lambda t: -t[1])
