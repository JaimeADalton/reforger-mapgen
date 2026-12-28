"""¿Se nota el copiar y pegar? Dos medidas, calculadas igual en las referencias y en el mapa generado.

ritmo: parte de los objetos que forman filas de cuatro o más piezas iguales a distancias iguales.
parecido: cuánto se parece el repertorio de objetos de cada casa al de sus vecinas (0 nada, 1 idéntico)."""
import numpy as np
from scipy.spatial import cKDTree

from .solid import verde


def rhythm(xy, model, lo=2.2, hi=45., tol=.05):
    """Marca cada punto que tiene al menos dos iguales más, equidistantes y alineados, a un lado o repartidos."""
    out = np.zeros(len(xy), bool)
    for m in np.unique(model):
        i = np.nonzero(model == m)[0]
        if not 4 <= len(i) <= 60000: continue
        p = xy[i]; t = cKDTree(p); k = min(7, len(i)); d, j = t.query(p, k); hit = np.zeros(len(i), bool)
        for c in range(1, k):
            v = p[j[:, c]] - p; ln = d[:, c]; ok = (ln > lo) & (ln < hi); e = tol * ln + .12
            f = lambda n: t.query(p + v * n)[0] < e * (1 if abs(n) < 2 else 1.5)
            a, b, z = f(-1), f(2), f(3); hit |= ok & ((a & b) | (b & z) | (a & f(-2)))
        out[i] = hit
    return out


def likeness(home, xy, model, R=15., k=4):
    """Índice de Jaccard ponderado entre el repertorio de cada casa y el de sus k vecinas más próximas."""
    t = cKDTree(xy); n = int(model.max()) + 1; Q = t.query_ball_point(home, R); C = [np.bincount(model[q], minlength=n) if len(q) else None for q in Q]; nb = cKDTree(home).query(home, k + 1)[1][:, 1:]; out = []
    for a, js in zip(range(len(home)), nb):
        if C[a] is None or C[a].sum() < 5: continue
        s = [np.minimum(C[a], C[b]).sum() / max(np.maximum(C[a], C[b]).sum(), 1) for b in js if C[b] is not None and C[b].sum() >= 5]
        if s: out.append(np.mean(s))
    return np.array(out)


def report(W):
    skip = ("Marcas", "Cercados", "Lindes", "Contención", "Aceras", "Cultivos", "Tendido", "Plantas", "Restos", "Rocas", "Cementerio"); T = [(q[0], q[1], q[2], l) for l, v in W.items.items() if l not in skip for q in v]; nm = np.unique([t[0] for t in T], return_inverse=True)[1]; xy = np.array([(t[1], t[2]) for t in T]); tree = np.array([t[0][:2] == "t_" for t in T]); small = np.array([not verde(t[0]) for t in T]); H = np.array([(b["x"], b["z"]) for b in W.buildings if b["type"] == "vivienda"])
    B = cKDTree(np.array([(b["x"], b["z"]) for b in W.buildings])); near_ = B.query(xy)[0] < 60; R = rhythm(xy, nm); L = likeness(H, xy[small], np.unique(nm[small], return_inverse=True)[1]); return {"ritmo_objetos_%": round(100 * float(R[small & near_].mean()), 1), "ritmo_árboles_pueblo_%": round(100 * float(R[tree & near_].mean()), 1), "parecido_p50_p80": np.round(np.percentile(L, [50, 80]), 3).tolist()}
