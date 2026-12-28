"""Rocas grandes pegadas a su ladera.

Una laja de granito es una cara con una espalda casi plana: de pie en una cuesta deja una zanja detrás. Aquí se tumba hacia el monte lo justo, y se hunde,
hasta que la espalda queda dentro de la tierra y solo asoma la cara. Donde ninguna inclinación lo consigue, esa roca no va."""
import json
from functools import lru_cache

import numpy as np

from .core import DATA, bil
from .solid import borde

VUELCO = np.radians(np.arange(0, 74, 6.))


@lru_cache(None)
def formas(): return {n: {k: np.array(v) for k, v in q.items()} for n, q in json.loads((DATA / "rocas_forma.json").read_text("utf8")).items()}


def _mundo(P, x, z, yaw, sc, pitch, roll=0.):
    """Puntos de la pieza en planta y altura sobre su origen. P: n×3; pitch puede ser un vector."""
    X, Y, Z = (P * sc).T; r = np.radians(roll); p = np.asarray(pitch)[..., None]; X, Y = X * np.cos(r) + Y * np.sin(r), Y * np.cos(r) - X * np.sin(r); h = Y * np.cos(p) + Z * np.sin(p); w = Z * np.cos(p) - Y * np.sin(p); a = np.radians(yaw); return x + X * np.cos(a) + w * np.sin(a), z + w * np.cos(a) - X * np.sin(a), h, X, w


def holgura(W, n, x, z, yaw, sc, dy, pitch, roll=0.):
    """Altura sobre el terreno de la espalda (lado del monte) y de la cara (lado del valle)."""
    G = formas()[n]; y0 = bil(W.H, np.array([[x, z]]))[0] + dy; o = []
    for k in ("espalda", "cara"): px, pz, h, X, _ = _mundo(G[k], x, z, yaw, sc, np.radians(pitch), roll); o.append((y0 + h - bil(W.H, np.clip(np.c_[px.ravel(), pz.ravel()], 0, W.cfg.size - 2.1)), X.ravel()))
    return o


def apoya(W, n, x, z, yaw, sc, roll=0., aire=.35, visto=.16):
    """(dy, cabeceo) con los que la roca asoma lo más posible sin dejar hueco por detrás, o None."""
    G = formas()[n]; h0 = float(bil(W.H, np.array([[x, z]]))[0]); alto = np.ptp(G["cara"][:, 1]) * sc; V = VUELCO if "Cliff" in n else VUELCO[:9]
    def q(k): px, pz, h, X, _ = _mundo(G[k], x, z, yaw, sc, V, roll); return h - (bil(W.H, np.clip(np.stack([np.broadcast_to(px, h.shape).ravel(), np.broadcast_to(pz, h.shape).ravel()], 1), 0, W.cfg.size - 2.1)).reshape(h.shape) - h0), X
    e, _ = q("espalda"); c, X = q("cara"); t, _ = q("arriba"); dy = aire * np.sqrt(sc) - np.percentile(e, 94, axis=1); col = np.digitize(X, np.linspace(X.min(), X.max(), 7)[1:-1]); pie = np.max([c[:, col == k].min(1) for k in np.unique(col)], 0); dy = np.minimum(dy, -.4 - pie); dy = np.minimum(dy, .30 * alto + 1. - np.percentile(c, 88, axis=1))          # la espalda, enterrada · el pie, hincado en toda su anchura · no sobresale como un bloque posado
    v = (c + dy[:, None] > .25).mean(1); g = v - .10 * V; k = int(np.argmax(g)); return (float(dy[k]), float(np.degrees(V[k]))) if v[k] > visto else None


def huecos(W, tope=1.):
    """Rocas de ladera mal asentadas: (índice, metros). Hueco detrás: la espalda asoma por encima del terreno del monte. Al aire: el pie no llega al suelo en algún tramo de su anchura."""
    o = []
    for i, q in enumerate(W.items.get("Rocas", [])):
        if q[0] not in formas() or not ("Cliff" in q[0] or "GraniteRock" in q[0]): continue
        (e, _), (c, X) = holgura(W, *q[:8]); col = np.digitize(X, np.linspace(X.min(), X.max(), 7)[1:-1]); detras = float(np.percentile(e, 94)); pie_ = float(np.max([c[col == k].min() for k in np.unique(col)]))
        if detras > tope or pie_ > .05: o.append((i, "hueco tras la roca" if detras > tope else "roca en el aire", max(detras, pie_)))
    return o


def pie(n, x, z, yaw, sc, pitch, roll=0.):
    """Rectángulo en planta de una roca tumbada (mismo formato que solid.foot)."""
    G = formas()[n]; P = np.vstack([G["cara"], G["arriba"], G["espalda"]]); px, pz, h, X, w = _mundo(P, x, z, yaw, sc, np.radians(pitch), roll); X, w = X.ravel(), w.ravel(); m = h.ravel() > np.percentile(h, 30); a, b, c, d = X[m].min(), X[m].max(), w[m].min(), w[m].max(); r = np.radians(yaw); u, v = (a + b) / 2, (c + d) / 2
    return np.array([x + u * np.cos(r) + v * np.sin(r), z + v * np.cos(r) - u * np.sin(r), np.cos(r), -np.sin(r), (b - a) / 2 * .8, (d - c) / 2 * .8])


def repasa(W):
    """Con el terreno ya definitivo, cada roca de ladera se vuelve a ajustar; la que ya no encaja se retira."""
    P = W.items.get("Rocas", []); n = [0, 0]; Q = []; edge = getattr(getattr(W, "site", None), "edge", None)
    for q in P:
        if q[8] == "ladera":
            a = apoya(W, q[0], q[1], q[2], q[3], q[4], q[7])
            f = borde(pie(*q[:5], a[1], q[7])) if a else None
            if a is None or f.min() < 2 or f.max() > W.cfg.size - 2 or edge is not None and bil(edge, f).min() < .4: n[1] += 1; continue          # no apoya o, al tumbarse más, invade una calzada o se sale del mapa
            q = (*q[:5], a[0], a[1], q[7], "ladera"); n[0] += 1
        Q.append(q)
    if P: W.items["Rocas"] = Q
    W.log["rocas_de_ladera"] = n
