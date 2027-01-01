"""Un cambio de ajuste solo mueve lo que toca: sin tropa, o con otro bosque, el resto del mapa se queda donde estaba.

    python tests/test_estabilidad.py [semilla]

Genera el mismo mapa tres veces (tal cual, con militar=0 y con otro bosque) hasta colocar las casas, y mide qué parte sigue en su sitio: de carreteras y
caminos, a más de 250 m de las instalaciones que cambian y de sus accesos; de calles y casas, en los pueblos que no tienen nada de eso a menos de 150 m."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapgen import costa, entornos, network, relieve, street, terrain, towns  # noqa: E402
from mapgen.core import Config, calca, resample, rifa, sentido, suerte  # noqa: E402

MAPAS = [("templado", "valle fluvial"), ("montana", "gran valle")]
CASOS = {"tal cual": {}, "sin tropa": {"militar": 0.}, "otro bosque": {"forest": .22}}
PIDE = {"sin tropa": {"carreteras": .93, "calles": .97, "caminos": .75, "casas de pueblo": .85}, "otro bosque": {"carreteras": .97, "calles": .97, "caminos": .75, "casas de pueblo": .9}}


class Alto(Exception): pass


def alto(*_, **__): raise Alto


def genera(q):
    e, v, s, k = q; c = Config(seed=s, entorno=e, variante=v, size=4096, fijos=tuple(k), **k); ent = entornos.aplica(c); W = terrain.build(c); W.ent = ent; terrain.hydrology(W); costa.esteros(W); relieve.crags(W); network.build(W); street.surface = alto
    try: towns.build(W)
    except Alto: pass
    V = {n: np.vstack([L.p for L in W.roads if L.kind in K] or [np.zeros((0, 2))]) for n, K in (("carreteras", ("asfalto",)), ("calles", ("calle",)), ("caminos", ("tierra", "pista forestal", "sendero")))}
    B = [b for b in W.buildings if b["nuc"] >= 0 and not b.get("tropa")]; V["casas de pueblo"] = np.array([(b["x"], b["z"]) for b in B]).reshape(-1, 2)
    return V, [b["pf"] for b in B], [np.asarray(p["F"]["mundo"], float) for p in W.pois if "F" in p], np.vstack([L.p for L in W.roads if network.castrense(L)] or [np.zeros((0, 2))]), len(W.log.get("sin_camino") or []), np.array([[*N["p"], N["r"]] for N in W.nuclei])


def iguales(A, B, lejos=250., pueblo=150.):
    """Parte de cada cosa que está en los dos mapas, lejos de lo que solo está en uno."""
    propias = lambda X, Y: [o for o in X[2] if not any(np.linalg.norm(o.mean(0) - q.mean(0)) < 1. for q in Y[2])]; X = [*propias(A, B), *propias(B, A), *([] if len(A[3]) == len(B[3]) and np.allclose(A[3], B[3]) else [A[3], B[3]])]; X = [resample(np.vstack([x, x[:1]]), 10.) if len(x) < 40 else x for x in X if len(x)]; T = cKDTree(np.vstack(X)) if X else None; o = {}
    ca, cb = A[0]["caminos"], B[0]["caminos"]; C = np.vstack([ca[cKDTree(cb).query(ca)[0] > 2.], cb[cKDTree(ca).query(cb)[0] > 2.]]) if len(ca) and len(cb) else np.zeros((0, 2)); C = cKDTree(C) if len(C) else None          # sin una base, otra granja ocupa su solar, y su camino puede entrar en un pueblo lejano
    for n in A[0]:
        t = m = 0
        for P, Q, p, q in ((A[0][n], B[0][n], A[1], B[1]), (B[0][n], A[0][n], B[1], A[1])):
            if not len(P) or not len(Q): continue
            if T is None: f = np.ones(len(P), bool)
            elif n in ("calles", "casas de pueblo"): N = A[5]; f = (T.query(N[:, :2])[0] - N[:, 2] > pueblo)[np.argmin(np.linalg.norm(P[:, None] - N[:, :2], axis=2) / N[:, 2], axis=1)]
            else: f = T.query(P)[0] > lejos

            if n == "casas de pueblo" and C is not None: N = A[5]; f = f & (C.query(N[:, :2])[0] > N[:, 2])[np.argmin(np.linalg.norm(P[:, None] - N[:, :2], axis=2) / N[:, 2], axis=1)]
            d, j = cKDTree(Q).query(P); ok = d < 2.
            if n == "casas de pueblo": ok &= np.array([a == q[i] for a, i in zip(p, j)])
            t += int(f.sum()); m += int((ok & f).sum())
        o[n] = (m / t if t else 1., t)
    return o


def piezas():
    """Los dados y la calca, por separado."""
    mal = []; r = np.random.default_rng(5); w = np.array([1., 2., 3., 4.]); P = r.uniform(0, 4000, (4, 2)); n = np.bincount([rifa(w, suerte(P, np.random.default_rng(i))) for i in range(6000)], minlength=4) / 6000
    if np.abs(n - w / 10).max() > .03: mal.append(f"el sorteo con pesos no los respeta: {n.round(3)}")
    if not all(np.array_equal(suerte(P[k], np.random.default_rng(3)), suerte(P, np.random.default_rng(3))[k]) for k in ([2], [3, 0], [1, 2, 3])): mal.append("la suerte de un punto depende de los demás")
    t = np.linspace(0, 1, 400)[:, None]; b = resample(np.c_[t * 1500, 90 * np.sin(t * 9)], 5.)
    for k in range(5, 60, 7):                                  # se le recorta un cabo y se le da la vuelta: los puntos que quedan son los mismos
        for x in (resample(resample(b, 1.)[k:], 5.), resample(resample(b, 1.)[k:], 5.)[::-1]):
            y = calca(x, [b], 4); d = cKDTree(b).query(y)[0]; l = np.linalg.norm(np.diff(y, axis=0), axis=1)
            if np.mean(d < 1e-6) < .97 or not np.allclose(y[[0, -1]], x[[0, -1]]) or l.min() < 2.4 or l.max() > 8.6: mal.append(f"la calca no conserva los puntos al recortar {k} m: {100 * np.mean(d < 1e-6):.0f} %, pasos de {l.min():.1f} a {l.max():.1f} m")
    if not (np.array_equal(sentido(b[::-1][40:], [b]), b[:-40]) and np.array_equal(sentido(b[30:], [b]), b[30:])): mal.append("una vía recortada no recupera el sentido del molde")
    return mal


def main(semilla, MAPAS=MAPAS, otras=2):
    mal = piezas(); corto = []; Q = [(e, v, semilla, k) for e, v in MAPAS for k in CASOS.values()]
    with ProcessPoolExecutor(4) as X: R = list(X.map(genera, Q))
    for i, (e, v) in enumerate(MAPAS):
        T = dict(zip(CASOS, R[i * len(CASOS):])); A = T["tal cual"]; print(f"{e}, {v}, {semilla}: {len(A[2])} instalaciones, {len(A[1])} edificios de pueblo")
        if A[4]: mal.append(f"{v}: {A[4]} instalaciones sin camino")
        if len(A[2]) <= len(T["sin tropa"][2]): mal.append(f"{v}: no hay tropa con la que comparar")
        for c, m in PIDE.items():
            o = iguales(A, T[c]); print(f"   {c}: " + ", ".join(f"{n} {100 * x:.0f} % de {t}" for n, (x, t) in o.items())); falta = [f"{v}, {c}: no hay {n} que comparar" for n in m if o[n][1] < 30]; corto += [(e, v)] * (bool(falta) and otras > 0 and (e, v) not in corto); mal += falta if not otras else []; mal += [f"{v}, {c}: solo queda en su sitio el {100 * o[n][0]:.0f} % de {n}" for n, x in m.items() if o[n][1] >= 30 and o[n][0] < x]
    print(f"{len(mal)} fallos"); [print("  ", m) for m in mal]
    if corto: print("poca muestra: se repite con otra semilla", corto)
    return (not corto or main(semilla + 1, corto, otras - 1)) and not mal


if __name__ == "__main__": sys.exit(0 if main(int(sys.argv[1]) if len(sys.argv) > 1 else 3) else 1)
