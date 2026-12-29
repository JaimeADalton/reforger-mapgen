"""Los ríos, brazos, lagos, valles, montañas y acantilados que se piden, salen; y donde no caben, el informe lo dice.

    python tests/test_orografia.py

Levanta solo el relieve y el agua de una docena de pedidos y mide lo que ha quedado en el terreno, no lo que el programa dice que ha puesto."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapgen import costa, entornos, orografia, terrain  # noqa: E402
from mapgen.core import CELL, Config, near  # noqa: E402

PEDIDOS = [  # entorno, variante, semilla, lado, lo que se pide
    ("templado", "bocage costero", 5, 2048, {}), ("templado", "bocage costero", 5, 2048, {"rios": "0"}), ("templado", "bocage costero", 5, 2048, {"rios": "6"}), ("templado", "bocage costero", 5, 2048, {"lagos": "4", "brazos": "2"}),
    ("templado", "bocage costero", 5, 2048, {"acantilados": "no"}), ("templado", "bocage costero", 5, 2048, {"acantilados": "muchos"}), ("sabana", "llanura de acacias", 5, 2048, {"montanas": "5"}), ("montana", "gran valle", 12, 2048, {"valles": "3"}),
    ("mediterraneo", "calas", 42, 2048, {"valles": "3", "rios": "3"}), ("costero", "rías y acantilados", 176, 2048, {"valles": "2", "rios": "4", "acantilados": "bastantes", "brazos": "1"}), ("tropical", "delta", 3, 2048, {"brazos": "4"}), ("templado", "media montaña", 18, 4096, {"valles": "4", "rios": "7", "lagos": "6", "montanas": "6", "brazos": "4"}),
    ("montana", "gran valle", 43, 2048, {"valles": "3", "rios": "4", "encuentro": "juntos"}), ("montana", "gran valle", 43, 2048, {"valles": "3", "rios": "3", "encuentro": "sueltos"}), ("sabana", "llanura de acacias", 5, 2048, {"rios": "6", "encuentro": "juntos"}), ("mediterraneo", "calas", 42, 2048, {"valles": "2", "rios": "3", "encuentro": "juntos"})]


def min_d(W, p):
    """Metros de cada punto al río más próximo: por donde entra o sale un río, la orilla del lago está abierta."""
    return np.min([cKDTree(L.p).query(p)[0] for L in W.rivers], 0) if W.rivers else np.full(len(p), 1e3)


def liso():
    """Un escarpe rompe la ladera por una línea; el resto de la ladera sigue tan lisa como estaba, sin la trama del ruido con que se dibuja."""
    N = 1025; Z, X = np.mgrid[:N, :N] * CELL; H = (20 + 150 * np.exp(-((X - 1000) ** 2 + (Z - 1050) ** 2) / 5e5)).astype(np.float32); peor = 0.
    for s in range(4):
        H1, L = orografia.cortados(H, Config(seed=s, size=2048, relief=170, acantilados="muchos")); D = H1 - H; quieto = nd.maximum_filter(np.hypot(*np.gradient(D, CELL)), 9) < .35; peor = max(peor, float(np.abs(nd.laplace(D))[quieto].max()) if L else 9.)
    return peor


def levanta(q):
    e, v, s, t, k = q; c = Config(seed=s, size=t, name="p", entorno=e, variante=v, **k); E = entornos.aplica(c); W = terrain.build(c); W.ent = E; terrain.hydrology(W); costa.esteros(W); H = W.H; o = {"mal": [f"{x}" for x in terrain.sueltos(W)] + [f"corte {x}" for x in W.cortes], "dice": orografia.recuento(W)}
    if not np.isfinite(H).all(): o["mal"].append("cotas que no son números")
    propios = [L for L in W.rivers if not getattr(L, "brazo", False)]; o["rios"] = len(propios); o["brazos"] = sum(bool(getattr(L, "brazo", False)) for L in W.rivers); o["lagos"] = len(W.lakes); o["alto"] = float(H.max()); o["cantil"] = orografia.cantil(W)
    for i, L in enumerate(W.rivers):
        if (np.diff(L.y) > .02).any(): o["mal"].append(f"el río {i} sube")
        if getattr(L, "brazo", False):          # un brazo sale de un río y vuelve a uno o al mar, y deja una isla en medio
            R = min(propios, key=lambda M: np.linalg.norm(M.p - L.p[0], axis=1).min()); a = np.linalg.norm(R.p - L.p[0], axis=1).min(); b = min(np.linalg.norm(M.p - L.p[-1], axis=1).min() for M in propios); k = len(L.p) // 3
            if a > R.w.max() + 1: o["mal"].append(f"el brazo {i} no sale de ningún río")
            if b > R.w.max() + 1 and near(H, L.p[-1:])[0] > -.1: o["mal"].append(f"el brazo {i} no llega a ningún sitio")
            if min(np.linalg.norm(R.p - p, axis=1).min() for p in L.p[k:-k]) < 15: o["mal"].append(f"el brazo {i} va pegado a su río")
    for l in W.lakes:          # la orilla de un lago no puede quedar por debajo del agua
        m = l["m"]; z, x = l["o"][1], l["o"][0]; h = H[z:z + m.shape[0], x:x + m.shape[1]]; borde = nd.binary_dilation(m, iterations=2) & ~m; Z, X = np.nonzero(borde); lejos = min_d(W, np.c_[(X + x) * CELL, (Z + z) * CELL]) > 22; borde[Z[~lejos], X[~lejos]] = False; bajo = float((h[borde[:h.shape[0], :h.shape[1]]] < l["y"] - .6).mean()) if borde.any() else 0.
        if bajo > .12: o["mal"].append(f"lago que se derrama por el {bajo * 100:.0f} % de la orilla")
    return q, o


def altas():
    """Una sierra de mucho desnivel llega cerca de lo pedido con laderas de montaña de verdad, y sin pedirlo nadie toca la erosión."""
    import numpy as np
    from mapgen import entornos, terrain
    from mapgen.core import Config
    c = Config(seed=7, size=3072, entorno="montana", variante="alpino", relief=950., fijos=("relief",)); entornos.aplica(c); H = terrain.build(c).H[::4, ::4]; g = np.degrees(np.arctan(np.hypot(*np.gradient(H, 8.)))); q = np.percentile(g, (50, 80, 95))
    d = Config(seed=7, size=3072, entorno="montana", variante="alpino"); entornos.aplica(d)
    return [f"montañas altas: {t}" for t, mal in ((f"{H.max():.0f} m de 950", not 800 < H.max() < 1100), (f"laderas de {q.round()}", q[0] > 36 or q[1] > 43 or q[2] > 53), ("la erosión cambia sin pedirlo", terrain.porte(d) != 1.)) if mal]


def main():
    mal = altas(); R = []
    with ProcessPoolExecutor(4) as X:
        for (e, v, s, t, k), o in X.map(levanta, PEDIDOS):
            n = f"{e}, {v}, {s}, {t / 1024:g} km, {k or 'sin pedir nada'}"; R.append(o); mal += [f"{n}: {x}" for x in o["mal"]]; print(n, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in o.items() if a != "mal"}, flush=True)
            for a, b in k.items():
                if a == "acantilados": continue
                if a == "encuentro":
                    m, todos = o["dice"][a]
                    if b == "juntos" and (m < todos or todos < 2) or b == "sueltos" and m > 1: mal.append(f"{n}: de {todos} ríos, {m} acaban en el mismo")
                    continue
                hay = o["dice"].get(a, -1); falta = int(b) - hay
                if a in ("rios", "lagos") and o[a] != hay: mal.append(f"{n}: el informe dice {hay} {a} y hay {o[a]}")
                if falta > max(1, int(b) // 4) or int(b) == 0 and hay: mal.append(f"{n}: se pidieron {b} {a} y han salido {hay}")
    if not R[4]["cantil"] < R[0]["cantil"] < R[5]["cantil"] or R[5]["cantil"] < .6 or R[4]["cantil"] > .08: mal.append(f"los acantilados no obedecen: {[round(R[i]['cantil'], 2) for i in (4, 0, 5)]}")
    if not R[1]["rios"] < R[0]["rios"] < R[2]["rios"]: mal.append("los ríos no obedecen")
    if (q := liso()) > .8: mal.append(f"los escarpes dejan una trama de {q:.2f} m en la ladera")
    print(f"trama de los escarpes {q:.3f} m"); print("\n".join(mal) or "todo lo pedido está en el terreno"); return bool(mal)


if __name__ == "__main__":
    sys.exit(main())
