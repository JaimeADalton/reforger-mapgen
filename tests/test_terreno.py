"""Lo que se aplana tiene que fundirse con la ladera: nunca un corte a escuadra ni un cantil enterrado.

    python tests/test_terreno.py [semilla]

Pone una explanada militar y un conjunto de casas en terraza sobre laderas de todas las inclinaciones y al borde de un cantil; después levanta
relieves enteros y comprueba que los valles tallados por los ríos encuentran la montaña sin paredones."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapgen import costa, entornos, islotes, militar, relieve, terrain, terrazas  # noqa: E402
from mapgen.core import CELL, Config, World, bil, escuadra, pega, talud, tangents  # noqa: E402

N = 257


def mundo(H):
    W = World(Config(seed=1, size=int((N - 1) * CELL))); W.H = H.astype(np.float32); W.nat = W.H.copy(); W.river_d = np.full(H.shape, 1e3, np.float32); W.river_s = np.ones(H.shape, np.float32); W.road_d = np.full(H.shape, 1e3, np.float32); return W


def laderas():
    Z, X = np.mgrid[0:N, 0:N] * CELL; c = N * CELL / 2
    for p in (.05, .15, .3, .45, .6, .8, 1.1, 1.6):
        for g in (0., 27., 45., 78.): a = np.radians(g); yield f"ladera del {round(p * 100)} % a {g:.0f}°", 400 + p * ((X - c) * np.cos(a) + (Z - c) * np.sin(a))
        yield f"cresta del {round(p * 100)} %", 400 - p * np.abs(X - c - .3 * (Z - c))
    for d in (8., 20., 35.): yield f"cantil a {d:.0f} m", np.where(X - c > d, 360., 400.) + .05 * Z


def desbordes(W):
    """Orilla que queda por debajo del agua: (metros, hueco, sitio) del peor río. Se mira la cresta más alta entre el borde del agua y donde acaba la mota."""
    o = []
    for L in W.rivers:
        t = tangents(L.p); n = np.c_[-t[:, 1], t[:, 0]]; w = np.asarray(L.w, float) * np.ones(len(L.p))
        for g in (-1, 1):
            P = np.stack([np.clip(L.p + n * (g * (w + 2 + a * (12 + 1.8 * w)))[:, None], 0, W.cfg.size - 2) for a in np.linspace(0, 1, 14)], 1); R = bil(W.river_d, P.reshape(-1, 2)).reshape(P.shape[:2]); c = np.where(R > 5, bil(W.H, P.reshape(-1, 2)).reshape(P.shape[:2]), -99).max(1); m = W.cfg.size / 2
            k = (np.abs(L.p - m) < m - 18).all(1) & (L.y > .3) & (R.min(1) >= 4) & (c < L.y - .05); i = int(np.argmax(np.where(k, L.y - c, 0)))
            if k.sum() * 5 > 20: o.append((int(k.sum() * 5), round(float(L.y[i] - c[i]), 2), *L.p[i].round().astype(int).tolist()))
    return sorted(o, reverse=True)


def recto(p, tol=3.):
    """El tramo más largo que no se aparta tres metros de una recta."""
    b = 0.; j = 0
    for i in range(0, len(p) - 2, 3):
        j = max(j, i + 2)
        while j < len(p):
            d = p[j] - p[i]; l = max(float(np.hypot(*d)), 1e-6)
            if np.abs((p[i:j + 1] - p[i]) @ np.array([-d[1], d[0]]) / l).max() > tol: break
            j += 1
        b = max(b, float(np.linalg.norm(p[min(j, len(p)) - 1] - p[i])))
    return b


def llanos(W, L):
    """Los tramos de un cauce que no van encajados: en el fondo de una garganta un tramo recto es natural."""
    p = np.asarray(L.p); t = tangents(p); n = np.c_[-t[:, 1], t[:, 0]]; z = [bil(W.H, np.clip(p + n * o, 0, W.cfg.size - 2)) - L.y for o in (-45., 45.)]; k = ndimage.uniform_filter1d(np.minimum(*z), 21) < 12.; c = np.flatnonzero(np.diff(np.r_[False, k, False].astype(int))); return [p[i:j] for i, j in zip(c[::2], c[1::2])] or [p[:2]]


def relieve_entero(a):
    e, v, s = a; c = Config(seed=s, entorno=e, variante=v, size=4096); ent = entornos.aplica(c); W = terrain.build(c); W.ent = ent; terrain.hydrology(W); d = desbordes(W); q = [(round(l), "caño" if getattr(L, "canal", False) else "río") for L in W.rivers for l in [max(recto(q) for q in llanos(W, L))] if l > 250. + 5. * float(np.median(L.w))]; costa.esteros(W); relieve.crags(W); escuadra(W); return f"{v}, semilla {s}", W.cortes, d, q


def islote_vecino():
    """Un islote sembrado cerca de tierra: su ventana pisa la costa, y la costa tiene que quedar como estaba."""
    n = 801; Z, X = np.mgrid[0:n, 0:n] * CELL; mal = []
    for k, h in enumerate(("cabezo", "rasa", "cuesta")):
        W = World(Config(seed=k, size=int((n - 1) * CELL))); W.H = np.clip((X + .3 * Z - 1130.) * .12, -30, 40).astype(np.float32); H0 = W.H.copy(); islotes.pon(W, np.array([800., 800.]), 170., 20., h, np.random.default_rng(k)); escuadra(W)
        if W.cortes: mal.append(f"islote {h} junto a la costa: corte a escuadra {W.cortes[0]}")
        if (d := float((H0 - W.H)[H0 > 0].max())) > .05: mal.append(f"islote {h}: hunde {d:.1f} m de la costa vecina")
        if W.H[395:406, 395:406].max() < 2.: mal.append(f"islote {h}: no emerge")
        for fondo in (-14., -26., -38.):                       # en mar abierto, el trozo cuadrado que se talla no puede notarse en el fondo
            for R in (100., 150., 215.):
                W = World(Config(seed=k, size=int((n - 1) * CELL))); W.H = np.full((n, n), fondo, np.float32); w = islotes.pon(W, np.array([800., 800.]), R, 24., h, np.random.default_rng(k + 7)); m = np.abs(W.H - fondo) > .3; i, j = np.nonzero(m); esq = [(i.min(), j.min()), (i.min(), j.max()), (i.max(), j.min()), (i.max(), j.max())]
                if any(m[max(a - 6, 0):a + 7, max(b - 6, 0):b + 7].any() for a, b in esq): mal.append(f"islote {h} de {R:.0f} m a {-fondo:.0f} m de fondo: deja una esquina en el mar")
    return mal


def main(semilla=1):
    mal = islote_vecino(); n = 0; t = np.linspace(0, 60, 301)
    for p in (.3, .45, .55, .85): q = np.diff(talud(t, p)); mal += [f"el talud {p} no se empina siempre"] * bool((np.diff(q) < -1e-3).any())
    W = mundo(np.zeros((N, N))); w = (slice(40, 80), slice(50, 90)); q = np.zeros((40, 40)); q[12:28, 12:28] = 3.; pega(W, w, q, "bien"); mal += ["pega avisa de un relleno que muere dentro"] * bool(W.cortes); q[:, 5:] = 3.; pega(W, w, q, "mal"); mal += ["pega no avisa de un corte a escuadra"] * (not W.cortes)
    W = mundo(np.zeros((N, N))); pega(W, (slice(0, 40), slice(0, N)), np.r_[np.full((30, N), 2.), np.zeros((10, N))], "borde"); mal += ["pega toma el borde del mapa por un corte"] * bool(W.cortes)
    c = N * CELL / 2
    for nombre, H in laderas():
        for lado in (6., 24., 60.):
            W = mundo(H); net = SimpleNamespace(relleno=None, k=2, h=np.zeros((N // 2 + 1,) * 2)); F = c + np.array([[-1, -.7], [1, -.7], [1, .7], [-1, .7]]) * lado; M = militar.mancha(W, F); militar.explana(W, net, M); n += 1
            if W.cortes: mal.append(f"explanada de {2 * lado:.0f} m en {nombre}: corte a escuadra {W.cortes[0]}")
            gz, gx = np.gradient(W.H.astype(float), CELL); s = np.hypot(gx, gz)[ndimage.binary_erosion(M)]          # dentro, sin la fila del pie
            if s.max() > .06: mal.append(f"explanada de {2 * lado:.0f} m en {nombre}: no queda llana")
            if "cantil" in nombre and lado < 10 and np.abs(W.H - H)[np.abs(np.mgrid[0:N, 0:N] * CELL - c).max(0) > 46].max() > .3: mal.append(f"explanada de {2 * lado:.0f} m en {nombre}: entierra el cantil")
        for yaw in (0., 35., 90.):
            W = mundo(H); S = SimpleNamespace(W=W, edge=np.full(H.shape, 99.), pad=np.zeros(H.shape, bool), moved=np.zeros(H.shape, bool), ajeno=lambda w: 1.); terrazas.asienta(S, {"x": c, "z": c, "yaw": yaw, "cota": float(H[N // 2, N // 2]), "llano": False}); n += 1
            if W.cortes: mal.append(f"terraza a {yaw:.0f}° en {nombre}: corte a escuadra {W.cortes[0]}")
    Q = [("montana", "gran valle", semilla), ("montana", "alpino", semilla), ("montana", "dos valles y un puerto", semilla), ("mediterraneo", "isla", semilla), ("tropical", "selva de valles", semilla), ("arido", "mesas y cañones", semilla), ("mediterraneo", "colinas interiores", 65)]          # la última, fija: una mota de río rellenaba la ladera y acababa en un cortado recto de 6 m
    Q += [("artico", "tundra de lagos", semilla), ("tropical", "delta", semilla), ("montana", "altiplano", semilla)]          # con lagos, las motas tienen que seguir ahí; los caños del delta se trazan aparte
    with ProcessPoolExecutor(4) as p: R = list(p.map(relieve_entero, Q))
    mal += [f"{q}: el valle acaba en {len(c)} paredones {c[:4]}" for q, c, _, _ in R if c] + [f"{q}: el río queda por encima de su orilla en {len(d)} sitios {d[:4]}" for q, _, d, _ in R if d] + [f"{q}: un {t[0][1]} corre recto {t[0][0]} m" for q, _, _, t in R if t]
    print(f"{n} asientos sobre {len(list(laderas()))} laderas y {len(Q)} relieves enteros: {len(mal)} fallos"); [print("  ", m) for m in mal[:20]]; return not mal


if __name__ == "__main__": sys.exit(0 if main(int(sys.argv[1]) if len(sys.argv) > 1 else 1) else 1)
