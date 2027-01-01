"""Configuración, reglas, catálogo y utilidades compartidas."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import zlib

import numpy as np
from numba import njit
from scipy import ndimage as nd
from scipy.spatial import cKDTree

DATA = Path(__file__).parent / "data"
CIVILES = ("zona industrial", "puerto industrial", "puerto deportivo", "estación de mercancías", "subestación")          # las grandes obras civiles siguen el camino de las militares: se proyectan enteras, se reservan y nadie se les mete dentro
CELL = 2.0          # paso del terreno (m), el de casi todos los mapas de referencia


class NoCabe(Exception):
    """Algo pedido no encuentra sitio con este reparto de pueblos. Con otro trazado puede que sí."""


@dataclass
class Config:
    seed: int = 1
    size: int = 4096                 # m; múltiplo de 256 (una tesela)
    name: str = "MapaGenerado"
    relief: float = 230.0            # desnivel objetivo (m)
    sea_side: str = "s"              # n s e o, "isla" o "" (interior)
    forest: float = 0.38             # fracción de tierra arbolada
    crops: float = 0.13
    river: float = 1.75              # ensanche del río principal (referencias: láminas de 7 a 38 m, lo normal 15–25)
    crags: float = 1.1               # peñascos por km²
    plots: float = 1.0               # abundancia de huertas en mosaico junto a los pueblos
    ways: float = 5.4                # km de vía por km² (las cinco mejores referencias: 4,9–11)
    scattered: float = 6.5           # casas de campo por km², fuera de los pueblos
    nuclei_km2: float = 0.62         # núcleos de 8 o más edificios por km² (referencias: 0,5–1,2)
    biggest: int = 78                # edificios del núcleo mayor
    rank_exp: float = 0.83           # ley rango-tamaño medida
    detail: float = 1.0
    estacion: str = "auto"           # primavera, verano, otoño o invierno; auto = la que toque según el entorno y la semilla (ver estacion.py)
    autumn: bool = False             # suelos con los tonos del otoño: lo decide la estación
    entorno: str = "templado"        # ver entornos.py
    solo_base: bool = False          # sin paquetes de piezas de terceros
    traza: int = 0                   # otro trazado sobre el mismo relieve: cambia el azar de los caminos en adelante
    forma: dict = None               # forma del relieve y sus ajustes; la elige el entorno si no se da
    fijos: tuple = ()                # parámetros que fija quien pide el mapa: el entorno no los toca
    remate_recto: bool = False       # remates de acera: no = el arco sale de la calzada hacia atrás; sí = canto recto a la calzada y arco por detrás
    variante: str = ""               # variante del entorno; vacío = la elige la semilla
    militar: float = 1.0             # cuánta presencia militar: 0 ninguna, 1 la de las referencias
    aeropuerto: str = "auto"         # auto, no, pista (de avanzada), aeródromo o base (aérea)
    puerto_naval: str = "auto"       # auto, no, apostadero (de lanchas) o base (naval)
    isla_fortificada: str = "auto"   # auto, no o si
    puertos: str = "auto"            # puertos civiles: auto, no, industrial, escalonado (el industrial, en niveles), deportivo o ambos
    atalayas: str = "auto"           # observatorios en cota, con su abrigo y su pista: auto, no o cuántos
    electricidad: str = "auto"       # subestaciones y líneas: auto, no, si, pequeña, mediana o grande
    castillo: str = "auto"           # castillo en ruinas: auto (en la mitad de las comarcas que lo admiten), no o si (siempre que haya un alto donde quepa)
    presa: str = "auto"              # embalse con su presa: auto (de vez en cuando, si hay una cerrada que lo pida), no o si
    mercancias: str = "auto"         # estación de mercancías: auto, no o si (y con ella, el ferrocarril)
    industria: str = "auto"          # auto, no, si o cuántas zonas industriales
    caracter: str = "auto"           # clase de comarca: auto, equilibrada, ciudad, villas, frondosa, caseríos, huerta, obrera y los extremos: solitaria, silenciosa, aldeas, densísima o frente (ver caracter.py)
    nieve: str = "auto"              # auto, ninguna, poca, media, mucha o el tanto por ciento de tierra nevada, de 0 a 90; solo donde el entorno tiene nieve (ártico y montaña)
    lagos: str = "auto"              # auto, no, si (cubetas de hielo que acaban en lago) o cuántos
    valles: str = "auto"             # cuántos valles mayores, separados por sus divisorias (ver orografia.py)
    montanas: str = "auto"           # cuántas montañas
    acantilados: str = "auto"        # auto, no, pocos, bastantes o muchos: en la costa, y tierra adentro como escarpes
    rios: str = "auto"               # cuántos ríos, contando los afluentes; 0, ninguno
    encuentro: str = "auto"          # cómo se encuentran ríos y valles: juntos (todos acaban en uno), sueltos (cada uno por su lado)
    brazos: str = "auto"             # cuántas bifurcaciones: un río que se parte y vuelve a juntarse, o que llega al mar por dos bocas
    silueta: str = "auto"            # forma del relieve: auto, la del paisaje; o una de entornos.SILUETA
    playas: float = 1.               # anchura de las playas, sobre la que trae la costa
    suelos: int = 7                  # suelos que caben en un bloque de 64 m, en los dos formatos del Workbench: hasta 7 (de 5 bits) o 5 (de 8 bits, algo más ligero de pintar)
    trazado: str = "auto"            # cómo crecen los pueblos: auto, según la región y el sitio; o una de poblados.FORMA, que entonces manda en casi todos
    separacion: float = 1.           # distancia entre casas: menos de 1 aprieta, más de 1 afloja
    plazas: float = 1.               # plazas, parques y mercados
    arbolado: float = 1.             # árboles dentro de los pueblos
    granjas: float = 1.              # destinos del campo, sobre lo que trae la región; 0, ninguno
    ruinas: float = 1.
    cabanas: float = 1.
    ermitas: float = 1.
    miradores: float = 1.
    canteras: float = 1.             # y aserraderos
    lindes: str = "auto"             # cómo se cierran las fincas: auto, muro, seto, arboles, mixto o nada
    guerra: float = -1.              # daños de guerra, de 0 a 1; negativo, los que pida el carácter
    fob: str = "auto"                # cuántas bases de cada clase: auto o un número (caben las que el terreno admita)
    cop: str = "auto"
    op: str = "auto"
    controles: str = "auto"
    campamentos: str = "auto"
    hora: str = "auto"               # auto, amanecer, mañana, mediodía, tarde, ocaso o noche
    factores: dict = None            # «forest=x1.5»: parte de lo que el paisaje traiga y lo multiplica (ver ajuste())
    bando: str = ""                  # quién guarnece el mapa: US, URSS o FIA; vacío = lo decide el entorno
    limpiar_tableros: bool = False   # despeja la vegetación bajo el pavimento de hormigón


@lru_cache(None)
def rules():
    return json.loads((DATA / "rules.json").read_text("utf8"))


def par(name, q=1):
    """Valor medido en los mapas de referencia: q=0 p20, 1 mediana, 2 p80."""
    def f(x):
        if x is None: return None
        if isinstance(x, dict): return {k: f(v) for k, v in x.items()}
        if x and isinstance(x[0], (int, float)): return x[q]
        return [f(v) for v in x]
    return f(rules()["parámetros"][name]["p20_p50_p80"])


@lru_cache(None)
def catalog():
    d = json.loads((DATA / "catalog.json").read_text("utf8"))
    d["por_nombre"] = {}
    for p, e in sorted(d["prefabs"].items(), key=lambda t: (t[0].startswith("PrefabLibrary"), -t[1]["n"])):
        e["path"] = p
        d["por_nombre"].setdefault(p.rsplit("/", 1)[-1][:-3], e)
    q = DATA / "paquetes.json"; d["paquetes"] = {}
    if q.exists():                                             # piezas de paquetes públicos: solo existen si el entorno activa su paquete
        k = json.loads(q.read_text("utf8")); d["paquetes"] = k["paquetes"]
        for p, e in k["prefabs"].items(): e["path"] = p; e.setdefault("det", ""); d["por_nombre"].setdefault(p.rsplit("/", 1)[-1].removesuffix(".et"), e)
    for p, e in json.loads((DATA / "militares.json").read_text("utf8"))["prefabs"].items():          # piezas y escenas militares oficiales, con la caja de todo lo que llevan dentro
        n = p.rsplit("/", 1)[-1][:-3]; o = d["por_nombre"].get(n)
        if o is None: d["por_nombre"][n] = {**e, "path": p, "cat": "militar", "det": "", "talla": -1, "rel": bool(e.get("rel")), "pl": e.get("pl", "none")}
        elif "bb" not in o and o["path"] == p: o["bb"] = e["bb"]
        elif o["path"] == p and o.get("cat") in ("otro", "objeto", "militar") and not n.startswith("Sandbag") and max(e["bb"][3] - e["bb"][0], e["bb"][5] - e["bb"][2]) < 4.: a, b = o["bb"], e["bb"]; o["bb"] = [min(a[0], b[0]), a[1], min(a[2], b[2]), max(a[3], b[3]), max(a[4], b[4]), max(a[5], b[5])]          # un palé mide lo que mide con su carga
        if d["por_nombre"][n]["path"] == p: d["por_nombre"][n].update({k: e[k] for k in ("srv", "zona") if k in e}, conjunto=e["n"])
    cuerpo = json.loads((DATA / "cercas.json").read_text("utf8")); m = medidas()
    for n, e in d["por_nombre"].items():                       # el prefab puede traer su propia escala: la caja del modelo no la cuenta
        s = m["escala"].get(e["path"])
        if s: e["propia"] = s
        if s and "bb" in e and e["cat"] not in NATURALES: e["bb"] = [round(v * s, 3) for v in e["bb"]]
        if n in m["caja"]: e["bb"] = m["caja"][n]
        if n in cuerpo: e["bb"] = [cuerpo[n][0], *e["bb"][1:3], cuerpo[n][1], *e["bb"][4:]]          # el muro empieza donde empieza su cuerpo, no su zócalo
        if n in m["terrazas"]["conjuntos"]: e["bb"] = [-14., -5.2, -16.4, 14.6, 17., 11.3]; e["frente"] = [0, 1., 99, 20.]
    return d


NATURALES = ("árbol", "arbusto", "planta", "roca", "calcomanía")          # su tamaño lo fija quien las coloca


@lru_cache(None)
def medidas():
    """Medidas tomadas en el motor: escala propia de cada prefab, cajas corregidas y pared real de los edificios (analysis/edificios.py)."""
    return json.loads((DATA / "edificios.json").read_text("utf8"))


ACTIVOS = set()          # paquetes de terceros que puede usar el mapa en curso
TRAD = {}                # pieza → sustitutas en el entorno en curso; lista vacía = no pinta nada aquí


def trad(name, k=0):
    """Pieza que ocupa el lugar de otra en este entorno, o None si allí no tiene sentido."""
    q = TRAD.get(name)
    return name if q is None else q[int(k) % len(q)] if len(q) else None


def pf(name):
    """Prefab oficial por nombre corto; falla con claridad si no existe."""
    e = catalog()["por_nombre"].get(name)
    if e is None:
        raise KeyError(f"prefab no catalogado: {name}")
    return e


SOLO_BASE = [False]       # mapa pedido sin paquetes de terceros: lo fija entornos.aplica


def has(name):
    e = catalog()["por_nombre"].get(name); return e is not None and ("paquete" not in e or e["paquete"] in ACTIVOS)


MAPA = [None]          # la configuración del mapa en curso


def permitidos(cfg):
    """Paquetes que puede llevar este mapa: los de su entorno y su variante, el ferrocarril si tiene vía y, en las ciudades, los coches y los bloques de ArmaTerrainCore."""
    return set() if cfg.solo_base else ACTIVOS | ({"ArmaTerrainCore"} if cfg.entorno == "urbano" else set())


def vetada(name):
    """¿Es de un paquete que este mapa no puede llevar? Quien la coloca puede no haberlo mirado: aquí se para en cualquier caso."""
    k = catalog()["por_nombre"].get(name, {}).get("paquete"); return k is not None and (SOLO_BASE[0] or MAPA[0] is not None and k not in permitidos(MAPA[0]))


def _semilla(cfg): return cfg.seed if not cfg.traza else zlib.crc32(f"{cfg.seed}/{cfg.traza}".encode())


def rng(cfg, tag):
    """Azar propio de cada tarea. Depende también del entorno y la variante: la misma semilla en otro entorno es otra comarca, no la misma repintada."""
    return np.random.default_rng([_semilla(cfg), zlib.crc32(f"{cfg.entorno}|{cfg.variante}".encode()), *tag.encode()])


def azar(cfg, tag, *sitio):
    """El dado de un sitio: el de un pueblo, una calle, un solar. Sale de la semilla, la tarea y el lugar, nunca del turno, así que lo que se ponga o se quite en otra parte del mapa no lo altera."""
    k = [int(v) + (1 << 20) for v in np.rint(np.concatenate([np.atleast_1d(np.asarray(q, float)) for q in sitio]))] if sitio else []; return np.random.default_rng([_semilla(cfg), zlib.crc32(f"{cfg.entorno}|{cfg.variante}".encode()), *tag.encode(), *k])


def suerte(P, r):
    """Un número entre 0 y 1 propio de cada punto. No depende de cuántos puntos haya ni de en qué orden vengan: r solo pone la sal."""
    q = np.rint(np.asarray(P, float).reshape(-1, 2) * 4.).astype(np.int64).astype(np.uint64); sal = np.uint64(r.integers(1 << 62))
    with np.errstate(over="ignore"):
        h = (q[:, 0] * np.uint64(0x9E3779B97F4A7C15)) ^ (q[:, 1] * np.uint64(0xC2B2AE3D27D4EB4F) + sal); h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9); h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB); h ^= h >> np.uint64(31)
    return (h >> np.uint64(11)).astype(float) * 2. ** -53


def rifa(w, u):
    """Sorteo con pesos w y un número fijo por papeleta (u): cada una sale con probabilidad proporcional a su peso, como en r.choice, pero quitar una papeleta no cambia quién gana entre las demás."""
    w = np.asarray(w, float).ravel(); return int(np.argmin(np.where(w > 0, -np.log(np.maximum(np.asarray(u, float).ravel(), 1e-300)) / np.maximum(w, 1e-300), np.inf)))


def noise(shape, cell, lam, r, beta=2.0, lmin=None):
    """Ruido gaussiano de banda limitada: longitudes de onda entre lmin y lam (m), media 0 y desviación 1."""
    n = max(shape); f = np.fft.fftfreq(n, cell); g = np.fft.rfftfreq(n, cell)
    k = np.hypot(f[:, None], g[None]); k[0, 0] = 1
    a = k ** (-beta / 2) / (1 + (1 / (k * lam)) ** 6)
    if lmin: a = a * np.exp(-(k * lmin) ** 2)
    a[0, 0] = 0
    w = np.fft.irfft2(a * np.exp(2j * np.pi * r.random(k.shape)), (n, n))[:shape[0], :shape[1]]
    return ((w - w.mean()) / w.std()).astype(np.float32)


# Las versiones van declaradas y en orden fijo: si cada proceso las compilara según le llegan, dos mapas a la vez con la caché vacía se la estropearían.
@njit([f"f8[::1]({a}, f8[:, ::1], f8, f8[::1])" for a in ("f4[:, ::1]", "f8[:, ::1]", "f4[:, :]", "f8[:, :]")], cache=True)
def _tri(A, q, c, o):
    h, w = A.shape
    for i in range(len(q)):
        x, z = min(max(q[i, 0] / c, 0.), w - 1.0001), min(max(q[i, 1] / c, 0.), h - 1.0001); a, b = int(x), int(z); u, v = x - a, z - b
        o[i] = A[b, a] + (A[b, a + 1] - A[b, a]) * u + (A[b + 1, a] - A[b, a]) * v if u + v <= 1 else A[b + 1, a + 1] + (A[b + 1, a] - A[b + 1, a + 1]) * (1 - u) + (A[b, a + 1] - A[b + 1, a + 1]) * (1 - v)
    return o


def bil(A, xy, c=CELL):
    """Valor interpolado como lo hace el motor: cada celda son dos triángulos partidos por la diagonal (x+1,z)–(x,z+1). Comprobado con 2 997 rayos: error máximo 1,5 cm; bilineal, 36 cm."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    if A.dtype.kind == "f": return _tri(A, np.ascontiguousarray(xy), float(c), np.empty(len(xy)))
    return nd.map_coordinates(A, [xy[:, 1] / c, xy[:, 0] / c], order=1, mode="nearest")


def near(A, xy, c=CELL):
    xy = np.asarray(xy, float).reshape(-1, 2)
    return A[np.clip(np.rint(xy[:, 1] / c).astype(int), 0, A.shape[0] - 1), np.clip(np.rint(xy[:, 0] / c).astype(int), 0, A.shape[1] - 1)]


def slope_deg(H, c=CELL):
    gz, gx = np.gradient(H, c)
    return np.degrees(np.arctan(np.hypot(gx, gz))).astype(np.float32)


def talud(D, t):
    """Lo que un talud de pendiente t sube o baja a D metros de su pie: arranca tendido y se empina al alejarse. Así encuentra siempre la ladera
    a pocos metros, por inclinada que esté, y un cantil sigue siendo cantil, no un cono de tierra."""
    return np.interp(D, [0, 7, 13, 19, 25, 60], np.cumsum([0, 7 * t, 6 * (t + .35), 6 * (t + 1.2), 6 * (t + 3.), 35 * (t + 7.)]))


def pega(W, w, N, obra):
    """Única puerta para rehacer un trozo del relieve. Lo que se escribe tiene que morir antes del borde del trozo: si llega con un salto, el terreno
    queda cortado a escuadra; se anota en W.cortes y la auditoría lo da por fallo."""
    V = W.H[w]; N = np.asarray(N).reshape(V.shape).astype(V.dtype); q = np.abs(N - V); z, x = w[0].start, w[1].start; a, b = V.shape
    for l, i, j in ((q[0], z, None), (q[-1], z + a - 1, None), (q[:, 0], None, x), (q[:, -1], None, x + b - 1)):
        if (j if i is None else i) in (0, W.n - 1) or l.max(initial=0.) < .25: continue          # el borde del mapa no es un corte
        k = int(l.argmax()); W.cortes.append((obra, round(CELL * (x + k if j is None else j)), round(CELL * (z + k if i is None else i)), round(float(l.max()), 2)))
    W.H[w] = N


@njit(cache=True)
def _racha(H, u):
    """El escalón recto más largo entre dos filas seguidas: (casillas, fila, última columna)."""
    b = bi = bj = 0; m = H.shape[0]
    for i in range(m - 1):
        k = 0
        for j in range(H.shape[1]):
            d = abs(H[i + 1, j] - H[i, j]); v = max(abs(H[i, j] - H[i - 1, j]) if i > 0 else 9., abs(H[i + 2, j] - H[i + 1, j]) if i < m - 2 else 9.); k = k + 1 if d > u and v < .45 * d else 0
            if k > b: b, bi, bj = k, i, j
    return b, bi, bj


def desalinea(H, largo=70., salto=.7, tope=4.):
    """La ladera que se desmorona lo hace nodo a nodo, y a veces deja un banco de un metro largo que sigue la misma fila de la malla: la naturaleza no
    traza rectas de este a oeste. Ese banco se reparte en la ladera. Un cantil de verdad pasa de `tope` y no se toca. Devuelve (relieve, bancos repartidos)."""
    n = 0; H = np.ascontiguousarray(H).copy()
    for eje in (0, 1):
        A = H if eje == 0 else np.ascontiguousarray(H.T)
        for _ in range(40):
            k, i, j = _racha(A, salto)
            if k * CELL < largo or abs(float(A[i + 1, j - k // 2] - A[i, j - k // 2])) > tope: break
            z0, z1, x0, x1 = max(i - 11, 0), min(i + 13, A.shape[0]), max(j - k - 11, 0), min(j + 13, A.shape[1]); V = A[z0:z1, x0:x1]; Z, X = np.mgrid[z0:z1, x0:x1]
            w = smooth01((9. - np.abs(Z - i - .5)) / 6.) * smooth01((np.minimum(X - (j - k), j - X) + 10.) / 8.); A[z0:z1, x0:x1] = V + (nd.gaussian_filter(V, (2.2, 1.), mode="nearest") - V) * w; n += 1
        H = A if eje == 0 else np.ascontiguousarray(A.T)
    return H, n


def escuadra(W, largo=90., salto=.8):
    """Repasa el relieve terminado: un cantil natural no sigue la malla. Noventa metros de escalón en la misma fila son el borde de una ventana mal cosida."""
    rd = getattr(W, "river_d", None); T = W.H if rd is None or np.shape(rd) != W.H.shape else np.where(rd < 14., np.nan, W.H).astype(W.H.dtype)          # la orilla de un cauce es un escalón natural
    for eje, H in (("z", np.ascontiguousarray(T)), ("x", np.ascontiguousarray(T.T))):
        k, i, j = _racha(H, salto)
        if k * CELL >= largo: a, b = (j - k // 2) * CELL, i * CELL; W.cortes.append(("relieve", *(round(v) for v in ((a, b) if eje == "z" else (b, a))), round(float(abs(H[i + 1, j - k // 2] - H[i, j - k // 2])), 2)))


def fuera(P, Q):
    """Metros de cada punto de Q al borde del polígono P, lados incluidos; negativos dentro."""
    P, Q = np.asarray(P, float), np.atleast_2d(np.asarray(Q, float)); A, B = P, np.roll(P, -1, 0); d = B - A; v = Q[:, None] - A[None]
    t = np.clip((v * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-9), 0, 1); m = np.linalg.norm(v - t[..., None] * d, axis=-1).min(1)
    c = ((A[:, 1] > Q[:, None, 1]) != (B[:, 1] > Q[:, None, 1])) & (v[..., 0] < d[:, 0] * v[..., 1] / np.where(np.abs(d[:, 1]) < 1e-9, 1e-9, d[:, 1])); return np.where(c.sum(1) % 2 == 1, -m, m)


def smooth01(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def resample(p, step):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = max(2, int(round(d[-1] / step)) + 1); s = np.linspace(0, d[-1], n)
    return np.c_[np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])]


def radio(p):
    """Radio de la circunferencia que pasa por cada punto y sus dos vecinos."""
    a, b, c = p[:-2], p[1:-1], p[2:]; l = lambda u, v: np.linalg.norm(v - u, axis=1); S = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) / 2; return np.r_[1e9, l(a, b) * l(b, c) * l(a, c) / np.maximum(4 * S, 1e-9), 1e9]


@njit(cache=True)
def _abre(p, w, l, R, vueltas):
    n = len(p)
    for it in range(vueltas):
        peor = 0.
        for m in (1, 2, 4):
            tope = (m * l) ** 2 / R
            for i in range(m, n - m):
                a, b = i - m, i + m; dx = p[a, 0] + p[b, 0] - 2 * p[i, 0]; dy = p[a, 1] + p[b, 1] - 2 * p[i, 1]; d = np.sqrt(dx * dx + dy * dy); c = d - tope; s = w[a] + w[b] + 4 * w[i]
                if c <= 0 or s < 1e-9: continue
                if m == 1: peor = max(peor, c / tope)
                k = .6 * c / (s * d); p[a, 0] -= w[a] * k * dx; p[a, 1] -= w[a] * k * dy; p[b, 0] -= w[b] * k * dx; p[b, 1] -= w[b] * k * dy; p[i, 0] += 2 * w[i] * k * dx; p[i, 1] += 2 * w[i] * k * dy
        for i in range(n - 1):
            dx = p[i + 1, 0] - p[i, 0]; dy = p[i + 1, 1] - p[i, 1]; d = np.sqrt(dx * dx + dy * dy); s = w[i] + w[i + 1]
            if s < 1e-9 or d < 1e-9: continue
            k = (d - l) / (s * d); p[i, 0] += w[i] * k * dx; p[i, 1] += w[i] * k * dy; p[i + 1, 0] -= w[i + 1] * k * dx; p[i + 1, 1] -= w[i + 1] * k * dy
        if peor < .02 and it > 30: break


def abre(p, R, donde, quietos=(), alcance=85., paso=2.):
    """Abre una revuelta más cerrada que R. Alisarla no sirve: acerca el vértice a los brazos y la cierra más. Aquí el trazo se comporta como un alambre que no se deja doblar por debajo de R: conserva
    su largo y los brazos se separan lo justo, como el ensanche de una horquilla de montaña. donde: puntos del trazo que giran de más; quietos: sitios que no se mueven."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; a = int(np.searchsorted(s, s[min(donde)] - alcance)); b = min(int(np.searchsorted(s, s[max(donde)] + alcance)) + 1, len(p)); q = resample(p[a:b], paso); l = float(np.linalg.norm(np.diff(q, axis=0), axis=1).mean()); w = np.ones(len(q)); w[:3] = w[-3:] = 0.
    for c in quietos: w[np.linalg.norm(q - c, axis=1) < 16.] = 0.
    q = np.ascontiguousarray(q, float); _abre(q, w, l, R, 3000); d = np.linalg.norm(np.diff(p, axis=0), axis=1).mean(); return np.vstack([p[:a], resample(q, d), p[b:]])


def calca(p, moldes, corre=12, tol=.35):
    """Donde esta vía repite el trazo de otra conocida, toma sus mismos puntos. Un rodeo a dos kilómetros o un cabo recortado corren el reparto de toda la vía, y con él bocacalles y fachadas; así la diferencia se queda donde está.

    corre: puntos seguidos que han de coincidir para darlo por el mismo trazo."""
    T = []; libre = np.ones(len(p), bool)
    for q in moldes:
        if len(q) < corre + 2 or (q.max(0) < p.min(0) - 5).any() or (q.min(0) > p.max(0) + 5).any(): continue
        j = cKDTree(q).query(p)[1]; u = np.zeros(len(p)); e = np.full(len(p), 1e9)          # a qué altura del molde cae cada punto y a qué distancia de su eje
        for a in (np.maximum(j - 1, 0), np.minimum(j, len(q) - 2)):
            v = q[a + 1] - q[a]; f = np.clip(((p - q[a]) * v).sum(1) / np.maximum((v ** 2).sum(1), 1e-9), 0, 1); d = np.linalg.norm(q[a] + v * f[:, None] - p, axis=1); u, e = np.where(d < e, a + f, u), np.minimum(d, e)
        for s in (1, -1):
            k = 0
            while k < len(p):
                if e[k] > tol or not libre[k]: k += 1; continue
                m = k
                while m + 1 < len(p) and e[m + 1] < tol and libre[m + 1] and .4 < s * (u[m + 1] - u[m]) < 1.6: m += 1
                if m - k >= corre:
                    a, b = (int(np.ceil(u[k] - .02)), int(np.floor(u[m] + .02))) if s > 0 else (int(np.floor(u[k] + .02)), int(np.ceil(u[m] - .02))); T.append((k, m, q[a:b + 1] if s > 0 else q[b:a + 1][::-1])); libre[k:m + 1] = False
                k = m + 1
    if not T: return p
    T.sort(key=lambda t: t[0]); out = [p[:1]]; z = p[:1]; k0 = 0; largo = lambda q: float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())

    def une(q):
        """El trozo suelto entre dos calcos, repartido a cinco metros; nunca un paso corto, que daría una rampa falsa."""
        out.append(resample(q, 5.)[1:] if largo(q) > .1 else q[:0])
    for a, b, g in T:
        q = np.vstack([z, p[k0:a + 1] if a > 0 else p[:0]])
        while len(g) > 4 and .1 < largo(np.vstack([q, g[:1]])) < 3.6: g = g[1:]
        une(np.vstack([q, g[:1]])); k0 = b + 1; g = g[:-1] if len(g) > 4 and .1 < largo(np.vstack([g[-1:], p[k0:] if k0 < len(p) else p[-1:]])) < 3.6 else g; out.append(g[1:]); z = g[-1:]
    une(np.vstack([z, p[k0:] if k0 < len(p) else p[-1:]])); out = np.vstack(out); out[-1] = p[-1]; return out          # los cabos, clavados: de ellos cuelgan los cruces


def sentido(p, moldes):
    """La misma vía, recorrida hacia donde la recorre el molde con el que más trecho comparte. Un corte lejano puede soldarla del revés, y entonces su acera derecha pasa a ser la izquierda y los edificios cambian de lado."""
    v = 0
    for q in moldes:
        if (q.max(0) < p.min(0)).any() or (q.min(0) > p.max(0)).any(): continue
        d, j = cKDTree(q).query(p); v += int(np.sign(np.diff(j[d < .02])).sum())
    return p[::-1].copy() if v < 0 else p


def smooth(p, k=1):
    """Suaviza una línea sin mover sus extremos."""
    p = np.asarray(p, float)
    for _ in range(k): p = np.vstack([p[:1], (p[:-2] + 2 * p[1:-1] + p[2:]) / 4, p[-1:]])
    return p


def tangents(p):
    t = np.gradient(p, axis=0)
    return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)


@dataclass
class Line:
    kind: str                         # asfalto, tierra, pista forestal, sendero, calle, río
    p: np.ndarray                     # eje cada 5 m
    h: np.ndarray | None = None
    main: bool = False
    tag: str = ""


@dataclass
class World:
    cfg: Config
    H: np.ndarray = None
    land: np.ndarray = None
    acc: np.ndarray = None
    rivers: list = field(default_factory=list)
    lakes: list = field(default_factory=list)      # (polígono, cota)
    roads: list = field(default_factory=list)
    nuclei: list = field(default_factory=list)
    buildings: list = field(default_factory=list)  # dict(pf, x, z, yaw, type, nucleus)
    fields: np.ndarray = None
    items: dict = field(default_factory=dict)      # capa -> lista de (pf, x, z, yaw, scale, dy, pitch, roll, etiqueta)
    walls: list = field(default_factory=list)
    banc: np.ndarray = None                        # bancales: dueño de cada celda
    mota: np.ndarray = None
    surf: np.ndarray = None
    log: dict = field(default_factory=dict)
    cortes: list = field(default_factory=list)     # trozos de relieve que no murieron antes de su borde (core.pega)
    ent: dict = field(default_factory=lambda: {"clave": "templado", "nombre": "Europa templada", "variante": "", "rasgos": set(), "suelos": {}, "cielo": {}, "morfología": {}, "cultivos": {}})          # ficha del entorno: ver entornos.aplica

    @property
    def n(self):
        return self.H.shape[0]

    def alto(self, v):
        """Cota mínima habitable: en un delta la gente, los campos y el arbolado están a un palmo del agua."""
        return v * .42 if "delta" in self.ent["rasgos"] else v

    def add(self, layer, name, x, z, yaw=0., scale=1., dy=0., pitch=0., roll=0., tag="", tr=True):
        name = trad(name, x * 7 + z * 13) if tr else name
        if name is None or vetada(name): return
        e = catalog()["por_nombre"].get(name, {})
        if "paquete" in e and e.get("cat") == "objeto" and tag != "sobre" and .04 < abs(e.get("dy") or 0) < 1.2: dy += e["dy"] * scale          # cota habitual medida en los mapas que usan la pieza
        self.items.setdefault(layer, []).append((name, float(x), float(z), float(yaw) % 360, float(scale), float(dy), float(pitch), float(roll), tag))
