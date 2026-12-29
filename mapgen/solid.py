"""Colisiones con la huella real y orientada de cada pieza.

Todo lo que ocupa sitio pasa por aquí: una pieza solo se coloca si su rectángulo no penetra en ningún otro."""
import re

import numpy as np
from numba import njit

from .core import bil, has, medidas, pf

SUELO, EDIFICIO, CERCA, OBJETO, POSTE, TRONCO, ROCA, LOSA = range(8)
CONTIENE = re.compile(r"Retaining|^(Stone|Brick|Concrete)Wall")          # en la capa «Contención», lo que sostiene tierra: el muro de muelle y las paredes finas de bancal o de jardín
RAMAL = -10 ** 6                                               # grupo de los carriles que nacen de la línea general: la obra a la que sirven no choca con ellos
NOMBRE = ["suelo", "edificio", "cerca", "objeto", "poste", "tronco", "roca", "losa"]
_POSTE = re.compile(r"^(Lamp(Street|Industrial)|PowerLine|Powerline|Sign(?!Commercial)|FlagPole|StoneVerge|Sunshade(_01|Closed)|MessageBoardSmall|SurveyMarker|Birdhouse_01_pole|.*_[Pp]ole(_\w+)?$)")
_SUELO = re.compile(r"^(\w+Crop_01|Litter|Posters|Garbage(Generic|Food|Med|Amm)|Decal|AsphaltPavement_Decal|Blanket|Carpet_|Cardboard_(\d|Pile)|p_|c_|Manhole|DrainChannel|FallenLeaves|BranchTrash|Paddle|ShoppingBasket|BeerBottle|SodaBottle|FishingRope|Sandbag_01_(empty|single|found)|Entry_Block|TentFIA_01_floor)")
_LOSA = re.compile(r"^((Tile|Asphalt)Pavement|ConcretePanel_01_[A-D]$|ConcreteKerb|AirfieldMatting|Duckboard|CamoNet_(Small|Medium|Tent)|CanvasCover_(Large|Medium|Small)|ConcreteBridge)")
PASO = {"Wall_ATC_L3_5m_EP1": 5.32, "Wall_ATC_L2_5m_EP1": 5.0, "WoodenFence_01_8m": 7.94, "WoodenFence_01_4m": 3.94, "StoneWall_02_4m_v1": 3.83, "StoneWall_02_4m_v2": 3.84, "StoneWall_02_4m_v3": 3.82, "PoleFence_01_6m": 6.03, "PoleFence_01_6m_A": 6.03, "PoleFence_01_6m_B": 6., "PoleFence_01_3m": 3.,
        "WoodenFenceOld_01_8m": 8., "WoodenFenceOld_01_4m": 4., "WoodenFenceOld_01_2m": 2., "WoodenFence_02_8m": 8.5, "WoodenFence_02_4m": 4.06, "WoodenFence_02_2m": 2.06, "PoleFence_02_8m_A": 8., "PoleFence_02_8m_B": 8., "PoleFence_02_4m_A": 4., "StoneWall_01_8m": 7.6, "StoneWall_01_4m_A": 3.55, "StoneWall_01_4m_B": 3.6, "StoneWall_01_4m_A_V2": 3.55, "StoneWall_01_4m_B_V2": 3.6, "StoneWall_03_8m_A": 7.85, "StoneWall_03_8m_B": 7.85, "StoneWall_03_4m": 3.75, "StoneWall_03_2m": 1.8, "NetFence_01_4m_blue": 5., "NetFence_01_2m_blue": 2.5, "NetFence_01_4m_brown": 5., "NetFence_01_2m_brown": 2.5, "NetFence_01_4m_green": 5., "NetFence_01_2m_green": 2.5,
        "BrickWall_02_weathered_8m": 7.97, "BrickWall_02_weathered_4m": 3.97, "BrickWall_02_weathered_2m": 1.95, "BrickWall_02_2m": 1.95, "ConcreteWall_01_6m_A": 5.92, "ConcreteWall_01_6m_B": 5.93, "ConcreteWall_01_3m": 2.92, "CrashBarrier_01_8m_V1": 7.95, "StoneRetainingWall_01_8m": 7.86, "StoneRetainingWall_01_8m_V2": 7.86, "StoneRetainingWall_01_4m": 3.9, "StoneRetainingWall_01_4m_V2": 3.9, "PipeRailing_01_6m": 6., "PipeRailing_01_darkred_6m": 6.}      # separación entre piezas contiguas medida en las referencias
_memo = {}


def kind(name):
    k = _memo.get(name)
    if k is None: k = _memo[name] = _kind(name)
    return k


_CAPA = re.compile(r"^(Carpet\d|CarpetA|CarpetB|CarpetC|Blankets|pillow|papaver|canabis|Fern|grassTree)")


def _kind(name):
    e = pf(name)
    if "paquete" in e:
        if _CAPA.match(name): return SUELO
        return {"árbol": TRONCO, "arbusto": SUELO, "roca": ROCA, "muro": CERCA, "edificio": EDIFICIO, "losa": LOSA}.get(e.get("cat"), OBJETO)
    if name[:2] in ("t_", "T_"): return SUELO if re.search(r"branch|debris", name) else TRONCO
    if name[:2] == "b_" or _SUELO.match(name): return SUELO
    if _LOSA.match(name): return LOSA
    if _POSTE.match(name) and not re.match(r"(Pole|Wooden|Net|Metal|Game)Fence|\w+Wall", name): return POSTE
    if name.startswith("Granite"): return ROCA
    if re.match(r"(Pipe|Pier)Rail|PierConcrete_01_wall|Carpinus_betulus_large|\w+RetainingWall", name): return CERCA
    if re.match(r"(Scarecrow|VegetableBed|Hay|NewspaperStand|Straw|Haystack)", name) and not name.startswith("Hayloft"): return OBJETO
    if pf(name)["cat"] == "edificio" and re.match(r"(Trough|Beehive|WaterTank|\w+Wreck|ShoppingCart|Cartwheel|Manure|RakeManure|MilkCan|PosterColumn|Henhouse|Rabbit|Dog)", name): return OBJETO
    return {"edificio": EDIFICIO, "muro": CERCA, "ruina": EDIFICIO}.get(pf(name)["cat"], OBJETO)


def box(name):
    b = pf(name).get("bb")
    if b is None: raise KeyError(f"sin huella medida: {name}")
    if name.startswith("StoneWall_01_"): return [b[0], b[1], max(b[2], -.62), b[3], b[4], min(b[5], .62)]          # al pie se le han ido cayendo piedras: el muro es lo de en medio
    if name.startswith(("TilePavement", "AsphaltPavement_01")): return [b[0] + .4, b[1], b[2], b[3] - .4, b[4], b[5]]        # el modelo trae 0,4 m de faldón enterrado por extremo
    return b


def rot(yaw):
    """Columnas: eje +x y eje +z locales en el mundo (guiñada horaria vista desde arriba)."""
    a = np.radians(yaw); return np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])


TRONCON = {"Baobab01": 2., "Baobab02": 2.}          # los que no son un palo: medidos en el motor


def girth(name):
    """Semilado del tronco a escala 1."""
    if name in TRONCON: return TRONCON[name]
    return .32 if "_3" in name or "_2" in name or "paquete" in pf(name) and pf(name)["bb"][4] > 9 else .16


def fachada(name, lado, s):
    """Cuánto se retranquea la pared real respecto a la cara de la caja, en los puntos s (coordenada local a lo largo de la cara). Lados: +x, −x, +z, −z. nan donde no hay pared."""
    F = medidas()["fachadas"].get(name); s = np.asarray(s, float)
    if F is None: return np.zeros(s.shape)
    v = np.array([np.nan if x is None else x for x in F[lado]]); b = box(name); return v[np.clip(np.rint((s - b[2 if lado < 2 else 0] - .25) / .5).astype(int), 0, len(v) - 1)]


def exento(name, f, P, tol=.08):
    """¿Quedan todos los puntos P por delante de la pared real de ese edificio, aunque pisen su caja (porches, aleros, plantas en L)?"""
    if name not in medidas()["fachadas"]: return False
    b = box(name); q = np.asarray(P, float) - f[:2]; x, z = q @ f[2:4], q @ np.array([-f[3], f[2]]); cx, cz = (b[0] + b[3]) / 2, (b[2] + b[5]) / 2
    for k, (d, s) in enumerate(((f[4] - x, z + cz), (f[4] + x, z + cz), (f[5] - z, x + cx), (f[5] + z, x + cx))):
        if (d <= np.nan_to_num(fachada(name, k, s), nan=99.) + tol).all(): return True
    return False


def verde(name):
    """Planta, mata o resto vegetal: lo dice su clase, no la segunda letra de su nombre, que también la llevan una mezquita (A_Mosque…) o un bloque de pisos (5_Floor…)."""
    return name[1] == "_" and kind(name) in (SUELO, TRONCO)


CURVA = {n: v for n, v in (("TilePavement_01_Narrow_4m_30", (4.04, 16., 1.16)), ("AsphaltPavement_01_Narrow_4m_30", (3.22, 15.3, 1.08))) if has(n)}          # piezas de acera que giran 30° hacia las casas: cuerda, ángulo de la cuerda con su arranque y semiancho


def foot(name, x, z, yaw, scale=1., m=0.):
    """Rectángulo en el mundo: centro, eje x local y semilados."""
    if name in CURVA:                                          # el cuerpo de la pieza, a lo largo de su cuerda y sin las esquinas que ya son de sus vecinas
        l, b, h = CURVA[name]; a = np.radians(yaw - b); c, s_ = np.cos(a), np.sin(a); cx, cz = l / 2 * scale, -.1 * scale; return np.array([x + cx * c + cz * s_, z - cx * s_ + cz * c, c, -s_, (l / 2 - .42) * scale + m, (h - .06) * scale + m])
    k = kind(name)
    if k == TRONCO: hx = hz = girth(name) * scale + m; cx = cz = 0.
    elif k == SUELO and pf(name).get("cat") == "arbusto" and "paquete" in pf(name): hx = hz = .3 * scale + m; cx = cz = 0.
    elif k == POSTE: hx = hz = .16 + m; cx = cz = 0.
    elif "Crop_01" in name: b = pf(name)["bb"]; g = max((b[3] - b[0]) / (b[5] - b[2]), (b[5] - b[2]) / (b[3] - b[0])) > 1.6; cx, cz = (b[0] + b[3]) / 2 * scale, (b[2] + b[5]) / 2 * scale; hx, hz = ((b[3] - b[0]) / 2 * scale * (.9 if g and b[3] - b[0] > b[5] - b[2] else .3) + m, (b[5] - b[2]) / 2 * scale * (.9 if g and b[5] - b[2] > b[3] - b[0] else .3) + m)          # la mata, no sus hojas
    elif verde(name): hx = hz = {"b": .3, "p": .12}.get(name[0], .18) * scale + m; cx = cz = 0.          # pie de la planta, no su follaje
    else: b = box(name); s = scale * (.72 if k == ROCA else 1.); cx, cz, hx, hz = (b[0] + b[3]) / 2 * scale, (b[2] + b[5]) / 2 * scale, (b[3] - b[0]) / 2 * s + m, (b[5] - b[2]) / 2 * s + m
    a = np.radians(yaw); c, s_ = np.cos(a), np.sin(a); return np.array([x + cx * c + cz * s_, z - cx * s_ + cz * c, c, -s_, hx, hz])


_copa = {}


def crown(name):
    """Radio de la copa a escala 1; el ramaje exterior no cuenta."""
    if name not in _copa: b = pf(name).get("bb"); _copa[name] = min(b[3] - b[0], b[5] - b[2]) / 2 if b and (name[:2] == "t_" or "paquete" in pf(name) and pf(name).get("cat") == "árbol") and not re.search("stump|trunk|log|fallen", name) else 0.
    return _copa[name]


def vence(name):
    """Hacia dónde cae la copa respecto al pie, a escala 1: (x, z, altura)."""
    b = pf(name).get("bb"); r = min(b[3] - b[0], b[5] - b[2]) / 2
    return (b[0] + r if -b[0] > b[3] else b[3] - r), (b[2] + r if -b[2] > b[5] else b[5] - r), b[4]


def quad(f, m=0.):
    u = np.array([f[2], f[3]]); w = np.array([-f[3], f[2]]); a, b = u * (f[4] + m), w * (f[5] + m); c = f[:2]; return np.array([c - a - b, c + a - b, c + a + b, c - a + b])


@njit(cache=True)
def pen(a, B):
    """Profundidad de penetración de a con cada fila de B (negativa si están separados)."""
    o = np.empty(len(B)); ax = ((a[2], a[3]), (-a[3], a[2]))
    for i in range(len(B)):
        b = B[i]; dx, dz = b[0] - a[0], b[1] - a[1]; m = 1e9
        for ux, uz in (ax[0], ax[1], (b[2], b[3]), (-b[3], b[2])):
            ra = a[4] * abs(ux * a[2] + uz * a[3]) + a[5] * abs(-ux * a[3] + uz * a[2]); rb = b[4] * abs(ux * b[2] + uz * b[3]) + b[5] * abs(-ux * b[3] + uz * b[2])
            m = min(m, ra + rb - abs(dx * ux + dz * uz))
        o[i] = m
    return o


_M = {}


def _mask(kinds):
    """Tabla de clases admitidas; la última posición (−1) son las piezas retiradas."""
    m = _M.get(kinds)
    if m is None: m = np.zeros(12, bool); m[list(range(8) if kinds is None else kinds)] = True; _M[kinds] = m
    return m


@njit(cache=True)
def low(A, q, c):
    """Mínimo de A, interpolado, en unos pocos puntos."""
    m = 1e9; h, w = A.shape
    for i in range(len(q)):
        x, z = min(max(q[i, 0] / c, 0.), w - 1.001), min(max(q[i, 1] / c, 0.), h - 1.001); a, b = int(x), int(z); u, v = x - a, z - b
        m = min(m, (A[b, a] * (1 - u) + A[b, a + 1] * u) * (1 - v) + (A[b + 1, a] * (1 - u) + A[b + 1, a + 1] * u) * v)
    return m


@njit(cache=True)
def convex(P, q):
    """Distancia hacia dentro del polígono convexo P del punto de q que más se sale."""
    n = len(P); cx, cz, m = 0., 0., 1e9
    for i in range(n): cx += P[i, 0] / n; cz += P[i, 1] / n
    for i in range(n):
        j = (i + 1) % n; vx, vz = P[j, 0] - P[i, 0], P[j, 1] - P[i, 1]; L = (vx * vx + vz * vz) ** .5
        if L < 1e-9: continue
        nx, nz = -vz / L, vx / L
        if (cx - P[i, 0]) * nx + (cz - P[i, 1]) * nz < 0: nx, nz = -nx, -nz
        for k in range(len(q)): m = min(m, (q[k, 0] - P[i, 0]) * nx + (q[k, 1] - P[i, 1]) * nz)
    return m


def borde(f):
    """Contorno de una huella con puntos cada medio metro."""
    q = quad(f); return np.vstack([q[k] + (q[(k + 1) % 4] - q[k]) * np.linspace(0, 1, max(2, int(np.linalg.norm(q[(k + 1) % 4] - q[k]) / .5) + 1))[:-1, None] for k in range(4)])


class Solids:
    C = 8.

    def __init__(self):
        self.B = np.zeros((8192, 6)); self.k = np.zeros(8192, np.int8); self.g = np.zeros(8192, np.int32); self.n = 0; self.cells = {}

    def _cells(self, f):
        ex = f[4] * abs(f[2]) + f[5] * abs(f[3]); ez = f[4] * abs(f[3]) + f[5] * abs(f[2]); C = self.C
        for i in range(int((f[0] - ex) // C), int((f[0] + ex) // C) + 1):
            for j in range(int((f[1] - ez) // C), int((f[1] + ez) // C) + 1): yield i, j

    def add(self, f, k, g=0):
        if self.n == len(self.B): self.B = np.vstack([self.B, np.zeros_like(self.B)]); self.k = np.r_[self.k, np.zeros_like(self.k)]; self.g = np.r_[self.g, np.zeros_like(self.g)]
        i = self.n; self.B[i] = f; self.k[i] = k; self.g[i] = g; self.n += 1
        for c in self._cells(f): self.cells.setdefault(c, []).append(i)
        return i

    def drop(self, i): self.k[i] = -1

    def near(self, f, kinds=None, skip=None):
        s = set()
        for c in self._cells(f):
            q = self.cells.get(c)
            if q: s.update(q)
        if not s: return np.zeros(0, np.int64)
        i = np.fromiter(s, np.int64, len(s)); i = i[_mask(kinds)[self.k[i]]]
        return i[self.g[i] != skip] if skip is not None and len(i) else i

    def hits(self, f, kinds=None, skip=None, tol=1e-6):
        i = self.near(f, kinds, skip); return i[pen(f, self.B[i]) > tol] if len(i) else i


# con qué choca cada clase; lo demás se admite: un banco sobre la acera, hojarasca bajo un banco, cajas bajo una red de camuflaje
CHOCA = {SUELO: (EDIFICIO, CERCA, OBJETO), LOSA: (EDIFICIO, CERCA, LOSA, TRONCO), EDIFICIO: tuple(range(1, 8)), CERCA: tuple(range(1, 8)), OBJETO: (EDIFICIO, CERCA, OBJETO, POSTE, TRONCO, ROCA), POSTE: (EDIFICIO, CERCA, OBJETO, POSTE, TRONCO, ROCA), TRONCO: tuple(range(1, 8)), ROCA: tuple(range(1, 8))}


def baja(W, b):
    """Desplazamiento vertical de un edificio respecto al terreno en su origen."""
    return float(b["cota"] - bil(W.H, np.array([[b["x"], b["z"]]]))[0]) if "cota" in b else hunde(b["pf"])


def hunde(name):
    """Lo que hay que bajar un edificio cuyo modelo empieza por encima de su origen, para que su base toque el suelo."""
    b = pf(name); y = (b.get("bb") or [0.] * 6)[1]; return -(y + .02) if b.get("cat") == "edificio" and y > .04 else 0.


def apoyado(tag):
    """Lo militar que no descansa en el terreno sino en otra pieza (una caja sobre su palé) o en un muelle a cota fija."""
    return ":cota:" in tag or tag.split(":")[-1] == "encima"
