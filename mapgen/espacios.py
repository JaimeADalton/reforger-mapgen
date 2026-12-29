"""Los sitios donde el pueblo se junta: plazuelas, parques y mercados.

Además de la plaza mayor, un pueblo de cierto tamaño tiene más: una plazuela en otro cruce, un jardín con sus cuadros, una alameda, un merendero, un soto, una pista de juego
o el sitio donde se pone el mercado. Se reservan antes que las casas, para que las casas se acomoden a su alrededor, y cada uno se dibuja con una traza distinta según el
papel del pueblo, su tamaño y el entorno. Dos vecinos no repiten traza mientras quede otra por usar."""
import numpy as np

from . import decor as D
from .core import has, trad
from .network import rural
from .site import bear
from .solid import foot, quad, rot

# qué trazas pide cada papel, y en qué proporción
PARQUES = {"jardín": 1.2, "alameda": 1.1, "merendero": 1., "soto": .9, "juegos": 1., "pista": .8}
GUSTO = {"cabecera": {"jardín": 2.4, "alameda": 1.8, "pista": 1.4}, "obrero": {"pista": 2.6, "juegos": 2., "alameda": 1.4}, "ribereño": {"alameda": 2.2, "merendero": 1.6}, "marinero": {"alameda": 1.6, "merendero": 1.4}, "serrano": {"soto": 2.4, "merendero": 1.8}, "labrador": {"soto": 1.4, "merendero": 1.6}, "olivarero": {"alameda": 1.6}, "viñador": {"alameda": 1.6}, "minero": {"pista": 1.8, "juegos": 1.4}, "maderero": {"soto": 2.4}}
MERCADOS = {"puestos": 1.4, "ganado": .5, "rastro": .7, "lonja": .2}
FERIA = {"labrador": {"ganado": 2.4, "puestos": 1.4}, "serrano": {"ganado": 2., "rastro": 1.}, "pastor": {"ganado": 3.}, "marinero": {"lonja": 2.8, "puestos": 1.2}, "ballenero": {"lonja": 2.6}, "arrocero": {"ganado": 1.2, "puestos": 2.}, "cabecera": {"puestos": 2., "rastro": 1.4}, "obrero": {"rastro": 2.2}, "caravanero": {"zoco": 4., "rastro": 1.4}, "del oasis": {"zoco": 3., "ganado": 1.4}, "amurallado": {"zoco": 1.6, "ganado": 2.}, "de paso": {"puestos": 2., "rastro": 1.6}}
PLAZUELA = ["pilón", "cuadros", "quiosco", "árbol", "terraza", "fuente", "monolito", "estatua"]
NUEVAS = {"cabecera": ("cuadros", "quiosco"), "obrero": ("cuadros", "quiosco"), "ribereño": ("pilón",), "serrano": ("pilón",), "labrador": ("pilón", "quiosco"), "marinero": ("quiosco",), "olivarero": ("pilón", "cuadros"), "viñador": ("pilón", "cuadros")}
MEDIDA = {"jardín": (30., 25.), "alameda": (46., 15.), "merendero": (28., 23.), "soto": (31., 26.), "juegos": (24., 19.), "pista": (35., 21.), "puestos": (31., 22.), "ganado": (33., 25.), "rastro": (28., 20.), "lonja": (28., 19.), "zoco": (36., 23.), "plazuela": (18., 15.)}
CERCA = {"jardín": ("forja", "seto", "tapia blanca", "estacas"), "alameda": (None,), "merendero": ("madera", "palos", "estacas"), "soto": ("piedra", "madera", "palos"), "juegos": ("estacas", "malla", "madera"), "pista": ("malla", "malla", "tabla"), "ganado": ("madera", "palos", "piedra")}

ESCENAS = """
puesto de verdura | MarketStand_01 0 0 0; Crate_01_green -.72 0 4 ^; Crate_01_yellow 0 .04 -3 ^; Crate_01_red .74 0 5 ^; BasketWicker_01 -.4 -1.35 r; Crate_01_green .5 -1.3 r x2; SackUniversal_01 1.5 -1.1 r ?.6; Stool_01 -1.1 -1.5 r ?.6; Sunshade_01_yellow/Sunshade_01_rainbow/Sunshade_01_blue 1.5 -2. 0 ?.7
puesto con sombrilla | MarketStand_01_Umbrella 0 0 0; Crate_01_ivory -.9 -1.7 r; Crate_01_white -.3 -1.75 r ?.7; CrateWooden_02_1x1x1 .8 -1.8 r ?.6; WoodenBoxCluttered_04 1.6 -1.5 r ?.5
puesto de flores | MarketStand_01 0 0 0; FlowerpotFlowers_01_begonia_red -.8 .1 r ^; FlowerpotFlowers_01_tagetes_yellow -.4 -.1 r ^; FlowerpotFlowers_01_begonia_white 0 .1 r ^; FlowerpotFlowers_01_begonia_pink .4 -.1 r ^; FlowerpotFlowers_01_tagetes_orange .8 .1 r ^; FlowerpotFlowers_01_begonia_red -1.7 .5 r x2; FlowerpotPelargonia_01_pink_v2 1.9 .3 90; WateringCan_01 -.6 -1.2 r; Sunshade_01_blue/Sunshade_01_yellow .8 -1.9 0 ?.7
puesto de pescado | MarketStand_01 0 0 0; Crate_01_white -.7 0 3 ^; Crate_01_white .05 0 -4 ^; Crate_01_white .75 0 2 ^; Crate_01_white -.6 -1.4 r x2; Crate_01_ivory .9 -1.35 r; FishingNet_01 -2.6 -.6 r ?.5; LobsterTrapWooden_02 2.1 -.7 r ?.6
puesto de quesos | MarketStand_01_Umbrella 0 0 0; MilkCan_01 -1. -1.7 r; MilkCan_01 -.5 -1.8 r ?.7; Crate_Bottles_01 .4 -1.7 r; CarrierFood_01 1. -1.7 r ?.6; HayBale_01_square_small 2.2 -1.2 r ?.4
mesa de rastro | TableOld_01/TableLong_01/Table_01 0 0 0; PotOld_01 -.5 .05 r ^; CarrierFood_01 0 -.05 r ^ ?.7; LitterInterior_USSR_01_newspaper_V1 .45 .05 r ^; Suitcase_01 -.6 -1.2 r; Chest_01 .6 -1.3 r ?.6; ChairOld_01 -1.6 -.9 160; WoodenBoxCluttered_05 1.7 -.5 r ?.7
manta de rastro | BlanketBeach_01_red/BlanketBeach_01_brown/BlanketBeach_01_green 0 0 r; ChairOld_02 1.7 -.4 r; Suitcase_01 1.6 .7 r ?.6; TVSet_01 -1.5 .3 r ?.6; ToolBox_01_red -1.5 -.5 r ?.5
trastos de rastro | Nightstand_02 0 0 0; ChairOld_01 1. .1 r; FridgeSmall_01/WashingMachine_01 -1. 0 4; TVSet_01 0 0 r ^; Boiler_01 -1.9 .1 r ?.5; old_bike 3. .2 80 ?.7
puesto de zoco | SmallStand/MarketStand_01 0 0 0; vase_loam_EP1/BasketWicker_01 1.5 0 r; vase_loam_2_EP1/SackUniversal_01 1.9 .6 r; SackUniversal_01 -1.5 .2 r; Carpet1/BlanketBeach_01_red 0 1.9 90 ?.6; Crate_01_green -.7 -1.1 r ?.7; Stool_01 .5 -1.2 r
alfombra de zoco | Carpet1/Carpet2/CarpetA 0 0 0; Carpet2/Carpet1/CarpetA 2. .1 0; pillow1 0 .2 r ?.6; vase_loam_3_EP1/BasketWicker_01 -1.3 .4 r; Stool_01 1. -1.9 r ?.6
redil | FeedRack_01 0 0 0; Trough_01 2.6 .3 r; HayPile_01 -2.2 .4 r @.55; HayBale_01_square_small -.5 -1.8 r ?.6
carro del tratante | Cart_01 0 0 0; HayBale_01_square_small 1.4 .3 r; SackUniversal_01 1.3 -.7 r x2; MilkCan_01 -1.1 .4 r; MilkCan_01 -1.2 -.2 r ?.6
merienda | PicnicTable_01 0 0 0; CarrierFood_01 .2 .1 r ^ ?.6; Crate_Bottles_01 -.4 0 r ^ ?.35; BasketWicker_01 1.7 .4 r ?.5
asador | SkewerGrill_01 0 0 0; WoodKindling_Crate_01 1.4 .1 r; LogChopping_01 -1.4 .2 r ?.5; Crate_Bottles_01 .6 -1.1 r ?.4
glorieta de bancos | BenchStreet_01_green/BenchStreet_01_red/BenchStreet_02 0 0 0; TrashBin_01 1.7 -.1 0 ?.6
"""
ESCENAS = "\n".join(l for l in ESCENAS.strip().splitlines())


class Mano:
    """Las herramientas de quien dibuja un recinto público, en sus ejes: x a lo largo de la calle, z hacia el fondo."""

    def __init__(m, S, u, T, a):
        m.S, m.W, m.r, m.P, m.T, m.a, m.w, m.h = S, S.W, S.r, u["P"], T, a, u["hw"], u["hd"]; N = m.W.nuclei[u["nuc"]]; m.me = N["id"]; m.g = int(m.r.choice([-1, 1])); m.big = m.w > 12; m.tr = m.me["árbol"][0]
        m.pots = [n for n in ("FlowerpotStreet_01_octa_begonia_red", "FlowerpotStreet_01_octa_begonia_white", "FlowerpotStreet_01_octa_begonia_pink", "FlowerpotStreet_01_octa_Tagetes_orange", "FlowerpotStreet_01_octa_Tagetes_yellow") if has(n) and trad(n)]; m.pot = str(m.r.choice(m.pots)) if m.pots else None

    def p(m, x, z): return m.T(x * m.g, z)

    def put(m, n, x, z, y=0., sc=1., layer="Parque", tilt=False, aire=0.): return m.S.spot(layer, n, *m.p(x, z), m.a + y * m.g, sc, P=m.P, tilt=tilt, m=aire) if n else None

    def comp(m, n, x, z, y=0., need=.4): return m.S.comp(n, m.p(x, z), m.a + y * m.g, m.P, free=True, layer="Parque", need=need) if n in D.COMP else 0

    def arb(m, x, z, n=None, lo=.7, hi=1.): return m.S.spot("Árboles", n or m.tr, *m.p(x, z), m.r.uniform(0, 360), float(m.r.uniform(lo, hi)), P=m.P, road=.6)

    def luz(m, x, z, y=180.): return m.put(m.me.get("luminaria", m.me["farola"]) if m.w > 15 else m.me["farola"], x, z, y, layer="Infraestructura")

    def suelo(m, q, f): m.W.paved.append((np.array([m.p(x, z) for x, z in q]), f))

    def caja(m, x0, x1, z0, z1, f): m.suelo([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], f)

    def disco(m, x, z, a, f, b=None, tuerce=0.): b = b or a; m.suelo([(x + a * np.cos(t) * m.r.uniform(1 - tuerce, 1 + tuerce), z + b * np.sin(t) * m.r.uniform(1 - tuerce, 1 + tuerce)) for t in np.linspace(0, 2 * np.pi, 25)[:-1]], f)

    def senda(m, Q, w, f):
        """Una vereda por los puntos Q: su firme y el paso libre."""
        from .core import resample, smooth
        q = smooth(resample(np.asarray(Q, float), 1.5), 2) if len(Q) > 2 else np.asarray(Q, float); v = np.gradient(q, axis=0); v /= np.maximum(np.linalg.norm(v, axis=1), 1e-6)[:, None]; n = np.c_[-v[:, 1], v[:, 0]]; m.suelo([*(q + n * w / 2), *(q - n * w / 2)[::-1]], f); [m.S.path(m.p(*a), m.p(*b), w * .8) for a, b in zip(q[:-1:3], [*q[3::3], q[-1]])]; return q

    def mata(m, x, z, n, lo=.4, hi=.55): return m.S.spot("Arbustos", n, *m.p(x, z), m.r.uniform(0, 360), float(m.r.uniform(lo, hi)), P=m.P)

    def arriate(m, x, z, a=1.5, b=1.1):
        """Un macizo: tierra removida, una mata en medio, flores de una sola clase alrededor y un cerco de macetas donde las hay."""
        r = m.r; m.disco(x, z, a, "Dirt_01", b, .08); s = next((n for n in r.permutation(["b_rosa_canina_1s", "b_juniperus_communis_1s", "b_juniperus_communis_2w", "b_ligustrum_vulgare_1s"]) if has(str(n)) and trad(str(n)) == n), None); s and m.mata(x, z, str(s), .3, .42); F = [n for n in FLOR if has(n) and trad(n) == n]
        if F:
            n = str(r.choice(F))
            for t in np.linspace(0, 2 * np.pi, 15)[:-1]: u = r.uniform(.45, .95); m.S.spot("Plantas", n, *m.p(x + a * u * np.cos(t), z + b * u * np.sin(t)), r.uniform(0, 360), r.uniform(.75, 1.1), P=m.P)
        c = [n for n in ("FlowerpotFlowers_01_begonia_red", "FlowerpotFlowers_01_begonia_white", "FlowerpotFlowers_01_begonia_pink", "FlowerpotFlowers_01_tagetes_yellow", "FlowerpotFlowers_01_tagetes_orange") if has(n) and trad(n) == n]
        if c and r.random() < .6: n = str(r.choice(c)); [m.put(n, x + (a + .15) * np.cos(t), z + (b + .15) * np.sin(t), r.uniform(0, 360)) for t in np.linspace(0, 2 * np.pi, int(6 * a) + 1)[:-1]]

    def valla(m, a, b, piezas, layer="Parque"):
        """Vallita baja de a a b con las piezas (nombre, largo) de mayor a menor; lo que no llena una pieza entera se reparte en los extremos."""
        a, b = np.asarray(a, float), np.asarray(b, float); L = float(np.linalg.norm(b - a)); v = (b - a) / max(L, 1e-6); Q = [(n, l) for n, l in piezas if has(n) and trad(n) == n]
        if not Q or L < Q[-1][1] * .9: return 0
        c = []; f = L
        for n, l in Q:
            while f >= l - .02: c.append((n, l)); f -= l
        t = f / 2; k = 0; m.W.vallas = grupo = getattr(m.W, "vallas", 10 ** 7) + 1; A, B = m.p(*a), m.p(*b); d = (B - A) / max(np.linalg.norm(B - A), 1e-6); y = float(np.degrees(np.arctan2(-d[1], d[0])))
        if any(m.S.doble(foot(n, *(A + d * (t + sum(x for _, x in c[:k_]))), y)[:6], grupo) for k_, (n, _) in enumerate(c)): return 0          # ya hay una cerca ahí al lado
        for n, l in c:                                         # las piezas de una misma vallita se tocan sin estorbarse
            i = m.S.spot(layer, n, *(A + d * t), y, 1., P=None, tilt=False, skip=grupo, cam=False, tag=f"v{grupo}"); t += l
            if i is not None: m.S.sol.g[i] = grupo; k += 1
        return k


VALLITA = [[("MetalFenceDecorative_E_01_3m_Turquoise", 3.), ("MetalFenceDecorative_E_01_1.5m_Turquoise", 1.5)], [("MetalFenceDecorative_E_01_3m_Orange", 3.), ("MetalFenceDecorative_E_01_1.5_Orange", 1.5)], [("MetalFenceDecorative_E_02_6m_white", 6.), ("MetalFenceDecorative_E_02_3m_white", 3.)], [("MetalFenceDecorative_E_02_6m_blue", 6.), ("MetalFenceDecorative_E_02_3m_blue", 3.)]]
BAJA = [("WoodenFence_03_8m", 7.9), ("WoodenFence_03_4m", 4.), ("WoodenFence_03_2m", 2.)]
FLOR = ["c_achillea_millefolium_01", "p_echium_vulgare_0s", "c_achillea_millefolium_01"]


# ---------------------------------------------------------------- parques
def jardín(m):
    """El jardín del pueblo: sendas en cruz o en aspa, una glorieta con su pieza y cuatro cuadros de césped orlados, cada uno con su árbol y sus flores."""
    r, w, h = m.r, m.w - 1.2, m.h - 1.2; f = str(r.choice(["Pebbles_02", "Cobblestone_01_Wave"])); R = min(5.2, h * .36); aspa = r.random() < .35; e = 1.3; s = VALLITA[int(r.integers(4))] if r.random() < .65 else None; mt = next((n for n in ("b_juniperus_communis_2w", "b_juniperus_communis_1s") if has(n) and trad(n) == n), None)
    m.disco(0, 0, R, f); [m.caja(-e, e, -m.h - 5., m.h, f), m.caja(-m.w, m.w, -e, e, f)] if not aspa else [m.senda([(-m.w * i, -m.h * i), (0, 0)], 2.4, f) for i in (-1, 1)] + [m.senda([(m.w * i, -m.h * i), (0, 0)], 2.4, f) for i in (-1, 1)]; m.S.path(m.p(0, -m.h), m.p(0, -R), 2.2); m.S.path(m.p(-m.w + 1.5, 0), m.p(-R, 0), 2.2); m.S.path(m.p(R, 0), m.p(m.w - 1.5, 0), 2.2)
    C = [n for n in ("Fountain_01", "StatueCharacter_02_pedestal", "StatueStPeter_01", "PlagueColumn_01", "StatueCharacter_01", "ConcreteTreepot_01") if has(n) and trad(n) == n]
    for n in r.permutation(C):
        q = foot(n, *m.T(0, 0), m.a)
        if not len(m.S.sol.hits(q, (1, 2, 3, 4, 5, 6))) and m.put(str(n), 0, 0, 180., .82 if n == "Fountain_01" else 1.) is not None: break
    for y in (45, 135, 225, 315): v = rot(y)[:, 1] * (R - .3); m.comp("glorieta de bancos", *v, y + 180); v = rot(y + 24)[:, 1] * (R + .1); m.put(m.pot, *v, y)
    if aspa:                                                   # en aspa, los cuadros son triángulos: orla a los dos lados de cada senda y un macizo en cada uno
        L = float(np.hypot(m.w, m.h))
        for i in (-1, 1):
            for j in (-1, 1):
                d = np.array([i * m.w, j * m.h]) / L; q = np.array([-d[1], d[0]]) * 1.9
                for k in (-1, 1): a, b = d * (R + 1.2) + q * k, d * (L - 3.2) + q * k; m.valla(a, b, s) if s else [m.mata(*(a + (b - a) * t), mt, .34, .42) for t in np.linspace(0, 1, max(int(np.linalg.norm(b - a) / 1.05), 2))] if mt else None
        [m.arriate(*c) for c in ((w * .62, 0.), (-w * .62, 0.), (0., h * .72))]
    for i in (-1, 1):
        for j in (-1, 1):
            x0, x1, z0, z1 = e + .7, w, e + .7, h
            if x1 - x0 < 3. or z1 - z0 < 3.: continue
            c = np.array([(x0 + x1) / 2, (z0 + z1) / 2]); K = [(x1, z1), (x1, z0), (x1, z0), (x0 + R * .9, z0)] if not aspa else []
            if s and not aspa: m.valla((i * (x0 + R * .9), j * z0), (i * x1, j * z0), s); m.valla((i * x0, j * (z0 + R * .9)), (i * x0, j * z1), s)
            elif mt and not aspa: [m.mata(i * x, j * z0, mt, .34, .42) for x in np.arange(x0 + R * .85, x1, 1.05)]; [m.mata(i * x0, j * z, mt, .34, .42) for z in np.arange(z0 + R * .85, z1, 1.05)]
            m.arb(i * (c[0] + r.uniform(.6, 1.8)), j * (c[1] + r.uniform(.4, 1.4)), None, .75, 1.05)
            if x1 - x0 > 9.: m.arb(i * (x1 - r.uniform(1., 2.)), j * (z1 - r.uniform(1., 2.)), m.me["árbol"][-1], .55, .8)
            aspa or m.arriate(i * (x0 + 1.9 + R * .35), j * (z0 + 1.7 + R * .35), r.uniform(1.2, 1.6), r.uniform(.9, 1.2))
            for _ in range(9): q = c + r.normal(0, 1, 2) * [(x1 - x0) * .24, (z1 - z0) * .24]; n = str(r.choice(FLOR)); has(n) and np.hypot(*q) > R + 1. and m.S.spot("Plantas", n, *m.p(i * q[0], j * q[1]), r.uniform(0, 360), r.uniform(.8, 1.1), P=m.P)
    [m.luz(i * (e + .9), -h * .72, 180.) for i in ((-1, 1) if m.w > 13 else (1,))]; m.luz(-(e + .9), h * .8, 0.); m.put("TrashBin_01", e + .8, -h * .9, 90.); m.put("MessageBoard_01_filled_V1", -(e + 1.9), -h * .95, 180.)


def alameda(m):
    """Paseo de árboles: calle ancha de tierra apisonada entre dos hileras, bancos enfrentados entre tronco y tronco, luz al tresbolillo y un remate en cada punta."""
    r, w, h = m.r, m.w, m.h; b = min(h * .36, 3.1); f = str(r.choice(["Pebbles_02", "Pebbles_02", "Cobblestone_01_Wave"])); m.caja(-w + 1., w - 1., -b, b, f); m.caja(-1.6, 1.6, -h - 5., -b + .2, f); p = r.uniform(5.6, 7.2); X = np.arange(-w + 3.4, w - 2.6, p); m.S.path(m.p(-w + 4.5, 0), m.p(w - 4.5, 0), 2 * b - 2.2); m.S.path(m.p(0, -h), m.p(0, -b), 2.2)
    sp = m.tr if r.random() < .8 else m.me["árbol"][-1]
    for k, x in enumerate(X):
        for i in (-1, 1):
            if abs(x) < 2.4 and i < 0: continue
            m.arb(x + r.normal(0, .12), i * (b + 1.3), sp, .82, 1.)
            if k + 1 < len(X):
                q = x + p / 2; t = (k + (i > 0)) % 3
                if abs(q) < 2.4 and i < 0: continue
                if t == 0: m.comp("glorieta de bancos", q, i * (b - .1), 180. if i > 0 else 0.)
                elif t == 1: m.luz(q, i * (b + .5), 180. if i > 0 else 0.)
                else: m.put(m.pot, q, i * (b + .1), 0.) if r.random() < .6 else m.comp("glorieta de bancos", q, i * (b - .1), 180. if i > 0 else 0.)
    R = [("NewspaperBooth_E_01_redwhite", 90.), ("StatueStPeter_01", 90.), ("Well_01", 0.), ("PosterColumn_01", 0.), ("StatueCharacter_01", 90.), ("Monument_01_LamentinBattle", 90.), ("BelfrySmall_01", 0.)]; R = [q for q in R if has(q[0]) and trad(q[0]) == q[0]]
    for i, k in zip((-1, 1), r.permutation(len(R))[:2]): n, y = R[int(k)]; m.put(n, i * (w - 2.8), 0., -i * y) if n not in ("NewspaperBooth_E_01_redwhite",) or m.w > 17 else m.put("PosterColumn_01", i * (w - 2.), 0.)
    if h - b > 3.6: [m.comp("merienda", x, h - 1.9, r.uniform(-12, 12)) for x in r.permutation(np.arange(-w + 5, w - 4, 7.5))[:2]]
    m.put("TrashBin_01", 2.3, -b - .3, 0.); D.weeds(m.S, m.u, .15)


def merendero(m):
    """Mesas a la sombra, cada una a su aire; un asador de obra, agua a mano y un corro de troncos para el fuego."""
    r, w, h = m.r, m.w, m.h; ya = []; f = "Dirt_01"; q = m.senda([(-w * .1, -h - 5.), (-w * .06, -h * .4), (w * r.uniform(-.2, .2), h * .1), (w * r.uniform(.2, .5), h * .55)], 1.7, f)
    for _ in range(60):
        if len(ya) >= int(np.clip(w * h / 34., 3, 9)): break
        c = np.array([r.uniform(-w + 2.4, w - 2.4), r.uniform(-h + 2.6, h - 2.4)])
        if ya and min(np.linalg.norm(c - z) for z in ya) < 5.4 or np.linalg.norm(q - c, axis=1).min() < 2.: continue
        if m.comp("merienda", *c, r.uniform(0, 180)): ya.append(c); m.disco(*c, 1.9, f, tuerce=.18); v = rot(r.uniform(0, 360))[:, 1] * r.uniform(2.6, 3.2); m.arb(*(c + v), None, .72, 1.05)
    for n, k in (("asador", 1 + int(w > 12)), ("fuego", 1), ("glorieta de bancos", 2)):
        for _ in range(12 * k):
            c = np.array([r.uniform(-w + 2., w - 2.), r.uniform(-h + 2., h - 2.)])
            if k and np.linalg.norm(q - c, axis=1).min() > 1.8 and m.comp(n, *c, r.uniform(0, 360)): k -= 1
    m.put(str(r.choice([n for n in ("Well_01", "Well_02_green", "WellPump_01_base", "Spring_01") if has(n)])), w * .72, -h * .6, r.uniform(0, 360)); m.comp("poste de avisos", -w * .1 - 2.4, -h * .84, 180); m.put("TrashBin_01", -w * .1 + 1.6, -h * .8, 0.)
    [m.arb(r.uniform(-.92, .92) * w, h * r.uniform(.78, .95), m.me["árbol"][-1], .6, .95) for _ in range(5)]; D.weeds(m.S, m.u, .5)


def soto(m):
    """Un resto de monte dentro del pueblo: el árbol viejo con su letrero, una vereda que lo rodea y bancos donde ensancha."""
    r, w, h = m.r, m.w, m.h; c = np.array([w * r.uniform(-.25, .25), h * r.uniform(-.05, .25)]); V = [n for n in ("t_quercus_robur_3s", "t_tilia_cordata_3s", "t_carpinus_betulus_3s", "t_aesculus_hippocastanum_3s") if has(n) and trad(n) == n] or [m.tr]; m.arb(*c, str(r.choice(V)), 1.1, 1.3); R = min(w, h) * .62; f = "Dirt_01" if r.random() < .6 else "Pebbles_02"
    t = np.radians(np.linspace(14, 346, 13)); A = np.array([c + [R * 1.25 * np.sin(k) * r.uniform(.92, 1.08), -R * np.cos(k) * r.uniform(.9, 1.08)] for k in t]); A = np.clip(A, [-w + 1.8, -h + 1.8], [w - 1.8, h - 1.8]); q = m.senda([(c[0], -h - 5.), (c[0] + .3, -h + 1.8), *A, (c[0] - .3, -h + 1.8)], 1.6, f)
    m.put("SignHeritage_01_ProtectedTree", c[0] + 2.6, c[1] - 2.4, 160.); k = 0
    for i in r.permutation(len(A)):
        if k >= 4: break
        v = A[i] - c; v /= np.linalg.norm(v); z = A[i] - v * 1.8; k += bool(m.comp("descanso" if r.random() < .3 else "banco sencillo" if r.random() < .5 else "glorieta de bancos", *z, bear(v)))
    B = [n for n in ("b_corylus_avellana_1", "b_sambucus_nigra_1", "b_rosa_canina_0s", "b_juniperus_communis_1s") if has(n) and trad(n) == n]; ya = [c]
    for _ in range(140):
        if len(ya) > w * h / 17.: break
        z = np.array([r.uniform(-w + 1., w - 1.), r.uniform(-h + 1., h - 1.)])
        if np.linalg.norm(z - c) < 5.5 or np.linalg.norm(q - z, axis=1).min() < 1.7 or min(np.linalg.norm(z - y) for y in ya) < 3.7: continue
        if m.arb(*z, m.tr if r.random() < .6 else str(r.choice(m.me["árbol"])), .7, 1.1) is not None: ya.append(z); r.random() < .5 and B and m.mata(*(z + r.normal(0, 1.5, 2)), str(r.choice(B)), .6, 1.)
    for _ in range(5): m.put(str(r.choice(["GraniteStone_01", "GraniteStone_03", "Granite_Boulder_01"])), *(c + r.normal(0, 1, 2) * [w * .4, h * .4]), r.uniform(0, 360), r.uniform(.4, .8), "Rocas", True)
    m.put("Birdhouse_01", -w * .6, -h * .7, 0.); m.put("TrashBin_01", c[0] + 1.7, -h * .9, 0.); D.weeds(m.S, m.u, .8)


def juegos(m):
    """El rincón de los niños: arena acotada por una valla de colores, aparatos dentro, bancos para los mayores a la sombra y una fuente."""
    r, w, h = m.r, m.w, m.h; x0, x1 = (-w * .82, w * r.uniform(.3, .5)); z0, z1 = -h * r.uniform(.45, .6), h * .78; su = r.random() < .4; m.caja(x0, x1, z0, z1, "Pebbles_01" if r.random() < .6 else "Dirt_01"); y = str(r.choice(["", "_green", "_yellow"])); V = [("NetFence_05_short_6m_V1" + ("_green" if y == "_green" else ""), 6.2), ("NetFence_05_short_3m" + y, 3.1), ("NetFence_05_short_1m", 1.1)]; g = x0 + (x1 - x0) * .5
    if has(V[1][0]) and trad(V[1][0]) == V[1][0]: [m.valla(a, b, V) for a, b in (((x0, z1), (x1, z1)), ((x0, z0), (x0, z1)), ((x1, z0), (x1, z1)), ((x0, z0), (g - 1., z0)), ((g + 1., z0), (x1, z0)))]
    m.S.path(m.p(g, -h - 1.), m.p(g, z0 + 1.), 1.8); m.caja(g - 1.1, g + 1.1, -h - 5., z0, "Pebbles_02"); N = [n for q in ("PlaygroundSwing_01", "PlaygroundSlide_01", "PlaygroundSphere_01", "PlaygroundClimber_01", "PlaygroundClimber_02", "PlaygroundSwing_01") for n in [q.replace("_0", "_USSR_0") if su and has(q.replace("_0", "_USSR_0")) else q]]
    for n in N:
        for _ in range(30):
            if m.put(n, r.uniform(x0 + 1.8, x1 - 1.8), r.uniform(z0 + 1.8, z1 - 1.8), 90. * r.integers(4) + r.normal(0, 6), aire=.8) is not None: break
    X = (x1 + w) / 2 + .3
    for z in np.arange(z0, h - 1.5, 3.6): m.comp("glorieta de bancos", X, z, 270.); m.arb(min(X + 2., w - .8), z + 1.8, None, .7, .95)
    m.comp("merienda", X, -h * .82, 90.); m.luz(g + 2., -h * .8); m.put(m.pot, g - 1.9, z0 - .8); [m.arb(x, h * .93, m.me["árbol"][-1], .6, .85) for x in np.linspace(x0, x1, 4)]; D.weeds(m.S, m.u, .2)


def pista(m):
    """Pista de barrio: firme duro, dos porterías con su red detrás, gradas a un lado y banquillo al otro."""
    r, w, h = m.r, m.w, m.h; L, A = w * .8, h * .68; z0 = -h * .06; f = str(r.choice(["Asphalt_01", "Concrete_01", "Dirt_01"])); m.caja(-L, L, z0 - A, z0 + A, f); [m.put("GoalPost_01", i * (L - .8), z0, -i * 90.) for i in (-1, 1)]; [m.put("FootballNetFence_01_15m", i * (L + 1.5), z0, -i * 90., layer="Cercados") for i in (-1, 1) if m.w > 15 and r.random() < .8]; m.S.path(m.p(-L + 4, z0), m.p(L - 4, z0), 2 * A - 2.)
    for x in np.arange(-L * .6, L * .61, 4.3): m.put("BenchStadium_01", x, z0 + A + 1.3, 180.)
    for x in (-L * .5, L * .5): m.comp("glorieta de bancos", x, z0 - A - .9, 0.)
    [m.luz(i * (L * .92), z0 + j * (A + .9), 180. if j > 0 else 0.) for i in (-1, 1) for j in (-1, 1)]; m.put("TrashBin_01", L * .3, z0 - A - .9, 0.); m.put("old_bike", -L * .8, z0 - A - 1.1, 80.); [m.arb(x, h * .94, None, .7, .95) for x in np.linspace(-w * .9, w * .9, 6)]; D.weeds(m.S, m.u, .3)


# ---------------------------------------------------------------- mercados
def _calle_de_puestos(m, K, z0, z1, x0, x1, paso, y=(0., 180.)):
    """Puestos cara a cara a los dos lados de un corredor, con un hueco de vez en cuando y ninguno a cordel. K: composiciones que salen, y cuánto."""
    r = m.r; n = 0; k = list(K); p = np.array([K[q] for q in k], float); ult = None
    for z, g in ((z0, y[0]), (z1, y[1])):
        x = x0 + r.uniform(0, .8)
        while x < x1:
            if r.random() < .1: x += paso * .6; continue
            q = np.where([a == ult for a in k], .35, 1.) * p; ult = k[int(r.choice(len(k), p=q / q.sum()))]; n += bool(m.comp(ult, x, z + r.normal(0, .22), g + r.normal(0, 4.5))); x += paso * r.uniform(.94, 1.16)
    return n


def puestos(m):
    """El mercado de la semana: dos o cuatro filas de puestos cara a cara, el corredor de losas y lo que traen los tenderos aparcado detrás."""
    r, w, h = m.r, m.w, m.h; K = {"puesto de verdura": 2.6, "puesto con sombrilla": 2., "puesto de flores": .9, "puesto de quesos": 1., "mesa de rastro": .5, "puesto de pescado": 2.4 if m.me["papel"] in ("marinero", "ribereño") else .3}; m.caja(-w + 1., w - 1., -h - 5., h * .74, "Cobblestone_01_Wave" if r.random() < .6 else "Pebbles_02"); c = 2.5; k = 0
    for z in ((-h * .44, h * .42) if h > 9.5 else (-h * .12,)): m.S.path(m.p(-w + 2, z), m.p(w - 2, z), 2.6); k += _calle_de_puestos(m, K, z - c, z + c, -w + 2.8, w - 2.4, 4.6, (0., 180.))
    for _ in range(5): m.comp(str(r.choice(["cajas", "palés", "carro del tratante", "leche y pan"])), r.uniform(-w + 2, w - 2), h - 1.3, r.uniform(150, 210))
    [m.luz(i * w * .9, -h * .02, -i * 90.) for i in (-1, 1)]; m.comp("glorieta de bancos", -w * .5, -h + .9, 180.); m.comp("servicios públicos", w * .5, -h + .9, 180.); [m.arb(x, h * .93, None, .65, .95) for x in np.linspace(-w * .92, w * .92, 5)]; m.comp("contenedor", w - 1.6, h * .84, 180.); return k


def rastro(m):
    """El rastro: mesas, mantas y muebles viejos sin mucho orden, y la gente que pasa entre medias."""
    r, w, h = m.r, m.w, m.h; m.disco(0, 0, w * .92, "Dirt_01", h * .86, .08); m.S.path(m.p(0, -h), m.p(0, -h * .5), 2.2); k = 0
    for z in np.arange(-h + 3., h - 1.6, 4.4): k += _calle_de_puestos(m, {"mesa de rastro": 2., "manta de rastro": 2., "trastos de rastro": 1.5, "puesto con sombrilla": .5, "alfombra de zoco": .6}, z, 1e4, -w + 2.4, w - 2., 4.1, (float(r.choice([0., 180.])), 0.))
    m.comp("glorieta de bancos", -w * .6, h - 1., 180.); m.comp("contenedor", w * .8, h - 1.1, 180.); [m.arb(x, z, None, .7, 1.) for x, z in ((-w + 1.2, h - 1.2), (w - 1.2, h - 1.2), (w - 1.3, -h * .3), (-w + 1.2, -h * .1))]; D.weeds(m.S, m.u, .25); return k


def lonja(m):
    """La lonja al aire libre: puestos de pescado, redes puestas a secar y cajas apiladas junto al agua o al camino que trae de ella."""
    r, w, h = m.r, m.w, m.h; m.caja(-w + 1., w - 1., -h - 5., h * .6, "Concrete_01" if r.random() < .5 else "Cobblestone_01_Wave"); m.S.path(m.p(-w + 2, -h * .3), m.p(w - 2, -h * .3), 2.6); k = _calle_de_puestos(m, {"puesto de pescado": 3., "puesto con sombrilla": 1., "puesto de verdura": .6}, -h * .3 - 2.5, -h * .3 + 2.5, -w + 2.8, w - 2.2, 4.8)
    for q, x in zip(r.permutation(["secadero", "red y nasas", "cajas", "barca varada", "palés"]), np.linspace(-w * .78, w * .78, 5)): m.comp(str(q), x, h * .66, 180. + r.normal(0, 8))
    [m.luz(i * w * .55, h * .26) for i in (-1, 1)]; m.comp("glorieta de bancos", w * .3, -h + .9, 180.); m.arb(w - 1.4, h - 1.3, None, .7, 1.); return k


def ganado(m):
    """La feria de ganado: corrales a los dos lados de un callejón de tierra, comederos, el carro del tratante y el pilón donde beben."""
    r, w, h = m.r, m.w, m.h; m.caja(-w * .96, w * .96, -h - 3., h * .92, "Dirt_01"); z = -h * .1; m.S.path(m.p(-w + 2, z), m.p(w - 2, z), 3.2); m.S.path(m.p(0, -h - 1), m.p(0, z), 3.); a = h * .92 - (z + 2.2); n = max(2, int(round((2 * w - 2.4) / 9.))); X = np.linspace(-w + 1.2, w - 1.2, n + 1); k = 0
    m.valla((X[0], h * .92), (X[-1], h * .92), BAJA); [m.valla((x, z + 2.2), (x, h * .92), BAJA) for x in X]
    for x, y in zip(X, X[1:]): l = y - x; m.valla((x, z + 2.2), (x + (l - 2.6), z + 2.2), BAJA); k += bool(m.comp("redil", (x + y) / 2, z + 2.2 + a * r.uniform(.45, .6), r.choice([0., 180.]) + r.normal(0, 12)))
    for x in (-w * .62, w * .62): k += bool(m.comp(str(r.choice(["carro del tratante", "carro de heno", "sacos y pienso"])), x, -h * .72, r.uniform(0, 360)))
    m.put("Trough_01", w * .3, -h * .62, 90.); m.put("WaterTank_01", w * .86, -h * .5, 0.); [m.comp("puesto de quesos" if r.random() < .5 else "puesto con sombrilla", x, -h * .78, 180.) for x in (-w * .3, w * .34)]; m.comp("banco sencillo", -w * .85, -h * .3, 90.); [m.arb(i * (w - .9), -h * .86, None, .75, 1.05) for i in (-1, 1)]; D.weeds(m.S, m.u, .7); return k


def zoco(m):
    """El zoco: toldos largos sobre un callejón de tenderetes, alfombras en el suelo, tinajas y el carro del que vende fruta."""
    r, w, h = m.r, m.w, m.h; m.caja(-w * .97, w * .97, -h - 4., h * .9, "Dirt_01"); z = -h * .28; m.S.path(m.p(-w + 2, z), m.p(w - 2, z), 2.8); k = 0; T_ = [n for n in ("market_tent_1", "market_tent_2") if has(n)]
    if T_:                                                     # el toldo corre a lo largo del fondo, con sus tenderetes debajo
        for x in ((-w * .5, w * .5) if w > 21.5 else (0.,)): k += m.put(str(r.choice(T_)), x, h * .42, 180.) is not None
    else: k += _calle_de_puestos(m, {"alfombra de zoco": 1.4, "puesto con sombrilla": 1.4, "mesa de rastro": 1.}, h * .16, h * .16 + 5.2, -w + 2.6, w - 2.2, 4.4)          # sin toldos, otro callejón de tenderetes
    [m.comp(str(r.choice(["carro del tratante", "puesto de verdura", "tinajas"])), i * w * r.uniform(.6, .8), -h * .82, 180.) for i in (-1, 1)]
    k += _calle_de_puestos(m, {"puesto de zoco": 2.6, "alfombra de zoco": 1.4, "puesto de verdura": 1.2, "mesa de rastro": .5}, z - 2.7, z + 2.7, -w + 2.6, w - 2.2, 4.3)
    for n, y in (("StandCar", 80.), ("kioks", 180.), ("drink_machine", 180.), ("StandCar", 260.)): has(n) and [m.put(n, r.uniform(-w + 3, w - 3), r.uniform(-h + 1.4, h - 1.4), y + r.normal(0, 8)) for _ in range(1)]
    for _ in range(4): m.comp(str(r.choice(["tinajas", "esteras", "sacos y pienso", "cajas"])), r.uniform(-w + 2.4, w - 2.4), h - 1.2, 180. + r.normal(0, 12))
    m.arb(w - 1.6, h - 1.5, None, .8, 1.05); m.arb(-w + 1.6, h - 1.6, None, .7, 1.); return k


# ---------------------------------------------------------------- plazas que faltaban
def cuadros(m):
    """Plaza de cuatro cuadros: césped orlado con vallita, un árbol en cada uno y el paso en cruz de losa."""
    r, w, h = m.r, m.w - .8, m.h - .8; f = "Cobblestone_01_Wave" if r.random() < .6 else "Pebbles_02"; e = 1.5; V = VALLITA[int(r.integers(4))]; R = min(w, h) * .3; m.caja(-m.w, m.w, -e, e, f); m.caja(-e, e, -m.h - 5., m.h, f); m.disco(0, 0, R + 1., f); m.S.path(m.p(0, -m.h), m.p(0, -R), 2.4); m.S.path(m.p(-w, 0), m.p(-R, 0), 2.2); m.S.path(m.p(R, 0), m.p(w, 0), 2.2)
    n = next((q for q in r.permutation([q for q in ("ConcreteTreepot_01", "StatueCharacter_01", "StatueStPeter_01", "PosterColumn_01") if has(q)]) if trad(str(q)) == q), None); n and m.put(str(n), 0, 0, 180.); n == "ConcreteTreepot_01" and m.mata(0, 0, "b_juniperus_communis_1s", .4, .5)
    for i in (-1, 1):
        for j in (-1, 1): a = e + .5; m.valla((i * (a + R * .7), j * a), (i * w, j * a), V); m.valla((i * a, j * (a + R * .7)), (i * a, j * h), V); m.arb(i * (a + w) / 2 + i * .5, j * (a + h) / 2 + j * .4, None, .62, .9); m.comp("glorieta de bancos", i * (R + 1.4), j * (e - .2), 180. if j > 0 else 0.); m.arriate(i * (e + 1.9), j * (h * .82), .9, .7); m.put(m.pot, i * w * .9, j * h * .86)
    m.luz(e + .7, -h * .8); m.luz(-e - .7, h * .8, 0.); m.put("TrashBin_01", -e - .7, -h * .86, 0.)


def quiosco(m):
    """La plaza del quiosco: la prensa, el teléfono, la cartelera y cuatro bancos donde se espera el autobús."""
    r, w, h = m.r, m.w, m.h; m.caja(-w * .92, w * .92, -h - 5., h * .8, "Cobblestone_01_Wave" if r.random() < .5 else "Concrete_01"); n = str(r.choice([q for q in ("NewspaperBooth_E_01_redyellow", "NewspaperBooth_E_01_grey", "NewspaperBooth_E_01_redwhite", "NewspaperBooth_USSR_01_grey") if has(q)])); m.put(n, -w * .42, h * .3, 270. + 0. if r.random() < .5 else 90.); m.S.path(m.p(0, -h), m.p(0, h * .4), 2.4)
    m.put("PosterColumn_01", w * .1, -h * .62, 0.); m.comp("servicios públicos", w * .52, h * .74, 180.); [m.comp("glorieta de bancos", w * .55, z, 270.) for z in np.linspace(-h * .5, h * .3, 3 if m.big else 2)]; [m.put(m.pot, x, -h * .84) for x in (-w * .8, -w * .4, w * .8)]; [m.arb(x, h * .9, None, .7, .95) for x in np.linspace(-w * .85, w * .85, 4 if m.big else 3)]; m.arb(w * .84, -h * .2, None, .75, 1.); m.luz(w * .28, -h * .84); m.comp("quiosco de prensa", -w * .82, -h * .4, 90.); m.put("TrashBin_01", -w * .1, h * .72, 180.)


def pilón(m):
    """La plazuela del pilón: el caño, los abrevaderos en fila, piedra mojada alrededor y un banco corrido a la solana."""
    r, w, h = m.r, m.w, m.h; x, z = w * r.uniform(-.2, .2), h * .34; f = "Cobblestone_01_Wave" if r.random() < .7 else "Pebbles_02"; m.disco(x, z - .6, w * .6, f, h * .55, .07); m.caja(x - 1.5, x + 1.5, -h - 5., z, f); m.S.path(m.p(x, -h), m.p(x, z - 2.2), 2.2); n = str(r.choice([q for q in ("Spring_01", "WellPump_01_base", "Well_01") if has(q)])); m.put(n, x, z + .9, 180.); [m.put("Trough_01", x + i * 2.7, z + .7, 90.) for i in (-1, 1)]; m.put("Trough_01", x + 5.9, z + .7, 90.) if m.big else None
    [m.comp("banco sencillo", x + i * w * .56, z - h * .5, -i * 90.) for i in (-1, 1)]; m.comp("tertulia vieja" if r.random() < .5 else "mesa vieja", x - w * .5, -h * .7, r.uniform(-20, 20)); m.arb(x + w * .62, z + h * .3, None, .9, 1.15); [m.arb(q * w, h * .92, None, .55, .85) for q in (-.8, -.35, .3)]; m.put(str(r.choice([q for q in ("StatueStPeter_01_pedestal", "BelfrySmall_01", "CalvarySmall_02") if has(q)])), w * .7, -h * .6, 180.); m.comp("poste de avisos", -w * .75, -h * .84, 180.); m.luz(x + 2.3, -h * .82)


TRAZAS = {q.__name__: q for q in (jardín, alameda, merendero, soto, juegos, pista, puestos, rastro, lonja, ganado, zoco, cuadros, quiosco, pilón)}


# ---------------------------------------------------------------- el reparto
def _cerca(r, k):
    from .lots import STYLE
    q = [e for e in CERCA.get(k, (None,)) if e is None or STYLE.get(e)]; return None if not q else q[int(r.integers(len(q)))]


def _pesa(r, base, gusto, usados):
    w = {k: v * .3 ** usados.get(k, 0) for k, v in {**base, **gusto}.items()}; k = list(w); p = np.array([w[q] for q in k]); q = str(k[int(r.choice(len(k), p=p / p.sum()))]); usados[q] = usados.get(q, 0) + 1; return q


def programa(W, N, r, usados):
    """Qué le toca a un pueblo además de la plaza mayor: [(oficio, traza)]. Crece con el tamaño y con el carácter de la comarca; ninguna aldea tiene de todo."""
    n = N["size"]; k = float((W.ent.get("carácter") or {}).get("vida", 1.)); pa = N["id"]["papel"]; seco = W.cfg.entorno in ("arido", "montana", "sabana"); frío = W.cfg.entorno == "artico"; L = []; mide = lambda a: int(a) + int(r.random() < a - int(a))
    for _ in range(mide(np.clip((n - 24) / 30., 0., 3.) * k)): L.append(("plaza", None))
    b = {**PARQUES}; b = {q: v * {"jardín": .25, "alameda": .5, "merendero": .3, "juegos": 0., "pista": .8, "soto": 1.4}[q] for q, v in b.items()} if seco else {q: v * {"jardín": .3, "merendero": .5}.get(q, 1.) for q, v in b.items()} if frío else b; ya = {}
    for _ in range(mide(np.clip((n - 18) / 26., 0., 3.4) * k * (.6 if seco else 1.))): L.append(("parque", _pesa(r, b, {q: v * (b[q] / PARQUES[q]) for q, v in GUSTO.get(pa, {}).items()}, usados["parque"])))
    q = {**MERCADOS, **({"zoco": 2.6} if seco else {}), **({"puestos": 0.} if frío else {})}; g = {a: v for a, v in FERIA.get(pa, {}).items() if q.get(a, 1.) > 0.}
    for _ in range(mide(np.clip((n - 16) / 36., 0., 2.) * k)): L.append(("mercado", _pesa(r, q, g, usados["mercado"])))
    return L


def reserva(S, k, N):
    """Aparta el suelo de los sitios públicos antes de que lleguen las casas: las plazuelas en los cruces que quedan, el mercado cerca del centro y los parques donde haya sitio llano."""
    from .places import compound, plot
    W, r = S.W, S.r; usados = W.__dict__.setdefault("_trazas", {"parque": {}, "mercado": {}, "plaza": {}}); out = W.log.setdefault("espacios", []); J = np.array([L.p[e] for L in W.roads if L.kind in ("asfalto", "calle", "tierra") and not rural(L) for e in (0, -1)]).reshape(-1, 2); J = J[np.linalg.norm(J - N["p"], axis=1) < N["r"] * .85]; ya = [np.asarray(N.get("plaza_en", N["hub"]), float)]
    via = 10. * sum(int((np.linalg.norm(L.p - N["p"], axis=1) < N["r"]).sum()) for L in W.roads if L.kind in ("asfalto", "calle", "tierra")); gasto = 0.; prieto = N.get("prieto", 1.) < .8
    for of, t in programa(W, N, r, usados):
        if gasto > .2 * via: S.fail["sin calle que ceder"] = S.fail.get("sin calle que ceder", 0) + 1; break          # la fachada de las calles es sobre todo para las casas
        if of == "plaza": M = [q for q in dict.fromkeys([*NUEVAS.get(N["id"]["papel"], ()), *N["id"]["plaza"], *PLAZUELA]) if q != N["id"]["plaza"][0]]; M.sort(key=lambda q: usados["plaza"].get(q, 0) + r.uniform(0, .9)); t = M[0]
        w, h = MEDIDA.get(t, MEDIDA["plazuela"]) if of != "plaza" else MEDIDA["plazuela"]; e = r.uniform(.9, 1.12) * (1. if of == "plaza" else np.clip(.78 + N["size"] / 170., .8, 1.12)); C = [c for c in J if min(np.linalg.norm(c - q) for q in ya) > 55.] if of == "plaza" else [N["hub"]]
        if not len(C): continue
        c = C[int(r.integers(len(C)))]; g = None
        for f in (1., .86, .72):
            for giro in (((1, 0) if prieto else (0, 1)) if of == "parque" and t != "alameda" else (0,)):          # donde la calle es cara, el parque da a ella por lo estrecho
                a, b = (w * e * f, h * e * f) if not giro else (h * e * f, w * e * f); g = plot(S, c, 45. if of == "plaza" else N["r"] * (.6 if of == "mercado" else .95), a, b, tries=140, slope=6.5, close=of == "plaza" or of == "mercado", borde=N["r"] * .62 if t in ("pista", "soto", "merendero", "ganado") else 0.)
                if g: break
            if g: break
        if not g: S.fail["sin sitio: " + of] = S.fail.get("sin sitio: " + of, 0) + 1; continue
        f_, n, R = g; gasto += 2 * f_[4] + 3.; S.mark(quad(f_, 1)); S.level(quad(f_)); st = _cerca(r, t) if of != "plaza" else None; u = compound(S, n, [], of, (.8, 8, .8), area=f_, frente=st, lado=st, fondo=st, abierto=st is None, paso=2.4 if t != "ganado" else 4., centro=True); u["nuc"] = k; u["motivo" if of == "plaza" else "traza"] = t; usados["plaza"][t] = usados["plaza"].get(t, 0) + (of == "plaza"); ya.append(u["c"]); W.recreo = [*getattr(W, "recreo", ()), np.asarray(quad(f_), float)]; N.setdefault("espacios", []).append((of, t, u["c"])); out.append(f"{of}: {t}")


def viste(S, u, T, a):
    """Dibuja el recinto con su traza."""
    m = Mano(S, u, T, a); m.u = u; return TRAZAS[u["traza"]](m)


def monta(S, u, T, a, motivo):
    m = Mano(S, u, T, a); m.u = u; TRAZAS[motivo](m); D.weeds(S, u, .12)
