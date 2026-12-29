"""El plano del solar: un patio no es un césped con cosas encima.

Quien vive en una casa reparte su terreno: el huerto donde no estorba, el corral arrimado al cobertizo, la mesa a un paso de la puerta, la leña donde llega el carro. Aquí se
mide lo que queda libre de verdad (descontando paredes, cercas, pasos y taludes) y se reparte en rincones según el oficio, la época y el país. Cada rincón busca el sitio que
le va, trae su suelo y su manera de ordenarse, y queda unido a la puerta por una senda que rodea lo que hay y aprovecha las que ya existen. Dos patios del mismo oficio no
comparten ni qué rincones tienen, ni dónde, ni cómo están trazados por dentro."""
import cv2
import numpy as np
from scipy import ndimage as nd
from skimage.graph import MCP_Geometric

from . import espacios, estacion
from .core import bil, has, near, trad
from .lots import inside
from .site import bear
from .solid import CERCA, LOSA, OBJETO, SUELO, box, foot, kind, quad, rot
from .surtido import familia

PASO = .5                                   # lado de la celda con que se mide el patio
SIEMBRA = "Dirt_01"

ESCENAS = """
tendal de caña | PoleFence_01_Pole -1.6 0 0; PoleFence_01_Pole 0 0 0; PoleFence_01_Pole 1.6 0 0; TomatoCrop_01 -1.2 .1 r x6
rincón de lectura | ChairOld_01 0 0 0 ~14; TableSmall_01_LightWood .9 .1 r; LitterInterior_USSR_01_newspaper_V1 0 0 r ^; FlowerpotFlowers_01_begonia_red -.8 .2 r; FlowerpotFlowers_01_tagetes_yellow -1.1 -.2 r ?.7
mesa larga | PicnicTable_01 0 0 0; PicnicTable_01 2.1 .1 3 ?.6; Crate_Bottles_01 -1.7 .4 r; BasketWicker_01 0 1.7 r ?.6; LogChopping_01 -1.8 -.8 r ?.5
mesa y bancos | TableOld_01/Table_01 0 0 0; Samovar_01 .3 0 r ^ ?.6; BenchWooden_01 0 1.1 180 ~5; BenchWooden_01 0 -1.1 0 ~5; Stool_01 1.5 .1 r ?.7; BasketWicker_01 -1.4 .5 r ?.5
corro de troncos | Fireplace_01 0 0 r; WoodLog_01_A 0 1.9 90 ~10; LogChopping_01 1.7 .3 r; LogChopping_01 1.5 -.9 r ?.7; LogChopping_01 -1.6 -.5 r; WoodKindling_01 -1.4 1.2 r; WoodKindling_01 -1.9 1. r ?.6
cosecha de manzana | Crate_01_brown 0 0 r; Crate_01_orange .7 .2 r; Crate_01_ivory .2 .8 r ?.7; BasketWicker_01_wood -.7 .3 r; LadderWooden_01 -1.5 -.2 0 /9 ?.4
montón de hojas | FallenLeavesPile_01_V1 0 0 r @.62; RakeManure_01 1.4 .2 r; BasketLaundry_01 -1.4 .4 r ?.4; Wheelbarrow_01 1.9 -.6 r ?.5
ramas de poda | BranchTrash_dec_01/BranchTrash_con_01 0 0 r @.42; Scythe_01 1.5 .2 r ?.3; WoodKindling_01 -1.6 .5 r; Wheelbarrow_01 1.8 -1. r ?.5
pila de heno | HayPile_01 0 0 r @.9; HaystackDryer_01_folded 2.4 .6 r; RakeManure_01 -1.9 .3 r; HayBale_01_square_small 2. -1. r ?.6; HayBale_01_square_small 2.6 -1.5 r ?.4
bebedero | Trough_01 0 0 90; Bucket_01 1.9 .4 r; MilkCan_01 -1.9 .3 r ?.6; BarrelMetal_01_blue_open 2.1 -.5 r ?.5
salazón | TableOld_01_white/TableOld_01 0 0 0; Crate_01_white 0 0 4 ^; Bucket_02 1.1 .2 r; Bucket_01 1.4 -.3 r ?.6; Crate_01_white -1.1 .2 r x2; BarrelMetal_01_blue_open -1.9 .1 r
redes al sol | FishingNet_02 0 0 r; FishingBuoy_01 2.4 .3 r; FishingBuoy_01 2.7 -.2 r; FishingBuoy_01 2.3 -.5 r ?.6; LobsterTrapWooden_01 -2.5 .3 r; LobsterTrapWooden_02 -2.6 -.6 r; Stool_01 .3 -2.2 r
sofá de la calle | Sofa_01 0 0 0; CrateWooden_02_1x1x1/BoxWooden_01 0 1.5 r; BeerBottle_01_group 0 0 r ^; Armchair_01/Armchair_03 1.9 .9 250 ~9; Tire_UAZ469_pile_01 -1.7 .2 r ?.5
electrodomésticos viejos | Fridge_01/FridgeSmall_01 0 0 0; WashingMachine_01 .9 .1 6; Heater_01_orange -.9 .3 r; Boiler_01 -1.6 .1 0 ?.6; TVSet_01 .3 1. r; p_urtica_dioica_0s 1.7 .4 r
banco de carpintero | Workbench_02/TableWorkshop_01 0 0 0; ToolBox_01_grey .3 0 r ^; PlankPile_01_Medium 0 2. 90; SackTruck_01 -2. .3 r ?.6; WoodKindling_01 1.8 .4 r; Stool_02 -.6 -1.1 r
caballete de sierra | CartSawmill_01_log 0 0 90; WoodLog_01_A 0 1.5 90 ~7; LogChopping_01 1.7 .2 r; WoodKindling_01 1.2 -.7 r; WoodKindling_01 -1.4 .8 r ?.7; c_branches_debris_sparse_01 .2 -.9 r
motor en el suelo | EngineCrane_01 0 0 0; Cardboard_04 0 1.4 r; ToolBox_01_red 1.1 .9 r; Tire_M998 -1.3 .4 r; Jerrycan_01 1.2 .1 r; BarrelMetal_01_grey_open -1.4 -.7 r
hormigonera | ConcreteMixer_01 0 0 r; SackUniversal_01_Pile 1.8 .2 r; Bucket_01 .3 1.4 r; Wheelbarrow_01 -1.7 .4 r; SandPile_01 -.4 4. r @.34
bloques y tejas | BrickPile_01_Large 0 0 0; BrickPile_01_Medium 1.2 .1 0; Pallet_01 -1.3 0 0; BrickPile_01_Medium -1.3 1.4 90 ?.6; Cardboard_02 .8 1.4 r
mesa de trabajo del huerto | TableOld_01_brown/TableOld_01 0 0 0; PotOld_01 .3 0 r ^; PlantRoom_03 .95 .2 r; FlowerpotFlowers_01_tagetes_orange -.95 .1 r; FlowerpotFlowers_01_begonia_white -1.25 .3 r; SackUniversal_01 1.7 .2 r; WateringCan_01 -1.6 -.2 r
herramientas en la pared | ToolRack_01_tool_01/LadderWooden_01_Long 0 .25 0 /8; RakeManure_01 .7 .3 0 /9; Scythe_01 1.4 .3 0 /9; Broom_01 -.7 .3 0 /9; Wheelbarrow_01 -1.9 .15 270 ?.6
tiestos viejos | PotOld_01 0 .1 r; PlantRoom_02 .5 .12 r; PlantRoom_04 .95 .15 r; PlantRoom_03 .3 .6 r ?.7; FlowerpotFlowers_01_begonia_pink -.45 .12 r; WoodenBoxCluttered_04 -1. .1 r ?.5
silla al sol | ChairOld_01/ChairOld_02/ChairRecreation_01_white 0 .25 0 ~10; Stool_02 .75 .2 r; BasketWicker_01 -.75 .15 r ?.6; LitterInterior_USSR_01_newspaper_V1 .4 .9 r ?.3
barril y caño | BarrelMetal_01_blue_open/BarrelMetal_01_rust 0 .05 r; Bucket_02 .7 .15 r; WateringCan_01 -.7 .2 r ?.7; p_urtica_dioica_0s 1.2 .2 r ?.5
botas y cubos | BenchWooden_03 0 .1 0; Bucket_01 1.1 .15 r; BasketLaundry_01 -1.2 .12 r; Broom_01 1.6 .3 0 /9
leña menuda | WoodKindling_Crate_01 0 .1 0; WoodKindling_01 .9 .2 r x2; LogChopping_01 -1. .3 r; Crate_Firewood_01 2.4 .15 0 ?.5
""".strip()


# ---------------------------------------------------------------- dónde cabe cada cosa
class Plano:
    """El solar visto desde arriba, en celdas de medio metro y en los ejes que mandan en él: los de la casa o los de su linde más larga."""

    def __init__(s, S, u, y=None):
        s.S, s.u = S, u; P = np.asarray(u["P"], float); s.c = np.asarray(u["c"], float); s.a = u["yaw"] if y is None else y; R = rot(s.a); s.R = R if R[:, 1] @ u["e2"] > 0 else -R; q = (P - s.c) @ s.R; s.lo = np.floor(q.min(0)); n = np.ceil((q.max(0) - s.lo) / PASO).astype(int) + 1; s.n = n
        X, Z = np.meshgrid(np.arange(n[0]), np.arange(n[1])); s.Q = s.c + (np.stack([X, Z], -1) * PASO + s.lo) @ s.R.T; Q = s.Q.reshape(-1, 2); sh = X.shape; s.d = inside(P, Q).reshape(sh); W = S.W
        s.libre = (s.d > .75) & (bil(S.edge, Q).reshape(sh) > .7) & (near(S.slope, Q).reshape(sh) < 13) & (near(W.H, Q).reshape(sh) > W.alto(.9)) & (near(W.river_d, Q).reshape(sh) > 7.5)
        s.casa = np.zeros(sh, np.uint8); s.senda = np.zeros(sh, np.uint8); f = np.array([*(s.c + s.R @ (s.lo + n * PASO / 2)), *s.R[:, 0], *(n * PASO / 2 + 1)]); duro = np.zeros(sh, np.uint8)
        for i in S.sol.near(f): cv2.fillPoly(duro, [s.px(quad(S.sol.B[i], .5 if S.sol.k[i] != LOSA else .1))], 1)
        for b in u["builds"]: cv2.fillPoly(s.casa, [s.px(quad(b["f"]))], 1)
        for i in S.cam.near(f): cv2.fillPoly(s.senda, [s.px(quad(S.cam.B[i], .1))], 1)
        s.duro = duro > 0; s.libre &= ~s.duro; s.anda = (s.d > .35) & ~s.duro; s.libre0 = s.libre & (s.senda == 0); s.libre = s.libre0.copy(); s.dc = nd.distance_transform_edt(s.casa == 0) * PASO if s.casa.any() else np.full(sh, 9.); s.fondo = (Z * PASO + s.lo[1]) / max(q[:, 1].max(), 1.); s.costes()

    def px(s, C): return np.rint(((np.asarray(C, float) - s.c) @ s.R - s.lo) / PASO).astype(np.int32)

    def costes(s):
        """Lo que cuesta llegar andando a cada rincón desde las sendas que ya hay."""
        k = np.where(s.anda, 1. + 1.5 * (s.d < 1.) + 2. * (s.dc < .8), -1.); k[(s.senda > 0) & s.anda] = .35; ini = np.argwhere((s.senda > 0) & s.anda); s.mcp = MCP_Geometric(k) if len(ini) else None; s.coste = s.mcp.find_costs([tuple(i) for i in ini])[0] if len(ini) else np.zeros(k.shape)

    def m2(s): return float(s.libre.sum()) * PASO ** 2

    def busca(s, r, ancho, hondo, gusto, prueba=7):
        """Hueco para un rincón de esas medidas; gusto = (junto a la casa, junto a la linde, al fondo). Devuelve centro, medidas y lado por el que se entra."""
        I = cv2.integral((~s.libre).astype(np.uint8)); T = sorted([(r.uniform(*ancho), r.uniform(*hondo)) for _ in range(prueba)], key=lambda t: -t[0] * t[1] * r.uniform(.6, 1.)); G = nd.gaussian_filter(r.normal(0, 1, s.libre.shape), 3.); G /= max(G.std(), 1e-6); mejor = None
        for w, h in T:
            for a, b, gira in ((w, h, 0), (h, w, 1)) if r.random() < .5 else ((h, w, 1), (w, h, 0)):
                m, n = int(np.ceil(a / PASO)), int(np.ceil(b / PASO))
                if m >= s.n[0] or n >= s.n[1]: continue
                hay = I[n:, m:] - I[:-n, m:] - I[n:, :-m] + I[:-n, :-m] == 0
                if not hay.any(): continue
                z, x = np.nonzero(hay); cz, cx = z + n // 2, x + m // 2; cz, cx = np.minimum(cz, s.libre.shape[0] - 1), np.minimum(cx, s.libre.shape[1] - 1); dv = np.minimum(np.minimum(s.d[z, x], s.d[np.minimum(z + n, s.libre.shape[0] - 1), x]), np.minimum(s.d[z, np.minimum(x + m, s.libre.shape[1] - 1)], s.d[np.minimum(z + n, s.libre.shape[0] - 1), np.minimum(x + m, s.libre.shape[1] - 1)])); dc = np.maximum(s.dc[cz, cx] - min(a, b) / 2, 0)
                v = gusto[0] * np.exp(-dc / 4.) + gusto[1] * np.exp(-np.maximum(dv - .8, 0) / 1.6) + gusto[2] * s.fondo[cz, cx] + .34 * G[cz, cx]; j = int(np.argmax(v)); mejor = (z[j], x[j], n, m, a, b); break
            if mejor: break
        if not mejor: return None
        z, x, n, m, a, b = mejor; c = np.array([x + m / 2, z + n / 2]) * PASO + s.lo; L = []
        for d, p in ((np.array([0., 1.]), (z - 1, x + m // 2)), (np.array([0., -1.]), (z + n + 1, x + m // 2)), (np.array([1., 0.]), (z + n // 2, x - 1)), (np.array([-1., 0.]), (z + n // 2, x + m + 1))):          # se entra por el lado más a mano
            i = min(max(p[0], 0), s.libre.shape[0] - 1), min(max(p[1], 0), s.libre.shape[1] - 1); L.append((float(s.coste[i]) if s.anda[i] else np.inf, i, d))
        k, i, d = min(L, key=lambda t: t[0]); entra = np.isfinite(k); w, h = (a, b) if d[0] == 0 else (b, a); return {"c": s.c + s.R @ c, "a": bear(s.R @ d), "w": w / 2, "h": h / 2, "celda": i if entra else None, "caja": (z, x, n, m)}

    def ocupa(s, k, aire=.6):
        z, x, n, m = k["caja"]; e = int(round(aire / PASO)); s.libre[max(z - e, 0): z + n + e + 1, max(x - e, 0): x + m + e + 1] = False; s.duro[z: z + n + 1, x: x + m + 1] = True; s.anda[z: z + n + 1, x: x + m + 1] = False

    def camino(s, k, w=1.):
        """La senda hasta el rincón: rodea lo que hay y se une a la más próxima."""
        if k["celda"] is None or s.mcp is None: return []
        T = np.array(s.mcp.traceback(k["celda"]))[:, ::-1]
        if len(T) < 4: return []
        q = cv2.approxPolyDP(T.astype(np.float32).reshape(-1, 1, 2), 1.1, False).reshape(-1, 2) * PASO + s.lo; Q = s.c + q @ s.R.T
        for a, b in zip(Q[:-1], Q[1:]): s.S.path(a, b, .9); s.S.W.wear.append((a, b, w))
        cv2.polylines(s.senda, [T.reshape(-1, 1, 2).astype(np.int32)], False, 1, 2); s.libre &= cv2.dilate(s.senda, np.ones((3, 3), np.uint8)) == 0; s.costes(); return Q


# ---------------------------------------------------------------- la mano que dibuja cada rincón
class Rincon(espacios.Mano):
    """Un rincón en sus ejes: x a lo ancho, z hacia el fondo; se entra por z = −h."""

    def __init__(m, S, u, k, est):
        m.S, m.W, m.r, m.P, m.u, m.w, m.h, m.a, m.est = S, S.W, S.r, u["P"], u, k["w"], k["h"], k["a"], est; R = rot(m.a); m.T = lambda x, z: k["c"] + R @ np.array([x, z]); m.g = int(m.r.choice([-1, 1])); m.big = False; N = m.W.nuclei[u["nuc"]] if u["nuc"] >= 0 else None; m.me = N["id"] if N else {"árbol": ["t_malus_domestica_2s"], "farola": None}; m.tr = m.me["árbol"][0]; m.nieve = est["nombre"] == "invierno" or estacion.nevado(m.W, *k["c"])

    def put(m, n, x, z, y=0., sc=1., layer="Detalle", tilt=True, aire=0.): return m.S.spot(layer, n, *m.p(x, z), m.a + y * m.g, sc, P=m.P, tilt=tilt, m=aire, cam=False) if n and has(n) else None

    def uno(m, L, x, z, y=0., sc=1., **k):
        """La primera de la lista que exista y quepa, barajadas; antes, las que el pueblo aún no tiene por todas partes. Lo puesto se apunta."""
        for n in sorted(map(str, m.r.permutation([n for n in L if has(n)])), key=lambda n: not m.cabe(familia(n))):
            i = m.put(n, x, z, y, sc, **k)
            if i is not None: m.cabe(familia(n), True); return i

    def comp(m, n, x, z, y=0., need=.4): return m.S.comp(n, m.p(x, z), m.a + y * m.g, m.P, free=True, layer="Detalle", need=need) if n in D().COMP else 0

    def cabe(m, f, pon=False):
        """¿Admite el pueblo otro solar con esta familia de trastos? Lo que ya cansa deja sitio a otra cosa que haga lo mismo. Con pon, se apunta."""
        su = getattr(m.S.W, "surtido", None)
        if su is None: return True
        k = tuple(np.rint(np.asarray(m.P).mean(0)).astype(int)); su.solares.setdefault(k, {}); su.apunta(f, k) if pon else None; return pon or su.cabe(f, k)

    def alguna(m, L, x, z, y=0.):
        for n in m.r.permutation(L):
            if m.comp(str(n), x, z, y): return str(n)

    def planta(m, n, x, z, sc=1., y=None): return m.S.spot("Cultivos", n, *m.p(x, z), m.r.uniform(0, 360) if y is None else m.a + y * m.g, sc, P=m.P, road=None, slope=40, cam=False)

    def hunde(m, n, x, z, dy, sc=1.):
        """Planta metida en la tierra de un bancal o tiesto enterrado: se ve la flor, no la maceta."""
        n = trad(n, 3); q = m.p(x, z); n = estacion.sirve(m.W, n, *q)
        if n and inside(m.P, q)[0] > .25 and 3 < q.min() and q.max() < m.W.cfg.size - 3: m.W.add("Cultivos", n, *q, m.r.uniform(0, 360), sc, dy=dy, tag="sobre", tr=False); return True

    def tierra(m, x0, x1, z0, z1, f=None):
        T = __import__("mapgen.huertas", fromlist=["TERRENO"]).TERRENO; m.W.plots.append((np.array([m.p(x, z) for x, z in ((x0, z0), (x1, z0), (x1, z1), (x0, z1))]), f or T.get("col", SIEMBRA), "patio", "patio"))

    def firme(m, x0, x1, z0, z1, f):
        """Suelo de estar, de borde irregular."""
        j = lambda: m.r.uniform(-.25, .25); m.suelo([(x0 + j(), z0 + j()), ((x0 + x1) / 2, z0 + j()), (x1 + j(), z0 + j()), (x1 + j(), (z0 + z1) / 2), (x1 + j(), z1 + j()), ((x0 + x1) / 2, z1 + j()), (x0 + j(), z1 + j()), (x0 + j(), (z0 + z1) / 2)], f)

    def linderos(m):
        """Las vallas de la parcela que quedan cerca, en los ejes del rincón: (punto, rumbo, hacia fuera, grueso)."""
        P = np.asarray(m.u["P"], float); g = 1 if D().area(P) and (P[:, 0] @ np.roll(P[:, 1], -1) - P[:, 1] @ np.roll(P[:, 0], -1)) > 0 else -1; o = []; c = m.p(0, 0)
        for a, b in zip(P, np.roll(P, -1, 0)):
            L = np.linalg.norm(b - a)
            if L < 3: continue
            v = (b - a) / L; fuera = np.array([v[1], -v[0]]) * g; s = float(np.clip((c - a) @ v, 0, L)); q = a + v * s
            if np.linalg.norm(q - c) > m.w + m.h + 3: continue
            I = [k for k in m.S.sol.near(np.array([*q, *v, min(L / 2, 6.), 1.])) if m.S.sol.k[k] == CERCA and abs(m.S.sol.B[k][2:4] @ v) > .97]
            if I: d = [float((m.S.sol.B[k][:2] - q) @ -fuera + m.S.sol.B[k][5]) for k in I]; o.append((a, v, fuera, L, max([x for x in d if x < 1.3] or [.1])))
        return o

    def cercado(m, clase, ancho=1.3):
        """Un corral de verdad. Se arrima a la valla de la parcela, que le sirve de espalda (y de costado si cae en un rincón), y solo levanta los lados que faltan; cerca que duplica a otra a un metro no la pone nadie. Devuelve sus semilados y dónde queda el portillo."""
        r, S, W = m.r, m.S, m.W; Q = [(n, l) for n, l in VALLAS[clase] if has(n) and trad(n, 1) == n]
        if not Q: return None
        por = PORTILLO.get(clase); por = por if por and has(por) else None; hp = box(por)[3] - box(por)[0] if por else ancho * 1.8; p = Q[-1][1]; E = m.linderos(); R = rot(m.a); lados = [(np.array(t), h) for t, h in (((0., 1.), m.h), ((1., 0.), m.w), ((-1., 0.), m.w))]; esp = None
        for n, h in lados:                                     # ¿qué lado del hueco mira a una valla?
            nm = R @ n; s = m.T(*(n * h))
            for e in E:
                d = float((e[0] - s) @ e[2])
                if nm @ e[2] > .985 and -.3 < d < 2.4 and 0 < (s - e[0]) @ e[1] < e[3] and (esp is None or d < esp[1]): esp = (e, d, n)
        w, h = (m.w, m.h) if esp is None or esp[2][0] == 0 else (m.h, m.w); c = m.T(0, 0)
        if esp is not None:                                    # los ejes del corral pasan a ser los de esa valla
            e, d, _ = esp; m.a = bear(e[2]); R = rot(m.a); y1 = float((e[0] - c) @ R[:, 1]) - e[4] - .04; h_ = np.floor((h + y1) / p + .02) * p
        else: y1 = h; h_ = np.floor(2 * h / p + .02) * p
        cab = lambda t: np.floor((t - hp) / p + .02) * p + hp; x0, x1 = -w, w; pega = 0
        for g in (-1, 1):                                      # los costados: si otra valla corre al lado, o se apoya en ella o se aparta
            for e in E:
                if esp is not None and e is esp[0] or abs(e[2] @ R[:, 0]) < .94: continue
                k = np.array([[y1 - h_, 1.], [y1, 1.]]); o = e[0] - c; q = np.array([(o @ e[2] - (R[:, 1] @ e[2]) * y) / (R[:, 0] @ e[2]) for y in (y1 - h_, y1)])
                if not (q * g > 0).all() or np.abs(q).min() - w > 1.95 or np.sign(R[:, 0] @ e[2]) != g: continue
                if esp is not None and not pega and np.ptp(q) < .3: pega = g; x_ = float(np.abs(q).min()) - e[4] - .04; x0, x1 = (x0, x_) if g > 0 else (-x_, x1)
                else: x0, x1 = (x0, min(x1, np.abs(q).min() - 1.95)) if g > 0 else (max(x0, 1.95 - np.abs(q).min()), x1)
        L = float(cab(x1 - x0))
        if L < 2.6 or h_ < 2.: return None
        if pega > 0: x0 = x1 - L
        elif pega < 0: x1 = x0 + L
        else: x0, x1 = (x0 + x1 - L) / 2, (x0 + x1 + L) / 2
        y0 = y1 - h_; k0 = float(r.integers(0, int(round((L - hp) / p)) + 1)) * p + x0; T = lambda x, y: c + R @ np.array([x, y]); tr = [((x0, y0), (k0, y0)), ((k0 + hp, y0), (x1, y0))] + ([((x0, y1), (x0, y0))] if pega >= 0 else []) + ([((x1, y0), (x1, y1))] if pega <= 0 else []) + ([((x1, y1), (x0, y1))] if esp is None else []); W.vallas = g_ = getattr(W, "vallas", 10 ** 7) + 1; O = []
        for a, b in tr:
            A, B = T(*a), T(*b); l_ = float(np.linalg.norm(B - A)); f = l_; s = 0.; t = []
            if l_ < p * .9: continue
            for nm, l in Q:
                while f >= l - .05: t.append((nm, l)); f -= l
            v = (B - A) / l_
            for i in r.permutation(len(t)): O.append((t[i][0], A + v * s, v, t[i][1])); s += t[i][1]
        if por: O.append((por, T(k0, y0), R[:, 0], hp))
        F = []; S.tropa_ = None
        for nm, a, v, l in O:
            b = box(nm); q = a - v * (b[0] + max(b[3] - b[0] - l, 0) / 2); y = float(np.degrees(np.arctan2(-v[1], v[0]))); hh = bil(W.H, np.array([a, a + v * l])); f = S.ok(nm, *q, y, 1., cam=False, skip=g_, road=.3)
            if f is None or abs(hh[1] - hh[0]) > .3 * l or len(S.cam.hits(f)) or kind(nm) == CERCA and S.doble(f, g_): return None          # o se cierra entero o no se cierra
            F.append((nm, q, y, f, float(-np.degrees(np.arctan2(hh[1] - hh[0], l))) if nm != por else 0.))
        for nm, q, y, f, ro in F: W.add("Parque", nm, *q, y, 1., roll=ro, tag=f"v{g_}", tr=False); S.sol.add(f, kind(nm), g_)
        if not por:
            for x in (k0, k0 + hp): has("PoleFence_01_Pole") and (W.add("Parque", "PoleFence_01_Pole", *T(x, y0), m.a, 1., tag=f"v{g_}", tr=False), S.sol.add(foot("PoleFence_01_Pole", *T(x, y0), m.a), kind("PoleFence_01_Pole"), g_))
        C = T((x0 + x1) / 2, (y0 + y1) / 2); m.T = lambda x, z, C=C, R=R: C + R @ np.array([x, z]); m.g = 1; m.w, m.h = L / 2, h_ / 2; return m.w, m.h, k0 + hp / 2 - (x0 + x1) / 2


def D():
    from . import decor
    return decor


VALLAS = {"palos": [("PoleFence_01_3m", 3.)], "listones": [("WoodenFence_03_8m", 8.), ("WoodenFence_03_4m", 4.), ("WoodenFence_03_2m", 2.)], "estacas": [("WoodenFence_04_8m", 8.), ("WoodenFence_04_4m", 4.), ("WoodenFence_04_2m", 2.)], "estacas viejas": [("WoodenFenceOld_01_8m", 8.), ("WoodenFenceOld_01_4m", 4.), ("WoodenFenceOld_01_2m", 2.)], "tela": [("NetFence_05_short_6m_V1", 6.), ("NetFence_05_short_3m", 3.), ("NetFence_05_short_1m", 1.)], "tela verde": [("NetFence_05_short_6m_V1_green", 6.), ("NetFence_05_short_3m_green", 3.)]}
PORTILLO = {"listones": "DoorSet_WoodenFence_03_Gate", "estacas": "WoodenFence_04_Gate_Small", "estacas viejas": "WoodenFenceOld_01_gate", "tela": "DoorSet_NetFence_05_gate_short_narrow_EXT_B", "tela verde": "DoorSet_NetFence_05_gate_short_narrow_EXT_GREEN"}
FLORES = [("begonia", ("FlowerpotFlowers_01_begonia_red", "FlowerpotFlowers_01_begonia_white", "FlowerpotFlowers_01_begonia_pink")), ("tagetes", ("FlowerpotFlowers_01_tagetes_orange", "FlowerpotFlowers_01_tagetes_yellow"))]
PLANTEL = {"col": ("CabbageCrop_01", .55, (.85, 1.2)), "tomate": ("TomatoCrop_01", .5, (.8, 1.1)), "pimiento": ("CapsicumCrop_01", .46, (.8, 1.1))}
SILVESTRE = [n for n in ("c_achillea_millefolium_01", "p_echium_vulgare_0s", "c_arrhenatherum_elatius_01", "p_verbascum_thapsus_0s", "p_artemisia_vulgaris_0s") if has(n)]


def hortaliza(m):
    """Qué se cría aquí y ahora."""
    e = m.est["nombre"]; w = {"primavera": {"col": 2.4, "tomate": 1.2, "pimiento": .6, "flor": 1., "": .4}, "otoño": {"col": 3., "tomate": .7, "pimiento": .7, "flor": .9, "": 1.1}}.get(e, {"col": 1.6, "tomate": 1.8, "pimiento": 1.4, "flor": .8, "": .15})
    if m.est["frío"]: w = {"col": 3., "flor": .6, "": .8}
    k = list(w); p = np.array([w[x] for x in k]); return str(m.r.choice(k, p=p / p.sum()))


def ramillete(m): f = FLORES[int(m.r.integers(2))][1]; return [str(x) for x in m.r.choice(f, 1 if m.r.random() < .5 else 2, False)]


def cama(m, x, z, y=0., esp=None, chica=False):
    """Un bancal de tablones, plantado."""
    r = m.r; nm = "VegetableBed_01_small" if chica else "VegetableBed_01_big"; y = y + r.normal(0, .8); L, A = (1.02, .82) if chica else (2.25, .82)
    if m.put(nm, x, z, y) is None: return 0
    if m.nieve: return 1
    R = rot(y); esp = esp or [hortaliza(m) for _ in range(1 if r.random() < .6 else 2)]; F = ramillete(m); k = len(esp); cut = np.linspace(-L, L, k + 1)
    for e, a, b in zip(esp, cut[:-1], cut[1:]):
        if e == "": continue
        n, d, sc = PLANTEL.get(e, (None, .4, (.9, 1.15))); filas = np.linspace(-A, A, 3 if e in ("flor", "pimiento") or r.random() < .75 else 2) * (.72 if e != "flor" else .86)
        for i, v in enumerate(filas):
            for t in np.arange(a + d * (.35 + .25 * (i % 2)), b - .12, d):
                if r.random() < .06: continue
                q = R @ np.array([t + r.normal(0, .04), v + .1 + r.normal(0, .04)]); m.hunde(n or F[i % len(F)], x + q[0], z + q[1], .2 if n else .07, r.uniform(*sc))
    return 1


def riego(m, x, z):
    """El agua a mano: en cada casa, en lo que haya. Un bidón, la bañera vieja, el pilón del ganado o unas lecheras."""
    r = m.r; L = [["BarrelMetal_01_blue_open", "BarrelMetal_01_rust", "BarrelMetal_01_blue"], ["Bathtub_01", "Bathtub_02"], ["Trough_01"], ["MilkCan_01"]]; F = ("BarrelMetal", "Bathtub", "Trough", "MilkCan"); p = np.array([.45, .25, .14, .16]) * [m.cabe(f) + .02 for f in F]
    for j in r.choice(4, 4, False, p=p / p.sum()):
        if m.uno(L[j], x, z, r.uniform(0, 360) if j != 2 else 90. * r.integers(2)) is not None: break
    if r.random() < .6: m.put("WateringCan_01", x + r.uniform(.6, .8), z + r.uniform(-.3, .4), r.uniform(0, 360))
    if r.random() < .25 and m.cabe("Bucket"): m.uno(["Bucket_02"], x - r.uniform(.55, .7), z + r.uniform(-.2, .4), r.uniform(0, 360))


def bancales(m):
    """Bancales de tablones: en calle, en espina, en U alrededor del agua o de tamaños mezclados."""
    r, w, h = m.r, m.w, m.h; t = str(r.choice(["calle", "calle", "atravesados", "U", "damero"])); n = 0
    if t == "U" and w > 4.2 and h > 3.8:
        for z in np.arange(-h + 1.6, h - 2.8, 2.9): n += cama(m, -w + 1.3, z + .9, 90., chica=False) if h > 4.6 else cama(m, -w + 1.3, z + .6, 90., chica=True); n += cama(m, w - 1.3, z + (.9 if h > 4.6 else .6), 90., chica=h <= 4.6)
        n += cama(m, 0, h - 1.3, 0., chica=w < 5.4); riego(m, 0, -h * .15); m.uno(["Scarecrow_01", "Birdhouse_01", "Stool_01"], r.uniform(-.8, .8), h * .3, 180.)
    elif t == "damero":
        for i, z in enumerate(np.arange(-h + 1.4, h - 1.1, 3.)):
            for x in np.arange(-w + 1.4 + 1.6 * (i % 2), w - 1.2, 3.2): n += cama(m, x, z, 0., chica=True)
    else:
        a, b, y = (5.5, 3.05, 0.) if t == "calle" else (2.95, 5.6, 90.); X = np.arange(0, 2 * w - a + .6, a); Z = np.arange(0, 2 * h - b + .6, b)
        for z in Z:
            for x in X:
                if r.random() < .07 and n: continue
                n += cama(m, x - X[-1] / 2, z - Z[-1] / 2 + .2, y, chica=False)
        riego(m, X[-1] / 2 + a / 2 + .1 if X[-1] / 2 + a / 2 + .5 < w else -w + .4, -h + .5)
    if r.random() < .35: m.comp("mesa de trabajo del huerto", r.uniform(-.4, .4) * w, -h + .5, 180.)
    return n


def surcos(m, x0=None, x1=None, z0=None, z1=None, bordes=True):
    """Tierra labrada en caballones; cada dos o tres cambia lo que se cría."""
    r = m.r; x0, x1, z0, z1 = (-m.w + .2, m.w - .2, -m.h + .5, m.h - .2) if x0 is None else (x0, x1, z0, z1); m.tierra(x0 - .3, x1 + .3, z0 - .3, z1 + .3)
    if m.nieve: return 1
    lon = x1 - x0 > z1 - z0 if r.random() < .75 else x1 - x0 <= z1 - z0; U, V = (x1 - x0, z1 - z0) if lon else (z1 - z0, x1 - x0); at = (lambda u, v: (x0 + u, z0 + v)) if lon else (lambda u, v: (x0 + v, z0 + u)); v = r.uniform(.4, .6); e = hortaliza(m); q = int(r.integers(2, 4)); F = ramillete(m); n = 0
    while v < V - .3:
        if q <= 0: e = hortaliza(m); q = int(r.integers(1, 4))
        nm, d, sc = PLANTEL.get(e, (None, .42, (.9, 1.15)))
        if e:
            for t in np.arange(r.uniform(.3, .6), U - .3, d * 1.18):
                if r.random() < .06: continue
                x, z = at(t + r.normal(0, .05), v + r.normal(0, .06)); n += bool(m.planta(nm, x, z, r.uniform(*sc)) is not None if nm else m.hunde(F[q % len(F)], x, z, -.12, r.uniform(*sc)))
        if e == "tomate" and r.random() < .6: [m.put("PoleFence_01_Pole", *at(t, v + .02), 0., .8) for t in np.arange(.2, U, 3.)]
        v += r.uniform(.74, .92) if e != "flor" else .52; q -= 1
    if bordes:
        if r.random() < .5: riego(m, x1 - .3, -m.h + .1)
        if r.random() < .3: m.put("Scarecrow_01", r.uniform(-.5, .5) * m.w, r.uniform(-.3, .5) * m.h, 180. + r.uniform(-30, 30), tilt=False)
        if r.random() < .4: m.alguna(["mesa de trabajo del huerto", "aperos", "compost"], r.uniform(-.5, .5) * m.w, -m.h + .1, 180.)
    return 1


def cuarteles(m):
    """Huerto de cuatro cuadros con dos sendas en cruz orladas de flor y algo en el centro."""
    r, w, h = m.r, m.w, m.h; e = r.uniform(.75, 1.); cx, cz = r.uniform(-.12, .12) * w, r.uniform(-.12, .12) * h
    for x0, x1 in ((-w + .2, cx - e), (cx + e, w - .2)):
        for z0, z1 in ((-h + .3, cz - e), (cz + e, h - .2)):
            if min(x1 - x0, z1 - z0) > 1.8: surcos(m, x0, x1, z0, z1, False)
    if m.nieve: return 1
    C = ["Well_01", "Well_02_blue", "Well_02_green", "BarrelMetal_01_blue_open", "Birdhouse_01", "FlowerpotStreet_01_octa_begonia_red", "Scarecrow_01", "FlowerpotStreet_01_octa_Tagetes_yellow"]; m.uno(C if min(w, h) > 5 else C[3:], cx, cz, r.uniform(0, 360), tilt=False)
    F = ramillete(m); s = r.uniform(.42, .6)
    for i in (-1, 1):
        for a, b in ((-h + .5, cz - 1.5), (cz + 1.5, h - .5)): [m.hunde(F[k % len(F)], cx + i * (e - .08), z, -.12, r.uniform(.95, 1.2)) for k, z in enumerate(np.arange(a, b, s))]
        if r.random() < .5:
            for a, b in ((-w + .5, cx - 1.5), (cx + 1.5, w - .5)): [m.hunde(F[k % len(F)], x, cz + i * (e - .08), -.12, r.uniform(.95, 1.2)) for k, x in enumerate(np.arange(a, b, s))]
    if r.random() < .5: m.uno(["BenchWooden_01", "BenchWooden_03"], cx, h - .4, 180.)
    return 1


def caballones(m):
    """Patatas y calabazas en llano, que son las que más tierra piden."""
    r, w, h = m.r, m.w, m.h; m.tierra(-w, w, -h + .3, h); p = r.random() < {"otoño": .25, "primavera": .95}.get(m.est["nombre"], .65) or m.est["frío"]
    if m.nieve: return 1
    if p:
        for z in np.arange(-h + .9, h - .4, 1.1):
            x = -w + 1.4
            while x < w - 1.1:
                if r.random() > .06: m.planta("PotatoCrop_01_Shortline", x, z, r.uniform(.92, 1.04), r.choice([0., 180.]))
                x += 2.38
        m.put("SackUniversal_01_Pile", w - .6, -h + .1, 0.) if r.random() < .5 else None
    else:
        for z in np.arange(-h + 1.5, h - .9, 2.7): [m.planta("PumpkinCrop_01", x + r.normal(0, .2), z + r.normal(0, .2), r.uniform(.82, 1.05)) for x in np.arange(-w + 1.5, w - .9, 2.8) if r.random() > .08]
        m.comp("carro de heno" if r.random() < .5 else "aperos", r.uniform(-.5, .5) * w, -h + .2, 180.) if r.random() < .5 else None
    return 1


def invernadero(m):
    """El invernadero, sus cajoneras y el banco donde se repica."""
    r, w, h = m.r, m.w, m.h; g = 0
    if m.put("Greenhouse_01", -w + 2.2 if w > 3.2 else 0, h - 2.4, 0. if r.random() < .5 else 180., tilt=False) is None: return 0
    for i, z in enumerate(np.arange(h - 1., -h + .8, -1.75)): g += w > 3.2 and m.uno(["Hotbed_01_Open", "Hotbed_01_Closed", "Hotbed_01_Half_Open"], w - 1.3, z, r.normal(0, 2)) is not None
    xg, zg = (-w + 2.2 if w > 3.2 else 0), h - 2.4; b = box("Greenhouse_01"); X, Z = (b[3] - b[0]) / 2 - .55, (b[5] - b[2]) / 2 - .5; largo = X > Z; U, V = (X, Z) if largo else (Z, X)
    if not m.nieve and not m.est["frío"]:
        for v in (-V, -V + .45, V - .45, V):                   # dos eras, una a cada lado del pasillo
            e = str(r.choice(["tomate", "tomate", "pimiento", "col"])); nm, d, sc = PLANTEL[e]
            for t in np.arange(-U, U + .01, d * 1.05): r.random() > .07 and m.hunde(nm, xg + (t if largo else v), zg + (v if largo else t), .02, r.uniform(*sc))
    m.comp("mesa de trabajo del huerto", -w * .3, -h + .5, 180.); riego(m, w - .5, -h + .4); return 1


def vergel(m):
    """Frutales a marco sobre hierba segada, con su escalera y sus cajas cuando toca coger."""
    r, w, h = m.r, m.w, m.h; g = r.uniform(4.4, 5.4); sp = [n for n in ("t_malus_domestica_2s", "t_prunus_domestica_2s") if has(n)]; sp = [str(r.choice(sp))] if r.random() < .6 else sp; n = 0; tres = r.random() < .5
    for i, z in enumerate(np.arange(-h + 1.8, h - 1.2, g * (.87 if tres else 1.))):
        for x in np.arange(-w + 1.8 + (g / 2 if tres and i % 2 else 0), w - 1.2, g):
            if r.random() > .07: n += m.S.spot("Árboles", str(r.choice(sp)), *m.p(x + r.normal(0, .25), z + r.normal(0, .25)), r.uniform(0, 360), r.uniform(.62, .98), P=m.P, cam=False) is not None
    m.comp({"otoño": "cosecha de manzana", "invierno": "ramas de poda", "primavera": "ramas de poda"}.get(m.est["nombre"], "cosecha de manzana" if r.random() < .5 else "mesa y bancos"), r.uniform(-.4, .4) * w, -h + g * .5 + 1.4, r.uniform(0, 360))
    if r.random() < .3: m.comp("colmenas", 0, h - .8, 180.)
    for _ in range(int(w * h / 5)): m.nieve or m.S.spot("Plantas", str(r.choice(SILVESTRE[:3])), *m.p(r.uniform(-w, w), r.uniform(-h, h)), r.uniform(0, 360), r.uniform(.5, .85), P=m.P, road=None)
    return n


def estancia(m):
    """Donde se come en verano: suelo firme, mesa, algo que dé sombra y macetas marcando el borde."""
    r, w, h = m.r, m.w, m.h; f = str(r.choice(["Cobblestone_01_Wave", "Concrete_01", "Pebbles_02", "Dirt_01"], p=[.36, .2, .24, .2])); m.firme(-w, w, -h, h, f)
    if m.nieve: return m.alguna(["mesa y bancos", "corro de troncos"], 0, 0, r.choice([0., 90.])) or 1
    k = m.alguna(["mesa de jardín", "mesa y bancos", "mesa larga", "mesa vieja", "mesa de jardín"], r.uniform(-.2, .2) * w, r.uniform(-.1, .25) * h, r.choice([0., 90.]) + r.uniform(-12, 12)); m.alguna(["parrilla", "hamacas", "rincón de lectura", "tumbonas"], r.choice([-1, 1]) * (w - 1.1), -h * .35, r.uniform(-20, 20)) if w > 3 else None
    B = ["FlowerpotPelargonia_01_red", "FlowerpotPelargonia_01_pink", "FlowerpotPelargonia_01_white"]; b = str(r.choice(B)); F = ramillete(m)
    for x in np.arange(-w + .8, w - .4, r.uniform(1.6, 2.2)): m.put(b if r.random() < .7 else F[0], x, h - .25, 180.)
    [m.put(F[-1], i * (w - .2), z, 0.) for i in (-1, 1) for z in np.arange(-h + .5, h - .8, r.uniform(1.1, 1.7)) if r.random() < .6]
    return 1 if k else 0


def corral(m):
    """Un cercado de verdad, con su paso, tierra escarbada, el gallinero al fondo y el comedero en medio."""
    r = m.r; v = [k for k in ("tela", "estacas viejas", "listones", "tela verde", "estacas", "palos")]; q = m.cercado(str(r.choice(v, p=[.3, .2, .16, .12, .12, .1])))
    if q is None: return 0
    x, z, g = q; m.tierra(-x + .3, x - .3, -z + .3, z - .3, "Dirt_01"); k = m.uno(["Henhouse_01"], -.35 * x, z - 1.2, 180., tilt=False) if r.random() < .6 or x < 2.8 else m.uno(["Hutch_02", "Hutch_01"], 0, z - 1., 180.); m.uno(["Hutch_01"], x - 1., 0, -90.) if z > 3 and x > 3 and r.random() < .5 else None
    m.uno(["Trough_01", "FeedRack_01"], r.uniform(-.3, .3) * x, -.05 * z, 90. * r.integers(2)); m.uno(["HayBale_01_square_small"], x - .9, z - 1., r.uniform(0, 90)); m.uno(["Bucket_01", "Bucket_02", "MilkCan_01"], g * .5 + .7, -z + 1.2, 0.)
    for _ in range(3): m.S.spot("Plantas", "p_urtica_dioica_0s", *m.p(r.choice([-1, 1]) * (x - .35), r.uniform(-z, z)), r.uniform(0, 360), r.uniform(.6, .9), P=m.P, road=None)
    return 1


def pesebre(m):
    """Cercado de ganado: palos, comederos y heno apartado."""
    r = m.r; q = m.cercado(str(r.choice(["palos", "listones", "palos"])), 1.6)
    if q is None: return 0
    x, z, g = q; m.tierra(-x + .5, x - .5, -z + .5, z - .5, "Dirt_01"); m.put("FeedRack_01", -.3 * x, .2 * z, 90. * r.integers(2)); m.put("Trough_01", x - .9, -.1 * z, 0.); m.comp("pila de heno", .25 * x, z - 2.2, r.uniform(0, 360)) if min(x, z) > 3.6 else m.put("HayPile_01", 0, z - 1.6, 90., .7); m.comp("bebedero", 0, -z + 1.6, 0.) if z > 4 else None; return 1


def tendedero(m):
    r, w, h = m.r, m.w, m.h; k = 0
    for z in np.arange(-h + 1.3, h - .6, 2.1): k += bool(m.alguna(["colada al viento", "tender la ropa", "tendedero"], 0, z, 0.))
    m.alguna(["silla al sol", "botas y cubos"], r.uniform(-.4, .4) * w, h - .4, 180.) if r.random() < .5 else None; return k


def lena(m):
    """El patio de la leña: la pila contra el fondo, el tajo delante y el suelo lleno de astillas."""
    r, w, h = m.r, m.w, m.h; X = np.arange(-w + .75, w - .5, 1.34); P = [n for n in ("WoodPile_02_A", "WoodPile_02_B") if has(n)]; k = 0; m.tierra(-w, w, -h, h, "Dirt_01")
    for f in range(1 + int(r.random() < .3 and h > 3)): k += sum(m.put(str(r.choice(P)), x, h - .75 - 1.5 * f, 180. + r.normal(0, 1.5)) is not None for x in X[: int(len(X) * r.uniform(.55, 1.01)) or 1])
    m.alguna(["caballete de sierra", "serrar troncos", "tocón y madera"], r.uniform(-.35, .35) * w, -h * .1, r.uniform(-25, 25)); m.uno(["LogChopping_01"], r.uniform(-.6, .6) * w, -h + .9, 0.)
    suelto = [["WoodKindling_01"], ["WoodLog_01_B", "WoodLog_01_C", "WoodLog_01_D"], ["WoodPile_02_scattered"], ["Crate_Firewood_01", "WoodKindling_Crate_01"]]; p = np.array([m.cabe("WoodKindling") + .02, .7, .5, .45]); qué = r.choice(4, 2, False, p=p / p.sum()); m.cabe("WoodKindling", True) if 0 in qué else None          # en un patio hay astillas; en otro, rollos por partir; en otro, el montón volcado
    for i in range(int(r.integers(3, 7))): m.S.spot("Detalle", "c_branches_debris_sparse_01" if i % 3 == 2 else str(r.choice([n for n in suelto[qué[i % 2]] if has(n)] or ["WoodLog_01_A"])), *m.p(r.normal(0, .4) * w, r.uniform(-.7, .4) * h), r.uniform(0, 360), P=m.P, cam=False)
    return k


def aserradero(m): m.tierra(-m.w, m.w, -m.h, m.h, "Dirt_01"); k = m.comp("troncos", 0, m.h - 1.9, 180.); m.alguna(["serrar troncos", "caballete de sierra"], -m.w * .3, -m.h * .25, m.r.uniform(-20, 20)); m.comp("tablones", m.w * .45, -m.h * .4, 90.); return k or 1


def taller(m):
    r, w, h = m.r, m.w, m.h; m.firme(-w, w, -h, h, str(r.choice(["Concrete_01", "Dirt_01"], p=[.6, .4]))); m.comp("coche averiado", -w * .15, 0, r.choice([0., 180.]) + r.uniform(-10, 10)) if w > 2.9 and h > 3.2 else m.comp("motor en el suelo", 0, 0, 0.)
    m.alguna(["banco de carpintero", "motor en el suelo", "rueda de repuestos"], w - 1.3, h * .5, 90.); m.alguna(["ruedas", "bidones"], -w + 1., h - .6, 180.); return 1


def desguace(m): m.tierra(-m.w, m.w, -m.h, m.h, "Dirt_01"); k = m.alguna(["furgoneta varada", "todoterreno desguazado", "coche averiado"], 0, 0, m.r.uniform(0, 360)); m.alguna(["ruedas", "piezas", "bidones"], m.w - 1., m.h * .4, 90.); return 1 if k else 0


def obra(m): r = m.r; m.tierra(-m.w, m.w, -m.h, m.h, "Dirt_01"); k = m.alguna(["hormigonera", "montón de arena"], -m.w * .25, 0, r.uniform(0, 360)); m.comp("bloques y tejas", m.w * .4, m.h - 1., 180.); m.alguna(["banco de carpintero", "tablones", "palés"], m.w * .4, -m.h * .4, 0.); return 1 if k else 0


def juegos(m):
    r, w, h = m.r, m.w, m.h; m.tierra(-w * .6, w * .6, -h * .5, h * .6, "Pebbles_02") if r.random() < .5 else None; k = m.uno(["PlaygroundSwing_01", "PlaygroundSlide_01", "PlaygroundSphere_01", "PlaygroundClimber_01", "PlaygroundSlide_USSR_01", "PlaygroundSphere_USSR_01"], 0, .15 * h, 90. * r.integers(4), tilt=False)
    m.uno(["BenchWooden_02_Painted", "BenchWooden_01", "BenchStreet_02"], r.uniform(-.4, .4) * w, -h + .5, 0.); m.put("old_bike", w - .8, -h * .3, r.uniform(0, 360)); m.uno(["Bucket_02", "Stool_02", "BasketWicker_01", "SodaBottle_01"], -w * .5, -h * .4, 0.) if r.random() < .5 else None; return k is not None


def colmenar(m):
    r, w, h = m.r, m.w, m.h; C = [n for n in ("Beehive_01_blue", "Beehive_01_yellow", "Beehive_01_green", "Beehive_01_red", "Beehive_01_small_blue", "Beehive_01_small_red", "Beehive_01_small_green") if has(n)]; k = 0; curva = r.uniform(-.09, .09)
    for f, z in enumerate((h - .8, h - 2.6) if h > 2.4 and r.random() < .5 else (h - .8,)):
        for x in np.arange(-w + .8 + .5 * f, w - .5, r.uniform(1.15, 1.5)): k += m.put(str(r.choice(C)), x, z + curva * x * x / max(w, 1) - .1, 180. + r.normal(0, 5)) is not None
    for _ in range(int(w * h * 1.1)): m.nieve or m.S.spot("Plantas", str(r.choice(SILVESTRE)), *m.p(r.uniform(-w, w), r.uniform(-h, h * .5)), r.uniform(0, 360), r.uniform(.7, 1.), P=m.P, road=None)
    m.uno(["BoxWooden_01", "Crate_Bottles_01", "Stool_01"], -w + .7, -h + .6, 0.); return k


def redes(m):
    k = m.comp("redes al sol", -m.w * .2, m.h * .1, m.r.uniform(0, 360)); m.comp("salazón", m.w * .4, -m.h + .8, 180.); m.comp("secadero", 0, m.h - .9, 180.) if m.w > 4 else None; return k


def varadero(m): return m.alguna(["barca en dique", "barca vieja"], 0, 0, m.r.uniform(-15, 15))


def fuego(m):
    """El corro del fuego: asientos dispares alrededor, un hueco por donde se entra y la leña a mano."""
    r = m.r; m.disco(0, 0, min(m.w, 2.9), str(r.choice(["Dirt_01", "Dirt_01", "Pebbles_02"])), min(m.h, 2.9), .1)
    if m.put("Fireplace_01", 0, 0, r.uniform(0, 360)) is None: return 0
    a0 = r.uniform(0, 2 * np.pi); n = int(r.integers(5, 8)); casa = [["BenchWooden_03", "BenchWooden_01"], ["LogChopping_01"], ["LogChopping_01", "Stool_01"], ["ChairOld_01", "ChairOld_02", "Stool_02"], ["BenchWooden_03", "LogChopping_01"], ["ChairRecreation_01_white", "ChairOld_02"]]; o = r.permutation(len(casa))
    for i in range(n):                                         # quedan de cara al fuego, unos más arrimados que otros
        a = a0 + (i + .5) / n * 5.3 + r.normal(0, .06); R_ = r.uniform(1.65, 2.05); m.uno(casa[o[i % len(o)]], R_ * np.sin(a), R_ * np.cos(a), float(np.degrees(a)) + 180. + r.normal(0, 9))
    a = a0 + 5.8; [m.put("WoodKindling_01", 1.25 * np.sin(a + d), 1.25 * np.cos(a + d), r.uniform(0, 360)) for d in (-.25, .35)]; r.random() < .5 and m.put("BeerBottle_01_group", 1.3 * np.sin(a0 + 1.), 1.3 * np.cos(a0 + 1.), 0.); m.uno(["WoodPile_02_end_A", "Crate_Firewood_01", "WoodKindling_Crate_01"], m.w - .8, m.h - .7, 180.); return 1


def macizo(m):
    """Un macizo de flor: mata en medio, corros de color alrededor y cerco de piedra menuda."""
    r = m.r; a, b = m.w * r.uniform(.72, .95), m.h * r.uniform(.72, .95); F = ramillete(m) + ramillete(m); c = [n for n in ("b_rosa_canina_0s", "b_juniperus_communis_2w", "b_rosa_canina_0s", "b_betula_nana_1") if has(n) and trad(n, 1) == n]; dentro = lambda t, k: (a * k * np.cos(t), b * k * np.sin(t))
    if m.nieve: return 0
    m.disco(0, 0, a * 1.04, SIEMBRA, b * 1.04, .06)
    if c: m.S.spot("Arbustos", str(r.choice(c)), *m.p(0, 0), r.uniform(0, 360), r.uniform(.5, .75), P=m.P)
    elif has("Birdhouse_01"): m.put("Birdhouse_01", 0, 0, 0.)
    for i, k in enumerate((.92, .68)):
        n = max(int(2 * np.pi * (a + b) / 2 * k / .42), 6); [m.hunde(F[i % len(F)], *dentro(t, k * r.uniform(.94, 1.06)), -.12, r.uniform(.95, 1.25)) for t in np.linspace(0, 2 * np.pi, n + 1)[:-1] if r.random() > .05]
    if r.random() < .55: [m.S.spot("Rocas", str(r.choice(["GraniteStone_01", "GraniteStone_02", "GraniteStone_03"])), *m.p(*dentro(t, 1.12)), r.uniform(0, 360), r.uniform(.10, .15), P=m.P, cam=False) for t in np.linspace(0, 2 * np.pi, int((a + b) * 3.6) + 1)[:-1]]
    if r.random() < .4: m.uno(["BenchWooden_02_Painted", "BenchWooden_01", "BenchWooden_03"], 0, -m.h + .3, 180.)
    return 1


def pozo(m):
    r = m.r; m.disco(0, 0, min(m.w, m.h) * .8, str(r.choice(["Cobblestone_01_Wave", "Pebbles_02", "Dirt_01"])), None, .08); k = m.uno(["Well_01", "Well_02_blue", "Well_02_red", "Well_02_green"], 0, 0, 90. * r.integers(4), tilt=False); F = ramillete(m)
    m.uno(["Bucket_01", "Bucket_02", "WateringCan_01", "MilkCan_01", "PotOld_01"], 1.3, .3, 0.); m.uno(["Trough_01", "BenchWooden_01", "BenchWooden_03"], -m.w + .6, 0, 90.); [m.hunde(F[i % len(F)], 1.55 * np.cos(t), 1.55 * np.sin(t), -.1, 1.1) for i, t in enumerate(np.arange(.6, 5.6, .32)) if abs(t - 1.57) > .5 and r.random() < .8]; return k is not None


def sombra(m):
    """El árbol de la casa y donde sentarse debajo."""
    r = m.r; sp = [n for n in ("t_tilia_cordata_3s", "t_carpinus_betulus_2s", "t_sorbus_aucuparia_2s", "t_betula_pendula_3s", "t_prunus_domestica_2s") if has(n) and trad(n, 1)]
    if not sp or m.S.spot("Árboles", str(r.choice(sp)), *m.p(0, .2 * m.h), r.uniform(0, 360), r.uniform(.72, 1.), P=m.P, cam=False) is None: return 0
    m.disco(0, 0, 1.7, "Dirt_01", None, .15); m.alguna(["rincón de lectura", "mesa y bancos", "silla al sol"], r.uniform(-.4, .4), -m.h * .55, 180. + r.uniform(-25, 25)); m.uno(["BenchWooden_01", "BenchWooden_02_Worn", "BenchStreet_02"], 1.5, .3 * m.h, -90.); return 1


def compostera(m): return m.alguna({"otoño": ["montón de hojas", "compost", "ramas de poda"], "invierno": ["ramas de poda", "pila de heno"]}.get(m.est["nombre"], ["compost", "ramas de poda", "compost"]), 0, 0, m.r.uniform(-20, 20))


def trastos(m): m.tierra(-m.w, m.w, -m.h, m.h, "Dirt_01"); k = m.alguna(["electrodomésticos viejos", "sofá de la calle", "trastero"], -m.w * .3, 0, m.r.uniform(-30, 30)); m.alguna(["sofá de la calle", "colchón y tablas", "pila de ladrillos"], m.w * .45, m.h * .2, m.r.uniform(0, 360)); return 1 if k else 0


def erial(m):
    """Lo que un día fue huerto: los bancales siguen ahí y las hierbas mandan."""
    r, w, h = m.r, m.w, m.h; [cama(m, x, r.uniform(-.2, .2), 90., [""]) for x in np.arange(-w + 1.4, w - 1., 3.2)] if r.random() < .6 else m.tierra(-w, w, -h, h); H = [n for n in ("c_arrhenatherum_elatius_01", "p_artemisia_vulgaris_0s", "p_carduus_acanthoides_0s", "p_urtica_dioica_0s", "p_arctium_lappa_0s", "b_rubus_idaeus_0s", "B_Calamagrostis_epigejos_1") if has(n)]; H = [str(x) for x in r.choice(H, 3, False)]
    for _ in range(int(w * h * 2.2)): m.S.spot("Plantas", str(r.choice(H)), *m.p(r.uniform(-w, w), r.uniform(-h, h)), r.uniform(0, 360), r.uniform(.7, 1.15), P=m.P, road=None)
    return 1


def estercolero(m): return m.alguna(["compost", "pila de heno", "bebedero"], 0, 0, 0.)


def cocina(m): m.firme(-m.w, m.w, -m.h, m.h, "Dirt_01"); k = m.alguna(["cocina al aire", "horno de pan"], 0, m.h - 1.4, 180.); m.alguna(["esteras", "secadero de grano", "mesa vieja"], 0, -m.h * .3, 0.); return 1 if k else 0


# rincón: (con qué se traza, ancho, hondo, (junto a la casa, a la linde, al fondo))
RINCON = {"bancales": (bancales, (6.2, 13.5), (5.6, 11.6), (.2, .7, .6)), "surcos": (surcos, (4.6, 13.), (4.2, 10.), (.1, .9, .6)), "cuarteles": (cuarteles, (8.4, 14.), (8.4, 13.), (.3, .6, .4)), "caballones": (caballones, (5.4, 12.), (4.6, 10.), (0., .9, .8)), "invernadero": (invernadero, (6.8, 8.6), (6.2, 8.), (.2, .9, .4)), "vergel": (vergel, (7.4, 17.), (7., 15.), (-.2, .5, .9)),
          "estancia": (estancia, (4.2, 7.6), (3.8, 6.6), (1.6, 0., -.1)), "corral": (corral, (5.2, 11.), (4.4, 8.4), (.1, 1.2, .5)), "pesebre": (pesebre, (7.6, 14.), (6.4, 11.), (-.1, 1.2, .7)), "tendedero": (tendedero, (6.2, 8.4), (3.2, 6.4), (.7, .2, .2)), "leña": (lena, (4.4, 8.6), (3.8, 6.4), (.5, 1., .3)), "aserradero": (aserradero, (8.2, 11.), (6.4, 8.), (0., 1., .5)), "taller": (taller, (5.8, 8.6), (5.6, 8.), (.9, .4, -.2)),
          "desguace": (desguace, (5.4, 8.6), (5.6, 8.4), (-.1, 1., .4)), "obra": (obra, (6.4, 9.6), (5.8, 8.6), (.7, .4, -.2)), "juegos": (juegos, (4.8, 8.), (4.6, 7.4), (.6, .2, .1)), "colmenar": (colmenar, (5., 11.), (2.8, 5.), (-.4, 1.4, .9)), "redes": (redes, (6., 10.), (5.2, 8.), (.4, .7, .2)), "varadero": (varadero, (4.8, 6.4), (7., 8.6), (.1, .8, 0.)), "fuego": (fuego, (4.4, 6.4), (4.2, 6.), (.2, .3, .5)), "macizo": (macizo, (2.2, 4.8), (2., 3.8), (.9, .1, -.6)), "pozo": (pozo, (4.2, 5.6), (4., 5.2), (.6, .1, .1)),
          "sombra": (sombra, (4.6, 6.2), (4.4, 6.), (.2, .3, .3)), "compostera": (compostera, (3.4, 5.), (3., 4.4), (-.4, 1.3, .8)), "trastos": (trastos, (5.4, 8.6), (3.8, 6.4), (.2, 1., .3)), "erial": (erial, (5., 13.), (4.4, 11.), (0., .8, .5)), "estercolero": (estercolero, (4., 6.), (3.8, 5.), (-.5, 1.3, .8)), "cocina": (cocina, (4.8, 7.4), (4.4, 6.6), (1.4, .2, 0.))}
GENTE = {"hortelano": {"bancales": 3., "surcos": 3., "cuarteles": 2.6, "caballones": 2., "invernadero": 1.5, "vergel": 1.6, "compostera": 1.2, "estancia": .8, "leña": .6, "corral": .7, "pozo": .9, "colmenar": .3, "tendedero": .6, "macizo": .6, "sombra": .5}, "mecánico": {"taller": 4., "desguace": 2.2, "leña": .7, "estancia": .9, "surcos": .7, "tendedero": .7, "juegos": .5, "fuego": .6, "bancales": .5, "sombra": .5},
         "leñador": {"leña": 4., "aserradero": 2.6, "fuego": 1., "estancia": .9, "surcos": .8, "caballones": .6, "corral": .7, "sombra": .7, "tendedero": .5, "vergel": .4}, "jubilados": {"estancia": 2.5, "macizo": 2.4, "bancales": 2., "cuarteles": 1.6, "surcos": 1.2, "vergel": 1.4, "pozo": 1., "sombra": 1.4, "tendedero": .9, "leña": .6, "invernadero": .8}, "familia": {"estancia": 2.6, "juegos": 2.6, "tendedero": 1.8, "fuego": 1.2, "bancales": 1.2, "surcos": .8, "vergel": .9, "sombra": 1., "leña": .8, "macizo": .9, "caballones": .4, "corral": .4, "invernadero": .3},
         "de obras": {"obra": 4., "leña": .7, "estancia": .5, "tendedero": .6, "surcos": .5, "taller": .7, "fuego": .4}, "descuidada": {"trastos": 3.2, "erial": 2.6, "desguace": 1.4, "leña": .6, "fuego": .5, "vergel": .5, "sombra": .4}, "criador": {"corral": 3.5, "pesebre": 2.6, "estercolero": 1.1, "caballones": 1.1, "surcos": .9, "leña": .9, "vergel": .8, "tendedero": .5, "estancia": .5}, "apicultor": {"colmenar": 4., "vergel": 1.8, "bancales": 1.2, "macizo": 1.6, "estancia": 1., "leña": .6, "sombra": .8, "surcos": .7, "cuarteles": .6},
         "pescador": {"redes": 4., "varadero": 2.2, "leña": .8, "estancia": 1., "tendedero": .8, "surcos": .6, "fuego": .6, "bancales": .4, "sombra": .5}, "granja": {"corral": 2.4, "pesebre": 3., "caballones": 2., "surcos": 2., "vergel": 2., "leña": 1.4, "estercolero": 1.4, "bancales": 1., "cuarteles": .8, "tendedero": .6, "pozo": .8, "colmenar": .6, "aserradero": .5}}
EPOCA = {"invierno": {"surcos": .12, "cuarteles": 0., "caballones": 0., "bancales": .55, "invernadero": .6, "macizo": 0., "estancia": .4, "juegos": .7, "leña": 2.4, "fuego": 1.6, "colmenar": .6, "tendedero": .5, "erial": .3, "corral": 1.3}, "otoño": {"leña": 1.5, "vergel": 1.3, "compostera": 2., "fuego": 1.3, "estancia": .8}, "primavera": {"surcos": 1.2, "invernadero": 1.4, "macizo": 1.3, "compostera": 1.3}}
PAIS = {"arido": {"bancales": .1, "cuarteles": .7, "invernadero": 0., "juegos": .15, "macizo": .15, "pozo": 1.8, "corral": 1.6, "pesebre": 1.5, "cocina": 1.6, "estancia": .3, "aserradero": .1, "colmenar": .2, "caballones": .5, "erial": .5}, "montana": {"bancales": .15, "invernadero": 0., "juegos": .2, "macizo": .2, "pozo": 1.3, "corral": 1.6, "pesebre": 1.6, "cocina": 1.2, "estancia": .4, "leña": 1.4}, "tropical": {"bancales": .2, "invernadero": 0., "juegos": .3, "macizo": .4, "corral": 1.4, "cocina": 2., "estancia": .4, "leña": .8, "aserradero": .4},
        "mediterraneo": {"bancales": .5, "surcos": 1.4, "invernadero": .4, "vergel": 1.4, "pozo": 1.5, "sombra": 1.5, "corral": 1.2}, "artico": {"cuarteles": .3, "surcos": .4, "caballones": .8, "macizo": .3, "vergel": 0., "pozo": .6, "leña": 1.8, "redes": 1.2, "colmenar": .1, "invernadero": 0.}, "urbano": {"pesebre": .2, "corral": .5, "caballones": .5}}


def reparte(S, u, oficio=None, tope=None):
    """Traza los rincones de un solar. Devuelve cuáles salieron."""
    W, r = S.W, S.r; of = oficio or u["oficio"]; G = dict(GENTE.get(of, {})); est = W.ent.get("estación") or {"nombre": "", "frío": False}
    if len(u["P"]) < 3 or not G: return []
    if W.ent["clave"] in ("arido", "montana", "tropical", "sabana") and "cocina" not in G: G["cocina"] = .8
    helado = "invierno" if estacion.nevado(W, *u["c"]) else est["nombre"]
    for T in (EPOCA.get(helado, {}), PAIS.get({"sabana": "tropical"}.get(W.ent["clave"], W.ent["clave"]), {})): G = {k: v * T.get(k, 1.) for k, v in G.items()}
    E = np.roll(u["P"], -1, 0) - u["P"]; l = np.linalg.norm(E, axis=1); i = int(np.argmax(l)); y = float(np.degrees(np.arctan2(-E[i][1], E[i][0]))); des = abs((y - u["yaw"] + 45) % 90 - 45); s = Plano(S, u, y if des > 4 and l[i] > 14 and r.random() < .5 else None); a0 = s.m2(); n = int(np.interp(a0, [45, 90, 170, 300, 520, 900, 1600], [1, 1.6, 2.5, 3.6, 4.8, 6.2, 8]) + r.uniform(0, .9)); n = min(n, tope or 99); hechos = []; sitios = []
    for _ in range(3 * n):
        if len(hechos) >= n or not G or s.m2() < 12: break
        k = list(G); p = np.array([G[x] for x in k], float)
        if p.sum() <= 0: break
        k = str(r.choice(k, p=p / p.sum())); f, a, h, g = RINCON[k]; q = s.busca(r, a, h, g)
        if q is None: G.pop(k); continue
        m = Rincon(S, u, q, est); ok = f(m)
        G[k] *= .12
        if not ok: continue
        s.camino(q, .9 if k not in ("taller", "obra", "pesebre", "desguace") else 1.8); s.ocupa(q); hechos.append(k); sitios.append((k, q["c"])); u.setdefault("cajas", []).append(np.array([*q["c"], *rot(q["a"])[:, 0], q["w"], q["h"]])); S.cam.add(u["cajas"][-1], OBJETO)          # lo que venga después respeta el rincón
        for j in ({"bancales", "surcos", "cuarteles", "caballones"} if k in ("bancales", "surcos", "cuarteles", "caballones") else ()): G[j] = G.get(j, 0) * .45          # con un huerto suele bastar
    u["rincones"] = hechos; W.rincones = [*getattr(W, "rincones", []), *((k, *np.round(q, 1)) for k, q in sitios)]; L = W.log.setdefault("rincones", {}); [L.__setitem__(k, L.get(k, 0) + 1) for k in hechos]; return hechos


# ---------------------------------------------------------------- al pie de la casa
def fachada(S, u, by, gusto):
    """Lo que viste una fachada: arriate al pie de la pared, hiedra en el paño ciego, la caja de la luz a su altura."""
    W, r, P = S.W, S.r, u["P"]; est = W.ent.get("estación") or {"nombre": "", "frío": False}; k = Rincon(S, u, {"c": u["c"], "a": u["yaw"], "w": 1., "h": 1.}, est); tec = D(); n = 0
    if not k.nieve and W.ent["clave"] not in ("arido",):
        for w in by.get("F", [])[:1] + [q for q in by.get("S", []) if r.random() < .3]:
            if r.random() > gusto: continue
            t = np.arange(-w[2] + .3, w[2] - .2, .4); e = tec.hondo(w, t); R = rot(w[1]); F = ramillete(k); rosal = r.random() < .45 and has("b_rosa_canina_0s"); a, b = sorted(r.uniform(-w[2], w[2], 2)); a, b = (a, b) if b - a > 3 else (-w[2], w[2])
            for i, (x, z) in enumerate(zip(t, e)):
                if not np.isfinite(z) or not a <= x <= b: continue
                for j, d in enumerate((.32, .66) if gusto > .5 else (.36,)):
                    p = w[0] + R[:, 0] * (x + .2 * j) + w[3] * (d - z); nm = F[(j + i // 5) % len(F)]; f = foot(nm, *p, 0.)
                    if S.pisa(nm, *p, 0.) or len(S.cam.hits(f)) or len(S.sol.hits(foot(nm, *p, 0., 1., .05), None, w.b.get("g"))) or inside(P, p)[0] < .3 or p.min() < 3 or p.max() > W.cfg.size - 3 or bil(S.edge, p[None])[0] < .4: continue
                    if rosal and j == 0 and i % 6 == 3: S.spot("Arbustos", "b_rosa_canina_0s", *p, r.uniform(0, 360), r.uniform(.42, .6), P=P, skip=w.b.get("g")); continue
                    q = estacion.sirve(W, trad(nm, 3), *p)
                    if q: W.add("Cultivos", q, *p, r.uniform(0, 360), r.uniform(.95, 1.25), dy=-.12, tag="sobre", tr=False); n += 1
    H = [x for x in ("p_hedera_helix_corner_01", "p_hedera_helix_corner_03") if has(x) and trad(x, 1) == x]
    if H and W.ent["clave"] not in ("arido", "tropical", "artico", "sabana") and r.random() < .3:          # la hiedra trepa por donde no hay puerta ni ventana que estorbar: esquinas y costados
        w = [q for q in by.get("S", []) + by.get("B", [])]; w = w[int(r.integers(len(w)))] if w else None
        if w is not None:
            R = rot(w[1]); x0 = r.choice([-1, 1]) * (w[2] - r.uniform(.5, 1.)); m = int(r.integers(1, 5))          # una mata sube y las demás se le van arrimando, cada vez más bajas
            for i in range(m):
                x = x0 - np.sign(x0) * i * r.uniform(.6, .95)
                if abs(x) > w[2] - .5: break
                e = tec.hondo(w, [x - .4, x, x + .4])
                if not np.isfinite(e).all() or np.ptp(e) > .12 or S.pisa(H[0], *(w[0] + R[:, 0] * x + w[3] * .06), w[1] + 180.): continue
                W.add("Plantas", str(r.choice(H)), *(w[0] + R[:, 0] * x + w[3] * (.06 - e.mean())), w[1] + 180., r.uniform(.9, 1.15) * .84 ** i, dy=-.05 * i, tag="sobre", tr=False); n += 1
    C = [x for x in ("UtilityBoxExt_01_M", "UtilityBoxExt_01_S", "UtilityBoxExt_01_L", "UtilityBoxExt_02_double") if has(x)]
    if C and by.get("S") and r.random() < .3 and W.ent["clave"] not in ("arido", "tropical", "sabana"):
        w = by["S"][int(r.integers(len(by["S"])))]; x = r.uniform(-.8, .8) * w[2]; e = tec.hondo(w, [x - .3, x, x + .3])
        n_, p_ = str(r.choice(C)), w[0] + rot(w[1])[:, 0] * x + w[3] * (.02 - e.mean())
        if np.isfinite(e).all() and np.ptp(e) < .06 and not S.pisa(n_, *p_, w[1]): W.add("Detalle", n_, *p_, w[1], 1., dy=1.35, tag="sobre", tr=False)
    return n


# lo menudo que completa un patio, según quién, dónde y cuándo
MENUDO = {"": "silla al sol/barril y caño/botas y cubos/leña menuda/cajas/bici/escalera", "hortelano": "tiestos viejos/setas y cestas/herramientas en la pared/mesa de trabajo del huerto/agua de lluvia/sacos y pienso", "jubilados": "tiestos viejos/macetas/banco sencillo/jardinera de piedra/rueda vieja/agua de lluvia/rincón de lectura", "familia": "macetas/banco sencillo/leche y pan/bici/butano/cajas/tiestos viejos", "mecánico": "ruedas/bidones/rueda de repuestos/piezas/taladro/cajas", "leñador": "leña justa/carretilla de leña/herramientas en la pared/escalera/leña menuda", "de obras": "bloques y tejas/tablones/pintura/escalera/palés/cajas", "descuidada": "cacharros/electrodomésticos viejos/bidones/chatarra doméstica/ruedas/cubos", "criador": "lecheras/sacos y pienso/heno al resguardo/leña justa/barril y caño/carretilla de leña", "apicultor": "tiestos viejos/cajas/agua de lluvia/banco sencillo/macetas", "pescador": "red y nasas/cajas/bidones/leña justa/salazón/barril y caño", "granja": "lecheras/sacos y pienso/herramientas en la pared/leña menuda/bidones/heno al resguardo"}


def menudo(W, u):
    """Las escenas pequeñas propias de esta casa, con lo que en este país no se estila fuera."""
    c = tec.COMP if (tec := D()) else {}; L = [q for q in (MENUDO.get(u["oficio"], "") + "/" + MENUDO[""]).split("/") if q in c]; return [(q, "SBAF", 1) for q in L]
