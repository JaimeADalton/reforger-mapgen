"""La obra militar: piezas, muros y recintos en ejes propios, antes de tocar el terreno.

Todo lo militar —bases, puestos, controles, campamentos— se compone sobre una «Obra»: un plano con choques reales donde se puede probar,
medir y descartar. Solo la composición elegida baja luego al mapa (asienta). De las referencias sale lo que aquí es ley:

· un muro es continuo: sus piezas se tocan, dobla sin hueco y acaba contra algo o en un remate;
· nada se posa en medio del patio: todo se arrima a un muro, a una tienda o a los suyos (el 89 % de las cajas tiene otra caja al lado);
· lo que va junto se alinea: medianas de 2° para tiendas y edificios respecto a su muro y de 4° para lo menudo;
· una base usa dos o tres modelos de cada cosa, no el catálogo entero."""
import re

import cv2
import numpy as np
from scipy import ndimage as nd
from skimage.graph import MCP_Geometric

from .core import CELL, bil, catalog, has, smooth01
from .site import bear
from .solid import CERCA, CHOCA, EDIFICIO, LOSA, OBJETO, ROCA, SUELO, TRONCO, box, foot, kind, pen, quad, rot

ATC = "ArmaTerrainCore"
MIL = {"atc": False, "civil": ()}          # paquetes que lo militar y las grandes obras civiles usan aunque no sean los del entorno
area_ = lambda P: abs(float((P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]).sum())) / 2
uno = lambda v: v / max(float(np.linalg.norm(v)), 1e-9)

# ---------------------------------------------------------------- muros
# Cada pieza: (nombre, largo útil, dónde empieza ese largo en su eje x). «t» medio grueso, «h» alto, «gira» si puede ponerse del revés
# Cada pieza: (modelo, largo útil, dónde empieza). El largo útil NO es el de su caja: es lo que tapa en todas las alturas, medido en el motor contra el cielo
# y contrastado con el paso real entre piezas de los artistas (sacos altos 2,6 m con caja de 2,96; hesco bajo 5,66 con caja de 6,8). Con él un muro nunca deja luz.
MURO = {"hesco": {"r": 1.0, "t": 1.3, "h": 2.5, "gira": 1, "p": (("BigHBarrier4", 8.25, -4.12),)}, "hesco bajo": {"r": 0.65, "t": 1.25, "h": 1.5, "gira": 1, "p": (("HBarrier5", 5.62, -.6), ("HBarrier3", 3.34, -.6), ("HBarrier1", 1.12, -.57))}, "terraplén": {"r": 2.4, "t": 3.6, "h": 1.6, "gira": 0, "p": (("fort_rampart_ep1", 12.6, -6.3),)}, "tierra y hesco": {"r": 1.0, "t": 2., "h": 2.5, "gira": 0, "p": (("BigHBarrier_Dirt", 8.2, -4.1),)},
        "sacos": {"r": 0.48, "t": .6, "h": 2.2, "gira": 1, "p": (("Sandbag_01_wall_solid_$P", 2.5, -1.24),)}, "sacos medios": {"r": 0.48, "t": .6, "h": 1.4, "gira": 1, "p": (("Sandbag_01_long_high_$P", 3.04, -1.5), ("Sandbag_01_short_high_$P", 1.67, -.84))}, "parapeto": {"r": 0.48, "t": .6, "h": .8, "gira": 1, "p": (("Sandbag_01_long_$P", 3., -1.6), ("Sandbag_01_short_$P", 1.6, -.82))},
        "curvo": {"r": 0.45, "t": .55, "h": 1.2, "gira": 0, "p": (("Sandbag_01_round_high_$P", 2.76, -1.38),)}, "curvo bajo": {"r": 0.45, "t": .55, "h": .7, "gira": 0, "p": (("Sandbag_01_round_$P", 2.7, -1.33),)},
        "te": {"r": 0.12, "t": .3, "h": 3.1, "gira": 1, "p": (("CNCBlock_T", 1.72, -.86),)}, "bloques": {"r": 0.14, "t": .25, "h": .8, "gira": 1, "p": (("CNCBlock", 2.54, -1.27),)}, "hormigón": {"r": 0.12, "t": .3, "h": 3.3, "gira": 0, "p": (("ConcreteWall_USSR_01_V1", 2.7, 0.), ("ConcreteWall_USSR_01_V2", 2.7, 0.), ("ConcreteWall_USSR_01_V3", 2.7, 0.)), "fin": "ConcreteWall_USSR_01_pillar"}, "hormigón pintado": {"r": 0.12, "t": .15, "h": 3., "gira": 1, "p": (("ConcreteWall_01_camo_6m_A", 5.96, 0.), ("ConcreteWall_01_camo_3m", 2.96, 0.))},
        "alambrada": {"r": 0.05, "t": .15, "h": 2.1, "gira": 0, "p": (("NetFence_USSR_01_6m_V1", 5.9, 0.), ("NetFence_USSR_01_3m", 2.86, 0.))}, "red": {"r": 0.45, "t": .7, "h": 2.3, "gira": 1, "p": (("CamoNet_Wall_high_$N", 2.7, -1.35),)}, "espino": {"r": 0.45, "t": .55, "h": 1.2, "gira": 1, "z": 1, "p": (("BarbedTape_01_Long", 3.06, -1.52),)}, "espino triple": {"r": 0.7, "t": 1., "h": 1.8, "gira": 1, "z": 1, "p": (("BarbedTape_01_Triple", 3.06, -1.52),)},
        "muralla": {"r": .1, "t": .12, "h": 2.3, "gira": 0, "p": ()}}          # la cara de dentro de un muro de carga: la levanta niveles.py, aquí solo hay donde apoyarse


# ---------------------------------------------------------------- lo que hay en cada bando
BANDO = {"US": {"P": "plastic", "N": "US", "B": "US", "O": "US", "K": "US", "C": "US"}, "URSS": {"P": "burlap", "N": "Soviet", "B": "USSR", "O": "USSR", "K": "USSR", "C": "Soviet"}, "FIA": {"P": "burlap", "N": "Soviet", "B": "FIA", "O": "USSR", "K": "USSR", "C": "FIA"}, "civil": {"P": "burlap", "N": "Soviet", "B": "USSR", "O": "USSR", "K": "USSR", "C": "Soviet"}}
JUEGO = {  # familias de piezas; «$» se traduce al bando. El orden no importa: se baraja en cada sitio
    "armario de mando": "CabinetElectricalLargeSet_01_V1 CabinetElectricalLargeSet_01_V2 CabinetElectricalLargeSet_01_V3", "centralita": "TransformerStation_E_01 TransformerStation_E_02 TransformerStation_USSR_02", "transformador": "Transformer110kV_E_01", "zócalo": "TransformerStand110kV_E_01", "bobina de onda": "HDOCoil110kV_E_01", "caseta de barrio": "TransformerSubstation_01 TransformerSubstation_01_white",
    "tienda@US": "Tent_Barrack_Cluttered_US_01 Tent_Barrack_Cluttered_US_02 Tent_Barrack_Cluttered_US_03 Tent_Barrack_Cluttered_US_04 Tent_Barrack_Cluttered_US_05", "tienda@URSS": "Tent_Barrack_Cluttered_USSR_01 Tent_Barrack_Cluttered_USSR_02 Tent_Barrack_Cluttered_USSR_03", "tienda@FIA": "TentFIA_01 Tent_Barrack_Cluttered_USSR_01 Tent_Barrack_Cluttered_USSR_03",
    "tienda red@US": "Tent_HQ_Camo_Cluttered_US_01 TentUS_01_Assembled_camonet", "tienda red@URSS": "Tent_Barrack_Camo_Cluttered_USSR_01 Tent_Barrack_Camo_Cluttered_USSR_02", "tienda red@FIA": "TentFIA_01_camonet",
    "mando@US": "Tent_BarrackHQ_Cluttered_US_01 Tent_HQ_Camo_Cluttered_US_01", "mando@URSS": "Tent_BarrackHQ_Cluttered_USSR_01 Tent_HQ_Camo_Cluttered_USSR_01", "mando@FIA": "Tent_BarrackHQ_Cluttered_USSR_01 TentFIA_01_camonet",
    "botiquín@US": "Tent_Medical_Cluttered_US_01 Tent_Medical_Cluttered_US_02", "botiquín@URSS": "Tent_Medical_Cluttered_USSR_01 Tent_Medical_Cluttered_USSR_02 Tent_Medical_Cluttered_USSR_03", "botiquín@FIA": "Tent_Medical_FIA_01 Tent_Medical_FIA_02",
    "polvorín": "Shelter_Arsenal_$B_01 Shelter_Arsenal_$B_02", "abrigo": "Shelter_Supplies_$B_01", "cajas munición": "EquipmentBoxStack_$B_01_V1 EquipmentBoxStack_$B_01_V2 EquipmentBoxStack_$B_01_V3 EquipmentBoxStack_$B_01_V4 EquipmentBoxStack_$B_01_V5 EquipmentBoxStack_$B_01_V1_covered EquipmentBoxStack_$B_01_V3_covered EquipmentBoxStack_$B_01_V4_covered EquipmentBoxStack_$B_01_V6_covered",
    "palé munición": "PalletAmmo_01_$N PalletAmmo_01_$N_camo", "palé combustible": "PalletFuel_01 PalletFuel_Cluttered_01 PalletFuel_Camo_$K_01", "palé": "Pallet_01_Pile PalletPile_Stacked_01", "ración": "PalletMRE_$K_01 PalletMRE_$K_02",
    "cajón": "CrateWooden_Cluttered_$K_01 CrateWooden_Cluttered_$K_02 CrateWooden_Stacked_01 CrateWooden_01_plain", "cajón grande": "CrateWooden_Stacked_02 CrateStacked_02 CrateStacked_04 CrateStack_01_green CrateStack_01_grey CrateStack_01_dark", "bidón": "BarrelMetal_01_military BarrelMetal_01_military BarrelMetal_01_rust BarrelMetal_01_grey BarrelMetal_01_blue", "bidón lleno": "Barrel_Filled_01 Barrel_Filled_02 Barrel_Cluttered_01",
    "silla": "ChairMilitary_$K_01", "silla@US": "ChairMilitary_US_01 ChairMilitary_US_02", "mesa": "TableMilitary_Cluttered_$K_01 TableMilitary_Cluttered_$K_02", "mesa radio": "Table_RadioStation_$B_01", "escritorio@US": "Table_Desk_US_02 Table_Desk_US_04 Table_Desk_US_07 Table_Typewriter_US_01", "escritorio": "Table_Desk_USSR_01 Table_Desk_USSR_02 Table_Typewriter_USSR_01", "comida": "Table_Food_$K_01 Table_Food_$K_03", "catre": "CotMilitary_$K_01",
    "neumático": "Tire_Stack_$K_02 Tire_Stack_$K_03 TireStack_M939A1_02", "neumático@URSS": "Tire_Stack_USSR_01 Tire_Stack_USSR_02 Tire_Stack_USSR_03 Tire_Stack_USSR_04", "neumático@US": "Tire_Stack_US_02 Tire_Stack_US_03 TireStack_M939A1_02", "banco taller": "Workbench_Cluttered_$K_01", "herramientas": "Barrel_ToolRack_01", "papelera": "TrashBin_02 TrashBin_02_patched TrashBin_01", "carrete": "CableReelMetal_01 CableReelWooden_01 CableReelWooden_Cluttered_01",
    "generador@US": "GeneratorAirfield_US_01", "generador@URSS": "GeneratorMilitary_USSR_01 GeneratorMilitary_USSR_01_camo", "generador@FIA": "GeneratorMilitary_USSR_01_camo", "generador chico": "GeneratorPortable_$K_01", "cisterna": "MobileWaterTank_$K_01_fuel", "aljibe": "MobileWaterTank_$K_01", "cocina": "FieldKitchenTrailer$K_01", "extintor": "FireExtinguisherBox_01", "extintor@URSS": "FireExtinguisherBox_USSR_01", "tablón": "MessageBoard_02", "bandera": "FlagPole_02_V1_$B", "antena": "Antenna_02_$B", "antena grande@US": "Antenna_02_US", "antena grande@URSS": "Antenna_01_USSR", "antena grande@FIA": "Antenna_01_FIA",
    "toldo pequeño": "CanvasCover_Small_A_$C", "red grande": "CamoNet_Medium_Top_$N CamoNet_Medium_$N", "red grande@FIA": "CamoNet_Medium_Top_FIA_01 CamoNet_Medium_FIA_01_V1", "red chica": "CamoNet_Small_Top_$N", "red chica@FIA": "CamoNet_Small_Top_FIA_01_V1 CamoNet_Small_Top_FIA_01_V2", "red puesto": "CamoNet_ObservationPost_$N", "red puesto@FIA": "CamoNet_ObservationPost_FIA_01_V1 CamoNet_ObservationPost_FIA_01_V2", "toldo grande": "CanvasCover_Large_$C", "toldo mediano": "CanvasCover_Medium_A_$C", "toldo chico": "CanvasCover_Medium_$C", "toldo taller": "CanvasCover_Cluttered_US_02", "toldo taller@URSS": "CanvasCover_Cluttered_USSR_03", "acopio": "Storage_Supplies_$B_01 Storage_Supplies_$B_02", "acopio@US": "Storage_Supplies_US_01 Storage_Supplies_US_02 Storage_Supplies_US_04 Storage_Supplies_US_08", "acopio@URSS": "Storage_Supplies_USSR_01 Storage_Supplies_USSR_02 Storage_Supplies_USSR_09 Storage_Supplies_USSR_11", "acopio@FIA": "Storage_Supplies_FIA_01 Storage_Supplies_FIA_02 Storage_Supplies_FIA_04 Storage_Supplies_FIA_07",
    "contenedor": "ContainerMetal_01_green ContainerMetal_01_grey ContainerMetal_01_low_green", "lote": "SupplyStack_01_V3_storage_$K_covered SupplyStack_Large_01_storage_$K_covered", "armero": "WeaponRackStand_01", "averiado@US": "M998_wreck_static M151A2_wreck_static M923A1_wreck_static", "averiado": "UAZ469_wreck_static Ural4320_wreck_static", "bidón corte": "BarrelMetal_01_rust BarrelMetal_01_grey_open", "leña": "WoodPile_01_A WoodPile_01_B WoodPile_02_A",
    "búnker": "Sandbag_01_bunker_$P", "búnker@FIA": "Sandbag_01_bunker_burlap", "mortero": "MortarPlacement_S_$B_01", "nido": "Sandbag_MG_$K_01", "basura taller": "Garbage_Vehicle_01 Garbage_Vehicle_02", "basura munición": "GarbageAmmunition_$K_01 GarbageAmmunition_$K_02", "basura comida": "GarbageFoodMilitaryUS_01", "basura comida@URSS": "GarbageFoodMilitaryUSSR_01", "foco": "GeneratorFloodlight_$K_01", "saco suelto": "Sandbag_01_single_$P", "sacos vacíos": "Sandbag_01_empty_$P", "botellas": "BeerBottle_01_group", "cenicero": "Ashtray_01_Full_clear Ashtray_01_Full_green Ashtray_01_Full_yellow", "cuaderno": "Notebook_01_Open Notebook_01_Double Notebook_01_Stack", "farol": "LanternMilitary_US_01", "cubo": "Bucket_01 Bucket_02", "extintor de mano": "FireExtinguisher_01", "carretilla": "Wheelbarrow_01", "tierra": "DirtPile_Cluttered_01 DirtPile_01_large", "tierra@US": "DirtPile_Cluttered_US_01 DirtPile_Cluttered_US_02", "garrafa": "Jerrycan_01", "cartones": "Cardboard_Pile_01 CardboardBox_05", "tablones": "ConstructionMaterialPacked_WoodPlanks_01_$K PlankPile_01_Medium", "chapas": "ConstructionMaterialPacked_MetalSheets_01_$K", "motor": "EngineCrane_01", "soldador": "GasWelder_01", "caja de herramientas": "ToolBox_01 ToolBox_02_lightblue ToolBox_02", "papeles": "Litter_01_small Litter_01_long Litter_01_large", "sacos de grano": "SackUniversal_01_Pile", "escoba": "Broom_01", "espino": "BarbedCoil_Light_$K_01 BarbedTape_Coil", "ruedas sueltas": "Tire_BTR70_pile Tire_M998_pile Tire_M939A1_pile", "ruedas sueltas@US": "Tire_M998_pile Tire_M939A1_pile", "vivac@US": "TentSmallUS_01", "vivac@URSS": "TentSmallUSSR_01", "vivac@FIA": "TentSmallFIA_01", "hoguera": "Fireplace_01", "banco": "BenchWooden_03", "ametralladora": "Sandbag_MG_$K_02", "ametralladora@US": "Sandbag_MG_US_02_M60", "tronco": "WoodLog_01_A WoodLog_01_D", "bandeja": "MRE ArmyCrackers_Soviet_01", "torre chica": "GuardTower_USSR_01_green", "torre@US": "SandBag_Tower_S_US_01 GuardTower_01", "torre@URSS": "GuardTower_USSR_01_green GuardTower_01", "torre@FIA": "SandBag_Tower_S_USSR_01 GuardTower_01"}


def mio(n):
    """¿Existe la pieza y puede usarse en lo militar? Los paquetes cuentan solo donde los permite el mapa (core.permitidos)."""
    e = catalog()["por_nombre"].get(n); return e is not None and e.get("bb") is not None and (has(n) or MIL["atc"] and e.get("paquete") == ATC or e.get("paquete") in MIL["civil"])


_J = {}


def piezas(t, b):
    """Nombres reales de una familia (o de una pieza suelta) para un bando."""
    q = (t, b, MIL["atc"], MIL["civil"])
    if q not in _J:
        s = JUEGO.get(f"{t}@{b}", JUEGO.get(t, t))
        for k, v in BANDO[b].items(): s = s.replace("$" + k, v)
        _J[q] = [n for n in (x.replace("~", " ") for x in s.split()) if mio(n)]          # «~» es un espacio dentro del nombre
    return _J[q]


# ---------------------------------------------------------------- la obra
class Obra:
    """Plano de trabajo: piezas ya colocadas, con sus choques. Ejes propios en metros."""

    def __init__(s, r, b, gusto=None): s.r, s.b, s.gusto = r, b, {} if gusto is None else gusto; s.Q = []; s.F = np.zeros((256, 6)); s.K = np.full(256, -1); s.n = 0; s.manchas = []; s.rodadas = []; s.huecos = []; s.llano = False; s.R = np.zeros((0, 6)); s.Ri = []; s.pulso = 1.

    def nombre(s, t):
        """Cada instalación se abastece de un repertorio corto: dos o tres modelos por familia, siempre los mismos."""
        q = piezas(t, s.b)
        if not q: return None
        if t not in s.gusto: s.gusto[t] = [str(n) for n in s.r.permutation(q)[:3 if len(q) > 4 else 2]]
        return str(s.r.choice(s.gusto[t]))

    def choca(s, f, k, m=0., salvo=()):
        """Índices de lo que pisaría una huella."""
        if not s.n: return []
        J = np.nonzero(np.isin(s.K[:s.n], CHOCA[k]) & (np.abs(s.F[:s.n, :2] - f[:2]).max(1) < 34))[0]
        if not len(J): return []
        g = np.array(f, float); g[4:] += m; J = J[pen(g, s.F[J]) > .012]; return [int(j) for j in J if j not in salvo]

    def pon(s, n, x, z, y=0., sc=1., tag="", dy=0., modo="pisa", cubre=False, m=0., f=None, salvo=(), k=None, capa="Militar", centro=False):
        """Pieza por su origen (o por el centro de su caja, si centro). modo: «pisa» se inclina con el suelo, «recto» no, «muro» sigue la pendiente a lo largo, «casa» edificio."""
        if n is None or n not in catalog()["por_nombre"]: return None
        if centro: B = box(n); c = rot(y) @ np.array([(B[0] + B[3]) / 2, (B[2] + B[5]) / 2]) * sc; x, z = x - c[0], z - c[1]
        k = kind(n) if k is None else k; f = foot(n, x, z, y, sc) if f is None else f
        if not cubre and s.choca(f, k, m, salvo): return None
        if s.n == len(s.F): s.F = np.vstack([s.F, np.zeros_like(s.F)]); s.K = np.r_[s.K, np.full(len(s.K), -1)]
        s.F[s.n] = f; s.K[s.n] = -1 if cubre else k; s.n += 1; s.Q.append((n, float(x), float(z), float(y), float(sc), {"dy": dy, "tag": tag, "modo": modo, "capa": capa, "cubre": cubre})); return s.n - 1

    # ---- muros
    def piezas_muro(s, e): return [(q, l, x0) for n, l, x0 in MURO[e]["p"] for q in [n.replace("$P", BANDO[s.b]["P"]).replace("$N", BANDO[s.b]["N"])] if mio(q)]

    def muro(s, a, b, e, tag="muro", dy=0., remate=False, margen=0., salvo=()):
        """Lienzo recto de a a b: las piezas justas, tocándose. Si el largo no cuadra se estiran hasta un 7 % y, si no basta, la última monta sobre su vecina."""
        a, b = np.asarray(a, float), np.asarray(b, float); P = s.piezas_muro(e)
        if tag in ("tabique", "pretil", "ala", "traviesa", "alambre"): (a, i0), (b, i1) = s.recorta(a, b, e), s.recorta(b, a, e); margen = max(margen, .08); salvo = [*salvo, *i0, *i1]
        L = float(np.linalg.norm(b - a))
        if not P or L < .5: return []
        if tag in ("tabique", "pretil") and len(s.R):          # un muro no dobla a otro: si va casi todo él pegado a uno que ya está, sobra
            d = (a + (b - a) * np.linspace(.12, .88, 14)[:, None])[:, None] - s.R[None, :, :2]
            if ((np.abs((d * s.R[None, :, 2:4]).sum(2)) < s.R[:, 4]) & (np.abs(d[..., 1] * s.R[None, :, 2] - d[..., 0] * s.R[None, :, 3]) < s.R[:, 5] + MURO[e]["r"] + .9)).any(1).mean() > .55: return []
        v = (b - a) / L; M = MURO[e]; yaw = float(np.degrees(np.arctan2(-v[1], v[0]))); l0 = P[0][1]; igual = [q for q in P if abs(q[1] - l0) < .1]; resto = [q for q in P if abs(q[1] - l0) >= .1]; N = max(int(L // l0) - 1, 0); C = []
        for h in range(N, int(np.ceil(L / l0)) + 1):
            C.append([l0] * h)
            for q in resto: C += [[l0] * h + [q[1]] * j for j in (1, 2, 3)]
        C = [c for c in C if c]; c = min(C, key=lambda c: abs(np.log(L / sum(c))) + .012 * len(c)); sc = L / sum(c); I = []
        monta = not .93 < sc < 1.07
        if monta: c = [l0] * max(1, int(np.ceil(L / l0 - .02))) if not resto or L > l0 else [min(P, key=lambda q: abs(q[1] - L) + 9 * (q[1] < L * .93))[1]]; sc = max(L / c[0], 1.) if len(c) == 1 else 1.          # una sola pieza corta se estira lo justo para tocar en los dos lados
        s.r.shuffle(c); t = 0.; paso = (L - sum(c)) / max(len(c) - 1, 1) if monta and len(c) > 1 else 0.
        for i, l in enumerate(c):
            G = [q for q in (igual if abs(l - l0) < .1 else resto) if abs(q[1] - l) < .1]; n, l_, x0 = G[int(s.r.integers(len(G)))]; l = l_ * sc
            if len(c) == 1 and monta: t = (L - l) / 2
            B = box(n); gira = M["gira"] and s.r.random() < .5; y = yaw + (180. if gira else 0.) + (90. if M.get("z") else 0.); m = t + l / 2; q = a + v * m
            if M.get("z"): cx, cz = (B[0] + B[3]) / 2, x0 + l_ / 2
            else: cx, cz = x0 + l_ / 2, (B[2] + B[5]) / 2 if e != "terraplén" else -1.2
            lat = .035 * (i % 2) if monta and len(c) > 1 else 0.; y += s.r.normal(0, .35) * s.pulso; lat += s.r.normal(0, .025) * s.pulso; o = q - rot(y) @ np.array([cx, cz]) * sc + np.array([-v[1], v[0]]) * lat; f = np.array([*q, *v, max(min(l, L - t) / 2 - (.02 if not monta else l * .5 * (1 - L / max(sum(c), L)) + .02), .1), M["t"] - .02 - margen]); j = s.pon(n, *o, y, sc, tag, dy, "muro", f=f, k=CERCA, salvo=[*I, *salvo]); I += [j] if j is not None else s.huecos.append((tag, n, *q)) or []; t += l + paso
            if j is not None: s.R = np.vstack([s.R, [*q, *v, l / 2, M["r"]]]); s.Ri.append(j)
        if remate and M.get("fin") and mio(M["fin"]): s.pon(M["fin"], *b, yaw, 1., tag, dy, "muro", f=np.array([*b, *v, .05, .05]), k=CERCA, salvo=I)
        return I

    def recorta(s, a, b, e):
        """Un tabique muere dentro del muro al que se arrima, venga este con el ángulo que venga; si no hay muro, acaba donde se le pide. Devuelve el punto y las piezas que toca."""
        l = float(np.linalg.norm(b - a))
        if l < 1.5 or not len(s.R): return a, []
        v = (b - a) / l; D = np.arange(-1.3, min(2.3, l * .4), .05); q = a + v * D[:, None]; d = q[:, None] - s.R[None, :, :2]; m = (np.abs((d * s.R[None, :, 2:4]).sum(2)) < s.R[:, 4]) & (np.abs(d[..., 1] * s.R[None, :, 2] - d[..., 0] * s.R[None, :, 3]) < s.R[:, 5]); i = np.nonzero(m.any(1))[0]
        if not len(i): return s.aparta(a, v, l, MURO[e]["r"]), []
        q = a + v * (D[i[-1]] - .07); d = q - s.R[:, :2]; j = np.nonzero((np.abs((d * s.R[:, 2:4]).sum(1)) < s.R[:, 4] + 1.6) & (np.abs(d[:, 1] * s.R[:, 2] - d[:, 0] * s.R[:, 3]) < s.R[:, 5] + 1.2))[0]; return q, [s.Ri[k] for k in j]

    def aparta(s, a, v, l, r):
        """Un extremo libre deja sitio para pasar: si queda a menos de 1,1 m de otro muro, se acorta hasta que quepa una persona."""
        w = np.array([-v[1], v[0]]); f = lambda q: min(float(np.hypot(np.maximum(np.abs((d * s.R[:, 2:4]).sum(1)) - s.R[:, 4], 0), np.maximum(np.abs(d[:, 1] * s.R[:, 2] - d[:, 0] * s.R[:, 3]) - s.R[:, 5], 0)).min()) for k in (-r, 0, r) for d in [q + w * k - s.R[:, :2]])
        for x in np.arange(0., min(2.2, l * .45), .1):
            if f(a + v * x) > 1.12: return a + v * x
        return a

    def cadena(s, P, e, cerrada=True, vanos=(), tag="muro", dy=0., salvo=()):
        """Muro quebrado. Cada vano es (lado, centro a lo largo, ancho). En las esquinas un lienzo llega hasta la cara de fuera del otro."""
        P = np.asarray(P, float); n = len(P); t = MURO[e]["r"]; m = n if cerrada else n - 1; I = []
        for i in range(m):
            a, b = P[i], P[(i + 1) % n]; L = float(np.linalg.norm(b - a)); v = (b - a) / L; s0, s1 = 0., L
            if cerrada or i > 0: s0 = esquina(P[i - 1], a, b, t)[1]
            if cerrada or i < m - 1: s1 = L + esquina(a, b, P[(i + 2) % n], t)[0]
            C = sorted([(c - w / 2, c + w / 2) for l, c, w in vanos if l == i]); u = s0
            for x0, x1 in C:
                if x0 - u > .5: I += s.muro(a + v * u, a + v * x0, e, tag, dy, True, salvo=[*salvo, *I])
                u = x1
            if s1 - u > .5: I += s.muro(a + v * u, a + v * s1, e, tag, dy, not cerrada and i == m - 1, salvo=[*salvo, *I])
        return I

    def arco(s, c, R, a0, a1, e, tag="muro", dy=0.):
        """Muro curvo: piezas tangentes, tan largas como deje la curva. Ángulos en grados, desde +z hacia +x."""
        P = s.piezas_muro(e); I = []; largo = np.radians(abs(a1 - a0)) * R; P = [q for q in P if q[1] < R * 1.05] or P[-1:]; n = max(1, int(np.ceil(largo / P[0][1] / 1.06 - .02))); da = (a1 - a0) / n; M = MURO[e]
        for i in range(n):
            a = np.radians(a0 + da * (i + .5)); q = np.asarray(c, float) + np.array([np.sin(a), np.cos(a)]) * R; G = [x for x in P if abs(x[1] - P[0][1]) < .1]; nm, l, x0 = G[int(s.r.integers(len(G)))]; sc = float(np.clip(2 * R * np.sin(np.radians(abs(da)) / 2) / l * 1.03, .86, 1.09)); y = float(np.degrees(a)) + (180. if M["gira"] and s.r.random() < .5 else 0.) + (90. if M.get("z") else 0.); B = box(nm); w = np.array([(B[0] + B[3]) / 2, x0 + l / 2]) if M.get("z") else np.array([x0 + l / 2, (B[2] + B[5]) / 2 if e != "terraplén" else -1.2]); o = q - rot(y) @ w * sc; f = np.array([*q, np.cos(a), -np.sin(a), l * sc / 2 - .25, M["t"] - .05]); j = s.pon(nm, *o, y, sc, tag, dy, "muro", f=f, k=CERCA, salvo=I); I += [j] if j is not None else []
            if j is not None: s.R = np.vstack([s.R, [*q, np.cos(a), -np.sin(a), l * sc / 2, M["r"]]]); s.Ri.append(j)
        return I

    def tarima(s, c, y, w, d):
        """Suelo continuo de rejillas de madera centrado en c."""
        nu, nv = max(1, int((w + .15) // 3.84)), max(1, int((d + .1) // 1.25)); R = rot(y); k = 0
        for i in range(nu):
            for j in range(nv): k += s.pon("Duckboard_01", *(np.asarray(c, float) + R @ np.array([(i - (nu - 1) / 2) * 3.84, (j - (nv - 1) / 2) * 1.25])), y + 90. + 180. * (s.r.random() < .5), centro=True, modo="pisa", tag="tarima") is not None
        return k

    def tapas(s): return np.array([f for f, q in zip(s.F, s.Q) if q[5]["tag"] in ("búnker", "garita", "caseta")], float).reshape(-1, 6)

    def rendijas(s): return rendijas(s.Q, s.tapas())

    def quita(s, fuera):
        """Retira esas piezas y pone al día el registro de huellas."""
        K = [k for k in range(len(s.Q)) if k not in fuera]
        if len(s.Q) == s.n: s.F[:len(K)] = s.F[K]; s.K[:len(K)] = s.K[K]; s.n = len(K)
        s.Q[:] = [s.Q[k] for k in K]; s.R = np.zeros((0, 6)); s.Ri = []

    def sella(s, quita=False):
        """Cierra las aperturas que quedan entre muros. Por orden: estirar la pieza hasta un 9 %, meter un tapón de sacos o, si es un muro menor que ya no cabe, retirarlo."""
        T = _piezas_de_muro(); P = BANDO[s.b]["P"]; fuera = set(); con_puerta = any(q[5]["tag"] == "puerta" for q in s.Q)
        for vuelta in range(3):
            R = [g for g in s.rendijas() if g[0] not in fuera]
            if not R: break
            for i, x, z, m, e in R:
                M = [j for j, q in enumerate(s.Q) if q[0] in T and j != i and j not in fuera]; G = np.vstack([np.array([_tramo(s.Q[j]) for j in M]).reshape(-1, 6), s.tapas()]); f = np.array(_tramo(s.Q[i])); D = _abre(f, G); m, j = next((m, j) for e_, m, j in D if e_ == e); otro = next(m for e_, m, _ in D if e_ != e)
                if not .05 < m < 1.1: continue
                n, x0, z0, y, sc, o = s.Q[i]; u = f[2:4] * e; q = f[:2] + u * f[4]; g = G[j]; v = np.array([-g[3], g[2]]); d = g[:2] + g[2:4] * np.clip((q - g[:2]) @ g[2:4], -g[4], g[4]) + v * np.clip((q - g[:2]) @ v, -g[5], g[5]) - q; hecho = False
                for k in (m + .08, m + .3):                    # estirar
                    sc_ = sc * (2 * f[4] + k) / (2 * f[4])
                    if sc_ > max(1.09, sc * 1.03): break
                    c = f[:2] + u * k / 2; c0 = f[:2] - np.array([x0, z0]); o_ = c - c0 * sc_ / sc; h = f.copy(); h[:2] = c; h[4] += k / 2
                    if next(m_ for e_, m_, _ in _abre(h, G) if e_ == e) <= .05: s.Q[i] = (n, float(o_[0]), float(o_[1]), y, float(sc_), o); s.F[i, :2] = s.F[i, :2] + u * k / 2; s.F[i, 4] += k / 2; hecho = True; break
                if hecho: continue
                l = float(np.hypot(*d)); nm = {"BigHBarrier4": f"Sandbag_01_wall_solid_{P}", "HBarrier5": "HBarrier1", "HBarrier3": "HBarrier1", "ConcreteWall_USSR_01_V1": f"Sandbag_01_wall_solid_{P}", "ConcreteWall_USSR_01_V2": f"Sandbag_01_wall_solid_{P}", "ConcreteWall_USSR_01_V3": f"Sandbag_01_wall_solid_{P}", "NetFence_USSR_01_6m_V1": "NetFence_USSR_01_3m"}.get(n, n.replace("round_high", "short_high").replace("long", "short").replace("round", "short"))
                if l > .01 and nm in T and mio(nm):            # tapón: nace dentro de esta pieza y muere en el eje de la otra
                    x1, h1, t1, zz = T[nm]; dv = d / l
                    for w in (dv, u):
                        c = q + w * (l + min(G[j][5], .5) - h1 + .05); yw = float(np.degrees(np.arctan2(-w[1], w[0]))); B = box(nm); c0 = rot(yw) @ np.array([x1, (B[2] + B[5]) / 2]); h = np.array([*c, *w, h1, t1]); fh = h.copy(); fh[5] = t1 * .8
                        if con_puerta and (k_ := quad(fh))[:, 1].max() > -4. and k_[:, 1].min() < 7. and np.abs(k_[:, 0]).min() < 3.7: continue          # al paso de la puerta no entra ningún tapón
                        if any(.05 < m_ < 1.1 for _, m_, _ in _abre(h, np.vstack([G, f[None]]))) or s.choca(fh, CERCA, 0., [*M, i]) or _abre(np.array([*(q + w * l / 2), *w, l / 2 + .02, .05]), np.vstack([h[None]]))[0][1] > .06: continue
                        if s.pon(nm, *(c - c0), yw, 1., "tapón", o["dy"], "muro", f=fh, k=CERCA, salvo=[*M, i]) is not None: hecho = True; break
                if hecho or not quita or o["tag"] not in ("pretil", "ala", "tabique", "traviesa", "nido", "tapón", "cinturón", "alambre", "corte"): continue
                a_ = len(rendijas([q_ for k, q_ in enumerate(s.Q) if k not in fuera], s.tapas())); b_ = len(rendijas([q_ for k, q_ in enumerate(s.Q) if k not in fuera and k != i], s.tapas()))
                if b_ < a_: fuera.add(i)
        if fuera:                                              # se compacta todo; a partir de aquí los índices anteriores ya no valen
            s.quita(fuera)
        n = 0
        if quita:
            m = s.sueltos()
            if m: s.quita(set(m)); n = len(m)
        return len(fuera) + n

    def sueltos(s, largo=8., luz=.35):
        """Muretes cortos que no tocan otro muro, una tienda ni un búnker: sacos en mitad de un claro. Devuelve sus índices."""
        T = _piezas_de_muro(); I = [i for i, q in enumerate(s.Q) if q[5]["tag"] == "pretil" and q[0] in T]
        if not I: return []
        J = [i for i, q in enumerate(s.Q) if (q[0] in T and not q[0].startswith(("Barbed", "Camo"))) or q[5]["tag"] in ("búnker", "garita", "caseta") or kind(q[0]) == EDIFICIO]; G = np.array([foot(*s.Q[j][:5]) for j in J], float).reshape(-1, 6); G = np.maximum(G, [-1e9] * 4 + [.1, .1]); g = {i: i for i in I}; fijo = set()
        def raíz(i):
            while g[i] != i: i = g[i]
            return i
        for i in I:
            f = np.array(foot(*s.Q[i][:5]), float); f[4:] += luz
            for j, p in zip(J, pen(f, G)):
                if j == i or p <= 0: continue
                if j in g: g[raíz(i)] = raíz(j)
                else: fijo.add(i)
        C = {}
        for i in I: C.setdefault(raíz(i), []).append(i)
        return [i for v in C.values() if not fijo & set(v) and sum(2 * foot(*s.Q[i][:5])[4] for i in v) < largo for i in v]

    def encima(s, j, ts, n=1):
        """Lo que se deja sobre una caja o una mesa."""
        q = s.Q[j]; B = box(q[0]); R = rot(q[3]); h = q[5]["dy"] + B[4] * q[4]
        for t in ts[:n] if isinstance(ts, list) else [ts]:
            nm = s.nombre(t)
            if nm: a, b = (B[3] - B[0]) * .28, (B[5] - B[2]) * .28; c = np.array([(B[0] + B[3]) / 2 + s.r.uniform(-a, a), (B[2] + B[5]) / 2 + s.r.uniform(-b, b)]); p = np.array(q[1:3]) + R @ c; s.pon(nm, *p, s.r.uniform(0, 360), dy=h, cubre=True, modo="recto", tag="encima")

    def asienta(s, S, g, a, capa=None, marca="", propio=()):
        """Baja la obra al terreno. Los muros siguen la pendiente a lo largo; lo menudo se inclina con el suelo. Devuelve lo que no cupo."""
        W = S.W; R = rot(a); mal = []; H = W.H; suyo = []; propio = set(propio)          # lo que ya está en el mapa y es de esta misma obra: su ramal de vía y, según se plantan, sus naves
        for n, x, z, y, sc, o in sorted(s.Q, key=lambda q: q[5]["modo"] != "casa"):          # primero lo que mueve tierra
            p = np.asarray(g, float) + R @ np.array([x, z]); y_ = (y + a) % 360; k = kind(n); f = foot(n, *p, y_, sc)
            if (quad(f) < 4).any() or (quad(f) > W.cfg.size - 4).any(): mal.append(n); continue
            if o["modo"] == "casa": propio.add(S.put(n, *p, y_, "servicios", -1, pad=not s.llano)["g"]); continue
            if not o["cubre"] and any(int(S.sol.g[i]) not in propio for i in S.sol.hits(f, CHOCA[k], None, .06)): mal.append(n); continue          # solo contra lo ajeno: lo suyo se comprobó en el papel, y lo que se guarda bajo su tinglado es suyo
            if o["tag"] in ("menudo", "encima") and S.pisa(n, *p, y_, sc, o["dy"]): mal.append(n); continue          # a una nave también se entra por su puerta
            if o["modo"] == "muro":
                B = box(n); u = R @ rot(y)[:, 0]; lz = (B[5] - B[2]) > (B[3] - B[0]) * 1.4; u = R @ rot(y)[:, 1] if lz else u; w = np.array([-u[1], u[0]]); l = max(B[3] - B[0], B[5] - B[2]) * sc; c = f[:2]; e_ = min(.8, min(B[3] - B[0], B[5] - B[2]) * sc / 2 + .1); h = bil(H, np.array([c - u * l * .45, c + u * l * .45, c - w * e_, c + w * e_])); g_ = float(np.degrees(np.arctan2(h[1] - h[0], l * .9)))
                if n.startswith("Barbed") and (abs(g_) > 28 or abs(h[2] - h[3]) > 1.): continue          # nadie tiende alambre por un cantil: ya cierra él
                v = R @ rot(y)[:, 0 if lz else 1]; e_ = e_ if v @ w > 0 else -e_; t_ = float(np.degrees(np.arctan2(h[3] - h[2], 2 * e_))) if n.startswith("Sandbag") and B[4] < 1.05 else 0.; t_ = float(np.clip(t_ * .75, -16., 16.)); m_ = np.tan(np.radians(t_)) * e_          # un parapeto bajo se echa sobre la ladera; un muro alto, no
                hc = (h[0] + h[1]) / 2; s_ = np.linspace(-.45, .45, 7) * l; aire = float((hc + np.tan(np.radians(g_)) * s_ - bil(H, c + u * s_[:, None])).max())          # si el suelo cede bajo el muro, baja con él
                if n.startswith("Barbed") and aire > .35: continue
                baja = min(h[2] + m_, h[3] - m_, hc, hc - min(aire - .06, .35 * B[4] * sc)); baja = (max(baja, hc - .35) if n.startswith("Barbed") else baja) - bil(H, p[None])[0]; g_ = g_ if abs(g_) > .3 else 0.; baja += np.tan(np.radians(g_)) * ((p - c) @ u) + np.tan(np.radians(t_)) * ((p - c) @ v)          # la pieza gira sobre su origen, que en un hesco de cinco o en un paño de cerca no está en el centro
                W.add(o["capa"], n, *p, y_, sc / np.cos(np.radians(min(abs(g_), 20.))), dy=float(baja) + o["dy"] - .05, pitch=-g_ if lz else -t_, roll=-t_ if lz else -g_, tag=marca + o["tag"], tr=False)
            else:
                P, Ro = S.tilt(*p, y_) if o["modo"] == "pisa" else (0., 0.); dy = o["dy"] - (0. if o["modo"] == "pisa" else float(bil(H, p[None])[0]) if o["modo"] == "cota" else max(0., float(bil(H, p[None])[0] - bil(H, quad(f)).min())) * .6)
                if o["modo"] == "pisa" and k in (CERCA, OBJETO, EDIFICIO):         # un bloque suelto al borde de un talud baja lo que le falte por la punta que vuela
                    B = box(n); lz = B[5] - B[2] > B[3] - B[0]; s_ = np.linspace(.45, -.45, 5) * (B[5] - B[2] if lz else B[3] - B[0]) * sc + ((B[5] + B[2]) if lz else (B[3] + B[0])) * sc / 2; aire = float((bil(H, p[None])[0] + dy + np.tan(np.radians(-(P if lz else Ro))) * s_ - bil(H, p + rot(y_)[:, 1 if lz else 0] * s_[:, None])).max()); dy -= min(aire - .08, .4 * B[4] * sc) if aire > .14 else 0.
                W.add(o["capa"], n, *p, y_, sc, dy=dy, pitch=P if max(abs(P), abs(Ro)) > .3 else 0., roll=Ro if max(abs(P), abs(Ro)) > .3 else 0., tag=marca + ("cota:" if o["modo"] == "cota" else "") + ("cubre" if o["cubre"] and not o["tag"] else o["tag"]), tr=False)
            if not o["cubre"] or o["tag"] == "puerta": suyo.append((f, k))
        [S.sol.add(f, k) for f, k in suyo]
        if not hasattr(W, "firmes"): W.firmes = []
        for q, m in s.manchas: W.firmes.append((np.array([np.asarray(g) + R @ np.asarray(v) for v in q]), m))
        for p, q, w in s.rodadas: W.wear.append((np.asarray(g) + R @ np.asarray(p), np.asarray(g) + R @ np.asarray(q), w))
        return mal

    def brota(s, S, M, g, a, k=1.):
        """Hierba alta al pie de lo que lleva tiempo quieto, en corros. M: (a, b, normal, semigrueso, cuánta)."""
        from .decor import HIERBA
        if not HIERBA: return 0
        r, R, g, n = s.r, rot(a), np.asarray(g, float), 0; nm = [h for h, _ in HIERBA]; w = np.array([h for _, h in HIERBA]) * r.lognormal(0, .8, len(nm)); w /= w.sum(); B_ = [foot(*q[:5])[:6] for q in s.Q if q[5]["cubre"] and kind(q[0]) == OBJETO]; B_ = np.array(B_, float) if B_ else None          # el búnker va bajo tierra y el tablero no lo sabe: en su boca no crece nada
        for p, q, m, t, f in M:
            p, q, m = np.asarray(p, float), np.asarray(q, float), np.asarray(m, float); l = float(np.linalg.norm(q - p)); v = (q - p) / max(l, 1e-6); u = np.arange(.15, l, .4); ph = r.uniform(0, 6.28, 2); d = .5 + .5 * np.sin((u + p.sum()) / 1.9 + ph[0]) * np.sin((u + p.sum()) / 4.7 + ph[1]); u = u[r.random(len(u)) < np.clip(d * 1.5 - .25, 0, 1) * f * k]; sp = int(r.choice(len(nm), p=w))
            for x in u:
                if r.random() < .2: sp = int(r.choice(len(nm), p=w))
                c = p + v * x + m * (t + .12 + abs(r.normal(0, .22)))
                if B_ is not None and (pen(np.array([*c, 1., 0., .3, .3]), B_) > 0).any(): r.uniform(0, 360, 2); continue
                c = g + R @ c; n += S.spot("Plantas", nm[sp], *c, r.uniform(0, 360), r.uniform(.45, .95)) is not None
        return n



def esquina(a, b, c, t):
    """Cuánto se alarga el muro a→b al llegar a b y cuánto se retrasa el b→c para que se toquen sin montarse."""
    u, v = uno(b - a), uno(c - b); co, si = float(u @ v), abs(float(u[0] * v[1] - u[1] * v[0]))
    if si < .05: return 0., 0.
    if co > .25: e = t * np.tan(np.arctan2(si, co) / 2); return e * .92, -e * .6          # quiebro suave: los dos lienzos se muerden hasta que las caras de fuera se encuentran
    e = t * np.tan(np.arctan2(si, co) / 2) if co > -.6 else t; q = [t * (1 + abs(co)) / si]
    if co > .05: q.append((e + t * si) / co)
    return min(e, 2.2 * t), min(q) - .06


def _piezas_de_muro():
    """Qué modelo es pieza de qué muro: nombre → (centro a lo largo, medio largo útil, semigrueso, ¿a lo largo de z?)."""
    if "muro" not in _J:
        _J["muro"] = {n.replace("$P", q).replace("$N", k): (x0 + l / 2, l / 2, M["r"], bool(M.get("z"))) for e, M in MURO.items() for n, l, x0 in M["p"] for q in ("plastic", "burlap") for k in ("US", "Soviet")}
    return _J["muro"]


def _tramo(q):
    """Lo que de verdad tapa una pieza de muro: (centro, dirección, medio largo, semigrueso)."""
    n, x, z, y, sc = q[:5]; m, h, t, zz = _piezas_de_muro()[n]; R = rot(y); B = box(n); c = np.array([x, z]) + (R @ np.array([(B[0] + B[3]) / 2, m]) if zz else R @ np.array([m, (B[2] + B[5]) / 2])) * sc; return [*c, *(R[:, 1] if zz else R[:, 0]), h * sc, t]


def _abre(f, G):
    """Para los dos extremos de un tramo, lo que falta hasta lo más cercano de G y qué es: [(extremo, hueco, índice)]."""
    c, u, h, t = f[:2], f[2:4], f[4], f[5]; w = np.array([-u[1], u[0]]); out = []; toca = pen(f, G) > .01 if len(G) else None          # lo que ya se monta con esta pieza por un costado no deja luz
    def lejos(q): d = q[:, None] - G[None, :, :2]; a = np.abs((d * G[None, :, 2:4]).sum(2)) - G[None, :, 4]; b = np.abs(d[..., 1] * G[None, :, 2] - d[..., 0] * G[None, :, 3]) - G[None, :, 5]; return np.hypot(np.maximum(a, 0), np.maximum(b, 0)).min(0)
    for e in (-1, 1):
        q = c + u * e * h + w * np.linspace(-t, t, 5)[:, None]; D = lejos(q)
        if len(D) and D.min() > .05: pasa = toca & (np.abs(G[:, 2:4] @ u) < .5) & (np.min([lejos(q - u * e * s) for s in (.12, .24, .36)], 0) <= .05); D = np.where(pasa, 0., np.where(toca, 99., D))          # la punta que atraviesa un poco otro muro ya está cerrada con él
        j = int(D.argmin()) if len(D) else -1; out.append((e, float(D[j]) if len(D) else 99., j))
    return out


def rendijas(Q, tapa=(), cerca=1.1, luz=.05):
    """Aperturas que no son paso ni muro: dos piezas que casi se tocan. Q: (nombre, x, z, giro, escala…). Un muro o está cerrado o deja sitio para pasar; lo de en medio es un fallo.
    Devuelve [(índice, x, z, hueco, extremo)]. tapa: huellas de búnkeres y garitas, contra los que también puede morir un muro."""
    T = _piezas_de_muro(); I = [i for i, q in enumerate(Q) if q[0] in T]
    if not I: return []
    F = np.array([_tramo(Q[i]) for i in I]); G = np.vstack([F, np.asarray(tapa, float).reshape(-1, 6)]); out = []
    for k, i in enumerate(I):
        blando = Q[i][0].startswith(("Barbed", "Camo")); J = np.nonzero(np.abs(G[:, :2] - F[k, :2]).max(1) < F[k, 4] + 12)[0]; J = J[J != k]
        for e, m, j in _abre(F[k], G[J]):
            if luz < m < (.5 if blando else cerca):
                q = F[k, :2] + F[k, 2:4] * e * F[k, 4]; K = J[np.hypot(*(G[J, :2] - q).T) < G[J, 4] + 1.4]          # si una tercera pieza une las dos por ahí, está cerrado
                if len(K) and ((pen(F[k], G[K]) > .01) & (pen(G[J[j]], G[K]) > .01) & (K != J[j])).any(): continue
                out.append((i, *(F[k, :2] + F[k, 2:4] * e * F[k, 4]), m, e))
    return out


FIRME = {"tierra": "Dirt_01", "grava": "Pebbles_02", "hierba": "Dirt_01", "asfalto": "Asphalt_01", "hormigón": "Concrete_01", "adoquín": "Cobblestone_01_Wave"}


def firmes(W, fine, mid):
    """El suelo de las instalaciones, por capas: lo pisado llega hasta medio metro de los muros, clarea en los rincones y se pierde fuera sin una raya."""
    N = W.n; lay = {}
    for q, m in getattr(W, "firmes", []):
        q = np.asarray(q); lo = np.maximum((q.min(0) - 8) // CELL, 0).astype(int); hi = np.minimum((q.max(0) + 8) // CELL + 2, N).astype(int); w = (slice(lo[1], hi[1]), slice(lo[0], hi[0])); e = 4; A = np.zeros(((hi[1] - lo[1]) * e, (hi[0] - lo[0]) * e), np.uint8); cv2.fillPoly(A, [np.rint(((q / CELL - lo) * e + 1.5) * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
        if not A.any(): continue
        D = (nd.distance_transform_edt(A) - nd.distance_transform_edt(1 - A)) * CELL / e; D = cv2.resize(D.astype(np.float32), (int(hi[0] - lo[0]), int(hi[1] - lo[1])), interpolation=cv2.INTER_AREA); f, g = fine[w], mid[w]
        if m == "asfalto": V = smooth01(D / 1.2 + .5)
        elif m == "hierba": V = smooth01((D + .9 * f - .4) / 2.4) * np.clip(.42 + .3 * f + .22 * g, .1, .8)
        elif m == "grava": V = smooth01((D + .8 * f - .2) / 1.8) * np.clip(.86 + .2 * f + .1 * g, .45, .97)
        else: V = smooth01((D + .9 * f - .3) / 2.) * np.clip(.8 + .22 * f + .16 * g, .35, .97)
        k = FIRME.get(m, m); L = lay.setdefault(k, np.zeros((N, N), np.float32)); L[w] = np.maximum(L[w], V)
    return [(k, lay[k]) for k in ("Dirt_01", "Pebbles_02", "Concrete_01", "Cobblestone_01_Wave", "Asphalt_01") if k in lay] + [(k, v) for k, v in lay.items() if k not in FIRME.values()]


# ---------------------------------------------------------------- el plano en celdas
class Lienzo:
    """El recinto en celdas de medio metro: qué es muro, qué está dado, por dónde se pasa y quién sigue comunicado con la puerta."""
    k = 2

    def __init__(self, P, t):
        self.P = P; self.lo = np.floor(P.min(0)) - 3; n = ((np.ceil(P.max(0)) - self.lo + 4) * self.k).astype(int); self.n = n; A = np.zeros((n[1] * 2, n[0] * 2), np.uint8); cv2.fillPoly(A, [np.rint((P - self.lo) * self.k * 2 - .5).astype(np.int32)], 1); self.d = cv2.resize((nd.distance_transform_edt(A) / 2 / self.k).astype(np.float32), (int(n[0]), int(n[1])), interpolation=cv2.INTER_AREA); self.dentro = self.d > .2; self.libre = self.d > t + .1; self.muro = self.dentro & ~self.libre; self.paso = np.zeros(self.d.shape, bool); self.vial = np.zeros(self.d.shape, bool)

    def ij(self, q): q = np.floor((np.asarray(q, float).reshape(-1, 2) - self.lo) * self.k).astype(int); return np.clip(q[:, 1], 0, self.n[1] - 1), np.clip(q[:, 0], 0, self.n[0] - 1)

    def poli(self, q): A = np.zeros(self.d.shape, np.uint8); cv2.fillPoly(A, [np.rint(((np.asarray(q) - self.lo) * self.k - .5) * 16).astype(np.int32)], 1, cv2.LINE_8, 4); return A > 0

    def rect(self, c, g, w, d, m=0.): return self.poli(quad(np.array([*c, *rot(g)[:, 0], w / 2 + m, d / 2 + m])))

    def linea(self, a, b, w): A = np.zeros(self.d.shape, np.uint8); f = lambda p: tuple(int(v) for v in np.rint((np.asarray(p) - self.lo) * self.k)); cv2.line(A, f(a), f(b), 1, max(1, int(round(w * self.k)))); return A > 0

    def comunica(self, puntos, tapa):
        """¿Llega cada punto (x, z, semiancho) hasta la puerta con lo que se quiere tapar?"""
        D_ = nd.distance_transform_edt(np.pad(self.libre & ~tapa, 1))[1:-1, 1:-1] / self.k
        for a in sorted({p[2] for p in puntos}):
            lab = nd.label(D_ > a)[0]; o = self.ij([(0., 5.)]); g = lab[max(o[0][0] - 5, 0):o[0][0] + 6, max(o[1][0] - 5, 0):o[1][0] + 6]; g = set(g[g > 0].tolist())
            for p in puntos:
                if p[2] != a: continue
                i, j = self.ij([p[:2]]); q = lab[max(i[0] - 4, 0):i[0] + 5, max(j[0] - 4, 0):j[0] + 5]
                if not g & set(q[q > 0].tolist()): return False
        return True

    def sendas(self, puntos, a):
        """Rodada desde la puerta a cada punto por donde de verdad se pasa: las que comparten trecho se juntan solas."""
        D_ = nd.distance_transform_edt(np.pad(self.libre, 1))[1:-1, 1:-1] / self.k; m = MCP_Geometric(np.where(D_ > a, 1. + 2.2 / np.maximum(D_, .4), np.where(D_ > 0, 40., 900.)) * np.where(self.vial, .12, 1.)); i, j = self.ij([(0., 3.)]); m.find_costs([(int(i[0]), int(j[0]))]); out = []
        for p in puntos:
            i, j = self.ij([p]); q = (np.array(m.traceback((int(i[0]), int(j[0]))), float)[:, ::-1] + .5) / self.k + self.lo; q = nd.gaussian_filter1d(q, 5, axis=0, mode="nearest") if len(q) > 12 else q; out.append(q[np.unique(np.linspace(0, len(q) - 1, max(2, len(q) // 9)).astype(int))])
        return out
