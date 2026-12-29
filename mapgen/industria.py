"""Zonas industriales: calles, parcelas y lo que se hace en cada una.

De 166 zonas medidas en las referencias (la mayor, 118 edificios y 7 200 piezas en 22 ha) sale lo que aquí es ley:

· la zona se organiza desde la calle: cada empresa tiene su frente, su portón, su nave al fondo y su patio delante;
· en el patio nada queda suelto: la mercancía se apila por géneros, en filas, arrimada a la cerca o a la nave, y siempre queda paso hasta los portones;
· una cerca es continua y es una sola entre dos vecinos; el 98 % de las zonas usa el panel de hormigón de seis metros y el 43 % la malla alta;
· cada zona tiene un oficio —logística, metal, combustible, obra, madera, grano, energía, chatarra— y eso decide qué empresas hay, no el azar de un catálogo.

La misma obra sirve a los puertos y a las estaciones de mercancías: basta darle calles y manzanas («puebla»)."""
import json

import cv2
import numpy as np
from scipy import ndimage as nd

from . import bases, umbral
from .core import DATA, rng, ACTIVOS, permitidos
from .obra import JUEGO, MURO, Obra, mio, piezas, uno
from .site import bear
from .solid import CERCA, EDIFICIO, LOSA, OBJETO, SUELO, box, foot, kind, pen, quad, rot

# ---------------------------------------------------------------- repertorio
JUEGO.update({
    "nave de almacén": "Warehouse_01 Warehouse_01_V2 Warehouse_01_V3", "nave mediana": "Garage_02_Industrial Hangar~Civilian Warehouse_01_Office Warehouse_01_Office_V2 Shed_Ind03 Garage_E_02 Garage_USSR_02", "gran nave": "FactoryHall_E_01 FactoryHall_USSR_01", "nave de ladrillo": "Industrial~complex~01 IndustrialComplex~02 Garage_02_Industrial Shed_Ind02 FactoryHall_E_01", "nave agrícola": "Large~Metal~Barn Hangar~Civilian Warehouse_01 Warehouse_01_V2 Shed_Ind03",
    "taller": "Workshop_01_Main Workshop_02 Workshop_02_grey Workshop_02_grey_V2 Warehouse_01_Workshop Repair~Center", "taller chico": "Workshop_01_Side Workshop_01_Garage Garage_E_01", "cochera": "Garage_E_02 Garage_USSR_02 Garage_02_Industrial", "nave chica": "Workshop_02 Workshop_02_grey Workshop_02_grey_V2 Warehouse_01_Workshop Workshop_01_Main", "oficina": "Office_E_01 GuardHouse_03_beige GuardHouse_03_white Garage~Office", "oficina grande": "Office_E_06 Office_E_01", "portería": "GuardHouse_01 GuardHouse_01_beige GuardHouse_02_civilian",
    "marquesina": "ShedMetal_02_short_nowalls ShedMetal_03_v1 ShedMetal_03_v2", "marquesina larga": "ShedMetal_02_long_nowalls ShedMetal_04 ShedMetal_E_04_covered Shed~Large Shed~with~Concrete~Wall", "caseta de obra": "PortableCabin_E_01_beige PortableCabin_E_01_checkers PortableCabin_E_01_stripes PortableCabin_E_01_white PortableCabin_E_01_yellow", "caseta chica": "PortableCabin_E_02 PortableCabin_E_02_checkers PortableCabin_E_02_stripes",
    "contenedor civil": "CargoContainer_01_20ft_blue CargoContainer_01_20ft_green CargoContainer_01_20ft_grey CargoContainer_01_20ft_red CargoContainer_02_20ft_BaltaShipping CargoContainer_02_20ft_Chernarussian CargoContainer_02_20ft_Duvanblade CargoContainer_02_20ft_ENP CargoContainer_02_20ft_Emerald CargoContainer_02_20ft_HansaAtlantic CargoContainer_02_20ft_KAL CargoContainer_02_20ft_SZD CargoContainer_02_20ft_Starline", "contenedor largo": "CargoContainer_01_40ft_blue CargoContainer_01_40ft_green CargoContainer_01_40ft_grey CargoContainer_01_40ft_red CargoContainer_01_40ft_olive", "contenedor chico": "CargoContainer_01_10ft_blue CargoContainer_01_10ft_green CargoContainer_01_10ft_grey CargoContainer_01_10ft_red",
    "coche": "lada lada_old lada_red lada_white volha volha_blue volha_old car_hatchback sedan bluecar1 Skodovka_green Skodovka_old Skodovka_purple Skodovka_red Skodovka_white", "furgón": "uazminibus1 uazminibus2 pickup", "autobús": "ikarus ikarus_b ikarus_g ikarus_s bus_city", "remolque": "Trailer Trailer_Green", "tractor": "tractor tractor_2", "camión viejo": "M923A1_wreck_static Ural4320_wreck_static", "desguace": "S105_wreck_static S1203_wreck_static UAZ452_wreck_static UAZ469_wreck_blue_static UAZ469_wreck_rusty_static M923A1_wreck_static Ural4320_wreck_static S105_wreck_static S1203_wreck_static", "compresor": "CompressorTrailerWreck_01_Gray CompressorTrailerWreck_01_Yellow",
    "palés vacíos": "Pallet_01_Pile PalletPile_Stacked_01", "cajas de madera": "CrateWooden_Stacked_01 CrateWooden_Stacked_02 CrateStacked_01 CrateStacked_02 CrateStacked_04 WoodenPalletBox_01 WoodenPalletBox_01_Wood", "cajas grandes": "CrateStack_01_grey CrateStack_01_dark CrateStacked_04 WoodenPalletBox_01_Wood", "bidones": "BarrelMetalGroup_01 PalletFuel_01 PalletFuel_Cluttered_01", "bidón suelto": "BarrelMetal_01_blue BarrelMetal_01_rust BarrelMetal_01_grey BarrelFuel_01_closed BarrelFuel_01_closed_old", "tubos": "ConcretePipe_01_Long_Pile ConcretePipe_01_Short_Pile", "tubo suelto": "ConcretePipe_01_Large ConcretePipe_01_Long ConcretePipe_01_Short", "paneles": "ConcretePanel_01_stack", "ladrillos": "BrickPile_01_Large BrickPile_02 BrickPile_01_Medium", "bobinas": "CableReelMetal_01 CableReelWooden_01 CableReelWooden_Cluttered_01", "tablas": "PlankPile_01_Medium PlankPile_01_Large", "madera empacada": "ConstructionMaterialPacked_WoodPlanks_01_US ConstructionMaterialPacked_WoodPlanks_01_USSR", "chapa empacada": "ConstructionMaterialPacked_MetalSheets_01_US ConstructionMaterialPacked_MetalSheets_01_USSR", "chapa": "MetalSheetStack_low MetalSheetStack_mid MetalSheetStack_high", "troncos": "WoodPile_01_A WoodPile_01_B",
    "ruedas": "TirePile_01_small TirePile_01_medium Tire_Stack_USSR_01 Tire_Stack_USSR_02 Tire_Stack_US_02", "chatarra": "Junk_01_pile_large Junk_01_pile_long VehicleGarbage_01_pile_large VehicleGarbagePile_01 VehicleGarbagePile_03 VehicleGarbagePile_04", "chatarra menuda": "Junk_01_pile_small Junk_01_pile_medium VehicleGarbage_01_pile_small VehicleGarbage_01_pile_medium", "desechos": "GarbageStack_01_Long GarbageStack_01_Medium GarbageStack_01_Short", "escombro": "DebrisPile_Concrete_01_Medium DebrisPile_Wood_01", "cuba de obra": "ContainerMetal_01_blue ContainerMetal_01_green ContainerMetal_01_grey ContainerMetal_01_low_blue ContainerMetal_01_low_green ContainerMetal_01_low_grey", "cuba grande": "TrashContainer_Blue ContainerMetal_01_grey", "contenedor de basura": "GarbageContainer_01",
    "cisterna tumbada": "FuelTank_02 FuelTank_02_green FuelTank_02_grey FuelTank_02_yellow", "cisterna con bomba": "FuelTank_02_Pump_green FuelTank_02_Pump_grey FuelTank_02_Pump_yellow", "depósito": "FuelTank_01 FuelTank_01_green FuelTank_01_grey FuelTank_01_orange FuelTank_01_rust", "tanque": "FuelTank_03_green FuelTank_03_grey FuelTank_03_orange", "silo": "Silo_02 Silo_02_blue_red Silo_02_red_yellow Silo_02_white", "silo chico": "Silo_01", "silo de serrín": "Sawmill_E_01_Silo Sawmill_E_01_Silo_Green", "tolva": "Hopper_E_01",
    "grava": "GravelPile_01_medium", "grava grande": "GravelPile_01_large", "arena": "SandPile_01", "generador civil": "DieselGenerator_01", "máquina de taller": "AirCompressor_01 GasWelder_01 EngineCrane_01 BenchDrill_01_set GeneratorPortable_USSR_01", "hormigonera": "ConcreteMixer_01", "carro": "PalletJack_01 SackTruck_01 Wheelbarrow_01", "bombonas": "GasTank_01_blue GasTank_01_red GasTank_01_rusty GasTank_02_blue GasTank_02_red GasTank_02_rusty", "banco de taller": "Workbench_Cluttered_USSR_01 Workbench_01", "panel de herramientas": "ToolRack_Filled Barrel_ToolRack_01", "extintores": "FireExtinguisherBox_01 FireExtinguisherBox_USSR_01", "boca de riego": "HydrantStreet_01", "armario eléctrico": "UtilityCabinet_02 ElectricityBox_04 ElectricCabinet_01", "torre de luz": "LightTower_01 LightTower_02", "chimenea": "SmokestackBrick_E_01", "chimenea alta": "SmokestackMetal_E_01 SmokestackMetal_E_01_smoking", "torre de agua": "Water~Tower~01 WaterTower_USSR_02_short", "banco civil": "BenchWooden_03 BenchWooden_01 BenchStreet_02", "mesa de merienda": "PicnicTable_01", "papelera civil": "TrashBin_01 TrashBin_02 TrashBin_03", "maceta": "ConcreteTreepot_01 FlowerpotStreet_01_rect_long FlowerpotStreet_01_round", "cono": "ConeTraffic_01_red", "valla de tráfico": "RoadBlock_01"})

MURO.update({  # lo que cierra una empresa. Largos útiles medidos entre piezas vecinas de las referencias
    "paneles": {"r": .1, "t": .15, "h": 3., "gira": 1, "p": (("ConcreteWall_01_6m_A", 5.94, 0.), ("ConcreteWall_01_6m_B", 5.94, 0.), ("ConcreteWall_01_3m", 2.94, 0.)), "fin": "ConcreteWall_01_Pole"}, "malla alta": {"r": .06, "t": .15, "h": 2.6, "gira": 0, "p": (("NetFence_03_8m", 7.98, 0.), ("NetFence_03_4m", 3.98, 0.), ("NetFence_03_2m", 1.98, 0.)), "fin": "NetFence_03_Pole"}, "malla": {"r": .06, "t": .15, "h": 2.3, "gira": 0, "p": (("NetFence_04_8m", 7.98, 0.), ("NetFence_04_4m", 3.98, 0.), ("NetFence_04_2m", 1.98, 0.)), "fin": "NetFence_04_Pole"},
    "malla verde": {"r": .05, "t": .12, "h": 1.5, "gira": 0, "p": (("NetFence_01_4m_green", 4.98, 0.), ("NetFence_01_2m_green", 2.48, 0.))}, "malla azul": {"r": .05, "t": .12, "h": 1.5, "gira": 0, "p": (("NetFence_01_4m_blue", 4.98, 0.), ("NetFence_01_2m_blue", 2.48, 0.))}, "chapa": {"r": .08, "t": .15, "h": 3.1, "gira": 0, "p": (("MetalWall_01_9m", 8.98, 0.), ("MetalWall_01_3m", 2.98, 0.))}, "chapa vieja": {"r": .06, "t": .14, "h": 2., "gira": 1, "p": (("TinWall_01_6m_A_rusty", 5.96, 0.), ("TinWall_01_6m_B_rusty", 5.96, 0.), ("TinWall_01_3m_rusty", 2.96, 0.))}, "ladrillo": {"r": .18, "t": .3, "h": 2.2, "gira": 0, "p": (("BrickWall_02_8m", 7.97, 0.), ("BrickWall_02_4m", 3.97, 0.), ("BrickWall_02_2m", 1.95, 0.))}, "obra": {"r": .05, "t": .15, "h": 1.4, "gira": 0, "p": (("NetFence_05_tall_6m_V1", 6.15, 0.), ("NetFence_05_tall_3m", 3.05, 0.))}, "quitamiedos": {"r": .06, "t": .15, "h": 1.1, "gira": 0, "p": (("CrashBarrier_E_01_6m", 5.98, -.1), ("CrashBarrier_E_01_3m", 2.98, -.1))}})
RANGO = {"paneles": 5, "ladrillo": 4, "chapa": 4, "malla alta": 3, "chapa vieja": 3, "malla": 2, "malla azul": 1, "malla verde": 1, "obra": 1, "quitamiedos": 0}          # entre dos vecinos queda una sola cerca: la del que más se cierra

FRENTE = {"Industrial complex 01": 180., "IndustrialComplex 02": 0., "Garage_02_Industrial": 0., "Large Metal Barn": 180., "Hangar Civilian": 180., "Repair Center": 180., "Garage Office": 0., "Shed with Concrete Wall": 90., "Shed Large": 0., "ShedMetal_02_short_nowalls": 0., "ShedMetal_02_long_nowalls": 0., "BoilerHouse_E_02": 0., "Office_E_06": 0., "DieselPowerPlant_01": 0., "ConcretePlant_E_01": 0., "Warehouse_01": 0., "Warehouse_01_V2": 0., "Warehouse_01_V3": 0.}
PORTONES = {"Industrial complex 01": (("portón", -7.8, -25.6, 180), ("puerta", 4.7, -18.6, 90)), "IndustrialComplex 02": (("portón", -1.6, 34., 0), ("puerta", -19.6, -7.2, 270)), "Garage_02_Industrial": (("portón", 1.6, 6.7, 0), ("portón", -4.7, 6.7, 0), ("portón", -11., 6.7, 0), ("puerta", 9.9, -5.6, 180)), "Hangar Civilian": (("portón", -5., -10.4, 180), ("portón", 5., -10.4, 180)), "Large Metal Barn": (("portón", 0., -28., 180), ("portón", 0., 21., 0)), "Repair Center": (("portón", .4, -3.5, 180),), "Garage Office": (("puerta", -2.2, 5.9, 0),), "FactoryHall_E_01": (("portón", -8., -7., 180), ("portón", 8., -7., 180)), "BoilerHouse_E_02": (("portón", 0., 12., 0),)}
HOJAS = {"paneles": (("MetalGate_01_Short", 4.31, "abre"), ("DoorSet_MetalGate_02_Short", 4.31, "abre"), ("MetalGate_01_Short", 4.31, "abre")), "ladrillo": (("MetalGate_01_Short", 4.31, "abre"), ("DoorSet_MetalGate_02_Short", 4.31, "abre")), "chapa": (("MetalWall_01_Gate", 6., "corre"),), "chapa vieja": (("TinWall_01_Gate_rusty", 5.94, "abre"), ("TinWall_01_Gate_rusty", 5.94, "corre")), "malla alta": (("NetFence_02_Gate_01", 8., "corre"),), "malla": (("NetFence_02_Gate_01", 8., "corre"),), "malla azul": (("NetFence_01_Gate_02_blue", 3.7, "abre"),), "malla verde": (("NetFence_01_Gate_02_green", 3.7, "abre"),)}          # hojas de portón por clase de cerca: las que giran quedan a lo largo del paso y las correderas, detrás de la cerca
_E = {}


def frente(n):
    """Rumbo local de la cara delantera de un edificio."""
    from .core import catalog
    f = catalog()["por_nombre"][n].get("frente"); return FRENTE[n] if n in FRENTE else float(f[0]) if f else 0.


def puertas(n):
    """Puertas y portones de un edificio en ejes propios: [(clase, x, z, rumbo hacia fuera, metros hasta el borde de su caja)]. Si no se conocen, el centro de su fachada."""
    if not _E: _E.update(json.loads((DATA / "enchufes.json").read_text("utf8")))
    B = box(n); out = []
    for c, x, z, g, *_ in PORTONES.get(n) or umbral.vanos(n) or [q for q in _E.get(n, ()) if q[0] != "entrada"]:
        D = {0: B[5] - z, 180: z - B[2], 90: B[3] - x, 270: x - B[0]}; g = round(g / 90) * 90 % 360; g = min((g, (g + 180) % 360), key=lambda q: D[q])
        if D[g] < 6.5: out.append((c, float(x), float(z), float(g), max(float(D[g]), 0.)))
    if not out: g = frente(n); d = np.array([np.sin(np.radians(g)), np.cos(np.radians(g))]); m = np.array([(B[0] + B[3]) / 2, (B[2] + B[5]) / 2]); h = np.array([B[3] - B[0], B[5] - B[2]]) / 2; q = m + d * h; out = [("portón" if min(h) > 4.5 else "puerta", *q, g % 360, 0.)]
    return out


# ---------------------------------------------------------------- la parcela
class Solar:
    """Una parcela o un trozo de ella: eje u a lo largo de la calle, v hacia dentro, en espejo la mitad de las veces. Nada se sale de ella ni pisa un paso, y todo se arrima a algo."""
    c_ = .5

    def __init__(s, F, c, g, w, d, padre=None):
        s.F, s.O, s.r = F, F["obra"], F["r"]; s.c, s.g, s.w, s.d = np.asarray(c, float), float(g) % 360, float(w), float(d); s.R = rot(s.g); s.k = 1. if s.r.random() < .5 else -1.; s.raiz = padre.raiz if padre else s
        if padre is None: s.M = np.zeros((max(int(round(d / s.c_)), 2), max(int(round(w / s.c_)), 2)), np.uint8); s.M[[0, -1]] = 1; s.M[:, [0, -1]] = 1; s.vanos = []; s.valla = s.frente = None; s.rango = s.r.random(); s.gen = ["palés vacíos"]; s.tema = ""; s.frentes = []; s.cuenta = {}

    def p(s, u, v): return s.c + s.R @ np.array([s.k * u, v])

    def a(s, q): q = (np.asarray(q, float) - s.c) @ s.R; q = q * [s.k, 1.]; return q

    def mide(s, n, y=0.): B = box(n); w, d = B[3] - B[0], B[5] - B[2]; return (w, d) if round(y / 90) % 2 == 0 else (d, w)

    def ocupa(s, f, m=.15, v=1):
        """Marca una huella en el plano de celdas de la parcela: 1 lo macizo, 2 lo que hay que dejar libre."""
        f = np.array(f, float); f[4:] += m; q = (quad(f) - s.c) @ s.R; A = np.zeros_like(s.M); cv2.fillPoly(A, [np.rint(np.c_[(q[:, 0] + s.w / 2) / s.c_ - .5, q[:, 1] / s.c_ - .5] * 16).astype(np.int32)], 1, cv2.LINE_8, 4); A = A > 0; s.M[A if v == 1 else A & (s.M == 0)] = v; v == 2 and s.M[0].__setitem__(A[1], 2)

    def claro(s, a, b, w):
        """Paso que nadie tapa, de un punto a otro en ejes de la parcela."""
        a, b = s.p(*a), s.p(*b); v = b - a; l = float(np.linalg.norm(v))
        if l < .1: return
        f = np.array([*(a + b) / 2, *(v / l), l / 2, w / 2]); s.F["claros"] = np.vstack([s.F["claros"], f]); s.raiz.ocupa(f, 0., 2)

    def via(s, a, b, w=4.6):
        """Paso de vehículos, con su rodada."""
        s.claro(a, b, w); s.O.rodadas.append((s.p(*a), s.p(*b), 4.))

    def puerta(s, u, ancho=7., hondo=9.):
        """Portón de la parcela a la calle, con sus hojas abiertas de par en par (o corridas detrás de la cerca)."""
        f = s.F["b"] - 1.; H = [q for q in HOJAS.get(s.frente, ()) if mio(q[0])] if s.F["modo"] == "polígono" and s is s.raiz else []
        if H and s.r.random() < .8:
            n, l, m = H[int(s.r.integers(len(H)))]
            for e in ([-1, 1] if m == "abre" else [int(s.r.choice([-1, 1]))]):
                q = (u + e * (ancho / 2 - .1), .36 + l / 2, 90.) if m == "abre" else (u + e * (ancho / 2 + l / 2 + .15), .36, 0.); g = s.r.uniform(-4, 1) * e if m == "abre" else 0.; j = s.pon(n, *q, tag="hoja", modo="muro", giro=g)
        s.raiz.vanos.append((float((s.p(u, 0) - s.raiz.c) @ s.raiz.R[:, 0]), ancho)); s.claro((u, -.3), (u, hondo), ancho - 1.); s.O.rodadas.append((s.p(u, -f), s.p(u, hondo), 4.))

    def era(s, m, u0=None, u1=None, v0=None, v1=None):
        """Suelo de un trozo de la parcela."""
        u0, u1, v0, v1 = -s.w / 2 if u0 is None else u0, s.w / 2 if u1 is None else u1, 0. if v0 is None else v0, s.d if v1 is None else v1; s.O.manchas.append(([s.p(u0, v0), s.p(u1, v0), s.p(u1, v1), s.p(u0, v1)], m))

    def pon(s, n, u, v, y=0., tag="", modo=None, borde=.06, cubre=False, dy=0., salvo=(), sc=1., giro=0., centro=True):
        """Una pieza (o una de su familia) por el centro de su caja."""
        n = s.O.nombre(n) if n in JUEGO else n if n and mio(n) else None
        if n is None: return None
        B = box(n); yaw = s.g + s.k * (y + giro) if s.k > 0 or centro else s.g - y; q = s.p(u, v); k = kind(n); o = q - rot(yaw) @ (np.array([(B[0] + B[3]) / 2, (B[2] + B[5]) / 2]) * sc) if centro else q; f = foot(n, *o, yaw, sc); e = (quad(f) - s.c) @ s.R
        if np.abs(e[:, 0]).max() > s.w / 2 - borde or e[:, 1].min() < borde or e[:, 1].max() > s.d - borde: return None
        if not cubre and k not in (SUELO, LOSA) and len(s.F["claros"]) and (pen(f, s.F["claros"]) > .012).any(): return None
        j = s.O.pon(n, *o, yaw, sc, tag, dy, modo or ("casa" if k == EDIFICIO else "pisa" if B[4] < 1.3 else "recto"), cubre, salvo=salvo)
        if j is not None and not cubre and s.raiz is s and k not in (SUELO, LOSA): s.ocupa(f)
        return j

    def casa(s, n, u, v, mira=180., aire=1., puerta=True, borde=.5, sin=(), modo=None):
        """Edificio por el centro de su caja, con la cara hacia «mira» (180 la calle, 0 el fondo, 90 el lado +u). Deja libre lo que hay ante sus puertas. Devuelve (índice, [(clase, u, v, rumbo)])."""
        n = s.O.nombre(n) if n in JUEGO else n
        if n is None or not mio(n): return None
        yaw = s.g + s.k * mira - frente(n); B = box(n); q = s.p(u, v); o = q - rot(yaw) @ np.array([(B[0] + B[3]) / 2, (B[2] + B[5]) / 2]); f = foot(n, *o, yaw); e = (quad(f) - s.c) @ s.R
        if np.abs(e[:, 0]).max() > s.w / 2 - borde or e[:, 1].min() < borde or e[:, 1].max() > s.d - borde or len(s.F["claros"]) and (pen(f, s.F["claros"]) > .012).any(): return None
        j = s.O.pon(n, *o, yaw, 1., "nave", 0., modo or ("casa" if kind(n) == EDIFICIO else "recto"), m=aire)
        if j is None: return None
        s.raiz.ocupa(f); P = []
        for c, x, z, g, t in puertas(n) if puerta else ():
            if c in sin: continue
            a = o + rot(yaw) @ np.array([x, z]); d = rot(yaw) @ np.array([np.sin(np.radians(g)), np.cos(np.radians(g))]); l = t + (7. if c == "portón" else 1.7); w = 4.4 if c == "portón" else 1.5; p, z_ = s.a(a), s.a(a + d); P.append((c, float(p[0]), float(p[1]), float(np.degrees(np.arctan2(*(z_ - p))) % 360)))
            k_ = np.array([*(a + d * (l / 2 + .3)), *d, l / 2, w / 2]); s.F["claros"] = np.vstack([s.F["claros"], k_]); s.raiz.ocupa(k_, 0., 2)
        return j, P

    def encaja(s, w, d, libre=2.4, detrás=.5, vueltas=(0, 90, 180, 270), azar=.16, tope=.35):
        """Busca en la parcela el hueco donde mejor se arrima un conjunto de w × d: la espalda contra una cerca o una nave y el frente despejado y comunicado con la entrada. Devuelve ese trozo como una parcela nueva, o None."""
        A = s.raiz; c = A.c_; M = A.M; nv, nu = M.shape; p = int(np.ceil(max(libre, 1.) / c)) + 1; suma = lambda m: np.pad(np.pad(m, p, constant_values=1).astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0))); I0, I1 = suma(M > 0), suma(M == 1); C = []
        for y in vueltas:
            a, b = (w, d) if y % 180 == 0 else (d, w); na, nb = int(np.ceil(a / c)), int(np.ceil(b / c))
            if na > nu - 2 or nb > nv - 2: continue
            i, j = np.arange(1, nv - nb)[:, None] + p, np.arange(1, nu - na)[None] + p; S = lambda i0, i1, j0, j1, I=I1: I[i1, j1] - I[i0, j1] - I[i1, j0] + I[i0, j0]; ok = S(i, i + nb, j, j + na, I0) == 0
            if not ok.any(): continue
            nl = int(round(libre / c)); T = {"b": S(i - nl, i, j, j + na) / (nl * na), "a": S(i + nb, i + nb + nl, j, j + na) / (nl * na), "i": S(i, i + nb, j - nl, j) / (nl * nb), "d": S(i, i + nb, j + na, j + na + nl) / (nl * nb)}; t = {"b": S(i - 2, i, j, j + na) / (2 * na), "a": S(i + nb, i + nb + 2, j, j + na) / (2 * na), "i": S(i, i + nb, j - 2, j) / (2 * nb), "d": S(i, i + nb, j + na, j + na + 2) / (2 * nb)}
            de, tr, l1, l2 = {0: "baid", 180: "abid", 90: "idba", 270: "diba"}[y]; e = 1.1 * t[tr] + .3 * (t[l1] + t[l2]) - 1.3 * T[de] + s.r.uniform(0, azar, ok.shape); e = np.where(ok & (t[tr] >= detrás) & (T[de] <= tope), e, -9.)
            for h in np.argsort(-e.ravel())[:3]:
                if e.ravel()[h] > -5: m, n = divmod(int(h), e.shape[1]); C.append((float(e.ravel()[h]), y, m + 1, n + 1, na, nb))
        for _, y, i, j, na, nb in sorted(C, reverse=True)[:7]:
            u0, v0 = j * c - A.w / 2, i * c; a, b = na * c, nb * c; q, fr = {0: ((u0 + a / 2, v0), (0, -1)), 180: ((u0 + a / 2, v0 + b), (0, 1)), 90: ((u0, v0 + b / 2), (-1, 0)), 270: ((u0 + a, v0 + b / 2), (1, 0))}[y]; q, fr = np.array(q), np.array(fr, float); N = M.copy(); N[i:i + nb, j:j + na] = 1; f = q + fr * min(libre * .6, 1.4)
            if not A.sirve(N, [*A.frentes, f]): continue
            M[i:i + nb, j:j + na] = 1; A.frentes.append(f); return Solar(s.F, A.c + A.R @ q, A.g + y, w, d, s)
        return None

    def sirve(s, N, P, a=.7):
        """¿Se llega andando desde la entrada a todos esos sitios?"""
        if not s.vanos: return True
        L = nd.label(nd.distance_transform_edt(np.pad(N != 1, 1))[1:-1, 1:-1] * s.c_ > a)[0]; ij = lambda q: (int(np.clip(q[1] / s.c_, 0, N.shape[0] - 1)), int(np.clip((q[0] + s.w / 2) / s.c_, 0, N.shape[1] - 1)))
        def en(q, r=3): i, j = ij(q); w = L[max(i - r, 0):i + r + 1, max(j - r, 0):j + r + 1]; return set(w[w > 0].tolist())
        G = set().union(*[en((u, 3.), 5) for u, _ in s.vanos]) if s.entrada_libre is None else s.entrada_libre
        return True if not G else all(en(q) & G for q in P)

    entrada_libre = None

    def libre(s): return float((s.raiz.M != 1).mean())


# ---------------------------------------------------------------- conjuntos: lo que llena un patio
FILAS = {  # en batería: familia, de cuántas a cuántas, hueco, alturas, plazas ocupadas, suelo
    "contenedores": ("contenedor civil", 2, 6, .28, 3, .96, None), "contenedores largos": ("contenedor largo", 2, 5, .28, 3, .96, None), "contenedores chicos": ("contenedor chico", 2, 4, .3, 2, 1., None), "coches": ("coche", 3, 9, 1., 1, .62, "asfalto"), "furgones": ("furgón", 2, 4, 1.1, 1, .8, "asfalto"), "remolques": ("remolque", 2, 4, .8, 1, .92, None), "autobuses": ("autobús", 2, 5, .9, 1, .9, "asfalto"), "camiones": ("camión viejo", 1, 3, 1.1, 1, 1., None), "tractores": ("tractor", 1, 3, 1., 1, 1., None), "cisternas": ("cisterna tumbada", 1, 3, 1.2, 1, 1., "hormigón"), "depósitos": ("depósito", 2, 4, .7, 1, 1., "hormigón"), "silos": ("silo", 2, 6, .5, 1, 1., "hormigón"), "silos chicos": ("silo chico", 2, 3, .7, 1, 1., "hormigón"), "troncos": ("troncos", 2, 7, .35, 1, .94, "tierra"),
    "cubas": ("cuba de obra", 2, 4, .5, 1, 1., None), "cuba grande": ("cuba grande", 1, 2, .6, 1, 1., None), "desguace": ("desguace", 3, 8, .6, 1, .93, "tierra"), "chatarra": ("chatarra", 1, 3, .4, 1, 1., "tierra"), "compresores": ("compresor", 1, 2, .8, 1, 1., None), "tolvas": ("tolva", 1, 2, 1., 1, 1., "hormigón"), "generador": ("generador civil", 1, 2, 1., 1, 1., "hormigón"), "torre de luz": ("torre de luz", 1, 1, .4, 1, 1., None), "basura": ("contenedor de basura", 2, 4, .25, 1, 1., None), "escombro": ("escombro", 1, 1, .5, 1, 1., "tierra"), "desechos": ("desechos", 1, 2, .5, 1, 1., "tierra")}
RINCÓN = (("bidón suelto", "bidón suelto", "bidón suelto", "bidón suelto"), ("palés vacíos", "bidón suelto", "carro"), ("palés vacíos", "palés vacíos"), ("contenedor de basura", "papelera civil", "desechos"), ("ruedas", "bidón suelto"), ("bombonas", "bombonas", "bombonas", "extintores"), ("cajas de madera", "carro", "palés vacíos"), ("bobinas", "bidón suelto"), ("banco de taller", "panel de herramientas", "bidón suelto"), ("cajas grandes", "cajas de madera"), ("armario eléctrico", "extintores"), ("máquina de taller", "bombonas", "bidón suelto"))


def batería(S, q, q0=None):
    """Varias piezas iguales en paralelo, la mercancía apilada si se deja."""
    f, k0, k1, h, alto, lleno, suelo = FILAS[q]; r = S.r
    if S.O.nombre(f) is None: return False
    lote = S.O.nombre(f); N = [lote if r.random() < .6 or f in ("silo", "tanque", "cisterna tumbada", "depósito", "tolva") else S.O.nombre(f) for _ in range(int(r.integers(k0, k1 + 1)) if q0 is None else q0)]
    while N:
        G = [0. if S.mide(n)[1] >= S.mide(n)[0] or f in ("silo", "tanque", "depósito", "tolva") else 90. for n in N]; A = [S.mide(n, g) for n, g in zip(N, G)]; w = sum(a for a, _ in A) + h * (len(N) + 1); d = max(b for _, b in A) + .5; T = S.encaja(w, d, libre=2.2 if d < 4 else 3.4)
        if T: break
        N = N[:-1] if len(N) > k0 else []
    if not N: return False
    if suelo: T.era(suelo)
    u = -w / 2 + h; pico = r.uniform(0, len(N) - 1)
    for i, (n, g, (a, b)) in enumerate(zip(N, G, A)):
        c = u + a / 2; u += a + h
        if r.random() > lleno: continue
        v = T.d - b / 2 - .2 - (r.uniform(0, .25) if alto == 1 else abs(r.normal(0, .06))); g += 180. * (r.random() < .5); j = T.pon(n, c, v, g, "acopio" if alto == 1 else "contenedor", "recto" if box(n)[4] > 1.3 else None, giro=r.normal(0, 1.2 if alto == 1 else .25))
        if j is None or alto == 1: continue
        for e in range(1, alto):
            if r.random() > .7 - .15 * abs(i - pico) - .34 * (e - 1): break
            m = n if r.random() < .55 else S.O.nombre(f); T.pon(m, c + r.normal(0, .03), v, g, "encima", "recto", cubre=True, dy=2.61 * e) if S.mide(m, g) == (a, b) or abs(S.mide(m, g)[0] - a) < .15 else None
    return True


def acopio(S, fam=None, w=None, d=None):
    """Un género en filas, con calle por la que cabe una carretilla."""
    r = S.r; fam = fam or str(r.choice(S.raiz.gen)); n = S.O.nombre(fam)
    if n is None: return False
    a, b = S.mide(n); y = 0. if a >= b or r.random() < .3 else 90.; a, b = S.mide(n, y); g, h = r.uniform(.22, .5), r.uniform(.3, .6)
    for w_, d_ in ((w, d),) if w else ((r.uniform(9, 15), r.uniform(5, 9)), (r.uniform(6, 9), r.uniform(4, 6)), (r.uniform(3.5, 6), r.uniform(2.6, 4)), (a + .5, b + .5)):
        nu, nv = max(int((w_ - .2 + g) // (a + g)), 1), max(int((d_ - .2 + h) // (b + h)), 1); nu, nv = min(nu, 8), min(nv, 5); calle = 1.5 if nv > 2 else 0.; T = S.encaja(nu * (a + g) - g + .3, nv * (b + h) - h + .3 + calle, libre=2.6)
        if T: break
    else: return False
    for j in range(nv):
        for i in range(nu):
            if (j == 0 or i in (0, nu - 1)) and r.random() < .16: continue
            m = n if r.random() < .84 else S.O.nombre(fam); m = m if np.allclose(S.mide(m, y), (a, b), atol=.35) else n; T.pon(m, (i - (nu - 1) / 2) * (a + g) + r.normal(0, .05), T.d - .15 - b / 2 - j * (b + h) - (calle if j >= 2 else 0.), y + 180. * (r.random() < .5), "acopio", borde=.0, giro=r.normal(0, 1.4))
    return True


def rincón(S):
    """Lo menudo que se junta al pie de un muro: siempre varias cosas de lo mismo."""
    r = S.r; Q = RINCÓN[int(r.integers(len(RINCÓN)))]; w = r.uniform(2., 3.8); T = S.encaja(w, r.uniform(1.2, 1.9), libre=1.5, detrás=.6)
    if not T: return False
    u = -w / 2 + .1
    for f in Q:
        n = S.O.nombre(f)
        if n is None: continue
        y = 0. if S.mide(n)[0] >= S.mide(n)[1] else 90.; a, b = S.mide(n, y)
        if u + a > w / 2 or b > T.d: continue
        T.pon(n, u + a / 2 + .04, T.d - b / 2 - r.uniform(.05, .25), y + 180. * (r.random() < .5), "menudo", borde=0., giro=r.normal(0, 7)); u += a + r.uniform(.06, .3)
    return True


def bajo(T, j, n, u, v, y, ya, **k):
    """Mercancía bajo una marquesina: no choca con ella, pero sí entre sí."""
    n = T.O.nombre(n) if n in JUEGO else n
    if n is None: return None
    a, b = T.mide(n, y)
    if any(abs(u - q[0]) < (a + q[2]) / 2 + .1 and abs(v - q[1]) < (b + q[3]) / 2 + .1 for q in ya) or abs(u) + a / 2 > T.w / 2 - .7 or v - b / 2 < .7 or v + b / 2 > T.d - .7: return None
    ya.append((u, v, a, b)); return T.pon(n, u, v, y, "", cubre=True, giro=T.r.normal(0, 1.5), **k)


def marquesina(S, fam="marquesina", gen=None):
    """Cubierta abierta con lo que no puede mojarse, en tandas."""
    r = S.r; n = S.O.nombre(fam)
    if n is None: return False
    a, b = S.mide(n); y0 = 0. if a >= b else 90.; a, b = S.mide(n, y0); T = S.encaja(a + 1., b + .8, libre=4.5)
    if not T: return False
    e = T.casa(n, 0., T.d / 2, (180. if y0 == 0 or n in FRENTE and FRENTE[n] == 90. else 90.), puerta=False, borde=.05)
    if e is None: return False
    T.era("hormigón" if r.random() < .6 else "tierra"); ya = []; gen = gen or S.raiz.gen; u = -a / 2 + r.uniform(1., 2.)
    while u < a / 2 - 1.5:                                     # de lado a lado, una tanda de cada género
        f = str(r.choice([*gen, "palés vacíos", "bidones", "máquina de taller"])); m = S.O.nombre(f)
        if m is None: u += .4; continue
        y = 0. if S.mide(m)[0] <= S.mide(m)[1] else 90.; w, d = S.mide(m, y); k = int(r.integers(1, 4))
        for i in range(k):
            for z in range(max(1, int((b - 2.) // (d + .4)))):
                if r.random() < .86: bajo(T, e[0], m, u + w / 2, T.d - .9 - d / 2 - z * (d + .4), y + 180. * (r.random() < .5), ya)
            u += w + .3
        u += r.uniform(.7, 2.2)
    return True


def taller(S):
    """Taller al aire: un cobertizo con banco, soldador y compresor, y lo que están arreglando."""
    r = S.r; n = S.O.nombre("marquesina")
    if n is None or S.mide(n)[0] > 17: return False
    a, b = S.mide(n); T = S.encaja(a + .8, b + .6, libre=5.)
    if not T: return False
    e = T.casa(n, 0., T.d / 2, 180., puerta=False, borde=.05)
    if e is None: return False
    T.era("hormigón"); ya = []; u = -a / 2 + 1.
    for f in ("banco de taller", "panel de herramientas", "máquina de taller", "banco de taller", "bombonas", "bombonas", "máquina de taller", "ruedas", "bidón suelto", "bidón suelto"):
        m = S.O.nombre(f)
        if m is None or r.random() < .12: continue
        y = 0. if S.mide(m)[0] >= S.mide(m)[1] else 90.; w, d = S.mide(m, y); bajo(T, e[0], m, u + w / 2, T.d - .8 - d / 2, y, ya); u += w + r.uniform(.15, .7)
        if u > a / 2 - 1.: break
    for i in range(int(a // 5.5)): bajo(T, e[0], "coche" if r.random() < .6 else "desguace", -a / 2 + 2.6 + 4.2 * i, T.d - b / 2 - 1.2, 0. if r.random() < .8 else 12., ya) if b > 7 else None
    return True


def caseta(S):
    """Caseta prefabricada con lo que siempre tiene en la puerta."""
    r = S.r; n = S.O.nombre("caseta de obra" if r.random() < .7 else "caseta chica")
    if n is None: return False
    a, b = S.mide(n); T = S.encaja(a + 2.8, b + 1.9, libre=2.)
    if not T: return False
    s = -1. if r.random() < .5 else 1.; e = T.casa(n, -s * 1.2, T.d - b / 2 - .15, 180., puerta=False, borde=.03)
    if e is None: return False
    T.era("hormigón"); [T.pon(f, s * (a / 2 + .2) + du, v, y, "menudo", borde=0.) for f, du, v, y in (("banco civil", 0., T.d - 2.2, 90.), ("papelera civil", 0., 1.2, 0.), ("extintores", s * .1, T.d - .6, 0.), ("maceta", -s * (a + 1.), .9, 0.)) if r.random() < .75]; return True


def bahías(S, k=None, fam=("grava", "arena")):
    """Muros en ele de hormigón que separan áridos: un montón por bahía, cada una abierta hacia el patio."""
    if not mio("SilageWall_01_5m"): return False
    r = S.r
    for k in ([k] if k else [4, 3, 2, 1]):
        w = k * 10. + .6; T = S.encaja(w, 11.2, libre=7.)
        if T: break
    else: return False
    I = []; T.era("tierra"); m = "SilageWall_01_5m"
    def pared(u, v, y):
        q = T.p(u, v); yaw = T.g + (y if T.k > 0 else 180. - y) ; f = foot(m, *q, yaw); j = T.O.pon(m, *q, yaw, 1., "bahía", 0., "muro", f=f, k=CERCA, salvo=I); I.append(j) if j is not None else None
    T.k = 1.                                                  # una pieza en ele no admite espejo
    for i in range(2 * k): pared(-w / 2 + .3 + 5. * i, T.d - .25, 0.)          # el fondo: la cara lisa mira afuera y el pie queda bajo el montón
    for i in range(k + 1): u = -w / 2 + .3 + 10. * i; [pared(u, T.d - .3 - 5. * h, 90.) if i == k else pared(u, T.d - 5.3 - 5. * h, 270.) for h in range(2)]          # el pie de cada muro, bajo su propio montón
    f = str(r.choice(fam))
    for i in range(k):
        if r.random() < .12: continue
        f = f if r.random() < .35 else str(r.choice(fam)); n = S.O.nombre(f)
        if n is None: continue
        a, b = S.mide(n); sc = float(np.clip(min(8.6 / a, 7.6 / b) * r.uniform(.8, 1.02), .7, 1.25)); T.pon(n, -w / 2 + 5.3 + 10. * i + r.normal(0, .3), T.d - 1.2 - b * sc / 2, 180. * (r.random() < .5), "montón", "pisa", cubre=False, salvo=I, sc=sc, dy=-.06)
    return True


def transformador(S):
    """Caseta de transformación con su cerca y su cartel."""
    n = "TransformerSubstation_01_white" if S.r.random() < .4 and mio("TransformerSubstation_01_white") else "TransformerSubstation_01"
    if not mio(n): return False
    T = S.encaja(7.4, 7.2, libre=2.)
    if not T: return False
    T.era("grava"); return T.casa(n, 0., T.d - 3.3, 180., borde=.1) is not None


def jardín(S):
    """El trozo verde de una empresa cuidada: césped, un árbol o dos, banco y papelera."""
    r = S.r; T = S.encaja(r.uniform(7, 14), r.uniform(5, 8), libre=1.6, detrás=.3)
    if not T: return False
    T.era("hierba"); [S.F["arboles"].append((*T.p(u, T.d * r.uniform(.45, .7)), "calle")) for u in np.arange(-T.w / 2 + 2.6, T.w / 2 - 2., r.uniform(4.6, 6.5))]; [T.pon("banco civil", u, .8, 180., "menudo") for u in np.arange(-T.w / 2 + 1.8, T.w / 2 - 1., 4.) if r.random() < .7]; T.pon("papelera civil", T.w / 2 - .6, .7, 0., "menudo"); return True


def merienda(S):
    """Donde se come al mediodía."""
    r = S.r; T = S.encaja(r.uniform(5, 8), 3.4, libre=1.5, detrás=.4)
    if not T: return False
    T.era("grava"); [T.pon("mesa de merienda", u, T.d / 2 + r.normal(0, .2), r.choice([0., 90.]), "menudo", giro=r.normal(0, 6)) for u in np.arange(-T.w / 2 + 1.5, T.w / 2 - 1., 2.9)]; T.pon("papelera civil", T.w / 2 - .4, T.d - .5, 0., "menudo", borde=0.); return True


def conducción(S):
    """Tubería de planta pegada a una linde, con su remate en cada punta y a veces los respiraderos."""
    r = S.r; P = "ProductPipeline_USSR_01_"
    if not mio(P + "low_8m"): return False
    for k in range(int(r.integers(2, 6)), 1, -1):
        T = S.encaja(8. * k + 5.5, 1.9 if r.random() < .5 else 3.7, libre=1.4, detrás=.5)
        if T: break
    else: return False
    for v in ((T.d - 1.) , T.d - 2.8)[:1 if T.d < 3 else 2]: tubería(T, (.1 - T.w / 2, v), (T.w / 2 - .1, v))
    return True


CONJUNTO = {"tubería": conducción, "acopio": acopio, "rincón": rincón, "marquesina": marquesina, "marquesina larga": lambda S: marquesina(S, "marquesina larga"), "taller": taller, "caseta": caseta, "bahías": bahías, "transformador": transformador, "jardín": jardín, "merienda": merienda}


def llena(S, P, queda=.42, q=1.):
    """Reparte conjuntos por el patio, de mayor a menor, hasta dejar solo el sitio de maniobrar; luego, lo menudo por los rincones."""
    r = S.r; n = list(P); p = np.array([P[k] for k in n], float); fallos = 0; hechos = {}
    while S.libre() > queda and fallos < 7 and len(n):
        k = n[int(r.choice(len(n), p=p / p.sum()))]; ok = CONJUNTO[k](S) if k in CONJUNTO else batería(S, k)
        if ok: hechos[k] = hechos.get(k, 0) + 1; p[n.index(k)] *= .45 if k != "acopio" else .8
        else: fallos += 1; p[n.index(k)] *= .4
    for _ in range(int(q * r.uniform(.7, 1.3) * S.w * S.d / 190.)): rincón(S)
    S.cuenta = {**S.cuenta, **hechos}; return hechos


# ---------------------------------------------------------------- lo que hace cada empresa
def nave(S, fam, patio=11., lado=8.5, suelo="hormigón"):
    """La nave que mejor llena la parcela: al fondo mirando a la calle o contra una linde mirando al patio. El portón de la calle se abre donde un camión llega derecho."""
    r, W, D = S.r, S.w, S.d; C = []
    for n in piezas(fam, "civil"):
        for m in (180., 90.):
            w, d = S.mide(n, m - frente(n))
            if W - w < 1.4 or D - d < 1.3 or m == 180. and D - d < patio or m == 90. and W - w < lado: continue
            C.append((min(w * d / (W * D), .55) + r.uniform(0, .25) + (.12 if m == 180. else 0.), n, m, w, d))
    for _, n, m, w, d in sorted(C, key=lambda q: -q[0])[:5]:
        e = None; v = D - d / 2 - .65; m0 = W / 2 - w / 2 - .6
        for u in [-m0, m0, 0.] if m == 180. and (r.random() < .75 or m0 < 4.) else [0., -m0, m0] if m == 180. else [-m0]:
            e = S.casa(n, u, v, m)
            if e: break
        if not e: continue
        G = [q for q in e[1] if q[0] == "portón" and abs((q[3] - m + 180) % 360 - 180) < 50] or [("portón", u, v - d / 2, m) if m == 180. else ("portón", u + w / 2, v, m)]
        if m == 180.: ug = float(np.clip(G[int(r.integers(len(G)))][1], -W / 2 + 4.2, W / 2 - 4.2)); S.puerta(ug); S.via((ug, 0.), (ug, G[0][2] - 1.)); S.era(suelo, max(u - w / 2, -W / 2), min(u + w / 2, W / 2), max(v - d / 2 - 9., 0.), v - d / 2)
        else: ug = float(np.clip((u + w / 2 + W / 2) / 2, -W / 2 + 4.2, W / 2 - 4.2)); S.puerta(ug); vg = G[0][2]; S.via((ug, 0.), (ug, min(vg + 2., D - 2.5))); S.via((ug, vg), (u + w / 2, vg)); S.era(suelo, u + w / 2, min(u + w / 2 + 9., W / 2), v - d / 2, min(v + d / 2, D))
        return {"n": n, "u": u, "v": v, "w": w, "d": d, "m": m, "ug": ug, "G": G}
    return None


def almacén(S): return nave(S, "nave de almacén") or nave(S, "nave mediana")


def fábrica(S):
    """Nave grande, sala de calderas, chimenea y la tubería que las une."""
    N = nave(S, "gran nave", 13.) or nave(S, "nave de ladrillo", 12.)
    if not N: return None
    r = S.r; T = S.encaja(34.6, 20.8, libre=4., detrás=.45)
    if T and T.casa("BoilerHouse_E_02", 0., T.d / 2, 180., borde=.05, sin=("puerta",)): S.cuenta["calderas"] = 1
    for f, k in (("chimenea" if r.random() < .7 else "chimenea alta", 1), ("torre de agua", int(r.random() < .5))):
        for _ in range(k):
            n = S.O.nombre(f)
            if n: a, b = S.mide(n); T = S.encaja(a + .8, b + .8, libre=1.5); T and T.pon(n, 0., T.d / 2, 0., "torre", "recto")
    return N


def gran_nave(S): return nave(S, "nave de ladrillo", 12.) or nave(S, "nave mediana")


def talleres(S):
    """Dos o tres talleres en escuadra con el patio lleno de lo que espera arreglo."""
    r = S.r; N = nave(S, "taller", 10., 9.)
    if not N: return None
    for f in r.permutation(["taller chico", "nave chica", "taller chico"])[:int(r.integers(1, 3))]:
        n = S.O.nombre(str(f))
        if n is None: continue
        a, b = S.mide(n, 180. - frente(n)); T = S.encaja(a + .3, b + .3, libre=7.); T and T.casa(n, 0., T.d / 2, 180., borde=.03)
    return N


def tanques(S):
    """Parque de combustible: tanques grandes en su cubeto, tubería al cargadero y bombas."""
    r, W, D = S.r, S.w, S.d; n = S.O.nombre("tanque")
    if n is None: return None
    a, b = S.mide(n); k = max(1, min(int((W - 7.8) // (a + 3.2)), 4)); m = 2 if D > 2 * (b + 3.4) + 22. and r.random() < .6 else 1; p = (W - 5.) / k if k > 1 else 0.; p = min(p, a + 6.); bw = k * p if k > 1 else a + 4.; bw = max(bw, a + 4.); u0 = max(W / 2 - bw / 2 - 1.6, 0.) * (1 if r.random() < .5 else -1) * (r.random() < .7); v0 = D - 1.6 - m * (b + 3.)
    ug = float(np.clip(u0, -W / 2 + 5., W / 2 - 5.)); S.puerta(ug, 7.5); S.via((ug, 0.), (ug, v0 - 3.)); S.era("hormigón", u0 - bw / 2, u0 + bw / 2, v0, D - 1.6)
    for j in range(m):
        for i in range(k): S.pon(n, u0 + (i - (k - 1) / 2) * p, v0 + (b + 3.) * (j + .5), 180. * (r.random() < .5), "tanque", "recto")
    Q = [(u0 - bw / 2, v0), (u0 - bw / 2, D - 1.6), (u0 + bw / 2, D - 1.6), (u0 + bw / 2, v0)]; S.F["pretiles"].append((S, Q, "quitamiedos")); z = v0 - 1.6
    for q0, q1 in zip(Q, Q[1:]): c0, c1 = S.p(*q0), S.p(*q1); S.ocupa(np.array([*(c0 + c1) / 2, *uno(c1 - c0), np.linalg.norm(c1 - c0) / 2, .3]))
    x0, x1 = u0 - bw / 2 + 1., u0 + bw / 2 - 1.; tubería(S, (x0, z), (x1, z), "low", hueco=(ug, 6.))
    for f in ("cisterna con bomba", "cisterna con bomba"):
        q = S.O.nombre(f)
        if q: a_, b_ = S.mide(q); T = S.encaja(a_ + .6, b_ + .8, libre=4.); T and (T.era("hormigón"), T.pon(q, 0., T.d / 2, 0., "tanque", "recto"))
    cargadero(S); return {"ug": ug}


def tubería(S, a, b, alto="low", hueco=None):
    """Tubería sobre apoyos entre dos puntos alineados con la parcela; donde cruza un paso, sube y lo salva. Medidas de empalme sacadas de las referencias."""
    P = "ProductPipeline_USSR_01_"
    if not mio(P + "low_8m"): return 0
    a, b = np.array(a, float), np.array(b, float); L = float(np.linalg.norm(b - a)); v = (b - a) / L; n = int((L - 5.2) // 8.)          # los remates sobresalen 3,6 m por delante y 1,6 por detrás
    if n < 1: return 0
    x0 = 3.6 + (L - 5.2 - 8. * n) / 2; k = 0; I = []; corte = lambda x: hueco and abs((a + v * (x + 4.))[0] - hueco[0]) < hueco[1] / 2 + 7.4
    def p(m, x, g=0.):
        q = S.p(*(a + v * x)); w = S.p(*(a + v * (x + 1.))) - q; yaw = float(np.degrees(np.arctan2(-w[1], w[0]))) + g; j = S.O.pon(P + m, *q, yaw, 1., "tubería", 0., "muro", salvo=I); I.append(j) if j is not None else None; return j is not None
    for i in range(n):
        x = x0 + 8. * i
        if corte(x): continue          # el paso se deja abierto: la tubería se entierra a un lado y a otro
        k += p("low_8m", x)
        if i == 0 or corte(x - 8.): p("end", x - 2.5)
        if i == n - 1 or corte(x + 8.): p("end", x + 8.5, 180.)
    return k


def cargadero(S):
    """Isla de carga bajo cubierta: se entra por un lado y se sale por el otro."""
    n = next((q for q in ("FuelStorage_E_01_roof_V1", "FuelStorage_E_01_roof_V1_yellow") if mio(q)), None)
    if n is None or not mio("FuelStorage_E_01_V1"): return False
    a, b = S.mide(n); T = S.encaja(a + .4, b + .4, libre=4.)
    if not T: return False
    T.era("hormigón"); ya = []; j = T.pon(n, 0., T.d / 2, 0., "", "recto", cubre=True); [T.pon("FuelStorage_E_01_V1" if S.r.random() < .5 else "FuelStorage_E_01_V2", 0., T.d / 2, 0., "tanque", "recto")]; return j is not None


def cisternas(S):
    """Almacén de carburantes al por menor: depósitos en fila, surtidores y oficina."""
    r = S.r; ug = r.uniform(-.3, .3) * S.w; S.puerta(ug, 7.); S.via((ug, 0.), (ug, S.d * .62)); cargadero(S); batería(S, "cisternas"); batería(S, "depósitos"); batería(S, "cisternas"); caseta(S); return {"ug": ug}


def silos(S):
    """Almacén de grano: baterías de silos, tolva de descarga, cinta portátil y nave."""
    r = S.r; N = nave(S, "nave agrícola", 13., 12.) if S.w > 44 and S.d > 40 else None
    if not N: ug = r.uniform(-.25, .25) * S.w; S.puerta(ug, 7.); S.via((ug, 0.), (ug, S.d * .6)); N = {"ug": ug}
    batería(S, "silos", int(r.integers(4, 7))); batería(S, "silos", int(r.integers(3, 6))); batería(S, "tolvas"); n = "ConveyorPortable_E_01"
    if mio(n): a, b = S.mide(n); T = S.encaja(a + 1., b + .4, libre=2.); T and T.pon(n, 0., T.d / 2, 0., "máquina", "recto")
    return N


def hormigonera(S):
    """Planta de hormigón entre bahías de árido, con sus silos de cemento."""
    r = S.r; n = "ConcretePlant_E_01"
    if not mio(n): return None
    w, d = S.mide(n); u = (S.w / 2 - w / 2 - 3.5) * r.uniform(-.6, .6); v = S.d - d / 2 - r.uniform(2., 5.); e = S.casa(n, u, v, 180., puerta=False)
    if not e: return None
    ug = float(np.clip(u, -S.w / 2 + 5, S.w / 2 - 5)); S.puerta(ug, 7.5); S.via((ug, 0.), (ug, v - d / 2 - .5), 6.); S.era("hormigón", u - w / 2 - 3., u + w / 2 + 3., v - d / 2 - 8., v); bahías(S, None if S.w > 45 else 2); batería(S, "silos chicos"); batería(S, "silos", 2); return {"ug": ug}


def áridos(S):
    """Cantera de clasificación: bahías a los lados, tolva y cinta que sube el material."""
    r = S.r; ug = r.uniform(-.2, .2) * S.w; S.puerta(ug, 7.5); S.via((ug, 0.), (ug, S.d * .7), 6.); báscula(S, ug); cinta(S); bahías(S); bahías(S, fam=("grava",)); batería(S, "tolvas"); return {"ug": ug}


def cinta(S, largo=None):
    """Cinta transportadora: arranca a ras de suelo, sube en dos tramos y descarga en alto. Encajes medidos en las referencias."""
    P = "ConveyorBeltWooden_01_10m_"
    if not mio(P + "V1"): return False
    r = S.r; k = int(r.integers(0, 2)); L = 9.75 + 10. + 4.8 + 10. * k; T = S.encaja(L + 2., 3.2, libre=2.5, detrás=.3)
    if not T: return False
    I = []; x = -L / 2 + 5.
    def p(m, x, dy=0.):
        q = T.p(x, T.d / 2); w = T.p(x + 1., T.d / 2) - q; j = T.O.pon(P + m, *q, float(np.degrees(np.arctan2(-w[1], w[0]))), 1., "cinta", dy, "recto", salvo=I); I.append(j) if j is not None else None
    p("V1", x); p("incline", x + 9.8); p("incline", x + 14.6, 2.5); [p("raised", x + 24.6 + 10. * i) for i in range(k)]; T.era("tierra"); n = S.O.nombre("grava")
    if n: T.O.pon(n, *T.p(L / 2 - .5, T.d / 2), T.g, r.uniform(.5, .7), "", 0., "pisa", True, centro=True)
    return True


def báscula(S, u):
    """La báscula, junto al camino de entrada: el camión se sube, y desde la caseta se apunta."""
    if not mio("WeightStation_01_platform") or S.d < 34: return False
    s = 1. if u < 0 else -1.; v = 15.5
    if S.pon("WeightStation_01_platform", u + s * 6.2, v, 0., "báscula", "casa", cubre=False) is None: return False
    S.pon("WeightStation_01", u + s * 13., v + 1., 90. if s < 0 else 270., "nave"); return True


def carbón(S):
    """Silo de carbón con torre de carga, cintas y montones."""
    r = S.r; n = "CoalSilo_USSR_01"
    if not mio(n) or S.w < 54: return None
    w, d = S.mide(n); v = S.d - d / 2 - 3.; u = r.uniform(-.5, .5) * (S.w - w - 4.)
    if S.pon(n, u, v, 0., "torre", "recto") is None: return None
    ug = r.uniform(-.3, .3) * S.w; S.puerta(ug, 7.5); S.via((ug, 0.), (ug, v - d / 2 - 1.), 6.); cinta(S); T = S.encaja(16., 9.4, libre=4.); T and T.pon("CoalLoader_01_tower", 0., T.d / 2, 0., "torre", "recto"); bahías(S, fam=("grava",)); return {"ug": ug}


def contenedores(S):
    """Terminal de contenedores: manzanas bajo la grúa pórtico, calle de camiones a un lado y remolques esperando."""
    r, W, D = S.r, S.w, S.d; gr = "GantryCrane_E_01"; ug = float(r.choice([-1, 1])) * (W / 2 - 5.5) if W < 60 else r.uniform(-.15, .15) * W; S.puerta(ug, 7.5); S.via((ug, 0.), (ug, D - 3.), 6.)
    s = -1. if ug > 0 else 1.; libre_ = [(-W / 2 + .8, ug - 3.6), (ug + 3.6, W / 2 - .8)]; bloque = max(libre_, key=lambda q: q[1] - q[0]); a, b = bloque; fam = "contenedor largo" if r.random() < .4 and D > 44 else "contenedor civil"; n = S.O.nombre(fam)
    if n is None: return None
    l = S.mide(n)[1] + .5; c = (a + b) / 2; pórtico = b - a > 14.6 and mio(gr); an = min(b - a, 10.4 if pórtico else 19.8); k = int((an - 1.) // 2.72); f = int((D - 13.) // l); u0 = c - (k - 1) * 1.36; calle = int(r.integers(1, max(f, 2)))
    if pórtico:                                                # el pórtico cabalga la manzana sobre sus carriles, a cinco metros y medio del eje; por los lados vuela otros seis
        for x in (c - 5.5, c + 5.5): [S.O.pon("HarborRail_01_8m", *S.p(x, 9. + 8. * i), S.g + 90., 1., "carril", .012, "recto", True) for i in range(int((D - 12.) // 8.))] if mio("HarborRail_01_8m") else None; S.claro((x, 8.), (x, D - 3.), 1.2)
        v = r.uniform(16., max(D - 14., 17.)); S.O.pon(gr, *S.p(c, v), S.g, 1., "", 0., "recto", True, centro=True); S.cuenta["pórtico"] = 1
    for j in range(f):
        v = D - 1.6 - l / 2 - j * l - (4.6 if j >= calle else 0.); lote = S.O.nombre(fam)
        if v - l / 2 < 7.5: break
        pico = r.uniform(0, max(k - 1, 1))
        for i in range(k):
            if r.random() < .1 + .25 * (j >= f - 2): continue
            m = lote if r.random() < .5 else S.O.nombre(fam); y = 180. * (r.random() < .5); u = u0 + 2.72 * i
            if S.pon(m, u + r.normal(0, .03), v + r.normal(0, .05), y, "contenedor", "recto") is None: continue
            for h in range(1, 3):
                if r.random() > .72 - .1 * abs(i - pico) - .3 * (h - 1): break
                S.pon(lote if r.random() < .5 else S.O.nombre(fam), u, v, y, "encima", "recto", cubre=True, dy=2.61 * h)
    return {"ug": ug}


def materiales(S):
    """Almacén de materiales: calles de tubo, panel, ladrillo y tabla, y una marquesina para lo delicado."""
    r = S.r; N = nave(S, "nave chica", 14., 13.) if r.random() < .55 else None
    if not N: ug = r.uniform(-.3, .3) * S.w; S.puerta(ug, 7.); S.via((ug, 0.), (ug, S.d * .72)); N = {"ug": ug}
    marquesina(S, "marquesina larga" if S.d > 46 and S.w > 38 else "marquesina"); return N


def chatarrería(S):
    """Desguace: coches en hileras, montones de hierro y la grúa que los mueve."""
    r = S.r; ug = r.uniform(-.3, .3) * S.w; S.puerta(ug, 6.5); S.via((ug, 0.), (ug, S.d * .66)); n = "CrawlerCraneWreck_01_yellow" if r.random() < .6 else "CrawlerCraneWreck_01_rusty"
    if S.w > 34 and mio(n): T = S.encaja(9., 10., libre=2., detrás=.3); T and T.pon(n, 0., T.d / 2, 0., "grúa", "recto", giro=r.uniform(-30, 30))
    [batería(S, q) for q in ("desguace", "desguace", "chatarra", "chatarra", "desguace")]; return {"ug": ug}


def serrería(S):
    """Aserradero: la nave de la sierra, el silo del serrín y troncos y tablas en calles."""
    r, W, D = S.r, S.w, S.d; n = "Sawmill_E_01"
    if not mio(n): return None
    N = None
    for m in (180., 90.):
        w, d = S.mide(n, m - frente(n))
        if W - w < 4. or D - d < 12.: continue
        u = -(W / 2 - w / 2 - .8); e = S.casa(n, u, D - d / 2 - .8, m)
        if e: ug = float(np.clip(u if m == 180. else (u + w / 2 + W / 2) / 2, -W / 2 + 4.5, W / 2 - 4.5)); S.puerta(ug, 7.5); S.via((ug, 0.), (ug, D - d - 2. if m == 180. else D * .7)); N = {"ug": ug}; break
    if not N: return None
    q = S.O.nombre("silo de serrín")
    if q: a, b = S.mide(q); T = S.encaja(a + .6, b + .6, libre=1.5); T and T.pon(q, 0., T.d / 2, 0., "torre", "recto")
    [batería(S, "troncos", int(r.integers(4, 9))) for _ in range(3)]; marquesina(S, gen=["tablas", "madera empacada"]); return N


def cocheras(S):
    """Cocheras: garajes con varias puertas y autobuses, remolques o furgones formados en el patio."""
    r = S.r; N = nave(S, "cochera", 14., 14.)
    if not N: return None
    batería(S, "autobuses" if r.random() < .55 else "remolques", int(r.integers(3, 6))); batería(S, "furgones"); return N


def oficinas(S):
    """Edificio de oficinas con aparcamiento delante, césped y árboles."""
    r, W, D = S.r, S.w, S.d; N = nave(S, "oficina grande" if W > 52 else "oficina", 13., 14., "asfalto")
    if not N: return None
    for _ in range(2): batería(S, "coches", int(r.integers(4, 9)))
    for _ in range(3): jardín(S)
    for i, x in enumerate((-2.6, 0., 2.6)[:int(r.integers(1, 4))]): S.pon("FlagPole_01", N["ug"] + 6.5 + x, 2.4, 0., "mástil", "recto") if mio("FlagPole_01") else None
    return N


def obra_nueva(S):
    """Una nave a medio hacer con la grúa torre encima, casetas y acopios."""
    r, W, D = S.r, S.w, S.d; N = None
    for n in r.permutation([q for q in ("FactoryHallWIP_01", "FactoryHallWIP_01_half", "ConstructionBuilding_A") if mio(q)]):
        n = str(n)
        for m in (180., 90.):
            w, d = S.mide(n, m - frente(n))
            if W - w < 8. or D - d < 10.: continue
            u = -(W / 2 - w / 2 - 3.) if W - w > 12 else 0.; e = S.casa(n, u, D - d / 2 - 2.5, m, puerta=False)
            if e: N = {"u": u, "w": w, "d": d}; break
        if N: break
    if not N: return None
    ug = float(np.clip(N["u"] + N["w"] / 2 + 5., -W / 2 + 4.5, W / 2 - 4.5)); S.puerta(ug, 7.); S.via((ug, 0.), (ug, D * .6)); g = "A_CraneCon"
    if mio(g):                                                 # solo pisa su base: la pluma vuela sobre la obra
        T = S.encaja(4.6, 4.6, libre=1.5, detrás=.3)
        if T: q = T.p(0., T.d / 2); y = float(bear(S.p(N["u"], D - N["d"] / 2) - q)) - 90. + r.uniform(-25, 25); S.O.pon(g, *q, y, 1., "grúa", 0., "recto", f=np.array([*q, 1., 0., 2., 2.])); S.cuenta["grúa torre"] = 1; T.era("hormigón")
    [caseta(S) for _ in range(2)]; batería(S, "cubas"); S.pon("hormigonera", ug - 5., D * .5, 0., "máquina"); return {"ug": ug}


def térmica(S):
    """Central térmica: sala de máquinas, chimenea, transformadores y tanque de día."""
    n = "DieselPowerPlant_01"
    if not mio(n): return None
    r, W, D = S.r, S.w, S.d; w, d = S.mide(n)
    if W - w < 10. or D - d < 14.: return None
    u = -(W / 2 - w / 2 - 1.); e = S.casa(n, u, D - d / 2 - 1., 180., puerta=False)
    if not e: return None
    ug = float(np.clip(u, -W / 2 + 5, W / 2 - 5)); S.puerta(ug, 7.5); S.via((ug, 0.), (ug, D - d - 3.)); q = S.O.nombre("tanque"); a, b = S.mide(q) if q else (0, 0); T = S.encaja(a + 1.5, b + 1.5, libre=3.) if q else None; T and (T.era("hormigón"), T.pon(q, 0., T.d / 2, 0., "tanque", "recto")); batería(S, "generador"); return {"ug": ug}


def remolques(S):
    """Playa de camiones: remolques y cajas en batería, sin nave."""
    r = S.r; ug = r.uniform(-.3, .3) * S.w; S.puerta(ug, 8.); S.via((ug, 0.), (ug, S.d * .75), 7.); [batería(S, "remolques" if i % 2 == 0 else "contenedores largos") for i in range(5)]; return {"ug": ug}


def naves(S):
    """Naves gemelas en hilera, cada una con su puerta y su hueco de aparcar."""
    r, W, D = S.r, S.w, S.d; C = []
    for n in piezas("nave chica", "civil"):
        w, d = S.mide(n, 180. - frente(n)); k = int((W - 1.6) // (w + .5))
        if k >= 2 and D - d > 9.: C.append((r.random(), n, w, d, k))
    if not C: return None
    _, n, w, d, k = min(C); k = min(k, 5); p = min((W - 1.6) / k, w + 3.); v = D - d / 2 - .65; m = 0
    for i in range(k): m += S.casa(n, (i - (k - 1) / 2) * p, v, 180.) is not None
    if not m: return None
    S.era("hormigón", v0=D - d - 8., v1=D - d); ug = float((int(r.integers(k)) - (k - 1) / 2) * p); S.puerta(ug, 8.); S.via((ug, 0.), (ug, D - d - 1.), 5.)
    if D - d > 15.: S.via((-W / 2 + 5., D - d - 6.), (W / 2 - 5., D - d - 6.)); batería(S, "coches", 5)
    return {"ug": ug}


def depuradora(S):
    """Depuradora: balsas en línea, caseta de bombas y depósito."""
    r = S.r; n = "WaterTreatmentPlant_01_main"
    if not mio(n): return None
    ug = r.uniform(-.3, .3) * S.w; w, d = S.mide(n); u = -(S.w / 2 - w / 2 - 1.6) if ug > 0 else S.w / 2 - w / 2 - 1.6
    if S.w < w + 13. or S.d < d + 4.: return None
    S.puerta(ug := float(np.clip(-u * .7, -S.w / 2 + 4.5, S.w / 2 - 4.5)), 6.5); S.via((ug, 0.), (ug, S.d * .7)); e = S.pon(n, u, S.d - d / 2 - 1.6, 0., "nave", "recto")
    if e is None: return None
    for m, f in (("WaterReservoir_01", 0.), ("WaterStation_USSR_02_gray", 180.), ("WaterTreatmentPlant_01_small", 0.), ("WaterStation_01", 0.), ("WaterTreatmentPlant_01_small", 0.)):
        if mio(m): a, b = S.mide(m, 180. - f); T = S.encaja(a + .8, b + .8, libre=1.6); T and T.pon(m, 0., T.d / 2, 180. - f if f else 0., "nave", "recto")
    return {"ug": ug}


def aparcamiento(S):
    """Aparcamiento con árboles entre las filas."""
    r = S.r; ug = 0. if S.w < 26 else r.uniform(-.25, .25) * S.w; S.puerta(ug, 7.); S.via((ug, 0.), (ug, S.d - 2.), 5.6); S.era("asfalto")
    for _ in range(9):
        if not batería(S, "coches", int(r.integers(4, 9))): break
    jardín(S); return {"ug": ug}


def gasolinera(S):
    """Estación de servicio: marquesina con surtidores entre dos accesos y tienda al fondo."""
    r, W, D = S.r, S.w, S.d; m = "Gas Station Cover Pumpes and lights" if mio("Gas Station Cover Pumpes and lights") and r.random() < .5 else None
    if W < 33 or D < 26: return None
    v = 11.
    if m: S.pon(m, 0., v, 0., "surtidor", "recto")
    elif mio("FuelStation_E_01_platform"):
        S.pon("FuelStation_E_01_platform", 0., v, 0., "", "casa", cubre=True); [S.pon("FuelStation_E_01_roof", x, v, 0., "", "recto", cubre=True) for x in ((-5.4, 5.4) if r.random() < .5 else (0.,))]; [S.pon("FuelStation_USSR_01", x, v, 90., "surtidor", "recto") for x in (-6.5, -2.2, 2.2, 6.5)]
    else: return None
    for s in (-1, 1): S.puerta(s * (W / 2 - 5.), 8., 6.); S.via((s * (W / 2 - 5.), 0.), (s * (W / 2 - 5.), v + 7.), 5.)
    S.via((-W / 2 + 5., v + 7.), (W / 2 - 5., v + 7.), 5.); S.era("asfalto"); n = "FuelStation_E_01_building" if mio("FuelStation_E_01_building") else S.O.nombre("caseta de obra"); a, b = S.mide(n); S.casa(n, r.uniform(-.15, .15) * W, D - b / 2 - 2., 180.); batería(S, "coches", 4); batería(S, "cisternas", 1); S.frente = None; return {"ug": 0., "abierto": True}


def cantina(S):
    """Bar de polígono: el edificio, la terraza y los coches de los que comen."""
    r = S.r; n = next((q for q in r.permutation([q for q in ("Pub Rural", "Rural Store", "GuardHouse_02_civilian", "dum_istan3_pumpa_food_blue", "dum_istan3_pumpa_food_yellow") if mio(q)])), None)
    if n is None: return None
    n = str(n); f = {"Pub Rural": 270., "Rural Store": 0.}.get(n, frente(n)); FRENTE.setdefault(n, f); w, d = S.mide(n, 180. - f)
    if S.w < w + 8. or S.d < d + 9.: return None
    e = S.casa(n, -(S.w / 2 - w / 2 - 1.), S.d - d / 2 - 1., 180.)
    if not e: return None
    ug = S.w / 2 - 5.; S.puerta(ug, 7.); S.via((ug, 0.), (ug, S.d * .6)); [merienda(S) for _ in range(2)]; batería(S, "coches", 5); jardín(S); return {"ug": ug, "abierto": True}


def verde(S):
    """Lo que sobra entre dos empresas: hierba, árboles y poco más."""
    r = S.r; S.era("hierba"); n = max(1, int(S.w * S.d / 75.)); P = []
    for _ in range(n * 6):
        q = np.array([r.uniform(-S.w / 2 + 2.2, S.w / 2 - 2.2), r.uniform(2.2, S.d - 2.2)])
        if len(P) < n and all(np.linalg.norm(q - p) > 5. for p in P): P.append(q); S.F["arboles"].append((*S.p(*q), "calle"))
    S.valla = S.frente = None; return {"ug": 0., "abierto": True}


def portería(S):
    """Entrada de una factoría: cuerpo de guardia, aparcamiento de la plantilla y algo de verde."""
    r = S.r; n = S.O.nombre("portería")
    if n is None: return None
    w, d = S.mide(n, 180. - frente(n)); s = S.F["portería"]; u = np.clip(s * S.k * (S.w / 2 - w / 2 - .7), -S.w / 2 + w / 2 + .6, S.w / 2 - w / 2 - .6); e = S.casa(n, u, d / 2 + 1.6, 180., borde=.4)
    if not e: return None
    ug = float(-np.sign(u or 1.) * (S.w / 2 - 4.6)); S.puerta(ug, 7.); S.via((ug, 0.), (ug, S.d * .6), 5.); S.era("asfalto"); batería(S, "coches", 6); batería(S, "coches", 5); jardín(S); S.frente = None; return {"ug": ug, "abierto": True}


# tema: (cómo se hace, frente mínimo, bueno y máximo, fondo mínimo y máximo, géneros, con qué se llena, suelos, cercas, cuánto queda libre)
TEMAS = {
    "almacén": (almacén, 32, 52, 70, 32, 72, ["palés vacíos", "cajas de madera", "cajas grandes", "bobinas"], {"contenedores": 1.2, "contenedores largos": .5, "acopio": 1.6, "remolques": 1., "caseta": .5, "coches": .7, "marquesina": .5, "torre de luz": .4, "cubas": .4, "camiones": .5}, ("hormigón", "asfalto", "grava"), ("paneles", "malla alta", "malla"), .44),
    "fábrica": (fábrica, 44, 74, 100, 44, 80, ["bobinas", "chapa empacada", "bidones", "cajas grandes", "chapa"], {"tubería": 1.4, "acopio": 1.6, "depósitos": .9, "marquesina": .7, "contenedores": .7, "cubas": .6, "transformador": .6, "coches": .5, "torre de luz": .5, "generador": .4, "remolques": .5}, ("hormigón", "asfalto"), ("paneles", "ladrillo"), .4),
    "gran nave": (gran_nave, 36, 56, 84, 36, 80, ["bobinas", "cajas grandes", "chapa empacada", "ladrillos", "palés vacíos"], {"acopio": 1.7, "contenedores": 1., "marquesina": .6, "cubas": .6, "depósitos": .5, "coches": .6, "camiones": .5, "torre de luz": .4, "transformador": .4}, ("hormigón", "grava"), ("paneles", "ladrillo", "malla alta"), .42),
    "talleres": (talleres, 24, 34, 50, 22, 60, ["ruedas", "bidones", "chatarra menuda", "palés vacíos"], {"taller": 1.5, "coches": 1.2, "acopio": 1., "desguace": .7, "furgones": .6, "camiones": .7, "cubas": .4, "compresores": .4, "caseta": .4, "tractores": .4}, ("tierra", "grava", "hormigón"), ("malla", "chapa", "paneles", "malla alta"), .38),
    "tanques": (tanques, 40, 60, 92, 38, 80, ["bidones", "tubo suelto", "bidones"], {"tubería": 1., "cisternas": .8, "depósitos": 1., "acopio": .8, "caseta": .6, "torre de luz": .8, "transformador": .4, "remolques": .5}, ("grava", "hormigón"), ("paneles", "malla alta"), .45),
    "cisternas": (cisternas, 30, 40, 56, 30, 60, ["bidones", "bidones", "palés vacíos"], {"depósitos": .8, "acopio": 1.2, "marquesina": .6, "camiones": .6, "coches": .5, "torre de luz": .5}, ("hormigón", "grava"), ("malla alta", "paneles"), .42),
    "silos": (silos, 30, 54, 76, 34, 76, ["cajas de madera", "palés vacíos", "cajas grandes"], {"silos": 1., "remolques": 1., "tractores": 1., "acopio": 1., "marquesina": .6, "caseta": .4, "torre de luz": .4}, ("grava", "hormigón", "tierra"), ("malla", "paneles", "malla alta"), .42),
    "hormigonera": (hormigonera, 38, 52, 72, 40, 76, ["paneles", "tubos", "paneles", "tubo suelto"], {"bahías": 1., "acopio": 1.8, "silos chicos": .4, "camiones": 1., "caseta": .6, "cubas": .4, "torre de luz": .4, "compresores": .4}, ("tierra", "grava"), ("paneles", "malla alta", "chapa"), .4),
    "áridos": (áridos, 36, 54, 80, 38, 78, ["tubo suelto", "tubos", "ladrillos"], {"bahías": 1.6, "tolvas": .6, "acopio": .8, "camiones": .9, "caseta": .5, "compresores": .5, "escombro": .6}, ("tierra", "grava"), ("paneles", "malla", "chapa vieja"), .42),
    "carbón": (carbón, 56, 70, 96, 44, 80, ["tubo suelto", "bidones"], {"bahías": 1.2, "generador": .6, "acopio": .8, "camiones": .8, "caseta": .5, "torre de luz": .6, "tolvas": .6}, ("tierra",), ("paneles", "malla alta"), .45),
    "contenedores": (contenedores, 30, 42, 66, 40, 80, ["palés vacíos", "cajas grandes"], {"remolques": 1., "contenedores": 1., "contenedores largos": .8, "contenedores chicos": .6, "caseta": .8, "torre de luz": 1., "rincón": .5}, ("hormigón", "asfalto"), ("malla alta", "malla", "paneles"), .38),
    "materiales": (materiales, 26, 42, 64, 30, 74, ["tubos", "paneles", "ladrillos", "tablas", "madera empacada", "chapa empacada", "tubo suelto"], {"acopio": 4., "bahías": .6, "caseta": .6, "camiones": .6, "contenedores chicos": .5, "cubas": .5, "tractores": .3}, ("grava", "tierra", "hormigón"), ("malla", "malla alta", "paneles", "chapa"), .4),
    "chatarrería": (chatarrería, 26, 40, 60, 28, 72, ["ruedas", "chatarra menuda", "chatarra menuda"], {"desguace": 1.6, "chatarra": 1.6, "acopio": 1.2, "cubas": 1., "cuba grande": .8, "desechos": .8, "caseta": .4, "contenedores chicos": .4}, ("tierra",), ("chapa vieja", "chapa", "paneles"), .34),
    "serrería": (serrería, 44, 60, 84, 46, 80, ["tablas", "madera empacada", "tablas"], {"troncos": 1.6, "acopio": 2., "marquesina": .7, "remolques": .5, "tractores": .7, "caseta": .4, "cubas": .4}, ("tierra", "grava"), ("malla", "paneles", "malla alta"), .4),
    "cocheras": (cocheras, 34, 46, 66, 36, 70, ["ruedas", "bidones", "palés vacíos"], {"autobuses": 1., "furgones": .8, "coches": .8, "acopio": .8, "cisternas": .5, "taller": .6, "torre de luz": .5}, ("asfalto", "hormigón"), ("paneles", "malla alta", "malla"), .44),
    "oficinas": (oficinas, 34, 46, 66, 34, 62, ["palés vacíos"], {"coches": 1.4, "jardín": 1.6, "merienda": .6, "transformador": .3}, ("asfalto",), ("malla verde", "malla azul", "malla"), .5),
    "obra": (obra_nueva, 34, 50, 72, 38, 76, ["ladrillos", "tablas", "madera empacada", "chapa empacada", "paneles", "tubos"], {"acopio": 2.6, "cubas": 1., "caseta": .8, "escombro": .8, "contenedores chicos": .5, "camiones": .5, "compresores": .6}, ("tierra",), ("obra", "chapa", "malla"), .42),
    "térmica": (térmica, 52, 68, 90, 46, 80, ["bidones", "bobinas", "tubo suelto"], {"tubería": 1.4, "transformador": 1., "depósitos": .9, "generador": .8, "acopio": .8, "coches": .5, "torre de luz": .8, "caseta": .4}, ("hormigón", "grava"), ("paneles", "malla alta"), .45),
    "remolques": (remolques, 26, 40, 60, 30, 70, ["ruedas", "palés vacíos"], {"remolques": 1.4, "contenedores": .8, "camiones": 1., "furgones": .5, "caseta": .6, "torre de luz": .7}, ("asfalto", "grava", "hormigón"), ("malla alta", "malla"), .42),
    "naves": (naves, 28, 44, 64, 21, 50, ["palés vacíos", "cajas de madera", "bidones"], {"coches": 1., "acopio": 1.2, "furgones": .7, "cubas": .5, "basura": .6, "rincón": 1.}, ("hormigón", "asfalto"), ("malla", "malla azul", "malla verde"), .44),
    "depuradora": (depuradora, 32, 46, 60, 34, 66, ["tubo suelto", "tubos"], {"tubería": 1.4, "depósitos": .7, "acopio": .7, "caseta": .6, "transformador": .7, "jardín": .6}, ("hierba", "grava"), ("malla alta", "malla"), .5),
    "aparcamiento": (aparcamiento, 18, 26, 40, 20, 46, ["palés vacíos"], {"coches": 1., "basura": .4}, ("asfalto",), (None, "malla verde", "malla azul"), .42),
    "gasolinera": (gasolinera, 34, 38, 46, 28, 44, ["ruedas", "bidones"], {"coches": .8, "basura": .8, "rincón": .8, "jardín": .5}, ("asfalto",), (None,), .5),
    "cantina": (cantina, 24, 30, 38, 24, 40, ["palés vacíos"], {"coches": .8, "merienda": .8, "basura": .8, "jardín": .8}, ("grava", "asfalto"), (None, "malla verde"), .5),
    "verde": (verde, 6, 12, 24, 10, 90, ["palés vacíos"], {}, ("hierba",), (None,), 1.),
    "portería": (portería, 17, 22, 30, 26, 80, ["palés vacíos"], {"coches": 1., "jardín": 1.2, "basura": .5}, ("asfalto",), (None,), .5)}
OFICIOS = {  # qué empresas trae cada vocación, y con qué peso
    "logística": {"almacén": 3., "contenedores": 2.4, "remolques": 1.4, "gran nave": 1., "naves": .9, "cocheras": .8, "oficinas": .6, "talleres": .5, "aparcamiento": .5, "gasolinera": .5, "cantina": .4}, "metal": {"fábrica": 3., "gran nave": 2., "talleres": 1.4, "chatarrería": 1., "materiales": .8, "almacén": 1., "oficinas": .6, "tanques": .4, "aparcamiento": .5, "obra": .4}, "combustible": {"tanques": 3., "cisternas": 2., "almacén": .8, "oficinas": .6, "talleres": .6, "depuradora": .5, "cocheras": .5, "aparcamiento": .4, "remolques": .7}, "construcción": {"hormigonera": 2.4, "áridos": 2., "materiales": 2.4, "obra": 1.2, "talleres": .8, "naves": .7, "almacén": .8, "oficinas": .4, "aparcamiento": .4},
    "madera": {"serrería": 3., "materiales": 1.2, "almacén": 1., "naves": .8, "talleres": .7, "gran nave": .6, "aparcamiento": .4, "oficinas": .4}, "grano": {"silos": 3., "almacén": 1.4, "gran nave": 1., "cocheras": .8, "cisternas": .6, "talleres": .8, "naves": .7, "aparcamiento": .4}, "energía": {"térmica": 3., "carbón": 2., "tanques": 1.4, "depuradora": .7, "oficinas": .6, "talleres": .6, "almacén": .5, "aparcamiento": .5}, "reciclaje": {"chatarrería": 3., "áridos": .8, "talleres": 1.2, "gran nave": .8, "naves": .8, "contenedores": .5, "depuradora": .5}, "mixta": {"almacén": 1.2, "gran nave": 1., "talleres": 1., "naves": 1.2, "materiales": 1., "fábrica": .8, "contenedores": .8, "oficinas": .7, "cocheras": .6, "chatarrería": .6, "silos": .5, "gasolinera": .6, "cantina": .6, "obra": .6, "remolques": .5, "aparcamiento": .6, "cisternas": .4}}


TIERRA_ADENTRO = tuple(OFICIOS)          # los puertos y la estación de mercancías añaden luego los suyos: lejos del agua no hay lonjas ni barcas
# ---------------------------------------------------------------- calles, manzanas y parcelas
HONDO = (27., 66.)          # fondo de una hilera de parcelas


def calles(r, xa, xb, D, b, modo=None):
    """Trazado de la zona: de la puerta sale una calle; las demás nacen de ella hasta que toda manzana tiene fachada. Devuelve (nombre, [(p, q)], [(x0, x1, z0, z1, lados con calle)])."""
    V, R = [], []; W = xb - xa; k = modo or bases.sorteo(r, {"espina": 1. if max(-xa, xb) < 74 else .3, "te": .9 if D > 96 else .1, "ele": .5 if D > 96 and W < 190 else .1, "anillo": .9 if D > 150 and W > 150 else 0.}); h0, h1 = HONDO
    if k == "espina": V.append(((0., 0.), (0., D))); R += [(xa, -b, 0., D, {"e"}), (b, xb, 0., D, {"o"})]
    elif k in ("te", "anillo"):
        z = float(np.clip(D * r.uniform(.42, .62), h0 + b + 4., D - b - h0 - 2.)) if k == "te" else float(np.clip(D * r.uniform(.26, .36), h0 + b, 72.)); V += [((0., 0.), (0., z)), ((xa, z), (xb, z))]; R += [(xa, -b, 0., z - b, {"e", "n"}), (b, xb, 0., z - b, {"o", "n"}), (xa, xb, z + b, D, {"s"})]
    else:
        # en ele: la calle de la puerta llega al fondo y la lateral nace solo hacia el lado ancho. Si doblase en la esquina, la manzana del fondo quedaría medio sin calle
        z = float(np.clip(D * r.uniform(.4, .64), h0 + b + 4., D - b - h0 - 2.)); s = xb > -xa; V += [((0., 0.), (0., D)), ((0., z), (xb if s else xa, z))]
        R += [(xa, -b, 0., D, {"e"}), (b, xb, 0., z - b, {"o", "n"}), (b, xb, z + b, D, {"o", "s"})] if s else [(b, xb, 0., D, {"o"}), (xa, -b, 0., z - b, {"e", "n"}), (xa, -b, z + b, D, {"e", "s"})]
    return k, V, R


def hileras(r, R, V, b, k=0, G=None):
    """Una manzana en hileras de parcelas, todas con frente a una calle; si es demasiado honda, se abre otra calle por medio. G: las líneas ya trazadas; una nueva que cae a menos de cuatro metros de otra se va con ella."""
    x0, x1, z0, z1, L = R; w, d = x1 - x0, z1 - z0; h0, h1 = HONDO; O = []; G = {"x": [], "z": []} if G is None else G; G["x"] += [x0, x1]; G["z"] += [z0, z1]
    def pega_(e, v):
        """El eje de una calle nueva, corrido lo justo para que su borde siga una línea que ya hay."""
        for s in (-b, b):
            if (c := casa(e, v + s)) != v + s: return c - s
        return v
    casa = lambda e, v: min(G[e], key=lambda q: abs(q - v)) if min(abs(q - v) for q in G[e]) < 4. else v
    if min(w, d) < 9.: return []
    for eje, m, a, c in (("x", w, "o", "e"), ("z", d, "s", "n")):
        n = (a in L) + (c in L); largo = d if eje == "x" else w
        if n and largo > 13.:
            if n == 2 and m > 2 * h0: O.append((eje, 2, abs(np.log(m / 2 / 44.)) + .1 * r.random())) if m <= 2 * h1 else None
            elif m <= h1 * 1.12: O.append((eje, 1, abs(np.log(m / 44.)) + .1 * r.random() + (.8 if m < h0 else 0.)))
    if O and (min(O, key=lambda q: q[2])[2] < .75 or k > 3 or max(w, d) < 2 * h0 + 2 * b):
        eje, n, _ = min(O, key=lambda q: q[2]); a, c = ("o", "e") if eje == "x" else ("s", "n"); f = r.uniform(.4, .6) if n == 2 else 1. if a in L else 0.; m = w if eje == "x" else d; f = float(np.clip(f, h0 / m, 1 - h0 / m)) if n == 2 and m > 2 * h0 else f; H = []
        if 0. < f < 1.: o = x0 if eje == "x" else z0; c_ = casa(eje, o + m * f); f = (c_ - o) / m; G[eje].append(c_)
        if eje == "x":
            if f > 0: H.append((np.array([x0, z1]), 90., d, w * f))
            if f < 1: H.append((np.array([x1, z0]), 270., d, w * (1 - f)))
        else:
            if f > 0: H.append((np.array([x0, z0]), 0., w, d * f))
            if f < 1: H.append((np.array([x1, z1]), 180., w, d * (1 - f)))
        return H
    # calle nueva, perpendicular a una de las que ya hay
    if {"s", "n"} & L and (w > 2 * h0 + 2 * b or not {"o", "e"} & L):
        n = max(1, int(round((w - 40.) / 120.))); X = [pega_("x", x) for x in ([x0 + w * (i + 1) / (n + 1) + r.uniform(-.06, .06) * w for i in range(n)] if w > 2 * h0 + 2 * b else [x1 - b if r.random() < .5 else x0 + b])]; a = z0 - b if "s" in L else z0; c = z1 + b if "n" in L else z1; H = []; p = x0; l0 = {"o"} & L
        for x in X:
            V.append(((x, a), (x, c)) if "s" in L else ((x, c), (x, a)))
            if x - b - p > 9.: H += hileras(r, (p, x - b, z0, z1, l0 | {"e"} | {"s", "n"} & L), V, b, k + 1, G)
            p = x + b; l0 = {"o"}
        if x1 - p > 9.: H += hileras(r, (p, x1, z0, z1, l0 | {"e", "s", "n"} & L | {"o"}), V, b, k + 1, G)
        return H
    if {"o", "e"} & L:
        n = max(1, int(round((d - 40.) / 120.))); Z = [pega_("z", z) for z in ([z0 + d * (i + 1) / (n + 1) + r.uniform(-.06, .06) * d for i in range(n)] if d > 2 * h0 + 2 * b else [z1 - b if r.random() < .5 else z0 + b])]; a = x0 - b if "o" in L else x0; c = x1 + b if "e" in L else x1; H = []; p = z0; l0 = {"s"} & L
        for z in Z:
            V.append(((a, z), (c, z)) if "o" in L else ((c, z), (a, z)))
            if z - b - p > 9.: H += hileras(r, (x0, x1, p, z - b, l0 | {"n"} | {"o", "e"} & L), V, b, k + 1, G)
            p = z + b; l0 = {"s"}
        if z1 - p > 9.: H += hileras(r, (x0, x1, p, z1, l0 | {"n", "o", "e"} & L | {"s"}), V, b, k + 1, G)
        return H
    return []


def servida(V, H, b):
    """Lo que un trazado deja mal servido: calles que no enlazan con la de la puerta y metros de fachada sin calle delante."""
    V = [np.array(v, float) for v in V]; toca = lambda p, v: float(np.linalg.norm(p - v[0] - (v[1] - v[0]) * np.clip((p - v[0]) @ (v[1] - v[0]) / max((v[1] - v[0]) @ (v[1] - v[0]), 1e-9), 0, 1))); red = [0]; crece = True
    while crece: N = [i for i in range(len(V)) if i not in red and any(min(toca(V[i][0], V[j]), toca(V[i][1], V[j]), toca(V[j][0], V[i]), toca(V[j][1], V[i])) < .6 for j in red)]; red += N; crece = bool(N)
    sin = 0.
    for c0, g, L, _ in H: q = c0 + rot(g)[:, 0] * np.arange(3., L - 2., 3.)[:, None]; sin += 3. * sum(min(toca(p, V[j]) for j in red) > b + 1. for p in q)
    return len(V) - len(red), sin


ÚNICAS = ("térmica", "carbón", "depuradora", "gasolinera", "cantina", "obra")          # de estas, una por zona


def parte(r, L, d, voc, cuenta, primero=None, veces=24):
    """Reparte una hilera entre empresas: cada una con el frente que pide su oficio, sin repetir vecina y sin que sobre un trozo inútil. [(tema, ancho)]"""
    P = OFICIOS[voc]; mejor = None
    for _ in range(veces):
        Q, x, nota = [], 0., 0.; c = dict(cuenta)
        if primero and L > 40.: w = min(r.uniform(*TEMAS[primero][1:4:2]), L - 24.); Q.append([primero, w]); x = w
        while L - x > .5:
            f = L - x; ant = Q[-1][0] if Q else None; T = []
            for t in {**{k: .16 for k in ("almacén", "talleres", "materiales", "naves", "contenedores", "remolques", "aparcamiento", "chatarrería")}, **P}:
                _, w0, w1, w2, d0, d1, *_ = TEMAS[t]
                if d0 <= d <= d1 and w0 <= f and t != ant: T.append((t, P.get(t, .16) * (.03 if t in ÚNICAS else .42) ** c.get(t, 0) * (1. if f - w0 < .5 or f - w0 >= 17. or f <= w2 else .4)))
            if not T: Q.append(["verde", f]) if f > 5. or not Q else Q[-1].__setitem__(1, Q[-1][1] + f); nota -= .06 * f; break
            p = np.array([q for _, q in T]); t = T[int(r.choice(len(T), p=p / p.sum()))][0]; _, w0, w1, w2, *_ = TEMAS[t]; w = float(np.clip(r.triangular(w0, w1, w2), w0, min(w2, f))); w = f if f - w < 17. and f <= w2 * 1.08 else w; w = f - 17. if 0. < f - w < 17. and f - 17. >= w0 else w; Q.append([t, w]); c[t] = c.get(t, 0) + 1; x += w; nota += np.log(P.get(t, .16)) * .22 - abs(np.log(w / w1)) - (.5 if c[t] > 1 else 0.) * (c[t] - 1)
        nota /= max(len(Q), 1) ** .5
        if mejor is None or nota > mejor[0]: mejor = (nota, Q)
    return [(t, w) for t, w in mejor[1]]


def puebla(r, F, H, voc, primero=None):
    """Da parcelas a cada hilera, y a cada parcela su empresa. Lo que un oficio no consigue levantar lo ocupa otro que sí quepa."""
    cuenta = {}; N = []
    for h, (c0, g, L, d) in enumerate(H):
        u = rot(g)[:, 0]; x = 0.; Q = parte(r, L, d, voc, cuenta, primero if primero and h == F.get("hilera_puerta", -1) else None)
        if primero and h == F.get("hilera_puerta", -1) and np.linalg.norm(c0) > np.linalg.norm(c0 + u * L): Q = Q[::-1]          # la portería, junto a la puerta
        for t, w in Q: N.append((t, c0 + u * (x + w / 2), g, w, d)); x += w; cuenta[t] = cuenta.get(t, 0) + 1
    instala(r, F, N)


def instala(r, F, N):
    """Levanta cada empresa en su parcela, la mayor primero. N: (tema, principio del frente al centro, rumbo, frente, fondo)."""
    O = F["obra"]
    for t, c, g, w, d in sorted(N, key=lambda q: -q[3] * q[4]):
        for t_ in (t, t, *[q for q in r.permutation(F.get("relevo", ["almacén", "talleres", "materiales", "contenedores", "remolques", "naves", "aparcamiento"])) if TEMAS[q][1] <= w * 1.05][:3], "verde"):
            M = TEMAS[t_]; n0, k0, m0, a0 = O.n, len(O.manchas), len(O.rodadas), len(F["arboles"]); cl, pr = F["claros"], len(F["pretiles"]); O.gusto = {}; S = Solar(F, c, g, w, d); S.gen = M[6]; S.tema = t_; S.valla = str(r.choice([v for v in M[9] if v] or [""])) or None; S.frente = S.valla if None not in M[9] or r.random() < .5 else None; q = [m for m in M[9] if m]; S.suelo = str(r.choice(M[8])); O.manchas.append((S.caja(-.2), S.suelo)); X = M[0](S)
            if X is not None and (t_ == "verde" or S.vanos):
                if X.get("abierto"): S.frente = None if t_ != "aparcamiento" else S.frente
                S.nave = X; llena(S, M[7], M[10], 0. if t_ == "verde" else 1.); F["solares"].append(S); break
            O.quita(set(range(n0, O.n))); del O.manchas[k0:], O.rodadas[m0:], F["arboles"][a0:], F["pretiles"][pr:]; F["claros"] = cl
    O.gusto = {}


def caja(s, m=0.): return [s.c + s.R @ np.array(q) for q in ((-s.w / 2 - m, -m), (s.w / 2 + m, -m), (s.w / 2 + m, s.d + m), (-s.w / 2 - m, s.d + m))]


Solar.caja = caja


# ---------------------------------------------------------------- cercas
PELIGRO = ("tanques", "cisternas", "chatarrería", "térmica", "pórticos", "barras")          # lo que se cerca aunque ya esté dentro de una factoría


def cercas(F):
    """Una sola cerca en cada linde: la del vecino que más se cierra; en la calle, la de cada uno con su portón; por fuera, la de la zona. Todas se tocan: las que van de lado a lado pasan enteras y las otras mueren dentro de ellas."""
    O, r = F["obra"], F["r"]; E = {}; T = .06; fábrica_ = F["modo"] == "factoría"; P = F["P"]; per = {("z", round(P[:, 1].min(), 2)), ("z", round(P[:, 1].max(), 2)), ("x", round(P[:, 0].min(), 2)), ("x", round(P[:, 0].max(), 2))} - {tuple(q) for q in F.get("sin_cerca", ())}; fuera_ = {tuple(q) for q in F.get("sin_cerca", ())}
    def pon(a, b, S, rol):
        eje = "z" if abs(a[1] - b[1]) < .02 else "x"; c, i = (a[1], 0) if eje == "z" else (a[0], 1); E.setdefault((eje, round(float(c), 2)), []).append((min(a[i], b[i]), max(a[i], b[i]), S, rol))
    for S in F["solares"]: q = S.caja(); pon(q[0], q[1], S, "frente"); pon(q[1], q[2], S, "lado"); pon(q[2], q[3], S, "fondo"); pon(q[3], q[0], S, "lado")
    for a, b, v, *c in F["cabos"]: pon(np.asarray(a, float), np.asarray(b, float), (float(c[0]) if c else 0., v), "calle")          # con su hueco, que si no se dice va centrado en la puerta
    L = {}                                                     # tramos seguidos de una misma cerca, línea a línea
    for K, Q in E.items():
        if K in fuera_: continue
        x = np.unique(np.round([v for q in Q for v in q[:2]], 2)); x = x[np.r_[True, np.diff(x) > T]]; I = L[K] = []
        for a, b in zip(x, x[1:]):
            m = (a + b) / 2; D = [q for q in Q if q[0] - T < m < q[1] + T]; V = []
            if not D: continue
            if any(q[3] == "calle" for q in D): e = F["estilo"]; V = [q[2] for q in D if q[3] == "calle" and q[2][1]]
            elif K in per and fábrica_: e = F["estilo"]
            elif any(q[3] == "frente" for q in D): S = next(q[2] for q in D if q[3] == "frente"); e = S.frente; i = 0 if K[0] == "z" else 1; V = [(float((S.c + S.R[:, 0] * u)[i]), w) for u, w in S.vanos]
            elif K in per: S = D[0][2]; e = S.valla or F["estilo"]
            else: C = [q[2] for q in D if q[2].valla]; e = max(C, key=lambda S: (RANGO[S.valla] + S.rango * 1.5)).valla if C else None
            if fábrica_ and K not in per and e and not any(q[2].tema in PELIGRO for q in D if q[3] != "calle") and not any(q[3] == "calle" for q in D): e = None          # dentro de una factoría no hay lindes, salvo lo peligroso
            if e is None: continue
            if I and I[-1][2] == e and abs(I[-1][1] - a) < T: I[-1][1] = b; I[-1][3] += V
            else: I.append([a, b, e, list(V)])
    todas = [i for i, q in enumerate(O.Q) if q[5]["tag"] == "garita"]; F["cercas"] = []; O.pulso = .3
    def muro(p, q, e, tag):
        k = O.muro(p, q, e, tag, 0., False, 0., todas); todas.extend(k); F["cercas"].append((np.asarray(p, float), np.asarray(q, float), e)); return k
    def poste(p, v, e):
        n = MURO[e].get("fin")
        if n and mio(n): B = box(n); O.pon(n, *(np.asarray(p, float) - v * (B[0] + B[3]) / 2), float(np.degrees(np.arctan2(-v[1], v[0]))), 1., "poste", 0., "recto", cubre=True)
    for eje in ("z", "x"):
        for (ej, c), I in sorted(L.items()):
            if ej != eje: continue
            v = np.array([1., 0.]) if eje == "z" else np.array([0., 1.]); at = lambda t: np.array([t, c]) if eje == "z" else np.array([c, t])
            for a, b, e, V in I:
                toca = lambda t: any(o != eje and abs(k - t) < .3 and any(p - .3 < c < q + .3 for p, q, *_ in J) for (o, k), J in L.items()); X = [a - (.12 if toca(a) else 0.)] if eje == "z" else [a]
                if eje == "x": X += sorted(k for (o, k), J in L.items() if o == "z" and a + .5 < k < b - .5 and any(p - .3 < c < q + .3 for p, q, *_ in J))          # una cerca no atraviesa a otra: muere en ella y sigue al otro lado
                X.append(b + (.12 if eje == "z" and toca(b) else 0.))
                for p, q in zip(X, X[1:]):
                    G = sorted((max(m - w / 2, p), min(m + w / 2, q)) for m, w in V if p < m < q); z = p; N = [k for (o, k), J in L.items() if o != eje and any(p_ - .3 < c < q_ + .3 for p_, q_, *_ in J)]
                    ajusta = lambda g0, g1: (max([g0, *(k for k in N if g0 < k < g0 + 1.4)]), min([g1, *(k for k in N if g1 - 1.4 < k < g1)])) if g1 - g0 > 9. else (g0, g1); G = [ajusta(*g) for g in G]          # si junto a un paso ancho muere una linde, la cerca llega hasta ella: ahí no queda una rendija
                    for g0, g1 in [*G, (q, q)]:
                        if g0 - z > .5: muro(at(z), at(g0), e, "cerca" if eje == "z" else "tabique")
                        if g1 < q - .1: poste(at(g0), v, e); poste(at(g1), v, e)
                        z = g1
    for S, Q, e in F["pretiles"]:                              # el cubeto: primero el fondo, y los costados mueren en él
        for a, b in sorted(zip(Q, Q[1:]), key=lambda q: abs(q[0][1] - q[1][1])): x = .06 * np.sign(b[0] - a[0]); muro(S.p(a[0] - x, a[1]), S.p(b[0] + x, b[1]), e, "cerca")
    O.pulso = 1.


# ---------------------------------------------------------------- la calle
def farolas(F):
    """Farolas a tresbolillo con el brazo sobre la calzada, nunca ante un portón."""
    from .core import resample
    O, r = F["obra"], F["r"]; n = next((q for q in r.permutation([q for q in ("LampStreet_E_02_single", "LampIndustrial_05", "LampStreet_E_03_single", "IndustrialLamp") if mio(q)])), None); V = np.array([S.p(S.k * u, 0.) for S in F["solares"] for u, _ in S.vanos] or [np.full(2, 1e4)]); A = np.array([v["Q"][k] for v in F["viales"] for k in (0, -1)]); H = []
    if n is None: return
    for v in F["viales"]:
        if v.get("rampa"): continue
        q = resample(np.asarray(v["Q"], float), 1.); t = uno(q[-1] - q[0]); m = np.array([-t[1], t[0]]); L = len(q); k = 0
        for i in range(int(r.integers(7, 13)), L - 5):
            if H and min(np.linalg.norm(q[i] - h) for h in H) < 25.: continue
            s = 1. if k % 2 else -1.; p = q[i] + m * s * max(F["b"] - .75, 4.62)
            if np.linalg.norm(V - p, axis=1).min() < 5.2 or any(np.linalg.norm(q[i] - a) < 9. for a in A): continue
            if O.pon(str(n), *p, bear(-s * m), modo="recto", tag="farola") is not None: H.append(q[i]); k += 1


def acera(F):
    """Lo que hay entre la calzada y las cercas: zahorra, registros, bocas de riego, cubos de recogida y algún coche fuera de sitio."""
    O, r = F["obra"], F["r"]; b = F["b"]
    for v in F["viales"]:
        if v.get("rampa"): continue
        a, c = np.asarray(v["Q"][0], float), np.asarray(v["Q"][-1], float); L = float(np.linalg.norm(c - a)); t = (c - a) / max(L, 1e-6); m = np.array([-t[1], t[0]]); O.manchas.append(([a - m * (b - .1), c - m * (b - .1), c + m * (b - .1), a + m * (b - .1)], F["berma"]))
        for x in np.arange(r.uniform(9, 20), L - 6., 1.) if mio("ManholeCover_E_01") else ():
            if r.random() < .035: O.pon("ManholeCover_E_01" if r.random() < .6 else "ManholeCover_E_02", *(a + t * x + m * r.choice([-1.9, 0., 1.9])), r.uniform(0, 360), dy=.012, cubre=True, modo="pisa", tag="")
        if F["berma"] == "hierba" and b > 6. and r.random() < .7:          # hilera de árboles en una de las dos orillas
            s = float(r.choice([-1, 1])); p_ = r.uniform(8.5, 13.); G = [S.p(S.k * u, 0.) for S in F["solares"] for u, _ in S.vanos] or [np.full(2, 1e4)]; H = [np.array(q[1:3]) for q in O.Q if q[5]["tag"] == "farola"] or [np.full(2, 1e4)]
            for x in np.arange(r.uniform(9, 14), L - 7., p_):
                p = a + t * (x + r.normal(0, .3)) + m * s * (b - 1.15)
                if min(np.linalg.norm(p - q) for q in G) > 5.6 and min(np.linalg.norm(p - q) for q in H) > 3.5 and not any(np.linalg.norm(p - np.asarray(w["Q"][k], float)) < b + 3. for w in F["viales"] for k in (0, -1)): F["arboles"].append((*p, "calle"))
        for x in np.arange(r.uniform(6, 16), L - 8., 13.):
            if r.random() < .55:
                s = float(r.choice([-1, 1])); f = str(r.choice(["boca de riego", "contenedor de basura", "armario eléctrico", "contenedor de basura", "cono", "maceta"])); n = O.nombre(f); p = a + t * (x + r.uniform(-3, 3)) + m * s * (b - 1.05)
                if n and not (pen(foot(n, *p, 0.), F["claros"]) > 0).any() and min(np.linalg.norm(S.p(S.k * u, 0.) - p) for S in F["solares"] for u, _ in S.vanos or [(1e4, 0)]) > 4.6: O.pon(n, *p, bear(-m * s), centro=True, tag="menudo", modo="pisa" if box(n)[4] < 1.3 else "recto")


def finales(F):
    """Una calle que muere en la cerca lo dice: barrera de lado a lado, o bloques, conos y lo que allí se va dejando."""
    O, r, P = F["obra"], F["r"], F["P"]
    for v in F["viales"]:
        for i in (0, -1):
            q = np.asarray(v["Q"][i], float); t = uno(q - np.asarray(v["Q"][-1 - i if i else -1], float)); d = min(q[0] - P[:, 0].min(), P[:, 0].max() - q[0], q[1] - P[:, 1].min(), P[:, 1].max() - q[1])
            if d > 5. or np.linalg.norm(q) < 3.: continue
            m = np.array([-t[1], t[0]]); y = float(np.degrees(np.arctan2(-m[1], m[0]))); k = str(r.choice(["quitamiedos", "quitamiedos", "bloques", "dejado"])); c = q + t * .9
            if k == "dejado" or not O.piezas_muro(k): [O.pon(O.nombre(f), *(c + m * u), y + r.normal(0, 12), centro=True, tag="fin") for f, u in zip(r.permutation(["valla de tráfico", "ruedas", "bidón suelto", "palés vacíos", "contenedor de basura", "bobinas"]), (-2.8, 0., 2.6)) if O.nombre(f)]
            else: l = next(l for l in ({"bloques": (7.62, 5.7), "quitamiedos": (8.96, 5.96)}[k]) if l / 2 <= F["b"] - 1.35 or l < 6.) / 2; O.muro(c - m * l, c + m * l, k, "fin")


def puerta(F):
    """La puerta de la zona: barrera y garita si es una factoría; una calle abierta con su cartel si es un polígono."""
    O, r, b = F["obra"], F["r"], F["b"]; U = F["U"]; C = [n for n in ("SignLarge_01_PowerPlant", "SignLarge_PowerPlant") if mio(n)] if F["vocación"] == "energía" else [n for n in ("SignLarge_ConcreteMixingPlant",) if mio(n)] if F["vocación"] == "construcción" else [n for n in ("SignLarge_E_ReginaSawmill", "SignLarge_01_LeMouleSawmill") if mio(n)] if F["vocación"] == "madera" else [n for n in ("Billboard_forrent", "Billboard_kiok") if mio(n)]; s = float(r.choice([-1, 1])); F["entrada"] = "barrera" if F["modo"] == "factoría" else "abierta"; F["camino"] = np.array([[0., 0.], [0., -36.]]); F["obstáculos"] = []
    if C: O.pon(str(r.choice(C)), s * (b + 2.4), -2.2, 180., centro=True, modo="recto", tag="")
    if F["modo"] == "factoría": O.pon("BarGate_01", 0., -.3, 0., sc=min((U - .2) / 8.7, 1.1), centro=True, cubre=True, modo="recto", tag="puerta"); n = O.nombre("caseta chica"); n and O.pon(n, -s * (U / 2 + (box(n)[5] - box(n)[2]) / 2), MURO[F["estilo"]]["r"] + (box(n)[3] - box(n)[0]) / 2, 90. * s, centro=True, modo="recto", tag="garita"); mio("SignCheckpoint_01_stop") and O.pon("SignCheckpoint_01_stop", s * (U / 2 + .5), -1., 180., centro=True, modo="recto")


# ---------------------------------------------------------------- la zona entera
ESTILOS = {"factoría": {"paneles": .62, "ladrillo": .16, "malla alta": .22}, "polígono": {"malla": .4, "paneles": .25, "malla alta": .35}}


def proyecta(r, W, D, voc=None, modo=None, trazado=None, frac=None):
    """Una zona industrial en ejes propios: puerta en el origen, z hacia dentro. None si no sale nada decente."""
    voc = voc or str(r.choice(TIERRA_ADENTRO)); modo = modo or ("factoría" if r.random() < {"energía": .85, "metal": .6, "combustible": .6, "madera": .5}.get(voc, .3) else "polígono"); b = 4. + float(r.choice([1.7, 2.1, 2.6, 3.2] if modo == "polígono" else [3.4, 3.8])); f = frac if frac is not None else r.uniform(.3, .7) if W > 120 else r.uniform(.42, .58); xa, xb = -W * f, W * (1 - f)
    P = np.array([[xa, 0.], [xb, 0.], [xb, D], [xa, D]]); O = Obra(r, "civil"); F = {"r": r, "obra": O, "P": P, "contorno": P.copy(), "zona": P.copy(), "bando": "civil", "clase": "industria", "vocación": voc, "modo": modo, "b": b, "U": 8.6 if modo == "factoría" else 2 * b - .4, "claros": np.zeros((0, 6)), "solares": [], "pretiles": [], "arboles": [], "cabos": [], "pav": [], "líneas": [], "números": [], "fila": [], "alveolos": [], "helis": [], "torres": [], "gasto": float(r.beta(2, 3)), "berma": str(r.choice(["grava", "hierba", "hormigón"])), "abiertos": ()}
    e = ESTILOS[modo]; k = [q for q in e if O.piezas_muro(q)]; F["estilo"] = str(r.choice(k, p=np.array([e[q] for q in k]) / sum(e[q] for q in k))); F["partido"], V, R = calles(r, xa, xb, D, b, trazado); F["claros"] = np.vstack([F["claros"], [0., 4., 0., 1., 8., 4.]]); H = []; G = {"x": [v for q in R for v in q[:2]], "z": [v for q in R for v in q[2:4]]}
    for q in R: H += hileras(r, q, V, b, 0, G)
    if not H or any(q > 6. * i for i, q in enumerate(servida(V, H, b))): return None          # toda calle enlaza con la de la puerta y toda parcela da a una calle
    F["viales"] = [{"Q": np.array([p, q], float), "kind": "asfalto", "w": 8.} for p, q in V]; F["cabos"].append(((-b, 0.), (b, 0.), F["U"]))
    for p, q in V:                                             # cada calle que muere en el borde lleva su tramo de cerca
        for m in (p, q):
            if m == (0., 0.): continue
            if abs(m[0] - xa) < .1 or abs(m[0] - xb) < .1: F["cabos"].append(((m[0], m[1] - b), (m[0], m[1] + b), 0.))
            elif abs(m[1] - D) < .1 or abs(m[1]) < .1: F["cabos"].append(((m[0] - b, m[1]), (m[0] + b, m[1]), 0.))
    for v in F["viales"]:                                      # la calzada no llega a rozar la cerca del fondo
        q = v["Q"]; t = uno(q[1] - q[0])
        for i, s in ((0, 1.), (1, -1.)):
            if np.linalg.norm(q[i]) > 1. and (min(abs(q[i][0] - xa), abs(q[i][0] - xb)) < .1 or min(abs(q[i][1] - D), abs(q[i][1])) < .1): q[i] = q[i] + t * s * 4.5
    j = [i for i, (c0, g, L, d) in enumerate(H) if min(np.linalg.norm(c0 - [s * b, 0.]) if True else 0 for s in (-1, 1)) < 1.5 or min(np.linalg.norm(c0 + rot(g)[:, 0] * L - [s * b, 0.]) for s in (-1, 1)) < 1.5]; j = [i for i in j if H[i][1] in (90., 270.) and H[i][3] <= TEMAS["portería"][5]]
    if modo == "factoría" and j: F["hilera_puerta"] = int(r.choice(j)); F["portería"] = 1.
    puerta(F); puebla(r, F, H, voc, "portería" if "hilera_puerta" in F else None); cercas(F); finales(F); farolas(F); acera(F); remata(F); return F


def remata(F):
    """Bordillos, limpieza de calles y las huellas del uso."""
    O = F["obra"]; F["eje"] = F["viales"][0]["Q"]; n0 = O.n; bases.bordillos(F); F["fuera_de_calle"] = 0
    from .aerodromo import _libra
    F["fuera_de_calle"] = _libra(F, ("cerca", "tabique", "poste", "fin", "hoja")); O.matas = [(a, b, s * np.array([-uno(b - a)[1], uno(b - a)[0]]), MURO[e]["t"], .25 + .75 * F["gasto"]) for a, b, e in F["cercas"] for s in (-1, 1)]; F["hechos"] = {}
    for S in F["solares"]:
        for k, v in S.cuenta.items(): F["hechos"][k] = F["hechos"].get(k, 0) + v


# ---------------------------------------------------------------- sitio en el mapa
from contextlib import contextmanager


@contextmanager
def paquetes(W):
    """Mientras se proyecta una obra civil se puede tirar de las naves y del material de los paquetes, salvo que el mapa se pida solo con el juego base."""
    from .obra import MIL
    a = dict(MIL); seco = W.cfg.entorno in ("arido", "tropical", "sabana"); si = permitidos(W.cfg); MIL.update(atc="ArmaTerrainCore" in si, civil=tuple(k for k in (("RailEnfusionRedux",) if seco else ("MinusBuildingPack", "RailEnfusionRedux")) if k in si))
    try: yield
    finally: MIL.update(a)


def malla(W, orilla=34., pueblo=42.):
    """Lo que decide el sitio de una gran obra civil, en celdas de 16 m."""
    from .core import CELL
    from .militar import mancha
    c = 16.; k = int(c / CELL); h = nd.gaussian_filter(W.H, 3)[::k, ::k].astype(np.float64); n = h.shape[0]; X, Z = np.meshgrid(np.arange(n) * c, np.arange(n) * c); mar = W.H[::k, ::k] < W.alto(2.4); l = nd.label(~mar)[0]; ha = np.bincount(l.ravel()); ha[0] = 0; firme = l == ha.argmax(); D = np.array([np.hypot(X - N["p"][0], Z - N["p"][1]) - N["r"] for N in W.nuclei] or [np.full((n, n), 1e4)]); j = D.argmin(0); pu = D.min(0); C = np.array([N["p"] for N in W.nuclei] or [np.zeros(2)], float)
    t = np.stack([C[j][..., 0] - X, C[j][..., 1] - Z], -1); t /= np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1.); borde = np.minimum.reduce([X, Z, W.cfg.size - X, W.cfg.size - Z]); rail = getattr(W, "rail_d", np.full(W.H.shape, 1e3))[::k, ::k]; no = ~firme | (W.river_d[::k, ::k] < orilla) | (borde < 60) | (pu < pueblo) | (rail < 40)
    for F in W.reservas: no |= mancha(W, F["todo"], 90.)[::k, ::k]
    peso = np.array([N["size"] for N in W.nuclei] or [1.])[j]; return {"c": c, "h": h, "X": X, "Z": Z, "no": no, "pu": pu, "t": t, "peso": peso / max(peso.max(), 1.), "n": n}


def busca(W, C, G, r, lejos=(60., 300.), llano=.005, cuesta=1.4, paso=15.):
    """El contorno C, probado en todo el mapa y en veinticuatro rumbos: gana donde menos tierra hay que mover, a las afueras de un pueblo grande y con la puerta de cara a él."""
    from .militar import _nucleo, abierta, empinada
    c, h, n = G["c"], G["h"] - G["h"].mean(), G["n"]; h2 = h * h; no8 = G["no"].astype(np.uint8); out = []; f2 = lambda A, K: cv2.filter2D(A, cv2.CV_64F, K, borderType=cv2.BORDER_REPLICATE)
    for a in np.arange(0, 360, paso) + r.uniform(0, paso):
        A, o = _nucleo({"P": C}, a, c, 14.); m = A.shape[0]
        if m >= n - 2: continue
        ok = cv2.filter2D(no8, cv2.CV_32F, A.astype(np.float32), borderType=cv2.BORDER_CONSTANT) < .5; ok[:m // 2] = ok[-(m // 2):] = False; ok[:, :m // 2] = ok[:, -(m // 2):] = False
        if not ok.any(): continue
        K = A / A.sum(); y, x = np.mgrid[:m, :m] - m // 2; x, y = x * c, y * c; x, y = x - (K * x).sum(), y - (K * y).sum(); xx, yy, xy = (K * x * x).sum(), (K * y * y).sum(), (K * x * y).sum(); m0, mx, my, m2 = f2(h, K), f2(h, K * x), f2(h, K * y), f2(h2, K); D = xx * yy - xy * xy; gx, gy = (yy * mx - xy * my) / D, (xx * my - xy * mx) / D; s = np.hypot(gx, gy); E = np.sqrt(np.maximum(m2 - m0 ** 2 - gx * mx - gy * my, 0) + np.maximum(s - llano, 0) ** 2 * (xx + yy) / 2); d = -rot(a)[:, 1]
        # dónde queda la puerta respecto del pueblo, y a qué distancia
        s = np.where(ok, -cuesta * E - 1.2 * np.clip((lejos[0] - G["pu"]) / 40., 0, 1) - 1.3 * np.clip((G["pu"] - lejos[1]) / 260., 0, 2.5) + .7 * (G["t"] @ d) + 1.1 * G["peso"] + r.random((n, n)) * .3, -99.)
        for j in np.argsort(-s.ravel())[:60:12]:
            i, l = divmod(int(j), n)
            if s[i, l] > -90 and abierta(W, np.array([l * c, i * c]) - o, d, 28.) and (em := empinada(W, np.array([l * c, i * c]) - o, d, 28., float(m0[i, l] + G["h"].mean()))) < .34: out.append((float(s[i, l]) - 9. * max(0., em - .06), float(a), np.array([l * c, i * c]) - o, float(E[i, l])))
    return sorted(out, key=lambda t: -t[0])[:14]


def rasante(W, P, llano=.005, cota=None):
    """El plano que menos tierra mueve bajo un recinto, sin pasar de esa pendiente. (centro, coeficientes, media y máximo de lo que se mueve)"""
    from .core import CELL
    from .militar import mancha
    m = mancha(W, P, 6.); z, x = np.nonzero(m); H = W.H[m].astype(float); o = np.array([x.mean(), z.mean()]) * CELL; A = np.c_[x * CELL - o[0], z * CELL - o[1], np.ones(len(x))]; k = np.linalg.lstsq(A, H, rcond=None)[0]; s = np.hypot(*k[:2]); k[:2] *= min(1., llano / max(s, 1e-9)); k[2] = float(np.median(H - A[:, :2] @ k[:2])) if cota is None else cota; k[2] = max(k[2], float(W.alto(3.)) + np.abs(A[:, :2] @ k[:2]).max()); q = np.abs(H - A @ k); return o, k, float(q.mean()), float(np.percentile(q, 97))


def nivela(W, F, a, g, o, k, talud=.5, R_=64., quien="obra civil", rail=None, orilla=(7., 8.)):
    """Explanada en el plano elegido, con desmontes y terraplenes que se pierden en la ladera y la entrada a la misma cota."""
    from .core import CELL, pega, smooth01
    from .militar import mancha
    rail = getattr(W, "rail_d", np.full(W.H.shape, 1e3)) if rail is None else rail; M = mancha(W, F["mundo"], 6.) & (rail > sum(orilla)); M |= mancha(W, np.asarray(g) + np.array([[-11., 0.], [11., 0.], [11., -14.], [-11., -14.]]) @ rot(a).T, 1.) & (W.river_d > 17.) & (rail > 15.); C = np.nonzero(M); lo = np.maximum(np.array([C[0].min(), C[1].min()]) - int(R_ / CELL), 0); hi = np.minimum(np.array([C[0].max(), C[1].max()]) + int(R_ / CELL) + 1, W.n); w = (slice(lo[0], hi[0]), slice(lo[1], hi[1])); m = M[w]; H = W.H[w].astype(float); Z, X = np.mgrid[w]; P = k[0] * (X * CELL - o[0]) + k[1] * (Z * CELL - o[1]) + k[2]; D = nd.distance_transform_edt(~m) * CELL
    ab = np.interp(D, [0, 3, 13, 30, 48, R_ + 20], np.cumsum([0, .1, 10 * talud, 17 * (talud + .15), 18 * (talud + .6), (R_ - 28) * (talud + 2.)])); N = np.where(m, P, np.clip(H, P - ab, P + ab)); q = N - H; q = np.where(D > 0, nd.gaussian_filter(q, 2.2) * smooth01(D / 7) + q * (1 - smooth01(D / 7)), q); q *= np.where(m, 1., smooth01((W.river_d[w] - 8) / 9) * smooth01((rail[w] - orilla[0]) / orilla[1]) * smooth01((R_ - D) / 14)); pega(W, w, H + q, quien); return float(np.abs(q)[m].mean()), float(np.percentile(np.abs(q)[m], 97))


TAMAÑO = (((90, 132), (70, 102)), ((140, 192), (106, 160)), ((206, 285), (160, 222)))
VOCACIÓN = {"templado": {}, "arido": {"combustible": 2., "construcción": 2., "madera": 0., "grano": .4, "reciclaje": 1.6}, "montana": {"madera": 2.6, "construcción": 1.8, "grano": .2, "logística": .6}, "tropical": {"madera": 2., "combustible": 1.5, "energía": .5}, "mediterraneo": {"construcción": 1.5, "logística": 1.4}, "artico": {"energía": 1.8, "combustible": 1.7, "grano": 0.}, "costero": {"logística": 1.6, "madera": 1.3}, "urbano": {"logística": 1.8, "metal": 1.6, "mixta": 1.6, "grano": .4}}


def decide(W, r):
    """Cuántas zonas y de qué tamaño. En las referencias hay 166 en 18 mapas: casi nunca una sola."""
    q = str(getattr(W.cfg, "industria", "auto") or "auto"); km2 = float((W.H > 1).mean()) * (W.cfg.size / 1000) ** 2
    if q in ("no", "0"): return []
    if q == "auto":
        p = {"urbano": 1., "arido": .62, "montana": .6, "tropical": .6}.get(W.cfg.entorno, .85); n = int(r.random() < p * min(km2 / 4., 1.)); n += n * int(r.random() < (km2 - 8.) / 14.) + n * int(r.random() < (km2 - 22.) / 30.) + n * (W.cfg.entorno == "urbano" and km2 > 8.)
    else: n = int(q) if q.isdigit() else 1 + (km2 > 12.)
    T = []
    for i in range(n): p = np.array([.5, .5, 0.] if km2 < 8. else [.2, .5, .3] if i == 0 else [.45, .42, .13]); p = p * ([.5, 1., 1.8] if W.cfg.entorno == "urbano" else [1.3, 1., .5] if W.cfg.entorno in ("montana", "tropical") else [1, 1, 1]); T.append(int(r.choice(3, p=p / p.sum())))
    return sorted(T, reverse=True)


def trazar(W):
    """Las zonas industriales del mapa: primero se busca dónde cabe el rectángulo sin mover media ladera y después se proyecta para ese sitio."""
    from . import aerodromo
    r = rng(W.cfg, "industria"); T = decide(W, r); W.log["industria"] = []; pedido = str(getattr(W.cfg, "industria", "auto") or "auto") != "auto"; ya = []
    with paquetes(W):
        for t in T:
            hecho = False; G = malla(W)
            for i in range(4):                                 # si no cabe la grande, una menor
                (w0, w1), (d0, d1) = TAMAÑO[max(t - i // 2, 0)]; w, d = r.uniform(w0, w1), r.uniform(d0, d1)
                if max(w, d) > W.cfg.size * .16: continue
                f = r.uniform(.3, .7) if w > 120 else r.uniform(.42, .58); C = np.array([[-w * f, 0.], [w * (1 - f), 0.], [w * (1 - f), d], [-w * f, d]]); Q = []
                for s, a, g, E in busca(W, C, G, r)[:9]: o, k, me, pe = rasante(W, g + C @ rot(a).T); Q.append((pe + 1.5 * me - .8 * s, len(Q), a, g, o, k, pe))
                Q = [q for q in sorted(Q, key=lambda q: q[:2]) if q[6] < (9. if pedido else 6.5)]
                if not Q: continue
                P = {v: VOCACIÓN.get(W.cfg.entorno, {}).get(v, 1.) * (.25 if v in ya else 1.) for v in TIERRA_ADENTRO}; F = next((F for F in (proyecta(r, w, d, bases.sorteo(r, P), frac=f) for _ in range(6)) if F and not F["obra"].rendijas() and not F["obra"].huecos), None)
                if F is None: continue
                _, _, a, g, o, k, pe = Q[0]; asienta(W, F, a, g, o, k, "zona industrial", 28.); ya.append(F["vocación"]); W.log["industria"].append({"vocación": F["vocación"], "modo": F["modo"], "planta": F["partido"], "ha": round(w * d / 1e4, 1), "piezas": F["obra"].n, "empresas": [S.tema for S in F["solares"]], "desmonte": F["desmonte"], "máx": round(pe, 1)}); hecho = True; break
            if not hecho: W.log["industria"].append("sin sitio")


def asienta(W, F, a, g, o, k, tipo, recta, **kw):
    """Nivela el sitio y deja la obra civil registrada como las demás grandes instalaciones."""
    from . import aerodromo
    F.update(a=float(a), g=np.asarray(g, float), mundo=np.asarray(g) + F["contorno"] @ rot(a).T); F["obra"].llano = True; mv = nivela(W, F, a, g, o, k, **kw); aerodromo.registra(W, F, a, g, mv, recta, tipo); return F


def planta(S, F):
    """Los árboles de las aceras y de los jardines, de las especies de la comarca."""
    from . import identidad
    W, r = S.W, F["r"]; R = rot(F["a"]); N = [str(n) for n in dict.fromkeys(x for v in identidad.PAPEL.values() for x in v[3].split())]
    if not N or not F.get("arboles"): return 0
    N = [str(n) for n in r.permutation(N)[:2]]; age = r.uniform(.55, .95); return sum(S.spot("Árboles", N[int(r.random() < .2) % len(N)], *(F["g"] + R @ np.array([x, z])), r.uniform(0, 360), float(np.clip(r.normal(age, .1), .4, 1.05)), m=.1) is not None for x, z, *_ in F["arboles"])
