"""El surtido de cada casa: que ninguna pieza se repita hasta cansar.

En las referencias ningún trasto menudo aparece en más de una cuarta parte de las casas (la mediana de los cubos es cero). Aquí cada familia tiene su tope: en qué parte
de los solares puede salir y cuántas veces en uno solo. Cuando una composición pide lo que ya cansa, se pone en su lugar otra cosa del mismo tamaño que le cuadre a quien
vive allí, y de las que cuadran, la menos vista hasta entonces."""
import re

import numpy as np

from .core import has, trad
from .solid import box

AIRE = (("(TrashBin_01|TrashBin_03|BinStreet)", 14.), ("TrashBin_02", 9.), ("PhoneBooth", 160.), ("PosterColumn", 85.), ("PostOfficeBox", 90.), ("HydrantStreet", 48.), ("MessageBoard", 34.), ("AshtrayStreet", 40.), ("SignHeritage", 90.))          # metros que se guardan entre sí dos piezas públicas de la misma clase, aunque las pongan escenas distintas
_AIRE = {}


def guarda(name):
    """(familia, metros) de una pieza que no se pone dos veces en el mismo sitio, o None. El cubo de cada casa solo se aparta del de al lado."""
    if name not in _AIRE: _AIRE[name] = next(((f, 4. if f == "TrashBin_02" else d) for f, d in AIRE if re.match(f, name)), None)
    return _AIRE[name]

COLA = re.compile(r"(_(US|USSR|FIA|EP1|E|V?\d+|v\d+|\dx\d+x\d+|blue|red|green|yellow|white|grey|brown|orange|pink|rust|rusty|rusted|purple|ivory|black|dst|old|open|closed|empty|full|patched|plain|base|small|medium|large|long|short|Worn|Painted|Wood|wood|[A-Z]))+$")
NATURAL = re.compile(r"^([ptbcgs]_|T_|Vegetable|Hotbed|\w*Crop_|Grave|Hay|Manure|Gravel|Sand|Net|Clothes)")
familia = lambda n: COLA.sub("", n)

# en qué parte de los solares puede verse cada familia, como mucho, y cuántas veces en uno
CUOTA = {"Bucket": (.14, 1), "BarrelMetal": (.12, 3), "GasTank": (.1, 2), "WateringCan": (.18, 1), "Broom": (.16, 1), "RakeManure": (.16, 1), "WoodKindling": (.2, 2), "BasketWicker": (.22, 2), "BoxWooden": (.22, 1), "SackUniversal": (.24, 3), "SackUniversal_01_Pile": (.2, 1), "CardboardBox": (.2, 2), "Cardboard": (.2, 1),
         "Cardboard_Pile": (.26, 2), "PaintCan": (.12, 2), "LadderWooden": (.16, 1), "Stool": (.16, 1), "BasketLaundry": (.18, 1), "BeerBottle": (.12, 1), "BeerBottle_01_group": (.14, 1), "Jerrycan": (.16, 2), "Litter": (.3, 2), "GarbageGeneric_01_sparse": (.14, 1), "WoodenBoxCluttered": (.16, 1), "Wheelbarrow": (.2, 1),
         "ToolBox": (.14, 1), "Crate": (.3, 6), "TrashBin": (.5, 2), "FlowerpotFlowers_01_tagetes": (.24, 3), "FlowerpotFlowers_01_begonia": (.26, 3), "LogChopping": (.24, 1), "Pallet": (.2, 2), "SackTruck": (.14, 1), "BenchWooden": (.36, 2), "LitterInterior": (.12, 2), "vase_loam": (.3, 3), "Tire_Stack": (.16, 1), "HayBale_01_square": (.24, 4)}
LIBRE = (.34, 3)                             # lo que no está en la lista

# para qué sirve cada cosa: lo que falta se suple con algo que haga el mismo papel, no con lo que ocupe lo mismo
PAPEL = [(k, re.compile("^(" + v + ")")) for k, v in (("huerta", "\\w*Crop_"), ("asiento", "Stool|Chair|Bench|Armchair|DeckChair|Lounger|AirMattress|Blanket"), ("flor", "Flowerpot|PlantRoom|ConcreteTreepot"), ("leña", "WoodKindling|Crate_Firewood|LogChopping|WoodLog|WoodPile|WoodHolder|CartSawmill"), ("rueda", "Tire|Chock|HydraulicCarJack|EngineCrane|GasWelder|AirCompressor|PalletJack|S105_wheel"), ("taller", "ToolBox|Workbench|BenchDrill|TableWorkshop|TableSaw"),
         ("apero", "Wheelbarrow|RakeManure|Broom|Scythe|SackTruck|Ladder|Stepladder|Cart_|LawnMower|WateringCan"), ("fluido", "BarrelMetal|BarrelFuel|GasTank|Jerrycan|PaintCan|BeerKeg|Boiler|MilkCan"), ("chatarra", "Radiator|\\w*Sink|TVSet|Freezer|Fridge|Heater|Nightstand|Washing|Stove|Bathtub|Garbage|Litter|TrashBin|AshtrayStreet|Suitcase"), ("obra", "Brick|Pallet|ConeTraffic|CableReel|Plank|Cardboard"), ("animal", "HayBale|Trough|Birdhouse|Beehive|Hutch|DogHouse|AnimalHide|BarkBeetle"), ("pesca", "Fishing|Lobster|Paddle|LifeBuoy"), ("juego", "SkewerGrill|old_bike|Playground"), ("envase", "Bucket|Basket|Crate|Box|WoodenBox|CardboardBox|Sack|Chest|Carrier|SodaBottle|BeerBottle|PotOld|vase|Mailbox|WoodHolder"))]
SUPLE = {"huerta": {"huerta"}, "asiento": {"asiento", "envase"}, "flor": {"flor"}, "leña": {"leña", "apero"}, "rueda": {"rueda", "taller", "fluido"}, "taller": {"taller", "rueda", "envase"}, "apero": {"apero", "envase"}, "fluido": {"fluido", "envase"}, "chatarra": {"chatarra", "obra"}, "obra": {"obra", "envase", "taller"}, "animal": {"animal", "envase", "apero"}, "pesca": {"pesca", "envase"}, "juego": {"juego", "asiento"}, "envase": {"envase", "apero", "flor"}}
CACHARRO = {"descuidada", "de obras", "mecánico", "industria", "granja"}          # solo a ellos les sobra una caldera o un radiador en el patio


def papel(n): return next((k for k, x in PAPEL if x.match(n)), "envase")


PUBLICO = {"plaza", "parque", "campo", "cementerio", "mercado", "calle", "monte"}
COMUN = "Stool_02 WoodenBoxCluttered_04 WoodenBoxCluttered_05 Chest_01 Crate_01_ivory Crate_Bottles_01 CarrierFood_01 WoodKindling_Crate_01 PotOld_01 SodaBottle_01 BoxWooden_Cluttered_01 CrateWooden_02_1x1x1 PlantRoom_02 GasTank_01_blue MilkCan_01 FlowerpotFlowers_01_begonia_white BeerKegMetal_01 old_bike"
POOL = {"hortelano": "CabbageCrop_01 CapsicumCrop_01 TomatoCrop_01 Crate_Firewood_01 SackUniversal_01 Wheelbarrow_01 BasketWicker_01_wood Cart_01 Birdhouse_01 Scythe_01", "mecánico": "ToolBox_01_red ToolBox_01_grey Tire_UAZ469_pile Tire_M151A2 Tire_M998 Tire_BTR70 Chock_01_red Chock_01_yellow BenchDrill_01_set Boiler_01 EngineCrane_01 BarrelMetal_01_grey HydraulicCarJack_01 Workbench_Vice_01 GasWelder_01",
        "leñador": "CartSawmill_01_log CartSawmill_01_transport WoodLog_01_A Crate_Firewood_01 SackTruck_01 ToolBox_01_grey BarkBeetleTrap_E_01", "jubilados": "FlowerpotFlowers_01_begonia_pink FlowerpotFlowers_01_tagetes_yellow ChairOld_01 PlantRoom_01 Birdhouse_01 Suitcase_01 ChairRecreation_01_white CarrierFood_01",
        "familia": "ChairRecreation_01_red ChairRecreation_01_white AirMattress_01_red BlanketBeach_01_red Suitcase_01 Crate_01_red Crate_01_yellow PlantRoom_01 SkewerGrill_01 TrashBinAnimal_01_USSR", "de obras": "ConeTraffic_01_red ConeTraffic_01_stack ToolBox_01_red BrickPile_01_Medium Pallet_01 SackTruck_01 Cardboard_05 Crate_Paint_01 BathroomSink_01 Radiator_01 Boiler_01",
        "descuidada": "TVSet_01 Boiler_01 ChairOld_02 ChairOld_02_ruined Suitcase_01 Tire_UAZ469_pile Tire_M151A2 GarbageGeneric_01_sparse Freezer_01 Heater_01_green Sink_01 Cardboard_02 Nightstand_02", "criador": "MilkCan_01 Trough_01 HayBale_01_square_small Crate_Firewood_01 SackTruck_01 Scythe_01 Cart_01 AnimalHide_01 SackUniversal_01",
        "apicultor": "Beehive_01_small_red Beehive_01_small_green Beehive_01_small_blue Crate_Bottles_01 BoxWooden_01 WoodHolder_01", "pescador": "FishingBuoy_01 FishingRope_01 Crate_01_white LobsterTrapWooden_01 LobsterTrapWooden_02 Paddle_01 LifeBuoy_01_set BarrelMetal_01_blue", "granja": "MilkCan_01 HayBale_01_square_small Cart_01 Trough_01 Scythe_01 Tire_UAZ469_pile SackTruck_01 Crate_Firewood_01 BarrelFuel_01_closed_old ToolBox_01_grey",
        "servicio": "Crate_01_green Crate_01_white Crate_01_yellow Crate_Bottles_01 BeerKegMetal_01 BeerKegMetal_01_big SackTruck_01 CardboardBoxStack_01 ShoppingBasket_01_red Pallet_01 AshtrayStreet_01", "industria": "ToolBox_01_red ToolBox_01_grey ConeTraffic_01_stack ConeTraffic_01_red Chock_02_yellow_old CardboardBoxStack_01 SackTruck_01 Tire_M998 Boiler_01 BarrelFuel_01_closed_old CableReelWooden_01 GasWelder_01 PalletJack_01"}
POOL = {k: list(dict.fromkeys(v.split())) for k, v in {**POOL, "": COMUN}.items()}


def _bulto(n): B = box(n); return max(B[3] - B[0], B[5] - B[2]), B[4]


class Surtido:
    """Lleva la cuenta de qué se ha puesto y dónde."""

    def __init__(s, r): s.r, s.solares, s.donde, s.usos, s.cambios, s.quitados, s.hist = r, {}, {}, {}, 0, 0, []; s.pool = {k: [n for n in v if has(n) and trad(n) == n] for k, v in POOL.items()}          # lo que hay con los paquetes de este mapa y se ve por aquí

    def cabe(s, f, k):
        c, m = CUOTA.get(f, LIBRE); D = s.donde.get(f, ()); return s.solares[k].get(f, 0) < m and (k in D or len(D) + 1 <= c * (len(s.solares) + 4))

    def apunta(s, f, k): s.solares[k][f] = s.solares[k].get(f, 0) + 1; s.donde.setdefault(f, set()).add(k); s.usos[f] = s.usos.get(f, 0) + 1; s.hist.append((f, k))

    def deshaz(s, n):
        """Lo que al final no cupo no cuenta."""
        for f, k in s.hist[n:]:
            s.usos[f] -= 1; s.solares[k][f] -= 1
            if not s.solares[k][f]: s.donde[f].discard(k)
        del s.hist[n:]

    def manda(s, n, k, tema=""):
        """¿Puede salir aquí la pieza principal de una escena? Si ya cansa, la escena entera deja su sitio a otra."""
        if NATURAL.match(n) or tema in PUBLICO or _bulto(n)[0] > 2.4: return True
        f = familia(n); s.solares.setdefault(k, {})
        if not s.cabe(f, k): return False
        s.apunta(f, k); return True

    def da(s, n, k, tema=""):
        """La pieza que toca poner donde se pedía n: ella misma, otra que cuadre o ninguna."""
        if NATURAL.match(n): return n
        if tema in PUBLICO: return n if familia(n) not in ("Bucket", "BarrelMetal", "GasTank") or s.r.random() < .15 else None          # en lo público cada pieza es la que es, y nadie deja cubos
        w, h = _bulto(n); f = familia(n); s.solares.setdefault(k, {})
        if w > 2.4 or s.cabe(f, k): s.apunta(f, k); return n
        va = SUPLE[papel(n)]; P = [q for q in s.pool.get(tema, []) + s.pool[""] if papel(q) in va and (tema in CACHARRO or papel(q) != "chatarra") and familia(q) != f and s.cabe(familia(q), k) and s.solares[k].get(familia(q), 0) < 2 and _bulto(q)[0] <= 1.35 * w + .3 and _bulto(q)[1] <= max(2.2, 1.5 * h)]
        if not P or s.r.random() < .22: s.quitados += 1; return None
        p = np.array([1 / (1. + s.usos.get(familia(q), 0)) ** .7 for q in P]); q = str(P[int(s.r.choice(len(P), p=p / p.sum()))]); s.apunta(familia(q), k); s.cambios += 1; return q

    def resumen(s): n = max(len(s.solares), 1); T = sorted(((round(100 * len(v) / n), f) for f, v in s.donde.items()), reverse=True); return {"solares": len(s.solares), "familias": len(s.donde), "cambios": s.cambios, "quitados": s.quitados, "más vistas": T[:12]}
