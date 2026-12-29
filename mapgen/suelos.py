"""Materiales de suelo propios. Se declaran en el addon del mapa y usan texturas del juego base, teñidas por la imagen de satélite del terreno.

El prefijo del nombre (Grass, Dirt, Rock…) dice a qué familia pertenece: de ella dependen la mezcla entre vecinos y la hierba en tres dimensiones."""
import json
from functools import lru_cache

from .core import DATA


@lru_cache(None)
def oficiales(): return json.loads((DATA / "materiales.json").read_text("utf8"))


N = None          # quita el parámetro
# nombre: (material oficial del que parte, color medio en la imagen de satélite, cambios)
PROPIOS = {
    # tierras secas
    "Dirt_Arena": ("Dirt_01", (178, 152, 114), {"ScaleUV": "5", "ClutterConfig": N}), "Dirt_Clara": ("Dirt_02", (150, 127, 94), {"ClutterConfig": N}), "Dirt_Pisada": ("Dirt_03", (139, 118, 89), {"ClutterConfig": N}), "Dirt_Parda": ("Dirt_01", (128, 107, 78), {}),
    "Pebbles_Desierto": ("Pebbles_02", (146, 126, 97), {"ClutterConfig": N}), "Pebbles_Rambla": ("Pebbles_02", (158, 142, 116), {}), "Debris_Arida": ("Debris_Rock_01", (143, 121, 92), {}), "Rock_Arida": ("Rock_01", (139, 116, 88), {}), "Debris_Roja": ("Debris_Rock_01", (146, 104, 74), {}), "Rock_Roja": ("Rock_01", (142, 98, 70), {}),
    "Grass_Seca": ("Grass_02_aut", (146, 129, 90), {"PlantMat": "cp_grass_beach", "ClutterConfig": "@Grass_02_aut"}), "Grass_Estepa": ("Grass_02_aut", (134, 118, 80), {"PlantMat": "cp_MountainGrass_01_aut", "ClutterConfig": "@MountainGrass_01_aut"}), "Grass_Oasis": ("Grass_01", (92, 94, 56), {}), "Crop_Trigo_Seco": ("Crop_Field_01", (152, 132, 84), {}), "Crop_Verde": ("Grass_02", (84, 98, 46), {"PlantMat": "cp_wheat_01"}),
    # Mediterráneo
    "Grass_Agostada": ("Grass_02_aut", (128, 115, 74), {}), "Grass_Agostada_Corta": ("Grass_01_aut", (118, 108, 72), {}), "Grass_Garriga": ("Grass_01_aut", (108, 100, 66), {"PlantMat": "cp_MountainGrass_01_aut", "ClutterConfig": "@MountainGrass_02_aut"}), "Dirt_Rossa": ("Dirt_02", (134, 92, 64), {"ClutterConfig": N}), "Rock_Caliza": ("Rock_01", (150, 143, 128), {}), "Debris_Caliza": ("Debris_Rock_01", (148, 139, 121), {}),
    # trópico
    "Dirt_Laterita": ("Dirt_02", (126, 76, 48), {}), "Dirt_Barro": ("Dirt_01", (88, 68, 47), {}), "Grass_Selva": ("Grass_03", (66, 82, 36), {}), "Grass_Pasto": ("Grass_02", (82, 96, 44), {}), "Grass_Humeda": ("Grass_01", (72, 86, 42), {}), "Forest_Selva": ("ForestDeciduous_02", (50, 48, 28), {"ClutterConfig": "@Grass_03"}), "Forest_Manglar": ("ForestDeciduous_01_Base", (58, 48, 34), {"ClutterConfig": "@Grass_03"}), "Crop_Arroz": ("Grass_02", (92, 112, 44), {"PlantMat": "cp_wheat_01"}), "Crop_Rastrojo": ("Crop_Field_02", (120, 104, 62), {}),
    # bosque templado: la hojarasca oficial tira a teja vista desde lejos
    "Forest_Hojarasca": ("ForestDeciduous_02", (88, 76, 50), {"ClutterConfig": "@Grass_03"}),          # con la mata menuda del herbazal: las placas de hojas del bosque oficial son teja y saltan a la vista sobre este tono
    "Forest_Hojarasca_aut": ("ForestDeciduous_02", (88, 76, 50), {"ClutterConfig": "@Grass_02_aut"}),
    # Norte
    "Dirt_Nieve": ("Dirt_01", (214, 220, 228), {"Color": "0.90 0.94 0.97 1", "BCRMap": "=BCRMiddleMap", "NHOMap": "Debris_Rock_01", "NHOMiddleMap": "Debris_Rock_01", "ScaleUV": "4.6", "ParallaxScale": "0.04", "ClutterConfig": N, "DielectricReflectance": "0.02", "MiddleScaleUV": "90", "MiddleNOPower": "0.45", "MiddleBCRBlend": "0"}),
    "Grass_Nevada": ("Grass_02_aut", (196, 196, 190), {"PlantMat": "cp_MountainGrass_03_aut", "ClutterConfig": N}), "Grass_Tundra": ("Grass_02_aut", (104, 92, 60), {"PlantMat": "cp_MountainGrass_03_aut", "ClutterConfig": "@MountainGrass_03_aut"}), "Grass_Turbera": ("Grass_01_aut", (94, 78, 46), {"PlantMat": "cp_MountainGrass_01_ForHeather", "ClutterConfig": "@MountainGrass_02_aut"}), "Rock_Artica": ("Rock_01", (112, 112, 112), {}), "Debris_Artica": ("Debris_Rock_01", (118, 117, 114), {}),
}


# Medido en el motor con una carta de losas: brillo de la imagen de satélite y tono de la textura media con los que cada familia da el color pedido.
TONO = {"Dirt_01": (.375, .14), "Dirt_02": (.29, .14), "Dirt_03": (.32, .2), "Pebbles_02": (.44, .46), "Rock_01": (.42, .54), "Debris_Rock_01": (.42, .48), "ForestDeciduous_02": (.18, .27), "ForestDeciduous_01_Base": (.1, .46), "Crop_Field_01": (.36, None), "Dirt_Nieve": (.31, .15)}
SAT = .4          # la imagen de satélite de los mapas oficiales es más oscura que el suelo que se ve


def emat(nombre, color=None):
    """Texto del material y referencias que usa."""
    base, _, cambios = PROPIOS[nombre]; O = oficiales(); d = {k: v for k, v in O["suelos"][base].items() if k not in ("clase", "MiddleColor")}; b, m = TONO.get(nombre, TONO.get(base, (.5, None))); d.update({"SatMapBlend": "1", "SatMapBrightness": f"{b:.3f}"}); d.update({"MiddleColor": f"{m:.3f} {m:.3f} {m:.3f} 1"} if m else {})
    for k, v in cambios.items():
        if v is None: d.pop(k, None)
        elif v.startswith("="): d[k] = d[v[1:]]
        elif v.startswith("@"): d[k] = O["suelos"][v[1:]][k]
        elif k == "PlantMat": d[k] = PLANTA[v]
        elif k in ("NHOMap", "NHOMiddleMap", "BCRMap") and v in O["suelos"]: d[k] = O["suelos"][v][k]
        else: d[k] = v
    return "TerrainMaterial {\n" + "".join(f" {k} {v}\n" for k, v in d.items()) + "}\n"


PLANTA = {v["PlantMat"].rsplit("/", 1)[-1][:-6]: v["PlantMat"] for v in oficiales()["suelos"].values() if "PlantMat" in v}


def matas(n):
    """El juego de matas y piedras sueltas que trae un suelo, o nada."""
    b, _, c = PROPIOS.get(n, (n, None, {})); c = c.get("ClutterConfig", "@" + b); return c and oficiales()["suelos"].get(c[1:], {}).get("ClutterConfig", "").rsplit("/", 1)[-1].removesuffix('.conf"') or None


def modelos(n):
    """Los modelos de mata que trae un suelo. El motor solo dibuja 32 distintos a la vez."""
    return frozenset(oficiales()["matas"].get(matas(n), ()))


def hojarasca(names):
    """El motor dibuja a la vez 32 modelos de mata como mucho, contando los bloques que hay 160 m a la redonda, y se calla los que pasan de ahí. Donde la hierba es de otoño o está agostada, la hojarasca toma las matas de esa hierba: con las verdes, que nadie más lleva, un bosque mezclado pasaba de 32 y dejaba especies sin dibujar."""
    return "Forest_Hojarasca_aut" if any((matas(n) or "").endswith(("Grass_01_aut", "Grass_02_aut")) for n in names) else "Forest_Hojarasca"


def color(n):
    """Color de la imagen de satélite que da en pantalla el color pedido."""
    if n not in PROPIOS: return None
    lin = [(c / 255 + .055) / 1.055 for c in PROPIOS[n][1]]; return tuple(255 * max(1.055 * (SAT * max(c, .04) ** 2.4) ** (1 / 2.4) - .055, .01) for c in lin)


def manda(n):
    """Peso de un material en la imagen de satélite. Los propios toman de ella su color: donde asoman, aunque sea en manchas, el color ha de ser el suyo y no el del vecino."""
    return 60. if "Nieve" in n or "Nevada" in n else 8. if n in PROPIOS else 1.


def hierba(n): return "PlantMat" in oficiales()["suelos"][PROPIOS[n][0]] and "PlantMat" not in [k for k, v in PROPIOS[n][2].items() if v is None] or PROPIOS[n][2].get("PlantMat") is not None if n in PROPIOS else None
