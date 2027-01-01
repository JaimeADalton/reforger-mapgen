"""Validación compartida por la consola, los lotes y la página."""

import math

SI = ("auto", "no", "si")
AJUSTES = {
    "estacion": ("auto", "primavera", "verano", "otoño", "invierno"),
    "presa": SI,
    "limpiar_tableros": ("auto", "true"),
    "castillo": SI,
    "aeropuerto": ("auto", "no", "pista", "aeródromo", "base"),
    "puertos": ("auto", "no", "industrial", "escalonado", "deportivo", "ambos"),
    "puerto_naval": ("auto", "no", "apostadero", "base"),
    "isla_fortificada": SI,
    "industria": SI,
    "mercancias": SI,
    "electricidad": ("auto", "no", "pequeña", "mediana", "grande"),
    "bando": ("", "US", "URSS", "FIA"),
    "silueta": (
        "auto",
        "colinas",
        "llanura",
        "valle",
        "dos valles",
        "cerros",
        "piedemonte",
        "mesas",
    ),
    "trazado": (
        "auto",
        "calle",
        "malla",
        "apiñado",
        "escalonado",
        "canal",
        "recintos",
        "aldea",
        "disperso",
    ),
    "lindes": ("auto", "muro", "seto", "arboles", "mixto", "nada"),
    **{
        k: ("auto", *map(str, range(n + 1)))
        for k, n in (
            ("fob", 3),
            ("cop", 5),
            ("op", 6),
            ("controles", 5),
            ("campamentos", 5),
            ("atalayas", 4),
        )
    },
    "lagos": ("auto", "no", "si", *map(str, range(1, 9))),
    "valles": ("auto", *map(str, range(1, 6))),
    "montanas": ("auto", *map(str, range(1, 9))),
    "acantilados": ("auto", "no", "pocos", "bastantes", "muchos"),
    "rios": ("auto", *map(str, range(9))),
    "encuentro": ("auto", "juntos", "sueltos"),
    "brazos": ("auto", *map(str, range(6))),
    "nieve": ("auto", "ninguna", "poca", "media", "mucha"),
    "hora": ("auto", "amanecer", "mañana", "mediodía", "tarde", "ocaso", "noche"),
    "sea_side": ("auto", "interior", "n", "s", "e", "o", "isla"),
}
PASOS = (
    "x0.4",
    "x0.7",
    "auto",
    "x1.5",
    "x2.2",
)  # mucho menos, menos, lo suyo, más, mucho más
FINOS = (
    "relief",
    "forest",
    "crops",
    "river",
    "crags",
    "ways",
    "scattered",
    "nuclei_km2",
    "biggest",
    "plots",
)
EXACTO = {
    "relief": (20, 1200),
    "forest": (0, 0.85),
    "crops": (0, 0.7),
    "river": (0.5, 5),
    "crags": (0, 6),
    "ways": (2, 16),
    "scattered": (0, 30),
    "nuclei_km2": (0.1, 3),
    "biggest": (10, 1500),
    "plots": (0, 4),
    "detail": (0, 3),
    "rank_exp": (0.2, 1.6),
    "playas": (0, 3),
    "separacion": (0.4, 1.8),
    "plazas": (0, 3),
    "arbolado": (0, 3),
    "granjas": (0, 3),
    "ruinas": (0, 4),
    "cabanas": (0, 3),
    "ermitas": (0, 4),
    "miradores": (0, 4),
    "canteras": (0, 4),
    "guerra": (0, 1),
}  # un mapa hecho con órdenes puede traer números sueltos: se respetan al repetirlo


class Mal(ValueError):
    """Diagnóstico que se puede mostrar en la interfaz."""


def exacto(k, x):
    try:
        v = float(x)
    except (TypeError, ValueError, OverflowError):
        raise Mal(f"«{x}» no vale para «{k}»") from None
    lo, hi = {"militar": (0, 2), "suelos": (3, 7), **EXACTO}[k]
    if not math.isfinite(v) or not lo <= v <= hi:
        raise Mal(f"«{k}» va de {lo} a {hi}")
    if k in ("biggest", "suelos"):
        if not v.is_integer():
            raise Mal(f"«{k}» debe ser un entero")
        return int(v)
    return v


def valor(k, x):
    from .caracter import CARACTER
    from .entornos import MARGEN

    if k in ("autumn", "remate_recto", "limpiar_tableros"):
        if str(x).lower() in ("si", "sí", "true", "1"):
            return True
        if str(x).lower() in ("no", "false", "0"):
            return False
    elif isinstance(x, bool) or not isinstance(x, (str, float, int)):
        raise Mal(f"Tipo incorrecto para «{k}»")
    elif k in MARGEN and str(x).startswith("x"):
        try:
            factor = float(x[1:])
        except ValueError:
            factor = 0
        if not 0.2 <= factor <= 3:
            raise Mal(f"El factor de «{k}» va de 0,2 a 3")
        return "x" + str(factor).removesuffix(".0")
    elif k in EXACTO or k in ("militar", "suelos"):
        return exacto(k, x)
    elif k == "sea_side" and x in ("interior", ""):
        return ""
    elif k == "caracter" and (x == "auto" or x in CARACTER):
        return x
    elif k in AJUSTES and str(x) in AJUSTES[k]:
        return str(x)
    elif (
        k in ("nieve", "industria")
        and str(x).isascii()
        and str(x).isdigit()
        and len(str(x)) <= 2
        and int(x) <= (90 if k == "nieve" else 99)
    ):
        return str(int(x))
    elif k in ("electricidad", "atalayas") and x in ("si", "no"):
        return str(x)
    elif k == "lagos" and str(x) == "0":
        return "no"
    raise Mal(f"«{x}» no vale para «{k}»")


PUESTOS = ("fob", "cop", "op", "controles", "campamentos", "atalayas", "aeropuerto", "puerto_naval", "isla_fortificada")


def normaliza(pares):
    """Una opción automática libera el valor que elija el paisaje, también en recetas y lotes."""
    fijos = {}
    for k, x in pares:
        if (x == "auto" and (k in AJUSTES or k in FINOS or k == "caracter")) or (k == "bando" and x == ""):
            fijos.pop(k, None)
        else:
            v = valor(k, x)
            if k == "limpiar_tableros" and v is False:
                fijos.pop(k, None)
            else:
                fijos[k] = v
    if fijos.get("militar") == 0 and any(fijos.get(k) not in (None, "0", "no") for k in PUESTOS):
        raise Mal("Con presencia militar nula, retira los puestos y las instalaciones militares.")
    return fijos
