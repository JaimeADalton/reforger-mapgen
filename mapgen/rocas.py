"""Rocas del color de su terreno: la misma piedra gris no vale para un cañón de arenisca, una sierra caliza y una ladera de granito.

El tinte se deduce del material de roca que usa el entorno, así que cualquier entorno nuevo queda servido sin tocar nada más."""
import json
import re
from functools import lru_cache
from pathlib import Path

from . import suelos

GRIS = (112, 116, 120)          # color medio con que el motor enseña el granito del juego base


@lru_cache(1)
def datos(): return json.loads((Path(__file__).parent / "data" / "rocas.json").read_text("utf8"))


def tinte(W):
    """Factor por canal o None si la piedra del entorno es la del juego base."""
    k = W.ent["suelos"].get("Rock_01", "Rock_01")
    if k not in suelos.PROPIOS or k == "Rock_Artica": return None
    lin = lambda c: ((c / 255 + .055) / 1.055) ** 2.4; return tuple(round((lin(a) / lin(b)) ** .72, 3) for a, b in zip(suelos.PROPIOS[k][1], GRIS))


def emat(texto, t):
    """El mismo material con el color multiplicado. En los de dos capas cada una lleva el suyo."""
    for k in ("Color", "Color2") if "MatPBR2Layers" in texto[:40] else ("Color",):
        m = re.search(rf"^ {k} ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)", texto, re.M); c = [float(x) for x in m.groups()] if m else [1., 1., 1., 1.]; s = f" {k} {c[0] * t[0]:.3f} {c[1] * t[1]:.3f} {c[2] * t[2]:.3f} {c[3]:g}"
        texto = texto[:m.start()] + s + texto[m.end():] if m else re.sub(r"\{\n", "{\n" + s + "\n", texto, count=1)
    return texto


def escribe(W, usados, w, put, A, ids, meta):
    """Prefabs y materiales propios de las rocas que usa el mapa: {nombre: (referencia)}."""
    t = tinte(W); D = datos(); out = {}
    if t is None: return out
    hechos = {}; seco = W.ent["clave"] == "arido"
    for n in sorted(usados):
        if n not in D["rocas"]: continue
        o = D["rocas"][n]; ran = dict(o["piel"]) if seco else {**o["piel"], **o["puestos"]}; filas = []          # en el desierto, sin musgo
        for k, e in ran.items():
            if e not in D["materiales"]: continue
            if e not in hechos: f = f"{w}/Rocas/{Path(e).stem}_{W.ent['clave']}.emat"; hechos[e] = f"{{{ids.of(f)}}}{f}"; put(A / f, emat(D["materiales"][e], t)); put(A / f"{f}.meta", meta(ids.of(f), f, "EMATResourceClass"))
            filas.append(f'    MaterialAssignClass "{{{ids.of(n + k)}}}" {{\n     SourceMaterial "{k}"\n     AssignedMaterial "{hechos[e]}"\n    }}\n')
        if not filas: continue
        from .core import pf
        b = pf(n); f = f"{w}/Rocas/{n}_{W.ent['clave']}.et"; put(A / f, f'{b["cls"]} : "{{{b["guid"]}}}{b["path"]}" {{\n ID "{o["id"]}"\n components {{\n  MeshObject "{{{o["malla"]}}}" {{\n   Materials {{\n{"".join(filas)}   }}\n  }}\n }}\n}}\n'); put(A / f"{f}.meta", meta(ids.of(f), f, "EntityTemplateResourceClass")); out[n] = f"{{{ids.of(f)}}}{f}"
    return out
