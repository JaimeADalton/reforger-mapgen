"""Paquetes de terceros: qué piezas trae cada uno a este mapa y si su descarga se justifica.

Con --solo-base, `core.vetada` impide en la puerta que entre una pieza ajena; aquí se comprueba otra vez al final, sobre lo que ha quedado y sin fiarse de
quien la puso. Sin esa opción se usa cualquier paquete que haga falta, pero si de uno solo queda algún trasto o un taller corriente, se cambia por otro del
juego base: nadie debería bajarse un paquete por una bicicleta."""
from collections import Counter

import numpy as np

from .core import catalog, vetada
from .solid import box, foot, rot

TRASTO, POCAS = 2.6, 6          # lo más que mide un trasto y cuántos, como mucho, no justifican un paquete
SUPLE = {"old_bike": ("SackTruck_01", "Stool_02"), "old_moto": ("Wheelbarrow_01", "Stool_02")}
CORRIENTES = {"Repair Center": ("taller", "taller chico")}          # edificios de oficio sin nada singular → familias del juego base que hacen lo mismo
SERIAS = ("Edificios", "Ferrocarril", "Muelle", "Militar", "Contención", "Cercados", "Industria", "Infraestructura")


def de(name): return catalog()["por_nombre"].get(name, {}).get("paquete")


def usados(W):
    """Paquete → cuántas veces sale cada pieza suya, por capa."""
    o = {}
    for l, n in [(l, q[0]) for l, Q in W.items.items() for q in Q] + [("Edificios", b["pf"]) for b in W.buildings]:
        if (k := de(n)): o.setdefault(k, Counter())[l, n] += 1
    return o


def fuera(W):
    """Piezas ajenas en un mapa que no debe llevar ninguna. (falta, pieza, paquete, x, z, 0)"""
    return [("pieza de un paquete inactivo", q[0], de(q[0]), round(float(q[1]), 1), round(float(q[2]), 1), 0.) for Q in W.items.values() for q in Q if vetada(q[0])] + [("pieza de un paquete inactivo", b["pf"], de(b["pf"]), *[round(float(v), 1) for v in b["f"][:2]], 0.) for b in W.buildings if vetada(b["pf"])]


def aligera(W):
    """Quita del mapa los paquetes de los que solo queda algún trasto o un taller corriente. Devuelve los que ha quitado."""
    out = []
    for k, C in usados(W).items():
        casas = [b for b in W.buildings if de(b["pf"]) == k]; T = {(l, n): c for (l, n), c in C.items() if l != "Edificios"}
        if sum(T.values()) > POCAS or len(casas) > 1 or any(l in SERIAS or max(box(n)[3] - box(n)[0], box(n)[5] - box(n)[2]) > TRASTO for l, n in T): continue
        N = [suple(b) for b in casas]
        if None in N: continue
        for b, n in zip(casas, N): b.update(n)
        for l in {l for l, _ in T}:
            Q = []
            for q in W.items[l]:
                if de(q[0]) != k: Q.append(q); continue
                s = next((n for n in SUPLE.get(q[0], ()) if cabe(n, q[0])), None)
                if s: Q.append((s, *q[1:]))
            W.items[l] = Q
        out.append(k)
    W.log["paquetes_de_mas"] = out; return out


def cabe(n, donde):
    """¿Ocupa n, alrededor de su origen, lo mismo o menos que la pieza a la que suple?"""
    a, b = box(n), box(donde); return all(max(abs(a[i]), abs(a[i + 3])) < max(abs(b[i]), abs(b[i + 3])) + .12 for i in (0, 2))


def suple(b):
    """Edificio del juego base que hace el mismo oficio, dentro de la misma huella y con la fachada en la misma línea; None si no lo hay."""
    from .industria import JUEGO, frente
    B = box(b["pf"]); g = frente(b["pf"]); w, d = _ancho_fondo(B, g); mejor = None
    for n in dict.fromkeys(n.replace("~", " ") for f in CORRIENTES.get(b["pf"], ()) for n in JUEGO[f].split()):
        if de(n) or n not in catalog()["por_nombre"]: continue
        a = box(n); h = frente(n); u, v = _ancho_fondo(a, h)
        if u > w + .1 or v > d + .1 or mejor and u * v <= mejor[0]: continue
        fuera_ = rot(b["yaw"] + g) @ np.array([0., 1.]); c = np.array([b["x"], b["z"]]) + rot(b["yaw"]) @ np.array([(B[0] + B[3]) / 2, (B[2] + B[5]) / 2]) + fuera_ * (d - v) / 2; y = (b["yaw"] + g - h) % 360
        p = c - rot(y) @ np.array([(a[0] + a[3]) / 2, (a[2] + a[5]) / 2]); mejor = (u * v, {"pf": n, "x": float(p[0]), "z": float(p[1]), "yaw": float(y), "f": foot(n, float(p[0]), float(p[1]), float(y))})
    return mejor and mejor[1]


def _ancho_fondo(b, g): return (b[3] - b[0], b[5] - b[2])[::1 if round(g / 90) % 2 == 0 else -1]
