"""Contacto entre terreno y tableros de hormigón. No modifica la geometría."""
import numpy as np

from . import cruces, suelos, tapiz
from .core import CELL, bil


def _contactos(W, hierba):
    """Nodos del suelo o centros de celda de hierba que pueden invadir la calzada.

    Las dos cuadrículas son distintas. En cada bloque de 64 m hay 32 intervalos
    de altura con nodos compartidos y 25 celdas independientes de vegetación.
    """
    tabla = {p[0]: p[1:] for p in (cruces.CORTO, cruces.LARGO, *cruces.VANO)}
    paso, fase, margen, altura = (64./25, .5, 1.1, 2.2) if hierba else (CELL, 0., .55, 1.7)
    n = (W.n-1)*25//32 if hierba else W.n
    for pieza, x, z, giro, h in getattr(W, "bridges", ()):
        if pieza not in tabla:
            continue
        largo, semiancho = tabla[pieza]
        ang, corr = cruces.EJE.get(pieza, (0., 0.))
        theta = np.radians(giro-ang)
        u = np.array([np.cos(theta), -np.sin(theta)])
        v = np.array([-u[1], u[0]])
        p = np.array([x, z])-corr*u
        extremos = np.stack((p, p+largo*u))
        a, b = np.maximum(0, np.floor((extremos.min(0)-semiancho-3)/paso).astype(int))
        c, d = np.minimum(n, np.ceil((extremos.max(0)+semiancho+3)/paso).astype(int)+1)
        if c <= a or d <= b:
            continue
        iz, ix = np.mgrid[b:d, a:c]
        puntos = (np.stack((ix, iz), axis=-1)+fase)*paso
        delta = puntos-p
        longitud = delta@u
        suelo = bil(W.H, puntos.reshape(-1, 2)).reshape(ix.shape) if hierba else W.H[iz, ix]
        contacto = ((longitud >= -1.6) & (longitud <= largo+1.6) &
                    (np.abs(delta@v) <= semiancho+margen) &
                    (suelo >= h+cruces.TABLERO.get(pieza, 0.)-altura))
        yield from zip(iz[contacto], ix[contacto])


def firme(W, A, S, names):
    """Reutiliza solo pavimentos ya elegidos en TODOS los bloques que tocan el nodo."""
    compactos = sorted((i for i, n in enumerate(names) if not suelos.matas(n) and
                        n.startswith(("Asphalt", "Concrete", "Cobble", "Gravel"))),
                       key=lambda i: (not names[i].startswith("Asphalt"), i))
    cambios = 0
    for j, i in _contactos(W, False):
        grupos = S[max(0, (j-1)//32):j//32+1, max(0, (i-1)//32):i//32+1]
        for k in compactos:
            if grupos.size and np.all(tapiz.bits(grupos, k)):
                if A[k, j, i] < .99999:
                    A[:, j, i] = 0.
                    A[k, j, i] = 1.
                    cambios += 1
                break
    return cambios


def hierba(W):
    """Máscaras locales para la vegetación procedural, incluso donde no hay asfalto."""
    mascaras = {}
    for j, i in _contactos(W, True):
        bloque = (j//25, i//25)
        if bloque not in mascaras:
            mascaras[bloque] = np.zeros((25, 25), bool)
        mascaras[bloque][j%25, i%25] = True
    return mascaras
