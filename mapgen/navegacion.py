"""Lectura acotada de la superficie VAND 11 exportada por Workbench.

No emula al motor. Une aristas interiores y portales opuestos con solape
horizontal y cota compatible. No deduce un paso entre pisos superpuestos,
no usa LowRes para rellenar huecos y omite los enlaces especiales de salto.
"""
from pathlib import Path
import struct

from numba import njit
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, breadth_first_order


def bloques(carpeta):
    vistos = set()
    for f in sorted(Path(carpeta).glob("*.ntile")):
        d = f.read_bytes()
        fin = 20 + int.from_bytes(d[16:20], "big")
        if (d[:4] != b"FORM" or int.from_bytes(d[4:8], "big") + 8 != len(d)
                or d[8:16] != b"NAVDTIHE" or (fin - 20) % 24 or d[fin:fin+4] != b"DATA"
                or fin + 8 + int.from_bytes(d[fin+4:fin+8], "big") != len(d)):
            raise ValueError(f"Contenedor NAVD no admitido en {f.name}")
        indices = [e[4] for e in struct.iter_unpack("<6I", d[20:fin]) if e[0]]
        # La primera longitud incluye datos de ejecución. El bloque en disco
        # termina en el siguiente desplazamiento ocupado o en el fin de DATA.
        indices.sort()
        for delta, siguiente in zip(indices, indices[1:] + [len(d)-fin-8]):
            tam = siguiente-delta
            o = fin + 8 + delta
            if tam < 92 or o + tam > len(d):
                raise ValueError(f"Bloque de navegación truncado en {f.name}")
            marca, ver, x, z, nivel, _, n, nv, ne = struct.unpack_from("<4s8I", d, o)
            if marca != b"VAND" or ver != 11 or nivel or (x, z) in vistos:
                raise ValueError(f"Versión, nivel o tesela no admitida en {f.name}")
            vistos.add((x, z))
            v = o + 92 + ne*4
            inicio = (v + nv*6 + 3) & ~3
            if not min(n, nv, ne) or inicio + 12*n > o + tam:
                raise ValueError(f"Recuentos imposibles en {f.name}")
            base, tope = np.frombuffer(d, "<f4", 6, o+64).reshape(2, 3)
            if (not np.all(tope > base) or not np.isfinite(tope - base).all()
                    or abs(float(base[0]) - x*24) > .01 or abs(float(base[2]) - z*24) > .01
                    or abs(float(tope[0]-base[0])-24) > .01 or abs(float(tope[2]-base[2])-24) > .01):
                raise ValueError("Solo se admiten teselas de 24 m con límites válidos")
            aristas = np.frombuffer(d, "<u2", ne*2, o+92).reshape(-1, 2)
            xyz = base + np.frombuffer(d, "<u2", nv*3, v).reshape(-1, 3)*((tope-base)/65535.)
            pol = np.frombuffer(d, "V12", n, inicio).view(
                [("id", "<u4"), ("j", "<u4"), ("flags", "<u2"), ("k", "u1"), ("tipo", "u1")])
            if (aristas[:, 0].max() >= nv or (pol["j"].astype(np.int64) + pol["k"]).max() > ne
                    or pol["k"].min() < 2 or pol["k"].max() > 6):
                raise ValueError("Índices o polígonos de navegación no válidos")
            yield x, z, xyz, aristas, pol["j"], pol["k"]
    if not vistos:
        raise ValueError("No hay superficie navegable en el perfil")


@njit
def _proyecta(xyz, aristas, inicio, cuenta, puntos, ids, desde, hasta, base, impacto, areas, centros):
    """Triángulos en abanico. Entre dos pisos se escoge el más cercano en Y."""
    for i in range(len(inicio)):
        j, k = inicio[i], cuenta[i]
        if k < 3:
            continue
        a = xyz[aristas[j, 0]]
        for h in range(k):
            centros[i] += xyz[aristas[j+h, 0]] / k
        for h in range(1, k-1):
            b, c = xyz[aristas[j+h, 0]], xyz[aristas[j+h+1, 0]]
            u, v = b[0]-a[0], b[2]-a[2]
            w, t = c[0]-a[0], c[2]-a[2]
            det = u*t-v*w
            if abs(det) < 1e-8:
                continue
            areas[i] += abs(det)*.5
            for m in range(desde, hasta):
                q = ids[m]
                x, z = puntos[q, 0]-a[0], puntos[q, 2]-a[2]
                r = (x*t-z*w)/det
                s = (z*u-x*v)/det
                if r >= -1e-5 and s >= -1e-5 and r+s <= 1.00001:
                    dy = abs(puntos[q, 1]-(a[1]+r*(b[1]-a[1])+s*(c[1]-a[1])))
                    if dy <= puntos[q, 3] and dy < impacto[q, 1]:
                        impacto[q, 0] = base+i
                        impacto[q, 1] = dy


def _enlaza(a, b):
    # Orden creciente sobre el eje común. Un contacto puntual no es un portal.
    for i, x, y, u, v in a:
        for j, p, q, r, s in b:
            l, h = max(x, p), min(u, r)
            if h-l < .01:
                continue
            d = (l+h)/2
            if abs(y+(v-y)*(d-x)/(u-x) - q-(s-q)*(d-p)/(r-p)) <= .25:
                yield i, j


def _portales(aristas, xyz, ini, k, x, z, base, fuera):
    for e in np.flatnonzero(aristas[:, 1] >= 32768):
        i = int(np.searchsorted(ini, e, side="right")-1)
        if i < 0 or e >= ini[i]+k[i] or k[i] < 3:
            continue
        lado = int(aristas[e, 1])-32768
        if lado not in (0, 2, 4, 6):
            raise ValueError("Orientación de portal no admitida")
        f = e+1 if e+1 < ini[i]+k[i] else ini[i]
        a, b = xyz[aristas[e, 0]], xyz[aristas[f, 0]]
        eje = 2 if lado in (0, 4) else 0
        if a[eje] > b[eje]:
            a, b = b, a
        clave = (x+(lado == 0), z+(lado == 2), eje)
        fuera.setdefault(clave, ([], []))[int(lado >= 4)].append(
            (base+i, float(a[eje]), float(a[1]), float(b[eje]), float(b[1])))


class Red:
    """Grafo de superficie. Cada consulta es (x, y, z, tolerancia vertical)."""

    def __init__(self, carpeta, puntos):
        puntos = np.ascontiguousarray(puntos, dtype=float)
        if puntos.ndim != 2 or puntos.shape[1] != 4 or not np.isfinite(puntos).all():
            raise ValueError("Consultas de navegación incorrectas")
        ij = np.floor(puntos[:, ::2]/24).astype(np.int64)
        claves = ij[:, 0]*100000 + ij[:, 1]
        ids = np.argsort(claves)
        unicas, primero, veces = np.unique(claves[ids], return_index=True, return_counts=True)
        por_celda = dict(zip(unicas, zip(primero, primero+veces)))
        impacto = np.full((len(puntos), 2), np.inf)
        impacto[:, 0] = -1
        areas, centros, enlaces, fuera = [], [], [], {}
        total = 0
        self.teselas = set()
        for x, z, xyz, aristas, j, k in bloques(carpeta):
            self.teselas.add((x, z))
            if j[0] or np.any(np.diff(j.astype(np.int64)) != k[:-1]):
                raise ValueError("Aristas fuera de secuencia")
            a, c = np.zeros(len(j)), np.zeros((len(j), 3))
            desde, hasta = por_celda.get(x*100000+z, (0, 0))
            _proyecta(xyz, aristas, j, k, puntos, ids, int(desde), int(hasta), total, impacto, a, c)
            areas.append(a)
            centros.append(c)
            vecinos = aristas[:int(j[-1]+k[-1]), 1]
            e = np.flatnonzero((vecinos > 0) & (vecinos < 32768))
            origen = np.searchsorted(j, e, side="right")-1
            destino = vecinos[e].astype(int)-1
            if (destino >= len(j)).any():
                raise ValueError("Referencia de vecino fuera de tesela")
            usar = (k[origen] >= 3) & (k[destino] >= 3)
            enlaces.append((total+np.column_stack([origen[usar], destino[usar]])).astype(np.int32))
            _portales(aristas, xyz, j, k, x, z, total, fuera)
            total += len(j)
        portales = [par for a, b in fuera.values() for par in _enlaza(a, b)]
        enlaces.append(np.asarray(portales, np.int32).reshape(-1, 2))
        fin, ini = np.concatenate(enlaces).T
        g = csr_matrix((np.ones(len(ini), bool), (ini, fin)), shape=(total, total))
        self.grafo = g.maximum(g.T)
        _, self.etiqueta = connected_components(self.grafo, directed=False)
        self.centros = np.concatenate(centros)
        self.areas = np.concatenate(areas)
        self.m2 = np.bincount(self.etiqueta, weights=self.areas)
        if not self.m2.sum():
            raise ValueError("El perfil no contiene polígonos de suelo")
        self.principal = int(self.m2.argmax())
        self.pol = impacto[:, 0].astype(int)
        self.zona = np.where(self.pol >= 0, self.etiqueta[self.pol], -1)

    def paso(self, a, b, centro, eje, largo, ancho):
        """Camino sobre el tablero y posible desvío sin cruzar su franja central."""
        if a < 0 or b < 0 or self.etiqueta[a] != self.etiqueta[b]:
            return False, None
        x, y, z = (self.centros-centro).T
        du, dv = abs(x*eje[0]+z*eje[2]), abs(z*eje[0]-x*eje[2])
        local = (du < largo/2+12) & (dv < ancho+2) & (abs(y) < 3)
        local[[a, b]] = True
        indices = np.flatnonzero(local)
        i, j = np.searchsorted(indices, [a, b])
        _, grupo = connected_components(self.grafo[indices][:, indices], directed=False)
        if grupo[i] != grupo[j]:
            return False, None
        # Recortar también los arcos que saltan la sección entre centroides.
        # No se corta un segundo camino por debajo del tablero.
        recorte = (dv <= ancho+1) & (abs(y) < 2)
        lado = x*eje[0]+z*eje[2]
        grafo = self.grafo.tocoo()
        p, q = grafo.row, grafo.col
        cruza = (lado[p] < 0) != (lado[q] < 0)
        quitar = cruza & (recorte[p] | recorte[q]) & (du[p] < 40) & (du[q] < 40)
        if not quitar.any() or a == b or (lado[a] < 0) == (lado[b] < 0):
            return True, None
        restante = csr_matrix((grafo.data[~quitar], (p[~quitar], q[~quitar])), shape=grafo.shape)
        visita = breadth_first_order(restante, a, directed=True, return_predecessors=False)
        return True, bool(b in visita)
