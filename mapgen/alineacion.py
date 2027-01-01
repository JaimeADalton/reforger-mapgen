"""Referencias físicas para el mobiliario. Coordenadas X/Z y rumbos de Enfusion."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial import cKDTree

from .core import bil, resample
from .site import REAL
from .solid import box, rot


def giro(desde, hasta):
    """Giro firmado más corto entre dos direcciones, conservando el sentido."""
    return (hasta - desde + 180.) % 360. - 180.


def desvio(desde, hasta):
    """Entre ejes. Una pared puede estar dibujada en cualquiera de los dos sentidos."""
    return (hasta - desde + 90.) % 180. - 90.


def angulo(u):
    return math.degrees(math.atan2(-u[1], u[0]))


def frente(f, fondo=.75, ancho=.79):
    """Espacio para las piernas más la maniobra de incorporarse, en +Z local."""
    x, z, c, s, a, b = f
    d = b + fondo / 2
    return np.array([x - d*s, z + d*c, c, s, a*ancho, fondo/2])


def distancia(p, f):
    x, z = p[0]-f[0], p[1]-f[1]
    return math.hypot(max(0., abs(x*f[2]+z*f[3])-f[4]),
                      max(0., abs(z*f[2]-x*f[3])-f[5]))


@dataclass(frozen=True)
class Guia:
    fuente: str
    rumbo: float
    distancia: float = 0.


class Bordes:
    """Busca el tramo que sirve a la pieza, sin promediar ramas en un cruce."""

    def __init__(self, W, R, N, L):
        self.R = R
        self.losas = np.array([i for i in np.flatnonzero(L == "Aceras")
                               if R[i, 4] > 1.45*R[i, 5] and
                               not any(k in N[i] for k in ("_End", "Corner", "Stairs", "Curved"))], int)
        self.acera = cKDTree(R[self.losas, :2])
        self.orillas = np.array([i for i in np.flatnonzero(L == "Muelle")
                                 if N[i].startswith(("PipeRailing", "PierRail", "StoneRetainingWall",
                                                     "ConcreteRetainingWall")) and R[i, 4] > 1.5], int)
        self.baranda = cKDTree(R[self.orillas, :2])
        self.vias = []
        for tipo, radio in REAL.items():
            puntos, rumbos = [], []
            for via in W.roads:
                if via.kind != tipo or len(via.p) < 2:
                    continue
                p = resample(via.p, .25)
                if len(p) < 2:
                    continue
                # Cuerda local de longitud comparable con un banco.
                k = np.arange(len(p))
                t = p[np.minimum(k+4, len(p)-1)] - p[np.maximum(k-4, 0)]
                puntos.append(p)
                rumbos.append(np.degrees(np.arctan2(-t[:, 1], t[:, 0])))
            if puntos:
                self.vias.append((tipo, radio, cKDTree(np.vstack(puntos)), np.concatenate(rumbos)))

    def tramo(self, p, acera=True):
        indices, arbol, radio, limite, nombre = (
            (self.losas, self.acera, 6., 3.1, "bordillo") if acera else
            (self.orillas, self.baranda, 12., 8., "orilla"))
        cerca = [(distancia(p, self.R[i]), i) for j in arbol.query_ball_point(p, radio)
                 for i in (indices[j],)]
        if cerca:
            d, i = min(cerca)
            if d <= limite:
                return Guia(nombre, angulo(self.R[i, 2:4]), d)

    def calle(self, p):
        candidatos = []
        for tipo, radio, arbol, rumbo in self.vias:
            if tipo not in ("calle", "asfalto", "tierra"):
                continue
            d, i = arbol.query(p, distance_upper_bound=radio+5.5)
            if np.isfinite(d):
                candidatos.append((d-radio, float(rumbo[i])))
        if candidatos:
            d, y = min(candidatos)
            return Guia("arcén", y, d)

    def huecos(self, p, y, alcance):
        """Alternativas en la franja exterior de una acera, a uno u otro lado.

        El bordillo de las losas rectas da al eje de la calzada por −Z. Se
        ordenan por continuidad del tramo y distancia, con desempate estable.
        """
        candidatos = []
        for j in self.acera.query_ball_point(p, alcance):
            i = self.losas[j]
            f = self.R[i]
            rumbo = angulo(f[2:4]) + 180.
            avanza = f[2:4]
            fuera = np.array([-f[3], f[2]])
            for lateral in (0., -1.35, 1.35):
                origen = f[:2] + avanza*lateral
                for extra in (.58, .98, 1.5):
                    sitio = origen + fuera*(f[5]+extra)
                    d = math.dist(p, sitio)
                    if d < 1. or d > alcance:
                        continue
                    coste = d + abs(giro(y, rumbo))*.09 + extra
                    candidatos.append((coste, int(i), lateral, extra, sitio, rumbo))
        # Donde no hay acera se toma el arcén exterior. Los huecos con
        # bordillo tienen preferencia sobre un salto de calle o un cruce.
        for tipo, radio, arbol, rumbo in self.vias:
            if tipo not in ("tierra", "calle", "asfalto"):
                continue
            for j in sorted(arbol.query_ball_point(p, alcance)):
                if j % 8:
                    continue
                lado = arbol.data[j]
                for sentido in (1, -1):
                    beta = float(rumbo[j]) + (180. if sentido > 0 else 0.)
                    for extra in (.85, 1.45, 2.15, 3.15):
                        sitio = lado - rot(beta)[:, 1]*(radio+extra)
                        d = math.dist(p, sitio)
                        if d > alcance or d < 1. or self.tramo(sitio):
                            continue
                        coste = 8. + d + abs(giro(y, beta))*.09 + extra
                        candidatos.append((coste, j, sentido, extra, sitio, beta))
        for *_, sitio, rumbo in sorted(candidatos, key=lambda a: a[:4]):
            yield sitio, rumbo

    def en_calzada(self, puntos, margen=.18):
        return any(np.isfinite(arbol.query(puntos, distance_upper_bound=r+margen)[0]).any()
                   for _, r, arbol, _ in self.vias)


def apoyar(W, q, limite):
    """Ajusta en las cuatro patas reales. Rechaza un talud en vez de clavar un extremo.

    Las papeleras de poste tienen parte del pie bajo tierra. Se conserva esa
    profundidad de diseño y se mide el apoyo en la línea de suelo.
    """
    nombre, x, z, yaw, escala, _, _, _, tag = q
    a, b, c, d, _, e = box(nombre)
    if b < -.25 and nombre.startswith(("BinStreet", "TrashBin_01", "TrashBin_03")):
        # El pie penetra en el terreno. Lo que se instala a plomo es el
        # poste, no el fondo de la caja que incluye su parte enterrada.
        if np.ptp(bil(W.H, (np.array([[a,c], [a,e], [d,c], [d,e]])*escala) @ rot(yaw).T + (x,z))) > .23:
            return None
        return (nombre, float(x), float(z), float(yaw) % 360., escala, 0., 0., 0., tag)
    largo = max(.08, (d-a)*.41*escala)
    fondo = max(.08, (e-c)*.41*escala)
    cx, cz = (a+d)*.5*escala, (c+e)*.5*escala
    local = np.array([[-largo, -fondo], [largo, -fondo], [-largo, fondo], [largo, fondo]])
    local += (cx, cz)
    p = local @ rot(yaw).T + (x, z)
    h = bil(W.H, np.vstack((p, (x, z))))
    mx = (h[1]+h[3]-h[0]-h[2]) / (4*largo)
    mz = (h[2]+h[3]-h[0]-h[1]) / (4*fondo)
    pitch = math.degrees(math.atan(mz))
    roll = -math.degrees(math.atan2(mx, math.hypot(1., mz)))
    if math.hypot(pitch, roll) > limite:
        return None
    # Verificar con la misma rotación 3D que la exportación, también en la
    # diagonal de cambio de triángulo. No basta la pendiente media de la celda.
    r, t = math.radians(roll), math.radians(pitch)
    xx, zz = local.T
    yy = max(0., b*escala)
    u = xx*math.cos(r) + yy*math.sin(r)
    v = yy*math.cos(r) - xx*math.sin(r)
    y = v*math.cos(t) + zz*math.sin(t)
    w = zz*math.cos(t) - v*math.sin(t)
    apoyos = np.column_stack((u, w)) @ rot(yaw).T + (x, z)
    g = y + h[4] - bil(W.H, apoyos)
    if np.ptp(g) > .105 or abs(g.max()) > .16:
        return None
    dy = float(-g.max() - .006)
    return (nombre, float(x), float(z), float(yaw) % 360., escala, dy, pitch, roll, tag)
