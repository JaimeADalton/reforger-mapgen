"""Plan común de las escenas urbanas, sobre el terreno y las capas definitivas.

La identidad de una composición procede de Site.comp. No se deduce sólo de
la distancia. Dos bancos pueden compartir una hoguera, una parada o nada.
El plan no consume azar ni cambia el terreno. Sus propuestas se comprueban
de nuevo con la auditoría geométrica antes de publicarlas.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.spatial import cKDTree

from . import umbral
from .alineacion import Bordes, Guia, apoyar, desvio, distancia, frente, giro
from .core import bil
from .solid import (CERCA, EDIFICIO, LOSA, SUELO,
                    apoyado, borde, box, exento, foot, kind, pen, quad, rot)
from .surtido import guarda

CIVIL = ("Calle", "Parque", "Detalle", "Muelle")
ASIENTOS = ("BenchStreet_", "BenchWooden_", "BenchIndustrial_")
RESPALDO = ("BenchStreet_", "BenchWooden_02")
RESIDUOS = ("papelera", "cubo", "contenedor", "animal")
LINEALES = ("bancos simples", "bancos de calle", "banco de casa", "banco sencillo",
            "glorieta de bancos", "paseo", "jardinera de piedra", "barras")
REUNION = ("fuego", "acampada", "mesa y bancos")
INCLINACION = 10.
DESVIO = 3.


@lru_cache(None)
def familia(nombre):
    for grupo, inicio in (
        ("banco", ASIENTOS),
        ("papelera", ("BinStreet", "TrashBin_01", "TrashBin_03")),
        ("cubo", "TrashBin_02"),
        ("contenedor", "GarbageContainer_"),
        ("animal", "TrashBinAnimal"),
        ("jardinera", "FlowerpotStreet_01_rect"),
        ("maceta", "FlowerpotStreet_01_octa"),
        ("buzón", "PostOfficeBox"),
        ("hidrante", "HydrantStreet"),
    ):
        if nombre.startswith(inicio):
            return grupo
    return ""


@dataclass(frozen=True, order=True)
class Caso:
    prioridad: int
    motivo: str
    i: int
    j: int = -1


class Vecindad:
    """Índice de huellas, con consultas actualizadas tras cada movimiento.

    Se separan por tamaño para que un aeropuerto no imponga su radio de
    búsqueda a todas las papeleras. Los índices devueltos son estables.
    """

    def __init__(self, R, n):
        self.R = R
        radios = np.hypot(R[:n, 4], R[:n, 5])
        self.arboles = []
        for a, b in ((-1, 2.), (2., 8.), (8., 32.), (32., np.inf)):
            ix = np.flatnonzero((radios > a) & (radios <= b))
            if len(ix):
                self.arboles.append((ix, cKDTree(R[ix, :2]), radios[ix].max()))
        self.cambios = defaultdict(set)
        self.nuevos = set()

    def celdas(self, p, r):
        for x in range(math.floor((p[0]-r)/12), math.floor((p[0]+r)/12)+1):
            for z in range(math.floor((p[1]-r)/12), math.floor((p[1]+r)/12)+1):
                yield x, z

    def mueve(self, i, f):
        if i in self.nuevos:
            for c in self.celdas(self.R[i], math.hypot(*self.R[i, 4:])):
                self.cambios[c].discard(i)
        self.nuevos.add(i)
        self.R[i] = f
        for c in self.celdas(f, math.hypot(*f[4:])):
            self.cambios[c].add(i)

    def cerca(self, p, radio):
        indices = set()
        for ix, arbol, margen in self.arboles:
            indices.update(int(ix[j]) for j in arbol.query_ball_point(p, radio+margen))
        indices.difference_update(self.nuevos)
        for c in self.celdas(p, radio):
            indices.update(self.cambios.get(c, ()))
        ids = np.array(sorted(indices), int)
        r = self.R[ids]
        d = np.abs(r[:, :2]-p)
        return ids[(d.max(axis=1)-np.hypot(r[:, 4], r[:, 5])) <= radio]


def _piezas(W):
    """El orden es el de audit.table. Ningún ID se guarda en el mapa."""
    i = len(W.buildings) + len(W.bridges)
    for capa, lista in W.items.items():
        if capa == "Marcas":
            continue
        if capa in (*CIVIL, "Militar", "Industria", "Electricidad"):
            for k, q in enumerate(lista):
                yield i+k, capa, k, q
        i += len(lista)


class Plan:
    def __init__(self, W, tabla):
        self.W = W
        R, K, Y, N, T, L = tabla
        self.n = len(R)
        self.q, self.lugar, self.tipo = {}, {}, {}
        self.grupo, self.escena, self.base = {}, {}, {}
        self.cambios = []
        self.ocupados = set()
        coord = defaultdict(list)
        for i, l, k, q in _piezas(W):
            self.q[i] = q
            self.lugar[i] = l, k
            coord[l, *q[1:3]].append(i)
            if t := familia(q[0]):
                self.tipo[i] = t
        self.ejes = {}
        for capa, nombre, beta, puntos in getattr(W, "escenas_urbanas", ()):
            # Los complementos sueltos se mueven con su escena. Una carga
            # sobre una mesa nunca se separa de su soporte por una coincidencia.
            ids = tuple(dict.fromkeys(i for p in puntos for i in coord[capa, *p]
                                      if self.q[i][8] != "sobre"))
            for i in ids:
                self.grupo[i], self.escena[i], self.base[i] = ids, nombre, beta
                if capa == "Muelle" and (y := getattr(W, "ejes_paseo", {}).get(self.q[i][1:3])) is not None:
                    self.ejes[i] = y
        self.reserva = []
        for l, q in getattr(W, "pendientes_urbanos", ()):
            if not familia(q[0]) or q[8] == "sobre" or apoyado(q[8]):
                continue
            i = self.n + len(self.reserva)
            self.reserva.append(i)
            self.lugar[i], self.q[i], self.tipo[i] = (l, None), q, familia(q[0])
        extra = [self.q[i] for i in self.reserva]
        self.R = np.vstack([R] + [foot(q[0], *q[1:5]) for q in extra])
        self.K = np.concatenate((K, [kind(q[0]) for q in extra])).astype(np.int8)
        self.N = np.concatenate((N, [q[0] for q in extra]))
        self.L = np.concatenate((L, [self.lugar[i][0] for i in self.reserva]))
        self.T = np.concatenate((T, [q[8] for q in extra]))
        self.Y = np.vstack([Y] + [[box(q[0])[1], box(q[0])[4]] for q in extra])
        self.Y += bil(W.H, self.R[:, :2])[:, None]
        self.indice = Vecindad(self.R, self.n)
        self.bordes = Bordes(W, self.R, self.N, self.L)
        self.activos = set(i for i in self.tipo if i < self.n)
        self.servicios = defaultdict(dict)
        for i, n in enumerate(N):
            if (regla := guarda(n)) and L[i] in CIVIL:
                self.servicios[regla[0]][i] = self.q[i][1:3]
        self.cargas = cKDTree(self.R[(self.T == "sobre") & ~np.isin(self.L, ("Cultivos", "Plantas")), :2])
        # Los accesos de solar se registran aparte de las puertas de casa.
        # Es la misma luz libre que mide lots.cegados en la auditoría final.
        entradas = [p for u in getattr(W.site, "units", ()) for p, _, _ in u.get("pasos") or ()]
        self.entradas = cKDTree(entradas) if entradas else None
        self.cache_guia = {}
        self.en_acera = set()

    def grupo_asiento(self, i):
        if self.escena.get(i) in LINEALES:
            return tuple(j for j in self.grupo[i] if j in self.activos)
        return (i,)

    def asiento(self, i):
        return next((j for j in self.grupo_asiento(i) if self.tipo.get(j) == "banco"), None)

    def protege(self, i):
        return (self.escena.get(i) in REUNION or self.T[i] in ("sobre", "ladera") or
                apoyado(self.T[i]) or self.L[i] == "Militar" and self.tipo[i] == "banco")

    def referencia(self, i, p=None):
        """Un jardín tiene su propio eje. En el paseo manda el bordillo próximo."""
        if p is None:
            if i not in self.cache_guia:
                self.cache_guia[i] = self.referencia(i, self.R[i, :2])
            return self.cache_guia[i]
        l, y, escena = self.L[i], self.q[i][3], self.escena.get(i)
        if self.tipo.get(i) in ("papelera", "jardinera"):
            # En un cruce los dos extremos pueden estar más cerca de
            # bordillos distintos. Prima el eje del asiento al que sirven.
            b = self.asiento(i)
            if b is not None and math.dist(p, self.R[b, :2]) < 3.:
                eje = self.referencia(b)
                if eje:
                    return eje
        if i in self.en_acera:
            return self.bordes.tramo(p) or self.bordes.calle(p)
        if l == "Detalle" and escena == "contenedor" and self.tipo[i] == "contenedor":
            # Dos contenedores de una misma batería pueden haber recibido
            # pequeñas variaciones en sentidos opuestos. Conservar su eje
            # común sin enderezar los recipientes sueltos del patio.
            for j in self.grupo[i]:
                if (self.tipo.get(j) == "contenedor" and math.dist(p, self.R[j, :2]) < 2.2
                        and abs(desvio(y, self.q[j][3])) > 10.):
                    return Guia("fachada", self.base[i])
        if l == "Detalle" and escena in LINEALES:
            return Guia("fachada", self.base[i])
        if l == "Parque" and escena in LINEALES:
            return Guia("plaza", self.base[i])
        if l not in ("Calle", "Muelle"):
            return None
        losa = self.bordes.tramo(p)
        if losa and abs(desvio(y, losa.rumbo)) <= 35. and (
                i not in self.ejes or abs(desvio(self.ejes[i], losa.rumbo)) <= 16.):
            return losa
        if l == "Muelle":
            tramo = self.bordes.tramo(p, False)
            if i in self.ejes:
                if tramo and abs(desvio(self.ejes[i], tramo.rumbo)) < 6. and tramo.distancia < 2.:
                    return tramo
                return Guia("paseo", self.ejes[i])
            if tramo and abs(desvio(y, tramo.rumbo)) <= 30.:
                return tramo
        eje = self.bordes.calle(p)
        if eje and abs(desvio(y, eje.rumbo)) <= 30.:
            return eje
        if escena in LINEALES:
            return Guia("escena", self.base[i])
        return None

    def objetivo(self, i, p=None):
        y = self.q[i][3]
        guia = self.referencia(i, p)
        if self.tipo[i] == "papelera":
            # La boca de un modelo asimétrico importa, incluso a 180°.
            b = self.asiento(i)
            if i in self.ejes:
                y = self.ejes[i]
            elif b is not None:
                y = self.q[b][3]
        return y + desvio(y, guia.rumbo) if guia else y

    def alineable(self, i):
        return (self.tipo[i] in ("banco", "papelera", "jardinera", "buzón", "contenedor")
                and not self.protege(i) and self.escena.get(i) not in ("columpio", "rincón de juegos"))

    def valor(self, i):
        # Conservar la parada, las parejas de jardineras y las instalaciones
        # integradas en una fachada antes que el segundo asiento suelto.
        return (self.protege(i), self.L[i] == "Calle" and i not in self.escena,
                sum(self.tipo.get(k) == "jardinera" for k in self.grupo_asiento(i)),
                self.L[i] == "Detalle", len(self.grupo_asiento(i)), -i)

    def obstaculos(self, i, f, cerca, altura=None):
        if not len(cerca):
            return []
        r = frente(f)
        if altura is None:
            altura = self.Y[i, 0]
        js = cerca[pen(r, self.R[cerca]) > .012]
        out = []
        for j in js:
            if (self.K[j] in (LOSA, SUELO) or self.T[j] == "sobre" or
                    self.Y[j, 1] < altura+.18 or self.Y[j, 0] > altura+1.5):
                continue
            if self.L[j] == "Edificios" and (pen(f, self.R[j:j+1])[0] > .01 or
                                          exento(self.N[j], self.R[j], borde(r))):
                # Si el banco ya está en un retranqueo real, la caja del
                # edificio no basta para decidir qué hay ante el asiento.
                continue
            out.append(int(j))
        return out

    def duplicado(self, i, j, f, g, altura=None):
        if self.protege(i) or self.protege(j) or j in self.grupo_asiento(i):
            return False
        if altura is None and abs(self.Y[i, 0]-self.Y[j, 0]) > .8:
            return False
        x, z = g[:2]-f[:2]
        lateral = abs(x*f[2]+z*f[3])
        fondo = abs(z*f[2]-x*f[3])
        lado_j, fondo_j = abs(x*g[2]+z*g[3]), abs(z*g[2]-x*g[3])
        # Aceptar hileras legibles y rincones de conversación, pero no la
        # repetición del mismo asiento desplazado unos centímetros en diagonal.
        return (f[2:4] @ g[2:4] > .94 and
                ((lateral < f[4]+g[4]-.2 and .38 < fondo < 2.45) or
                 (lado_j < f[4]+g[4]-.2 and .38 < fondo_j < 2.45) or
                 pen(f, g[None])[0] > -.24))

    def bateria(self, i, j):
        if self.L[i] != "Militar" or self.L[j] != "Militar" or self.T[i] != self.T[j]:
            return False
        # La fila del comedor usa la misma marca, sentido, fondo y paso
        # corto entre recipientes. En el patio industrial pueden tener la
        # misma marca pero formar parte de dos jardines diferentes.
        f, g = self.R[i], self.R[j]
        dx, dz = g[:2]-f[:2]
        return (f[2:4] @ g[2:4] > .98 and abs(f[2]*dz-f[3]*dx) < .24 and
                abs(f[2]*dx+f[3]*dz) < 1.65)

    def incidencias(self):
        casos = set()
        for i in sorted(self.activos):
            q, tipo, f = self.q[i], self.tipo[i], self.R[i]
            fijo = self.protege(i)
            # Un banco de un recinto puede ser fijo. Aun así debe
            # comprobarse la papelera móvil que lo sirve.
            if fijo and tipo != "banco":
                continue
            if not fijo and tipo == "banco" and max(abs(q[6]), abs(q[7])) >= INCLINACION:
                casos.add(Caso(3, "inclinación", i))
            if self.alineable(i) and abs(giro(q[3], self.objetivo(i))) > DESVIO:
                casos.add(Caso(5, "alineación", i))
            if tipo not in ("banco", "papelera", "cubo"):
                continue
            ids = self.indice.cerca(f[:2], 4.)
            ids = ids[ids != i]
            if tipo == "banco" and q[0].startswith(RESPALDO):
                for j in self.obstaculos(i, f, ids):
                    if self.tipo.get(j) == "banco":
                        if not self.protege(j):
                            a, b = sorted((i, j), key=self.valor)
                            casos.add(Caso(0, "banco delante", a, b))
                            continue
                    if not fijo or (self.tipo.get(j) in RESIDUOS and not self.protege(j)):
                        casos.add(Caso(1, "frente ocupado", i, j))
            for j in ids:
                if j not in self.activos:
                    continue
                j = int(j)
                g = self.R[j]
                d = math.hypot(*(g[:2]-f[:2]))
                if tipo == self.tipo[j] == "banco" and i < j and self.duplicado(i, j, f, g):
                    a, b = sorted((i, j), key=self.valor)
                    casos.add(Caso(2, "asiento repetido", a, b))
                if tipo == "banco" and self.tipo[j] in RESIDUOS and not self.protege(j):
                    if pen(f, g[None])[0] > -.15:
                        casos.add(Caso(2, "recipiente pegado", j, i))
                    if (self.tipo[j] == "papelera" and d < 2.2 and self.asiento(j) in (None, i) and
                            abs(desvio(q[3], self.q[j][3])) > 25.):
                        casos.add(Caso(4, "papelera girada", j, i))
                if (tipo in ("papelera", "cubo") and i < j and self.tipo[j] in ("papelera", "cubo")
                        and d < 4. and not self.bateria(i, j)):
                    if tipo == self.tipo[j] == "cubo" and self.L[i] == self.L[j] == "Detalle":
                        continue
                    a, b = (i, j) if self.asiento(j) is not None else (j, i)
                    casos.add(Caso(2, "servicio repetido", a, b))
        return sorted(casos)

    def _separa(self, i, q, grupo):
        regla = guarda(q[0])
        if not regla or self.L[i] not in CIVIL:
            return True
        clave, d = regla
        if clave == "TrashBin_02":
            d = 9.
        for j, (x, z) in self.servicios[clave].items():
            if j in grupo:
                continue
            radio = 4. if clave == "TrashBin_02" and self.L[i] == self.L[j] == "Detalle" else d
            if (q[1]-x)**2+(q[2]-z)**2 < (radio+.002)**2:
                return False
        return True

    def _suelo(self, i, q, f):
        W = self.W
        p = np.vstack((quad(f), f[:2]))
        if p.min() < 3 or p.max() >= W.cfg.size-3:
            return False
        if bil(W.H, p).min() < .05 or bil(W.river_d, p).min() < 4.1 and self.L[i] != "Muelle":
            return False
        if self.L[i] != "Militar" and W.mil_d is not None and bil(W.mil_d, p).min() < 1.:
            return False
        if W.rail_d is not None and bil(W.rail_d, p).min() < 5.4:
            return False
        if self.bordes.en_calzada(np.vstack((p, (p[:4]+np.roll(p[:4], 1, axis=0))/2))):
            return False
        if self.entradas is not None:
            for j in self.entradas.query_ball_point(f[:2], math.hypot(*f[4:])+.42):
                if distancia(self.entradas.data[j], f) < .42:
                    return False
        if W.site is not None:
            paso = umbral.estorba(q)
            if paso is not None and len(W.site.paso.hits(paso, tol=.02)):
                return False
            cajas = W.site.cam.hits(f)
            if len(cajas):
                # Patio reserva la parcela ya vestida en el mismo índice
                # que las sendas. Sólo se admite seguir dentro del propio
                # patio, sin invadir ninguna senda ni una reserva nueva.
                anteriores = set(W.site.cam.hits(self.R[i]))
                if any(k not in anteriores or min(W.site.cam.B[k, 4:]) < 1.5 for k in cajas):
                    return False
        return True

    def _cruza(self, i, p):
        # Mantener el lado de la calle y la parcela. Un hueco tras una
        # tapia o al otro lado de la calzada no sirve a la misma escena.
        a = self.R[i, :2]
        v = p-a
        d = math.hypot(*v)
        if d < .3:
            return False
        m = (p+a)*.5
        ids = self.indice.cerca(m, d*.5+.2)
        muros = ids[self.K[ids] == CERCA]
        tira = np.array([*m, *(v/d), .5*d, .08])
        if len(muros) and (pen(tira, self.R[muros]) > .01).any():
            return True
        if d > 1.5:
            camino = np.linspace(a, p, math.ceil(d)+1)
            if self.bordes.en_calzada(camino, 0.) or bil(self.W.H, camino).min() < .05:
                return True
            for j in ids[self.L[ids] == "Edificios"]:
                if distancia(a, self.R[j]) > .05 and pen(tira, self.R[j:j+1])[0] > .02:
                    return True
        return False

    def _cabe(self, i, q, f, grupo):
        r = math.hypot(*f[4:])
        ids = self.indice.cerca(f[:2], max(4.5, r+1.6))
        ids = np.array([j for j in ids if j not in grupo], int)
        # Comprobar la huella y la vía a pie. El único caso especial es el
        # retranqueo real de una fachada ya medido por el generador.
        for j in ids[pen(f, self.R[ids]) > -.025]:
            if self.L[j] == "Edificios" and exento(self.N[j], self.R[j], borde(f), .025):
                continue
            if (self.T[j] == "sobre" and self.L[j] == "Cultivos" and
                    pen(self.R[i], self.R[j:j+1])[0] > 0. and math.dist(f[:2], self.R[i,:2]) < .2):
                continue
            if self.T[j] == "sobre" and self.L[j] != "Cultivos" and self.Y[j, 0] > self.Y[i, 1]+.3:
                continue
            if self.K[j] == LOSA and self.L[j] == "Aceras":
                if (pen(f, self.R[j:j+1])[0] < .035 or
                        (math.dist(q[1:3], self.q[i][1:3]) < .001 and
                         pen(self.R[i], self.R[j:j+1])[0] > .035)):
                    continue
            return False
        altura = float(bil(self.W.H, f[:2])[0]) + q[5] + box(q[0])[1]*q[4]
        if q[0].startswith(RESPALDO):
            if self.obstaculos(i, f, ids, altura):
                return False
            if math.dist(q[1:3], self.q[i][1:3]) > .25:
                # La vegetación baja puede cubrir el pavimento. Al buscar
                # otro asiento se descartan tallos a la altura de las rodillas.
                altos = ids[(self.K[ids] == SUELO) & (self.L[ids] == "Plantas") &
                            (self.Y[ids, 1] > altura+.42) & (self.Y[ids, 0] < altura+1.25)]
                if len(altos) and (pen(frente(f), self.R[altos]) > .01).any():
                    return False
        for j in ids:
            if j not in self.activos:
                continue
            g = self.R[j]
            d = math.hypot(*(g[:2]-f[:2]))
            if self.N[j].startswith(RESPALDO) and pen(frente(g), f[None])[0] > .003:
                return False
            a, b = self.tipo.get(i), self.tipo[j]
            if a == b == "banco":
                if self.duplicado(i, j, f, g, altura):
                    return False
                # El traslado no debe fabricar un segundo problema. Las
                # esquinas de bancos cruzados también necesitan separación.
                # Una hilera lateral se distingue por el fondo de ambos ejes.
                margen = pen(f, g[None])[0]
                if margen > -.125:
                    return False
                traslado = math.dist(q[1:3], self.q[i][1:3]) > .001
                if traslado and d < 3.31 and f[2:4] @ g[2:4] >= math.cos(math.radians(15.1)):
                    x, z = g[:2]-f[:2]
                    fondo = min(abs(z*f[2]-x*f[3]), abs(z*g[2]-x*g[3]))
                    if fondo > .475 or margen > -.355:
                        return False
            if (a == "banco" and b in RESIDUOS or b == "banco" and a in RESIDUOS):
                if pen(f, g[None])[0] > -.16:
                    return False
                if "papelera" in (a, b) and d < 2.2 and abs(f[2:4] @ g[2:4]) < .915:
                    return False
            if a in ("cubo", "papelera") and b in ("cubo", "papelera"):
                if d < 4.01 or a == b == "papelera" and d < 14.01 and self.L[i] in CIVIL:
                    return False
        return self._separa(i, q, grupo) and self._suelo(i, q, f)

    def _encajonado(self, f, grupo):
        ids = self.indice.cerca(f[:2], math.hypot(*f[4:])+.3)
        fijos = [j for j in ids if j not in grupo and
                 (self.K[j] in (EDIFICIO, CERCA) or self.L[j] == "Edificios")]
        return bool(fijos and (pen(f, self.R[fijos]) > -.24).any())

    def _contra_pared(self, i, f):
        from .audit import despegados

        ids = self.indice.cerca(f[:2], 3.)
        casas = ids[(self.L[ids] == "Edificios") | (self.K[ids] == EDIFICIO)]
        if not len(casas):
            return False
        # El mismo perfil de fachada que usa la auditoría, incluidos
        # retranqueos. No basta la distancia a la caja del edificio.
        ix = np.append(casas, i)
        R = self.R[ix]
        R[-1] = f
        return not despegados(R, self.K[ix], self.N[ix], self.T[ix], self.L[ix])

    def _probar(self, i, grupo, p, y, motivo, alternativa=False, libre=False):
        if not alternativa and self._cruza(i, p):
            return None
        ancla = self.q[i]
        delta = giro(ancla[3], y)
        # Los acompañantes están distribuidos en el eje de la composición,
        # que puede diferir en unos grados del rumbo individual del asiento.
        giro_grupo = (giro(self.base.get(i, ancla[3]), y) if len(grupo) > 1 else delta)
        R = rot(giro_grupo)
        cambios = {}
        for j in grupo:
            q = self.q[j]
            centro = p + R @ (np.array(q[1:3])-ancla[1:3])
            if j == i:
                yaw = y
            else:
                yaw = q[3]+giro_grupo
                if self.tipo.get(j) in ("papelera", "jardinera", "contenedor"):
                    if self.tipo[j] == "papelera":
                        yaw = y
                    else:
                        yaw += desvio(yaw, y)
            nueva = (q[0], *centro, yaw, *q[4:])
            f = foot(q[0], *nueva[1:5])
            mismo = math.dist(centro, q[1:3]) < .001
            limite = 8.5 if self.tipo.get(j) == "banco" else 5.
            if mismo and self.tipo.get(j) in ("contenedor", "jardinera"):
                limite = min(9., max(limite, math.hypot(*q[6:8])))
            nueva = apoyar(self.W, nueva, limite)
            if nueva is None or not self._cabe(j, nueva, f, grupo):
                return None
            if q[8] == "pared" and self._contra_pared(j, f):
                if q[0].startswith(RESPALDO) and abs(giro(q[3], yaw)) > 60.:
                    return None
            elif q[8] == "pared":
                # Último recurso para un asiento de pie propio. Su nueva
                # composición es exenta, con espacio a los cuatro lados.
                # No se admite para carteles, cargas ni objetos apoyados.
                if not libre or self.tipo.get(j) not in ("banco", "maceta", "jardinera"):
                    return None
                if math.dist(centro, q[1:3]) < 1. or self._encajonado(f, grupo):
                    return None
                nueva = (*nueva[:8], "exento")
            for k, (_, g) in cambios.items():
                if pen(f, g[None])[0] > -.01:
                    return None
                if (q[0].startswith(RESPALDO) and pen(frente(f), g[None])[0] > .005 or
                        self.N[k].startswith(RESPALDO) and pen(frente(g), f[None])[0] > .005):
                    return None
            cambios[j] = nueva, f
        return cambios

    def _lugares(self, i, motivo, j):
        q = self.q[i]
        p = np.array(q[1:3])
        y = self.objetivo(i)
        cerca = motivo in ("alineación", "papelera girada")
        if motivo == "papelera girada" and j >= 0 and abs(desvio(y, self.q[j][3])) > 25.:
            y = self.q[j][3]
        if motivo == "recipiente pegado" and j >= 0:
            # Separar por la normal o por el extremo más próximo.
            v = self.R[i, :2]-self.R[j, :2]
            if math.hypot(*v) > .01:
                v = v / math.hypot(*v)
                for d in (.2, .35, .55, .8):
                    yield p+v*d, y
        if cerca or motivo == "inclinación":
            yield p, y
        paso = rot(y)
        if cerca:
            for a, b in ((.08, 0), (-.08, 0), (0, .08), (0, -.08), (.2, 0), (-.2, 0), (0, .23), (0, -.23), (.15, .12), (-.15, .12), (.12, -.15), (-.12, -.15), (0, .35), (0, -.35), (.38, 0), (-.38, 0)):
                yield p+paso @ (a, b), y
            if abs(giro(q[3], y)) <= 6. and self.tipo[i] != "contenedor":
                return
            pasos = (.55, -.55, .8, -.8, 1., -1.)
            if self.tipo[i] == "contenedor":
                pasos += (1.5, -1.5, 2., -2., 2.8, -2.8, 3.8, -3.8, 5., -5.)
            for a in pasos:
                for b in (0., .4, -.4):
                    u = p+paso @ (a, b)
                    yield u, self.objetivo(i, u)
            if self.tipo[i] in ("banco", "contenedor") and abs(giro(q[3], y)) > 5.:
                for d in (.55, 1., 1.35, 1.7, 2.):
                    for az in range(0, 360, 15):
                        u = p+rot(az)[:, 0]*d
                        if self.referencia(i, u) is not None:
                            yield u, self.objetivo(i, u)
            return
        if motivo == "frente ocupado" and j >= 0 and self.K[j] == CERCA:
            if q[8] != "pared":
                yield p, y+180.
            for s in (.25, .6, 1., 1.5):
                yield p-paso[:, 1]*s, y
        if motivo in ("inclinación", "asiento repetido", "banco delante") and self.L[i] == "Detalle":
            for d in (.4, .75, 1.2, 1.8, 2.4, 3.):
                for a in (0., 1., -1., 2., -2.):
                    yield p+paso @ (a, d), y
        if motivo == "inclinación":
            for b in (.35, .7, 1.1, 1.55):
                for lado in (-1, 1):
                    yield p+paso[:, 1]*b*lado, y
        if motivo in ("servicio repetido", "reserva"):
            distancias = (1.5, 2.5, 3.5, 4.2, 5.4, 6.5, 8., 9.5, 11., 13., 15., 17., 20., 24.)
        elif motivo in ("banco delante", "asiento repetido"):
            distancias = (4.8, 6., 7.5, 9., 10.5, 12., 14.5, 17., 3.6, 2.8, 2.)
        else:
            distancias = (.26, .55, .9, 1.3, 1.7, 2.2, 2.8, 3.5, 4.2, 5.2, 6.5, 8., 10., 12.)
        local = self.L[i] == "Detalle"
        for b in (0., .45, -.45, .95, -.95, 1.55, -1.55):
            for d in distancias:
                if local and d > 7.5 or self.L[i] == "Militar" and d > 6.5:
                    continue
                for lado in (-1, 1):
                    nuevo = p+paso @ (lado*d, b)
                    rumbo = self.objetivo(i, nuevo)
                    if abs(giro(y, rumbo)) > 25.:
                        continue
                    yield nuevo, rumbo

    def _intentar(self, i, caso, j):
        if i not in self.tipo or self.protege(i):
            return False
        grupo = self.grupo_asiento(i) if self.tipo[i] == "banco" else (i,)
        if self.tipo[i] == "contenedor" and i in self.grupo:
            grupo = tuple(k for k in self.grupo[i] if self.tipo.get(k) == "contenedor")
        if j in grupo:
            grupo = (i,)
        if any(self.protege(k) or k in self.ocupados for k in grupo):
            return False
        if any(self.cargas.query(self.R[k, :2])[0] < max(self.R[k, 4:]) for k in grupo):
            return False
        opciones = [grupo]
        if len(grupo) > 1 and caso.motivo not in ("reserva", "servicio repetido"):
            opciones.append((i,))
        traslado = (self.L[i] in CIVIL and self.tipo[i] == "banco" and
                    (caso.motivo in ("banco delante", "frente ocupado", "asiento repetido", "inclinación")
                     or abs(desvio(self.q[i][3], self.objetivo(i))) > 8.))
        turnos = [(ids, False) for ids in opciones]
        if traslado and any(self.q[k][8] == "pared" for k in grupo) and caso.motivo != "alineación":
            turnos += [(ids, True) for ids in opciones]
        for ids, libre in turnos:
            for p, y in self._lugares(i, caso.motivo, j):
                if (len(ids) < len(grupo) and caso.motivo == "alineación" and
                        math.dist(p, self.q[i][1:3]) > .38):
                    continue
                propuesta = self._probar(i, ids, p, y, caso.motivo, libre=libre)
                if propuesta:
                    self.acepta(propuesta, caso)
                    return True
            if caso.motivo in ("inclinación", "frente ocupado", "recipiente pegado", "asiento repetido"):
                # En un jardín puede haber más de una orientación de uso.
                # Explorar el contorno cercano antes de buscar otra acera.
                q = self.q[i]
                radios = (1., 1.8, 2.6, 3.4, 4.5, 6., 8., 10., 12.)
                if caso.motivo == "inclinación" and self.L[i] == "Detalle" and i not in self.base:
                    radios += (9.5, 11., 13.5, 15.)
                for radio in radios:
                    for az in range(0, 360, 5 if radio in (9.5, 11., 13.5, 15.) else 30):
                        p = q[1:3] + rot(az)[:, 1]*radio
                        if self.L[i] == "Calle" and self.referencia(i, p) is None:
                            continue
                        y = self.objetivo(i, p)
                        opciones_y = (y,)
                        if self.L[i] == "Detalle" and len(ids) == 1:
                            opciones_y = (y, y+180.) if i in self.base else (y, y+90., y-90., y+180.)
                        for rumbo in opciones_y:
                            propuesta = self._probar(i, ids, p, rumbo, caso.motivo, libre=libre)
                            if propuesta:
                                self.acepta(propuesta, caso)
                                return True
            if traslado and (libre or not any(self.q[k][8] == "pared" for k in ids)):
                for p, y in self.bordes.huecos(self.R[i, :2], self.q[i][3], 34. if self.L[i] == "Calle" else 23.):
                    propuesta = self._probar(i, ids, p, y, caso.motivo, alternativa=True, libre=libre)
                    if propuesta:
                        self.en_acera.update(ids)
                        self.acepta(propuesta, caso)
                        return True
        return False

    def acepta(self, propuesta, caso):
        for i, (q, f) in propuesta.items():
            self.indice.mueve(i, f)
            self.activos.add(i)
            self.q[i] = q
            self.Y[i] = (bil(self.W.H, f[:2])[0]+q[5] +
                         np.array([max(-.2, box(q[0])[1]), box(q[0])[4]])*q[4])
            if (regla := guarda(q[0])) and self.L[i] in CIVIL:
                self.servicios[regla[0]][i] = q[1:3]
            self.cache_guia.pop(i, None)
            self.ocupados.add(i)
            for j in self.grupo_asiento(i):
                self.cache_guia.pop(j, None)
        self.cambios.append((caso, tuple(propuesta)))

    def resuelve(self, casos):
        for c in casos:
            i, j = c.i, c.j
            if i in self.ocupados or j in self.ocupados:
                continue
            candidatos = [(i, j)]
            if c.motivo in ("banco delante", "asiento repetido", "servicio repetido"):
                candidatos.append((j, i))
            elif c.motivo == "frente ocupado" and self.tipo.get(j) in (
                    "papelera", "cubo", "hidrante", "buzón", "jardinera", "maceta"):
                candidatos.insert(0, (j, i))
            for a, b in candidatos:
                if self._intentar(a, c, b):
                    break
        for i in self.reserva:
            self._intentar(i, Caso(6, "reserva", i), -1)

        # Comprobar el resultado, incluso en piezas ya movidas. Una esquina
        # o el traslado de un acompañante puede haber cambiado la referencia.
        for caso in self.incidencias():
            if caso.motivo != "alineación":
                continue
            i = caso.i
            q = self.q[i]
            if self.cargas.query(self.R[i, :2])[0] < max(self.R[i, 4:]):
                continue
            destino = self.objetivo(i)
            for resto in (0., 1., 2., 2.8):
                y = destino - math.copysign(resto, giro(q[3], destino))
                puntos = [np.array(q[1:3])]
                if i not in self.ocupados:
                    puntos += [puntos[0] + rot(y) @ (a, b) for a, b in
                               ((0., .12), (0., -.12), (.14, 0.), (-.14, 0.), (.25, .16),
                                (-.25, .16), (.25, -.16), (-.25, -.16), (0., .28), (0., -.28))]
                for p in puntos:
                    if abs(giro(y, self.objetivo(i, p))) > DESVIO:
                        continue
                    propuesta = self._probar(i, (i,), p, y, caso.motivo)
                    if propuesta:
                        self.acepta(propuesta, caso)
                        break
                else:
                    continue
                break

    def aplicar(self):
        for i in sorted(self.ocupados):
            l, k = self.lugar[i]
            if k is None:
                self.W.items[l].append(self.q[i])
            else:
                self.W.items[l][k] = self.q[i]

    def balance(self, antes, despues):
        def cuenta(lista):
            return dict(sorted(Counter(c.motivo for c in lista).items()))

        traslados = ajustes = recuperados = 0
        for i in self.ocupados:
            capa, k = self.lugar[i]
            if k is None:
                recuperados += 1
            elif math.dist(self.q[i][1:3], self.W.items[capa][k][1:3]) > .25:
                traslados += 1
            else:
                ajustes += 1
        avisos = []
        for c in despues:
            i = c.i
            q = self.q[i]
            guia = self.referencia(i)
            avisos.append(dict(motivo=c.motivo, capa=self.L[i], modelo=q[0],
                               x=round(q[1], 3), z=round(q[2], 3),
                               otro=self.N[c.j] if c.j >= 0 else None,
                               referencia=guia.fuente if guia else None,
                               desvio=round(giro(q[3], self.objetivo(i)), 2),
                               inclinacion=round(max(abs(q[6]), abs(q[7])), 2)))
        return dict(antes=cuenta(antes), despues=cuenta(despues),
                    reubicadas=traslados, ajustadas=ajustes, recuperadas=recuperados,
                    exentas=sum(self.q[i][8] == "exento" for i in self.ocupados),
                    sin_hueco=len(self.reserva)-recuperados, revisar=avisos)


def finaliza(W, original, cache, auditar):
    """Transacción completa. Un fallo nuevo nunca llega al borrado de repara.

    Primero se intenta el lote entero. Si una pieza sostenía, por ejemplo, el
    cierre de una valla, se revierte su escena completa y se vuelve a auditar.
    El estado original ya ha superado todas las comprobaciones estructurales.
    """
    from .repara import _indice

    tabla = cache.pop("tabla_urbana")
    cache["guardar_urbanismo"] = False
    plan = Plan(W, tabla)
    antes = plan.incidencias()
    plan.resuelve(antes)
    listas = W.items
    propuestas = list(plan.cambios)
    en_acera = plan.en_acera.copy()
    hubo_cambios = bool(propuestas)
    descartes = []
    for intento in range(3):
        W.items = listas
        if intento:
            plan = Plan(W, tabla)
            plan.en_acera.update(en_acera)
            for caso, ids in propuestas:
                plan.acepta({i: (finales[i], foot(finales[i][0], *finales[i][1:5])) for i in ids}, caso)
        else:
            finales = plan.q.copy()
        saldo = plan.balance(antes, plan.incidencias())
        if not plan.ocupados:
            break
        capas = {plan.lugar[i][0] for i in plan.ocupados}
        W.items = {k: list(v) if k in capas else v for k, v in listas.items()}
        try:
            puestos = dict(plan.lugar)
            cupo = {k: len(v) for k, v in W.items.items()}
            for i in sorted(plan.ocupados.intersection(plan.reserva)):
                capa = plan.lugar[i][0]
                puestos[i] = (capa, cupo[capa])
                cupo[capa] += 1
            plan.aplicar()
            nueva = auditar(W, cache=cache)
            if not nueva["fallos"]:
                nueva.pop("faltas")
                if descartes:
                    saldo["descartes"] = descartes
                W.log["mobiliario"] = saldo
                return nueva
            descartes.append(nueva["detalle"])
            orden = _indice(W)
            implicadas = {orden[i] for _, a, b in nueva["faltas"] for i in (a, b)
                          if i is not None and 0 <= i < len(orden)}
            afectadas = {i for i in plan.ocupados if puestos[i] in implicadas}
            # Un reajuste puede volver a tocar una pieza de un grupo.
            # Para revertirla se incluye toda la cadena de la composición.
            for _, ids in reversed(propuestas):
                if afectadas.intersection(ids):
                    afectadas.update(ids)
            pendientes = [(caso, ids) for caso, ids in propuestas
                          if not afectadas.intersection(ids)]
            if len(pendientes) == len(propuestas):
                break
            propuestas = pendientes
        except BaseException:
            W.items = listas
            raise
    W.items = listas
    W.log["mobiliario"] = Plan(W, tabla).balance(antes, antes)
    W.log["mobiliario"]["revertido"] = hubo_cambios
    if descartes:
        W.log["mobiliario"]["descartes"] = descartes
    return original
