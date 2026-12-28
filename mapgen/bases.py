"""Bases militares: puestos de combate (COP), bases avanzadas (FOB) y guarniciones.

Una base no es un corral con cosas repartidas. Las referencias (analysis/composicion.py, 508 emplazamientos) enseñan un modo de proyectar:

1. Un planteamiento según el sitio: patio con alvéolos, terraza con fortín al fondo, anillo en la cumbre, cuadrantes con cruce de viales,
   cadena de recintos, guarnición en hileras, franja junto a la carretera, muros que cierran los huecos entre edificios.
2. Un vacío principal que se respeta: 23 m libres de mediana en un COP, 37 en una FOB.
3. Barrios por profundidad: cerca de la puerta lo que rueda, en medio los fuegos, al fondo quien duerme y quien manda.
4. Alvéolos: cada función llena el suyo, contra un muro y entre tabiques. Del 40 al 50 % de los muros son interiores.
5. Orden: 2° de giro mediano respecto al muro; hileras de lo mismo; dos o tres modelos por familia.
6. Paños desnudos: no todo muro lleva algo. Tres piezas por cada cien metros cuadrados, no treinta.

Ejes propios: la puerta en el origen y +z hacia dentro. En un alvéolo, u corre a lo largo de su muro y v sale de él hacia el patio."""
import cv2
import numpy as np
from scipy import ndimage as nd

from .core import catalog, resample
from .lots import inside
from .obra import BANDO, MIL, MURO, Lienzo, Obra, area_, bear, box, foot, mio, piezas, quad, rendijas, rot, uno
from .solid import CERCA, EDIFICIO, LOSA, OBJETO, POSTE, kind

MODULO = {"hesco": 8.25, "sacos": 7.5, "hormigón": 10.8, "hormigón pintado": 8.94, "alambrada": 8.76, "muralla": 8.8}
TABIQUE = {"hesco": ["hesco", "hesco", "hesco bajo", "sacos"], "sacos": ["sacos", "sacos", "sacos medios"], "hormigón": ["te", "sacos", "sacos medios", "hormigón"], "hormigón pintado": ["sacos", "sacos medios"], "alambrada": ["sacos", "sacos medios"], "muralla": ["te", "hormigón", "sacos", "sacos medios"]}

# función: (ancho mínimo, ideal, máximo, fondos que valen, ¿entra un camión?)
MEDIDA = {"US": {"dormir": (9, 25, 34, (18.5, 16.4), 0), "mando": (15.5, 19, 24, (18.5, 16.4), 0), "sanidad": (10.5, 17, 20, (18., 16.4), 1)}, "otros": {"dormir": (11, 30, 40, (14., 12.4), 0), "mando": (16, 19, 24, (16., 14.), 0), "sanidad": (11.5, 18, 22, (14., 12.), 1)},
          "": {"munición": (10, 16, 24, (11.5, 9.5), 1), "cubeto": (9, 13, 18, (10.5, 9.), 1), "combustible": (12, 16, 22, (11.5, 10.), 1), "vehículos": (12, 24, 40, (11., 9.), 1), "taller": (14, 18, 24, (14.5, 12.5), 1), "suministros": (11, 18, 28, (12., 10.), 1), "letrinas": (8, 11, 15, (7., 6.), 0), "cocina": (16, 21, 27, (14., 12.5), 0), "generador": (8, 9.5, 12, (7.5, 6.5), 0), "electricidad": (9, 11, 13.5, (9., 8.), 0), "radio": (9, 11.5, 15, (11., 9.5), 0),
               "agua": (6.5, 9, 13, (7.5, 6.5), 0), "mortero": (15, 16.5, 20, (17., 15.5), 0), "descanso": (8, 12, 17, (9., 7.), 0), "quema": (8, 11, 15, (8., 7.), 0), "guardia": (6.5, 9, 13, (7.5, 6.), 0), "instrucción": (17, 24, 32, (11., 9.5), 0), "acopio": (4.5, 9, 17, (6.5, 4.6), 0), "parapeto": (3.6, 8, 15, (4., 3.4), 0), }}
CASA = {"barracón": ["Barracks_01_military_camo", "Barracks_01_military_yellow", "Barracks_USSR_01_military", "Barracks_USSR_01_headquarters"], "garaje": ["Garage_E_02", "Garage_USSR_02", "GarageMilitary_E_01_V1", "GarageMilitary_E_01_V2"], "jefatura": ["Barracks_USSR_01_headquarters", "ClubMilitary_USSR_01_camo", "ClubMilitary_USSR_01_gray", "MunicipalOffice_E_01_Military"], "cobertizo": ["ShelterMilitary_E_01_long", "ShelterMilitary_E_01"], "refugio": ["AirfieldBunker_E_01_small"]}
OBRA_ = tuple(CASA)          # lo que es un edificio y no un montaje de campaña
BARRIO = {"guardia": "servicio", "vehículos": "servicio", "taller": "servicio", "garaje": "servicio", "cobertizo": "servicio", "refugio": "fuegos", "jefatura": "vida", "combustible": "servicio", "suministros": "servicio", "quema": "servicio", "acopio": "servicio", "mortero": "fuegos", "munición": "fuegos", "cubeto": "fuegos", "instrucción": "fuegos", "dormir": "vida", "mando": "vida", "barracón": "vida", "sanidad": "vida", "cocina": "vida", "letrinas": "vida", "agua": "vida", "radio": "vida", "generador": "vida", "electricidad": "servicio", "descanso": "vida"}
PROGRAMA = {  # clase: [(función, cuántas, probabilidad)], de lo imprescindible a lo prescindible
    "cop": [("guardia", (1, 1), .8), ("dormir", (1, 1), 1.), ("mando", (1, 1), 1.), ("vehículos", (1, 1), .9), ("cubeto", (1, 1), .6), ("munición", (1, 1), .4), ("generador", (1, 1), .85), ("cobertizo", (1, 1), .3), ("mortero", (1, 1), .35), ("letrinas", (1, 1), .8), ("radio", (1, 1), .35), ("agua", (1, 1), .5), ("suministros", (1, 1), .4), ("cocina", (1, 1), .3), ("descanso", (1, 1), .45), ("quema", (1, 1), .2)],
    "fob": [("guardia", (1, 1), 1.), ("dormir", (2, 3), 1.), ("mando", (1, 1), 1.), ("vehículos", (1, 2), 1.), ("combustible", (1, 1), 1.), ("munición", (1, 1), 1.), ("cubeto", (1, 2), .8), ("sanidad", (1, 1), .85), ("cocina", (1, 1), .95), ("electricidad", (1, 1), .35), ("taller", (1, 1), .9), ("cobertizo", (1, 2), .7), ("suministros", (1, 2), 1.), ("generador", (1, 2), 1.), ("mortero", (1, 1), .6), ("letrinas", (1, 2), 1.), ("radio", (1, 1), .9), ("agua", (1, 1), 1.), ("instrucción", (1, 1), .3), ("descanso", (1, 2), .8), ("quema", (1, 1), .7)],
    "cuartel": [("guardia", (1, 1), 1.), ("jefatura", (1, 1), .85), ("garaje", (1, 1), 1.), ("cobertizo", (1, 2), .6), ("vehículos", (1, 2), 1.), ("munición", (1, 1), 1.), ("combustible", (1, 1), 1.), ("taller", (1, 1), .8), ("suministros", (1, 2), 1.), ("cocina", (1, 1), .4), ("generador", (1, 1), .7), ("electricidad", (1, 1), .7), ("radio", (1, 1), 1.), ("instrucción", (1, 1), .7), ("dormir", (0, 1), .5), ("letrinas", (1, 1), .8), ("descanso", (1, 2), 1.), ("agua", (1, 1), .6), ("quema", (1, 1), .6)]}
# a qué se dedica: lo que pesa más y lo que se dobla. Es la mitad de la identidad de una base; la otra mitad es su sitio
OFICIO = {"cop": {"control de ruta": {"vehículos": (1, 1.), "guardia": (1, 1.), "suministros": (1, .5), "mortero": (0, .1)}, "apoyo de fuegos": {"mortero": (1, 1.), "cubeto": (2, 1.), "munición": (1, .7), "vehículos": (1, .5)}, "patrulla": {"dormir": (2, 1.), "descanso": (1, .8), "agua": (1, .8), "sanidad": (1, .4)}, "enlace": {"radio": (1, 1.), "generador": (1, 1.), "antenas": (1, 1.), "mortero": (0, .1)}, "depósito": {"suministros": (2, 1.), "cubeto": (1, 1.), "combustible": (1, .8), "vehículos": (1, 1.)}},
          "fob": {"logística": {"suministros": (3, 1.), "combustible": (1, 1.), "vehículos": (2, 1.), "taller": (1, 1.), "instrucción": (0, .1)}, "aviación": {"helipuertos": (2, 1.), "combustible": (2, 1.), "taller": (1, .5), "sanidad": (1, 1.)}, "mando": {"mando": (2, 1.), "radio": (1, 1.), "sanidad": (1, 1.), "dormir": (3, 1.)}, "artillería": {"mortero": (2, 1.), "cubeto": (3, 1.), "munición": (1, 1.)}, "guarnición": {"dormir": (4, 1.), "instrucción": (1, 1.), "cocina": (1, 1.), "descanso": (2, 1.)}}}
RELLENO = ("acopio", "parapeto", "descanso", "agua", "acopio", "parapeto", "letrinas", "cubeto")
# distancia entre funciones (m) y peso. Medianas de las referencias donde las hay; el resto, criterio de proyecto
PARES = {("dormir", "letrinas"): (22, .8), ("dormir", "munición"): (38, .8), ("dormir", "cubeto"): (32, .6), ("mando", "munición"): (45, .5), ("dormir", "combustible"): (52, 1.2), ("mando", "combustible"): (60, .9), ("mando", "radio"): (18, 1.2), ("sanidad", "dormir"): (25, .5), ("generador", "mando"): (20, .6), ("generador", "dormir"): (29, .5), ("cocina", "dormir"): (28, .7), ("cocina", "letrinas"): (42, .8), ("agua", "cocina"): (17, .9), ("agua", "letrinas"): (14, .4),
         ("vehículos", "taller"): (24, 1.), ("vehículos", "combustible"): (30, .7), ("suministros", "munición"): (26, .5), ("suministros", "cocina"): (24, .5), ("quema", "dormir"): (60, 1.), ("quema", "cocina"): (50, .8), ("quema", "sanidad"): (60, .8), ("barracón", "munición"): (45, .8), ("barracón", "combustible"): (57, 1.), ("dormir", "dormir"): (26, .4), ("mortero", "dormir"): (34, .5), ("mortero", "cubeto"): (16, 1.), ("garaje", "taller"): (30, .7), ("garaje", "vehículos"): (28, .5), ("jefatura", "barracón"): (40, .5), ("jefatura", "combustible"): (60, .8), ("cobertizo", "taller"): (22, .7), ("cobertizo", "cobertizo"): (13, 1.2), ("munición", "combustible"): (38, .8), ("munición", "cubeto"): (14, .6), ("vehículos", "vehículos"): (24, .4), ("descanso", "dormir"): (16, .7), ("acopio", "acopio"): (30, .6), ("parapeto", "parapeto"): (26, .8), ("suministros", "suministros"): (18, .6)}
PUERTA = {"guardia": (12, 5.), "vehículos": (30, .8), "taller": (42, .5), "garaje": (48, .5), "jefatura": (36, 1.4), "cobertizo": (40, .4), "mando": (52, .8), "munición": (55, .7), "cubeto": (50, .4), "combustible": (42, .5), "suministros": (34, .6), "sanidad": (45, .3), "quema": (75, .6), "dormir": (58, .7), "mortero": (48, .3)}


# ---------------------------------------------------------------- contornos
def contorno(M):
    """Borde de una mancha de celdas como polígono: tramos rectos en pasos de una celda, con el interior a la izquierda."""
    E = {}; h, w = M.shape; f = lambda i, j: 0 <= i < h and 0 <= j < w and M[i, j]
    for i in range(h):
        for j in range(w):
            if not M[i, j]: continue
            if not f(i - 1, j): E[(j, i)] = (j + 1, i)
            if not f(i, j + 1): E[(j + 1, i)] = (j + 1, i + 1)
            if not f(i + 1, j): E[(j + 1, i + 1)] = (j, i + 1)
            if not f(i, j - 1): E[(j, i + 1)] = (j, i)
    a = min(E, key=lambda p: (p[1], p[0])); P = [a]; p = E[a]
    while p != a and len(P) < 999: P.append(p); p = E[p]
    P = np.array(P, float); d1, d0 = np.roll(P, -1, 0) - P, P - np.roll(P, 1, 0); return P[np.abs(d1[:, 0] * d0[:, 1] - d1[:, 1] * d0[:, 0]) > 1e-9]


def encaja(P, U, fijo=2, n=400):
    """Ajusta los lados de un contorno irregular a múltiplos del largo del muro. Los dos primeros vértices (el lado de la puerta) no se mueven."""
    P = P.copy(); k = len(P); L = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1); T = np.maximum(np.rint(L / U), 1) * U
    for _ in range(n):
        for i in range(k):
            j = (i + 1) % k; d = P[j] - P[i]; l = np.linalg.norm(d); e = d / max(l, 1e-6) * (l - T[i]) * .5; a, b = i >= fijo, j >= fijo
            if a and b: P[i] += e; P[j] -= e
            elif a: P[i] += 2 * e
            elif b: P[j] -= 2 * e
    return P


def orden(P):
    """Contorno con el interior a la izquierda y empezando por el lado de la puerta."""
    x, z = P.T
    if (x * np.roll(z, -1) - np.roll(x, -1) * z).sum() < 0: P = P[::-1]
    m = [abs(P[i, 1]) + abs(P[(i + 1) % len(P), 1]) + (0 if P[i, 0] < 0 < P[(i + 1) % len(P), 0] else 99) for i in range(len(P))]; return np.roll(P, -int(np.argmin(m)), 0)


def radial(r, area, U, k, e, puerta=None):
    """Polígono de k lados desiguales que ciñe una cumbre o una loma, con la puerta en su lado bajo."""
    for _ in range(30):
        a = np.sort((np.arange(k) + r.uniform(-.24, .24, k)) / k * 2 * np.pi) + r.uniform(0, 6.3); q = np.c_[np.cos(a), np.sin(a)] * r.uniform(.84, 1.16, k)[:, None] * [1., e] @ rot(r.uniform(-28, 28)); q *= np.sqrt(area / area_(q)); m = np.linalg.norm(np.roll(q, -1, 0) - q, axis=1); mid = (q + np.roll(q, -1, 0)) / 2; i = int(np.argmin(mid[:, 1] + 40 * (m < 1.8 * U))); q = np.roll(q, -i, 0); v = uno(q[1] - q[0]); g = max(2, round(np.linalg.norm(q[1] - q[0]) / U)); j = int(r.integers(1, g - 1)) if g > 2 else int(r.integers(0, g)); q = (q - q[0]) @ np.array([v, [-v[1], v[0]]]).T; q[1] = [g * U, 0.]; q = encaja(q, U); q[:, 0] -= (j + .5) * U
        if q[:, 1].mean() < 0: q[:, 1] *= -1; q = np.vstack([q[:1], q[:0:-1]])
        d = np.roll(q, -1, 0) - q; c = d[:, 0] * np.roll(d[:, 1], -1) - d[:, 1] * np.roll(d[:, 0], -1); L = np.linalg.norm(d, axis=1)
        if .62 * area < area_(q) < 1.5 * area and (q[2:, 1] > 5).all() and (np.sign(c) == np.sign(np.median(c))).sum() >= k - 1 and (L > U * .8).all(): return orden(q)
    return None


def planta(r, partido, area, U):
    """Contorno en ejes propios y tabiques entre recintos. La forma sale del planteamiento."""
    n = area / U ** 2; T = []
    if partido == "anillo":
        P = radial(r, area, U, int(r.integers(6, 9)) if area > 1500 else int(r.integers(5, 7)), r.uniform(1., 1.55))
        if P is not None: return P, T
    if partido == "terraza":                                   # alargada, y a veces se estrecha hacia el fondo
        w = max(4, round(np.sqrt(n / r.uniform(1.75, 2.5)))); d = max(6, round(n / w)); j = int(r.integers(1, w - 1)); P = np.array([[0, 0], [w, 0], [w, d], [0, d]], float)
        if r.random() < .55: s = r.random() < .5; f = r.uniform(.12, .3) * w; P = np.array([[0, 0], [w, 0], [w - f * s, d * r.uniform(.45, .6)], [w - f * s, d], [f * (not s), d], [f * (not s), d * r.uniform(.45, .6)]]); P = P[[0, 1, 2, 3, 4]] if s else P[[0, 1, 3, 4, 5]]; P = encaja(P * U, U) / U
        return orden((P - [j + .5, 0]) * U), T
    if partido == "franja":                                    # tendida a lo largo de la carretera; se entra por un extremo de la cara larga
        d = max(3, round(r.uniform(28, 36) / U)); w = max(7, round(n / d)); j = int(r.integers(1, 3)); j = j if r.random() < .5 else w - 1 - j; return orden((np.array([[0, 0], [w, 0], [w, d], [0, d]], float) - [j + .5, 0]) * U), T
    if partido in ("cuadrantes", "guarnición"):
        w = max(5, round(np.sqrt(n / r.uniform(.9, 1.35)))); d = max(5, round(n / w)); j = int(np.clip(round(w / 2 + r.integers(-1, 2)) - 1, 1, w - 2)); P = np.array([[0, 0], [w, 0], [w, d], [0, d]], float)
        if r.random() < .5:                                    # ochava: una o dos esquinas del fondo se cortan
            c = 1. / np.sqrt(2) * int(r.integers(1, 3)); Q = [[0, 0], [w, 0]]; k = r.random(); Q += [[w, d - c], [w - c, d]] if k < .7 else [[w, d]]; Q += [[c, d], [0, d - c]] if k > .4 else [[0, d]]; P = np.array(Q, float)
        return orden((P - [j + .5, 0]) * U), T
    e = r.uniform(1.2, 1.7); w = max(3, int(round(np.sqrt(n / e)))); d = max(3, int(round(n / w))); M = np.zeros((d + 12, w + 18), bool); x0 = 9
    if r.random() < .35 and partido != "cadena": w, d = d, w; M = np.zeros((d + 12, w + 18), bool)
    if partido == "cadena":                                    # dos o tres recintos encadenados y corridos unos de otros
        k = 3 if n > 38 and r.random() < .7 else 2; a = r.dirichlet(np.full(k, 9.)) * n; z = 0; x = x0; M = np.zeros((40, w + 40), bool)
        for i in range(k):
            wi = int(np.clip(round(np.sqrt(a[i] * r.uniform(.8, 1.7))), 3, 12)); di = int(np.clip(round(a[i] / wi), 3, 10)); wi = max(wi, 3); x_ = x if i == 0 else int(np.clip(x + r.choice([-2, -1, 1, 2]), 1, M.shape[1] - wi - 1))
            if i: l0, l1 = max(x, x_), min(x + wa, x_ + wi); T.append(((l0, z), (l1, z)))
            M[z:z + di, x_:x_ + wi] = True; x, wa = x_, wi; z += di
    else:                                                      # patio: rectángulo, ele o escalón
        f = str(r.choice(["rectángulo", "ele", "escalón"], p=[.4, .3, .3])); M[:d, x0:x0 + w] = True
        if f != "rectángulo": b = max(2, int(round(w * r.uniform(.35, .6)))); z = int(r.integers(1, max(2, d - 2))) if f == "escalón" else d - max(2, int(d * .45)); h = max(2, min(int(round(n * .28 / b)), d + 3 - z)); s = r.random() < .5; M[z:z + h, slice(x0 + w, x0 + w + b) if s else slice(x0 - b, x0)] = True
    P = contorno(M); f = np.nonzero(M[0])[0]; j = int(r.choice(f[1:-1] if len(f) > 2 else f)); o = np.array([j + .5, 0.]); return orden((P - o) * U), [((np.array(a) - o) * U, (np.array(b) - o) * U) for a, b in T]


# ---------------------------------------------------------------- reparto en alvéolos
def medida(z, F):
    if z in CASA:
        N = [n for n in CASA[z] if mio(n) and (box(n)[3] - box(n)[0]) * (box(n)[5] - box(n)[2]) < F["area"] / 13]; n = F["casas"].setdefault(z, str(F["r"].choice(N))) if N else None
        if n is None: return 99, 99, 99, (99,), 0
        B = box(n); return B[3] - B[0] + 3.4, B[3] - B[0] + 5, B[3] - B[0] + 9, (B[5] - B[2] + (5.5 if z in ("barracón", "jefatura") else 2.6),), z in ("garaje", "cobertizo")
    return MEDIDA["US" if F["bando"] == "US" else "otros"].get(z) or MEDIDA[""][z]


def caras(F):
    """Todos los frentes de muro donde se puede apoyar un alvéolo: (origen, sentido, normal hacia el patio, largo)."""
    P, t = F["P"], MURO[F["estilo"]]["t"]; C = []; n = len(P)
    for i in range(n):
        if i in F.get("abiertos", ()): continue                # lado sin muro: la plataforma de un aeródromo
        a, b = P[i], P[(i + 1) % n]; L = np.linalg.norm(b - a); v = (b - a) / L; m = np.array([-v[1], v[0]]); C.append({"a": a + m * t, "v": v, "n": m, "L": L, "i": i})
    for a, b, e in F["interiores"]: L = np.linalg.norm(b - a); v = (b - a) / L; m = np.array([-v[1], v[0]]); t_ = MURO[e]["t"]; C += [{"a": a + m * t_, "v": v, "n": m, "L": L, "i": -1}, {"a": b - m * t_, "v": -v, "n": -m, "L": L, "i": -1}]
    return C + list(F.get("apoyos", ()))


def encargo(r, F):
    """Programa de la base: el de su clase, sesgado por su oficio."""
    cl = F["programa"]; of = OFICIO.get(cl, {}).get(F["oficio"], {}); Q = []
    for z, (m, M), p in PROGRAMA[cl]:
        if z in of: k, p = of[z]; m, M = (max(k, 0),) * 2 if k else (1, 1)
        if r.random() < p: Q += [z] * int(r.integers(m, M + 1))
    Q += [z for z, (k, p) in of.items() if z in BARRIO and z not in {q[0] for q in PROGRAMA[cl]} and r.random() < p for _ in range(k)]
    if cl != "cop":                                            # una base grande no es una mediana con más hueco: dobla servicios
        for z, p in (("dormir", .9), ("suministros", .8), ("cobertizo", .7), ("vehículos", .7), ("cubeto", .5), ("descanso", .5)): Q += [z] * int(np.floor(p * max(F["area"] / 9000 - 1, 0) * (cl == "fob" or z != "dormir") + r.random()))
    if F["area"] < 2400: Q = [z for i, z in enumerate(Q) if z not in ("cobertizo", "suministros", "cocina", "quema", "descanso", "radio") and z not in Q[:i]]
    return Q


FRENTE = {"guardia", "dormir", "mando", "sanidad", "cubeto", "combustible", "letrinas", "cocina", "generador", "electricidad", "radio", "puesto"}          # las que se cierran por delante con un murete


def _apoyos(F, L, z, c, D, u0, u1, mu, pared):
    """Los tabiques de los lados llegan hasta el murete de delante, para que tenga de dónde arrancar. Devuelve qué lados apoyan, y los tabiques del vecino que hay que prolongar: [(índice, punta nueva)]."""
    tt = MURO[F["tabique"]]["t"]; fin = D - .25; ap, largo = [False, False], []
    if z not in FRENTE: return ap, largo
    for k, u in enumerate((u0 - tt, u1 + tt)):
        p = c["a"] + c["v"] * u; q = p + c["n"] * (D - .6)
        for i, (a, b) in enumerate(mu):
            if abs((a - p) @ c["v"]) < .1: mu[i] = (a, a + c["n"] * fin); ap[k] = True
        if ap[k]: continue
        for i, (a, b) in enumerate(F["tabiques"]):
            l = np.linalg.norm(b - a); v = (b - a) / l
            if v @ c["n"] > .995 and abs((a - p) @ c["v"]) < .9 and abs((a - p) @ c["n"]) < 1.5:
                h = float((b - p) @ c["n"]); ap[k] = True
                if h < fin: largo.append((i, a + v * (l + fin - h)))
                break
        else: ap[k] = bool(L.muro[L.ij(q + np.outer((-.7, -.35, 0., .35, .7), c["v"]))].any())
    return ap, largo


def reparte(r, F, L):
    """Parcela los frentes: cada función toma un tramo del ancho que necesita, pegada a una esquina o a la vecina. Los paños que sobran quedan desnudos o con un acopio."""
    F["casas"] = {}; F["r"] = r; C = caras(F); out = []; ir = list(F["pies"]); tt = MURO[F["tabique"]]["t"]; Q = encargo(r, F); prim = [z for z in Q if z in ("dormir", "mando", "vehículos", *OBRA_)]; n1 = len(Q); cop = F["clase"] == "cop"; tam = lambda z: -medida(z, F)[1] * medida(z, F)[3][0]
    Q = [z for z in Q if z == "guardia"] + sorted(prim, key=tam) + [z for z in Q if z not in prim and z != "guardia"]; tope = {"acopio": min(int(F["area"] // 1900) + 1, 4), "parapeto": min(int(F["area"] // 2200) + 1, 4), "descanso": 1 if cop else 2}; Q += [str(z) for z in r.permutation(RELLENO)] * 2; nv = {}; paso = L.paso; F["faltan"] = []
    for h, z in enumerate(Q):
        w0, wi, w1, fondos, coche = medida(z, F); mejor = None
        if h >= n1 and nv.get(z, 0) >= tope.get(z, 1): continue
        if z == "dormir" and cop: wi = min(wi, max(F["area"] / 165, w0))
        for D in fondos:
            for c in C:
                if c["L"] < w0: continue
                s = np.arange(0, c["L"], .5) + .25; v = np.arange(.25, D, .5); f = np.arange(D + .25, D + (3.4 if coche else 1.7), .5); g = lambda V: L.ij((c["a"] + s[:, None, None] * c["v"] + V[None, :, None] * c["n"]).reshape(-1, 2)); A = (L.libre & ~paso)[g(v)].reshape(len(s), -1).all(1) & L.libre[g(f)].reshape(len(s), -1).all(1); lab, m = nd.label(A)
                for k in range(1, m + 1):
                    j = np.nonzero(lab == k)[0]; s0, s1 = j[0] * .5, j[-1] * .5 + .5; pared = [L.muro[L.ij(c["a"] + e * c["v"] + v[:, None] * c["n"])].mean() > .55 for e in (s0 - .45, s1 + .45)]; g0, g1 = (0. if pared[0] else 2 * tt), (0. if pared[1] else 2 * tt); R = s1 - s0
                    for lado in (0, 1, 2):
                        mio_ = (g0, g1, 0)[lado]; W = min(wi * r.uniform(.92, 1.08), w1, R - mio_ - 2 * tt); resto = R - mio_ - W
                        if lado < 2 and resto < 2 * tt + 3.8: W = min(R - g0 - g1, w1)          # lo que sobra no da para nadie: se lo queda
                        if lado == 2:
                            if R < W + 4 * tt + 2: continue
                            u0 = s0 + 2 * tt + r.uniform(0, max(R - 4 * tt - W, 0))
                        else: u0 = s0 + g0 if lado == 0 else s1 - g1 - W
                        if W < w0: continue
                        u1 = u0 + W; o = c["a"] + c["v"] * (u0 + u1) / 2; q = o + c["n"] * D / 2; fr = o + c["n"] * (D + (1.9 if coche else 1.)); e = -.9 * (lado < 2) - .5 * (pared[0] + pared[1]) + r.uniform(0, .5) + .7 * (D != fondos[0]) + 1.6 * max(wi - W, 0) / wi + 1.1 * (lado == 2) - .7 * (c["i"] < 0 and F["clase"] == "fob")
                        for z2, q2 in ((o_["z"], o_["q"]) for o_ in out):
                            for K in ((z, z2), (z2, z)):
                                if K in PARES: t_, p_ = PARES[K]; x = np.linalg.norm(q - q2) / t_ - 1; e += p_ * min((x * 1.5 if x < 0 else x * .55) ** 2 * 3, 4); break
                        if z in PUERTA: t_, p_ = PUERTA[z]; e += p_ * min((np.linalg.norm(q) / t_ - 1) ** 2 * 3, 6)
                        if z in ("dormir", "mando", "munición", "cubeto") and c["i"] == 0: e += 1.4          # nada de esto junto a la cara de la puerta
                        b_ = F["barrios"][L.ij(q)][0]
                        if b_ and z in BARRIO and BARRIO[z] != F["nombre_barrio"][b_ - 1]: e += 2. if F["nombre_barrio"][b_ - 1] == "vida" or BARRIO[z] == "vida" else .8
                        if mejor is None or e < mejor[0]: mejor = (e, c, u0, u1, D, o, q, fr, pared, s0, s1)
            if mejor: break
        if mejor is None: F["faltan"].append(z) if h < n1 else None; continue
        e, c, u0, u1, D, o, q, fr, pared, s0, s1 = mejor; g = bear(c["n"]); T = L.rect(q, g, u1 - u0, D, .05); iz = not (pared[0] and u0 - s0 < .1); de = not (pared[1] and s1 - u1 < .1); mu = []
        for hay, u in ((iz, u0 - tt), (de, u1 + tt)):
            if hay and z not in ("parapeto", *OBRA_) and not (z in ("acopio", "guardia", "descanso", "agua") and r.random() < .7): mu.append((c["a"] + c["v"] * u, c["a"] + c["v"] * u + c["n"] * min(D * r.uniform(.72, 1.), 16.)))
        mu = [(a_, b_) for a_, b_ in mu for K in [L.linea(a_ + c["n"] * 1.2, b_, 2 * tt)] if (K & L.muro).sum() < .1 * K.sum()]          # si ahí ya hay un muro en ángulo, el tabique sobra
        ap, largo = _apoyos(F, L, z, c, D, u0, u1, mu, pared); M = np.zeros(T.shape, bool); N = M.copy()
        for i_, b_ in largo: N |= L.linea(F["tabiques"][i_][1], b_, 2 * tt)
        if largo and ((N & L.paso).sum() > .3 * N.sum() and not L.comunica(ir + [(*fr, .75)], T | N)): ap, largo = [k_ and not any(abs((F["tabiques"][i_][0] - c["a"]) @ c["v"] - u_) < 1.2 for i_, _ in largo) for k_, u_ in zip(ap, (u0 - tt, u1 + tt))], []; N[:] = False
        M |= N
        for a_, b_ in mu: M |= L.linea(a_, b_, 2 * tt)
        if not L.comunica(ir + [(*fr, 1.7 if coche else .75)], T | M): F["faltan"].append(z) if h < n1 else None; continue
        L.libre &= ~(T | M); L.muro |= M; ir.append((*fr, 1.7 if coche else .75)); nv[z] = nv.get(z, 0) + 1; F["tabiques"] += mu; L.paso |= L.rect(o + c["n"] * (D + (1.7 if coche else .85)), g, u1 - u0, 3.4 if coche else 1.7); out.append({"z": z, "o": o, "q": q, "g": g, "W": u1 - u0, "D": D, "fr": fr, "coche": coche, "cerrado": (bool(pared[0]) or iz, bool(pared[1]) or de), "apoyo": ap, "casa": F["casas"].get(z)})
        for i_, b_ in largo: F["tabiques"][i_] = (F["tabiques"][i_][0], b_)
    F["ir"] = ir; return out


# ---------------------------------------------------------------- composición
PARTIDOS = {"cop": {"patio": .27, "terraza": .22, "anillo": .2, "cadena": .17, "franja": .14}, "fob": {"patio": .16, "cuadrantes": .26, "terraza": .2, "cadena": .22, "anillo": .16}, "cuartel": {"guarnición": 1.}}
sorteo = lambda r, D: str(r.choice(list(D), p=np.array(list(D.values()), float) / sum(D.values())))


def corte(P, eje, c):
    """Tramo del recinto que atraviesa la recta eje = c (0: x constante, 1: z constante)."""
    Q = [];
    for a, b in zip(P, np.roll(P, -1, 0)):
        if (a[eje] - c) * (b[eje] - c) < 0: t = (c - a[eje]) / (b[eje] - a[eje]); Q.append(float((a + (b - a) * t)[1 - eje]))
    Q.sort(); return max(zip(Q[::2], Q[1::2]), key=lambda q: q[1] - q[0]) if len(Q) > 1 else None


def _mayor(A):
    """Mayor rectángulo de ciertos dentro de una máscara, valorando poco lo que pasa de 34 celdas de fondo: (valor, x0, x1, z0, z1)."""
    h = np.zeros(A.shape[1], int); M = (0, 0, 0, 0, 0)
    for z in range(A.shape[0]):
        h = np.where(A[z], h + 1, 0); P = []
        for x in range(len(h) + 1):
            c = h[x] if x < len(h) else 0; i = x
            while P and P[-1][1] >= c:
                i, a = P.pop(); w = x - i
                if min(w, a) >= 16 and max(w, a) >= 19: v = min(w, a, 34) * min(max(w, a), 60); M = max(M, (v, i, x, z + 1 - a, z + 1))
            P.append((i, c))
    return M


def espinas(r, F, L, n):
    """Los claros grandes entre calles se vuelven manzanas: un tabique por el medio y servicios adosados a sus dos caras, de frente a la calle de cada lado."""
    k = max(int(round(L.k)), 1); e = F["tabique"]; t = MURO[e]["t"]; ocupado = ~L.libre | L.paso | L.vial | (L.d < 13.5); usado = np.zeros(ocupado.shape, bool)
    for _ in range(n):
        A = nd.distance_transform_edt(~(ocupado | usado))[k // 2::k, k // 2::k] / k > 1.2; v, x0, x1, z0, z1 = _mayor(A)
        if not v: return
        lo = L.lo + np.array([x0, z0]); hi = L.lo + np.array([x1, z1]); w = hi - lo; g = 0 if w[0] >= w[1] and w[1] >= 16 or w[1] > 40 and w[0] >= 19 else 1; c = (lo + hi) / 2; l = min(w[g] - r.uniform(3., 6.), 52.); u = np.eye(2)[g]
        if l < 13.: return
        c = c + np.eye(2)[1 - g] * r.uniform(-1.5, 1.5) * (w[1 - g] > 26); a, b = c - u * l / 2, c + u * l / 2; F["interiores"].append((a, b, e)); M = L.linea(a, b, 2 * t); L.muro |= M; L.libre &= ~M; usado |= L.rect(c, 0., w[0] + 2., w[1] + 2.)


def interiores(r, F, L):
    """Muros interiores que ordenan el recinto. Dependen del planteamiento, no de lo que sobra. Cada uno da dos frentes donde apoyarse."""
    P, p, e = F["P"], F["partido"], F["tabique"]; t, T0 = MURO[e]["t"], MURO[F["estilo"]]["t"]; E = []; lo, hi = P.min(0), P.max(0); h = hi[1]; lab = np.zeros(L.d.shape, np.int32); zz = (np.arange(L.n[1]) + .5)[:, None] / L.k + L.lo[1]; xx = (np.arange(L.n[0]) + .5)[None] / L.k + L.lo[0]; nb = []

    def cierra(a, b, paso=7.6, e_=None):
        """Muro de lado a lado con un paso de camión pegado a uno de los extremos."""
        v = uno(b - a); l = np.linalg.norm(b - a); a, b, v = (b, a, -v) if r.random() < .5 else (a, b, v); E.append((a + v * (T0 + .03), b - v * (paso + T0), e_ or e))

    if p == "cadena":
        zs = sorted(float(a[1]) for a, _ in F["tabiques_planta"]); [cierra(a, b, e_=F["estilo"] if r.random() < .5 else e) for a, b in F["tabiques_planta"] if np.linalg.norm(b - a) > 15]; lab = np.broadcast_to(1 + sum((zz > z).astype(np.int32) for z in zs), lab.shape).copy(); nb = ["servicio", "vida", "vida"] if len(zs) < 2 else ["servicio", "fuegos", "vida"]
    elif p == "terraza":                                       # el fortín del fondo se cierra con un muro propio; delante quedan los fuegos y lo que rueda
        z = h * r.uniform(.5, .62); q = corte(P, 1, z)
        if q and h > 48: cierra(np.array([q[0], z]), np.array([q[1], z]), 6.6, F["estilo"] if r.random() < .6 else e); lab = np.broadcast_to(1 + (zz > z).astype(np.int32), lab.shape).copy(); nb = ["servicio", "vida"]
    elif p == "cuadrantes":                                    # dos viales en cruz con sus muros a los lados: cada cuadrante es un recinto al que se entra desde el cruce
        zc = h * r.uniform(.42, .56); lab = np.broadcast_to(1 + (xx > 0) + 2 * (zz > zc), lab.shape).astype(np.int32).copy(); B = ["servicio", "fuegos"]; r.shuffle(B); C = ["vida", "vida"]; nb = [*B, *C]; a = r.uniform(4.6, 5.6)
        for s in (-1, 1):
            for z0, z1 in ((17. + r.uniform(0, 5), zc - 5.6 - r.uniform(0, 7)), (zc + 5.6 + r.uniform(0, 7), h - T0 - r.uniform(0, 14.))):
                if z1 - z0 > 11 and r.random() < .85: E.append((np.array([s * a, z0]), np.array([s * a, z1]), e))
    elif p == "guarnición": pass
    elif F["clase"] == "fob":                                  # patio o anillo grande: una espina a un lado del centro, sin cegar la entrada
        nucleo = L.libre & (L.d > 21.)
        for h_ in range(1 + (F["area"] > 9800) + (F["area"] > 14500)):          # cuanto más grande el patio, más espinas: cada una da dos frentes y parte el vacío
            mejor = None
            for g in (0, 1):
                for c in np.arange(lo[g], hi[g], 2.):
                    s = np.arange(lo[1 - g], hi[1 - g], 1.); q = np.c_[np.full(len(s), c), s] if g == 0 else np.c_[s, np.full(len(s), c)]; ok = nucleo[L.ij(q)] & (q[:, 1] > 27) & (np.abs(q[:, 0]) > (12. if g == 0 else -1.)); k_, m = nd.label(ok)
                    for k in range(1, m + 1):
                        j = np.nonzero(k_ == k)[0]; l = len(j)
                        if l >= 16 and (mejor is None or l + r.uniform(0, 22) > mejor[0]): mejor = (l + r.uniform(0, 14), q[j[0]], q[j[-1]])
            if not mejor: break
            a, b = mejor[1:]; l = np.linalg.norm(b - a); k = min(l, r.uniform(24, 44)); m = (a + b) / 2 + (b - a) / l * r.uniform(-.5, .5) * (l - k); v = (b - a) / l; E.append((m - v * k / 2, m + v * k / 2, e)); nucleo &= ~L.linea(m - v * k / 2, m + v * k / 2, 54.)
    if len(nb) and F["programa"] != "cuartel": F["barrios"], F["nombre_barrio"] = lab, nb
    for a, b, k in E: M = L.linea(a, b, 2 * MURO[k]["t"]); L.libre &= ~M; L.muro |= M
    return E


def torres(r, F, L):
    """Torres en las esquinas, dentro del muro y mirando afuera: una cada ochenta y cinco metros de cerca, repartidas."""
    P = F["P"]; n = len(P); t = MURO[F["estilo"]]["t"]; per = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1).sum(); k = int(np.clip(round(per / (125 if F["clase"] == "cop" else 90) + r.normal(0, .6)), 1, 3 if F["clase"] == "cop" else 6)); N = [m for m in piezas("torre", F["bando"])]; nm = str(r.choice(N)); B = box(nm); w, d = B[3] - B[0], B[5] - B[2]; C = []
    for i in range(n):
        a, b, c = P[i - 1], P[i], P[(i + 1) % n]; u, v = uno(a - b), uno(c - b); co = float(u @ v); convexa = (b - a)[0] * (c - b)[1] - (b - a)[1] * (c - b)[0] > 0
        if not convexa or co < -.94 or np.linalg.norm(b) < 13: continue
        for q, w_ in ((v, u), (u, v)):                         # apoyada en uno de los dos muros, tan metida en la esquina como quepa
            m = np.array([-q[1], q[0]]); m = m if m @ w_ > 0 else -m; hecho = False
            for s in np.arange(w / 2 + t, w / 2 + 14, .5):
                p = b + q * s + m * (t + d / 2 + .15); R = L.rect(p, bear(-m), w, d, .1)
                if L.libre[R].all() and R.any(): C.append((p, bear(-m), i)); hecho = True; break
            if hecho: break
    out = []; r.shuffle(C)
    while C and len(out) < k:
        j = max(range(len(C)), key=lambda i: min([np.linalg.norm(C[i][0] - o[0]) for o in out] or [np.linalg.norm(C[i][0]) * .6]) + r.uniform(0, 8)); q = C.pop(j)
        if out and min(np.linalg.norm(q[0] - o[0]) for o in out) < 26: continue
        out.append(q)
    for p, g, _ in out: M = L.rect(p, g, w, d, .3); L.libre &= ~M
    F["torre"] = nm; return out


def proyecta(r, clase, bando, estilo, area, partido=None, oficio=None, programa=None, forma=None):
    """Dibuja una base entera sobre el papel: devuelve su ficha, con la obra dentro, o None si no sale. Con forma = (contorno, lados sin muro), la planta la pone el terreno."""
    prg = programa or clase; U = forma[3] if forma and len(forma) > 3 else MODULO[estilo]; partido = "a la medida" if forma else partido or sorteo(r, PARTIDOS[prg]); P, T = (forma[0].copy(), []) if forma else planta(r, partido, area, U)
    if P is None or len(P) < 4 or area_(P) < area * .5: return None
    tb = sorteo(r, {k: 1. + (i == 0) for i, k in enumerate(dict.fromkeys(TABIQUE[estilo]))}); of = oficio or str(r.choice(list(OFICIO.get(prg, {"guarnición": 0})))); O = Obra(r, bando)
    F = {"P": P, "clase": clase, "programa": prg, "bando": bando, "estilo": estilo, "tabique": tb, "pretil": sorteo(r, {"sacos medios": .6, "sacos": .4}), "partido": partido, "oficio": of, "area": area_(P), "U": U, "tabiques": [], "tabiques_planta": T, "obra": O, "r": r}
    if forma: F["abiertos"] = tuple(forma[1]); F["portal"] = forma[2] if len(forma) > 2 else "portón"
    t = MURO[estilo]["t"]; L = Lienzo(P, t); F["L"] = L; F["barrios"] = np.zeros(L.d.shape, np.int32); F["nombre_barrio"] = []; fondo = float(L.d.max()); ent = min(16., fondo + 4); L.paso |= L.rect((0., ent / 2), 0., 7.6, ent + 1); F["pies"] = [(0., ent, 1.7)]
    F["interiores"] = interiores(r, F, L); F["torres"] = torres(r, F, L)
    # traviesa: un lienzo frente a la puerta para que desde fuera no se vea el patio
    F["traviesa"] = None; z = r.uniform(12., 15.)          # en un cuartel con calle no la hay: la calle sigue recta desde la puerta
    if fondo > 15 and partido not in ("cuadrantes",) and r.random() < (.6 if clase == "cop" else .8):
        l = r.uniform(8.5, 12.); x = r.uniform(-1.5, 1.5); M = L.rect((x, z), 0., l, 2 * MURO[tb]["t"]); N = L.rect((x, z), 0., l + 14, 9.)
        if L.libre[N].mean() > .97: F["traviesa"] = (np.array([x - l / 2, z]), np.array([x + l / 2, z])); L.paso &= ~L.rect((0., ent / 2), 0., 7.6, ent + 1); L.paso |= N | L.rect((0., z / 2), 0., 7.6, z); L.libre &= ~M; F["pies"] = [(x - l / 2 - 3.6, z, 1.7), (x + l / 2 + 3.6, z, 1.7)]
    if prg == "cuartel": hileras(r, F, L); L.paso |= L.linea((0., 9.), F["vial"][0] * [0, 1], 9.6) if F["vial"] else False; plaza(r, F, L); F["vial"] and calles(F, L)
    Z = reparte(r, F, L); F["alveolos"] = F.get("hileras", []) + Z
    if len(Z) < 4: return None
    helipuertos(r, F, L); levanta_(r, F, L); return F


LEYES = {"cop": ("dormir", "mando"), "fob": ("dormir", "mando", "suministros", "vehículos"), "cuartel": ("barracón", "vehículos")}


PASA = ("puerta", "cubre", "encima", "plancha", "señal", "tarima", "carril", "fin", "contención")          # papeles que no cierran el paso (un muro de contención ensancha bajo tierra, no en la calle): el raíl de la grúa va embebido en el muelle y el tope de una calle ciega está donde la calle acaba


def boca(F, z0=-3., z1=5.):
    """Ancho libre de verdad en el portón, de fuera adentro: ni el muro de la esquina, ni un tapón, ni un trasto pueden comérselo."""
    C = [quad(foot(*q[:5])) for q in F["obra"].Q if q[2] < 24 and str(q[5].get("tag", "")) not in PASA and not q[5].get("cubre") and not q[0].startswith(("Cone", "Decal", "CamoNet_", "CanvasCover")) and kind(q[0]) in (EDIFICIO, CERCA, OBJETO, POSTE)]; a, b = -9., 9.
    for c in C:
        if c[:, 1].min() > z1 or c[:, 1].max() < z0 or np.abs(c[:, 0]).min() > 14: continue
        e = np.roll(c, -1, 0); x = [p[0] for p in c if z0 <= p[1] <= z1]
        for z in (z0, z1): x += [p[0] + (q[0] - p[0]) * (z - p[1]) / (q[1] - p[1]) for p, q in zip(c, e) if (p[1] - z) * (q[1] - z) < 0]
        if not x: continue
        if min(x) <= 0 <= max(x): return 0.
        if min(x) > 0: b = min(b, min(x))
        else: a = max(a, max(x))
    return float(b - a)


def limpia(F, ancho=5.5):
    """Dos cosas que no se negocian: ningún muro con rendija y un portón por el que pasa un camión."""
    return not F["obra"].rendijas() and boca(F) >= ancho


def cegados(F, ancho=1.2):
    """Recintos a los que no se puede entrar andando: [(alvéolo, hueco más ancho)]."""
    M = np.array([foot(*q[:5]) for q in F["obra"].Q if q[5]["modo"] == "muro" and q[5]["tag"] != "bordillo"] or np.zeros((0, 6))); out = []
    for Z in F.get("alveolos", ()):
        if Z["z"] not in FRENTE or not len(M): continue
        u = np.arange(-Z["W"] / 2 + .1, Z["W"] / 2, .1); p = np.asarray(Z["o"]) + np.stack([np.repeat(u, 9), np.tile(np.linspace(Z["D"] - 1.4, Z["D"] + .2, 9), len(u))], -1) @ rot(Z["g"]).T; d = p[:, None] - M[None, :, :2]
        tapa = ((np.abs((d * M[None, :, 2:4]).sum(2)) < M[:, 4]) & (np.abs(d[..., 1] * M[None, :, 2] - d[..., 0] * M[None, :, 3]) < M[:, 5])).any(1).reshape(-1, 9).any(1); n = k = 0
        for x in tapa: k = 0 if x else k + 1; n = max(n, k)
        if n * .1 < ancho - 1e-6: out.append((Z, n / 10))
    return out


def abre(F):
    """Un murete que al rematarse cerró la entrada de su recinto pierde un paño: el que deje paso sin abrir una rendija en otro sitio."""
    O = F["obra"]
    for Z, _ in cegados(F):
        R = rot(Z["g"]); C = []
        for i, q in enumerate(O.Q):
            if q[5]["modo"] != "muro" or q[5]["tag"] not in ("pretil", "tapón"): continue
            f = foot(*q[:5]); x, y = (np.array(f[:2]) - np.asarray(Z["o"])) @ R
            if abs(x) < Z["W"] / 2 + .4 and Z["D"] - 1.8 < y < Z["D"] + .6: C.append((f[4], -abs(x), i))
        C = [i for *_, i in sorted(C)]; antes = O.Q; casas = O.tapas(); k0 = len(rendijas(O.Q, casas))
        for fuera_ in [{i} for i in C] + [{i, j} for a, i in enumerate(C) for j in C[a + 1:]]:
            O.Q = [q for i, q in enumerate(antes) if i not in fuera_]
            if not any(q is Z for q, _ in cegados(F)) and len(rendijas(O.Q, casas)) <= k0: O.Q = antes; O.quita(fuera_); break
            O.Q = antes


def despeja(F):
    """Nada pisa una calle de dentro; y si por quitarlo se abre un muro, se vuelve a cerrar."""
    from .aerodromo import _libra
    n = _libra(F)
    for quita in (False, True):
        if not n or not F["obra"].rendijas(): break
        F["obra"].sella(quita); n = 1 + _libra(F)
    F["obra"].quita(set(F["obra"].sueltos())); abre(F)


def elige(r, clase, bando, estilo, area, n=8, partido=None, oficio=None, programa=None, vistas=(), forma=None):
    """Levanta varios proyectos sobre el papel, descarta los que incumplen una ley y se queda con el mejor compuesto que no se parezca a los ya hechos."""
    from . import critica
    M = None; prg = programa or clase; V = [q for _, q, _ in vistas]; partido = partido or (None if forma else sorteo(r, {k: v * .3 ** V.count(k) for k, v in PARTIDOS[prg].items()}))          # el planteamiento se decide una vez y se afina: si compitieran entre sí ganaría siempre el mismo
    for i in range(n * 3):
        if i == n * 2 and M is None: partido = None
        F = proyecta(r, clase, bando, estilo, area, partido, oficio, programa, forma)
        if F is None: continue
        if F.get("viales"): despeja(F)
        o = critica.de_obra(F["obra"], F["P"]); e, D = critica.nota(o, clase.upper()); Z = [q["z"] for q in F["alveolos"]]; F["rendijas"] = F["obra"].rendijas(); F["boca"] = boca(F); e += 6. * max(5.5 - F["boca"], 0.) + 3. * sum(z not in Z for z in LEYES[prg]) + .15 * len(F["faltan"]) + .8 * len(F["obra"].huecos) + 6. * len(F["rendijas"]); h = critica.huella(o); e += sum(1.6 * np.exp(-np.linalg.norm(h - g) ** 2 / .5) + .7 * (p == F["partido"]) + .5 * (q == F["oficio"]) for g, p, q in vistas); F["nota"], F["defectos"], F["huella"] = e, D, h
        F["sano"] = not F["rendijas"] and F["boca"] >= 5.5
        if M is None or (not F["sano"], e) < (not M["sano"], M["nota"]): M = F          # por bien compuesto que esté, uno que incumple solo sale si no hay otro
        n -= F["sano"]          # el que no cierra o no deja pasar no cuenta: se dibuja otro
        if n <= 0: break
    return M


def hileras(r, F, L):
    """Cuartel permanente: barracones en paralelo, con el testero hacia un vial común y la misma separación entre todos."""
    N = [n for n in CASA["barracón"] if mio(n)]; P = F["P"]
    if not N: return
    n = str(r.choice(N)); B = box(n); w, d = B[3] - B[0], B[5] - B[2]; lo, hi = P.min(0), P.max(0); s = r.uniform(9., 13.); z = hi[1] - MURO[F["estilo"]]["t"] - 5.5 - d / 2; q = corte(P, 1, hi[1] - 9.); H = []
    if not q: return
    a = q[1] - q[0] - 12; k = int(min((a + s) // (w + s), 5)); x0 = (q[0] + q[1]) / 2 - ((k - 1) * (w + s)) / 2
    for i in range(k):
        p = np.array([x0 + i * (w + s), z]); M = L.rect(p, 180., w, d, .6)
        if not L.libre[M].all(): continue
        L.libre &= ~M; H.append({"z": "barracón", "q": p, "g": 180., "W": w, "D": d, "fr": p - [0, d / 2 + 2.5], "coche": False, "casa": n, "o": p + [0, d / 2 + 1.4], "cerrado": (False, False)}); F["pies"].append((*H[-1]["fr"], .75))
    zv = z - d / 2 - 6.4
    if H: L.paso |= L.rect(((q[0] + q[1]) / 2, zv), 0., q[1] - q[0] - 8, 9.6)
    F["hileras"] = H; F["vial"] = (np.array([q[0] + 7.5, zv]), np.array([q[1] - 7.5, zv])) if H else None


def calles(F, L, *mas):
    """Las calles de la base, como carreteras de verdad: el eje que viene de la puerta, el vial y los ramales que se pidan."""
    F["viales"] = [{"Q": np.asarray(q, float), "kind": "asfalto", "w": 8.} for q in ([np.zeros(2), F["eje"][1]], F["vial"], *mas)]
    for v in F["viales"]: q = v["Q"]; m = L.linea(q[0], q[1], 8.); L.vial |= m; L.paso |= m


def plaza(r, F, L):
    """Plaza de armas a un lado del eje: solado de hormigón, mástil y tribuna de cara al vial. Lo único grande que se deja vacío a propósito."""
    F["plaza"] = None
    if not F.get("vial"): return
    z1 = F["vial"][0][1]; F["eje"] = (np.array([0., 9.]), np.array([0., z1]))
    for _ in range(60):
        w, d = r.uniform(22, 32), r.uniform(17, 24); s = r.choice([-1, 1]); c = np.array([s * (6.4 + w / 2), z1 - 6.2 - d / 2 - r.uniform(0, 14)]); M = L.rect(c, 0., w, d, 1.5)
        if c[1] - d / 2 < 20 or not L.libre[M].all() or (L.paso[M].mean() > .1): continue
        F["plaza"] = (c, w, d, s); L.libre &= ~L.rect(c, 0., w, d); F["pies"].append((*(c + [0, -d / 2 - 2.]), .75)); return


def helipuertos(r, F, L):
    """Zona de aterrizaje donde el patio deja un círculo limpio. En una FOB casi siempre; en un COP, si cabe sin estorbar."""
    F["helis"] = []; k = {"aviación": 2}.get(F["oficio"], 1) if F["clase"] == "fob" else int(r.random() < .45); lib = L.libre & ~L.rect((0., 5.), 0., 12., 14.); lib &= ~L.linea(*F["eje"], 13.) if F.get("eje") else lib; lib &= ~nd.binary_dilation(L.vial, iterations=5)
    if F.get("traviesa"): lib &= ~L.linea(*F["traviesa"], 9.)          # lejos de la pantalla de la puerta: las palas necesitan aire
    for _ in range(k):
        D = nd.distance_transform_edt(np.pad(lib, 1))[1:-1, 1:-1] / L.k; m = float(D.max())
        if m < 10.2: break
        C = np.argwhere(D > max(m - 1.5, 10.)); i, j = C[int(r.integers(len(C)))]; c = (np.array([j, i]) + .5) / L.k + L.lo; g = F["alveolos"][0]["g"] if len(F["alveolos"]) else 0.; F["helis"].append((c, g % 90.)); lib &= ~L.rect(c, 0., 19., 19.)


# ---------------------------------------------------------------- construcción sobre el papel
def levanta_(r, F, L):
    """Pone cada pieza de la base en la obra, por orden de importancia: cerca, puerta, muros, torres, alvéolos, suelo y rastro."""
    from .alveolos import amuebla
    O, P, e = F["obra"], F["P"], F["estilo"]; t = MURO[e]["t"]; O.cadena(P, e, True, [(0, -P[0][0], F["U"])] + [(i, l / 2, l + 6.) for i in F.get("abiertos", ()) for l in [float(np.linalg.norm(P[(i + 1) % len(P)] - P[i]))]]); [O.muro(a, b, k, "tabique", remate=True) for a, b, k in F["interiores"]]
    if F["traviesa"] and not F.get("viales"): O.muro(*F["traviesa"], "te" if e in ("hesco", "hormigón") and r.random() < .5 else F["tabique"], "traviesa")
    for a, b in F["tabiques"]: O.muro(a, b, F["tabique"], "tabique", remate=True)
    entrada(r, F, L); O.sella(); B = box(F["torre"])
    for p, g, _ in F["torres"]: O.pon(F["torre"], *p, g, centro=True, modo="recto", tag="torre"); q = p - rot(g)[:, 1] * ((B[5] - B[2]) / 2 + .9) + rot(g)[:, 0] * 1.2; n = O.nombre("cajas munición" if r.random() < .5 else "bidón lleno"); O.pon(n, *q, g, centro=True)
    for c, g in F["helis"]: helipuerto(r, O, c, g)
    for Z in F["alveolos"]: amuebla(O, F, Z)
    fuera(r, F, L); suelo(r, F, L); O.sella(True); abre(F); rastro(r, F, L)


def helipuerto(r, O, c, g):
    """Planchas de aeródromo a matajunta, señal pintada y sacos en las esquinas para que no se levanten."""
    n = f"AirfieldMatting_{'US' if O.b == 'US' else 'USSR'}_01_long"; R = rot(g); B = box(n); l, w = B[3] - B[0] - .22, B[5] - B[2] - .02
    for j in range(int(15.4 // w)):
        for i in range(4 + j % 2): u = (i - 1.5 - (j % 2) * .5) * l; q = c + R @ np.array([u, (j - 15.4 / w / 2 + .5) * w]); O.pon(n if abs(u) < 2.1 * l - .1 or not j % 2 else n.replace("long", "short"), *(q + (R @ np.array([-np.sign(u) * l / 4, 0]) if j % 2 and abs(u) > 1.6 * l else 0)), g, centro=True, cubre=True, tag="plancha")
    O.pon("Decal_Helipad_01", *c, g, centro=True, cubre=True, dy=.06, tag="señal")
    for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1)): O.pon(O.nombre("saco suelto"), *(c + R @ np.array([a * 7.6, b * 7.9])), g + r.uniform(-20, 20), centro=True)


def portal(r, F):
    """La entrada de una fortaleza: un pasillo de lado a lado del muro, barrera a media hondura, garita al abrigo y dientes de dragón fuera. Una puerta alta («cerrada») no tiene nada de esto: allí se llega por la ronda."""
    from .niveles import ANCHO
    O, U, b = F["obra"], F["U"], F["bando"]; F["entrada"] = F["portal"]; F["obstáculos"] = []; F["camino"] = np.array([[0., 0.], [0., -36.]]); lado = r.choice([-1, 1])
    if F["portal"] == "cerrada": return
    O.pon("BarGate_01", 0., -ANCHO / 2, 0., sc=min((U - .15) / 8.7, 1.1), centro=True, cubre=True, modo="recto", tag="puerta"); gb = "GuardBox_01_beige" if b != "US" else "GuardBox_01_blue"; G = box(gb); O.pon(gb, lado * (U / 2 + .5 + (G[3] - G[0]) / 2), 1.1 + (G[5] - G[2]) / 2, 0., centro=True, modo="recto", tag="garita")
    O.pon("SignLarge_MilitaryBase", -lado * (U / 2 + 2.4), -ANCHO - 1.5, 180., centro=True, modo="recto"); O.pon("SignCheckpoint_01_stop", lado * (U / 2 + .7), -ANCHO - 1., 180., centro=True, modo="recto")
    for s in (-1, 1):
        for i in range(int(r.integers(2, 5))):
            for k in range(2): O.pon("Dragonsteeth_01_new", s * (U / 2 + 1.5 + 2.1 * i + 1.05 * k), -ANCHO - 4.6 - 1.9 * k + r.normal(0, .12), r.uniform(-8, 8), centro=True, tag="erizo")


def entrada(r, F, L):
    """La puerta: por dónde se frena, quién vigila y qué se ve al llegar. z negativa es el camino."""
    if F["estilo"] == "muralla": return portal(r, F)
    O, e, U, b = F["obra"], F["estilo"], F["U"], F["bando"]; t = MURO[e]["t"]; m = U / 2; permanente = e in ("hormigón", "hormigón pintado", "alambrada"); K = {"embudo": .4, "zigzag": .3, "fortines": .3} if not permanente else {"cuerpo de guardia": .65, "fortines": .35}; K = {"fortines": 1.} if F.get("programa") == "isla" and not permanente else K; k = F["entrada"] = sorteo(r, K); bajo = {"hesco": "hesco bajo", "sacos": "sacos medios"}.get(e, "sacos medios"); F["obstáculos"] = []; F["camino"] = np.array([[0., 0.], [0., -36.]])
    if permanente and mio("MetalGate_USSR_02"): O.pon("MetalGate_USSR_02", 0., 0., 0., sc=min(U / 9.7, 1.) if U < 9.7 else 1., centro=True, cubre=True, modo="recto", tag="puerta") if r.random() < .0 else O.pon("BarGate_01", 0., -.4, 0., sc=min((U - .2) / 8.7, 1.1), centro=True, cubre=True, modo="recto", tag="puerta")
    else: O.pon("BarGate_01", 0., -t - .1 if k != "fortines" else 0., 0., sc=min((U - .2) / 8.7, 1.1), centro=True, cubre=True, modo="recto", tag="puerta")
    luz = (U - 8.7 * min((U - .2) / 8.7, 1.1)) / 2
    if luz > .25: [O.pon(f"Sandbag_01_short_high_{'plastic' if b == 'US' else 'burlap'}", s * (m - luz / 2 + .05), -.4, 90., centro=True, modo="muro", tag="jamba", cubre=False, salvo=range(O.n)) for s in (-1, 1)]          # dos machones de sacos cierran lo que la barrera no alcanza
    lado = r.choice([-1, 1]); nb = O.nombre("búnker"); B = box(nb); bw, bd = B[3] - B[0], B[5] - B[2]
    def fortin(s, dentro=False): return O.pon(nb, s * (m + bw / 2 + .1), (MURO[e]["r"] + bd / 2 - .06) * (1 if dentro else -1), 180., centro=True, modo="recto", tag="búnker", salvo=[i for i, q in enumerate(O.Q) if q[5]["tag"] in ("muro", "jamba")])          # siempre arrimado al muro, sin rendija por detrás
    if k == "embudo":                                          # dos alas que abren hacia el camino y un nido detrás de una de ellas
        g = np.radians(r.uniform(14, 30)); l = r.uniform(7.5, 12.)
        for s in (-1, 1): a = np.array([s * (m + t * .35), -t - .5]); q = a + np.array([s * np.sin(g), -np.cos(g)]) * l * (1. if s == lado else r.uniform(.6, 1.)); O.muro(a, q, bajo, "ala"); F["obstáculos"].append(q + [s * 1.4, -1.8])
        q = np.array([lado * (m + bw / 2 + .3), t + bd / 2 + .1]); M = L.rect(q, 0., bw, bd, .2)
        if r.random() < .5 and (L.d[M] > t - .3).all(): fortin(lado, True)
    elif k == "zigzag":                                        # dos lienzos cruzados: se entra despacio y sin línea recta
        z1, z2 = -t - r.uniform(9., 11.), -t - r.uniform(21., 24.); x = m + 2.9          # cada lienzo cierra media calzada y un poco más; el camino los rodea haciendo una ese
        O.muro((-lado * x, z1), (lado * .8, z1), bajo, "zigzag"); O.muro((lado * x, z2), (-lado * .8, z2), bajo, "zigzag"); fortin(lado); F["obstáculos"] += [np.array([-lado * (x + 2.2), z1]), np.array([lado * (x + 2.2), z2]), np.array([lado * 9.6, z1]), np.array([-lado * 9.6, z2])]          # erizos por fuera: el único hueco es el del camino
        F["camino"] = np.array([[0., 0.], [0., -t - 3.], [lado * 4.6, z1], [0., (z1 + z2) / 2], [-lado * 4.6, z2], [0., z2 - 9.], [0., z2 - 16.]])
    elif k == "fortines":
        for s in (-1, 1):
            if s == lado or r.random() < .6: fortin(s); O.muro((s * (m + bw + .3), -t - bd * .5), (s * (m + bw + 3.35), -t - bd * .5), "sacos medios", "ala")
        F["obstáculos"] += [np.array([s * (m + 1.5), -t - bd - 3.6]) for s in (-1, 1)]
    else:                                                      # garita, señal y, dentro, el cuerpo de guardia
        gb = "GuardBox_01_beige" if b != "US" else "GuardBox_01_blue"; G = box(gb); x = lado * (m - max(luz, 0.) / 2 + .5 + (G[3] - G[0]) / 2); O.pon(gb, x, -MURO[e]["r"] - (G[5] - G[2]) / 2 - .04, 180., centro=True, modo="recto", tag="garita"); O.pon("SignLarge_MilitaryBase", -lado * (m + 2.6), -t - 1.2, 180., centro=True, modo="recto"); [O.pon("CNCBlock" if mio("CNCBlock") else "RoadBlock_01", -lado * (m + .5), -t - 6. - 2.54 * i, 90., centro=True, tag="corte") for i in range(3)]
    O.pon("SignCheckpoint_01_stop", -lado * (m + .9), -t - 1., 180., centro=True, modo="recto")
    E = "CzechHedgehog_01_rusty" if b != "US" or r.random() < .5 else "Dragonsteeth_01_new"
    for q in F["obstáculos"]:
        s = np.sign(q[0]) or 1.
        for i in range(int(r.integers(2, 4))): O.pon(E, q[0] + s * 2.3 * i, q[1] + r.normal(0, .35), r.uniform(0, 90), centro=True, modo="pisa", tag="erizo")


def camino(F, paso=1.):
    """Por dónde se llega: del portón hacia fuera, en ejes propios, ya redondeado. La carretera del mapa se empalma en su último punto."""
    Q = F["camino"]; P = np.vstack([Q[0], Q, Q[-1]]); out = []
    for i in range(1, len(P) - 2):
        a, b, c, d = P[i - 1:i + 3]; n = max(2, int(np.linalg.norm(c - b) / paso)); t = np.linspace(0, 1, n, endpoint=False)[:, None]; out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return np.vstack([*out, Q[-1:]])


def separa(P, o):
    """El mismo contorno, llevado hacia fuera."""
    n = len(P); V = [uno(P[(i + 1) % n] - P[i]) for i in range(n)]; N = [np.array([v[1], -v[0]]) for v in V]; Q = []
    for i in range(n): A = np.array([N[i - 1], N[i]]); Q.append(P[i] + (np.linalg.solve(A, [o, o]) if abs(np.linalg.det(A)) > .3 else N[i] * o))
    return np.array(Q)


def fuera(r, F, L):
    """Obras exteriores: alambrada paralela, segundo cinturón por el lado del enemigo o nada. Siempre siguen al muro."""
    O, P = F["obra"], F["P"]; cop = F["clase"] == "cop"; k = sorteo(r, {"alambrada": .5, "cinturón": .2, "nada": .3}) if F["estilo"] not in ("alambrada", "muralla") and "abiertos" not in F else "nada"; F["exterior"] = k
    if k == "nada": return
    e = "espino triple" if r.random() < .55 else "espino"; Q = separa(P, r.uniform(4.5, 8.)); w = {"zigzag": 34., "embudo": 26.}.get(F["entrada"], 24.); L0 = np.linalg.norm(Q[1] - Q[0])
    if k == "cinturón":                                        # segundo muro por el lado que da la cara: lados seguidos, doblados en las esquinas y rematados antes de llegar a la entrada
        e = "hesco bajo" if F["estilo"] == "hesco" else "parapeto"; Q = separa(P, r.uniform(9., 13.)); n = len(Q); m = int(np.clip(round(n * r.uniform(.35, .7)), 1, n - 1)); i = int(r.integers(1, n - m + 1)); C = [Q[j % n] for j in range(i, i + m + 1)]
        for h, o in ((0, 1), (-1, -2)): v = C[o] - C[h]; l = np.linalg.norm(v); C[h] = C[h] + v / l * l * r.uniform(.05, .4)
        O.cadena(C, e, False, tag="cinturón"); return
    O.cadena(Q, e, True, [(0, -Q[0][0], w)], "alambre")


def suelo(r, F, L):
    """Firme y rodadas: el patio se pisa entero, los coches marcan siempre las mismas huellas y a pie se ataja."""
    O = F["obra"]; O.manchas.insert(0, (F["P"], F.setdefault("firme", sorteo(r, {"tierra": .5, "grava": .3, "hierba": .2} if F["clase"] == "cop" else {"tierra": .4, "grava": .6}))))
    for coche, a, w in ((True, 1.9, 4.), (False, .8, 1.3)):
        I = [Z["fr"] for Z in F["alveolos"] if Z["coche"] == coche] + ([c for c, _ in F["helis"]] if coche else [p - rot(g)[:, 1] * 6 for p, g, _ in F["torres"]])
        firme = lambda p, q: "viales" in F and L.vial[L.ij([p, (p + q) / 2, q])].all()          # sobre el asfalto no queda huella
        if I: [O.rodadas.append((p, q, w)) for S_ in L.sendas(I, a) for p, q in zip(S_, S_[1:]) if not firme(p, q)]
    if F.get("vial"):
        from .aerodromo import _banda
        for v in F["viales"]: O.manchas += _banda(v["Q"], v["w"] + 1.2, "grava")
        for q in F["hileras"]: p = q["fr"]; O.manchas.append(([p + [-1.3, -2.5], p + [1.3, -2.5], p + [1.3, 3.], p + [-1.3, 3.]], "hormigón"))
    if F.get("plaza"):
        c, w, d, s = F["plaza"]; O.manchas.append(([c + [-w / 2, -d / 2], c + [w / 2, -d / 2], c + [w / 2, d / 2], c + [-w / 2, d / 2]], "hormigón")); k = int(r.integers(1, 4)); [O.pon(O.nombre("bandera"), *(c + [(i - (k - 1) / 2) * 2.6, d / 2 - 1.6]), 0., centro=True, modo="recto", tag="mástil") for i in range(k)]
        O.pon("TribuneMilitary_E_01" if F["bando"] == "URSS" else None, *(c + [s * (w / 2 - 4.), -d / 2 + 3.6]), 0., centro=True, modo="recto"); [O.pon(O.nombre("banco"), *(c + [x, -d / 2 - .8]), 0., centro=True) for x in np.arange(-w / 2 + 2, w / 2 - 1.5, 3.4) if r.random() < .75]
    if F.get("tipo_aero") != "pista": bordillos(F)


def bordillos(F):
    """Las calles de una base permanente llevan bordillo: seguido por los dos lados, cortado donde entra un vehículo o sale otra calle, y con la esquina matada."""
    from .aerodromo import en_firme
    O = F["obra"]; M = "ConcreteKerb_01_USSR_%dm" if F["bando"] == "URSS" else "ConcreteKerb_01_%dm_v2"; V = [v for v in F.get("viales", ()) if v["kind"] == "asfalto"]
    if not V or not mio(M % 2): return
    G = [(np.asarray(p, float), np.asarray(q, float)) for p, q, w in O.rodadas if w > 3.] or [(np.full(2, 1e4), np.full(2, 1e4 + 1))]; A = np.array([p for p, _ in G]); D = np.array([q - p for p, q in G]); l2 = np.maximum((D ** 2).sum(1), 1e-6); cabos = []; luces = [i for i, q in enumerate(O.Q) if q[5]["tag"] == "farola"]          # el brazo de la farola vuela sobre el bordillo

    def rodado(p): return np.linalg.norm(p - A - np.clip(((p - A) * D).sum(1) / l2, 0, 1)[:, None] * D, axis=1).min() < 2.8

    def pon(c, a, u, dy=0.):
        i = O.pon(M % c, *a, bear(np.array([-u[1], u[0]])), modo="muro", dy=.02 + dy, k=LOSA, tag="bordillo", salvo=luces)
        if i is not None: luces.append(i)

    for i, v in enumerate(V):
        otros = {"pav": F.get("pav", ()), "viales": [x for x in F["viales"] if x is not v]}; Q = resample(np.asarray(v["Q"], float), .5); T = np.gradient(Q, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1), 1e-6)[:, None]; N = np.c_[-T[:, 1], T[:, 0]]
        for s in (-1, 1):
            E = Q + N * s * (v["w"] / 2 - .15); lab, m = nd.label([p[1] > 3. and not rodado(p) and not en_firme(otros, p, 1.42) for p in E])
            for k in range(1, m + 1):
                P = E[lab == k]; j = 0
                if len(P) < 5: continue
                while j < len(P) - 4:                          # la pieza más larga que la curva consiente
                    for c in (8, 4, 2):
                        e = j + 2 * c
                        if e >= len(P): continue
                        u = uno(P[e] - P[j]); d = P[j:e + 1] - P[j]
                        if c == 2 or np.abs(d[:, 0] * u[1] - d[:, 1] * u[0]).max() < .07: pon(c, P[j], u); break
                    j = e
                if j < len(P) - 2: u = uno(P[-1] - P[-5]); pon(2, P[-1] - u * 2., u, -.004)          # el resto lo cubre una pieza montada sobre la anterior
                cabos += [(i, P[0], uno(P[0] - P[1])), (i, P[-1], uno(P[-1] - P[-2]))]
    for i, (x, a, u) in enumerate(cabos):                      # la esquina entre dos calles se mata a bisel
        for y, b, w in cabos[i + 1:]:
            z = u[0] * w[1] - u[1] * w[0]
            if x != y and 1.2 < np.linalg.norm(a - b) < 3. and abs(z) > .5: t = ((b - a)[0] * w[1] - (b - a)[1] * w[0]) / z; e = uno(b - a); pon(2, (a + b) / 2 - e, e, -.006); O.manchas.append(([a, a + u * t, b], "asfalto"))


def rastro(r, F, L):
    """Lo que deja el tiempo al pie de los muros: tierra que se escurre del hesco, sacos caídos y hierba donde nadie pisa."""
    O, P = F["obra"], F["P"]; n = len(P); t = MURO[F["estilo"]]["t"]; saco = F["estilo"] == "sacos"; O.matas = []
    for i in range(n):
        if i in F.get("abiertos", ()): continue
        a, b = P[i], P[(i + 1) % n]; l = np.linalg.norm(b - a); v = (b - a) / l; m = np.array([-v[1], v[0]]); O.matas.append((a, b, -m, t, .9 if i else .5))
        for k in range(int(r.poisson(l / 26))):
            s = r.uniform(3, l - 3); lado = 1 if r.random() < .4 else -1; q = a + v * s + m * lado * (t + (.35 if saco else 1.5))
            if i == 0 and abs(q[0]) < 9 or lado > 0 and not L.libre[L.ij(q)][0]: continue
            if saco or r.random() < .35: [O.pon(O.nombre("saco suelto"), *(q + v * r.normal(0, .8) + m * lado * abs(r.normal(0, .2))), r.uniform(0, 360), centro=True) for _ in range(int(r.integers(2, 5)))]
            else: O.pon(O.nombre("tierra"), *q, r.uniform(0, 360), centro=True, salvo=())
    for a, b, e in F["interiores"]: v = uno(b - a); m = np.array([-v[1], v[0]]); [O.matas.append((a, b, s * m, MURO[e]["t"], .35)) for s in (-1, 1)]
