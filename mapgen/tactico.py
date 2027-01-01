"""El mapa táctico del juego, el de la tecla M: el mismo para jugadores y para Game Master.

Tres cosas, y ninguna necesita el Workbench:
  · la geometría (.topo): vías, edificios, cercas, arbolado, agua, tendidos y cimas, con seis niveles de detalle;
  · el fondo (.edds) en alta resolución, con cada nivel de reducción dibujado a propósito para su escala;
  · los nombres de pueblos, montes, ríos y lagos, y hasta qué escala se ve cada cosa.

El juego cambia de capa de zoom a 0,5, 2, 4, 8 y 16 metros por píxel. Lo que encoge hasta perderse se ensancha poco a poco
de capa en capa, nada importante se apaga al alejarse y las curvas de nivel de una capa son también de la anterior: por eso no parpadea."""
import re
import struct

import cv2
import numpy as np
from numba import njit, prange
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from .core import CELL, bil, near, rng
from .solid import foot, quad, rot

CAPAS = 6; TOPE = (.5, 2., 4., 8., 16., 32.)          # metros por píxel en los que acaba cada capa
PISTA, PRINCIPAL, SECUNDARIA, CAMINO, SENDA = 0, 1, 2, 3, 5
ANCHO = {PISTA: (0, 0, 0, 0, 20, 28), PRINCIPAL: (8, 8, 9, 13, 20, 30), SECUNDARIA: (0, 5.5, 7, 10, 15, 23), CAMINO: (0, 4, 5, 7, 11, 17), SENDA: (0, 2, 3, 4.5, 7, 11)}          # ancho mínimo en el mapa (m), por capa
AFINA = (.15, .5, 1., 2., 4., 8.)          # cuánto se aparta el trazo simplificado del verdadero (m), por capa


# ---------------------------------------------------------------- geometría
def cinta(p, w):
    """Los cuadriláteros de una línea con ancho: izquierda, derecha y las dos siguientes. Los vecinos comparten lado: no hay rendijas."""
    p = np.asarray(p, float); d = np.diff(p, axis=0); d /= np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]; n = np.c_[-d[:, 1], d[:, 0]]; m = np.vstack([n[:1], n[:-1] + n[1:], n[-1:]]); l = np.linalg.norm(m, axis=1); m = np.where((l > .2)[:, None], m / np.maximum(l, 1e-9)[:, None], np.vstack([n[:1], n]))
    k = np.r_[1., np.clip(1 / np.maximum((m[1:-1] * n[1:]).sum(1), .1), 1., 1.6), 1.]; w = np.broadcast_to(np.asarray(w, float) / 2, len(p)); o = m * (k * w)[:, None]; a, b = p + o, p - o; return np.stack([a[:-1], b[:-1], b[1:], a[1:]], 1)


def afina(p, e):
    """El trazo con los puntos justos: ninguno se aparta más de `e` metros."""
    p = np.asarray(p, float); p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > .05]]
    if len(p) < 3: return p
    o = p.mean(0); q = cv2.approxPolyDP((p - o).astype(np.float32).reshape(-1, 1, 2), e, False)[:, 0].astype(float) + o; return q if len(q) > 1 else p[[0, -1]]


def clase(L):
    if L.kind == "asfalto": return PRINCIPAL if L.main else SECUNDARIA
    return {"calle": SECUNDARIA, "sendero": SENDA}.get(L.kind, CAMINO)


def vias(W):
    """[(clase, eje, ancho)] de menor a mayor: el juego las pinta por orden, y la carretera va encima del camino."""
    from .export import ancho
    R = [(clase(L), np.asarray(L.p, float), float(ancho(L))) for L in W.roads if len(L.p) > 1]
    for n, q, w in getattr(W, "pavimento", []):
        if w and w >= 6 and not re.search("Marking|Line|Paint", n): R.append((PISTA, np.asarray(q, float), float(w)))
    for P in W.pois:          # la pista de tierra no lleva pavimento, pero desde el aire es una pista igual
        F = P.get("F")
        if F and F.get("tipo_aero"): R += [(PISTA, F["g"] + np.asarray(q, float) @ rot(F["a"]).T, float(w)) for n, q, w in F["pav"] if n == "tierra" and w >= 6]
    return sorted(R, key=lambda r: -r[0])


def tendidos(W):
    """[(clase, eje)]: 0, alta tensión; 1, media; 2, los postes de pueblo. Los vanos seguidos se cosen en una sola línea."""
    V = [({"alta": 0, "media": 1}.get(v[3], 2), np.asarray(v[0], float), np.asarray(v[1], float)) for v in getattr(W, "hilos", [])] + [(2, np.asarray(a[0], float), np.asarray(b[0], float)) for a, b in getattr(W, "cables", [])]; O = []
    for t, a, b in V:
        if O and O[-1][0] == t and np.linalg.norm(O[-1][1][-1] - a) < .5: O[-1][1].append(b)
        else: O.append((t, [a, b]))
    return [(t, np.array(p)) for t, p in O]


def triangula(P):
    """Triángulos de un contorno simple, cortando orejas."""
    P = np.asarray(P, float); x, y = P.T; P = P if (x * np.roll(y, -1) - y * np.roll(x, -1)).sum() > 0 else P[::-1]; I = list(range(len(P))); O = []; cr = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    while len(I) > 3:
        for k in range(len(I)):
            i, j, l = I[k - 1], I[k], I[(k + 1) % len(I)]; a, b, c = P[i], P[j], P[l]
            if cr(a, b, c) <= 1e-9: continue
            R = P[[q for q in I if q not in (i, j, l)]]; d = [(v[0] - u[0]) * (R[:, 1] - u[1]) - (v[1] - u[1]) * (R[:, 0] - u[0]) for u, v in ((a, b), (b, c), (c, a))]
            if (np.minimum(np.minimum(*d[:2]), d[2]) > -1e-9).any(): continue
            O.append((i, j, l)); I.pop(k); break
        else: I.pop(int(np.argmin([abs(cr(P[I[k - 1]], P[I[k]], P[I[(k + 1) % len(I)]])) for k in range(len(I))])))          # contorno degenerado: se suelta el punto que menos cuenta
    return P[np.array(O + [tuple(I)])]


def rios(W):
    """[(eje, ancho en cada punto)] por donde el río lleva agua a la vista: ni bajo el mar ni dentro de un lago."""
    if W.geo.get("seco"): return []
    lago = np.zeros((W.n, W.n), bool); mar = .03 if W.H.min() < -.3 else -9.; O = []
    for q in W.lakes: z, x = np.nonzero(q["m"]); lago[z + q["o"][1], x + q["o"][0]] = True
    lago = nd.binary_erosion(lago, iterations=2)
    for L in W.rivers:
        ok = (L.p >= 0).all(1) & (L.p <= W.cfg.size).all(1) & ~near(lago, np.clip(L.p, 0, W.cfg.size)) & (L.y > max(-.2, mar)); lab, nt = nd.label(ok)
        for t in range(1, nt + 1):
            i = np.nonzero(lab == t)[0]
            if len(i) > 3: O.append((L.p[i], 2 * np.asarray(getattr(L, "lam", L.w), float)[i]))
    return O


def lagos(W):
    """Contornos simples de cada lámina de agua quieta, con su área."""
    from .export import simples
    O = []
    for q in W.lakes:
        m = np.pad(q["m"], 3).astype(np.uint8)
        for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            if len(c) < 8 or cv2.contourArea(c) < 12: continue
            O += [(p, float(cv2.contourArea(p.astype(np.float32)))) for p in simples((c[:, 0].astype(float) - 3 + np.array(q["o"])) * CELL, 48.)]
    return O


CERCAS = ("Cercados", "Contención", "Murallas"); DE_OBRA = re.compile("Wall|Fence|Hedge|Tapia|Rampart", re.I)


def cercas(W):
    """Muros y vallas de más de dos metros: la planta de cada tramo."""
    O = [quad(foot(q[0], q[1], q[2], q[3], q[4])) for k, Q in W.items.items() if k in CERCAS or k in ("Militar", "Industria", "Puerto") for q in Q if DE_OBRA.search(q[0])]
    if not O: return np.zeros((0, 4, 2))
    O = np.array(O); return O[np.maximum(np.linalg.norm(O[:, 1] - O[:, 0], axis=1), np.linalg.norm(O[:, 2] - O[:, 1], axis=1)) > 2.]


def cimas(W, radio=260., salto=16.):
    """[(cota, x, z)] de los altos que lo son de verdad: lo más alto en un buen trecho y bien por encima de lo que los rodea."""
    k = 4; H = nd.gaussian_filter(W.H, 2.)[::k, ::k]; c = CELL * k; r = int(radio / c); y, x = np.mgrid[-r:r + 1, -r:r + 1]; m = (nd.maximum_filter(H, footprint=x * x + y * y <= r * r) == H) & (H - nd.uniform_filter(H, 2 * r + 1) > salto) & (H > 5); m[:6] = m[-6:] = False; m[:, :6] = m[:, -6:] = False
    O = []
    for z, x in sorted(zip(*np.nonzero(m)), key=lambda t: -H[t]):
        a, b = max(z * k - 20, 0), max(x * k - 20, 0); V = W.H[a:z * k + 21, b:x * k + 21]; i, j = np.unravel_index(V.argmax(), V.shape); p = np.array([(b + j) * CELL, (a + i) * CELL], float)
        if all(np.hypot(*(p - q[1:])) > radio for q in O): O.append((float(V.max()), *p))
    return O


def topo(W):
    """El fichero .topo. El eje norte va del revés: el juego mide desde el borde de arriba, salvo en los rumbos de los edificios."""
    S = float(W.cfg.size); f = lambda P: np.asarray(P, float) * (1, -1) + (0, S); xz = lambda P: np.asarray(P, "<f4").tobytes(); u = lambda *v: struct.pack(f"<{len(v)}I", *v)
    R = vias(W); o = [u(*(sum(r[0] == t for r in R) for t in range(8)), CAPAS)]
    for l in range(CAPAS):
        o.append(u(len(R)))
        for t, p, w in R: q = f(cinta(afina(p, AFINA[l]), max(w, ANCHO[t][l])).reshape(-1, 2)); o.append(struct.pack("<BI", t, len(q)) + xz(q) + u(0))
    C = {"ROAD": (2, b"".join(o))}; o = [u(CAPAS)]; V = tendidos(W)
    for l in range(CAPAS):
        o.append(u(len(V)))
        for t, p in V: q = afina(p, AFINA[l]); o.append(u(t, len(q)) + xz(f(q)))
    C["PWLN"] = (1, b"".join(o)); Q = [quad(b["f"]) for b in W.buildings]; muros = cercas(W); vuelta = lambda P: b"".join(u(4) + xz(f(q[::-1])) for q in P)
    ic = b"".join(u(0) + struct.pack("<4f", *q.mean(0), *(lambda d: d / max(np.linalg.norm(d), 1e-9))(q[3] - q[2])) for q in Q)          # el icono de cada casa: su sitio y su rumbo
    C["BULD"] = (1, u(5, len(Q)) + vuelta(Q) + u(len(Q)) + ic + u(0, 0, 0, 0, len(muros)) + vuelta(muros) + u(0, 0, 0)); T = f([(q[1], q[2]) for q in W.items.get("Árboles", [])]) if W.items.get("Árboles") else np.zeros((0, 2)); C["AREA"] = (1, u(6, *(0,) * 6, 6, *(0,) * 6, len(T)) + xz(T))
    o = [u(CAPAS)]; ri, la = rios(W), lagos(W); anchor = (0, 2.5, 4, 6.5, 10, 16)
    for l in range(CAPAS):
        A = []
        for p, w in ri:
            i = np.unique(np.r_[0, [int(np.argmin(np.hypot(*(p - q).T))) for q in afina(p, AFINA[l])], len(p) - 1]); q = cinta(p[i], np.maximum(w[i], anchor[l])); A.append((0 if w.mean() > 22 else 2, f(q[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 2))))
        for p, a in la:
            q = cv2.approxPolyDP(p.astype(np.float32).reshape(-1, 1, 2), max(1., AFINA[l]), True)[:, 0]
            if len(q) > 2: A.append((1 if a > 1e4 else 3, f(triangula(q)[:, ::-1].reshape(-1, 2))))
        o.append(u(len(A))); o += [u(t) + b"\0" + u(len(q)) + xz(q) + u(len(q)) + np.arange(len(q), dtype="<u4").tobytes() for t, q in A]
    C["WATR"] = (1, b"".join(o)); K = cimas(W); C["HILL"] = (0, u(len(K)) + b"".join(struct.pack("<I5f", 0, h, x, S - z, 0, 0) for h, x, z in K))
    W.log["mapa táctico"] = {"vías": len(R), "edificios": len(Q), "cercas": len(muros), "árboles": len(T), "ríos": len(ri), "lagos": len(la), "tendidos": len(V), "cimas": len(K)}; return envuelve(C)


def envuelve(C):
    """Los bloques con su cabecera: nombre, versión, tamaño y dónde empieza el siguiente. Delante, cuánto ocupan todos y dónde acaban."""
    b = b""; o = 20
    for k, (v, d) in C.items(): b += k.encode() + struct.pack("<4I", v, len(d), o + 20 + len(d), 0) + d; o += 20 + len(d)
    return b"TOPO" + struct.pack("<4I", 1, len(b), o, 0) + b + b"_EOF"


# ---------------------------------------------------------------- fondo
def lado(m):
    """Píxeles del fondo: entre medio metro y metro y cuarto por píxel."""
    return 4096 if m <= 5120 else 8192


SUELO = (("Rock|Cliff|Debris|Pebble|Gravel", (196, 190, 182)), ("Sand|Beach|SeaBed", (236, 224, 188)), ("Snow", (246, 248, 252)), ("Concrete|Asphalt|Tarmac|Cobble|Tile", (206, 204, 202))); CAMPO = np.array([(230, 222, 186), (222, 216, 176), (214, 216, 178), (232, 214, 180), (218, 222, 190)], np.float32)
TINTA = {PISTA: ((188, 188, 190), 3.), PRINCIPAL: ((246, 214, 96), 2.6), SECUNDARIA: ((250, 238, 172), 1.9), CAMINO: ((176, 142, 104), 1.2), SENDA: ((128, 112, 96), .7)}          # color y píxeles que ocupa como poco


def relieve(W, n):
    """El terreno visto desde el aire en tonos claros: suelos, cultivos, bosque, caseríos y agua, con el relieve sombreado. Sin una sola línea encima."""
    S = W.cfg.size; px = S / n; I = np.empty((n, n, 3), np.uint8); H = W.H; s = lambda A, y, h, o=cv2.INTER_LINEAR: cv2.warpAffine(np.asarray(A, np.float32), np.float32([[px / CELL, 0, .5 * px / CELL], [0, -px / CELL, (S - (y + .5) * px) / CELL]]), (n, h), flags=o | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    dura = lambda a, k: np.clip((a - .5) * k / px + .5, 0, 1)[..., None]; HS = nd.gaussian_filter(H, .7); gz, gx = np.gradient(HS, CELL); gz *= 1.5; gx *= 1.5; L = (.62 * gx - .62 * gz + .78) / np.sqrt(1 + gx ** 2 + gz ** 2) / .78; Hm = nd.gaussian_filter(H, 60); c = np.clip((H - Hm) / 60, -.06, .06); L = .965 + .25 * np.tanh(1.25 * (L - 1 + c))          # sin negros ni blancos: encima tiene que leerse un nombre
    alto = np.clip(H / max(float(H.max()), 60.), 0, 1)
    base = np.empty((*H.shape, 3), np.float32); base[:] = (226, 226, 212); base += alto[..., None] * np.array([14, 8, 8], np.float32)
    for rx, t in SUELO:
        w = sum((np.asarray(A, np.float32) for k, A in W.surf.items() if re.search(rx, k)), np.zeros(H.shape, np.float32)) / 255; w = np.clip(w, 0, 1)[..., None] * .8; base = base * (1 - w) + np.array(t, np.float32) * w
    F = np.asarray(W.fields); m = F > 0; base[m] = base[m] * .25 + CAMPO[F[m] % 5] * .75
    urbe = np.zeros(H.shape, np.float32)
    for b in W.buildings:
        if b["type"] != "anexo": cv2.circle(urbe, (int(b["x"] / CELL), int(b["z"] / CELL)), 11, 1., -1)
    urbe = cv2.GaussianBlur(urbe, (0, 0), 5)[..., None] * .55; base = base * (1 - urbe) + np.array((226, 200, 184), np.float32) * urbe
    T = np.zeros(H.shape, np.float32); q = np.array([(q[1], q[2]) for q in W.items.get("Árboles", [])]).reshape(-1, 2); i = np.clip((q / CELL).astype(int), 0, H.shape[0] - 1); np.add.at(T, (i[:, 1], i[:, 0]), 1.); T = np.clip(cv2.GaussianBlur(T, (0, 0), 2.6) * 14, 0, 1); T = np.maximum(T, cv2.GaussianBlur(np.asarray(W.forest, np.float32), (0, 0), 1.2) * np.clip(T * 3, 0, 1)); rio = np.asarray(getattr(W, "agua_d", W.river_d), np.float32); charco = np.zeros(H.shape, np.float32)
    for q in W.lakes: z, x = np.nonzero(q["m"]); charco[z + q["o"][1], x + q["o"][0]] = 1.
    mar = nd.gaussian_filter(np.asarray(H, np.float32), .6) if H.min() < -.3 else None; fondo = np.clip(-nd.gaussian_filter(np.asarray(H, np.float32), 3.) / 24, 0, 1)
    for y in range(0, n, 1024):
        h = min(1024, n - y); A = cv2.merge([s(base[..., k], y, h) for k in range(3)]); w = dura(s(T, y, h), 5.); A = A * (1 - .85 * w) + np.array([168, 196, 146], np.float32) * .85 * w; A *= s(L, y, h, cv2.INTER_CUBIC)[..., None]
        w = dura(s(charco, y, h), 4.); A = A * (1 - w) + np.array([150, 204, 226], np.float32) * w
        if mar is not None: d = s(fondo, y, h)[..., None]; w = np.clip(.5 - s(mar, y, h) / (.35 * px + .1), 0, 1)[..., None]; A = A * (1 - w) + (np.array([186, 230, 240], np.float32) * (1 - d) + np.array([128, 194, 216], np.float32) * d) * w
        I[y:y + h] = np.clip(A, 0, 255)
    return I


def lineas(I, W, D):
    """Agua corriente, vías, ferrocarril y edificios sobre un nivel del fondo, cada cosa con los píxeles que necesita para verse a esa escala."""
    n = I.shape[0]; doble = n <= 2048; J = np.repeat(np.repeat(I, 2, 0), 2, 1) if doble else I.copy(); N = J.shape[0]; k = N / W.cfg.size; g = 2 if doble else 1; P = lambda p: np.rint((np.asarray(p, float) * (k, -k) + (0, N)) * 16 - 8).astype(np.int32); lw = lambda w, m: max(1, int(round(max(w * k, m * g)))); hilo = lambda p, c, t: cv2.polylines(J, [P(p)], False, c, t, cv2.LINE_AA, 4)
    for p, w in D["ríos"]:
        for i in range(0, len(p) - 1, 12): hilo(p[i:i + 13], (134, 192, 218), lw(float(w[i:i + 13].mean()), 1.3))
    for t, p, w in D["vías"]:
        c, m = TINTA[t]; a = lw(w, m)
        if t < SENDA and a >= 2 * g and t != CAMINO or a >= 5 * g: hilo(p, (118, 112, 104), a + 2 * g)
    for t, p, w in D["vías"]:
        c, m = TINTA[t]; a = lw(w, m)
        if m * g >= 1 or w * k >= 1: hilo(p, c, a)
    if D["tren"] is not None: hilo(D["tren"], (84, 82, 88), lw(3., 1.4))
    for q in D["casas"]:
        c = q.mean(0); e = q - c; s = np.array([np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[1])]) * k; u = np.maximum(1., 1.9 * g / np.maximum(s, 1e-6)); a, b = (q[1] - q[0]) / 2 * u[0], (q[2] - q[1]) / 2 * u[1]; cv2.fillConvexPoly(J, P([c - a - b, c + a - b, c + a + b, c - a + b]), (92, 86, 84), cv2.LINE_AA, 4)
    return cv2.resize(J, (n, n), interpolation=cv2.INTER_AREA) if doble else J


def niveles(W):
    """La cadena de reducción, de mayor a menor. Cada nivel se dibuja para su escala en vez de encoger el anterior: alejarse no borra caminos ni caseríos."""
    n = lado(W.cfg.size); D = {"ríos": rios(W), "vías": vias(W), "casas": [quad(b["f"]) for b in W.buildings if b["type"] != "anexo" or b["f"][4] * b["f"][5] > 9], "tren": np.asarray(W.via["J"], float) if getattr(W, "via", None) else None}; B = relieve(W, n); O = []
    while n >= 1:
        O.append(lineas(B, W, D) if n >= 128 else cv2.resize(O[-1], (n, n), interpolation=cv2.INTER_AREA)); n //= 2
        if n: B = cv2.resize(B, (n, n), interpolation=cv2.INTER_AREA)
    return O


_W4 = np.array([0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64], np.float64)


@njit(cache=True, parallel=True)
def _bc7(I, W4):
    """Modo 6 de BC7, bloque a bloque: dos extremos de siete bits y un bit común, dieciséis pasos entre ellos."""
    n = I.shape[0] // 4; O = np.empty((n * n, 2), np.uint64)
    for by in prange(n):
        B = np.empty((16, 3)); ix = np.empty(16, np.int64)
        for bx in range(n):
            m = np.zeros(3)
            for i in range(16):
                for c in range(3): B[i, c] = I[by * 4 + i // 4, bx * 4 + i % 4, c]; m[c] += B[i, c] / 16
            C = np.zeros((3, 3))
            for i in range(16):
                for a in range(3):
                    for b in range(3): C[a, b] += (B[i, a] - m[a]) * (B[i, b] - m[b])
            v = np.ones(3) / 3 ** .5
            for _ in range(6):
                w = np.zeros(3)
                for a in range(3):
                    for b in range(3): w[a] += C[a, b] * v[b]
                s = (w[0] ** 2 + w[1] ** 2 + w[2] ** 2) ** .5
                if s < 1e-9: break
                v = w / s
            lo = 1e9; hi = -1e9
            for i in range(16):
                t = (B[i, 0] - m[0]) * v[0] + (B[i, 1] - m[1]) * v[1] + (B[i, 2] - m[2]) * v[2]; lo = min(lo, t); hi = max(hi, t)
            e = np.empty((2, 4), np.int64); e[:, 3] = 127
            for c in range(3): e[0, c] = min(127, max(0, int(np.rint((min(255., max(0., m[c] + v[c] * lo)) - 1) / 2)))); e[1, c] = min(127, max(0, int(np.rint((min(255., max(0., m[c] + v[c] * hi)) - 1) / 2))))
            d = np.empty(3); q = 0.
            for c in range(3): d[c] = 2. * (e[1, c] - e[0, c]); q += d[c] * d[c]
            for i in range(16):
                t = 0.
                if q > 0:
                    for c in range(3): t += (B[i, c] - (2. * e[0, c] + 1)) * d[c]
                    t = t / q * 64
                b = 0; z = 1e9
                for j in range(16):
                    if abs(t - W4[j]) < z: z = abs(t - W4[j]); b = j
                ix[i] = b
            if ix[0] >= 8:
                for i in range(16): ix[i] = 15 - ix[i]
                for c in range(4): t_ = e[0, c]; e[0, c] = e[1, c]; e[1, c] = t_
            a = np.uint64(1 << 6); sh = 7
            for c in range(4):
                for j in range(2): a |= np.uint64(e[j, c]) << np.uint64(sh); sh += 7
            a |= np.uint64(1) << np.uint64(63); b_ = np.uint64(1) | (np.uint64(ix[0]) << np.uint64(1))
            for i in range(1, 16): b_ |= np.uint64(ix[i]) << np.uint64(4 * i)
            O[by * n + bx, 0] = a; O[by * n + bx, 1] = b_
    return O


def edds(N):
    """Textura BC7 en el contenedor del juego, con la cadena entera de niveles."""
    n = N[0].shape[0]; M = []
    for I in N:
        if (f := 4 - I.shape[0]) > 0: I = np.pad(I, ((0, f), (0, f), (0, 0)), "edge")          # de un bloque a medias solo cuenta su esquina
        M.append(_bc7(np.ascontiguousarray(I), _W4).astype("<u8").tobytes())
    M = M[::-1]; h = b"DDS " + struct.pack("<7I", 124, 0x000A1007, n, n, n * n, 0, len(M)) + b"\0\0\0\0ENF1" + b"\0" * 36 + struct.pack("<2I4s5I", 32, 4, b"DX10", 0, 0, 0, 0, 0) + struct.pack("<5I", 0x00401008, 0, 0, 0, 0) + struct.pack("<5I", 99, 3, 0, 1, 0)
    return h + b"".join(b"COPY" + struct.pack("<I", len(m)) for m in M) + b"".join(M)


# ---------------------------------------------------------------- nombres
HABLA = {  # cómo suenan los nombres de cada tierra: cabezas, finales, nombres enteros y cómo se llama a un monte, un río, un lago y un bosque
    "francés": (("Beau", "Mont", "Clair", "Haute", "Belle", "Roche", "Cour", "Mire", "Aube", "Champ", "Grand", "Neuf", "Font", "Long", "Vau"), ("mont", "court", "ville", "bois", "lieu", "val", "champ", "fort", "rive", "vigne", "bourg", "fontaine", "merle", "loup", "pré"), ("Saint-Aubin", "Saint-Loup", "Sainte-Colombe", "Les Aulnes", "La Chapelle", "Le Vivier", "Les Ormes", "La Ferrière"), "Mont {}", "La {}", "Lac de {}", "Bois de {}"),
    "alemán": (("Alt", "Neu", "Ober", "Nieder", "Eichen", "Buchen", "Stein", "Rosen", "Hirsch", "Birken", "Erlen", "Falken", "Linden", "Wolfs"), ("dorf", "berg", "bach", "feld", "hausen", "heim", "brück", "tal", "kirchen", "rode", "au", "wald"), ("Sankt Georgen", "Sankt Veit", "Mühlen", "Weiler", "Zell"), "{}er Höhe", "{}er Bach", "{}er See", "{}er Forst"),
    "inglés": (("Ash", "Oak", "Elm", "White", "Black", "Thorn", "Whit", "Hart", "Fox", "Mill", "Stone", "Raven", "Win", "Kings"), ("ford", "ton", "bury", "ham", "field", "ley", "wick", "worth", "combe", "mere", "stead", "bridge"), ("Saint Mary", "Saint Neot", "Long Barrow", "Newchurch"), "{} Hill", "{} Brook", "{} Lake", "{} Wood"),
    "bretón": (("Ker", "Plou", "Lan", "Tré", "Pen", "Loc", "Ros", "Gui", "Pol", "Ty"), ("morvan", "gwen", "vern", "drez", "malo", "arvor", "brec", "louan", "goat", "maria", "nevez", "hir"), ("Saint-Gildas", "Saint-Brévin", "Port-Navel", "Le Conquet", "Pointe-Noire"), "Menez {}", "L'Aven de {}", "Étang de {}", "Bois de {}"),
    "alpino": (("Ober", "Unter", "Stein", "Grün", "Silber", "Adler", "Gams", "Hoch", "Schön", "Tann", "Arven", "Eis", "Sonn"), ("alp", "tal", "matt", "stein", "au", "boden", "egg", "wald", "bach", "grat", "ried", "kirch"), ("Sankt Moritzen", "Sankt Anton", "Valdaora", "Campolungo", "Pontalto", "Montebello"), "{}horn", "{}bach", "{}see", "{}wald"),
    "italiano": (("Monte", "Castel", "Torre", "Villa", "Rocca", "Campo", "Ponte", "Fonte", "Pietra", "Poggio", "Serra", "Colle"), ("fiore", "nuovo", "vecchio", "bianco", "chiaro", "lungo", "secco", "verde", "rosso", "alto", "bello", "grande"), ("San Rocco", "Santa Lucia", "San Marzio", "Sant'Elia", "Le Vigne", "Gli Ulivi"), "Monte {}", "Fiume {}", "Lago di {}", "Bosco di {}"),
    "castellano": (("Villa", "Fuente", "Torre", "Casa", "Peña", "Val", "Monte", "Alba", "Oliva", "Castro", "Ribera"), ("nueva", "blanca", "seca", "clara", "honda", "mayor", "vieja", "serena", "rubia", "alta", "hermosa", "larga"), ("San Roque", "Santa Olalla", "El Molinar", "Los Olmos", "Las Eras", "El Encinar"), "Cerro {}", "Río {}", "Laguna de {}", "Monte de {}"),
    "árabe": (("Al ", "Umm ", "Bir ", "Tell ", "Ain ", "Qasr ", "Kafr ", "Deir ", "Beit "), ("Hamra", "Rashid", "Saqr", "Jadid", "Nahr", "Zarqa", "Karim", "Salam", "Wadi", "Asfar", "Basil", "Najm", "Hajar", "Sabkha", "Zaytun"), ("Marj", "Suwayda", "Qarya", "Mazraa", "Rawda"), "Jabal {}", "Wadi {}", "Buhayrat {}", "Ghabat {}"),
    "indochino": (("An ", "Tan ", "Long ", "Phu ", "Binh ", "Nam ", "Ban ", "Thanh ", "Hoa ", "Son "), ("Khe", "Lam", "Giang", "Tho", "Loc", "Dong", "Ha", "My", "Trung", "Hai", "Phuoc", "Quan", "Vinh"), ("Ba Dinh", "Cu Lam", "Da Bac", "Muong Lai"), "Nui {}", "Song {}", "Ho {}", "Rung {}"),
    "bantú": (("Ki", "Ma", "Mba", "Nya", "Lu", "Ka", "Mu", "Bu", "Chi", "Za", "Ndo"), ("londo", "koro", "tanga", "simba", "rongo", "wale", "bera", "gwe", "zeli", "kumi", "panda", "sanga", "timba"), ("Mto Wa Mawe", "Kisima", "Njia Panda", "Mission"), "Mlima {}", "Mto {}", "Ziwa {}", "Msitu wa {}"),
    "nórdico": (("Nord", "Sør", "Stor", "Ytter", "Hvit", "Ulv", "Bjørn", "Grå", "Stein", "Lang", "Is", "Ravn", "Rein", "Elv"), ("vik", "nes", "dal", "voll", "heim", "bu", "sund", "øy", "bakk", "li", "mo", "havn"), ("Kirkenes", "Gammelgård", "Fyrholmen", "Sæter"), "{}fjell", "{}elva", "{}vatn", "{}skog")}
TIERRA = {"templado": ("francés", "alemán", "inglés"), "montana": ("alpino", "francés", "italiano"), "mediterraneo": ("italiano", "castellano"), "costero": ("bretón", "inglés", "nórdico"), "urbano": ("alemán", "francés", "inglés"), "arido": ("árabe",), "tropical": ("indochino",), "sabana": ("bantú",), "artico": ("nórdico",)}


def bautiza(cfg):
    """El que pone nombres en esta comarca: todos en la misma lengua y ninguno repetido."""
    r = rng(cfg, "toponimia"); V = TIERRA.get(cfg.entorno, ("francés",)); A, B, C, *formas = HABLA[V[int(r.integers(len(V)))]]; usado = set(); formas = dict(zip(("monte", "río", "lago", "bosque"), formas))
    def nombre(que=""):
        for _ in range(400):
            a = str(r.choice(A)); b = str(r.choice(B))
            if not que and r.random() < .22: x = str(r.choice(C))
            else: x = a + (b if a.endswith(" ") else b.lower())
            y = formas[que].format(x) if que else x
            if y in usado or x in usado or a.strip().lower()[:4] == b.strip().lower()[:4] or que and "{}" == formas[que][-2:] and a.lower()[:3] == y.lower()[:3]: continue          # ni «Monte Montenuevo» ni dos sitios con el mismo nombre
            usado.update((x, y)); return y
        return y
    return nombre


LUGAR = {"ciudad": ("740FEE2A86051AFA", "Urban/LocationUrbanCity"), "villa": ("7FE30F5687748FDA", "Urban/LocationUrbanTown"), "pueblo": ("97CA105CBFA5884E", "Urban/LocationUrbanVillage"), "aldea": ("A32CF2CDFDC85277", "Urban/LocationUrbanSettlement"), "sitio": ("911C459456637ABA", "Urban/LocationUrbanGeneric"), "aeropuerto": ("7A02AC172076EC55", "Urban/LocationUrbanGeneric_Airport"), "puerto": ("6016446BCAB69116", "Urban/LocationUrbanGeneric_Harbour"), "castillo": ("FCDB8AFEE8AC7D8B", "Urban/LocationUrbanGeneric_Castle"), "cuartel": ("0CD171EEC36CBFFE", "Urban/LocationUrbanGeneric_MilitaryBase"), "aserradero": ("213BE463B7949C47", "Urban/LocationUrbanGeneric_Sawmill"),
    "monte": ("494EFB40103D8B0D", "Natural/LocationNaturalHill"), "bosque": ("94C044AE16EC805B", "Natural/LocationNaturalGeneric"), "río": ("DF251D54E828762C", "Aquatic/LocationAquaticFreshMinor"), "lago": ("3AA30075D24715D0", "Aquatic/LocationAquaticFreshMajor")}
SITIO = {"aeropuerto": "aeropuerto", "puerto": "puerto", "puerto industrial": "puerto", "puerto deportivo": "puerto", "cuartel": "cuartel"}          # obra permanente, de la que sale en cualquier mapa; los puestos de campaña no: eso le toca averiguarlo a quien juega


def nombres(W):
    """[(clase, nombre o None si lo trae ya traducido el juego, x, z)], sin que un rótulo pise a otro más importante."""
    from .militar import inventario
    pon = bautiza(W.cfg); O = []; S = W.cfg.size; hay = lambda x, z, d: any(np.hypot(x - q[2], z - q[3]) < d for q in O)
    for n in sorted(W.nuclei, key=lambda n: (-int(n["size"]), float(n["p"][0]))):
        p = np.asarray(n.get("hub", n["p"]), float); c = sum(b["type"] != "anexo" and np.hypot(b["x"] - p[0], b["z"] - p[1]) < max(float(n["r"]), 90.) * 1.15 for b in W.buildings)
        if c >= 3 and not hay(*p, 140): O.append(("ciudad" if c >= 110 else "villa" if c >= 45 else "pueblo" if c >= 14 else "aldea", pon(), *p))
    pueblos = len(O)
    for q in inventario(W):
        if q["tipo"] in SITIO and not hay(q["x"], q["z"], 150): O.append((SITIO[q["tipo"]], None, float(q["x"]), float(q["z"])))
    for q in W.pois:
        if q["kind"] == "aserradero" and not hay(*q["p"], 220): O.append(("aserradero", None, *map(float, q["p"])))
        if q["kind"] == "castillo" and not hay(*q["p"], 60): O.append(("castillo", None, *map(float, q["p"])))
    for p, a in sorted(lagos(W), key=lambda t: -t[1])[:1 + S // 2048]:
        c = p.mean(0)
        if a > 8000 and not hay(*c, 160): O.append(("lago", pon("lago"), *c))
    n = 0
    for h, x, z in cimas(W):
        if n < 2 + S // 1024 and h > 25 and not hay(x, z, 330): O.append(("monte", pon("monte"), x, z)); n += 1
    n = 0
    for p, w in sorted(rios(W), key=lambda t: -len(t[0])):
        if n < 1 + S // 2048 and len(p) * 5 > 450:
            for i in (len(p) // 2, len(p) // 3, 2 * len(p) // 3):
                if not hay(*p[i], 170): O.append(("río", pon("río"), *map(float, p[i]))); n += 1; break
    k = 8; m = cv2.resize(np.asarray(W.forest, np.uint8), None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA) > 0; D = cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1] * CELL * k; n = 0
    while n < 1 + S // 2048 and D.max() > 90:
        z, x = np.unravel_index(D.argmax(), D.shape); p = np.array([x, z]) * CELL * k; y, x_ = np.mgrid[:D.shape[0], :D.shape[1]]; r = D[z, x]; D[np.hypot(x_ - x, y - z) * CELL * k < 700] = 0
        if not hay(*p, 260): O.append(("bosque", pon("bosque"), *map(float, p))); n += 1
    W.log["mapa táctico"] = {**W.log.get("mapa táctico", {}), "pueblos con nombre": pueblos, "rótulos": len(O)}; return O


# ---------------------------------------------------------------- lo que se ve a cada escala
VE = {  # hasta qué capa se ve cada cosa que sirve para orientarse (el juego apaga casi todo en la 2 o la 3)
    "554CC897A050F6DD": ("NAME_CITY", 6), "554CC897A0840EF9": ("NAME_TOWN", 6), "5496B6A91DC744F2": ("NAME_VILLAGE", 6), "554CC897A0D437C5": ("NAME_SETTLEMENT", 5), "554CC897A71A259E": ("NAME_GENERIC", 5), "554CC897A7750F6B": ("NAME_HILL", 5), "554CC897A7AF7BCB": ("NAME_LOCAL", 4), "554CC897A7FA0A6B": ("NAME_WATER_MINOR", 5), "554CC897A7D07211": ("NAME_WATER_MAJOR", 6), "5538E905A15AB42D": ("AIRPORT", 6),
    "54EEEA67FFFF2618": ("CHURCH", 5), "552A8D0C012CF391": ("CHAPEL", 4), "550E8E9EE322AEBA": ("LIGHTHOUSE", 6), "5538E903D3EA0305": ("FORTRESS", 5), "5538E90654B7176C": ("RUIN", 5), "552A8D0C5F67E773": ("TRANSMITTER", 5), "552A8D0C5F20B643": ("WATERTOWER", 4), "552A8D0C5F1F7D00": ("STACK", 4), "552ACD2B2111E844": ("CRANE", 4), "5538E9059430F0B6": ("TOWER", 4), "552A8D0C03AAEB5C": ("HOSPITAL", 5), "552A8D0C025FC79D": ("FUELSTATION", 4), "552A8D0C5F0BF8D4": ("HILL", 5)}
CURVAS = ((10, 100), (20, 100), (20, 100), (50, 100), (50, 100), (100, 100)); CAPA = ("54D50001FDCE8F33", "54D50001FDAC5B34", "54D50001C2EE1562", "54D50001C3C8B072", "54D50001C383D40C", "54D50001C41FC003")          # equidistancia de las curvas finas y de las gordas, por capa
_CAPAS = lambda s: "\n".join(f'{s}SCR_LayerConfiguration "{{{g}}}" {{\n{s} m_fContourDensity {a}\n{s} m_fMajorContourDensity {b}\n{s}}}' for g, (a, b) in zip(CAPA, CURVAS))
AJUSTES = {  # ficheros del juego de los que se cambian solo estas líneas; el resto lo hereda, y lo que otros mods añadan se suma
    ("3CAC09C3E89190F7", "MapLayersDefault"): "SCR_MapLayersBase {\n m_aLayers {\n" + _CAPAS("  ") + "\n }\n}\n",
    ("1B8AC767E06A0ACD", "MapFullscreen"): 'SCR_MapConfig {\n m_LayersConfig SCR_MapLayersBase "{58C8DDC97E580BED}" {\n  m_aLayers {\n' + _CAPAS("   ") + "\n  }\n }\n}\n",
    ("AF65563F653FED68", "MapPropsDefault"): "SCR_MapPropsBase {\n m_aMapPropConfigs {\n"
        '  SCR_BuildingPropsConfig "{5592D3961E4DC088}" {\n   m_aBuildingTypes {\n    SCR_BuildingTypeProps "{5A16C2F7EE6117D0}" {\n     m_iViewLayerVisibility 5\n    }\n    SCR_BuildingTypeProps "{5A44DC52DDD6A634}" {\n     m_iViewLayerVisibility 5\n    }\n   }\n  }\n'
        '  SCR_ContourPropsConfig "{55948AFEC4F12B7D}" {\n   m_iViewLayerVisibility 5\n  }\n'
        '  SCR_RoadPropsConfig "{5594EDE35F36477C}" {\n   m_aRoadTypes {\n' + "".join(f'    SCR_RoadTypeProps "{{{g}}}" {{\n     m_iVisibility {v}\n     m_iOutlineVisibility {b}\n    }}\n' for g, v, b in (("5634816B13B4EEA4", 6, 6), ("5628D3BEE3B11CDE", 6, 6), ("5628D3BEE22B8751", 5, 3), ("5634816C0B37ED24", 3, 0))) + "   }\n  }\n"
        '  SCR_PowerlinePropsConfig "{5594EDE320E6B024}" {\n   m_aPowerlineTypes {\n    SCR_PowerlineTypeProps "{592AA3CADE2B38B6}" {\n     m_iVisibility 4\n    }\n    SCR_PowerlineTypeProps "{592AA3CADAEAABA0}" {\n     m_iVisibility 2\n    }\n    SCR_PowerlineTypeProps "{592AA3CAD3529A54}" {\n     m_iVisibility 0\n    }\n   }\n  }\n'
        '  SCR_HillPropsConfig "{570701161AE55C5E}" {\n   m_fMajorHillFloorLimit 200\n   m_fSignificantHillFloorLimit 80\n  }\n }\n}\n',
    ("4FFDB559B60FC7BC", "MapDescriptorVisibilityDefault"): "SCR_MapDescriptorVisibilityBase {\n m_aDescriptorViewLayers {\n" + "".join(f'  SCR_DescriptorViewLayer "{{{g}}}" {{\n   m_iViewLayer {v}\n  }}\n' for g, (_, v) in VE.items()) + " }\n}\n"}


# ---------------------------------------------------------------- escritura
def escribe(W, raiz, w, capas, put, ids, meta, say=print):
    """Los ficheros del mapa táctico dentro del addon, y la capa del mundo base que lo pone en marcha: como cuelga del mundo base, lo tienen igual Game Master y cualquier otro modo de juego."""
    S = W.cfg.size; g = f"{w}/Mapa/Mapa.topo"; e = f"{w}/Mapa/Mapa_Fondo.edds"; (raiz / w / "Mapa").mkdir(parents=True, exist_ok=True); (raiz / g).write_bytes(topo(W)); put(raiz / f"{g}.meta", meta(ids.of(g), g, "MapTopoResourceClass")); N = niveles(W); (raiz / e).write_bytes(edds(N))
    put(raiz / f"{e}.meta", meta(ids.of(e), e, "EDDSResourceClass"))          # la textura ya viene hecha: no hay imagen de la que rehacerla
    for (q, n), t in AJUSTES.items(): p = f"Configs/Map/{n}.conf"; put(raiz / p, t); put(raiz / f"{p}.meta", meta(q, p, "CONFResourceClass"))
    o = [f'SCR_MapEntity : "{{731564B66F91B107}}Prefabs/World/Game/MapEntity.et" {{\n coords {S // 2} 0 {S // 2}\n "Map Geometry Data" "{{{ids.of(g)}}}{g}"\n "Satellite background image" "{{{ids.of(e)}}}{e}"\n}}']; R = nombres(W)
    for c, t, x, z in R:
        q, p = LUGAR[c]; h = max(float(bil(W.H, np.array([[x, z]]))[0]), 0.); s = "" if t is None else f' components {{\n  SCR_EditableCommentComponent "{{529AB059519FE609}}" {{\n   m_UIInfo SCR_EditableCommentUIInfo "{{5298E609432D192D}}" {{\n    Name "{t}"\n   }}\n  }}\n  SCR_MapDescriptorComponent "{{527892B6ED748CEB}}" {{\n   DisplayName "{t}"\n  }}\n }}\n'
        o.append(f'GenericEntity : "{{{q}}}Prefabs/World/Locations/Common/{p}.et" {{\n{s} coords {x:.1f} {h:.1f} {z:.1f}\n}}')
    put(capas / "Mapa.layer", "\n".join(o) + "\n"); W.log["mapa táctico"]["fondo_px"] = N[0].shape[0]; W.log["topónimos"] = [{"clase": c, "nombre": t or "", "x": round(x), "z": round(z)} for c, t, x, z in R]
    say(f"mapa táctico: fondo de {N[0].shape[0]} píxeles ({S / N[0].shape[0]:.2f} m por píxel), " + ", ".join(f"{v} {k}" for k, v in W.log["mapa táctico"].items() if k in ("vías", "edificios", "rótulos")))
