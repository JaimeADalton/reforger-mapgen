"""Revisión independiente del mapa terminado: ninguna pieza puede meterse en otra, en una calzada ni en el agua.

No reutiliza los índices del generador: reconstruye cada huella desde la lista final de piezas, compara también en altura
y calcula el área común con el recorte exacto de los dos rectángulos (lado a lado), no con la prueba usada al colocar."""
import re
from collections import Counter

import numpy as np
from numba import njit
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from .core import CELL, bil, resample
from . import aceras, castillo, cruces, electrica, estacion, ladera, lots, relieve, terrain, paquetes, umbral
from .cover import nevado
from .encuentros import roces, montadas, muros_en_calzada, pisadas
from .ferro import en_vilo
from .lots import NATURAL, cimientos, hueco, inside, sosten
from . import jerarquia
from .network import SPEC, vanos, ida_y_vuelta, lazo, rasantes, baches, sueltas
from . import ribera
from .ribera import malla, mojado, repasa_muros
from .site import REAL

from . import export, militar, tapiz
from .solid import apoyado, CERCA, CONTIENE, EDIFICIO, LOSA, NOMBRE, borde, OBJETO, PASO, POSTE, ROCA, SUELO, TRONCO, box, crown, baja, exento, fachada, foot, girth, hunde, kind, pf, quad, verde

ENCIMA = {"Calle"}                                             # tapas y parches van sobre la calzada a propósito


def table(W):
    """Todas las piezas con huella: rectángulo, clase, intervalo de alturas y etiqueta."""
    R, K, Y, N, T, L = [], [], [], [], [], []
    catalogo = {}
    def add(n, x, z, y, s, dy, tag, lay, ro=0., pi=0.):
        if n not in catalogo: catalogo[n] = kind(n), box(n)
        k, b = catalogo[n]
        R.append(ladera.pie(n, x, z, y, s, pi, ro) if tag == "ladera" else foot(n, x, z, y, s * float(np.cos(np.radians(ro))) if k == CERCA else s)); K.append(k); Y.append((dy + max(b[1], -.2 if k != LOSA else b[1]) * s, dy + b[4] * s)); N.append(n); T.append(tag); L.append(lay)
    for b in W.buildings: add(b["pf"], b["x"], b["z"], b["yaw"], 1., baja(W, b) if "cota" in b else 0., "", "Edificios")
    for n, x, z, y, h in W.bridges: add(n, x, z, y, 1., 0., "puente", "Puentes")
    for lay, Q in W.items.items():
        if lay == "Marcas": continue                          # calcas pintadas en el suelo: no ocupan volumen
        for q in Q: add(q[0], q[1], q[2], q[3], q[4], q[5], q[8], lay, q[7], q[6])
    return np.array(R), np.array(K), np.array(Y), np.array(N, object), np.array(T, object), np.array(L, object)


@njit(cache=True)
def recorte(a, b):
    """Vértices del solape de dos rectángulos, en los ejes de «a» (recorte exacto lado a lado)."""
    P = np.zeros((16, 2)); Q = np.zeros((16, 2)); n = 4; dx, dz = b[0] - a[0], b[1] - a[1]; ux, uz = a[2], a[3]
    for k in range(4):
        s = b[4] if k in (1, 2) else -b[4]; t = b[5] if k > 1 else -b[5]; x = dx + b[2] * s - b[3] * t; z = dz + b[3] * s + b[2] * t; P[k, 0] = x * ux + z * uz; P[k, 1] = -x * uz + z * ux
    for e in range(4):
        c = e // 2; g = 1. if e % 2 else -1.; m = a[4 + c]; o = 0
        for k in range(n):
            p, q = P[k], P[(k + 1) % n]; dp, dq = g * p[c] - m, g * q[c] - m
            if dp <= 0: Q[o] = p; o += 1
            if dp * dq < 0: w = dp / (dp - dq); Q[o] = p + (q - p) * w; o += 1
        n = o; P[:n] = Q[:n]
        if n < 3: return P[:0].copy()
    return P[:n].copy()


@njit(cache=True)
def common(a, b):
    """Área y grosor del solape de dos rectángulos girados."""
    P = recorte(a, b); n = len(P); ar = 0.
    if n < 3: return 0., 0.
    for k in range(n): p, q = P[k], P[(k + 1) % n]; ar += (p[0] * q[1] - q[0] * p[1]) / 2
    if abs(ar) < 1e-9: return 0., 0.
    A = np.zeros(n); G = np.zeros(n)
    for k in range(n):                                         # grosor: lado corto del menor rectángulo que contiene el solape; si empatan varios, el más severo
        p, q = P[k], P[(k + 1) % n]; l = np.hypot(q[0] - p[0], q[1] - p[1]); lo, hi, l0, h0 = 0., 0., 0., 0.; A[k] = 1e9
        if l < 1e-6: continue
        for m in range(n): v = P[m]; d = ((v[0] - p[0]) * (q[1] - p[1]) - (v[1] - p[1]) * (q[0] - p[0])) / l; s = ((v[0] - p[0]) * (q[0] - p[0]) + (v[1] - p[1]) * (q[1] - p[1])) / l; lo, hi, l0, h0 = min(lo, d), max(hi, d), min(l0, s), max(h0, s)
        A[k] = (hi - lo) * (h0 - l0); G[k] = min(hi - lo, h0 - l0)
    return abs(ar), G[A <= A.min() * 1.001 + 1e-9].max()


def roadway(W, Q, near_, acera=None):
    """Distancia exacta (no de malla) de los nueve puntos de cada pieza al borde de la calzada dibujada; negativa dentro."""
    m = np.full(Q.shape[1], 9.); i = np.nonzero(near_)[0]; q = Q[:, i].reshape(-1, 2)
    for k in {L.kind for L in W.roads}:
        P = [resample(L.p, .25) for L in W.roads if L.kind == k]; d = cKDTree(np.vstack(P)).query(q, distance_upper_bound=REAL[k] + .5, workers=4)[0].reshape(9, -1).min(0); m[i] = np.minimum(m[i], np.where(acera[i], 9., d - REAL[k]) if k == "sendero" and acera is not None else d - REAL[k])          # una calleja de a pie muere bajo la acera
    return m


def dobladas(W):
    """Orillas obradas que vuelven sobre sí mismas: saldrían dos muros paralelos con agua en medio."""
    n = 0
    for B in getattr(W, "quays", None) or []:
        q = B.q[::3]; d = np.linalg.norm(q[:, None] - q[None], axis=2); k = np.abs(np.subtract.outer(np.arange(len(q)), np.arange(len(q)))); n += bool(((d < 5) & (k > 5)).any())
    return n


def en_el_aire(W, tope=.15):
    """Piezas sueltas cuyo punto más bajo queda por encima del suelo en toda su huella: [(capa, índice, hueco)]."""
    out = []
    for l, I in {"Edificios": [(b["pf"], b["x"], b["z"], b["yaw"], 1., baja(W, b), 0., 0., "") for b in W.buildings], **W.items}.items():
        if l in ("Cultivos", "Labranza", "Marcas", "Plantas", "Arbustos", "Árboles", "Aceras"): continue          # las aceras altas van sobre su muro y tienen su propia revisión
        E = [(i, q, b) for i, q in enumerate(I) if q[8] not in ("sobre", "barca", "puente", "escalera", "ladera") and not apoyado(q[8]) and (b := pf(q[0]).get("bb"))]
        if not E: continue
        h0 = malla(W.H, np.array([q[1:3] for _, q, _ in E], float)); y = h0 + np.array([q[5] + b[1] * q[4] for _, q, b in E]); F = np.array([foot(q[0], *q[1:4], q[4])[:6] for _, q, _ in E]); n = np.c_[-F[:, 3], F[:, 2]]; hs = np.max([malla(W.H, np.clip(F[:, :2] + F[:, 2:4] * (a * F[:, 4:5]) + n * (d * F[:, 5:6]), 0, W.cfg.size - 3)) for a in (-.9, 0, .9) for d in (-.9, 0, .9)], 0)
        out += [(l, E[k][0], float(y[k] - hs[k])) for k in np.nonzero(y - hs > tope)[0]]
    return out


def sin_apoyo(W, tope=.12):
    """Lo que se puso encima de otra pieza y no la tiene debajo: ni mesa, ni caja, ni la pared de la que cuelga: [(capa, índice, altura)]."""
    C = ("Calle", "Detalle", "Parque"); I = [(l, i, q) for l in C for i, q in enumerate(W.items.get(l, []))]; A = [k for k, (_, _, q) in enumerate(I) if q[8] == "sobre" and pf(q[0]).get("bb")]
    if not A: return []
    P = np.array([q[1:3] for _, _, q in I], float); y = bil(W.H, P); t = cKDTree(P); Eb = np.array([foot(b["pf"], b["x"], b["z"], b["yaw"]) for b in W.buildings]).reshape(-1, 6); te = cKDTree(Eb[:, :2]) if len(Eb) else None; out = []
    for k in A:
        q = I[k][2]; lo = y[k] + q[5] + box(q[0])[1] * q[4]
        if lo - y[k] < .15: continue
        def bajo(j):
            n = I[j][2]; b = pf(n[0]).get("bb")
            if j == k or not b or n[0] == q[0] and n[8] == "sobre" and abs(n[5] - q[5]) < .02: return False
            a = np.radians(n[3]); d = P[k] - P[j]; u, v = d[0] * np.cos(a) - d[1] * np.sin(a), d[0] * np.sin(a) + d[1] * np.cos(a); s = n[4]; top = y[j] + n[5] + b[4] * s
            return b[0] * s - .3 <= u <= b[3] * s + .3 and b[2] * s - .3 <= v <= b[5] * s + .3 and abs(top - lo) < tope + .3 * np.hypot(u, v) * np.tan(np.radians(max(abs(n[6]), abs(n[7])))) + (.6 * np.hypot(u, v) * np.sin(np.radians(max(abs(n[6]), abs(n[7])))) if max(abs(n[6]), abs(n[7])) > 1 else 0.)
        if any(bajo(j) for j in t.query_ball_point(P[k], 3.)): continue
        if te is not None and any(max(abs((P[k] - Eb[e, :2]) @ Eb[e, 2:4]) - Eb[e, 4], abs((P[k] - Eb[e, :2]) @ np.array([-Eb[e, 3], Eb[e, 2]])) - Eb[e, 5]) < .6 for e in te.query_ball_point(P[k], 40.)): continue          # cuelga de una fachada
        out.append((I[k][0], I[k][1], float(lo - y[k])))
    return out


def esquina(a, b, t=.7):
    """¿Se cortan los ejes de los dos paños en el cabo de uno de ellos, dentro del grueso del otro y sin que ninguno pase de largo?"""
    c = a[2] * b[3] - a[3] * b[2]
    if abs(c) < .45: return False
    d = b[:2] - a[:2]; s, u = (d[0] * b[3] - d[1] * b[2]) / c, (d[0] * a[3] - d[1] * a[2]) / c; m = max(abs(s) - a[4], abs(u) - b[4]); return -t < m < max(t, .35 + (a[5] + b[5]) / abs(c))


def vertice(a, b):
    """¿Son dos cercados que se siguen en un quiebro suave y se funden en el vértice?"""
    if abs(a[2:4] @ b[2:4]) < .85: return False
    A, B = (np.array([r[:2] - r[2:4] * r[4], r[:2] + r[2:4] * r[4]]) for r in (a, b)); return np.linalg.norm(A[:, None] - B[None], axis=2).min() < max(.75, .6 + (a[5] + b[5]) / 2)


HOJA = re.compile("[Gg]ate|Door_Wooden")                # las hojas de un portón


def familia(n):
    """Material de una pieza de cerca: su nombre sin largo ni variante."""
    return re.sub(r"\d+$", "", re.sub(r"_\d+(\.\d+)?m.*$", "", n))


def despegados(R, K, N, T, L, tope=.85):
    """Piezas que se pusieron contra una pared y no la tocan: separación entre su espalda y el paño real que tienen detrás."""
    E = np.nonzero((L == "Edificios") | (K == EDIFICIO))[0]; o = []
    if not len(E): return o
    t = cKDTree(R[E, :2]); rm = float(np.hypot(R[E, 4], R[E, 5]).max())
    for i in np.nonzero(T == "pared")[0]:
        q = borde(R[i]); g = 99.
        for e in E[t.query_ball_point(R[i, :2], rm + 3.)]:
            f = R[e]; b = box(N[e]); ru = "Ruin" in N[e]; x, z = (q - f[:2]) @ f[2:4], (q - f[:2]) @ np.array([-f[3], f[2]]); cx, cz = (b[0] + b[3]) / 2, (b[2] + b[5]) / 2
            for k, (d, s, h) in enumerate(((x - f[4], z, f[5]), (-x - f[4], z, f[5]), (z - f[5], x, f[4]), (-z - f[5], x, f[4]))):
                a = d if ru else d + np.nan_to_num(fachada(N[e], k, s + (cz if k < 2 else cx)), nan=99.); a = a[(np.abs(s) < h + .3) & (a > -.3)]
                if len(a): g = min(g, float(a.min()))
        if g > tope: o.append((int(i), g if g < 90 else 9.))
    return o


def pintura(W, tope=120.):
    """El suelo que de verdad se ve, después del tope de suelos por bloque: ni pavimentos con vértices imposibles, ni nieve donde no nieva, ni fondo del mar tierra adentro. Una mancha por defecto, la mayor."""
    out = []; n = W.cfg.size
    for P, k in getattr(W, "paved", []):
        P = np.asarray(P, float); b = np.isfinite(P).all(1) & (P > -40).all(1) & (P < n + 40).all(1)
        if not b.all(): out.append(("pavimento imposible", str(k), *(P[b].mean(0).round(1).tolist() if b.any() else (0., 0.)), int((~b).sum())))
    V = getattr(W, "surf", None)
    if not V: return out
    full = 255. if next(iter(V.values())).dtype == np.uint8 else 1.; hay = lambda *q: np.sum([np.asarray(a, np.float32) for m, a in V.items() if any(x in m for x in q)] or [np.zeros(W.H.shape, np.float32)], 0) > .5 * full
    for k, m in (("nieve fuera de su sitio", (hay("Nieve") & (W.nieve < .15) | hay("Nevada") & (nevado(W) < .05) & (W.nieve < .15)) & (W.H > 1.) if getattr(W, "nieve", None) is not None else None), ("fondo del mar en seco", hay("SeaBed") & (W.H > 1.5))):
        if m is None or not m.any(): continue
        l, c = nd.label(m); a = np.bincount(l.ravel())[1:] * CELL ** 2; j = int(a.argmax())
        if a[j] > tope: z, x = np.nonzero(l == j + 1); out.append((k, "", round(float(x.mean() * CELL), 1), round(float(z.mean() * CELL), 1), int(a[a > tope].sum())))
    return out


def _candidatos(R, K, T, rad, veg, cache):
    """Solo se reutilizan consultas espaciales. Las reglas se vuelven a comprobar en cada pasada."""
    hard = np.flatnonzero((K != SUELO) & (T != "sobre"))
    big = hard[rad[hard] > 6]
    small = hard[rad[hard] <= 6]
    centros = R[small, :2]
    previo = cache.get("cercanos")
    if previo is not None and np.array_equal(previo[0], centros) and np.array_equal(previo[1], rad[small]):
        q = previo[2]
    else:
        q = cKDTree(centros).query_pairs(12., output_type="ndarray")
        i, j = q.T
        q = q[np.linalg.norm(centros[i] - centros[j], axis=1) < rad[small[i]] + rad[small[j]]]
        cache["cercanos"] = centros, rad[small], q
    pares = [small[q]]
    tb = cKDTree(R[hard, :2])
    if len(big):
        maximo = rad.max()
        for i in big:
            j = hard[np.asarray(tb.query_ball_point(R[i, :2], rad[i] + maximo), int)]
            j = j[(np.linalg.norm(R[j, :2] - R[i, :2], axis=1) < rad[i] + rad[j]) & (j != i)]
            j = j[(rad[j] <= 6) | (j > i)]
            pares.append(np.column_stack((np.full(len(j), i), j)))
    soft = np.flatnonzero((K == SUELO) & (T != "sobre"))
    if veg and len(soft):
        # Si las plantas no se mueven, solo cambian las consultas de las piezas movidas o nuevas.
        plantas = R[soft, :2]
        w = np.flatnonzero(np.isin(K, [EDIFICIO, CERCA, OBJETO]) & (T != "sobre"))
        anterior = cache.get("plantas")
        if anterior is not None and np.array_equal(anterior[0], plantas):
            _, arbol, vecinos = anterior
        else:
            arbol, vecinos = cKDTree(plantas), {}
        claves = list(zip(R[w, 0], R[w, 1], rad[w]))
        faltan = np.array([i for i, clave in enumerate(claves) if clave not in vecinos], dtype=int)
        if len(faltan):
            buscar = w[faltan]
            nuevos = arbol.query_ball_point(R[buscar, :2], rad[buscar] + 1., return_sorted=True)
            vecinos.update((claves[i], v) for i, v in zip(faltan, nuevos))
        cache["plantas"] = plantas, arbol, {clave: vecinos[clave] for clave in claves}
        listas = [vecinos[clave] for clave in claves]
        cuenta = np.fromiter(map(len, listas), dtype=int)
        if cuenta.sum():
            indices = np.fromiter((i for lista in listas for i in lista), dtype=int)
            pares.append(np.column_stack((np.repeat(w, cuenta), soft[indices])))
    return hard, tb, np.vstack(pares)


def audit(W, tol=.02, veg=True, *, cache=None):
    R, K, Y, N, T, L = table(W); rad = np.hypot(R[:, 4], R[:, 5]); out = {}; ex = {}; F = []; fila = {}
    def note(k, i, j=None, v=0.):
        out[k] = out.get(k, 0) + 1; ex.setdefault(k, []); F.append((k, int(i), None if j is None else int(j)))
        if len(ex[k]) < 6: ex[k].append((N[i], N[j] if j is not None else "", round(float(R[i, 0]), 1), round(float(R[i, 1]), 1), round(v, 3)))
    hard, tb, parejas = _candidatos(R, K, T, rad, veg, {} if cache is None else cache)
    n = 0
    obra = L == "Militar"; obra[:len(W.buildings)] |= np.array([bool(b.get("tropa")) for b in W.buildings], bool)
    for i, j in parejas:
        ki, kj = sorted((K[i], K[j])); n += 1
        if obra[i] and obra[j]: continue                       # la obra militar, con sus naves, se comprueba en el plano (obra.choca) y con militar.revisa
        if {L[i], L[j]} == {"Militar", "Ferrocarril"} and (ki, kj) == (CERCA, LOSA) and common(R[i], R[j])[1] < 2.: continue          # la cerca deja libre la vía, pero pisa la falda de balasto, que mide nueve metros y medio
        if "Militar" in (L[i], L[j]) and "cubre" in T[i] + T[j]: continue
        if (ki, kj) in ((ROCA, ROCA), (TRONCO, TRONCO)) or LOSA in (ki, kj) and {ki, kj} - {LOSA} <= {OBJETO, POSTE, SUELO} and {ki, kj} != {LOSA}: continue          # rocas agrupadas y copas: formaciones naturales; objetos sobre una losa: es su sitio
        if "hilada" in (T[i], T[j]) and ((ki, kj) == (LOSA, LOSA) and T[i] == T[j] or "Retaining" in N[i] + N[j]): continue          # las losas del muelle se siguen unas a otras y pisan el pie enterrado de su muro
        if {T[i], T[j]} == {"escalera", "arrimado"}: continue          # la escalera baja al tablero y sigue por debajo hasta el agua
        if {T[i], T[j]} & {"escalera", "arrimado"} and "RetainingWall" in N[i] + N[j]: continue          # escaleras y tableros se apoyan en la cara ataludada del muelle
        if "_4m_Entry" in N[i] + N[j] and CERCA in (ki, kj) and common(R[i], R[j])[1] < .2: continue          # el adoquín del vado pasa bajo el portón
        if min(Y[i, 1], Y[j, 1]) - max(Y[i, 0], Y[j, 0]) < .03 or T[i] == T[j] == "puente" or str(T[i]).startswith(castillo.MARCA) and str(T[j]).startswith(castillo.MARCA): continue          # vanos y pilas de un mismo puente se encajan
        if (L[i] == "Edificios") != (L[j] == "Edificios") and {ki, kj} <= {SUELO, EDIFICIO, OBJETO, POSTE, TRONCO}:          # porches y plantas en L: la caja no es la pared
            e_, o_ = (i, j) if L[i] == "Edificios" else (j, i)
            if exento(N[e_], R[e_], borde(R[o_])): continue
        ar, th = common(R[i], R[j])
        if SUELO in (ki, kj) and th > tol and (m_ := i if "RetainingWall_02" in N[i] else j if "RetainingWall_02" in N[j] else None) is not None:          # la zapata va dos metros y medio bajo tierra: la hierba crece encima y solo cuenta el alzado
            f_ = R[m_].copy(); f_[5] = min(f_[5], .35); ar, th = common(f_, R[j if m_ == i else i])
        if th <= (tol if ki != LOSA else .04) or ar < 4e-4: continue
        if T[i] == T[j] != "" and HOJA.search(N[i] + N[j]) and th < .2: continue          # el muro llega hasta dentro del marco de su portón
        if (ki == kj == CERCA or HOJA.search(N[i] + N[j]) and not {EDIFICIO, OBJETO} & {ki, kj}) and (th < .95 or "Carpinus" in N[i] and "Carpinus" in N[j]) and "Retaining" not in N[i] + N[j] and (esquina(R[i], R[j]) or T[i] != T[j] and vertice(R[i], R[j])): continue          # dos muros que se encuentran en esquina o en T se funden: el cabo de uno muere dentro del otro
        if ki == kj == CERCA and T[i] and T[i] == T[j]:        # piezas seguidas de un mismo cercado: solo el encaje medido en las referencias
            m = max(box(N[k])[3] - box(N[k])[0] - PASO.get(N[k], box(N[k])[3] - box(N[k])[0] - .05) for k in (i, j)) * 1.1 + .16; d = abs((R[i, :2] - R[j, :2]) @ R[i, 2:4]); o = R[i, 4] + R[j, 4] - d; lat = abs((R[i, :2] - R[j, :2]) @ np.array([-R[i, 3], R[i, 2]]))
            if abs(R[i, 2:4] @ R[j, 2:4]) > .999 and .02 < lat < .09 and o < 1.97 * min(R[i, 4], R[j, 4]): continue          # el paño de remate se monta sobre su vecino, unos centímetros por dentro
            if "Retaining" in N[i] and "Retaining" in N[j] and th <= m + .3: continue          # en una curva el muro de contención se cierra por la cara vista y se monta por detrás, enterrado
            if o <= m or th <= m and abs(R[i, 2:4] @ R[j, 2:4]) < .985: continue          # en un quiebro, los dos paños se funden en la esquina lo mismo que en recta
        note(f"solape {NOMBRE[ki]}–{NOMBRE[kj]}", i, j, th)
    # cercas dobles: dos paños casi paralelos a menos de 1,8 m que se acompañan más de 1,5 m
    w = np.nonzero((K == CERCA) & (R[:, 4] > .9))[0]; c = cKDTree(R[w, :2])
    for a, b in c.query_pairs(9., output_type="ndarray"):
        i, j = w[a], w[b]; ui = R[i, 2:4]
        if abs(ui @ R[j, 2:4]) < .94 or T[i] and T[i] == T[j] or "Militar" == L[i] == L[j] or {"Pipe", "Ston"} == {N[i][:4], N[j][:4]} and "Retaining" in N[i] + N[j] or "Muelle" == L[i] == L[j] or "sobre" in (T[i], T[j]): continue          # la baranda va sobre su propio muro
        v = R[j, :2] - R[i, :2]; s, h = abs(v @ ui), abs(v @ np.array([-ui[1], ui[0]]))
        if h < 2.4 and R[i, 4] + R[j, 4] - s > 1.5:            # separación donde de verdad se acompañan, no en la prolongación de una de las dos
            uj = R[j, 2:4]; c_ = abs(uj @ ui); a0, a1 = max(-R[i, 4], v @ ui - R[j, 4] * c_), min(R[i, 4], v @ ui + R[j, 4] * c_); q = (ui * (a0 + a1) / 2 - v); h = abs(q @ np.array([-uj[1], uj[0]]))
            if h < 1.8 and a1 - a0 > 1.5: note("cerca doble", i, j, h)
    # coherencia del solar: los edificios de un solar cercado no pueden cruzar su propia linde
    for u in W.site.units:
        if u.get("abierto") or u.get("mal") or len(u["P"]) < 3: continue
        for f in u["boxes"]:
            g = float(inside(u["P"], quad(f)).min())
            if g < -.25: out["edificio cruza su linde"] = out.get("edificio cruza su linde", 0) + 1; ex.setdefault("edificio cruza su linde", []).append((u["oficio"], round(float(f[0]), 1), round(float(f[1]), 1), round(g, 2)))
    # obra: escala creíble y rasante continua entre piezas seguidas del mismo cercado
    for i, l in enumerate(L): fila.setdefault(l, i)
    obra = {}
    for l in ("Cercados", "Contención", "Aceras"):
        for i_, q in enumerate(W.items.get(l, [])):
            if q[8] == "sobre": continue
            k = kind(q[0]); i_ += fila.get(l, 0)
            if k == CERCA and not .775 <= q[4] * np.cos(np.radians(q[7])) <= 1.28 or k == LOSA and not .85 <= q[4] <= 1.15: out["escala impropia"] = out.get("escala impropia", 0) + 1; F.append(("escala impropia", i_, None)); ex.setdefault("escala impropia", []).append((q[0], round(q[1], 1), round(q[2], 1), round(q[4], 2)))
            if k == CERCA and q[8] and l == "Cercados": obra.setdefault(q[8], []).append((q, i_))
    mt = [q[1:3] for q in W.items.get("Arbustos", [])]; mt = cKDTree(np.array(mt, float)) if mt else None
    for g, Q in obra.items():
        E = []; J_ = [i for _, i in Q]; Q = [q for q, _ in Q]
        for q in Q: b = box(q[0]); a = np.radians(q[3]); u = np.array([np.cos(a), -np.sin(a)]); p = np.array(q[1:3]); y = float(bil(W.H, p[None])[0]) + q[5]; m = np.tan(np.radians(-q[7])); E += [(*(p + u * s * q[4]), y + m * s * q[4]) for s in (0., b[3] - .1)]
        E = np.array(E); t = cKDTree(E[:, :2])
        for i, j in t.query_pairs(.35):
            if i // 2 != j // 2 and abs(E[i, 2] - E[j, 2]) > (.5 if HOJA.search(Q[i // 2][0] + Q[j // 2][0]) or box(Q[i // 2][0])[1] <= -.62 else .3) + (1.9 if 10.5 < max(abs(Q[i // 2][7]), abs(Q[j // 2][7])) < 11.1 else 0.):          # la puerta se asienta a nivel
                out["escalón en cercado"] = out.get("escalón en cercado", 0) + 1; F.append(("escalón en cercado", J_[i // 2], J_[j // 2])); ex.setdefault("escalón en cercado", []).append((Q[i // 2][0], round(E[i, 0], 1), round(E[i, 1], 1), round(abs(E[i, 2] - E[j, 2]), 2)))
        # un cercado es de un solo material y no deja rendijas: donde se interrumpe es por una puerta, un paso ancho o algo que ya cierra
        if not (g[:1] == "c" and g[1:].isdigit()): continue
        V = [(q, i) for q, i in zip(Q, J_) if not re.search("[Gg]ate|Door|Pole|pole|pillar", q[0])]
        fa = [familia(q[0]) for q, _ in V]; de_ley = max(sorted(set(fa)), key=fa.count, default=None)
        for f_, (_, i) in zip(fa, V):
            if f_ != de_ley: note("muro de materiales mezclados", i, None)          # la culpa es del paño intruso, esté donde esté, no del extremo del muro
        a = np.radians(Q[0][3]); u = np.array([np.cos(a), -np.sin(a)]); I_ = []
        for q, i in zip(Q, J_): b = box(q[0]); c = q[4] * np.cos(np.radians(q[7])) * (1 if abs((q[3] - Q[0][3] + 180) % 360 - 180) < 90 else -1); s_ = (np.array(q[1:3]) - Q[0][1:3]) @ u; m_ = (q[4] * b[3] - q[4] * b[0] - PASO.get(q[0], b[3] - b[0]) * q[4]) / 2; e_ = sorted((s_ + b[0] * c, s_ + b[3] * c)); I_.append((e_[0] + max(m_, 0), e_[1] - max(m_, 0), i))
        I_.sort(); fin = I_[0][1]; de = I_[0][2]
        for s_, e_, i in I_[1:]:
            if .3 < s_ - fin < 1.9:
                p = np.array(Q[0][1:3]) + u * (s_ + fin) / 2; cerca_ = [j for j in tb.query_ball_point(p, 9.) if hard[j] not in J_ and common(np.array([*p, 1., 0., .7, .7]), R[hard[j]])[1] > .05]
                if not cerca_ and bil(W.site.edge, p[None])[0] > 1.4 and (mt is None or mt.query(p)[0] > 1.3): note("muro con rendija", i, de, s_ - fin)
            if e_ > fin: fin, de = e_, i
    cercas = {}
    for i, q in enumerate(W.items.get("Cercados", [])):
        if q[8][:1] == "c" and q[8][1:].isdigit(): cercas.setdefault(q[8], []).append((q[0], i + fila.get("Cercados", 0)))
    for Q in cercas.values():                                  # el portón es de la familia de su cercado, sea su hoja de obra, de madera o de hierro
        muro = [n for n, _ in Q if not lots.PORTÓN.search(n)]
        for hoja, i in Q:
            if lots.ajeno(hoja, muro): note("portón de otra hechura", i)
    for i, x in lots.al_aire(W): note("portón suelto", i + fila.get("Cercados", 0), None, x)
    for *_, i in lots.cegados(W, (R, K, Y, N, T, L)): note("entrada cegada", i)
    for l, i in estacion.intrusos(W): note("fuera de estación", i + fila[l])
    for l, i in sorted({q for *_, Q in umbral.tapadas(W, umbral.BLANDO) for q in Q}): note("puerta tapada", i + fila[l])
    for i, p, d, x, _ in lots.cabos(W, .3, 1.9):               # lo mismo entre dos cercados, en una T y en las esquinas
        p = p + d * x / 2; i += fila.get("Cercados", 0); cerca_ = [j for j in tb.query_ball_point(p, 9.) if hard[j] != i and K[hard[j]] not in (CERCA, EDIFICIO) and not lots.cierra(N[hard[j]]) and common(np.array([*p, 1., 0., .7, .7]), R[hard[j]])[1] > .05]
        if not cerca_ and bil(W.site.edge, p[None])[0] > 1.4 and bil(W.river_d, p[None])[0] > 7 and (mt is None or mt.query(p)[0] > 1.3): note("muro con rendija", i, None, x)
    # muros de contención: apoyados en el suelo de punta a punta
    M = [(i, q) for i, q in enumerate(W.items.get("Contención", [])) if CONTIENE.search(q[0]) and q[8] != "sobre"]
    if M:
        b, t_, lo, hi, d = cimientos(W, [q for _, q in M])
        for k, v in enumerate(sosten(W, [q for _, q in M])[0]):
            if v > .9 and "Retaining" in M[k][1][0]: note("muro que no sostiene nada", fila.get("Contención", 0) + M[k][0], v=float(v))
        for k in np.nonzero(b > lo + .15)[0]: note("muro en el aire", fila.get("Contención", 0) + M[k][0], v=float(b[k] - lo[k]))
    for l, i, v in en_el_aire(W): note("pieza en el aire", fila.get(l, 0) + i, v=v)
    for l, i, v in sin_apoyo(W): note("apilado sin apoyo", fila.get(l, 0) + i, v=v)
    if s_ := electrica.sin_poste(W): out["hilo sin apoyo"] = len(s_); F += [("hilo sin apoyo", None, None)] * len(s_); ex["hilo sin apoyo"] = [(*(round(float(v)) for v in W.hilos[i][0]), round(L), round(d, 1)) for i, L, d in s_[:6]]
    for l, i, v in muros_en_calzada(W): note("muro en la calzada", fila.get(l, 0) + i, v=v)
    # embarcaderos: siempre tocan el muelle o la orilla
    M = W.items.get("Muelle", []); mu = np.array([foot(q[0], *q[1:4], q[4])[:6] for q in M if "RetainingWall" in q[0]] or [[-999., 0, 1, 0, 1, 1]])
    orla = lambda q: (lambda c: np.vstack([a + (b - a) * np.linspace(0, 1, 22)[:, None] for a, b in zip(c, np.roll(c, -1, 0))]))(quad(foot(q[0], *q[1:4], q[4])))
    muro = []; baj = [orla(q) for q in M if q[8] == "escalera"]
    for i_, q in enumerate(M):
        if not q[0].startswith("PierWooden") or q[8] == "e": continue
        c = quad(foot(q[0], *q[1:4], q[4])); u = np.linspace(0, 1, 22)[:, None]; P = np.vstack([a + (b - a) * u for a, b in zip(c, np.roll(c, -1, 0))]); top = float(bil(W.H, np.array([q[1:3]]))[0]) + q[5] + 1.; v = P[:, None] - mu[None, :, :2]; dx = np.abs((v * mu[None, :, 2:4]).sum(-1)) - mu[:, 4]; dz = np.abs(v[..., 0] * -mu[:, 3] + v[..., 1] * mu[:, 2]) - .78; g = float(np.hypot(np.maximum(dx, 0), np.maximum(dz, 0)).min())
        if g <= .35 and q[8] == "arrimado" and float(bil(W.H, np.vstack([P + e for e in ((3, 0), (-3, 0), (0, 3), (0, -3))])).max()) > top + .4: muro.append((i_, q, orla(q)))
        if q[8] != "isla" and g > .35 and float(bil(W.H, P).max()) < top - .7: out["embarcadero separado"] = out.get("embarcadero separado", 0) + 1; F.append(("embarcadero separado", fila.get("Muelle", 0) + i_, None)); ex.setdefault("embarcadero separado", []).append((q[0], round(q[1], 1), round(q[2], 1), round(g, 2)))
        w_ = min(((float(np.linalg.norm(A.p - q[1:3], axis=1).min()), A) for A in W.rivers), key=lambda t: t[0], default=(1e9, None)); w_ = float(w_[1].y[np.linalg.norm(w_[1].p - q[1:3], axis=1).argmin()]) if w_[0] < 60 else 0.
        if mojado(W, foot(q[0], *q[1:4], q[4]), w_) < .3: out["embarcadero en seco"] = out.get("embarcadero en seco", 0) + 1; F.append(("embarcadero en seco", fila.get("Muelle", 0) + i_, None)); ex.setdefault("embarcadero en seco", []).append((q[0], round(q[1], 1), round(q[2], 1)))
        if top - w_ > 1.05: out["embarcadero alto"] = out.get("embarcadero alto", 0) + 1; F.append(("embarcadero alto", fila.get("Muelle", 0) + i_, None)); ex.setdefault("embarcadero alto", []).append((q[0], round(q[1], 1), round(q[2], 1), round(top - w_, 2)))
    junto = lambda A, B, t: float(np.linalg.norm(A[:, None] - B[None], axis=2).min()) < t
    llega = {i for i, q, o in muro if any(junto(o, b, .9) for b in baj)}
    for _ in range(3): llega |= {i for i, q, o in muro if i not in llega and any(j in llega and junto(o, b, .5) for j, _, b in muro)}
    for i, q, o in muro:                                       # a un tablero más bajo que el paseo se llega por una escalera
        if i not in llega: out["embarcadero sin acceso"] = out.get("embarcadero sin acceso", 0) + 1; F.append(("embarcadero sin acceso", fila.get("Muelle", 0) + i, None)); ex.setdefault("embarcadero sin acceso", []).append((q[0], round(q[1], 1), round(q[2], 1)))
    for i, k_, v_ in ladera.huecos(W): note(k_, fila.get("Rocas", 0) + i, v=v_)
    for k_, *x_ in terrain.sueltos(W): out[k_] = out.get(k_, 0) + 1; F.append((k_, None, None)); ex.setdefault(k_, []).append(tuple(x_))
    for i in aceras.sueltas(W): note("remate de acera suelto", fila.get("Aceras", 0) + i)
    for i, d_ in aceras.vueltos(W): note("remate de acera del revés", fila.get("Aceras", 0) + i, v=d_)
    for l in NATURAL:                                          # rocas y troncos hincados en la ladera
        P = [(i, q) for i, q in enumerate(W.items.get(l, [])) if q[8] not in ("sobre", "ladera")]
        if P:
            h_ = hueco(W, [q for _, q in P], tierra=True)
            for k in np.nonzero(h_ > .1)[0]: note("roca en el aire", fila.get(l, 0) + P[k][0], v=float(h_[k]))
    for i, f_ in aceras.enterradas(W): note("acera enterrada", fila.get("Aceras", 0) + i, v=f_)
    for i, f_ in aceras.en_vilo(W): note("acera en vilo", fila.get("Aceras", 0) + i, v=f_)
    for e_, x_, z_ in ribera.peldaños(W): out["paseo escalonado"] = out.get("paseo escalonado", 0) + 1; ex.setdefault("paseo escalonado", []).append((e_, x_, z_))
    for i, f_ in relieve.enterrados(W): note("muro enterrado", fila.get("Contención", 0) + i, v=f_)
    for m0, m1, d, x, z in aceras.check(W): out["salto de acera sin justificar"] = out.get("salto de acera sin justificar", 0) + 1; ex.setdefault("salto de acera sin justificar", []).append((m0, m1, d, x, z))
    # calzadas: ninguna va montada sobre otra ni queda suelta
    for i, j, l, p in montadas(W.roads, lambda L: SPEC[L.kind][1]):
        if l <= 12 and getattr(W.roads[i], "interior", False) and getattr(W.roads[j], "interior", False): continue          # un ramal que cuelga de la esquina de la ronda: son sus dos lados los que caen cerca
        out["calzada montada"] = out.get("calzada montada", 0) + 1; ex.setdefault("calzada montada", []).append((W.roads[i].kind, W.roads[j].kind, *np.round(p, 1).tolist(), int(l)))
    if (n_ := sueltas(W)) > 0: out["vía suelta"] = n_
    for L_ in W.roads:
        if getattr(L_, "interior", False) or len(L_.p) < 12: continue
        if (h_ := ida_y_vuelta(L_.p, 1.7 * SPEC[L_.kind][1] if L_.kind in SPEC else 6.) or lazo(L_)): out["vía doblada sobre sí misma"] = out.get("vía doblada sobre sí misma", 0) + 1; ex.setdefault("vía doblada sobre sí misma", []).append((L_.kind, L_.tag, *np.round(L_.p[h_[0]], 1).tolist()))
        for m_, q_ in export.pliegues(W, L_, .02): out["calzada plegada"] = out.get("calzada plegada", 0) + 1; ex.setdefault("calzada plegada", []).append((L_.kind, L_.tag, *np.round(q_, 1).tolist(), round(m_, 2)))          # la curva es más cerrada que medio ancho: el motor dibuja ahí un abanico de triángulos vueltos
    if (v_ := vanos(W)): out["camino que no lleva a nada"] = len(v_); ex["camino que no lleva a nada"] = [(L_.kind, *np.round(L_.p[len(L_.p) // 2], 1).tolist()) for L_ in v_]
    for f_ in cruces.check(W): k_ = "puente: " + f_[0]; out[k_] = out.get(k_, 0) + 1; ex.setdefault(k_, []).append(f_[1:])
    for k, mira in (("andén en vilo", en_vilo), ("vía pintada sobre otra calzada", pisadas)):
        if (q_ := mira(W)): out[k] = len(q_); ex[k] = q_[:8]
    for k, *v in repasa_muros(W): out[k] = out.get(k, 0) + 1; ex.setdefault(k, []).append(tuple(v))
    if (n_ := dobladas(W)) > 0: out["orilla doblada"] = n_
    for c_, R_, _ in getattr(W, "pits", []):
        for q in (L_ for L_ in W.roads if np.linalg.norm(L_.p - c_, axis=1).min() < R_ - 4.): out["vía dentro de la cantera"] = out.get("vía dentro de la cantera", 0) + 1; ex.setdefault("vía dentro de la cantera", []).append((q.kind, q.tag, *np.round(c_).tolist()))
    for q in getattr(W, "cortes", []): out["terreno cortado a escuadra"] = out.get("terreno cortado a escuadra", 0) + 1; ex.setdefault("terreno cortado a escuadra", []).append(q)
    for k, *v in rasantes(W) + baches(W) + jerarquia.faltas(W) + relieve.cortados(W) + roces(W) + aceras.cortas(W) + aceras.abanico(W) + paquetes.fuera(W) + tapiz.costuras(W): out[k] = out.get(k, 0) + 1; ex.setdefault(k, []).append(tuple(v))
    # copas metidas en casas
    for i, g_ in despegados(R, K, N, T, L): note("objeto despegado de la fachada", i, v=g_)
    tr = np.nonzero(K == TRONCO)[0]; ed = np.nonzero((K == EDIFICIO) & (L == "Edificios"))[0]; tt = cKDTree(R[tr, :2])
    for i in ed:
        for j in tr[np.array(tt.query_ball_point(R[i, :2], rad[i] + 6), int)]:
            v = R[j, :2] - R[i, :2]; dx = abs(v @ R[i, 2:4]) - R[i, 4]; dz = abs(-v[0] * R[i, 3] + v[1] * R[i, 2]) - R[i, 5]; d = np.hypot(max(dx, 0), max(dz, 0))
            if d < .42 * crown(N[j]) * R[j, 4] / girth(N[j]): note("copa dentro de edificio", i, j, d)
    md = getattr(W, "mil_d", None)
    if md is not None:
        suyo = np.isin(L, ["Militar", "Marcas"]); suyo[:len(W.buildings)] |= np.array([bool(b.get("tropa")) for b in W.buildings], bool)
        for i in np.nonzero(np.isin(K, [EDIFICIO, CERCA, OBJETO, POSTE, LOSA]) & ~suyo & (bil(md, R[:, :2]) < np.where(K == EDIFICIO, 12., .4)))[0]: note("obra civil en recinto militar", i)
    for k, *q in pintura(W): out[k] = out.get(k, 0) + 1; ex.setdefault(k, []).append(tuple(q))
    for k, *q in militar.revisa(W): out[k] = out.get(k, 0) + 1; ex.setdefault(k, []).append(tuple(q))
    # calzada, agua y bordes
    e = W.road_d - W.road_w; u = np.c_[-R[:, 3], R[:, 2]]; Q = np.stack([R[:, :2] + sx * R[:, 2:4] * R[:, 4:5] + sz * u * R[:, 5:6] for sx in (-1, 0, 1) for sz in (-1, 0, 1)]); m = roadway(W, Q, bil(e, R[:, :2]) < rad + 2.5, L == "Aceras"); h = np.stack([bil(W.H, q) for q in Q[:1]]).min(0); rv = bil(W.river_d, R[:, :2])
    for i in np.nonzero((m < -.15) & (T != "puente") & ~np.isin(L, list(ENCIMA)) & (T != "sobre") & (L != "Militar"))[0]: ("_Entry" in N[i] or L[i] == "Aceras" and "_End_" in N[i]) and m[i] > -.75 or note(f"en la calzada: {NOMBRE[K[i]]}", i, v=float(m[i]))          # la rampa del vado pisa la calzada: es su función
    seco = (L == "Militar") & (bil(W.H, R[:, :2]) + Y[:, 1] > .4)          # lo que se levanta sobre un cajón de muelle tiene agua debajo
    for i in np.nonzero((h < -.6) & np.isin(K, [EDIFICIO, CERCA, OBJETO, POSTE]) & (T != "puente") & ~seco & ~np.isin(L, ["Muelle", "Orilla"]))[0]: note("bajo el agua", i, v=float(h[i]))
    for i in np.nonzero((rv < 4.) & np.isin(K, [EDIFICIO, CERCA, OBJETO, POSTE]) & (T != "puente") & ~np.isin(L, ["Muelle", "Orilla"]))[0]: note("en el cauce", i, v=float(rv[i]))
    for i in np.nonzero((R[:, :2] < 0).any(1) | (R[:, :2] > W.cfg.size).any(1))[0]: note("fuera del mapa", i)
    if not out and cache is not None and cache.get("guardar_urbanismo"):
        cache["tabla_urbana"] = R, K, Y, N, T, L
    return {"piezas": len(R), "parejas": n, "por_clase": {NOMBRE[k]: int(v) for k, v in Counter(K.tolist()).items()}, "fallos": sum(out.values()), "detalle": dict(sorted(out.items(), key=lambda t: -t[1])), "ejemplos": ex, "faltas": F, "clase": K, "área": R[:, 4] * R[:, 5]}


def corners_closed(W):
    """Parte de las esquinas cercadas en las que los dos paños llegan a menos de 0,6 m de la esquina."""
    t = cKDTree(np.vstack([quad(foot(q[0], q[1], q[2], q[3], q[4])) for l in ("Cercados", "Contención", "Muelle") for q in W.items.get(l, [])])); ok = n = 0; gaps = []
    for u in W.site.units:
        P, E = u["P"], u["E"]
        if len(P) < 3 or u.get("abierto") or u.get("mal"): continue
        st = [u["frente"] if e[0] in ("vía", "frente") else u["lado"] for e in E]
        for k in range(len(P)):
            if st[k] and st[k - 1] and E[k][0] != "río" and E[k - 1][0] != "río" and min(np.linalg.norm(P[(k + 1) % len(P)] - P[k]), np.linalg.norm(P[k] - P[k - 1])) > 3: d = t.query(P[k])[0]; n += 1; ok += d < .6; gaps.append(d)
    return round(ok / max(n, 1), 3), [round(float(v), 2) for v in np.percentile(gaps, [50, 80, 95])] if gaps else None


def richness(W):
    """Objetos y modelos distintos a menos de 12 m de cada casa, con la misma definición usada al medir las referencias (sin contar cercas, árboles ni hierba)."""
    B = np.array([b["f"] for b in W.buildings]); home = np.array([b["type"] in ("vivienda", "servicios") for b in W.buildings]); t = cKDTree(B[:, :2]); Q = [q for l, v in W.items.items() if l not in ("Cercados", "Árboles", "Arbustos", "Plantas", "Restos", "Rocas", "Tendido") for q in v if not verde(q[0])]; p = np.array([(q[1], q[2]) for q in Q]); nm = np.unique([q[0] for q in Q], return_inverse=True)[1]
    k = min(8, len(B)); c = t.query(p, k)[1]; v = p[:, None] - B[c][:, :, :2]; ux, uz = B[c][:, :, 2], B[c][:, :, 3]; dx = np.abs(v[..., 0] * ux + v[..., 1] * uz) - B[c][:, :, 4]; dz = np.abs(-v[..., 0] * uz + v[..., 1] * ux) - B[c][:, :, 5]; d = np.where((dx < 0) & (dz < 0), np.maximum(dx, dz), np.hypot(np.maximum(dx, 0), np.maximum(dz, 0))); a = d.argmin(1); d = d[np.arange(len(p)), a]; j = c[np.arange(len(p)), a]; g = d < 12
    cnt = np.bincount(j[g], minlength=len(B)); var = np.array([len(set(nm[g][j[g] == i])) for i in range(len(B))]); f = lambda x, q: [round(float(e), 1) for e in np.percentile(x, q)]
    return {"obj_casa_p20_50_80_95": f(cnt[home], [20, 50, 80, 95]), "modelos_casa_p50_80_95": f(var[home], [50, 80, 95]), "modelos_distintos": int(nm.max() + 1), "objetos": len(Q)}
