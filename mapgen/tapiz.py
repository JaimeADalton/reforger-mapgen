"""El tapiz del suelo: qué suelos lleva cada bloque de 64 m y cómo se pasa de uno a otro.

El motor admite siete suelos por bloque, o cinco en su formato de 8 bits. Si cada bloque elige los suyos por su cuenta, el que está en uno y falta en el de al lado se corta en línea recta. Aquí
los bloques se eligen mirando a sus vecinos, y lo que un vecino no lleva se va deshaciendo en su pariente más cercano antes de llegar al borde, con un frente irregular.
Al escribir el terreno, la frontera entre dos suelos no es un degradado: uno entra en el otro a manchas, con el dibujo propio de cada uno y corrido ladera abajo."""
from functools import lru_cache

import cv2
import numpy as np
from numba import njit, prange
from scipy import ndimage as nd

from .core import CELL, noise, rng, smooth01

TOPE = 7; B = 32          # suelos por bloque, si no se dice otra cosa; nodos de 2 m por bloque
FAMILIA = (("Crop",), ("Forest",), ("Grass", "Mountain", "Heather", "Beach"), ("Dirt",), ("Pebbles", "Debris", "Rock", "SeaBed"), ("Asphalt", "Cobble", "Concrete"))
CERCANO = {0: (0, 3, 2, 1, 4, 5), 1: (1, 2, 3, 4, 0, 5), 2: (2, 1, 3, 4, 0, 5), 3: (3, 4, 2, 1, 0, 5), 4: (4, 3, 2, 1, 0, 5), 5: (5, 4, 3, 2, 1, 0)}          # todas, por orden: en un cantil sin hierba propia hereda la roca, no la nieve
VECINO = .09         # lo que cuesta que un vecino no lleve un suelo, frente a perderlo: lo que se deshace es una franja, no el bloque
ESQUINA = 40.        # lo que cuesta una esquina sin suelo común: más que cualquier otra cosa
HONDO = 14.          # hasta dónde entra en el bloque, como mucho, el frente en que un suelo deja paso a su pariente (m)


def familia(n): return next((i for i, f in enumerate(FAMILIA) if n.startswith(f)), 2)


def parentesco(names):
    """Cuánto se parecen dos suelos, de 0 a 1, por familia y por color; y lo que se nota poner uno en lugar del otro. La nieve y el fondo del mar solo los pone su regla: no heredan el sitio de otro suelo mientras quede alguno propio."""
    from . import suelos
    from .export import COLOR
    n = len(names); f = [familia(k) for k in names]; c = np.array([suelos.color(k) or COLOR.get(k.replace("_aut", ""), (66, 68, 48)) for k in names], float); g = np.array([[CERCANO[f[i]].index(f[j]) for j in range(n)] for i in range(n)], float); e = np.linalg.norm(c[:, None] - c[None], axis=2)
    a = np.exp(-1.7 * g - e / 26.); dif = np.clip(.12 * g + e / 150., .06, 1.); frio, mar = (np.array([any(x in k for x in q) for k in names]) for q in (("Nieve", "Nevada"), ("SeaBed",))); veto = frio[None] & ~frio[:, None]; a[veto] *= 1e-6; dif[veto] = 1.
    m = mar[None] & ~mar[:, None]; dif[m] = 1.; np.fill_diagonal(a, 1.); np.fill_diagonal(dif, 0.); return a.astype(np.float32), dif.astype(np.float32), mar


@njit("f8(f4[:, :, ::1], f4[:, :, :, ::1], f4[:, ::1], i8[:, ::1], i8, i8, i8)", cache=True)
def _coste(Q, F, D, S, s, z, x):
    """Lo que se nota de llevar en un bloque los suelos «s»: lo que se queda fuera y lo que hay que deshacer contra cada vecino."""
    K, m, _ = Q.shape; c = 0.; n = 0
    for k in range(K):
        if s >> k & 1: n += 1
        elif Q[k, z, x] > 0:
            d = 2.
            for j in range(K):
                if s >> j & 1 and D[k, j] < d: d = D[k, j]
            c += Q[k, z, x] * d
    for l in range(4):
        zz = z + (-1 if l == 0 else 1 if l == 1 else 0); xx = x + (-1 if l == 2 else 1 if l == 3 else 0)
        if zz < 0 or xx < 0 or zz >= m or xx >= m: continue
        o = S[zz, xx]; u = s & o
        for k in range(K):
            a, b = s >> k & 1, o >> k & 1
            if a == b: continue
            e = F[l, k, z, x] if a else F[l ^ 1, k, zz, xx]
            if e <= 0: continue
            d = 3.
            for j in range(K):
                if u >> j & 1 and D[k, j] < d: d = D[k, j]
            c += VECINO * e * d
    return c + .0012 * n


@njit("i8(i8[:, ::1], i8, i8, i8)", cache=True)
def _sueltas(S, s, z, x):
    """Cuántas de las cuatro esquinas del bloque se quedarían, si llevara los suelos «s», sin ninguno común a los cuatro bloques que se juntan en ella."""
    m = S.shape[0]; n = 0
    for a in (-1, 1):
        for b in (-1, 1):
            if 0 <= z + a < m and 0 <= x + b < m and s & S[z + a, x] & S[z, x + b] & S[z + a, x + b] == 0: n += 1
    return n


@njit("i8[:, ::1](f4[:, :, ::1], f4[:, :, :, ::1], f4[:, ::1], i8[:, ::1], i8)", parallel=True, cache=True)
def _afina(Q, F, D, S, tope):
    """Mejora el reparto bloque a bloque: cambia, añade o quita un suelo mientras se note menos y no deje una esquina sin suelo común. Q: cuánto pesa cada suelo en el bloque; F: cuánto en la franja de cada lado (abajo, arriba, izquierda, derecha). Por turnos de cuatro colores: ningún bloque cambia a la vez que uno de los ocho que lo rodean."""
    K, m, _ = Q.shape
    for v in range(8):
        for t in range(4):
            for i in prange((m + 1) // 2):
                z = 2 * i + t // 2
                if z >= m: continue
                for x in range(t % 2, m, 2):
                    s0 = S[z, x]; mejor = _coste(Q, F, D, S, s0, z, x) + ESQUINA * _sueltas(S, s0, z, x) - 1e-7; s1 = s0; cab = 0
                    for k in range(K): cab += s0 >> k & 1
                    for j in range(K):
                        if s0 >> j & 1:
                            if cab > 1:
                                q = s0 & ~(1 << j); c = _coste(Q, F, D, S, q, z, x)
                                if c < mejor:
                                    c += ESQUINA * _sueltas(S, q, z, x)
                                    if c < mejor: mejor = c; s1 = q
                            continue
                        w = Q[j, z, x]
                        for l in range(4):
                            zz = z + (-1 if l == 0 else 1 if l == 1 else 0); xx = x + (-1 if l == 2 else 1 if l == 3 else 0)
                            if 0 <= zz < m and 0 <= xx < m: w = max(w, F[l ^ 1, j, zz, xx])
                        if w < .002: continue
                        if cab < tope:
                            q = s0 | 1 << j; c = _coste(Q, F, D, S, q, z, x)
                            if c < mejor:
                                c += ESQUINA * _sueltas(S, q, z, x)
                                if c < mejor: mejor = c; s1 = q
                        for k in range(K):
                            if s0 >> k & 1:
                                q = s0 & ~(1 << k) | 1 << j; c = _coste(Q, F, D, S, q, z, x)
                                if c < mejor:
                                    c += ESQUINA * _sueltas(S, q, z, x)
                                    if c < mejor: mejor = c; s1 = q
                    S[z, x] = s1
    return S


def franjas(V, m, ancho=6):
    """Peso medio de una capa en la franja de 12 m de cada lado del bloque: abajo, arriba, izquierda y derecha."""
    f = V[:-1, :-1].reshape(m, B, m, B); z = f.mean(3); x = f.mean(1); return np.stack([z[:, :ancho].mean(1), z[:, -ancho:].mean(1), x[:, :, :ancho].mean(2), x[:, :, -ancho:].mean(2)])


def elige(Q, F, D, tope=TOPE):
    """Los suelos de cada bloque, como máscara de bits. Q: (suelo, bloque, bloque), ya con lo que importa cada uno; F: lo mismo por franjas."""
    K, m, _ = Q.shape; r = np.argsort(np.argsort(-Q, 0, kind="stable"), 0, kind="stable") < tope; r &= (Q > .0015) | (Q == Q.max(0)); S = (r * (np.int64(1) << np.arange(K))[:, None, None]).sum(0).astype(np.int64)
    q = np.ascontiguousarray(Q, np.float32), np.ascontiguousarray(F, np.float32), D; S = _afina(*q, np.ascontiguousarray(S), tope)
    for _ in range(4):
        if not solas(S).any(): return S
        S = _afina(*q, _esquinas(S, Q, tope), tope)
    g = int(Q.sum((1, 2)).argmax())                            # con tres o cuatro suelos por bloque alguna se resiste: allí entra el que más abunda en el mapa, que ya no vuelve a salir
    while (M := np.argwhere(solas(S))).size:
        for c in {(z + a, x + b) for z, x in M.tolist() for a in (0, 1) for b in (0, 1)}:
            v = [k for k in range(K) if S[c] >> k & 1]
            if g not in v: S[c] = S[c] & ~(1 << min(v, key=lambda k: Q[k][c]) if len(v) >= tope else 0) | 1 << g
    return _afina(*q, S, tope)


def solas(S):
    """Las esquinas de cuatro bloques sin ningún suelo común."""
    return (S[:-1, :-1] & S[:-1, 1:] & S[1:, :-1] & S[1:, 1:]) == 0


def _esquinas(S, Q, tope):
    """Donde se juntan cuatro bloques tiene que haber al menos un suelo de los cuatro, o la esquina no se puede deshacer: pasa rara vez, y entra el que menos quita."""
    K = len(Q); vacia = lambda z, x: not (S[z - 1, x - 1] & S[z - 1, x] & S[z, x - 1] & S[z, x]); m = len(S); los = lambda s: [k for k in range(K) if s >> k & 1]
    def cede(z, x, k):                                         # lo que pierde el bloque por llevar el suelo k: el que menos se ve de los que no sostienen otra esquina
        if S[z, x] >> k & 1: return 0., None
        q = los(S[z, x])
        if len(q) < tope: return 1e-4, None
        E = [(i, j) for i in (z, z + 1) for j in (x, x + 1) if 0 < i < m and 0 < j < m]; L = []
        for i in q:
            v = S[z, x]; antes = sum(vacia(*e) for e in E); S[z, x] = v & ~(1 << i) | 1 << k; L.append((float(Q[i, z, x]) + 9. * max(sum(vacia(*e) for e in E) - antes, 0), i)); S[z, x] = v
        return min(L)
    for _ in range(6):
        M = [(z, x) for z in range(1, m) for x in range(1, m) if vacia(z, x)]
        if not M: break
        for z, x in M:
            C = [(z - 1, x - 1), (z - 1, x), (z, x - 1), (z, x)]; k = min({k for c in C for k in los(S[c])}, key=lambda k: (sum(cede(*c, k)[0] for c in C), k))
            for c in C: i = cede(*c, k)[1]; S[c] = (S[c] if i is None else S[c] & ~(1 << i)) | 1 << k
    return S


@njit("f8[::1](f4[:, :, ::1], i8[:, ::1], i8[:, ::1], f4[:, ::1], f4[:, ::1], b1[::1], f4[:, ::1], f8, f8)", parallel=True, cache=True)
def _reparte(A, S, V, a, W, mar, H, cel, poso):
    """Reparte en su sitio lo que no cabe. A un suelo que le falta a un bloque vecino se le va retirando el permiso hasta cero en el borde, y su peso pasa a los parientes que sí lo tienen: en la línea solo quedan los comunes y los dos bloques dicen lo mismo. V: los suelos que de verdad lleva cada bloque; poso: lo que puede heredar un suelo que no estaba en ese sitio."""
    K, N, _ = A.shape; m = S.shape[0]; fila = np.zeros((N, 2))
    for z in prange(N):
        T = np.empty(K, np.float32); P = np.empty(K, np.float32); O = np.empty(K, np.float32); bz = min(z // 32, m - 1); fz = z - 32 * bz
        for x in range(N):
            bx = min(x // 32, m - 1); fx = x - 32 * bx; s = S[bz, bx]; w = W[z, x]; sm = np.float32(0.)
            for k in range(K): T[k] = max(A[k, z, x], np.float32(0.)); sm += T[k]; P[k] = 1. if s >> k & 1 else 0.
            for dz in range(-1, 2):
                for dx in range(-1, 2):
                    zz, xx = bz + dz, bx + dx
                    if dz == 0 and dx == 0 or zz < 0 or xx < 0 or zz >= m or xx >= m: continue
                    q = s & ~S[zz, xx]
                    if q == 0: continue
                    ez = 0 if dz == 0 else fz if dz < 0 else 32 - fz; ex = 0 if dx == 0 else fx if dx < 0 else 32 - fx; d = np.sqrt(ez * ez + ex * ex) * cel
                    if d >= 1.25 * w: continue
                    for k in range(K):
                        if q >> k & 1: t = d / (w * (.75 + .5 * ((k * .618) % 1.))); t = min(t, 1.); P[k] = min(P[k], t * t * (3 - 2 * t))
            if sm < .02:                                       # sin nada pintado: lo que más abunde de lo permitido
                j = 0
                for k in range(K):
                    if P[k] > P[j]: j = k
                T[j] = 1.; sm = np.float32(1.)
            for k in range(K): O[k] = T[k] * P[k]
            for i in range(K):
                r = T[i] * (1 - P[i])
                if r <= 1e-6: continue
                fila[z, 0] += r / sm; c = 0.
                for j in range(K):
                    if j != i and P[j] > 0: h = a[i, j] * (poso + T[j] / sm) * P[j]; c += h * (max(min((.3 - H[z, x]) / .6, 1.), 1e-6) if mar[j] and not mar[i] else 1.)
                if c <= 1e-30:
                    if V[bz, bx] >> i & 1: O[i] += r; fila[z, 1] += r / sm
                    else:
                        j = -1
                        for k in range(K):
                            if V[bz, bx] >> k & 1 and (j < 0 or a[i, k] > a[i, j]): j = k
                        O[j] += r; fila[z, 1] += r / sm
                    continue
                for j in range(K):
                    if j != i and P[j] > 0: h = a[i, j] * (poso + T[j] / sm) * P[j]; O[j] += r * h * (max(min((.3 - H[z, x]) / .6, 1.), 1e-6) if mar[j] and not mar[i] else 1.) / c
            sm = np.float32(0.)
            for k in range(K): sm += O[k]
            for k in range(K): A[k, z, x] = O[k] / sm
    return np.array([fila[:, 0].sum(), fila[:, 1].sum()])


def frente(W):
    """Lo que entra en el bloque el frente de cada suelo, de 3 a 14 m según el sitio: así el paso de un suelo a otro no dibuja la cuadrícula."""
    n = (W.n // 2 + 1,) * 2; r = rng(W.cfg, "tapiz"); u = noise(n, 4., 60, r, 1.4, 9) + .55 * noise(n, 4., 16, r, .6, 5); return cv2.resize(np.asarray(3.2 + (HONDO / 1.25 - 3.2) * smooth01((u / u.std() + 1.5) / 3.), np.float32), (W.n, W.n))


def reparte(A, S, names, W):
    a, _, mar = parentesco(names); q, roto = _reparte(A, S, S, a, frente(W), mar, np.ascontiguousarray(W.H, np.float32), float(CELL), .03); return q / W.n ** 2, roto / W.n ** 2


def recose(W, nuevos):
    """Mete suelos en unos bloques cuando el mapa ya está pintado: {(bloque z, bloque x): {suelos}}. Si el bloque va lleno, ceden su sitio los que menos se ven de los que no sostienen una esquina, y se deshacen también en los vecinos."""
    names = list(W.surf); K = len(names); tope = min(max(int(W.cfg.suelos), 1), 7); m = (W.n - 1) // B; V = sum(W.surf_keep[k].astype(np.int64) << i for i, k in enumerate(names)); fuera = {}
    for (z, x), ks in nuevos.items():
        c = (slice(z * B, z * B + B + 1), slice(x * B, x * B + B + 1)); q = sorted((_sueltas(V, V[z, x] & ~(1 << i), z, x), float(W.surf[n][c].sum()), i) for i, n in enumerate(names) if V[z, x] >> i & 1 and n not in ks); f = sum(1 << i for *_, i in q[:max(len(q) + len(ks) - tope, 0)])
        for k in ks: V[z, x] |= 1 << names.index(k)
        if f: V[z, x] &= ~f; fuera[z, x] = f
    for i, k in enumerate(names): W.surf_keep[k] = bits(V, i)
    if not fuera: return
    a, _, mar = parentesco(names); F = frente(W); H = np.ascontiguousarray(W.H, np.float32)
    for z, x in fuera:                                         # el bloque y sus ocho vecinos; más allá no llega ningún frente
        b = [max(z - 1, 0), min(z + 2, m), max(x - 1, 0), min(x + 2, m)]; w = (slice(b[0] * B, b[1] * B + 1), slice(b[2] * B, b[3] * B + 1)); s = (slice(b[0], b[1]), slice(b[2], b[3])); g = np.ascontiguousarray
        A = np.stack([W.surf[k][w] for k in names]).astype(np.float32); solo = np.full(V[s].shape, (np.int64(1) << K) - 1); solo[z - b[0], x - b[2]] &= ~fuera[z, x]; _reparte(A, solo, g(V[s]), a, g(F[w]), mar, g(H[w]), float(CELL), 0.)
        for i, k in enumerate(names): W.surf[k][w] = np.rint(A[i] * 255).astype(np.uint8)


def matas(S, names):
    """Cuántos modelos de mata distintos se juntan alrededor de cada bloque, dos bloques a cada lado: es lo que el motor carga a la vez, y pasado el tope de 32 deja especies sin dibujar."""
    from . import suelos
    J = [suelos.modelos(n) for n in names]; o = np.zeros(S.shape, int)
    for t in set().union(*J): o += nd.maximum_filter(np.any([bits(S, i) for i, j in enumerate(J) if t in j], 0), 5)
    return o


def limita_matas(S, names, limite=31):
    """Un modelo de margen en los vecindarios saturados. Mantiene el material y sus pesos.

    El bit de un material solo se apaga para el cálculo de matas. El exportador usa una
    variante con las mismas texturas, sin ClutterConfig, en esos bloques concretos.
    """
    from . import suelos
    antes = matas(S, names)
    usados = S.copy()
    grupos = {}
    for i, n in enumerate(names):
        modelos = suelos.modelos(n)
        if modelos:
            grupos[modelos] = grupos.get(modelos, 0) | 1 << i
    for z, x in np.argwhere(antes > limite):
        area = usados[max(0, z-2):z+3, max(0, x-2):x+3]
        activos = {grupo: mask for grupo, mask in grupos.items() if (area & mask).any()}
        while len(set().union(*activos)) > limite:
            # La menor superficie afectada por cada modelo que se logra liberar.
            def coste(g):
                resto = set().union(*(otro for otro in activos if otro != g))
                ganancia = len(g - resto)
                return (np.count_nonzero(area & activos[g]) / ganancia if ganancia else float("inf"),
                        len(g), activos[g])
            elegido = min(activos, key=coste)
            area &= ~activos.pop(elegido)
    return S ^ usados, antes, matas(usados, names) if (antes > limite).any() else antes


def costuras(W):
    """Tramos de borde de bloque donde el suelo se corta en línea recta: lo que hay en la línea no lo llevan los dos lados. [(clase, x, z, m)]"""
    if not getattr(W, "surf_keep", None): return []
    names = list(W.surf); nada = np.zeros_like(next(iter(W.surf_keep.values()))); K = np.stack([W.surf_keep.get(k, nada) for k in names]); o = []
    for eje in (0, 1):
        L = np.stack([W.surf[k][B:-1:B] if eje == 0 else W.surf[k][:, B:-1:B].T for k in names]); a, b = (K[:, :-1], K[:, 1:]) if eje == 0 else (K[:, :, :-1].transpose(0, 2, 1), K[:, :, 1:].transpose(0, 2, 1)); c = np.repeat(a & b, B, 2); c = np.concatenate([c, c[:, :, -1:]], 2); mal = (L.astype(np.float32) * ~c).sum(0) > .2 * 255
        for i in np.nonzero(mal.any(1))[0]:
            lb, n = nd.label(mal[i])
            for sl, in nd.find_objects(lb):
                if (sl.stop - sl.start) * CELL >= 8: p = ((sl.start + sl.stop - 1) / 2 * CELL, (i + 1) * B * CELL); x, z = p if eje == 0 else p[::-1]; o.append(("suelo cortado en línea recta", round(float(x), 1), round(float(z), 1), round(float((sl.stop - sl.start) * CELL), 1)))
    return o


def bits(S, k): return (S >> k & 1).astype(bool)


# ---------------------------------------------------------------- la frontera entre dos suelos, a un metro por téxel
LADO = 512          # periodo del dibujo (m)
FUERZA = (.6, 1.5, 1.05, 1.45, 2.1, 0.)          # cuánto entra en el de al lado cada familia: la mies sale limpia de su linde, la grava y la roca saltan a trozos; el pavimento, nada
CAE = (0., .45, .4, .9, 1., 0.)          # cuánto se estira su dibujo ladera abajo: la piedra y la tierra ruedan; la hierba y la hojarasca, apenas
PUNTOS = np.concatenate([32 * b + np.arange(64) * 32 / 63 for b in range(4)])          # nodo de cada téxel de una tesela: los dos bloques que se tocan comparten el del borde, como en los mapas oficiales
SEGUIDO = np.arange(256) * 128 / 255          # lo mismo para las normales y la imagen de satélite, que solo lo comparten entre teselas
_b = np.minimum(np.arange(256) * 256 / 255 // 64, 3); A_SEGUIDO = (64 * _b + (np.arange(256) * 256 / 255 - 64 * _b) * 63 / 64).astype(np.float32)          # de téxel de capas a téxel de tesela


@lru_cache(2)
def _telas(semilla):
    """Tres dibujos que casan consigo mismos: matas, grano y grietas."""
    r = np.random.default_rng([semilla, *b"telas"]); n = lambda a: (a - a.mean()) / a.std(); g = lambda *s: (lambda w: n(nd.gaussian_filter(w, s[0], mode="wrap") - nd.gaussian_filter(w, s[1], mode="wrap")))(r.normal(size=(LADO, LADO))); q = lambda a: np.pad(np.clip(n(a), -1.7, 1.7), ((0, LADO), (0, LADO)), mode="wrap").astype(np.float32)
    return q(g(1.1, 2.6) + .9 * g(2.8, 6.5)), q(.8 * g(.7, 1.7) + g(2., 4.8)), q(-np.abs(g(1.5, 4.2)) * 1.3 + .7 * g(.7, 1.6))


@njit("f4[:, :, ::1](f4[:, :, ::1], f4[:, :, ::1], i8[::1], f8[:, ::1], f8[::1], f8[::1], b1[::1], f8[::1], f8[::1], f4[:, ::1], f4[:, ::1], f4[:, ::1])", parallel=True, cache=True)
def _detalla(a, T, tela, of, fu, cae, duro, x, z, gx, gz, paz):
    K, h, w = a.shape; o = a.copy(); L = T.shape[1] // 2
    for i in prange(h):
        for j in range(w):
            M = np.float32(0.); du = 0.; ab = 0.
            for k in range(K):
                M = max(M, a[k, i, j])
                if duro[k]: du += a[k, i, j]
            t = min(max((.95 - M) / .17, 0.), 1.); m = t * t * (3 - 2 * t) * paz[i, j]
            if m <= 0: continue
            s = np.hypot(gx[i, j], gz[i, j]); t = min(max((s - .2) / .45, 0.), 1.); c = t * t * (3 - 2 * t); lx = 4. * c * gx[i, j] / max(s, 1e-6); lz = 4. * c * gz[i, j] / max(s, 1e-6)
            for k in range(K):
                if duro[k] or a[k, i, j] < 1e-5: continue
                v = 0.
                for q in range(-2, 3):
                    px = (x[j] + of[k, 0] + .5 * q * cae[k] * lx) % L; pz = (z[i] + of[k, 1] + .5 * q * cae[k] * lz) % L; x0 = int(px); z0 = int(pz); fx = px - x0; fz = pz - z0; Q = T[tela[k]]
                    v += (Q[z0, x0] * (1 - fx) + Q[z0, x0 + 1] * fx) * (1 - fz) + (Q[z0 + 1, x0] * (1 - fx) + Q[z0 + 1, x0 + 1] * fx) * fz
                o[k, i, j] = a[k, i, j] * np.exp(fu[k] * m * v / 5 * (1 + .6 * c * cae[k])); ab += o[k, i, j]
            if ab > 1e-6:
                for k in range(K):
                    if not duro[k] and a[k, i, j] >= 1e-5: o[k, i, j] *= (1 - du) / ab
    return o


def detalle(names, cfg):
    """Donde dos suelos se mezclan, cada uno gana unas manchas y pierde otras según su propio dibujo, sin tocar lo que ya era de uno solo ni lo pavimentado. Devuelve la función que lo aplica a una tesela: (pesos, tesela x, tesela z, pendiente x, pendiente z, dónde sí)."""
    f = [familia(k) for k in names]; sem = int(cfg.seed) % 2 ** 31; T = np.stack(_telas(sem)); tela = np.array([2 if i == 4 else 1 if i in (1, 3) else 0 for i in f], np.int64); of = np.array([np.random.default_rng([sem, *k.encode()]).integers(0, LADO, 2) for k in names], float)
    fu = np.array([.7 if "SeaBed" in k else FUERZA[i] for k, i in zip(names, f)]); cae = np.array([CAE[i] for i in f]); duro = np.array([i == 5 for i in f]); p = PUNTOS * CELL; g = lambda a: np.ascontiguousarray(a, np.float32)
    return lambda a, tx, tz, gx, gz, paz: _detalla(g(a), T, tela, of, fu, cae, duro, p + tx * 256 % LADO, p + tz * 256 % LADO, g(gx), g(gz), g(paz))
