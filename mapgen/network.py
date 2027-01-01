"""Poblamiento y red viaria: núcleos, rutas de coste mínimo sensibles a la rampa, calles y explanación."""
import copy
from dataclasses import replace

import cv2
import numpy as np
from numba import njit
from scipy import ndimage as nd
from scipy.linalg import solveh_banded
from scipy.spatial import Delaunay, cKDTree

from .core import CELL, CIVILES, Line, NoCabe, abre, azar, bil, calca, sentido, near, noise, par, radio, resample, rifa, rng, slope_deg, smooth01, suerte, tangents, pega
from . import caracter, costa, cruces, encuentros, ferro, poblados, vivo
from .terrain import _stamp

# clase: rampa tolerada, semiancho explanado, rampa máxima del perfil, radio mínimo, inclinación del talud
SPEC = {"asfalto": (.045, 3.6, .12, 45, .62), "tierra": (.075, 2.1, .20, 26, .70), "pista forestal": (.10, 2.0, .20, 22, .75), "calle": (.06, 2.3, .16, 18, .55), "sendero": (.17, .8, .36, 14, .9)}

RAMPA = {"asfalto": .24, "calle": .24, "tierra": .34, "pista forestal": .38}          # lo más empinado que se admite cuando no hay otra traza


@njit(cache=True)
def _route(h, extra, disc, src, dst, c, g0, gmax):
    """Dijkstra con 16 direcciones; el coste depende de la rampa real de cada paso, no de la pendiente del terreno."""
    ny, nx = h.shape; N = ny * nx; D = np.full(N, 1e18); P = np.full(N, -1, np.int64); m = 0
    hk = np.empty(N * 6, np.float64); hv = np.empty(N * 6, np.int64); D[src] = 0; hk[0] = 0.; hv[0] = src; m = 1
    off = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (-2, -1), (-2, 1), (2, -1), (2, 1))
    while m > 0:
        d, u = hk[0], hv[0]; m -= 1; k = hk[m]; v = hv[m]; j = 0
        while True:
            a = 2 * j + 1
            if a >= m: break
            if a + 1 < m and hk[a + 1] < hk[a]: a += 1
            if hk[a] >= k: break
            hk[j] = hk[a]; hv[j] = hv[a]; j = a
        hk[j] = k; hv[j] = v
        if d > D[u]: continue
        if u == dst: break
        y, x = u // nx, u % nx
        for dy, dx in off:
            q, r = y + dy, x + dx
            if 0 <= q < ny and 0 <= r < nx:
                L = c * np.sqrt(dy * dy + dx * dx); g = abs(h[q, r] - h[y, x]) / L; w = 1 + (g / g0) ** 2
                if g > gmax: w += 40 * (g - gmax) / gmax
                i = q * nx + r; e = d + L * (w + extra[q, r]) * min(disc[q, r], disc[y, x])
                if e < D[i] and m < N * 6 - 1:
                    D[i] = e; P[i] = u; j = m; m += 1
                    while j > 0 and hk[(j - 1) // 2] > e:
                        hk[j] = hk[(j - 1) // 2]; hv[j] = hv[(j - 1) // 2]; j = (j - 1) // 2
                    hk[j] = e; hv[j] = i
    path = [dst]
    while path[-1] != src and P[path[-1]] >= 0: path.append(P[path[-1]])
    return np.array(path[::-1])


RUMBO = np.array([(0, 1), (1, 2), (1, 1), (2, 1), (1, 0), (2, -1), (1, -1), (1, -2), (0, -1), (-1, -2), (-1, -1), (-2, -1), (-1, 0), (-2, 1), (-1, 1), (-1, 2)], np.int64)          # (fila, columna), en orden de ángulo
VIRAJE = {"asfalto": (2, 6.), "tierra": (2, 3.), "pista forestal": (3, 2.), "calle": (3, 3.)}          # giro máximo entre pasos (en dieciseisavos de vuelta) y coste de girar


@njit(cache=True)
def _ruta(h, extra, disc, src, dst, c, g0, gmax, k, tmax, tw, por):
    """Dijkstra con rumbo: cada paso mide 16-36 m y solo puede girar tmax rumbos, así que las revueltas que propone caben de verdad en el terreno.
    por: puentes posibles, filas (y0, x0, y1, x1, rumbo, coste) en celdas. Devuelve los nudos del camino, de src a dst."""
    ny, nx = h.shape; sy, sx = src // nx, src % nx; oy, ox = sy % k, sx % k; my, mx = (ny - 1 - oy) // k + 1, (nx - 1 - ox) // k + 1; ty = min(max(int(np.rint((dst // nx - oy) / k)), 0), my - 1); tx = min(max(int(np.rint((dst % nx - ox) / k)), 0), mx - 1)
    N = my * mx * 16; D = np.full(N, 1e18); P = np.full(N, -1, np.int64); cap = N * 3 + 64; hk = np.empty(cap); hv = np.empty(cap, np.int64); m = 0; s0 = ((sy - oy) // k * mx + (sx - ox) // k) * 16; goal = ty * mx + tx; end = -1; done = np.zeros(N, np.bool_)
    ini = np.full(my * mx, -1, np.int64)
    for q in range(len(por)): i = int(por[q, 0]) * mx + int(por[q, 1]); por[q, 6] = ini[i]; ini[i] = q
    for a in range(16): D[s0 + a] = 0.; hk[m] = 0.; hv[m] = s0 + a; m += 1
    while m > 0:
        d, u = hk[0], hv[0]; m -= 1; kk = hk[m]; v = hv[m]; j = 0
        while True:
            a = 2 * j + 1
            if a >= m: break
            if a + 1 < m and hk[a + 1] < hk[a]: a += 1
            if hk[a] >= kk: break
            hk[j] = hk[a]; hv[j] = hv[a]; j = a
        hk[j] = kk; hv[j] = v
        if done[u]: continue
        done[u] = True; cel = u // 16; a0 = u % 16
        if cel == goal: end = u; break
        iy, ix = cel // mx, cel % mx; y, x = iy * k + oy, ix * k + ox; q = ini[cel]
        for w in range(-tmax, tmax + 1 + (0 if q < 0 else 99)):
            if w <= tmax:
                a = (a0 + w) % 16; dy, dx = RUMBO[a]; jy, jx = iy + dy, ix + dx
                if not (0 <= jy < my and 0 <= jx < mx): continue
                i = (jy * mx + jx) * 16 + a
                if done[i]: continue
                L = c * np.sqrt(dy * dy + dx * dx); e = d + tw * w * w * min(disc[y, x], 1.)
                for s in range(k):
                    y0, x0, y1, x1 = y + dy * s, x + dx * s, y + dy * (s + 1), x + dx * (s + 1); g = abs(h[y1, x1] - h[y0, x0]) / L; f = 1 + (g / g0) ** 2
                    if g > gmax: f += 40 * (g - gmax) / gmax
                    e += L * (f + extra[y1, x1]) * min(disc[y1, x1], disc[y0, x0])
            else:
                if q < 0: break
                a = int(por[q, 4]); t = abs(a - a0); t = min(t, 16 - t); i = (int(por[q, 2]) * mx + int(por[q, 3])) * 16 + a; e = d + por[q, 5] + tw * t * t; q = int(por[q, 6])
                if t > tmax or done[i]: continue
            if e < D[i] and m < cap - 1:
                D[i] = e; P[i] = u; j = m; m += 1
                while j > 0 and hk[(j - 1) // 2] > e:
                    hk[j] = hk[(j - 1) // 2]; hv[j] = hv[(j - 1) // 2]; j = (j - 1) // 2
                hk[j] = e; hv[j] = i
    out = [dst]
    if end >= 0:
        while end >= 0: cel = end // 16; out.append((cel // mx * k + oy) * nx + cel % mx * k + ox); end = P[end]
    return np.array(out[::-1])


TOPE = {"asfalto": 7., "tierra": 5., "calle": 4., "pista forestal": 4.5, "sendero": 2.5}          # desmonte o terraplén máximo en el eje, en metros


@njit(cache=True)
def _rasante(z, st):
    """Rasante de obra mínima: la media de las dos envolventes que no rebasan la rampa st por paso. Devuelve también la obra que exige."""
    n = len(z); U = z.copy(); L = z.copy()
    for i in range(1, n): U[i] = max(U[i], U[i - 1] - st); L[i] = min(L[i], L[i - 1] + st)
    for i in range(n - 2, -1, -1): U[i] = max(U[i], U[i + 1] - st); L[i] = min(L[i], L[i + 1] + st)
    return (U + L) / 2, np.max(U - L) / 2


@njit("Tuple((i8, f8))(f8[:, :], f8, f8)", cache=True)
def _cerca(p, x, z):
    """El punto de una vía más próximo a (x, z): su número y el cuadrado de la distancia."""
    j, m = 0, np.inf
    for i in range(p.shape[0]):
        d = (p[i, 0] - x) ** 2 + (p[i, 1] - z) ** 2
        if d < m: j, m = i, d
    return j, m


def _lejos(u, antes=None, k=60):
    """Metros a la vía más próxima en la rejilla de 8 m, contados bien hasta k casillas; de ahí en adelante basta con saber que es lejos. Entre una vía nueva y la siguiente solo se rehace el trozo que ha cambiado."""
    if antes is None: return u, nd.distance_transform_edt(u) * 8.
    c = np.argwhere(u != antes[0]); d = antes[1]
    if not len(c): return u, d
    n = np.array(u.shape); a, b = np.maximum(c.min(0) - k, 0), np.minimum(c.max(0) + k + 1, n); A, B = np.maximum(a - k, 0), np.minimum(b + k, n); v = u[A[0]:B[0], A[1]:B[1]]; e = np.full(v.shape, 1e9) if v.all() else nd.distance_transform_edt(v) * 8.
    d[a[0]:b[0], a[1]:b[1]] = e[a[0] - A[0]:b[0] - A[0], a[1] - A[1]:b[1] - A[1]]; return u, d


class Net:
    c = 8.

    def __init__(self, W):
        self.W = W; k = int(self.c / CELL); self.h = nd.gaussian_filter(W.H, 2)[::k, ::k].astype(np.float64); self.k = k
        rd = W.river_d[::k, ::k]; T = W.H[::k, ::k]; tpi = T - nd.gaussian_filter(T, 250 / self.c)
        self.extra = np.where(T < 1.2, 400., 0) + np.where(nd.distance_transform_edt(T < .3) * self.c > 40., 3000., 0) + np.where(rd < 22, 4.5, 0) + .5 * smooth01(tpi / 25) + .9 * smooth01((slope_deg(self.h, self.c) - 24) / 14); W.sites = cruces.sites(W) + cruces.brazos(W) + (W.via["pasos"] if W.via else []); self.extra, self.h, _ = cruces.band(W, W.sites, self.c, self.h, self.extra)
        self.disc = np.ones(self.h.shape); self.used = np.zeros(self.h.shape, bool); self.fail = set(); self.montas = []; self.tajos = []; self.cinta = self.guion = self.gemelo = None; self.cortes = []; self.firme = False          # con la red principal ya firme, solo deja marca la vía que se da de alta

    def id(self, p):
        n = self.h.shape[0]; q = np.clip(np.rint(np.asarray(p) / self.c).astype(int), 0, n - 1); return int(q[1] * n + q[0])

    def route(self, a, b, kind, tag="", main=False, minlen=40):
        """Traza a→b aprovechando la red existente; devuelve solo los tramos nuevos, unidos en T."""
        z = self.extra.ravel(); shut = {}; best = (1e9, [], None); vuelta = False
        for _ in range(5):                                         # si un cruce no admite un acceso decente, se busca otro sitio
            self.fail = set(); ij = self.path([b, a], kind)[::-1] if vuelta else self.path([a, b], kind); out = self.tract(ij, kind, tag, main, minlen, False) if len(ij) >= 3 else []; o = max((L.obra for L in out), default=1e8)
            if main and not out and len(ij) >= 3 and not vuelta and not self.fail: vuelta = True; continue          # una vía principal que de ida pide zanja se traza también de vuelta: las curvas entran por otro lado
            if o < best[0]: best = (o, out, ij)
            new = [i for i in self.fail if i not in shut and not self.W.sites[i]["used"]]
            if not new: break
            for i in new: q = self.W.sites[i]["cells"]; shut[i] = (q, z[q].copy()); z[q] += 6000.
        for q, v in reversed(list(shut.values())): z[q] = v
        if best[1] and not self.firme: self.marca(best[2], best[1], kind)          # lo que se descarta no deja huella: una ruta fantasma engañaría a las siguientes
        return best[1]

    def enlace(self, a, b, kind, own, rest):
        """Un solo trazo desde las vías propias (own) hasta las ajenas (rest), cruce incluido: de la ruta solo se hace lo que falta. Si el puente elegido no admite accesos, se prueba el siguiente."""
        z = self.extra.ravel(); shut = {}; K = None; N = self.h.shape[0]
        for _ in range(7):
            self.fail = set(); ij = self.path([a, b], kind)
            if len(ij) < 3: break
            q = np.c_[ij % N, ij // N] * self.c; f = np.nonzero(rest.query(q)[0] < 9.)[0]; f = int(f[0]) if len(f) else len(q) - 1; e = np.nonzero(own.query(q[:f + 1])[0] < 9.)[0]; e = int(e[-1]) if len(e) else 0; q = np.vstack([own.data[own.query(q[e])[1]], q[e + 1:f], rest.data[rest.query(q[f])[1]]])
            K = self.finish(q, kind, tag="enlace") if np.linalg.norm(q[0] - q[-1]) > 12 else None; new = [i for i in self.fail if i not in shut and not self.W.sites[i]["used"]]
            if K is not None or not new: break
            for i in new: q = self.W.sites[i]["cells"]; shut[i] = (q, z[q].copy()); z[q] += 6000.
        for q, v in reversed(list(shut.values())): z[q] = v
        return K

    def path(self, stops, kind):
        """Celdas del camino más barato que pasa por varios puntos; se busca en una ventana, no en todo el mapa."""
        g0, _, gm, _, _ = SPEC[kind]; n = self.h.shape[0]; out = []
        for a, b in zip(stops, stops[1:]):
            q = np.clip(np.rint(np.array([a, b]) / self.c).astype(int), 0, n - 1); m = 40 + int(np.linalg.norm(q[1] - q[0]) * .5); lo = np.maximum(q.min(0) - m, 0); hi = np.minimum(q.max(0) + m + 1, n); w = (slice(lo[1], hi[1]), slice(lo[0], hi[0])); nx = hi[0] - lo[0]; f = lambda p: int((p[1] - lo[1]) * nx + p[0] - lo[0])
            A = [np.ascontiguousarray(x[w]) for x in (self.h, self.extra, self.disc)]; ij = self.giro(A, lo, f(q[0]), f(q[1]), kind) if kind in VIRAJE else (); ij = ij if len(ij) > 2 else _route(*A, f(q[0]), f(q[1]), self.c, g0, gm); ij = (ij // nx + lo[1]) * n + ij % nx + lo[0]; out += list(ij if not out else ij[1:])
        return np.array(out)

    def giro(self, A, lo, a, b, kind, k=2):
        """Camino con radio de giro. Los ríos están cerrados en la malla; cada sitio de puente es un salto recto de orilla a orilla."""
        h, ex, di = A; ny, nx = h.shape; n = self.h.shape[0]; o = np.array([a % nx % k, a // nx % k]); M = np.array([(nx - 1 - o[0]) // k, (ny - 1 - o[1]) // k]); R = []; ang = np.arctan2(RUMBO[:, 0], RUMBO[:, 1]); z = self.extra.ravel(); dz = self.disc.ravel()
        for s in self.W.sites:
            u = s["cells"]
            if s["used"] is None or z[u].max() >= 5000: continue
            p = np.array([s["c"] - s["n"] * (s["w"] + 26.), s["c"] + s["n"] * (s["w"] + 26.)]) / self.c - lo; q = np.rint((p - o) / k).astype(int)
            if (q < 0).any() or (q > M).any(): continue
            g = q * k + o
            if ex[g[:, 1], g[:, 0]].max() > 300: continue
            L = np.linalg.norm(p[1] - p[0]) * self.c; co = L * (1 + float(z[u].mean())) * float(np.median(dz[u])); t = np.arctan2(s["n"][1], s["n"][0])
            for i, j, r in ((0, 1, t), (1, 0, t + np.pi)): R.append((q[i, 1], q[i, 0], q[j, 1], q[j, 0], int(np.argmin(np.abs(np.angle(np.exp(1j * (ang - r)))))), co, -1))
        g0, _, gm, _, _ = SPEC[kind]; P = _ruta(h, ex, di, a, b, self.c, g0, gm, k, *VIRAJE[kind], np.array(R, float).reshape(-1, 7)); out = []
        for i, j in zip(P, P[1:]):                                 # de nudos a celdas seguidas
            d = max(abs(j // nx - i // nx), abs(j % nx - i % nx)); s = np.arange(max(d, 1)) / max(d, 1); out += list(np.rint(i // nx + (j // nx - i // nx) * s).astype(int) * nx + np.rint(i % nx + (j % nx - i % nx) * s).astype(int))
        return np.array(out + [b]) if len(P) > 2 else ()

    def tract(self, ij, kind, tag="", main=False, minlen=40, marca=True):
        n = self.h.shape[0]
        z, x = ij // n, ij % n; new = ~self.used[z, x]; new = nd.binary_closing(new, iterations=2) | new; out = []; lab, m = nd.label(new)
        for s in range(1, m + 1):
            w = np.nonzero(lab == s)[0]; w = np.arange(max(0, w[0] - 1), min(len(ij), w[-1] + 2)); p = np.c_[x[w], z[w]] * self.c
            for end in (0, -1):                                    # prolonga hasta tocar la red
                q = None if self.puerta(p[end], tag) else self.snap(p[end], R=48., libre=tag not in ACCESOS)
                if q and q[0] > 1:
                    e = q[1].p[q[2]][None]; p = np.vstack([e, p]) if end == 0 else np.vstack([p, e])
            L = self.finish(p, kind, tag, main)
            if L is None or len(L.p) * 5 < minlen or L.obra > (TOPE[kind] if not main else 8.5 if kind == "asfalto" else 12.): continue          # un camino que pide zanja no se hace: se busca otro sitio
            if self.W.roads:
                d = cKDTree(np.vstack([e.p for e in self.W.roads])).query(L.p)[0]
                if np.mean((d[4:-4] if tag in ACCESOS and len(d) > 12 else d) < 18) > .4 and len(L.p) * 5 < 260 and not (tag in ACCESOS and len(L.p) * 5 < 95): continue          # el ramal corto a una puerta no va en paralelo: es que está cerca
            out.append(L)
        if marca and not self.firme: self.marca(ij, out, kind)
        return out

    def remarca(self):
        """Vuelve a marcar por dónde hay vía, mirando solo las que existen. Un tramo recortado que dejara su rastro haría creer a la ruta siguiente que por ahí ya se pasa."""
        self.used[:] = False; self.disc[:] = 1.; self.firme = True
        for k in sorted({L.kind for L in self.W.roads}): self.marca(np.zeros(0, int), [L for L in self.W.roads if L.kind == k], k)

    def marca(self, ij, out, kind):
        """La ruta usada atrae a las siguientes: se aprovecha antes que abrir otra al lado."""
        n = self.h.shape[0]; z, x = ij // n, ij % n; d = {"asfalto": .30, "tierra": .42, "calle": .5}.get(kind, .55); q = np.zeros((n, n), bool); q[z, x] = True
        for L in out: u = np.clip(np.rint(L.p / self.c).astype(int), 0, n - 1); q[u[:, 1], u[:, 0]] = True
        q = cv2.dilate(q.view(np.uint8), np.ones((5, 5), np.uint8)) > 0; self.used |= q; self.disc[q] = np.minimum(self.disc[q], d)

    def puerta(self, q, tag):
        """¿Es este cabo la puerta de una instalación? Entonces muere en ella, por cerca que pase otra vía."""
        return tag in ACCESOS and any(np.linalg.norm(q - c) < 1.5 * self.c for c, _ in getattr(self.W, "cabos", []))

    def snap(self, q, skip=None, R=26., libre=False):
        """Punto de la red existente al que se une un extremo; con «libre», nunca dentro del claro de una instalación militar."""
        b = None; v = getattr(self.W, "veto", None) if libre else None
        for L in self.W.roads:
            if L is skip: continue
            i, e = _cerca(np.asarray(L.p, np.float64), float(q[0]), float(q[1]))                     # casi todas pasan lejos: se descartan sin más cuentas
            if e >= R * R: continue
            if v is not None: d = np.where(near(v, L.p), 1e9, ((L.p - q) ** 2).sum(1)); i = int(np.argmin(d)); e = d[i]
            if e < R * R and (b is None or e < b[0]): b = (e, L, i)
        return b

    def cuesta(self, p):
        """Cotas del terreno a lo largo de un trazo; sobre un puente, la línea entre estribos."""
        z = np.maximum(bil(self.W.H, p).astype(float), 1.6); o = np.zeros(len(p), bool)
        for i in cruces.pick(self.W.sites, p): s = self.W.sites[i[0]]; o |= np.linalg.norm(p - s["c"], axis=1) < s["w"] + 9
        if o.any() and not o.all(): z[o] = np.interp(np.nonzero(o)[0], np.nonzero(~o)[0], z[~o])
        return nd.gaussian_filter1d(z, 1.5, mode="nearest")

    def apuro(self, p, kind):
        """Obra que añaden las cotas obligadas: la vía a la que se une por cada cabo y los tableros. Un puente al pie de una cuesta corta no tiene entrada."""
        k = []
        for e in (0, len(p) - 1):
            b = self.snap(p[e], None, 7.)
            if b and b[1].h is not None and len(b[1].h) == len(b[1].p): k.append((e, float(b[1].h[b[2]])))
        for i, j, _ in cruces.pick(self.W.sites, p):
            s = self.W.sites[i]; m = s["w"] + 9; z = cruces.prevista(self.W, s); q = int(m // 5) + 1; k += [(max(j - q, 0), z), (min(j + q, len(p) - 1), z)]
        k.sort(); return max([abs(b[1] - a[1]) - SPEC[kind][2] * 1.5 * 5 * (b[0] - a[0]) for a, b in zip(k, k[1:])], default=0.)

    def vado(self, p):
        """Metros de relleno que pide un trazo sobre el mar: por fondo y por largo. Una escollera corta en aguas someras vale; un dique de lado a lado de la ría, no."""
        z = bil(self.W.H, p); o = np.ones(len(p), bool)
        for i in cruces.pick(self.W.sites, p): s = self.W.sites[i[0]]; o &= np.linalg.norm(p - s["c"], axis=1) > s["w"] + 9
        m = o & (z < .3); l, k = nd.label(m & (z < -.05))
        if k and np.bincount(l)[1:].max() * 5. > 90.: return 99.          # por mar abierto no se tiende una carretera: o hay un paso con puente, o no se va
        return max(1.6 - float(z[m].min()), (m.sum() * 5. - 40) / 12) if m.any() else 0.

    def ladera(self, p, kind, fixed):
        """Arrima el trazo a la curva de nivel: donde la rasante pediría zanja o terraplén, la vía se corre de lado hasta que el terreno esté a su cota."""
        st = SPEC[kind][2] * 4.5
        for _ in range(45):
            z = self.cuesta(p); h, o = _rasante(z, st); e = h - z
            if o < TOPE[kind] * .4 or len(p) < 8: break
            t = tangents(p); n = np.c_[-t[:, 1], t[:, 0]]; g = (bil(self.W.H, p + n * 4) - bil(self.W.H, p - n * 4)) / 8.; d = np.clip(e * g / (g * g + .03), -3., 3.); w = smooth01((np.minimum(np.arange(len(p)), np.arange(len(p))[::-1]) - 1) / 5.)
            for c in fixed: w = w * smooth01((np.linalg.norm(p - c, axis=1) - 26) / 24)
            p = p + n * (nd.gaussian_filter1d(d, 2., mode="nearest") * w * .7)[:, None]; q = np.c_[nd.gaussian_filter1d(p[:, 0], .9, mode="nearest"), nd.gaussian_filter1d(p[:, 1], .9, mode="nearest")]; p = resample(p + (q - p) * w[:, None], 5)
        return p

    def finish(self, p, kind, tag="", main=False, suelto=False):
        """Del camino por celdas al trazo de la vía. En ladera se suaviza lo justo para no perder las revueltas que evitan la zanja."""
        best = None; f0 = set(self.fail); F = set()
        for f in (1., .5, .25):
            self.fail = set(); K = self._finish(p, kind, tag, main, f, suelto); F |= self.fail
            if K is None: continue
            z, o = _rasante(self.cuesta(K.p), SPEC[kind][2] * 5); far = np.min([np.linalg.norm(K.p - self.W.sites[i[0]]["c"], axis=1) - self.W.sites[i[0]]["w"] for i in cruces.pick(self.W.sites, K.p)] or [np.full(len(K.p), 99.)], 0) > 14; m = far & (z > 2.); u = np.abs(z - bil(self.W.nat, K.p))[m].max() if m.any() else 0.
            K.obra = max(float(o), self.vado(K.p), float(u) - 5.)          # lo que ya movió la vía a la que se une también cuenta
            if (x_ := self.apuro(K.p, kind)) > .5: K.obra = max(K.obra, TOPE[kind] + x_)
            if best is None or K.obra < best.obra * .85: best = K
            if best.obra <= TOPE[kind] * .8: break
        if best is not None: F = {i for i, _, _ in cruces.pick(self.W.sites, best.p)} if best.obra > TOPE[kind] else set()          # si la entrada al puente pide zanja, se probará otro paso
        self.fail = f0 | F
        return best

    def _finish(self, p, kind, tag, main, f, suelto=False):
        rad = SPEC[kind][3]; e = p[[0, -1]].astype(float).copy(); m0 = min(10 if f == 1. else 6, max(1.5, float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) / 5)); p = resample(p, m0); s = max(1.6, rad / 14) if f == 1. else max(1.6, rad / 14) * f * 10 / m0
        if len(p) < 4: return None
        for _ in range(2):
            p = np.c_[nd.gaussian_filter1d(p[:, 0], s, mode="nearest"), nd.gaussian_filter1d(p[:, 1], s, mode="nearest")]
            w = np.exp(-np.arange(len(p)) / 3.)[:, None]; p = p + w * (e[0] - p[0]) + w[::-1] * (e[1] - p[-1])
        p = self.shy(resample(p, 10), {"asfalto": 21., "tierra": 17.}.get(kind, 14.), self.obras() if tag not in ACCESOS else None); x = cruces.straighten(self.W, self.W.sites, p, kind)
        if x is None: self.fail |= {i for i, _, _ in cruces.pick(self.W.sites, p)}; return None
        p = x[0]
        for end in (0, -1):                                        # acomete en ángulo recto a la vía que encuentra
            b = None if suelto or self.puerta(p[end], tag) else self.snap(p[end], libre=tag not in ACCESOS)          # suelto: es un pedazo de otra vía, no llega a ningún cruce
            if b:
                L, i = b[1], b[2]; t = tangents(L.p)[i]; k = min(5, len(p) // 2); v = getattr(self.W, "veto", None)
                if (i < 3 or i > len(L.p) - 4) and not (v is not None and tag not in ACCESOS and near(v, L.p[None, 0 if i < 3 else -1])[0]): e_ = L.p[0 if i < 3 else -1]; w = np.exp(-np.arange(len(p)) / 3.)[:, None]; p = p + (w if end == 0 else w[::-1]) * (e_ - p[end]); continue
                inner = p[k] if end == 0 else p[-1 - k]; v = inner - L.p[i]; nrm = np.array([-t[1], t[0]]); nrm *= np.sign(v @ nrm) or 1
                a = np.arange(k)[:, None] / k; D = np.linalg.norm(v); cur = L.p[i] * (1 - a) ** 2 + 2 * a * (1 - a) * (L.p[i] + nrm * D * .55) + a ** 2 * inner
                if end == 0: p = np.vstack([cur, p[k:]])
                else: p = np.vstack([p[:-k], cur[::-1]])
        fx = [self.W.sites[i]["c"] for i in cruces.crossing(self.W.sites, p)]; p = supple(resample(p, 5), kind, fx, f)
        if len(p) > 7 and _rasante(self.cuesta(p), SPEC[kind][2] * 5)[1] > TOPE[kind] * .5: p = supple(self.ladera(p, kind, fx), kind, fx, f)
        p = horquilla(p, kind, fx); m = (self.W.n - 1) * CELL; p = p[(p >= 0).all(1) & (p <= m).all(1)]
        if len(p) >= 4 and self.wet(p, kind): self.fail |= {i for i, _, _ in cruces.pick(self.W.sites, p)}; return None
        return Line(kind, p, main=main, tag=tag) if len(p) >= 4 else None

    def obras(self):
        """Metros hasta la gran instalación más próxima, negativos dentro; nada si el mapa no tiene ninguna."""
        R = getattr(self.W, "reservas", None) or []; k = tuple(id(F) for F in R)
        if k and getattr(self, "_obras", (None,))[0] != k:
            from . import militar
            m = np.zeros(self.W.H.shape, bool)
            for F in R: m |= militar.mancha(self.W, F["todo"])
            self._obras = k, (cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)) * CELL
        return self._obras[1] if k else None

    def shy(self, p, m, obras=None):
        """El río se cruza de frente; en paralelo se le guarda distancia. Al recinto de una gran instalación, también: entre los dos, la vía va por medio."""
        rd = self.W.river_d; f = (lambda q: np.minimum(bil(rd, q), 90.)) if obras is None else (lambda q: np.minimum(np.minimum(bil(rd, q), bil(obras, q) + 4.), 90.)); p = p.copy()
        if f(p).min() > m or len(p) < 6: return p
        w0 = np.clip(np.minimum(np.arange(len(p)), np.arange(len(p))[::-1]) / 4., 0, 1)
        for _ in range(60):
            d = f(p); g = np.c_[f(p + [2., 0]) - f(p - [2., 0]), f(p + [0, 2.]) - f(p - [0, 2.])]; ln = np.linalg.norm(g, axis=1); g = g / np.maximum(ln, 1e-6)[:, None]; t = tangents(p); c = np.abs(t[:, 0] * g[:, 1] - t[:, 1] * g[:, 0]); c = nd.gaussian_filter1d(c, 1.5); s = np.clip(m - d, 0, 5) * smooth01((c - .5) / .3) * w0 * (ln > .5)
            if s.max() < .3: break
            s = nd.gaussian_filter1d(s, 1.); p = p + g * (s * .5)[:, None]; q = np.c_[nd.gaussian_filter1d(p[:, 0], .8, mode="nearest"), nd.gaussian_filter1d(p[:, 1], .8, mode="nearest")]; p = p + (q - p) * w0[:, None]
        return p

    def wet(self, p, kind=""):
        """¿Pisa el agua fuera de un puente? Un sendero puede bajar hasta la orilla y acabar en ella; lo que no puede es seguir por el otro lado."""
        o = np.ones(len(p), bool)
        for i in cruces.crossing(self.W.sites, p): s = self.W.sites[i]; o &= np.linalg.norm(p - s["c"], axis=1) > s["w"] + 6
        if kind == "sendero": return bool(len(cruces.vadea(cruces.agua(self.W, p), ~o)))
        return bool((cruces.agua(self.W, p)[o] < 6.5).any()) if o.any() else False

    def torcido(self, L):
        """Un camino de labor que vuelve pegado a sí mismo o que pasa por dentro de una cantera no se da de alta: quien lo pidió prueba otro."""
        if L.main or L.tag not in SERVICIO: return False
        return ida_y_vuelta(L.p, 1.7 * SPEC[L.kind][1] + 1.) is not None or any(np.linalg.norm(L.p - c, axis=1).min() < R for c, R in self.tajos)

    def malpuente(self, L, P):
        """¿Nace la vía en mitad de un puente ajeno, o estrena uno cuyo tablero no queda a la altura de la calle que ya pasa por su boca?"""
        W = self.W; pasa = {i for p in P for i in cruces.crossing(W.sites, p, L.kind)}; ancho = 2.8 if L.kind != "sendero" else .6
        for i, s in enumerate(W.sites):
            if "via" in s: continue
            v = np.array([-s["n"][1], s["n"][0]])
            if i in pasa and min((float(np.abs((p - s["c"]) @ v)[np.abs((p - s["c"]) @ s["n"]) < s["w"] + 3.].max(initial=0.)) for p in P if np.linalg.norm(p - s["c"], axis=1).min() < 4.2), default=0.) > ancho: return True          # entra torcida: se saldría del tablero
            if s["used"] and s.get("pieza"):
                l = s["pieza"][1] * s["pieza"][3] / 2; q = np.vstack([p[[0, -1]] for p in P]) - s["c"]
                if i not in pasa and ((np.abs(q @ s["n"]) < l + 3.) & (np.abs(q @ v) < 7.)).any(): return True
            elif i in pasa:
                nueva = s.get("pieza") is None; y = cruces.deck(W, s, L.kind); l = s["pieza"][1] * s["pieza"][3] / 2; mal = False
                for M in W.roads:
                    if M is L or "sendero" in (M.kind, L.kind) or M.h is None: continue
                    q = M.p - s["c"]; b = (np.abs(q @ s["n"]) > l - 1.) & (np.abs(q @ s["n"]) < l + 4.5 + SPEC[M.kind][1]) & (np.abs(q @ v) < 7.); mal |= bool((np.abs(np.asarray(M.h)[b] - y) > .35).any())
                if nueva: s["pieza"] = None
                if mal: return True
        return False

    def add(self, Ls):
        """Da de alta vías nuevas. Lo que iría encima de otra se quita y se une por el lateral; devuelve lo que queda."""
        out = []; v = getattr(self.W, "recinto", None)
        if self.cinta is not None: self.cinta.append((calco(Ls), [[self.junta(L.p[e]) for e in (0, -1)] for L in Ls]))
        if v is not None and any(near(v, L.p).sum() > 1 for L in Ls): return []          # por dentro de una instalación no pasa nadie: quien quiera llegar, que la rodee
        if any(self.torcido(L) for L in Ls): return []
        for L in Ls:
            hw = lambda q: SPEC[q.kind][1]; ok = lambda c: near(self.W.river_d, c).min() > 9 and (c > 6).all() and (c < self.W.cfg.size - 6).all(); br = [s["c"] for s in self.W.sites if np.linalg.norm(L.p - s["c"], axis=1).min() < 6]; P, low = encuentros.aplica(L, self.W.roads, hw, ok, br, self.montas)
            if not P or not L.main and (self.malpuente(L, P) or not self.wet(L.p, L.kind) and any(self.wet(p, L.kind) for p in P)): continue          # si al unirla por el lateral se sale de su puente, no vale
            if not L.main and any(not self.wet(M.p, M.kind) and any(self.wet(q, M.kind) for q in Q) for M, Q in low): continue          # ni si obliga a otra a meterse en el agua para cederle el paso
            fin = L.p[-1].copy(); K = min(range(len(P)), key=lambda i: np.linalg.norm(P[i] - fin, axis=1).min()); N = [Line(L.kind, p, main=L.main, tag=L.tag) for i, p in enumerate(P) if i != K]; L.p = P[K]; self._add([L] + N); out += N + [L]
            for M, Q in low:                                    # la menor cede el paso: se corta y se vuelve a unir por el costado
                self.W.roads = [q for q in self.W.roads if q is not M]
                if not Q: continue
                fin = M.p[-1].copy(); K = min(range(len(Q)), key=lambda i: np.linalg.norm(Q[i] - fin, axis=1).min()); N = [Line(M.kind, p, main=M.main, tag=M.tag) for i, p in enumerate(Q) if i != K]; M.p = Q[K]; self._add([M] + N)
        return out

    def junta(self, q):
        """A qué distancia queda un cabo de la vía más próxima, medida a la calzada y no a sus puntos."""
        A = np.vstack([L.p[:-1] for L in self.W.roads]); v = np.vstack([np.diff(L.p, axis=0) for L in self.W.roads]); t = np.clip(((q - A) * v).sum(1) / np.maximum((v ** 2).sum(1), 1e-9), 0, 1)
        return float(np.linalg.norm(A + v * t[:, None] - q, axis=1).min())

    def cabe(self, A, J):
        """¿Puede ir aquí esta calle del gemelo, tal cual? Sí, si nada militar la pisa ni la roza y sus cabos encuentran la misma calzada de la que colgaban."""
        return all(not self.choca(L.p).any() and self.tropa.query(L.p)[0].min() > 24. and all(d > 14. or self.junta(L.p[e]) < d + .5 for e, d in zip((0, -1), j)) for L, j in zip(A, J))

    def apunta(self, Ls):
        """El camino tal como sale del tablero, antes de darlo de alta, y cuáles de sus cabos cuelgan de otra vía."""
        return [(K, [self.snap(K.p[e], None, 14.) is not None for e in (0, -1)]) for K in calco(Ls or [])] if self.guion is not None else []

    def choca(self, p):
        """Qué puntos de un camino del gemelo no caben aquí: los que pisan lo que ha cerrado una instalación y los que corren pegados a su acceso."""
        u = np.clip(np.rint(p / self.c).astype(int), 0, self.h.shape[0] - 1); d = self.tropa.query(p)[0] < 14.
        b = (self.extra[u[:, 1], u[:, 0]] - self.gemelo[u[:, 1], u[:, 0]] > 1.) | (near(self.W.veto, p) if getattr(self.W, "veto", None) is not None else False) | nd.binary_opening(d, np.ones(7)); return nd.binary_dilation(b, iterations=3) if b.any() else b

    def repite(self, c0):
        """Un camino del gemelo, puesto aquí: entero si nada estorba, con un rodeo donde lo corta una instalación, o lo que queda a cada lado si no hay por dónde rodearla. Lo que cuelga de él sigue teniendo de qué colgar."""
        out = []
        for L, _ in c0:
            b = self.choca(L.p); P = self.rodea(L, b) if b.any() else [L.p.copy()]
            for p in P:
                a = [self.snap(p[e], None, 14.) is not None for e in (0, -1)]; self.cortes += [p[e].copy() for e in (0, -1) if not a[e] and np.linalg.norm(L.p[e] - p[e]) > .5]
                if any(a): out.append(Line(L.kind, p, main=L.main, tag=L.tag))          # suelto por los dos lados no lleva a ninguna parte
        return out

    def rodea(self, L, b):
        """Los tramos que se salvan, unidos por un rodeo pegado a lo que estorba siempre que lo haya y no sea un viaje."""
        self.perdido.append(L.p[b]); lab, m = nd.label(~b); T = [np.nonzero(lab == k)[0] for k in range(1, m + 1)]; T = [t for t in T if len(t) >= 8 or t[0] == 0 or t[-1] == len(b) - 1]; out = []
        for t in T:
            q = L.p[t]
            if len(q) < 4: continue
            if out:
                p = out[-1]; k = min(6, len(p) // 2, len(q) // 2); ij = self.path([p[-k], q[k - 1]], L.kind); n = self.h.shape[0]; c = np.c_[ij % n, ij // n] * self.c if len(ij) > 4 else np.zeros((0, 2)); hueco = float(np.linalg.norm(p[-1] - q[0]))
                if len(c) and self.extra.ravel()[ij].max() < 100. and np.linalg.norm(np.diff(c, axis=0), axis=1).sum() < 2.2 * hueco + 180.:
                    K = self.finish(np.vstack([p[-k], c[1:-1], q[k - 1]]), L.kind, L.tag, suelto=True)
                    if K is not None and K.obra <= TOPE[L.kind]: out[-1] = calca(supple(np.vstack([p[:-k], K.p, q[k:]]), L.kind), [L.p], 4); continue
            out.append(q)
        return [p for p in out if len(p) >= 8 or len(p) == len(L.p)]

    def entorno(self, R):
        """Lo que queda a menos de R metros de una instalación, de su acceso o de un camino que hubo que mover: ahí, y solo ahí, se vuelve a trazar."""
        from . import militar
        n = self.h.shape[0]; k = int(self.c / CELL); u = ~militar.huellas(self.W)[::k, ::k][:n, :n]; a = np.clip(np.rint(np.vstack([self.tropa.data, *self.perdido]) / self.c).astype(int), -1, n - 1); a = a[(a >= 0).all(1)]; u[a[:, 1], a[:, 0]] = False
        return nd.distance_transform_edt(u) * self.c < R if not u.all() else ~u

    def _add(self, Ls):
        for L in Ls:
            if L.kind == "sendero": self.encarrila(L)
            L.x = cruces.crossing(self.W.sites, L.p, L.kind)
            for i in L.x:
                if not self.W.sites[i]["used"]: cruces.close(self.W.sites, i, self.extra)
            self.profile(L); self.W.roads.append(L); self.grade(L)
            if self.firme: self.marca(np.zeros(0, int), [L], L.kind)

    def encarrila(self, L):
        """La pasarela mide metro y medio de ancho: el sendero entra por su eje, no por la barandilla. Los cabos no se mueven."""
        for i in cruces.crossing(self.W.sites, L.p, L.kind):
            s = self.W.sites[i]; v = np.array([-s["n"][1], s["n"][0]]); q = L.p - s["c"]; u, o = np.abs(q @ s["n"]), q @ v; l = s["w"] + 7.; k = (1. - smooth01((u - l) / 12.)) * (np.abs(o) < 14.); k[[0, -1]] = 0.; L.p = L.p - v * (o * k)[:, None]

    def profile(self, L):
        """Rasante: terreno suavizado, rampa limitada y cota heredada en los enlaces."""
        W = self.W; duro = getattr(L, "tope", None); gm = duro or SPEC[L.kind][2]; z = bil(W.H, L.p); s = {"asfalto": 9, "tierra": 5, "calle": 5}.get(L.kind, 3); h = nd.gaussian_filter1d(z, s, mode="nearest"); fix = {}
        br = np.zeros(len(h), bool)
        for i in (0, len(h) - 1):
            b = self.snap(L.p[i], L, 7.)
            if b: fix[i] = b[1].h[b[2]]
            elif any(np.linalg.norm(L.p[i] - c_) < R_ for c_, R_ in getattr(W, "cabos", [])): fix[i] = float(bil(W.nat, L.p[i][None])[0])          # a un puesto o a una puerta se llega a su cota: ni zanja ni rampa
        for c_, l_ in getattr(W, "llanos", []):                    # la antepuerta de una base se cruza a la cota de la puerta: entre sus muros el camino no se hunde
            if min(np.linalg.norm(L.p[0] - c_), np.linalg.norm(L.p[-1] - c_)) < 6.: j_ = np.nonzero(np.linalg.norm(L.p - c_, axis=1) < l_)[0]; fix.update({int(j): float(v) for j, v in zip(j_, bil(W.nat, L.p[j_]))})
        for i in getattr(L, "x", []):                              # el tablero manda: la rasante sale a ras por los dos lados
            q = W.sites[i]; y = cruces.deck(W, q, L.kind); u = np.abs((L.p - q["c"]) @ q["n"]); n = np.linalg.norm(L.p - q["c"], axis=1); l = q["pieza"][1] * q["pieza"][3] / 2; br |= (n < l + 4) & (u < l - .5); fix.update({int(j): y for j in np.nonzero((n < l + 9) & (u < l + 5.5))[0]})
        h = np.maximum(h.astype(float), 1.6); st = gm * 5; z = np.maximum(nd.gaussian_filter1d(z.astype(float), 1.5, mode="nearest"), 1.6); k = np.arange(len(h)); C = TOPE[L.kind] * 1.15
        if duro: h = z.copy()
        for i, v in fix.items(): h[i] = v
        h = _rasante(h, st)[0]
        if fix:                                                    # los cabos y los tableros mandan
            j = np.array(list(fix)); v = np.array(list(fix.values()), float); D = st * np.abs(k[:, None] - j[None]); a, b = (v - D).max(1), (v + D).min(1); h = np.where(a <= b, np.clip(h, a, np.maximum(a, b)), (a + b) / 2)
        if duro: pass                                              # rampa límite con la obra justa
        elif not len(getattr(L, "x", [])): h = nd.gaussian_filter1d(np.clip(h, z - C, z + C), 1.2, mode="nearest")          # antes una rampa fuerte que una zanja
        else: w = smooth01((np.min([np.linalg.norm(L.p - W.sites[i]["c"], axis=1) for i in L.x], 0) - 45) / 30); h = np.where(w > 0, h + (nd.gaussian_filter1d(np.clip(h, z - C, z + C), 1.2, mode="nearest") - h) * w, h)
        if fix:                                                    # y ningún escalón junto al entronque
            D = (st if duro else max(st * 1.5, 1.6)) * np.abs(k[:, None] - j[None]); h = np.clip(h, (v - D).max(1), np.maximum((v + D).min(1), (v - D).max(1)))
        L.h = h; L.bridge = br

    def tablero(self, L):
        """Puntos de la vía que van sobre un puente. Se recalcula cuando un cruce la acorta o la alarga."""
        W = self.W; L.x = cruces.crossing(W.sites, L.p, L.kind); L.bridge = np.zeros(len(L.p), bool)
        for i in L.x: q = W.sites[i]; l = q["pieza"][1] * q["pieza"][3] / 2 if q.get("pieza") else 0.; L.bridge |= (np.linalg.norm(L.p - q["c"], axis=1) < l + 4) & (np.abs((L.p - q["c"]) @ q["n"]) < l - .5)

    def grade(self, L, R=22., firme=False):
        if len(getattr(L, "bridge", ())) != len(L.p): self.tablero(L)
        W = self.W; net_pie = getattr(self, "pie", None); _, hw, _, _, tal = SPEC[L.kind]; keep = ~getattr(L, "bridge", np.zeros(len(L.p), bool))
        lo = np.maximum(((L.p.min(0) - R) / CELL).astype(int), 0); hi = ((L.p.max(0) + R) / CELL).astype(int) + 2; w = (slice(lo[1], hi[1]), slice(lo[0], hi[0])); old = W.H[w]; sh = old.shape
        D = np.full(sh, 1e9, np.float32); Z = np.zeros(sh, np.float32); S = np.ones(sh, np.float32); P_, h_ = (L.fp, L.fh) if firme else (L.p, L.h); lab, m = nd.label(~L.fb if firme else keep)
        for s in range(1, m + 1):
            i = np.nonzero(lab == s)[0]
            if len(i) > 1: _stamp(D, Z, S, P_[i] - lo * CELL, np.asarray(h_[i], float), np.ones(len(i)), R, CELL)
        for j in getattr(L, "x", []):                              # la explanada llega hasta el tablero, caigan donde caigan los puntos de la vía
            q = W.sites[j]
            if not q.get("pieza") or not keep.any(): continue
            l = q["pieza"][1] * q["pieza"][3] / 2; u = (L.p - q["c"]) @ q["n"]; y = cruces.deck(W, q, L.kind); cerca = keep & (np.linalg.norm(L.p - q["c"], axis=1) < l + 14.)
            for g in (-1, 1):
                k = np.nonzero(cerca & (u * g > l - .5))[0]
                if len(k): k = k[np.argmin(u[k] * g)]; _stamp(D, Z, S, np.array([q["c"] + q["n"] * g * (l - .1), L.p[k]]) - lo * CELL, np.array([y, float(L.h[k])]), np.ones(2), R, CELL)
        ar = 0. if not firme else ARCEN if L.kind != "sendero" else 1.1
        for q, u in L.corta if firme else ():
            X = np.stack(np.meshgrid(np.arange(sh[1]), np.arange(sh[0])), -1) * CELL + lo * CELL - q; D[(X @ u > 0) & (np.linalg.norm(X, axis=-1) < D + 1e-2)] = 1e9
        for e, M in [(e, M) for e, M, x in L.une if x] if firme else ():          # el ramal llega con el plano de la otra calzada y lo va dejando en 6 m
            i = int(np.linalg.norm(M.fp - L.p[e], axis=1).argmin()); j = slice(max(i - 14, 0), i + 15); Dm = np.full(sh, 1e9, np.float32); Zm = np.zeros(sh, np.float32); _stamp(Dm, Zm, np.ones(sh, np.float32), M.fp[j] - lo * CELL, M.fh[j], np.ones(len(M.fp[j])), R, CELL); Z = np.where(Dm < R, Z + (Zm - Z) * (1 - smooth01((Dm - SPEC[M.kind][1] - ARCEN) / 6.)), Z)
        if firme: tal = np.clip(self.cae[w] + .3, tal, 1.35)          # en ladera el talud es más pino que ella: así la encuentra en vez de cortarse a medio camino
        d = np.maximum(D - hw - ar, 0); room = np.where(d <= 0, (.0 if L.kind != "sendero" else .08) if firme else .03 if L.kind != "sendero" else .25, tal * (d - 1.4 * (1 - np.exp(-d / 1.4))) + .02 * d if firme else d * tal * smooth01(d / 3.) + .02 * d); tgt = np.clip(old, Z - room, Z + room); f = smooth01((R - D) / (10. if firme else 6.)); lock = self.lock[w]
        if firme and (lock & (D < R)).any(): dr = nd.distance_transform_edt(~lock) * CELL; f = np.where(d > 0, f * np.clip(1.7 * dr / (dr + d + 1e-3), 0, 1), f)
        if firme and net_pie is not None: f = np.where(D > hw + ar, f * net_pie[w], f)          # entre dos vías a distinta cota, la cuesta se reparte: ni la una se corta en seco ni la otra se entierra
        if firme: f = np.where(D > hw, f * smooth01((cruces.cauce(W, w) - 6) / 3.) * smooth01((getattr(W, "rail_d", np.full(W.H.shape, 1e3))[w] - 3) / 3.), f)          # ni la orilla ni la vía del tren se tocan
        pega(W, w, np.where((D >= R) | (lock & ((D > hw) | firme)), old, old + (tgt - old) * f), "vía"); self.lock[w] = lock | (D < hw + max(1.2, ar))          # sobre el firme de otra vía de más rango no se escribe


HORQUILLA = {"asfalto": 9.5, "tierra": 5.5, "calle": 5.5, "pista forestal": 6., "sendero": 2.4}          # y el de una revuelta de montaña: más cerrada que esto, el borde interior de la calzada se pliega sobre sí mismo
GIRO = {"asfalto": 30., "tierra": 15., "calle": 10., "pista forestal": 11., "sendero": 4.}          # radio mínimo del eje en metros


def unspur(p, gap=13.):
    """Quita los fondos de saco: tramos en que la vía va y vuelve casi sobre sí misma."""
    for _ in range(6):
        if len(p) < 12: return p
        q = cKDTree(p).query_pairs(gap, output_type="ndarray"); q = q[(q[:, 1] - q[:, 0]) * 5 > 42] if len(q) else q; best = None
        for i, j in q[np.argsort(q[:, 0] - q[:, 1])][:400]:
            l = p[i:j + 1]; x, z = l.T; ar = abs(np.dot(x, np.roll(z, 1)) - np.dot(z, np.roll(x, 1))) / 2
            if ar < len(l) * 5 * 9.: best = (i, j); break
        if best is None: return p
        p = resample(np.vstack([p[:best[0] + 1], p[best[1]:]]), 5)
    return p


def supple(p, kind, fixed=(), f=1.):
    """Radio de giro mínimo según la clase de vía. Solo se mueve lo que gira de más; cabos y puentes no se tocan."""
    gap = 13. if f == 1. else 9.; p = unspur(p, gap); R = GIRO.get(kind, 8.) * max(f, .5)
    if len(p) < 6: return p
    for k in range(5):
        n = len(p); e = np.minimum(np.arange(n), np.arange(n)[::-1]); Ri = np.where(e < 7, min(R, 8.), R); hold = np.where(e < 1, 0., 1.)
        for c in fixed: hold *= smooth01((np.linalg.norm(p - c, axis=1) - 14) / 14)
        for _ in range(160):
            v = np.diff(p, axis=0); a = np.zeros(n); l = np.linalg.norm(v, axis=1); a[1:-1] = np.arctan2(v[:-1, 0] * v[1:, 1] - v[:-1, 1] * v[1:, 0], (v[:-1] * v[1:]).sum(1)); w_ = np.convolve(a, np.ones(3), "same"); bad = np.abs(w_) / np.maximum(3 * l.mean(), 1) * Ri > 1.; bad |= np.abs(a) / max(l.mean(), 1) * Ri > 1.2; bad &= hold > .02
            if not bad.any(): break
            w = nd.gaussian_filter1d(nd.maximum_filter1d(bad.astype(float), 5), 1.5) * hold * .5; d = np.zeros_like(p); d[1:-1] = (p[:-2] + p[2:]) / 2 - p[1:-1]; p = p + d * w[:, None]
        q = resample(p, 5)
        if not bad.any(): return q
        p = unspur(q, gap)
        if len(p) < 6: return p
    return p


def horquilla(p, kind, fijos=()):
    """Si tras suavizar queda una revuelta que la calzada no puede dar, se abre."""
    r = HORQUILLA[kind]
    for _ in range(3):
        j = np.nonzero(radio(p) < .72 * r)[0]; j = j[(j > 3) & (j < len(p) - 4)]
        if not len(j): break
        k = j[j < j[0] + 60]; q = abre(p, r, k, fijos)
        if radio(q)[4:-4].min(initial=1e9) <= radio(p)[4:-4].min(): break
        p = q
    return p


def revueltas(W, net):
    """Las vías que, tal como las dibuja el motor, se pliegan sobre sí mismas: se abre la revuelta y quien moría en ella vuelve a morir en ella."""
    from . import export; n = 0
    for L in W.roads:
        if getattr(L, "interior", False) or len(L.p) < 9: continue
        for _ in range(3):
            if not (F := export.pliegues(W, L)): break
            m, c = F[0]; k = int(np.linalg.norm(L.p - c, axis=1).argmin()); ata = [(M, e) for M in W.roads if M is not L for e in (0, -1) if np.linalg.norm(L.p - M.p[e], axis=1).min() < 4.]
            fijos = [W.sites[i]["c"] for i in cruces.crossing(W.sites, L.p, L.kind)] + [q for M, e in ata for q in [M.p[e]] if np.linalg.norm(q - L.p[k]) > 30.]; q = abre(L.p, HORQUILLA[L.kind], [k], fijos)
            if np.abs(q[[0, -1]] - L.p[[0, -1]]).max() > .1 or net.wet(q, L.kind) and not net.wet(L.p, L.kind): break
            viejo = L.p; L.p = q; L.h = None
            if (G := export.pliegues(W, L)) and G[0][0] <= m: L.p = viejo; break
            net.tablero(L); net.profile(L); net.grade(L); n += 1
            for M, e in ata:
                d = np.linalg.norm(L.p - M.p[e], axis=1); v = L.p[int(d.argmin())] - M.p[e]
                if d.min() > .6: w = np.exp(-np.arange(len(M.p)) / 3.)[:, None]; M.p = M.p + (w if e == 0 else w[::-1]) * v; M.h = None; net.tablero(M); net.profile(M); net.grade(M)
    W.log["revueltas_abiertas"] = n; return n


def settle(W, veto=()):
    """Elige sitios por idoneidad y reparte tamaños con la ley rango-tamaño medida. La separación entre núcleos no es regla: solo se evita que se solapen."""
    cfg = W.cfg; r = rng(cfg, "núcleos"); c = 16.; k = int(c / CELL); H = W.H[::k, ::k]; sl = nd.uniform_filter(slope_deg(nd.gaussian_filter(W.H, 2))[::k, ::k], 9); km2 = float((W.H > 1).mean()) * (cfg.size / 1000) ** 2
    n = max((W.ent.get("carácter") or {}).get("mínimo", 4), int(round(cfg.nuclei_km2 * km2))); size = np.maximum(8, np.round(cfg.biggest * np.arange(1, n + 1) ** -cfg.rank_exp * r.lognormal(0, .13, n))).astype(int); size = np.sort(size)[::-1]
    acc = np.log10(np.maximum(nd.maximum_filter(W.acc[::4, ::4], 25), 1e4)); g = (np.arange(H.shape[0]) * c); X, Z = np.meshgrid(g, g); edge = np.minimum.reduce([X, Z, cfg.size - X, cfg.size - Z]); sea = nd.distance_transform_edt(H > .5) * c; rv = W.river_d[::k, ::k]
    lb = nd.label(H > .8)[0]; ha = np.bincount(lb.ravel()) * c * c / 1e4; ha[0] = 0; cabe = ha[lb] >= min(35., .5 * ha.max())          # en un islote no hay pueblo
    for v in veto: cabe = cabe & (np.hypot(X - v[0], Z - v[1]) > 380)          # ni donde ya se vio que no se llega
    rug = np.exp(.5 * noise(H.shape, c, 900, r, 3)); M = next((L for L in W.rivers if L.main), None); vega = int(r.random() < .45); dm = cKDTree(M.p[len(M.p) // 5:]).query(np.c_[X.ravel(), Z.ravel()])[0].reshape(X.shape) - 9 if M is not None and len(M.p) > 60 else None
    for llano, orla in ((6.5, 60), (10., 40), (16., 25)):      # en una comarca muy quebrada los pueblos se conforman con peor sitio
        base = np.exp(-(sl / llano) ** 1.6) * smooth01((edge - 90) / 160) * (H > 2.2) * cabe * (rv > 34) * smooth01((sea - 40) / orla) * (.75 + .25 * smooth01((acc - 4.5) / 1.5)) * rug; P = []; W.nuclei.clear()
        for i, s in enumerate(size):
            rad = 26 * np.sqrt(s); w = base * nd.gaussian_filter((base > .25).astype(float), rad / c / 1.5) ** 1.2
            for q, t in P: w = w * smooth01((np.hypot(X - q[0], Z - q[1]) - rad - t - 60) / 120)
            if dm is not None and i in (vega, vega + 3):          # la villa ribereña: el pueblo se asoma al río mayor
                v = w * np.exp(-((dm - 30 - .42 * rad) / 38) ** 2); w = v if v.max() > .1 * w.max() else w
            w = np.where(w > np.percentile(w[H > 1], 90 if i < 3 else 72), w, 0).ravel()
            if w.sum() <= 0: continue
            j = r.choice(w.size, p=w ** 1.5 / (w ** 1.5).sum()); P.append((np.array([X.ravel()[j], Z.ravel()[j]]) + r.uniform(-6, 6, 2), rad)); W.nuclei.append({"p": P[-1][0], "size": int(s), "r": 20 * np.sqrt(s) + 20})
        if len(P) >= max(min(2, n), n // 3): break
    return W


def exits(W, net, n=3):
    r = azar(W.cfg, "salidas"); m = W.cfg.size; h = net.h; N = h.shape[0]; out = []; sl = slope_deg(h, 8.); T = nd.label(net.extra < 300., np.ones((3, 3), int))[0]; P = np.array([q["p"] for q in W.nuclei], float).reshape(-1, 2); u = np.clip(np.rint(P / net.c).astype(int), 0, N - 1); suyas = {int(k) for k in T[u[:, 1], u[:, 0]] if k}; llega = np.isin(T, list(suyas)) if suyas else T > 0          # una salida sirve si a ella se llega por tierra o por un puente
    for side in r.permutation(4):
        i = np.arange(N // 7, N - N // 7); z, x = {0: (i * 0, i), 1: (i * 0 + N - 1, i), 2: (i, i * 0), 3: (i, i * 0 + N - 1)}[int(side)]; ok = (h[z, x] > 3) & (W.river_d[::net.k, ::net.k][z, x] > 40) & llega[z, x]; hh = nd.uniform_filter1d(h[z, x], 9) + sl[z, x] * 2
        if ok.sum() > 20 and len(out) < n: j = np.nonzero(ok)[0]; j = j[np.argmin(hh[j] + suerte(np.c_[x[j], z[j]] * net.c, r) * 25)]; out.append(np.array([x[j], z[j]]) * net.c)
    return out


def _foto(W):
    c = lambda v: v.copy() if isinstance(v, np.ndarray) else list(v) if isinstance(v, list) else {a: c(b) for a, b in v.items()} if isinstance(v, dict) else v
    return {k: c(v) for k, v in vars(W).items() if k not in ("cfg", "ent", "geo")}


def aislados(W):
    """Pueblos a los que no llega la red mayor, sin que sea el mar lo que los separa."""
    if not W.roads: return []
    G = islands(W); P = np.vstack([W.roads[i].p for i in G[0]]); t = cKDTree(P); m = masa(W, P); return [N for N in W.nuclei if t.query(N["p"])[0] > max(60., N["r"] * .8) and masa(W, N["p"][None]) == m]


def build(W, say=lambda *a: None):
    """Red completa. Si alguien ha pedido algo que con este reparto de pueblos no encuentra sitio, se vuelven a repartir los pueblos y las obras, sin tocar el relieve ni rehacer nada más; si no cabe con ninguno, se hace con el que más admite."""
    if not getattr(W, "exige", False): return _red(W)
    antes = _foto(W); peor = {}; q = [W.cfg.traza, *(t for t in range(4) if t != W.cfg.traza)]
    for t in q:
        W.cfg.traza = t
        try: return _red(W)
        except NoCabe as e: peor[t] = len(e.args[0]); say(f"con estos pueblos no cabe lo pedido ({', '.join(e.args[0])}): se busca otro reparto en el mismo relieve"); _vuelve(W, antes); antes = _foto(W)
    W.exige = False; W.cfg.traza = min(q, key=lambda t: (peor[t], q.index(t))); return _red(W)


def _vuelve(W, antes):
    W.__dict__.update(antes); [W.__dict__.pop(k) for k in set(vars(W)) - set(antes) - {"cfg", "ent", "geo"}]


def _red(W):
    """Lo militar elige sitio antes que las calles y las casas; el campo que queda lejos de una base sale igual que si esa base no existiera."""
    G = gemelo(W) if W.cfg.militar > 0 else None; net, veto = firme(W, *((G[2], G[0]) if G else ())); W.log["parajes_vetados"] = len(veto); return tejido(W, net, G)


def gemelo(W):
    """El mismo mapa sin una sola base. De él salen el trazo de la red principal, las granjas y los caminos de labor, y el mapa de verdad los repite. Sin él, cada camino depende de los que se abrieron antes, y un puesto en una esquina acababa barajando el campo entero."""
    V = copy.deepcopy(W)
    V.cfg = replace(W.cfg, militar=0.)
    # El ensayo conserva los destinos explícitos del encargo, sin añadir guarnición aleatoria.
    # Quitarlos aquí alteraría el trazado civil de las recetas que piden observatorios.
    V.ensayo_red = True
    vivo.mira(V, True)
    return V, *firme(V)


def firme(W, veto=(), molde=None):
    """Red principal. Si a un pueblo no hay manera de llegar, no es sitio para un pueblo: se veta el paraje y se vuelve a elegir."""
    antes = _foto(W); veto = list(veto)
    for intento in range(6):
        net = troncal(W, veto, molde); W.pois = getattr(W, "pois", None) or []; malos = aislados(W)
        if malos: sew(W, net); malos = aislados(W)
        if not malos or intento == 5: break
        veto += [N["p"].copy() for N in malos]; _vuelve(W, antes); antes = _foto(W)
    return net, veto


def tejido(W, net, G=None):
    """Calles, enlaces, lugares y caminos sobre la red principal ya firme."""
    size = np.array([n["size"] for n in W.nuclei], int); poblados.assign(W); riverside(W, net); costa.frente(W, net); orden = np.argsort(-size); guion = None
    if not G: [streets(W, net, W.nuclei[q]) for q in orden]; link_ends(W, net)
    else:                                                      # las calles crecen en el gemelo y aquí se repiten; si una base estorba a alguna, ese pueblo busca otra en su lugar
        V, nv, _ = G; poblados.assign(V); riverside(V, nv); costa.frente(V, nv); net.gemelo = nv.extra.copy(); net.tropa = cKDTree(np.vstack([L.p for L in W.roads if castrense(L)] or [[[-1e4, -1e4]]])); corto = []
        for q in orden:
            nv.cinta = []; streets(V, nv, V.nuclei[q]); cinta, nv.cinta = nv.cinta, None; n = [bool(net.cabe(A, J) and net.add(calco(A))) for A, J in cinta]
            if not n or not all(n): corto.append(q)
        for q in corto: streets(W, net, W.nuclei[q])
        link_ends(W, net); link_ends(V, nv); nv.guion = guion = []; pois(V, nv); lanes(V, nv); net.gemelo = nv.extra; vivo.mira(W); del V, nv, G
    from . import aerodromo, jerarquia
    pois(W, net, guion); lanes(W, net, guion); aerodromo.repesca(W, net)
    for _ in range(4):                                         # separar dos calzadas puede soltar un cabo, y coser puede juntar dos calzadas
        endereza(W, net); jerarquia.ordena(W, net); encuentros.rabos(W); medios(W, net); net.remarca(); sew(W, net); hw = lambda L: SPEC[L.kind][1]; encuentros.relevo(W, hw, 8); encuentros.puntas(W, hw); repasa(W, net); muertos(W, net); huellas(W, net)
        if not sueltas(W) and not encuentros.montadas(W.roads, hw) and not rasantes(W) and not jerarquia.faltas(W) and not any(lazo(L) or not L.main and L.kind != "calle" and not castrense(L) and not getattr(L, "interior", False) and net.wet(L.p, L.kind) for L in W.roads): break
    for _ in range(4):                                         # subir un camino de clase puede dejar corto al que lo seguía
        if not jerarquia.faltas(W) or not jerarquia.ordena(W, net, traza=False): break
    revueltas(W, net); aerodromo.viales(W); llegan(W, net); firmes(W, net); return W


def llegan(W, net, R=7.):
    """Un ramal que acaba a unos metros de otra vía es que iba a ella: se alarga hasta su eje. Si se queda corto, entre las dos calzadas asoma la tierra y cada una echa la rasante por su lado.
    Si las dos se siguen de frente y solo las separa el ancho de un sendero, se encuentran a medio camino: nadie traza un quiebro para cruzarlo. Lo que montaría una calzada en otra, o dejaría suelto un tramo de su clase, se deja como estaba."""
    from . import jerarquia
    n = 0; Rs = [L for L in W.roads if len(L.p) > 3 and not getattr(L, "interior", False)]; fin = [np.asarray(q["p"], float) for q in getattr(W, "pois", None) or () if q["kind"] in ACCESOS]; montan = lambda: len(encuentros.montadas(W.roads, lambda K: SPEC[K.kind][1])) + len(jerarquia.faltas(W)) + 9 * sueltas(W); antes = None
    def pon(L, p): L.p = p; L.h = bil(W.H, p); net.tablero(L)
    for L in Rs:
        for e in (0, -1):
            q = L.p[e].copy(); mejor = None
            if any(np.linalg.norm(q - p) < 9. for p in fin): continue          # la puerta de una instalación está donde está
            for M in Rs:
                if M is L or M.kind == "sendero" and L.kind != "sendero" or (np.abs(M.p - q).max(1).min() > R + 6.): continue
                A = M.p[:-1]; v = np.diff(M.p, axis=0); t = np.clip(((q - A) * v).sum(1) / np.maximum((v ** 2).sum(1), 1e-9), 0, 1); X = A + v * t[:, None]; d = np.linalg.norm(X - q, axis=1); k = int(d.argmin())
                if mejor is None or d[k] < mejor[0] - 1e-6: mejor = (float(d[k]), X[k], M)
            if mejor is None or not .6 < mejor[0] < R: continue
            d, x, M = mejor; u = q - L.p[3 if e == 0 else -4]; u = u / max(float(np.linalg.norm(u)), 1e-6); c = 0 if np.linalg.norm(M.p[0] - x) < np.linalg.norm(M.p[-1] - x) else -1; sigue = M.p[3 if c == 0 else -4] - M.p[c]; sigue = sigue / max(float(np.linalg.norm(sigue)), 1e-6); planes = []
            if np.linalg.norm(M.p[c] - x) < 1. and u @ sigue > .77 and abs((x - q) @ u) < .7 * d and not any(np.linalg.norm(K.p[k] - z) < 1. for K in Rs if K is not L and K is not M for k in (0, -1) for z in (q, x)):
                m = (q + x) / 2; g = lambda P, k: np.vstack([m[None], P[1:]]) if k == 0 else np.vstack([P[:-1], m[None]]); planes.append([(L, g(L.p, e)), (M, g(M.p, c))])
            if not (d > 2.5 and (x - q) @ u < -.35 * d): p = L.p.copy(); planes.append([(L, (np.vstack([x[None], p]) if e == 0 else np.vstack([p, x[None]])) if d > 2.5 else np.vstack([x[None], p[1:]]) if e == 0 else np.vstack([p[:-1], x[None]]))])          # si queda a su espalda, corre a su lado, no va hacia ella
            for plan in planes:
                if any(net.wet(p[:3], K.kind) and not net.wet(K.p[:3], K.kind) or net.wet(p[-3:], K.kind) and not net.wet(K.p[-3:], K.kind) for K, p in plan): continue
                old = [(K, K.p, K.h, K.bridge) for K, _ in plan]; antes = montan() if antes is None else antes; [pon(K, p) for K, p in plan]
                if (m := montan()) <= antes: antes = m; n += 1; break
                for K, *v in old: K.p, K.h, K.bridge = v
                [net.tablero(K) for K, _ in plan]
    W.log["cabos_cosidos"] = n; return n


ONDA = {"asfalto": 130., "calle": 75., "tierra": 80., "pista forestal": 70., "sendero": 28.}          # en metros: ondulación más corta que esto, la rasante no la copia
ARCEN = 1.8          # la malla del relieve es de 2 m: si el llano acaba en el borde de la calzada, el borde cae
CLASE = ("asfalto", "calle", "tierra", "pista forestal", "sendero")


def tiende(z, w, onda, paso=5.):
    """La curva más próxima a z sin ondulaciones más cortas que «onda»: acuerdos verticales en vez de quiebros. w es lo que pesa cada punto; un punto fijo pesa muchísimo."""
    n = len(z)
    if n < 4: return np.asarray(z, float).copy()
    lam = (onda / (2 * np.pi * paso)) ** 4; e = np.ones(n - 2); A = np.zeros((3, n)); A[2] = w + lam * np.convolve(e, (1, 4, 1)); A[1, 1:] = lam * np.convolve(e, (-2, -2)); A[0, 2:] = lam
    return solveh_banded(A, np.asarray(z, float) * w)


def arrima(z, y, lim):
    """La cota de partida z de una vía que corre pegada a otra de más rango, que va a la cota y: la de esa otra, con el desnivel que admita el hueco entre las dos. Si para eso hay que mover mucha tierra, se quedan a dos alturas."""
    u = z - y; v = np.clip(u, -lim, lim); return y + u + (v - u) * (1. - smooth01((np.abs(u - v) - 2.4) / 1.6))


def curva(a, t, b, f, tira=1.):
    """Trazo de a hasta b que sale con rumbo t y llega con rumbo f."""
    d = float(np.linalg.norm(b - a)); u = np.linspace(0, 1, max(int(d / 2), 8))[:, None]; return (2 * u ** 3 - 3 * u ** 2 + 1) * a + (u ** 3 - 2 * u ** 2 + u) * t * d * tira + (-2 * u ** 3 + 3 * u ** 2) * b + (u ** 3 - u ** 2) * f * d * tira


def desliza(W, net, b, atras=160., lejos=170.):
    """El ramal que sube a plomo hasta la vía de arriba se une a ella más allá, donde la vía pasa a una altura a la que se llega rodando. b es el sitio de la rampa. Se conservan el puente, los cruces y el resto del trazo.
    Devuelve hasta seis llegadas, de la mejor a la peor: (vía, trazo nuevo)."""
    hw = lambda L: SPEC[L.kind][1]; Rs = [L for L in W.roads if len(L.p) > 6 and not getattr(L, "interior", False)]; largo = lambda p: np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; V = []
    for L in Rs:
        if L.kind not in RAMPA or np.linalg.norm(L.p - b, axis=1).min() > 6.: continue
        tope = {"asfalto": .26, "calle": .26, "tierra": .37}.get(L.kind, .41)
        for e in (0, -1):
            p = L.p if e == -1 else L.p[::-1]; h = L.h if e == -1 else L.h[::-1]; s = largo(p); k = int(np.linalg.norm(p - b, axis=1).argmin())
            if s[-1] - s[k] > 90.: continue
            C = [(float(np.linalg.norm(M.p - p[-1], axis=1).min()), i) for i, M in enumerate(Rs) if M is not L and M.kind != "sendero"]
            if not C or min(C)[0] > 7.: continue
            M = Rs[min(C)[1]]; sm = largo(M.p); j0 = int(np.linalg.norm(M.p - p[-1], axis=1).argmin())
            if min(sm[j0], sm[-1] - sm[j0]) < 10.: continue          # donde las dos acaban juntas, si una se va la otra se queda sin salida
            otras = [K for K in W.roads if K is not L and K is not M]; F = [s[int(np.linalg.norm(p - q, axis=1).argmin())] + 14. for K in otras for q in (K.p[0], K.p[-1]) if np.linalg.norm(p - q, axis=1).min() < 9.]
            for i in cruces.crossing(W.sites, L.p, L.kind): q = W.sites[i]; m = np.linalg.norm(p - q["c"], axis=1); F.append(s[int(m.argmin())] + (q["pieza"][1] * q["pieza"][3] / 2 if q.get("pieza") else q["w"]) + 9.)
            F += [s[int(np.linalg.norm(p - np.asarray(q["p"]), axis=1).argmin())] + 25. for q in getattr(W, "pois", None) or () if np.linalg.norm(p - np.asarray(q["p"]), axis=1).min() < 40.]
            s0 = max(F + [s[-1] - atras, 12.]); T = cKDTree(np.vstack([K.p for K in otras])) if otras else None; TM = cKDTree(resample(M.p, 2.))
            nudos = [K.p[x] for K in otras for x in (0, -1) if np.linalg.norm(M.p - K.p[x], axis=1).min() < 9.] + [W.sites[i]["c"] for i in cruces.crossing(W.sites, M.p, M.kind)]
            for a in {int(np.searchsorted(s, x)) for x in np.arange(s0, s[-1] - 4., 15.)}:
                if not 2 <= a < len(p) - 1: continue
                A = p[a]; t = p[a] - p[a - 2]; t = t / max(np.linalg.norm(t), 1e-6)
                for j in range(2, len(M.p) - 2, 2):
                    if not 12. < abs(sm[j] - sm[j0]) < lejos or min(sm[j], sm[-1] - sm[j]) < 12.: continue
                    X = M.p[j]; d = float(np.linalg.norm(X - A))
                    if d < 18. or any(np.linalg.norm(X - q) < 24. for q in nudos): continue
                    v = M.p[j + 1] - M.p[j - 1]; o = np.array([-v[1], v[0]]) / max(np.linalg.norm(v), 1e-6); F_ = [] if d > lejos else [curva(A, t, X, f / max(np.linalg.norm(f), 1e-6), tira) for q in (o, -o) for de_frente, tira in ((1., 1.), (.4, 1.), (.4, .6), (0., .6)) for f in [de_frente * q + (X - A) / d]]          # de más abierta a más tendida
                    v = v / max(np.linalg.norm(v), 1e-6) * np.sign(sm[j] - sm[j0])
                    for corre, sep in ((30., 14.), (50., 14.), (45., 18.)):          # o corre un trecho al pie de la otra, separada de ella, y se une donde ya están a la par
                        x = sm[j] - corre * np.sign(sm[j] - sm[j0])
                        if (x - sm[j0]) * (sm[j] - sm[j0]) > 0: Y = np.array([np.interp(x, sm, M.p[:, 0]), np.interp(x, sm, M.p[:, 1])]); F_ += [np.vstack([curva(A, t, Y - q * sep, v, .8)[:-1], curva(Y - q * sep, v, X, (q + v) / 1.42, 1.)]) for q in (o, -o)]
                    for c in F_:
                        c = resample(c, 5.); g = abs(float(M.h[j]) - float(h[a])) / (5. * (len(c) - 1))
                        if g > .8 * tope or len(c) < 4 or (c < 16.).any() or (c > W.cfg.size - 16.).any() or radio(np.vstack([p[max(a - 3, 0):a], c]))[1:-1].min(initial=1e9) < 9.5 or net.wet(c, L.kind): continue
                        r = np.nonzero(TM.query(c)[0] < 9.)[0]; al = len(c) - int(r[0]) if len(r) else 0          # desde que se le acerca hasta que llega: ni la cruza ni corre a su lado
                        if al > 6 or T is not None and T.query(c)[0].min() < 12. or len(c) > 8 and cKDTree(p[:max(a - 3, 1)]).query(c[4:])[0].min() < 12. or getattr(W, "veto", None) is not None and near(W.veto, c).any(): continue
                        z = bil(W.nat, c).astype(float); z[0], z[-1] = h[a], M.h[j]; ob = float(_rasante(z, .85 * tope * 5.)[1])
                        if ob < 7.: V.append((ob + 70. * max(g - .1, 0.) + .15 * len(c) + 1.2 * max(al - 2, 0), len(V), L, M, e, np.vstack([p[:a], c])))          # poca obra, poca cuesta, corto y sin correr al lado de la otra
    out = []
    for _, _, L, M, e, q in sorted(V, key=lambda v: v[:2]):
        if len(out) >= 6: break
        if any(np.linalg.norm(q[-1] - x) < 9. for _, _, x in out): continue          # otra forma de llegar al mismo sitio
        out.append((L, q if e == -1 else q[::-1].copy(), q[-1]))
    return [o[:2] for o in out]


def firmes(W, net, vueltas=3):
    """El firme de toda la red. Si en un tramo entre dos cruces ninguna rasante sale bien y a los dos se llega por otro lado, el tramo sobra: se quita. Si hace falta, llega a la vía de arriba por un sitio más bajo.
    Después se rehace el firme sobre el terreno de antes."""
    from . import jerarquia
    H0 = W.H.copy(); rodadura(W, net); n = m = 0; hw = lambda L: SPEC[L.kind][1]; malas = lambda: rasantes(W) + baches(W)
    for _ in range(vueltas):
        F = malas(); B = [np.array(f[3:5], float) for f in F if f[0] in ("rampa impracticable", "quiebro en la calzada", "zanja o dique")]
        if not B: break
        E = jerarquia.grafo(W); jerarquia._destinos(W, E); s = jerarquia.sobrantes(W, E, B) or jerarquia.atajos(W, H0, E, B)
        if s: W.H = H0.copy(); jerarquia.aplica(W, net, E, set(s)); n += len(s); H0 = W.H.copy(); rodadura(W, net); continue
        mejor = None; hay = len(F)
        for L, q in [c for b in B[:3] for c in desliza(W, net, b)]:
            old = L.p, L.h, L.bridge; antes = len(encuentros.montadas(W.roads, hw)); L.p = q; L.h = bil(H0, q); net.tablero(L)
            if len(encuentros.montadas(W.roads, hw)) <= antes:
                W.H = H0.copy(); rodadura(W, net); k = len(malas())
                if k < hay: mejor = (L, q); hay = k
            L.p, L.h, L.bridge = old; net.tablero(L)
            if not hay: break
        if mejor: L, q = mejor; L.p = q; L.h = bil(H0, q); net.tablero(L); m += 1
        W.H = H0.copy(); rodadura(W, net)
        if not mejor: break
    W.log["tramos_de_más"] = n; W.log["ramales_corridos"] = m


def arcenes_de_monte(W):
    """Recupera el paso en pistas encajadas entre dos taludes, sin desplazar su eje.

    Un tramo corto o con suelo llano a un lado no necesita más explanación.
    El corredor se mide en metros, una vez terminados los movimientos de tierra.
    """
    for L in W.roads:
        if L.kind != "pista forestal" or len(L.p) < 3 or getattr(L, "interior", False):
            continue
        t = tangents(L.p)
        normal = np.c_[-t[:, 1], t[:, 0]]
        lados = [np.clip(L.p + normal * d, 0, W.cfg.size - CELL) for d in (-6., 6.)]
        a, b = [bil(W.H, p) - L.h for p in lados]
        cerrado = (a * b < 0) & (np.minimum(abs(a), abs(b)) > 1.1) & (abs(a - b) > 4.5)
        # Reservar el ensanche a los cuellos que superen 1 en 2 entre márgenes.
        if not np.any(cerrado & (abs(a - b) > 6.)):
            continue
        s = np.r_[0., np.linalg.norm(np.diff(L.p, axis=0), axis=1).cumsum()]
        libre = ((bil(W.keep_d, L.p) > 22.) & (bil(W.agua_d, L.p) > 22.) &
                 (bil(W.rail_d, L.p) > 22.) & (bil(W.mil_d, L.p) > 22.) &
                 (L.p.min(1) > 18.) & (L.p.max(1) < W.cfg.size - 18.))
        if len(getattr(L, "bridge", ())) == len(s):
            libre &= ~np.asarray(L.bridge, bool)
        otros = [q.p for q in W.roads if q is not L and len(q.p)]
        if otros:
            libre &= cKDTree(np.vstack(otros)).query(L.p)[0] > 20.
        libre[[0, -1]] = False
        margen = cKDTree(s[~libre, None]).query(s[:, None])[0]
        tramos, total = nd.label(cerrado & libre)
        peso = np.zeros_like(s)
        for k in range(1, total + 1):
            i = np.flatnonzero(tramos == k)
            if s[i[-1]] - s[i[0]] < 30 or abs(a[i] - b[i]).max() <= 6.:
                continue
            fuera = np.maximum(s[i[0]] - s, s - s[i[-1]])
            peso = np.maximum(peso, smooth01((48. - fuera) / 24.))
        peso *= smooth01((margen - 8.) / 14.)
        if peso.any():
            _abre_arcen(W, L, s, peso)


def _abre_arcen(W, L, s, peso):
    """Solo ensancha el apoyo de los márgenes. Mantiene el firme y difumina la unión con la ladera."""
    puntos = L.p[peso > 0]
    lo = np.maximum(np.floor((puntos.min(0) - 26.) / CELL).astype(int), 0)
    hi = np.minimum(np.ceil((puntos.max(0) + 26.) / CELL).astype(int) + 1, W.n)
    w = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
    # Una pista puede cruzar el mapa en diagonal. Consultar solo las celdas
    # próximas a una vía evita crear varias matrices del tamaño del mundo.
    z, x = np.nonzero((W.road_d[w] > 2.5) & (W.road_d[w] < 16.5))
    if not len(z):
        return
    pasos = np.linspace(0., s[-1], int(np.ceil(s[-1] * 4)) + 1)
    eje = np.column_stack([np.interp(pasos, s, v) for v in L.p.T])
    d, j = cKDTree(eje).query((np.column_stack((x, z)) + lo) * CELL)
    cerca = d < 16.
    if not cerca.any():
        return
    z, x, d, j = z[cerca], x[cerca], d[cerca], j[cerca]
    celdas = z + lo[1], x + lo[0]
    altura = np.interp(pasos, s, L.h)[j]
    f = np.interp(pasos, s, peso)[j] * smooth01((d - 2.5) / .9) * smooth01((16. - d) / 10.)
    f *= smooth01((W.road_d[celdas] - 2.5) / .9)
    f *= smooth01((W.keep_d[celdas] - 6.) / 6.) * smooth01((W.agua_d[celdas] - 6.) / 6.)
    f *= (W.fields[celdas] == 0) & (W.rail_d[celdas] > 6.) & (W.mil_d[celdas] > 6.)
    separacion = np.maximum(d - 5.25, 0)
    tolerancia = .08 + .45 * (separacion - 1.6 * (1. - np.exp(-separacion / 1.6)))
    diferencia = altura - W.H[celdas]
    cambio = diferencia - np.clip(diferencia, -tolerancia, tolerancia)
    resultado = W.H[w].copy()
    resultado[z, x] += f * np.clip(cambio, -2.4, 2.4)
    pega(W, w, resultado, "arcén de monte")


def rodadura(W, net):
    """Con la red ya cerrada se rehace el firme de todas las vías, sin mover ningún trazo: rasante con acuerdos, sección llana de lado a lado con su arcén, y cada ramal sale a ras de la vía a la que llega. Se calcula cada 2 m: entre dos puntos de 5 m no cabe la salida de un entronque."""
    Rs = sorted((L for L in W.roads if len(L.p) > 2 and not getattr(L, "interior", False)), key=lambda L: (CLASE.index(L.kind) if L.kind in CLASE else 9, not L.main, -len(L.p))); orden = {id(L): i for i, L in enumerate(Rs)}; H0 = W.H.copy()
    for L in W.roads: net.tablero(L)
    cruces.reparte(W)
    for L in Rs:
        net.tablero(L); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L.p, axis=0), axis=1))]; s = np.linspace(0, d[-1], max(4, int(round(d[-1] / 2.)) + 1)); L.fs = s; L.fd = d; L.fp = np.c_[np.interp(s, d, L.p[:, 0]), np.interp(s, d, L.p[:, 1])]; L.fz = np.maximum(bil(H0, L.fp).astype(float), 1.6); L.fh = L.fz.copy(); L.fb = np.zeros(len(s), bool); L.fijo = {}
        for i in L.x:                                          # el tablero manda, y se entra en él a ras
            q = W.sites[i]
            if q.get("pieza"): y = float(cruces.deck(W, q, L.kind)); u = np.abs((L.fp - q["c"]) @ q["n"]); n = np.linalg.norm(L.fp - q["c"], axis=1); l = q["pieza"][1] * q["pieza"][3] / 2; L.fb |= (n < l + 4) & (u < l - .5); L.fijo.update({int(j): y for j in np.nonzero((n < l + 9) & (u < l + 5.5))[0]})
        for c_, R_ in [*getattr(W, "cabos", []), *getattr(W, "llanos", [])]: L.fijo.update({int(j): float(L.fz[j]) for j in np.nonzero(np.linalg.norm(L.fp - c_, axis=1) < R_)[0] if j not in L.fijo})          # puertas y antepuertas conservan su cota
        for P in getattr(W, "pois", None) or ():                # y el acceso de una instalación llega a la cota de su explanada
            g_ = (P.get("F") or {}).get("g") if P.get("road") is L else None
            if g_ is not None: L.fijo.update({a: float(bil(H0, (np.asarray(g_, float) if P["kind"] != "campamento" else L.fp[a] + (np.asarray(g_, float) - L.fp[a]) * min(1., 6. / max(float(np.linalg.norm(L.fp[a] - g_)), 1e-6)))[None])[0]) for a in (0, len(s) - 1) if a not in L.fijo and (np.linalg.norm(L.fp[a] - g_) < 14. or P["kind"] == "campamento" and (Q_ := P["F"].get("mundo")) is not None and cv2.pointPolygonTest(np.asarray(Q_, np.float32), (float(L.fp[a][0]), float(L.fp[a][1])), True) > -8.)})
        V = getattr(W, "via", None)
        if L.kind == "sendero" and V and (suelo := ~np.asarray(V["viga"], bool)).any():
            dv, kv = cKDTree(np.asarray(V["p"])[suelo]).query(L.fp); hv = np.asarray(V["h"])[suelo]; L.fijo.update({int(j): float(hv[kv[j]]) for j in np.nonzero(dv < 6.)[0] if j not in L.fijo})
        if getattr(W, "rail_d", None) is not None: L.fijo.update({int(j): float(L.fz[j]) for j in np.nonzero(bil(W.rail_d, L.fp) < 6.5)[0] if j not in L.fijo})          # y el terraplén del tren se cruza por arriba
    for L in Rs:                                               # a qué vía llega cada cabo: si en el nudo hay varias, a la de más rango
        L.une = []
        for e in (0, -1):
            c = [(float(q[i]), M, 2. < M.fs[i] < M.fs[-1] - 2.) for M in Rs if M is not L and (M.kind != "sendero" or L.kind == "sendero") for q in [np.linalg.norm(M.fp - L.p[e], axis=1)] for i in [int(q.argmin())] if q[i] < 7.]; c = [q for q in c if q[0] < min(x[0] for x in c) + 2.5 and (q[2] or orden[id(q[1])] < orden[id(L)] and (0 if e == 0 else len(L.fs) - 1) not in L.fijo)]
            if not c: continue
            _, M, dentro = min(c, key=lambda q: orden[id(q[1])]); u = [q[min(4, len(q) - 1)] - q[0] for q in (L.fp[::1 if e == 0 else -1], M.fp[::1 if np.linalg.norm(M.fp[0] - L.p[e]) < np.linalg.norm(M.fp[-1] - L.p[e]) else -1])]
            L.une.append((e, M, dentro or u[0] @ u[1] > -.75 * np.linalg.norm(u[0]) * np.linalg.norm(u[1])))          # si no siguen de frente, es un entronque aunque los dos acaben ahí
    T_ = cKDTree(np.vstack([L.fp for L in Rs])); de = np.concatenate([np.full(len(L.fp), i) for i, L in enumerate(Rs)])
    for i, L in enumerate(Rs):                                 # cruce en aspa: la vía menor pasa a ras de la mayor de arcén a arcén, no la salta
        L.cruza = []
        for m in {int(de[x]) for v in T_.query_ball_point(L.fp, 2.5) for x in v}:
            M = Rs[m]
            if m >= i or M.kind == "sendero" and L.kind != "sendero": continue
            d, k = cKDTree(M.fp).query(L.fp); j = np.nonzero(d < SPEC[M.kind][1] + ARCEN)[0]
            for g in np.split(j, np.nonzero(np.diff(j) > 1)[0] + 1):
                x = int(g[d[g].argmin()])
                if d[x] < 2.5 and min(L.fs[x], L.fs[-1] - L.fs[x]) > 10. and (min(M.fs[k[x]], M.fs[-1] - M.fs[k[x]]) > 6. or L.kind == "sendero" and M.kind != "sendero") and len(g) < 20: L.cruza.append((M, g, k[g], x))
    for i, L in enumerate(Rs):                                 # dos calzadas pegadas no van a distinta altura: entre ellas no cabe ni el talud ni el muro
        L.junto = []; L.fz0 = L.fz
        if L.kind == "sendero": continue
        for m in {int(de[x]) for v in T_.query_ball_point(L.fp[::4], 16.) for x in v}:
            M = Rs[m]
            if m >= i or M.kind == "sendero": continue
            d, k = cKDTree(M.fp).query(L.fp); g = d - SPEC[L.kind][1] - SPEC[M.kind][1]; j = np.nonzero((g > 0) & (g < 8.) & ~L.fb & ~M.fb[k])[0]; libre = 4.2 if L.kind == "calle" or M.kind == "calle" else 1.
            for t in np.split(j, np.nonzero(np.diff(j) > 1)[0] + 1):
                if len(t) >= 8: L.junto.append((M, t, k[t], .5 * np.maximum(g[t] - libre, 0.)))
    cuesta = lambda L, h: max(m * float(np.abs(h[(k := min(max(int(l / max(L.fs[1], .5)), 1), len(h) - 1)):] - h[:-k]).max()) / (k * L.fs[1]) for l, m in ((20, 1.), (6, .85)))          # la rampa seguida, y el escalón corto que no se ve en ella
    def tira(L, q, seguida=False):
        """La rasante de una vía. q es cuánto sitio se da a los entronques: en un ramal corto y muy empinado, una salida larga a nivel dejaría una rampa que no se sube."""
        f = dict(L.fijo); n = len(L.fs); z = L.fz.copy(); w = np.where(L.fb, 1e-4, 1.)
        for e, M, dentro in L.une:
            a = 0 if e == 0 else n - 1; g = 1 if a == 0 else -1; d, k = cKDTree(M.fp).query(L.fp)
            if not dentro: k = 0 if k[a] < len(M.fp) / 2 else len(M.fp) - 1; v = 1 if k == 0 else -1; f[a] = float(M.fh[k]); f[a + g] = float(2 * M.fh[k] - M.fh[k + v]); continue          # una detrás de otra: misma cota y misma rampa
            f[a] = float(M.fh[k[a]])                           # en T: a ras de la otra calzada hasta salir de su arcén, y un paso más
            if q <= 0: continue
            j = [int(x) for x in np.nonzero((np.abs(L.fs - L.fs[a]) < 40) & (d < SPEC[M.kind][1] + ARCEN))[0]]; f.update({x: float(M.fh[k[x]]) for x in j}); f.setdefault(min(max(a + g * max(len(j), 1), 0), n - 1), float(M.fh[k[(j[-1] if g > 0 else j[0]) if j else a]])); w *= 1 - .88 * q * (1 - smooth01((np.abs(L.fs - L.fs[a]) - 6) / 30.))
        for M, g_, k_, x_ in L.cruza:
            for x, y in zip(g_, k_):
                if q > .4 or np.linalg.norm(L.fp[x] - M.fp[y]) < SPEC[M.kind][1] + .4: f.setdefault(int(x), float(M.fh[y]))          # en plena cuesta, lo justo: la calzada sin el arcén
            if q > 0: w *= 1 - .88 * q * (1 - smooth01((np.abs(L.fs - L.fs[x_]) - 8) / 30.))
        if seguida and len(f) > 1: j = sorted(f); z = np.interp(np.arange(n), j, [f[x] for x in j]); w[:] = .3; q = -.2          # subida seguida de un extremo a otro: es la menor rampa posible
        for a, v in f.items(): z[a] = v; w[a] = 1e8
        return np.maximum(tiende(z, w, ONDA.get(L.kind, 50.) * (.4 + .6 * q), max(L.fs[1], .5)), 1.2)
    def justa(L, z, st):
        """La rasante de menos obra que no rebasa la rampa st, atada a los puentes, las puertas y las vías a las que llega."""
        paso = max(L.fs[1], .5); f = dict(L.fijo)
        for e, M, dentro in L.une:                             # a ras de la otra calzada hasta salir de su arcén
            a = 0 if e == 0 else len(L.fs) - 1; d, k = cKDTree(M.fp).query(L.fp); f.update({int(x): float(M.fh[k[x]]) for x in np.nonzero((np.abs(L.fs - L.fs[a]) < 40) & (d < SPEC[M.kind][1] + ARCEN))[0]} if dentro else {}); f[a] = float(M.fh[k[a]])
        f.update({int(x): float(M.fh[y]) for M, g_, k_, x_ in L.cruza for x, y in zip(g_, k_) if np.linalg.norm(L.fp[x] - M.fp[y]) < SPEC[M.kind][1] + .4})
        h = _rasante(tiende(z, np.ones(len(L.fs)), 20., paso), st * paso)[0]; w = np.ones(len(h))
        if f: j = np.array(sorted(f)); y = np.array([f[x] for x in j]); D = st * np.abs(L.fs[:, None] - L.fs[j][None]); a, b = (y - D).max(1), (y + D).min(1); h = np.where(a <= b, np.clip(h, a, np.maximum(a, b)), (a + b) / 2); w[j] = 1e8; h[j] = y
        return np.maximum(tiende(h, w, .4 * ONDA.get(L.kind, 50.), paso), 1.2)
    for _ in range(3):
        for L in Rs:
            if L.junto:
                L.fz = L.fz0.copy()
                for M, t, k, lim in L.junto: L.fz[t] = arrima(L.fz[t], M.fh[k], lim)
            tope = {"asfalto": .26, "calle": .26, "tierra": .37, "pista forestal": .41}.get(L.kind, .7); V = []; zn = bil(W.nat, L.fp)
            for q, seg in ((1., False), (.5, False), (.5, True), (0., False), (-.4, False)):
                h = tira(L, q, seg)
                if seg and np.abs(h - zn)[~L.fb].max(initial=0.) > 13.: continue
                V.append(h)
                if cuesta(L, V[-1]) <= tope: break
            if min(cuesta(L, h) for h in V) > 1.1 * tope: V += [h for v in (.93, .8) for h in [justa(L, L.fz, v * tope)] if np.abs(h - zn)[~L.fb].max(initial=0.) < 13.]          # la ladera sube más que lo que se rueda: la calzada sube lo que puede desde sus cabos fijos, y el resto se lo lleva el desmonte
            L.fh = V[-1] if cuesta(L, V[-1]) <= tope else min(V, key=lambda h: cuesta(L, h))
            obra = lambda h: float(np.abs(h - zn)[~L.fb].max(initial=0.))
            if obra(L.fh) > 14.:                               # una trinchera o un dique que se puede evitar subiendo o bajando algo más: se queda la rasante de menos obra de entre las que se ruedan
                V = [h for v in (.6, .75, .9, 1.) for h in [justa(L, zn, v * tope)] if cuesta(L, h) <= max(1.08 * tope, cuesta(L, L.fh)) + 1e-6]; L.fh = min([L.fh, *V], key=lambda h: (max(obra(h), 13.), cuesta(L, h)))
    for L in Rs: L.corta = []
    for L in Rs:                                               # donde una sigue a otra, la primera acaba en seco: su remate redondo dejaría un rellano en la segunda
        for e, M, dentro in L.une:
            if dentro: k = 0 if e == 0 else -1; v = L.fp[k] - L.fp[3 if k == 0 else -4]; L.corta.append((L.fp[k], v / max(np.linalg.norm(v), 1e-6)))
            else: k = 0 if np.linalg.norm(M.fp[0] - L.p[e]) < np.linalg.norm(M.fp[-1] - L.p[e]) else -1; v = M.fp[k] - M.fp[3 if k == 0 else -4]; M.corta.append((M.fp[k], v / max(np.linalg.norm(v), 1e-6)))
    net.lock = np.zeros(W.H.shape, bool); gz, gx = np.gradient(nd.gaussian_filter(W.nat.astype(np.float32), 4.), CELL); net.cae = nd.maximum_filter(np.hypot(gz, gx).astype(np.float32), 15); W.H = W.nat.copy()          # se parte del terreno natural: los terraplenes de los tanteos se deshacen
    if (I := [L.p for L in W.roads if getattr(L, "interior", False)]): u = np.ones(W.H.shape, bool); a = np.rint(np.vstack(I) / CELL).astype(int).clip(0, W.n - 1); u[a[:, 1], a[:, 0]] = False; W.H = np.where(nd.distance_transform_edt(u) * CELL < 26., H0, W.H)
    from .militar import mancha
    pie = np.zeros(W.H.shape, bool)
    for P in getattr(W, "pois", None) or ():                    # el suelo de un recinto y el pie de sus muros no se cavan para tender el talud de su pista: el muro se vencería
        if P["kind"] != "control" and (P.get("F") or {}).get("mundo") is not None: pie |= mancha(W, P["F"]["mundo"], 2.)
    net.pie = smooth01(nd.distance_transform_edt(~pie) * CELL / 6.) if pie.any() else None
    for L in Rs: L.h = np.interp(L.fd, L.fs, L.fh); net.grade(L, R=38., firme=True)
    for L in Rs: [delattr(L, k) for k in ("fs", "fd", "fp", "fz", "fh", "fb", "fijo", "une", "corta", "cruza", "junto", "fz0")]
    del net.cae, net.pie
    W.log["rodadura"] = {"movido_m": round(float(np.abs(W.H - H0)[net.lock].mean()), 3), "max_m": round(float(np.abs(W.H - H0).max()), 2)}


def obras(W):
    """Las obras grandes escogen sitio de la más exigente a la menos; las que alguien ha pedido, antes que las que el mapa añade por su cuenta: lo que nadie pidió no le quita el sitio a lo pedido."""
    from . import aerodromo, electrica, industria, isla, darsena, mercancias, puerto
    T = (("mercancias", mercancias), ("aeropuerto", aerodromo), ("puerto_naval", puerto), ("isla_fortificada", isla), ("puertos", darsena), ("industria", industria), ("electricidad", electrica))
    W.reservas = getattr(W, "reservas", []); W.aero = None
    for k, m in sorted(T, key=lambda t: t[0] not in W.cfg.fijos): m.trazar(W)
    if getattr(W, "exige", False) and (q := sin_sitio(W)): raise NoCabe(q)


def sin_sitio(W):
    """De lo pedido, lo que se ha quedado fuera por no encontrar dónde ponerse."""
    L = W.log; F = W.cfg.fijos; s = "sin sitio"
    return [str(t[0]) for t in L.get("puertos", ()) if isinstance(t, tuple) and "puertos" in F] + [n for k, a, n in (("aeropuerto", "aeródromo", "aeropuerto"), ("puerto_naval", "puerto naval", "puerto naval")) if k in F and isinstance(L.get(a), str)] + ["estación de mercancías"] * ("mercancias" in F and L.get("mercancías") == s) + [n for k, n in (("industria", "zona industrial"), ("electricidad", "subestación")) if k in F and s in L.get(k, ())]


def troncal(W, veto=(), molde=None):
    """Pueblos, ferrocarril y vías principales entre ellos."""
    from . import aerodromo
    cfg = W.cfg; W.crudo = W.H.copy(); settle(W, veto); ferro.trazar(W); obras(W); W.nat = W.H.copy(); W.masas = nd.label(W.nat > .3)[0]; W.desembarcos = []; net = Net(W); net.lock = np.zeros(W.H.shape, bool); net.relleno = None; W.net = net; aerodromo.reserva(W, net); P = np.array([n["p"] for n in W.nuclei]).reshape(-1, 2); size = np.array([n["size"] for n in W.nuclei], int); ex = exits(W, net); big = np.argsort(-size); nb = max(3, int(round(len(P) * .55)))
    # eje principal: salidas del mapa y núcleos mayores
    A = np.vstack([P[big[:nb]]] + [e[None] for e in ex]) if ex else P[big[:nb]]
    H0 = W.H.copy(); [net.add(net.route(A[a], A[b], "asfalto", main=True) or net.route(A[a], A[b], "tierra", main=True)) for a, b in span(A, .0)]          # donde no cabe una carretera sin zanjas, sube un camino
    ext = [e for e in span(P, .9) if e not in span(P, 0.)]
    for a, b in span(P, .0) + ext:
        if not (a in big[:nb] and b in big[:nb]) or (a, b) in ext: net.add(net.route(P[a], P[b], "tierra", main=True))
    if not W.roads: bajada(W, net, P)
    sueltos = [Line(L.kind, L.p.copy(), main=True) for L in W.roads]; As = weld([L for L in W.roads if L.kind == "asfalto"]); Ts = weld([L for L in W.roads if L.kind == "tierra"], As, .3); W.H = H0; net.lock[:] = False; W.roads = []
    for L in As + Ts:                                          # la soldadura no puede torcer un cruce
        x = cruces.straighten(W, W.sites, L.p, L.kind); L.p = x[0] if x and (not net.wet(x[0]) or net.wet(L.p)) else L.p
    for q in W.sites: q["pieza"] = None
    if molde is not None:
        for L in As + Ts + sueltos: L.p = sentido(calca(L.p, molde.trazos), molde.trazos)
    W.trazos = [L.p.copy() for L in As + Ts + sueltos]
    for L in As + Ts: net.add([M for M in sueltos if net.wet(L.p) and M.kind == L.kind and cKDTree(L.p).query(M.p)[0].max() < 25. and not net.wet(M.p)] or [L])          # al soldar dos tramos, la vía puede haberse salido de su puente: entonces se queda como estaba, por tramos
    # la travesía sigue de largo: se rehace la rasante con los tramos ya soldados
    cabos(W); medios(W, net); net.remarca(); return net


def bajada(W, net, P):
    """Un pueblo solo en su isla no tiene adónde ir: su camino es el que baja a la caleta, o el que cruza la isla."""
    h = net.h; c = net.c; k = net.k; sl = slope_deg(h, c); m = W.masas[::k, ::k][: h.shape[0], : h.shape[1]]; mar = nd.distance_transform_edt(h > .4) * c; Z, X = np.mgrid[: h.shape[0], : h.shape[1]] * c
    for p in P:
        d = np.hypot(X - p[0], Z - p[1]); r = azar(W.cfg, "bajada", p); ok = (m == masa(W, p[None])) & (h > 2.2) & (sl < 14) & (d > 180) & (d < 1100) & (np.minimum.reduce([X, Z, W.cfg.size - X, W.cfg.size - Z]) > 60) & (W.river_d[::k, ::k][: h.shape[0], : h.shape[1]] > 24); I = np.argwhere(ok)
        if not len(I): continue
        q = I[:, ::-1] * c; nota = np.abs(mar[ok] - 45) / 60 + np.abs(d[ok] - 480) / 500 + .9 * suerte(q, r); vistos = []
        for i in np.argsort(nota):
            if any(np.linalg.norm(q[i] - v) < 130 for v in vistos): continue
            vistos.append(q[i]); L = net.route(p, q[i], "tierra", main=True, minlen=20)
            if L and net.add(L): W.log["bajada"] = [round(float(x)) for x in q[i]]; break
            if len(vistos) > 14: break


def medios(W, net):
    """Nadie deja medio puente: la vía que muere encima de uno retrocede hasta su orilla, y el sitio queda libre."""
    n = 0; libres = []; cruces.vigentes(W)
    for L in list(W.roads):
        for e in (1, -1):
            for s in W.sites:
                if not s["used"] or not s.get("pieza") or "via" in s: continue
                l = s["pieza"][1] * s["pieza"][3] / 2; p = L.p[::e]; u = (p - s["c"]) @ s["n"]; on = (np.linalg.norm(p - s["c"], axis=1) < l + 1.) & (np.abs(u) < l + .5)
                if not on[0]: continue
                k = int(np.argmin(on)); n += 1; libres.append(s)          # primer punto ya en tierra
                if on.all() or len(p) - k < 5: W.roads = [M for M in W.roads if M is not L]; break
                L.p, L.h, L.bridge = p[k:][::e], L.h[::e][k:][::e], L.bridge[::e][k:][::e]; net.tablero(L)
            if not any(M is L for M in W.roads): break
    for s in libres:                                           # si otra vía sí lo cruza entero, el puente se queda
        if not any(cruces.pasa(M, s) for M in W.roads): s["used"] = False; s["pieza"] = None
    W.log["medios_puentes"] = W.log.get("medios_puentes", 0) + n


def cabos(W, R=9.):
    """Una carretera principal no muere en medio del campo ni frente a un río: el tramo que no lleva a ninguna parte se recorta hasta el último cruce o pueblo."""
    m = W.cfg.size; N = [(n["p"], n["r"] * .75) for n in W.nuclei]; n = 0
    for _ in range(4):
        cambia = False
        for L in list(W.roads):
            A = [M.p for M in W.roads if M is not L]
            if not A: continue
            d = cKDTree(np.vstack(A)).query(L.p)[0]; ok = (d < R) | (L.p < 40).any(1) | (L.p > m - 40).any(1)
            for c, r in N: ok |= np.linalg.norm(L.p - c, axis=1) < r
            i = np.nonzero(ok)[0]
            if not len(i): W.roads = [M for M in W.roads if M is not L]; n += 1; cambia = True; continue
            a, b = int(i[0]), int(i[-1]); a = 0 if a * 5 < 40 else a; b = len(L.p) - 1 if (len(L.p) - 1 - b) * 5 < 40 else b
            if a or b < len(L.p) - 1:
                n += 1; cambia = True
                if b - a < 5: W.roads = [M for M in W.roads if M is not L]
                else: L.p, L.h, L.bridge = L.p[a:b + 1], L.h[a:b + 1], L.bridge[a:b + 1]
        if not cambia: break
    W.log["cabos_recortados"] = n


def islands(W, R=6.):
    """Grupos de vías unidas entre sí, del mayor al menor."""
    P = np.vstack([L.p for L in W.roads]); I = np.concatenate([np.full(len(L.p), i) for i, L in enumerate(W.roads)]); t = cKDTree(P); up = list(range(len(W.roads)))
    def f(x):
        while up[x] != x: x = up[x]
        return x
    for i, L in enumerate(W.roads):
        for e in (0, -1):
            for j in t.query_ball_point(L.p[e], R): up[f(i)] = f(int(I[j]))
    G = {}
    for i in range(len(W.roads)): G.setdefault(f(i), []).append(i)
    return sorted(G.values(), key=lambda g: -sum(len(W.roads[i].p) for i in g))


def masa(W, p):
    """Tierra firme (isla u orilla de la ría) en la que está un trozo de red."""
    q = np.clip(np.rint(np.asarray(p) / CELL).astype(int), 0, W.masas.shape[0] - 1); l = np.bincount(W.masas[q[:, 1], q[:, 0]]); l[0] = 0; return int(l.argmax()) if l.sum() else 0


def salida(W, net, g):
    """La red de una orilla que el mar separa del resto sale del mapa por su lado, como seguiría en la realidad."""
    own = np.vstack([W.roads[i].p for i in g]); m = W.cfg.size
    if np.minimum(own, m - 2 - own).min() < 30: return True
    if any(np.linalg.norm(own - D["p"], axis=1).min() < 12 for D in getattr(W, "desembarcos", [])): return True
    N = net.h.shape[0]; i = np.arange(6, N - 6); E = np.vstack([np.c_[i, i * 0], np.c_[i, i * 0 + N - 1], np.c_[i * 0, i], np.c_[i * 0 + N - 1, i]]); k = net.k; q = np.minimum(E * k, W.masas.shape[0] - 1); E = E[(W.masas[q[:, 1], q[:, 0]] == masa(W, own)) & (net.h[E[:, 1], E[:, 0]] > 2.5) & (W.river_d[q[:, 1], q[:, 0]] > 40)]
    if not len(E): return desembarco(W, net, own)
    d, j = cKDTree(own).query(E * net.c); c = d + 12 * slope_deg(net.h, net.c)[E[:, 1], E[:, 0]]; usados = []
    for o in np.argsort(c):
        if any(np.linalg.norm(E[o] - u) * net.c < 260 for u in usados): continue
        usados.append(E[o]); L = net.route(own[j[o]], E[o] * net.c, "tierra", tag="salida", minlen=20)
        if L and net.add(L): return True
        if len(usados) > 5: break
    return desembarco(W, net, own)


def desembarco(W, net, own):
    """A una isla sin puente se llega en barca: una vereda baja de su red al agua y allí habrá un embarcadero."""
    M = costa.mar(W)
    if not M.any(): return False
    ds, I = nd.distance_transform_edt(~M, return_indices=True); q = np.clip(np.rint(own / CELL).astype(int), 0, M.shape[0] - 1); d = ds[q[:, 1], q[:, 0]] * CELL; vistos = []
    for i in np.argsort(d):
        if d[i] > 170 or len(vistos) > 14: break
        if any(np.linalg.norm(own[i] - v) < 45 for v in vistos): continue
        vistos.append(own[i]); a = I[::-1, q[i, 1], q[i, 0]] * CELL; v = (a - own[i]) / max(np.linalg.norm(a - own[i]), 1e-6); t = np.arange(0, d[i] + 60., 1.); h = bil(W.H, own[i] + v * t[:, None]); k = np.nonzero(h < .85)[0]
        if not len(k) or k[0] < 2 or k[0] + 34 >= len(h) or h[k[0] + 14] > -.6 or h[k[0] + 24:].max() > -.8: continue
        p = own[i] + v * t[k[0] - 1]
        if (p < 60).any() or (p > W.cfg.size - 60).any(): continue
        if t[k[0]] > 14:
            K = net.finish(own[i] + (p - own[i]) * np.linspace(0, 1, 8)[:, None], "sendero", tag="embarcadero")
            if K is None or K.obra > TOPE["sendero"] * 1.4 or not net.add([K]): continue
        W.desembarcos.append({"p": p, "v": v}); return True
    return False


ACCESOS = ("fob", "cop", "op", "campamento", "control", "aeródromo", "puerto naval", "isla fortificada", *CIVILES)          # las únicas vías que acaban en la puerta de una instalación militar: la suya
SERVICIO = ("camino", "enlace", "granja", "cantera", "aserradero", "repetidor", "cabaña", "ruina", "ermita", "caza", "mirador")          # los que nadie echa en falta: si uno sale mal, se busca otro
LABOR = ("", "camino", "enlace", "granja", "cantera", "aserradero", "repetidor", "cabaña", "ruina", "ermita", "caza", "mirador", "cop", "op", "campamento")


def muertos(W, net, R=9.):
    """Un camino de labor acaba en otra vía, en un sitio, en un pueblo, en el agua o en el borde del mapa. Lo que pasa del último cruce y no lleva a nada se recorta."""
    m = W.cfg.size; n = 0; mudo = lambda L: not L.main and L.kind in ("tierra", "pista forestal", "sendero") and L.tag in LABOR and not getattr(L, "interior", False)
    for _ in range(6):
        cambia = False
        for L in [L for L in W.roads if mudo(L)]:
            A = [M.p for M in W.roads if M is not L]
            if not A: break
            A = np.vstack(A); A = A[((A > L.p.min(0) - R) & (A < L.p.max(0) + R)).all(1)]; ok = cKDTree(A).query(L.p)[0] < R if len(A) else np.zeros(len(L.p), bool); ok |= (L.p < 45).any(1) | (L.p > m - 45).any(1)
            for q in W.pois: ok |= np.linalg.norm(L.p - q["p"], axis=1) < 30.
            for N in W.nuclei: ok |= np.linalg.norm(L.p - N["p"], axis=1) < N["r"]
            for D in getattr(W, "desembarcos", []): ok |= np.linalg.norm(L.p - D["p"], axis=1) < 30.
            i = np.nonzero(ok)[0]; a, b = (int(i[0]), int(i[-1])) if len(i) else (0, 0)
            if len(i) and a * 5 < 18 and (len(L.p) - 1 - b) * 5 < 18: continue
            n += 1; cambia = True
            if b - a < 5: W.roads = [M for M in W.roads if M is not L]; W.pois = [q for q in W.pois if q["road"] is not L]
            else: L.p, L.h, L.bridge = L.p[a:b + 1], L.h[a:b + 1], L.bridge[a:b + 1]; net.tablero(L)
        v = vanos(W); n += len(v); W.roads = [L for L in W.roads if not any(L is q for q in v)]
        if not cambia and not v: break
    W.log["cabos_muertos"] = W.log.get("cabos_muertos", 0) + n; return n


def sueltas(W):
    """Trozos de red incomunicados. No lo está una orilla separada por el mar que tiene su propia salida del mapa o su puerto."""
    G = islands(W); n = 0; vistas = {masa(W, np.vstack([W.roads[i].p for i in G[0]]))}
    for g in G[1:]:
        if all(getattr(W.roads[i], "interior", False) for i in g): continue          # la ronda de un aeródromo empalma por el hormigón de la plataforma
        P = np.vstack([W.roads[i].p for i in g]); l = masa(W, P); puerto = any("puerto" in N and np.linalg.norm(P - N["p"], axis=1).min() < 60 for N in W.nuclei) or any(np.linalg.norm(P - D["p"], axis=1).min() < 16 for D in W.desembarcos)
        if l in vistas or np.minimum(P, W.cfg.size - 2 - P).min() > 30 and not puerto: n += 1
        vistas.add(l)
    return n


def rasante(W, L, holgura=1.):
    """Faltas de una vía: obra de más de 16 m en el eje, o rampa que ningún vehículo sube. La calleja que se pisa entre las casas no mueve tierra: va por encima de lo que ya allanaron los solares."""
    out = []; P = np.asarray(L.p)
    if len(P) < 9: return out
    far = np.min([np.linalg.norm(P - s["c"], axis=1) - s["w"] for s in W.sites if s["used"]] or [np.full(len(P), 99.)], 0) > 22; z = bil(W.H, P); d = np.abs(z - bil(W.nat, P)) * far * (not getattr(L, "encima", False)); b_ = getattr(L, "bridge", ()); t = np.where(b_, L.h, z) if len(b_) == len(P) == len(L.h) else z; u = np.abs(t[4:] - t[:-4]) / 20.;          # sobre un puente se rueda por el tablero, no por el lecho
    i, j = int(d.argmax()), int(u.argmax())
    if d[i] > 16 * holgura: out.append(("zanja o dique", L.kind, L.tag, *P[i].round().tolist(), round(float(d[i]), 1)))
    if (u > {"asfalto": .3, "calle": .3, "tierra": .42, "pista forestal": .46}.get(L.kind, .8) * holgura).sum() > 2: out.append(("rampa impracticable", L.kind, L.tag, *P[j].round().tolist(), round(float(u[j]), 2)))
    return out


def rasantes(W):
    """Toda vía se puede subir, y ninguna abre una trinchera ni levanta un dique. Lista de (falta, clase, etiqueta, x, z, medida)."""
    return [f for L in W.roads for f in rasante(W, L)]


def baches(W, quiebro=.3, ladeo=.2, solo=None):
    """Calzadas que no se ruedan bien, sobre el relieve ya acabado: un quiebro de rasante en 4 m, o la calzada caída de lado a lo largo de 8 m. Fuera de puentes y de los propios nudos. Lista de (falta, clase, etiqueta, x, z, medida)."""
    out = []; T = W.cfg.size
    for L in W.roads if solo is None else solo:
        if L.kind == "sendero" or len(L.p) < 5: continue
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L.p, axis=0), axis=1))]; s = np.arange(0, d[-1], 1.); q = np.c_[np.interp(s, d, L.p[:, 0]), np.interp(s, d, L.p[:, 1])]
        if len(s) < 24: continue
        t = nd.gaussian_filter1d(np.gradient(q, axis=0), 2, axis=0); t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9; n = np.c_[-t[:, 1], t[:, 0]] * SPEC[L.kind][1] * .85; ok = ((q > 8) & (q < T - 10)).all(1) & (np.minimum(s, d[-1] - s) > 7)
        for b in getattr(W, "bridges", []): ok &= np.linalg.norm(q - np.array(b[1:3], float), axis=1) > 16
        for i in getattr(L, "x", []): c = W.sites[i]; ok &= np.linalg.norm(q - c["c"], axis=1) > (c["pieza"][1] * c["pieza"][3] / 2 if c.get("pieza") else 0.) + 6
        r = np.clip(q, 3, T - 5); z = nd.uniform_filter1d(bil(W.H, r).astype(float), 3); g = np.gradient(z); k = np.zeros(len(s)); k[2:-2] = np.abs(g[4:] - g[:-4]); l = np.abs(bil(W.H, np.clip(q + n, 3, T - 5)) - bil(W.H, np.clip(q - n, 3, T - 5))) / (2 * SPEC[L.kind][1] * .85)
        for falta, v, tope, largo in (("quiebro en la calzada", k, quiebro, 2), ("calzada ladeada", l, ladeo, 8)):
            m = nd.uniform_filter1d(((v > tope) & ok).astype(float), largo) > .99
            if m.any(): i = int(np.where(m, v, 0).argmax()); out.append((falta, L.kind, L.tag, *q[i].round().tolist(), round(float(v[i]), 2)))
    return out


def nivela_ladeos(W, vueltas=3):
    """Donde la calzada quedó caída de lado porque otra vía pasa más baja o más alta a su vera, se nivela a lo ancho con la cota de su eje y el talud se recoge entre las dos. La otra vía no se mueve. Devuelve los tramos arreglados."""
    n = 0
    for _ in range(vueltas):
        B = [b for b in baches(W) if b[0] == "calzada ladeada"]
        if not B: break
        for _, clase, tag, x, z, _ in B:
            c = np.array([x, z], float); L = min((L for L in W.roads if L.kind == clase and L.tag == tag), key=lambda L: np.linalg.norm(L.p - c, axis=1).min()); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L.p, axis=0), axis=1))]; s = np.arange(0, d[-1], .5); q = np.c_[np.interp(s, d, L.p[:, 0]), np.interp(s, d, L.p[:, 1])]; m = np.linalg.norm(q - c, axis=1) < 22.; q = q[m]
            if len(q) < 10: continue
            h = nd.gaussian_filter1d(bil(W.H, q).astype(float), 6); e = SPEC[clase][1]; a = np.maximum(((q.min(0) - 14.) / CELL).astype(int), 0); b = np.minimum(((q.max(0) + 14.) / CELL).astype(int) + 1, W.n); w = (slice(a[1], b[1]), slice(a[0], b[0])); Z, X = np.mgrid[w]; P = np.c_[X.ravel() * CELL, Z.ravel() * CELL]
            D, k = cKDTree(q).query(P); O = [M.p for M in W.roads if M is not L and (np.abs(M.p - c).max(1) < 50.).any()]; o = cKDTree(resample(np.vstack(O), 1.) if len(O) == 1 else np.vstack([resample(p_, 1.) for p_ in O])).query(P)[0] if O else np.full(len(P), 99.)
            g = np.linalg.norm(q[k] - c, axis=1); v = (1. - smooth01((D - e - .6) / 3.5)) * smooth01((o - 3.6) / 1.8) * (1. - smooth01((g - 13.) / 8.)); H = W.H[w].astype(float); N = H + (h[k].reshape(H.shape) - H) * v.reshape(H.shape); pega(W, w, N.astype(np.float32), "calzada a nivel"); n += 1
    W.log["calzadas_niveladas"] = n; return n


def nivela_quiebros(W, vueltas=4):
    """Donde la rasante cambia de golpe se tiende un acuerdo a lo largo: cada punto de la calzada sube o baja lo que su eje, así que la sección no se toca. Se ensayan varios acuerdos y se queda el que mejor deja a todas las vías del nudo; si ninguno mejora, no se toca nada. Devuelve los tramos arreglados."""
    n = 0; rango = {k: i for i, k in enumerate(CLASE)}
    for u in [0] * vueltas + [1, 1, 2, 2]:                    # lo que no se arregla en veinte metros se reparte en más
        B = [b for b in baches(W, .27 if not u else .3) if b[0] == "quiebro en la calzada"]; hecho = 0; lejos, tope = 9. + 6. * u, 2. + 1.2 * u
        if not B: break
        for _, clase, tag, x, z, _ in B:
            c = np.array([x, z], float); L = min((L for L in W.roads if L.kind == clase and L.tag == tag), key=lambda L: np.linalg.norm(L.p - c, axis=1).min()); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L.p, axis=0), axis=1))]; s = np.arange(0, d[-1], .5); q = np.c_[np.interp(s, d, L.p[:, 0]), np.interp(s, d, L.p[:, 1])]; i = int(np.linalg.norm(q - c, axis=1).argmin()); w = slice(max(i - 60, 0), i + 61); q = q[w]; g = np.abs(np.arange(len(q)) - (i - w.start)) * .5
            if len(q) < 24: continue
            R = [M for M in W.roads if M.kind != "sendero" and (np.abs(M.p - c).max(1) < 60.).any()]; mal = lambda: sum(max(v / {"quiebro en la calzada": .3, "calzada ladeada": .2}[k] - .9, 0.) for k, *_, v in baches(W, .27, solo=R))
            e = SPEC[clase][1]; h = bil(W.H, q).astype(float); a = np.maximum(((q.min(0) - 16.) / CELL).astype(int), 0); b = np.minimum(((q.max(0) + 16.) / CELL).astype(int) + 1, W.n); r = (slice(a[1], b[1]), slice(a[0], b[0])); Z, X = np.mgrid[r]; P = np.c_[X.ravel() * CELL, Z.ravel() * CELL]; D, k = cKDTree(q).query(P); O = [(cKDTree(resample(M.p, 1.)), SPEC[M.kind][1], rango[M.kind] <= rango[clase]) for M in R if M is not L]
            v = 1. - smooth01((g - lejos) / lejos); puente = np.ones(len(P))
            for b_ in getattr(W, "bridges", []): puente *= smooth01((np.linalg.norm(P - np.array(b_[1:3], float), axis=1) - 14.) / 6.)
            C = [((nd.gaussian_filter1d(h, u, mode="nearest") - h) * v, False) for u in (5., 7.5, 10., 16., 24.)[:3 if not u else 5]]
            if L.h is not None and len(L.h) == len(L.p): C.append(((np.interp(s[w], d, np.asarray(L.h, float)) - h) * v, True))          # la rasante de proyecto, si es otra obra la que se ha echado encima
            fija = np.max([(T.query(q)[0] < e_ + .6) & bool(manda) for T, e_, manda in O], 0) if O else np.zeros(len(q), bool); C += [((np.clip(tiende(h, np.where(fija | (v < .02), 1e6, 1.), u, .5), h - tope, h + tope) - h) * v, False) for u in (18., 28., 40., 56.)[:3 if not u else 4]]
            H0 = W.H[r].copy(); m0 = mal(); mejor = (m0 - .02, None)
            for dh, proyecto in C:
                o = np.min([T.query(P)[0] - e_ for T, e_, manda in O if manda or not proyecto] or [np.full(len(P), 99.)], 0)
                for m in ((1. - smooth01((D - e - 1.) / 5.)) * smooth01((o - .2) / 1.6) * puente, (1. - smooth01((D - e - 1.) / 5.)) * smooth01((o + 1.) / 1.6) * puente):
                    W.H[r] = H0 + (nd.gaussian_filter1d(dh, 1.5)[k] * m).reshape(H0.shape)
                    if (y := mal()) < mejor[0]: mejor = (y, W.H[r].copy())
                    if y <= 0.: break
                if mejor[0] <= 0.: break
            W.H[r] = H0
            if mejor[1] is not None: pega(W, r, mejor[1], "acuerdo de rasante"); n += 1; hecho += 1
        if not hecho and u == 2: break
    W.log["quiebros_suavizados"] = n; return n


def huellas(W, net, sin=None):
    """El terreno que movió una vía que ya no existe (o la vía `sin`) vuelve a su ser. Devuelve las vías que pasaban por esa zanja."""
    H1 = W.H; W.H = W.nat.copy(); net.lock = np.zeros(H1.shape, bool); [net.grade(L) for L in W.roads if L is not sin]; H2 = W.H
    m = np.abs(H1 - H2) > .8
    if net.relleno is not None: m &= ~net.relleno
    if not m.any(): W.H = H1; return []
    f = np.maximum(nd.gaussian_filter(nd.binary_dilation(m, iterations=5).astype(np.float32), 2.), m)
    if net.relleno is not None: f *= ~net.relleno
    W.H = (H1 + (H2 - H1) * f).astype(H1.dtype); return [L for L in W.roads if L is not sin and L.kind != "calle" and (bil(f, L.p) > .5).sum() > 2 and np.abs(L.h - bil(W.nat, L.p)).max() > TOPE[L.kind]]


def asienta(W, net, L):
    """Rasantea la vía sobre el terreno natural, no sobre su propia zanja, y pone a la misma cota los ramales que salen de ella."""
    huellas(W, net, L); net.profile(L); net.grade(L)
    for M in W.roads:
        if M is not L and min(np.linalg.norm(L.p - M.p[e], axis=1).min() for e in (0, -1)) < 7: net.profile(M); net.grade(M)


def repasa(W, net):
    """Separar y coser mueve los trazos de sitio: la vía que ya no asienta se rasantea de nuevo, se vuelve a trazar o, si no hace falta, se quita."""
    n = [0, 0, 0]; tocadas = {id(L) for L in huellas(W, net)}
    for L in [L for L in W.roads if id(L) in tocadas or rasante(W, L, .88)]:
        if not any(M is L for M in W.roads): continue
        asienta(W, net, L)
        if rasante(W, L, .88) and L.kind in RAMPA: L.tope = RAMPA[L.kind]; asienta(W, net, L)
        if not rasante(W, L, .88): n[0] += 1; continue
        antes = sueltas(W); R0, P0, H0, K0 = list(W.roads), list(W.pois), W.H.copy(), net.lock.copy(); W.roads = [M for M in W.roads if M is not L]
        nuevas = net.add(net.route(L.p[0], L.p[-1], L.kind, L.tag)) if L.kind != "calle" else []
        llega = lambda p: min(np.linalg.norm(M.p - p, axis=1).min() for M in (nuevas if any(q["road"] is L and np.linalg.norm(q["p"] - p) < 12. for q in P0) else W.roads)) < 8.          # la traza nueva tiene que llegar adonde iba la vieja: si acaba en una puerta, hasta la puerta
        if nuevas and not any(rasante(W, M) for M in nuevas) and sueltas(W) <= antes and llega(L.p[0]) and llega(L.p[-1]): [q.__setitem__("road", min(nuevas, key=lambda M: np.linalg.norm(M.p - q["p"], axis=1).min())) for q in W.pois if q["road"] is L]; n[1] += 1; continue
        W.H, net.lock = H0, K0; W.roads = [M for M in R0 if M is not L]; W.pois = [q for q in P0 if q["road"] is not L]
        if rasante(W, L, .97) and sueltas(W) <= antes and not L.main: n[2] += 1          # una obra grande, pero dentro de lo admitido, no es motivo para dejar sin camino lo que servía
        else: W.roads, W.pois = R0, P0
    hw = lambda L: SPEC[L.kind][1]; fijas = set()
    for _ in range(16):                                        # roces que no se han podido separar: la vía menor se aparta un paso; si no cabe, sobra
        B = [(L, M, c) for L, M, c in ((W.roads[a], W.roads[b], c) for a, b, _, c in encuentros.montadas(W.roads, hw)) if (id(L), id(M)) not in fijas]
        if not B: break
        L, M, c = B[0]; fijas.add((id(L), id(M))); L, M = sorted((L, M), key=lambda q: (encuentros.RANGO[q.kind], len(q.p))); m = M.p[np.linalg.norm(M.p - c, axis=1).argmin()]; k = np.linalg.norm(L.p - c, axis=1).argmin(); v = L.p[k] - m; old, h0 = L.p, L.h; hecho = False
        if np.linalg.norm(v) > .3 and not any(np.linalg.norm(L.p - W.sites[x]["c"], axis=1)[max(k - 6, 0):k + 7].min() < 20 for x in getattr(L, "x", [])):
            e = np.minimum(np.arange(len(old)), np.arange(len(old))[::-1]); w = np.exp(-(np.linalg.norm(old - c, axis=1) / 11.) ** 2) * smooth01(e / 3.)
            for paso in (1., 2., 3.2, 4.6):
                L.p = old + v / np.linalg.norm(v) * (w * paso)[:, None]
                if not any({id(W.roads[a]), id(W.roads[b])} == {id(L), id(M)} for a, b, _, _ in encuentros.montadas(W.roads, hw)): hecho = True; break
        if hecho: net.profile(L); net.grade(L); n[0] += 1; continue
        L.p, L.h = old, h0; antes = sueltas(W); R0, P0 = W.roads, W.pois
        for q in (L, M):
            if q.main or q.kind == "calle": continue
            W.roads = [x for x in R0 if x is not q]; W.pois = [x for x in P0 if x["road"] is not q]
            if sueltas(W) <= antes: n[2] += 1; break
            W.roads, W.pois = R0, P0
    W.log["repaso"] = {"rasanteadas": n[0], "retrazadas": n[1], "quitadas": n[2]}


def lazo(L, vuelta=36.):
    """¿Vuelve la vía a pasar a su propia vera? (desde, hasta) del rodeo que sobra, o None. Dos calzadas a tres metros y a distinta altura no son una revuelta: son una pared en medio del camino."""
    if L.kind == "sendero" or len(L.p) < 9 or getattr(L, "interior", False): return None
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L.p, axis=0), axis=1))]; D = np.linalg.norm(L.p[:, None] - L.p[None], axis=2); m = (D < 2 * SPEC[L.kind][1] + 3.5) & (l[None] > l[:, None] + vuelta)
    if D[0, -1] < 1.5 and l[-1] > 150.: m &= l[:, None] + l[-1] - l[None] > 50.          # una ronda que sale de un cruce y vuelve al mismo cierra una manzana; en ese cruce sus dos ramas son dos calles
    if not m.any(): return None
    i, j = np.nonzero(m); k = int(np.argmin(D[i, j])); return int(i[k]), int(j[k])


def endereza(W, net):
    """Una vía que se cruza consigo misma ataja por el cruce; un camino de labor que pisa un arroyo donde no hay puente se vuelve a trazar por donde lo haya y, si no hace falta a nadie, se quita. Devuelve (lazos, vados)."""
    n = [0, 0]
    for L in list(W.roads):
        for _ in range(3):
            if (q := lazo(L)) is None: break
            p = np.vstack([L.p[:q[0] + 1], L.p[q[1]:]])
            if len(p) < 4: break
            e = p[[0, -1]].copy(); p = resample(p, 5.); g = nd.gaussian_filter1d(p, 2.2, axis=0, mode="nearest"); d = np.linalg.norm(p - L.p[q[0]], axis=1); c = np.minimum(np.arange(len(p)), np.arange(len(p))[::-1]); p = p + (g - p) * ((1. - smooth01((d - 25.) / 15.)) * smooth01(c / 4.))[:, None]; p[0], p[-1] = e
            if net.wet(p) and not net.wet(L.p): break
            L.p = p; L.h = None; net.tablero(L); net.profile(L); net.grade(L); n[0] += 1
    for L in [L for L in W.roads if not L.main and L.kind != "calle" and not castrense(L) and not getattr(L, "interior", False) and net.wet(L.p, L.kind)]:
        if not any(M is L for M in W.roads): continue
        antes = sueltas(W); R0, P0, H0, K0 = list(W.roads), list(W.pois), W.H.copy(), net.lock.copy(); W.roads = [M for M in W.roads if M is not L]
        nuevas = [M for M in net.add(net.route(L.p[0], L.p[-1], L.kind, L.tag)) if any(M is x for x in W.roads)]
        if nuevas and not any(net.wet(M.p, M.kind) or rasante(W, M) for M in nuevas) and sueltas(W) <= antes: [q.__setitem__("road", min(nuevas, key=lambda M: np.linalg.norm(M.p - q["p"], axis=1).min())) for q in W.pois if q.get("road") is L]; n[1] += 1; continue
        W.H, net.lock = H0, K0; W.roads = [M for M in R0 if M is not L]; W.pois = [q for q in P0 if q.get("road") is not L]
        if sueltas(W) <= antes: n[1] += 1
        else: W.roads, W.pois = R0, P0
    W.log["trazos_enderezados"] = [a + b for a, b in zip(W.log.get("trazos_enderezados", [0, 0]), n)]; return n


def alarga(W, net, a, b):
    """Dos cabos que se quedaron a unos pasos: la vía que muere ahí sigue de frente hasta la otra. Un enlace tan corto no cabe como vía aparte."""
    for u, v in ((a, b), (b, a)):
        for L in W.roads:
            for e in (0, -1):
                if np.linalg.norm(L.p[e] - u) > 1. or len(L.p) < 4 or getattr(L, "interior", False): continue
                k = min(3, len(L.p) - 1); t = L.p[e] - L.p[k if e == 0 else -1 - k]; g = v - L.p[e]; l = float(np.linalg.norm(g))
                if t @ g < .35 * np.linalg.norm(t) * l: continue          # solo si no obliga a doblar en seco
                q = L.p[e] + g * np.linspace(0, 1, max(2, int(np.ceil(l / 5.)) + 1))[1:, None]
                if net.wet(np.vstack([L.p[[e]], q]), L.kind): continue
                L.p = np.vstack([q[::-1], L.p]) if e == 0 else np.vstack([L.p, q]); L.h = None; L.x = cruces.crossing(W.sites, L.p, L.kind); net.profile(L); net.grade(L); return True
    return False


def sew(W, net, tries=200):
    """Ninguna vía queda suelta. Cada trozo aislado se enlaza por su propia orilla con la vía ajena que menos cuesta; si no hay salida y no vive nadie, se quita con lo que servía."""
    n = gone = 0; done = set(); k = int(8 / CELL); seco = (W.H[::k, ::k] > W.alto(1.6)) & (W.river_d[::k, ::k] > 9); lab = nd.label(seco)[0]; m = lab.shape[0] - 1; orilla = lambda q: lab[tuple(np.clip(np.rint(q / 8.).astype(int), 0, m).T[::-1])]; hub = np.array([N["p"] for N in W.nuclei]).reshape(-1, 2); vecinal = lambda g: any(W.roads[i].main or W.roads[i].tag not in (*SERVICIO, "bajada al río", "calleja") for i in g)          # ¿sirve a un pueblo, o es un camino de labor que pasa cerca?
    for _ in range(tries):
        G = [g for g in islands(W)]; G = [G[0]] + [g for g in G[1:] if id(W.roads[g[0]]) not in done]
        if len(G) < 2: break
        antes = len(islands(W)); g = G[-1]; done.add(id(W.roads[g[0]])); mine = set(g); own = np.vstack([W.roads[i].p for i in g]); rest = np.vstack([L.p for i, L in enumerate(W.roads) if i not in mine]); rest = rest[near(W.river_d, rest) > 14]; own, rest = ajenos(W, own), ajenos(W, rest)          # del menor al mayor: las piezas pequeñas se juntan entre sí y crecen
        To, Tr = cKDTree(own), cKDTree(rest); aparte = masa(W, own) not in {masa(W, np.vstack([W.roads[i].p for i in h])) for h in islands(W) if h[0] not in mine} and len(own) > 250 and Tr.query(own)[0].min() > 150
        if aparte: salida(W, net, g); continue                 # la otra orilla del fiordo: no se cose, se le da salida
        best = min((W.roads[i].kind for i in g), key=lambda k_: -encuentros.RANGO[k_]); kind = {"asfalto": "tierra", "calle": "tierra"}.get(best, best); a_, b_ = orilla(own), orilla(rest); C = []
        for misma in (True, False):                            # primero sin cruzar el agua
            for l in np.unique(a_[a_ > 0]) if misma else (0,):
                A = own[a_ == l][::3] if misma else own[::4]; B = rest[b_ == l] if misma else rest
                if not len(A) or not len(B): continue
                d, j = cKDTree(B).query(A); o = np.argsort(d); sel = []
                for i in o:                                    # salidas repartidas por el trozo, no todas en el mismo punto
                    if all(np.linalg.norm(A[i] - A[q]) > 45 for q in sel): sel.append(i)
                    if len(sel) == (6 if misma else 4): break
                C += [(d[i], A[i], B[j[i]]) for i in sel]
        ok = False; pobl = len(hub) and cKDTree(hub).query(own)[0].min() < 60 and vecinal(g)
        if len(C) and (c_ := min(C, key=lambda q: q[0]))[0] < 24. and alarga(W, net, c_[1], c_[2]): ok = len(islands(W)) < antes; n += ok
        for tipo, lim in [] if ok else [(t_, TOPE[t_]) for t_ in dict.fromkeys((kind, "pista forestal", "sendero"))] + ([(t_, m_) for m_ in (9., 16.) for t_ in dict.fromkeys((kind, "pista forestal"))] if pobl else []):          # a un pueblo se llega aunque haya que abrir una trinchera en la cornisa
            for d, a, b in C:
                for K in (net.finish(a + (b - a) * np.linspace(0, 1, 8)[:, None], tipo, tag="enlace") if d < 90 else None, "ruta"):
                    if K is None: continue
                    if K == "ruta": K = net.enlace(a, b, tipo, To, Tr)
                    if K is None or bil(W.H, K.p[~np.array([any(np.linalg.norm(q - W.sites[i]["c"]) < W.sites[i]["w"] + 9 for i in cruces.crossing(W.sites, K.p, K.kind) if W.sites[i].get("mar")) for q in K.p], bool)]).min(initial=99.) < W.alto(1.6) or K.obra > lim or net.wet(K.p, K.kind): continue
                    N = net.add([K]) or []; ok = len(islands(W)) < antes; n += ok
                    if not ok: W.roads = [L for L in W.roads if not any(L is q for q in N)]; continue          # el enlace que no une nada no se deja puesto
                    break
                if ok: break
            if ok: break
        if ok: done.discard(id(W.roads[g[0]]) if g[0] < len(W.roads) else 0); continue
        if pobl: continue          # hay pueblo: se queda, y la auditoría lo dirá
        bad = {id(W.roads[i]) for i in g}; W.roads = [L for L in W.roads if id(L) not in bad]; W.pois = [q for q in W.pois if id(q["road"]) not in bad]; gone += 1
    for g in islands(W)[1:]:                                   # restos sin pueblo que hayan quedado al coser
        q_ = np.vstack([W.roads[i].p for i in g])
        if len(hub) and cKDTree(hub).query(q_)[0].min() < 60 and vecinal(g) or len(q_) > 250 and masa(W, q_) != masa(W, np.vstack([W.roads[i].p for i in islands(W)[0]])): continue
        bad = getattr(W, "_restos", set()) | {id(W.roads[i]) for i in g}; W._restos = bad
    if (bad := W.__dict__.pop("_restos", None)): W.roads = [L for L in W.roads if id(L) not in bad]; W.pois = [q for q in W.pois if id(q["road"]) not in bad]; gone += 1
    W.log["red"] = {"cosidos": n, "quitados": gone, "sueltos": sueltas(W)}


def lanes(W, net, guion=None):
    """Caminos de labor, pistas y veredas: el tejido que hace que ningún rincón útil quede sin acceso.

    Se busca una y otra vez el sitio aprovechable más apartado y se pasa un camino por él, de una vía a otra. Donde no hay salida, el
    camino acaba en algo: una granja, una cabaña, una ermita, un puesto de caza."""
    cfg = W.cfg; h = net.h; n = h.shape[0]; campo, turno = azar(cfg, "caminos").random((2, n, n)); km2 = float(W.land.mean()) * (cfg.size / 1000) ** 2; sl = nd.uniform_filter(slope_deg(nd.gaussian_filter(h, 1), 8.), 5); X, Z = np.meshgrid(np.arange(n) * 8., np.arange(n) * 8.); edge = np.minimum.reduce([X, Z, cfg.size - X, cfg.size - Z]); use = (h > 2.6) & (edge > 45) & (sl < 25) & (W.river_d[::4, ::4] > 24) & ~W.veto[::4, ::4]; km = lambda: sum(len(L.p) for L in W.roads if not castrense(L)) * .005 / km2; sitios = lambda: sum("F" not in q for q in W.pois); made = 0
    from . import militar
    for q in W.pois:                                           # nadie atraviesa una granja, una cantera o un puesto
        if "F" in q:
            if q["kind"] != "control": militar.cierra(net, q["F"]["mundo"], 12.)
            continue
        c = q["p"] + q["dir"] * 26; net.extra[np.hypot(X - c[0], Z - c[1]) < {"cantera": 62, "granja": 54, "puesto militar": 48}.get(q["kind"], 30)] += 60.
    S_ = np.array([N["p"] for N in W.nuclei]); fail = 0; tope = max(190, int(11.3 * km2)); lejos = None; llano = np.exp(-(sl / 15.) ** 2); suelto = campo ** .5

    def remata(Ls):
        """Los cabos sueltos acaban en un destino."""
        for L in Ls:
            for e in (0, -1):
                p = L.p[e]
                if (p < 40).any() or (p > cfg.size - 40).any() or near(W.veto, p[None])[0] or net.snap(p, L, 14.) or sitios() >= tope or any(np.linalg.norm(p - c) < 6. for c in net.cortes): continue          # ni una caseta de caza al pie de una alambrada militar, ni una cabaña donde una base ha cortado el paso: ese cabo se recorta luego hasta el último cruce
                s = bil(sl, p, 8.)[0]; o = np.array([np.linalg.norm(g["p"] - p) for g in W.pois if g["kind"] == "granja"] or [999.]).min(); k = "granja" if s < 6.5 and pide(cfg, "granja") > 0 and o > 420 / pide(cfg, "granja") ** .5 and L.kind != "sendero" else str(azar(cfg, "cabo", p).choice(FONDO, p=fondos(cfg))); t = tangents(L.p)[e] * (1 if e else -1); W.pois.append({"kind": k, "p": p, "dir": t, "road": L}); c_ = p + t * 26; net.extra[np.hypot(X - c_[0], Z - c_[1]) < (54 if k == "granja" else 30)] += 60.
    if guion is not None:                                      # los del gemelo, uno a uno; el que choca con una instalación la rodea, y solo en sus alrededores se abren otros
        for paso, kind, c0, q in guion:
            if paso != "camino": continue
            if L := net.add(net.repite(c0)): remata(L); made += 1
        use &= net.entorno(330.)
    while km() < cfg.ways * .94 and made < 260 and fail < 60:
        u = np.ones((n, n), bool); a = np.clip(np.rint(np.vstack([L.p for L in W.roads]) / 8.).astype(int), 0, n - 1); u[a[:, 1], a[:, 0]] = False; lejos = _lejos(u, lejos); w = use * np.clip(lejos[1] - 55, 0, 420) * llano * suelto
        if w.max() < 6: break
        z, x = np.divmod(int(np.argmax(np.floor(np.log(np.maximum(w, 1.)) / .5) + turno)), n); q = np.array([x, z]) * 8.; r = azar(cfg, "camino", q); A = dry(W, civil=True); D = np.linalg.norm(A - q, axis=1); i = int(np.argmin(D * (1. + .25 * suerte(A, r)))); a = A[i];          # de lo más apartado, por escalones, el que le toque: el turno de un rincón no depende de lo que pase en otro
        far = np.linalg.norm(S_ - q, axis=1).min(); s = sl[z, x]; kind = str(r.choice(["tierra", "pista forestal", "sendero"], p=[.42, .38, .2] if s < 7.5 and far < 1000 else [.16, .5, .34] if s < 12 else [.03, .34, .63]))
        v = (q - a) / max(D[i], 1); c = ((A - q) @ v) / np.maximum(D, 1); K = np.nonzero((c > .1) & (D < 640) & (np.linalg.norm(A - a, axis=1) > 160))[0]; lleno = sitios() >= tope; u_ = r.random(); through = len(K) and (lleno or u_ < .86); ij = []
        if through:
            o = K[np.argsort(D[K] * (1. + .5 * suerte(A[K], r)) * (1.6 - c[K]))]; B = []
            for i in o:                                        # si la vuelta corre junto a la ida, se prueba otra salida
                if all(np.linalg.norm(A[i] - b) > 140 for b in B): B.append(A[i])
                if len(B) == 4: break
            for b in B:
                ij = net.path([a, q, b], kind)
                if len(ij) < 7 or not en_balde(np.c_[ij % n, ij // n] * 8.): break
                ij = []
        if not len(ij) and not lleno: ij = net.path([a, q], kind)          # sin salida: se queda en la ida y acaba en un destino
        Ls = net.tract(ij, kind, "camino", False, 70) if len(ij) > 6 else []
        Ls = [L for L in Ls if not en_balde(L.p, 40.)]
        if not Ls: use[np.hypot(X - q[0], Z - q[1]) < 40] = False; fail += 1; continue
        c0 = net.apunta(Ls); Ls = net.add(Ls)
        if not Ls: use[np.hypot(X - q[0], Z - q[1]) < 40] = False; fail += 1; continue
        if net.guion is not None: net.guion.append(("camino", kind, c0, q))
        made += 1; remata(Ls)
    muertos(W, net); W.log["caminos"] = made; W.log["calzadas_separadas"] = (len(net.montas), round(sum(m[0] for m in net.montas))); t = {}
    for L in W.roads: t[L.kind] = t.get(L.kind, 0) + len(L.p) * .005
    W.log["vías_km_km2"] = {k: round(v / km2, 2) for k, v in t.items()}


def embank(W, net, L, i, g, up=1.45, flat=24., out=46.):
    """Terraplén del frente fluvial: en una orilla baja el paseo se levanta sobre relleno, a salvo de las crecidas, y muere tierra adentro."""
    R = out + float(L.w.max()) + 24.; c = L.p[i];          # hasta 20 m más allá de los cabos y «out» desde la orilla, por ancho que sea el río
    lo = np.maximum(((c.min(0) - R) / CELL).astype(int), 0); hi = np.minimum(((c.max(0) + R) / CELL).astype(int) + 2, W.n); w = (slice(lo[1], hi[1]), slice(lo[0], hi[0])); H = W.H[w]; Z, X = np.mgrid[w]; q = np.c_[X.ravel(), Z.ravel()] * CELL
    p = resample(L.p, 1.); t = tangents(p); n = np.c_[-t[:, 1], t[:, 0]] * g; k = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L.p, axis=0), axis=1))]; s = np.linspace(0, k[-1], len(p)); _, j = cKDTree(p).query(q); v = q - p[j]; x = np.sign((v * n[j]).sum(1)) * np.linalg.norm(v, axis=1) - np.interp(s, k, L.w)[j]; y = np.interp(s, k, L.y)[j]          # distancia de verdad: por fuera de un recodo, la normal se queda corta y el relleno llegaba al borde del trozo
    e = np.maximum(k[i[0]] - s[j], s[j] - k[i[-1]]); sm = lambda a: np.clip(a, 0, 1) ** 2 * (3 - 2 * np.clip(a, 0, 1)); f = sm((x + .5) / 1.2) * sm((out - x) / (out - flat)) * sm(1 - e / 20.); d = nd.distance_transform_edt(~net.lock[w]).ravel() * CELL; f *= sm((d - 1) / 12.)
    pega(W, w, H + (s_ := np.maximum((y + up - H.ravel()) * f, 0).reshape(H.shape)), "paseo"); net.relleno = np.zeros(W.H.shape, bool) if net.relleno is None else net.relleno; net.relleno[w] |= s_ > .02


def riverside(W, net):
    """Paseo fluvial: solo donde el pueblo da al río en un frente largo, llano y seguido, y no en todos los pueblos que podrían tenerlo.

    Si ya hay una vía bordeando el agua, el paseo se apoya en ella; si no, se abre una calle ribereña enlazada con la red. Las demás
    calles crecen después, así que las casas acaban mirando al río."""
    r = rng(W.cfg, "paseo"); C = []; roads = [L for L in W.roads if L.kind in ("asfalto", "tierra", "calle")]; T = cKDTree(np.vstack([L.p for L in roads])); own = np.concatenate([np.full(len(L.p), i) for i, L in enumerate(roads)]); tan = np.vstack([tangents(L.p) for L in roads]); br = np.array([s["c"] for s in W.sites if s["used"]] or [[-999., -999.]]); tb = cKDTree(br)
    for k, N in enumerate(W.nuclei):
        if N["size"] < 14: continue
        for j, L in enumerate(W.rivers):
            d = np.linalg.norm(L.p - N["p"], axis=1)
            if d.min() > N["r"] * 1.15 or len(L.p) < 24: continue
            q = np.c_[nd.gaussian_filter1d(L.p[:, 0], 4., mode="nearest"), nd.gaussian_filter1d(L.p[:, 1], 4., mode="nearest")]; t = tangents(q); n = np.c_[-t[:, 1], t[:, 0]]; g = float(np.sign(((N["p"] - L.p) * n)[np.argmin(d)].sum()) or 1.); at = lambda x: L.p + n * g * (L.w + x)[:, None]
            ax = at(15.); z = [bil(W.H, at(x)) - L.y for x in (5., 9., 15., 21.)]; m = W.cfg.size; dr, ir = T.query(ax); par_ = np.abs((tan[ir] * t).sum(1)); edge = dr < 11; ok = (d < N["r"] * 1.45) & (np.minimum.reduce(z[1:]) > .08) & (np.maximum.reduce(z) < 5.2) & (np.abs(z[3] - z[1]) < 2.9) & (tb.query(L.p)[0] > 21) & (ax > 60).all(1) & (ax < m - 60).all(1) & ~(edge & (par_ < .8)) & (np.arange(len(d)) > 3)
            sp = np.linalg.norm(np.gradient(ax, axis=0), axis=1) / 5.; ok &= sp > .45; ok = nd.binary_closing(ok, iterations=1) & (tb.query(L.p)[0] > 21); lab, c = nd.label(ok)
            for s in range(1, c + 1):
                i = np.nonzero(lab == s)[0]
                if len(i) * 5 > 250: o = np.clip(int(np.argmin(d[i])) - 25, 0, len(i) - 50); i = i[o: o + 50]
                ln = np.linalg.norm(np.diff(ax[i], axis=0), axis=1).sum() if len(i) > 1 else 0
                if ln < 72: continue
                C.append((ln * (N["size"] / 30) ** .5 * np.exp(-np.maximum(d[i].min() / N["r"] - .5, 0)), k, j, g, i, ax[i], float((edge & (par_ >= .8))[i].mean()), ir[i]))
    C.sort(key=lambda q: -q[0]); towns = {q[1] for q in C}; quota = int(np.clip(round(len(towns) * .6), min(len(towns), 1), 3)); done = {}
    for sc, k, j, g, i, A, along_, ir in C:
        if len(done) >= quota or k in done: continue
        N = W.nuclei[k]; P = W.rivers[j]; H1 = W.H.copy(); embank(W, net, P, i, g)
        if along_ < .6:                                        # abre la calle: los dos cabos buscan la red tierra adentro
            out = []; o_ = (A[len(A) // 2] - P.p[i[len(i) // 2]]); o_ /= np.linalg.norm(o_)
            for e, f in ((A[0], A[0] - A[min(4, len(A) - 1)]), (A[-1], A[-1] - A[-min(5, len(A))])):
                f = f / np.linalg.norm(f); v = T.data - e; ln = np.linalg.norm(v, axis=1); c1, c2 = (v @ o_) / np.maximum(ln, 1), (v @ f) / np.maximum(ln, 1); m = (ln > 16) & (ln < 190) & (c1 > .15) & (c2 > -.5) & (near(W.river_d, T.data) > 24); best = None
                for h in np.nonzero(m)[0][np.argsort((ln * (1.5 - .5 * c1))[m])][:60]:
                    u = np.linspace(0, 1, 16)[:, None]; w = e + u * v[h]
                    if near(W.river_d, w).min() < 17 or np.abs(np.diff(bil(W.H, w))).max() / (ln[h] / 15) > .2: continue
                    best = T.data[h]; break
                out.append(best)
            if out[0] is None and out[1] is None: W.H = H1; continue
            p = np.vstack(([out[0][None]] if out[0] is not None else []) + [A] + ([out[1][None]] if out[1] is not None else [])); K = net.finish(p, "calle", tag="ribera")
            if K is None: W.H = H1; continue
            net.add([K])
            if len(A) * 5 > 120:                               # y una calle por el medio, que será el eje de la plaza del paseo
                e = A[len(A) // 2]; v = T.data - e; ln = np.linalg.norm(v, axis=1); m = (ln > 26) & (ln < 150) & (v @ o_ / np.maximum(ln, 1) > .8)
                for h in np.nonzero(m)[0][np.argsort(ln[m])][:25]:
                    w = e + np.linspace(0, 1, 14)[:, None] * v[h]
                    if np.abs(np.diff(bil(W.H, w))).max() / (ln[h] / 13) < .2 and min(np.linalg.norm(K.p[x] - T.data[h]) for x in (0, -1)) > 34: M = net.finish(np.vstack([e, w[5], w[9], T.data[h]]), "calle", tag="calle"); M is not None and net.add([M]); break
        else:
            for x in {int(own_) for own_ in own[ir]}: roads[x].ribera = True
        N["paseo"] = {"r": j, "g": g, "i": (int(i[0]), int(i[-1]))}; done[k] = round(len(A) * 5)
    W.log["paseos"] = {"pueblos_con_frente": len(towns), "hechos": done}


def link_ends(W, net, reach=75.):
    """Una vía del pueblo que muere cerca de otra se prolonga hasta ella, siempre que siga hacia delante y no cruce agua ni casas."""
    n = 0
    for L in [L for L in W.roads if L.kind in ("asfalto", "tierra", "calle")]:
        for e in (0, -1):
            p = L.p[e]; f = -tangents(L.p)[e] if e == 0 else tangents(L.p)[e]; A = [M for M in W.roads if M is not L]; d = [np.linalg.norm(M.p - p, axis=1) for M in A]
            if min(x.min() for x in d) < 9 or (p < 40).any() or (p > W.cfg.size - 40).any(): continue
            best = None
            for M, x in zip(A, d):
                for i in np.nonzero(x < reach)[0]:
                    c = (M.p[i] - p) @ f / max(x[i], 1e-6)
                    if c > .35 and (best is None or x[i] * (1.6 - c) < best[0]): best = (x[i] * (1.6 - c), M.p[i])
            if best is None: continue
            q = best[1]; m = p + f * np.linalg.norm(q - p) * .5; u = np.linspace(0, 1, 12)[:, None]; c = (1 - u) ** 2 * p + 2 * u * (1 - u) * m + u ** 2 * q
            if near(W.river_d, c).min() < 20 or np.ptp(bil(W.H, c)) > 6: continue
            K = net.finish(c, L.kind if L.kind != "asfalto" else "asfalto", tag="enlace")
            if K is not None: net.add([K]); n += 1
    W.log["enlaces"] = n


def weld(Ls, base=(), cm=-.1, R=16.):
    """Une los tramos de carretera que se encuentran de frente en un núcleo y redondea el encuentro."""
    Ls = list(Ls); out_ = lambda L, e: (lambda v: v / max(np.linalg.norm(v), 1e-6))(L.p[min(7, len(L.p) - 1)] - L.p[0] if e == 0 else L.p[-min(8, len(L.p))] - L.p[-1])
    while True:
        best = None
        for i in range(len(Ls)):
            for j in range(i):
                for a in (0, -1):
                    for b in (0, -1):
                        if np.linalg.norm(Ls[i].p[a] - Ls[j].p[b]) < R:
                            c = out_(Ls[i], a) @ out_(Ls[j], b)
                            if c < cm and (best is None or c < best[0]): best = (c, i, j, a, b)
        if best is None: break
        _, i, j, a, b = best; p = Ls[i].p if a == -1 else Ls[i].p[::-1]; q = Ls[j].p if b == 0 else Ls[j].p[::-1]; k = min(9, len(p) // 2 - 1, len(q) // 2 - 1); p, q = p[:-k], q[k:]; t0 = p[-1] - p[-3]; t1 = q[2] - q[0]; D = np.linalg.norm(q[0] - p[-1]); t0, t1 = t0 / np.linalg.norm(t0) * D, t1 / np.linalg.norm(t1) * D; u = np.linspace(0, 1, 2 * k + 1)[1:-1, None]
        m = (2 * u ** 3 - 3 * u ** 2 + 1) * p[-1] + (u ** 3 - 2 * u ** 2 + u) * t0 + (3 * u ** 2 - 2 * u ** 3) * q[0] + (u ** 3 - u ** 2) * t1; L = Line(Ls[i].kind, resample(np.vstack([p, m, q]), 5), main=True, tag=Ls[i].tag); Ls = [x for h, x in enumerate(Ls) if h not in (i, j)] + [L]
    for L in Ls:                                               # los ramales vuelven a tocar la travesía redondeada
        for e in (0, -1):
            o = [(np.linalg.norm(M.p - L.p[e], axis=1).min(), M) for M in [*Ls, *base] if M is not L]; o = min(o, key=lambda t: t[0]) if o else (99, None)
            if .5 < o[0] < R + 14: v = o[1].p[np.argmin(np.linalg.norm(o[1].p - L.p[e], axis=1))] - L.p[e]; w = np.exp(-np.arange(len(L.p)) / 4.)[:, None]; L.p = resample(L.p + (w if e == 0 else w[::-1]) * v, 5)
    return Ls


def span(P, extra):
    """Árbol mínimo más los enlaces de Delaunay que evitan rodeos (grafo de Gabriel)."""
    n = len(P)
    if n < 2: return []
    E = {tuple(sorted((int(t[i]), int(t[j])))) for t in Delaunay(P).simplices for i, j in ((0, 1), (1, 2), (0, 2))} if n > 3 else {(i, j) for i in range(n) for j in range(i)}
    d = lambda e: np.linalg.norm(P[e[0]] - P[e[1]]); E = sorted(E, key=d); p = list(range(n)); out = []
    def f(x):
        while p[x] != x: x = p[x]
        return x
    for e in E:
        a, b = f(e[0]), f(e[1]); mid = (P[e[0]] + P[e[1]]) / 2; gab = (np.linalg.norm(np.delete(P, e, 0) - mid, axis=1) > d(e) / 2 * (2 - extra)).all() if extra else False
        if a != b: p[a] = b; out.append(e)
        elif gab: out.append(e)
    return out


def streets(W, net, N):
    """Crece las calles del núcleo desde la vía que lo cruza hasta tener frente para sus edificios."""
    Fo = caracter.forma(N, poblados.FORMA[N["forma"]]); trama = caracter.trama(N); need = N["size"] * Fo.frente * trama[0] + 30. * caracter.publicos(W, N); R = N["r"]; c = N["p"]; H = net.h; lim = W.cfg.size - 40; eje = None
    for t in range(420):
        r = azar(W.cfg, "calles", c, t); A = [L for L in W.roads if L.kind in ("asfalto", "tierra", "calle")]; P = np.vstack([L.p for L in A]); own = np.concatenate([np.full(len(L.p), i) for i, L in enumerate(A)]); k_ = np.concatenate([np.arange(len(L.p)) for L in A]); ins = np.linalg.norm(P - c, axis=1) < R
        if ins.sum() * 10 >= need or ins.sum() < 4: break
        w = ins * np.where(np.array([L.kind != "calle" for L in A])[own], 2., 1.) * np.exp(-trama[1] * np.linalg.norm(P - c, axis=1) / R); k = np.nonzero(w)[0]; j = k[rifa(w[k], suerte(P[k], r))]; r = azar(W.cfg, "calle", P[j], t); L = A[own[j]]; q = P[j]; tt = tangents(L.p)[k_[j]]; nrm = np.array([-tt[1], tt[0]]) * r.choice([-1, 1])
        J = np.array([e.p[i] for e in W.roads for i in (0, -1) if np.linalg.norm(e.p[i] - c) < R + 80] or [[-1e3, -1e3]])
        if np.min(np.linalg.norm(J - q, axis=1)) < Fo.boca: continue
        a = np.arctan2(nrm[1], nrm[0]) + r.normal(0, Fo.quiebro)
        if Fo.recto:                                           # damero: todas las calles, paralelas o perpendiculares a la principal
            if eje is None: eje = float(np.arctan2(tt[1], tt[0]))
            a_ = eje + round((a - eje) / (np.pi / 2)) * np.pi / 2
            if abs(np.angle(np.exp(1j * (a_ - a)))) > .62: continue
            a = a_ + r.normal(0, Fo.quiebro)
        p = [q + 0.]; Lm = r.uniform(*Fo.largo) * (1.3 if N["size"] > 35 and not Fo.recto else 1); o = cKDTree(np.vstack([e.p for e in W.roads])); bad = False
        while len(p) * 8 < Lm:                                    # avanza 8 m buscando la rampa más suave sin girar bruscamente
            cand = a + np.array([-.2, -.09, 0, .09, .2]) * (.12 if Fo.recto else 1.) + (r.normal(0, Fo.quiebro * .6) if Fo.quiebro > .12 else 0.); s = p[-1] + 8 * np.c_[np.cos(cand), np.sin(cand)]; g = np.abs(bil(H, s, 8.) - bil(H, p[-1:], 8.)) / 8; j = int(np.argmin(g * Fo.nivel + np.abs(cand - a) * .8)); s = s[j]
            if g[j] > Fo.rampa or not (40 < s[0] < lim and 40 < s[1] < lim) or bil(W.river_d, s)[0] < 20 or bil(W.H, s)[0] < W.alto(1.6): break
            a = cand[j]; p.append(s); d, m = o.query(s)
            if len(p) > 5 and d < 22:
                if len(p) * 8 < (60 if Fo.largo[0] > 50 else 40): bad = True
                p.append(o.data[m].copy()); break
            if len(p) > 4 and d < Fo.holgura: bad = True; break
        if bad or len(p) * 8 < (48 if Fo.largo[0] > 50 else 32): continue
        e = net.finish(np.array(p), "calle", tag="calle")
        if e is not None and len(e.p) >= (9 if Fo.largo[0] > 50 else 6): net.add([e])


POI = [("granja", 1.1), ("cantera", .10), ("puesto militar", .22), ("mirador", .22), ("ruina", .20), ("aserradero", .10), ("cabaña", .55), ("ermita", .18), ("repetidor", .07), ("caza", .5)]


def ida_y_vuelta(p, ancho=11., vuelta=36.):
    """Primer tramo (i, j) de un camino que vuelve a pasar por donde ya pasó: una horquilla pegada a sí misma, que en el suelo es una calzada encima de otra."""
    p = np.asarray(p, float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    D = (np.linalg.norm(p[:, None] - p[None], axis=2) < ancho) & (l[None] > l[:, None] + vuelta); m = D.any(1); racha = 0
    for i in range(len(p)):                                    # cruzarse o cerrar un lazo no es ir y volver: hace falta un trecho en paralelo
        racha = racha + 1 if m[i] else 0
        if racha >= 4: return i - 3, int(np.nonzero(D[i - 3])[0][-1])
    return None


def en_balde(p, ancho=46.):
    """¿Sale y vuelve casi al mismo sitio sin dejar entre la ida y la vuelta ancho para nada? Ese camino no lleva a ninguna parte."""
    p = np.asarray(p, float); l = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    return l > 110 and bool(np.linalg.norm(p[0] - p[-1]) < .42 * l) and 2 * cv2.contourArea(cv2.convexHull((p - p[0]).astype(np.float32))) / l < ancho          # con la envolvente: un camino en eses no es un ir y volver


def vanos(W, ancho=32.):
    """Caminos de labor que salen y vuelven sin servir a nadie: ni hay un sitio en ellos ni otra vía cuelga de su vuelta."""
    out = []
    for L in W.roads:
        if L.tag != "camino" or getattr(L, "interior", False) or len(L.p) < 12 or not en_balde(L.p, ancho): continue
        if any(q["road"] is L or np.linalg.norm(L.p - q["p"], axis=1).min() < 30. for q in W.pois): continue
        if any(np.linalg.norm(L.p[5:-5] - M.p[e], axis=1).min() < 9. for M in W.roads if M is not L for e in (0, -1)): continue
        out.append(L)
    return out


def desdobla(p, ancho=11.):
    """El mismo camino sin idas y vueltas: donde se vuelve a encontrar consigo mismo, ataja."""
    p = np.asarray(p, float); toca = False
    for _ in range(6):
        q = ida_y_vuelta(p, ancho)
        if q is None: break
        p = np.vstack([p[:q[0] + 1], p[q[1]:]]); toca = True
    if not toca or len(p) < 4: return p
    e = p[[0, -1]].copy(); p = resample(p, 5.); q = nd.gaussian_filter1d(p, 2.2, axis=0, mode="nearest"); k = np.minimum(np.arange(len(p)), np.arange(len(p))[::-1]); f = np.clip((k - 9) / 5., 0, 1)[:, None]; p = p + (q - p) * f; p[0], p[-1] = e; return p


def calco(Ls):
    """Copia limpia de unas vías: clase, trazo y oficio."""
    return [Line(L.kind, L.p.copy(), main=L.main, tag=L.tag) for L in Ls]


def castrense(L):
    """¿Es el acceso de una instalación militar?"""
    return L.tag in ACCESOS and L.tag not in CIVILES


def rural(L):
    """¿Es un camino de labor, una travesía o el acceso de una instalación? Lo que no nació con el pueblo."""
    return L.kind in ("sendero", "pista forestal") or not L.main and L.tag not in ("calle", "ribera", "enlace", "estación")


def dry(W, rodado=False, civil=False):
    """Puntos de la red donde puede nacer un empalme: nunca en un puente ni en sus estribos; y lo que ha de llevar coches, tampoco en una vereda. Lo civil cuelga de la red civil: una granja no se abre desde el camino de una base."""
    A = np.vstack([L.p for L in W.roads if not (rodado and L.kind == "sendero") and not (civil and castrense(L))]); return ajenos(W, A[near(W.river_d, A) > 32])


def ajenos(W, A):
    """Los puntos que quedan lejos de cualquier recinto militar: del portón de una base no nace ningún otro camino."""
    v = getattr(W, "veto", None)
    if v is None or not len(A): return A
    B = A[~near(v, A)]; return B if len(B) else A


PIDE = {"granja": "granjas", "ruina": "ruinas", "cabaña": "cabanas", "ermita": "ermitas", "mirador": "miradores", "cantera": "canteras", "aserradero": "canteras"}


def pide(cfg, k):
    """Cuántos destinos de esta clase se quieren, sobre los que trae la región."""
    return float(getattr(cfg, PIDE[k])) if k in PIDE else 1.


FONDO = ("cabaña", "ruina", "ermita", "caza", "mirador")


def fondos(cfg):
    """En qué acaba un camino sin salida."""
    p = [.34, .16, .14, .24, .12]; f = [pide(cfg, k) for k in FONDO]
    if f == [1.] * 5: return p
    p = np.array(p) * f; return p / p.sum()


def pois(W, net, guion=None):
    """Destinos: toda vía sin salida acaba en uno. Con guion, primero se repiten los del gemelo y solo se vuelve a sortear, y cerca, el que haya perdido el sitio."""
    cfg = W.cfg; km2 = float(W.land.mean()) * (cfg.size / 1000) ** 2; h = net.h; sl = nd.uniform_filter(slope_deg(h, 8.), 5); T = h - nd.gaussian_filter(h, 30); n = h.shape[0]; X, Z = np.meshgrid(np.arange(n) * 8., np.arange(n) * 8.); W.pois = []
    edge = np.minimum.reduce([X, Z, cfg.size - X, cfg.size - Z]); ok = (h > 3) & (edge > 90) & (W.river_d[::4, ::4] > 34)
    for N in W.nuclei: ok &= np.hypot(X - N["p"][0], Z - N["p"][1]) > N["r"] * 1.1 + 55          # un puesto o una granja no nace dentro del pueblo
    if W.via and W.via["est"]:                                 # el paseo de la estación
        E = W.via["est"]; q = E["a"] + E["v"] * E["L"] / 2 + E["n"] * 33.; A = dry(W); d_ = np.linalg.norm(A - q, axis=1); d_ = np.where((A - q) @ E["n"] > -8, d_, 1e4); L = net.route(A[np.argmin(d_)], q, "calle", tag="estación", minlen=10) if d_.min() > 12 else []; L = net.add(L) if L else L
        p_ = min((M.p[e] for M in L for e in (0, -1)), key=lambda p: np.linalg.norm(p - q)) if L else A[np.argmin(d_)]; M = next((M for M in L or W.roads if np.linalg.norm(M.p - p_, axis=1).min() < .5), W.roads[0])
        if np.linalg.norm(p_ - q) < 40: W.pois.append({"kind": "estación", "p": np.array(p_, float), "dir": -E["n"], "road": M})
    T_ = costa.sitio_terminal(W, azar(cfg, "terminal"))
    if T_ is not None:
        H_ = W.H.copy(); costa.explanada(W, T_); net.relleno = (np.abs(W.H - H_) > .02) | (False if net.relleno is None else net.relleno); X_, Z_ = np.meshgrid(np.arange(net.h.shape[1]) * net.c, np.arange(net.h.shape[0]) * net.c); d_ = np.stack([X_ - T_[0][0], Z_ - T_[0][1]], -1); net.extra[(np.abs(d_ @ T_[4]) < T_[2] / 2 + 9) & (d_ @ T_[1] > -40) & (d_ @ T_[1] < T_[3] + 3)] += 900.; q = T_[0] + T_[1] * (T_[3] + 5.); A = dry(W); d_ = np.linalg.norm(A - q, axis=1) + 400. * ((A - T_[0]) @ T_[1] < T_[3] + 2); L = net.route(A[np.argmin(d_)], q, "asfalto", tag="terminal", minlen=10); L = net.add(L) if L else L
        if L: e_ = min(((M, e) for M in L for e in (0, -1)), key=lambda t: np.linalg.norm(t[0].p[t[1]] - q)); W.pois.append({"kind": "terminal", "p": e_[0].p[e_[1]].copy(), "dir": -T_[1], "road": e_[0], "T": T_})
    from . import militar
    militar.despliega(W, net)
    mar = costa.mar(W)[::4, ::4]; hay = mar.any(); dm = nd.distance_transform_edt(~mar) * 8. if hay else np.full((n, n), 1e4); cabo = nd.uniform_filter(mar.astype(float), 71); cu = W.ent["cultivos"]
    from . import presa
    presa.camino(W, net)
    faros = [("faro", 0)] if hay and azar(cfg, "faro").random() < cu.get("faro", .25) else []; tipos = faros + [("polígono", .5 * cu.get("polígono", 0))] * bool(cu.get("polígono")) + [(k, d * pide(cfg, k)) for k, d in POI if pide(cfg, k) > 0]
    dm_ = nd.distance_transform_edt(~militar.huellas(W, 0., True)[::4, ::4]) * 8.          # ni una granja pegada a una base
    u = np.ones((n, n), bool); a = np.clip(np.rint(np.vstack([L.p for L in W.roads if castrense(L)] or [np.zeros((0, 2))]) / 8.).astype(int), 0, n - 1); u[a[:, 1], a[:, 0]] = False; dv_ = nd.distance_transform_edt(u) * 8. if len(a) else np.full((n, n), 1e4)          # ni en su camino
    clase = lambda k: {"faro": "tierra", "polígono": "asfalto", "granja": "tierra", "cantera": "tierra", "puesto militar": "tierra", "aserradero": "pista forestal", "cabaña": "pista forestal", "repetidor": "pista forestal"}.get(k, "sendero"); aire = lambda k: (dm_ > (130 if k in ("granja", "polígono", "cantera", "aserradero") else 75)) & (dv_ > 60)

    def pon(kind, L, j):
        """Da de alta un destino con su camino. Queda apuntado por si hay que repetirlo."""
        if L and kind == "cantera" and any(np.linalg.norm(l.p - L[-1].p[-1] - tangents(L[-1].p)[-1] * 36., axis=1).min() < 33. for l in L): return False          # un acceso que da la vuelta y atraviesa su propio tajo: otro sitio
        c0 = net.apunta(L); L = net.add(L) if L else L
        if not L: return False
        W.pois.append({"kind": kind, "p": L[-1].p[-1], "dir": tangents(L[-1].p)[-1], "road": L[-1]}); a_, R_, k_ = {"cantera": (36., 46., 900.), "polígono": (48., 50., 200.), "granja": (26., 40., 200.), "aserradero": (24., 34., 200.)}.get(kind, (0., 0., 0.)); c_ = W.pois[-1]["p"] + W.pois[-1]["dir"] * a_
        if kind == "cantera": net.tajos.append((c_, 33.))
        if R_: net.extra[np.hypot(X - c_[0], Z - c_[1]) < R_] += k_          # desde ya: la siguiente vía no pasa por dentro del tajo ni del corral
        if net.guion is not None: net.guion.append(("destino", kind, c0, j))
        return True

    def cose(kind, L):
        c0 = net.apunta(L)
        if L and net.add(L) and net.guion is not None: net.guion.append(("travesía", kind, c0, None))
    vuelven = {}; hechos = {}; cerca = True
    if guion is not None:
        net.perdido = []; net.cortes = []; net.tropa = cKDTree(np.vstack([L.p for L in W.roads if castrense(L)] or [[-1e4, -1e4]]))
        for paso, kind, c0, j in guion:
            if paso == "camino": continue
            L = net.repite(c0)
            if paso == "travesía": cose(kind, L); continue
            hechos.setdefault(kind, []).append(j); q = np.array([X.ravel()[j], Z.ravel()[j]])
            if not L or np.linalg.norm(L[-1].p[-1] - c0[-1][0].p[-1]) > .5 or not aire(kind).ravel()[j]: B = dry(W, civil=True); L = net.route(B[np.argmin(np.linalg.norm(B - q, axis=1))], q, clase(kind), tag=kind) if aire(kind).ravel()[j] else None; net.perdido += [K.p for K, _ in c0]
            if not L or not pon(kind, L, j): vuelven[kind] = vuelven.get(kind, 0) + 1
        cerca = net.entorno(500.)
    lejos = None
    for kind, dens in tipos:
        if kind == "puesto militar": continue                  # de eso se encarga militar.py
        campo, papeleta = azar(cfg, "destino " + kind).random((2, n, n)); campo.ravel()[hechos.get(kind, [])] = -.3          # un solo bombo por clase: si una base ocupa el sitio de una granja, entra la siguiente y las demás no se enteran
        for vez in range(max(1, int(round(dens * km2))) if guion is None else vuelven.get(kind, 0)):
            u = np.ones((n, n), bool); a = np.clip(np.rint(np.vstack([L.p for L in W.roads if not castrense(L)] + [np.array([q["p"]]) for q in W.pois if "F" not in q]) / 8.).astype(int), 0, n - 1); u[a[:, 1], a[:, 0]] = False; ta = cKDTree(dry(W, civil=True)); lejos = _lejos(u, lejos, 190); d = lejos[1]; lo, hi = {"caza": (130, 700), "cabaña": (130, 700), "faro": (60, 1500), "polígono": (100, 420)}.get(kind, (90, 520))
            f = {"mirador": smooth01(T / 18) * np.exp(-(sl / 16) ** 2), "repetidor": smooth01(T / 22) * np.exp(-(sl / 16) ** 2), "ruina": np.exp(-(sl / 14) ** 2) * (.4 + smooth01(T / 18)), "cantera": smooth01((sl - 10) / 10) * (sl < 26), "granja": np.exp(-(sl / 6.) ** 2), "polígono": np.exp(-(sl / 4.) ** 2), "faro": smooth01((cabo - .42) / .3) * (dm < 120) * (dm > 24) * np.exp(-(sl / 13) ** 2) * (h > 4)}.get(kind, np.exp(-(sl / 11.) ** 2))
            w = (f * (ok if kind != "faro" else (edge > 60)) * (d > lo) * (d < hi) * aire(kind) * cerca * (.3 + campo)).ravel()
            if w.max() <= 0.02: continue
            w = np.where(w > np.percentile(w[w > 0], 55), w, 0) ** 1.5; j = rifa(w, papeleta); campo.ravel()[j] = -.3; q = np.array([X.ravel()[j], Z.ravel()[j]])
            a = ta.data[ta.query(q)[1]]; pon(kind, net.route(a, q, clase(kind), tag=kind), j)
    # senderos y pistas que cosen la red entre sí
    yards = np.array([q["p"] + q["dir"] * 30 for q in W.pois if q["kind"] in ("granja", "polígono", "faro", "cantera", "aserradero", "repetidor")] + [q["F"]["mundo"].mean(0) for q in W.pois if q["kind"] in ("base militar", *militar.GRANDES, "campamento", "observatorio")]).reshape(-1, 2)
    for kind, m in (("tierra", int(1.3 * km2)), ("pista forestal", int(1.6 * km2)), ("sendero", int(1.8 * km2))):
        for vez in range(m if guion is None else 0):
            r = azar(cfg, "travesía " + kind, vez); A = dry(W, civil=True); T_ = cKDTree(A); toca = lambda Q: next((A[j] for q in Q for d, j in [T_.query(q)] if d < 40.), None); a = toca(r.uniform(0, cfg.size, (60, 2))); g, t = r.uniform(300, 1000, 60), r.uniform(0, 2 * np.pi, 60)          # se señala un punto del mapa y vale la vía que haya al lado: lo que se abra en otro valle no cambia la elección
            b = None if a is None else toca(a + g[:, None] * np.c_[np.cos(t), np.sin(t)])
            if b is not None: cose(kind, [L for L in net.route(a, b, kind, minlen=120) if not len(yards) or cKDTree(L.p).query(yards)[0].min() > 62])          # nadie atraviesa una granja o un puesto
    km = {}
    for L in W.roads: km[L.kind] = km.get(L.kind, 0) + len(L.p) * 5 / 1000
    W.log["vías_km_km2"] = {k: round(v / km2, 2) for k, v in km.items()}
