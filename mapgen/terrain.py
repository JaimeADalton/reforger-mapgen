"""Relieve por levantamiento y erosión fluvial, red de drenaje y cauces.

El relieve no se dibuja con ruido: el ruido solo siembra la litología y el levantamiento. Los valles, divisorias y
confluencias salen de resolver la erosión, y por eso el agua siempre tiene salida.
"""
import cv2
import numpy as np
from numba import njit, prange
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from . import formas, islotes, orografia, vivo
from .core import CELL, Line, World, desalinea, near, noise, par, resample, rng, slope_deg, smooth01, tangents

D8 = np.array([(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)])


@njit(cache=True)
def fill_receivers(h, base, dx):
    """Priority-flood: receptor de cada celda, orden aguas arriba y cota rellena."""
    ny, nx = h.shape; N = ny * nx
    rec = np.full(N, -1, np.int64); order = np.empty(N, np.int64); f = h.copy(); done = np.zeros((ny, nx), np.bool_)
    hk = np.empty(N * 2, np.float64); hv = np.empty(N * 2, np.int64); m = 0; no = 0
    off = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    for i in range(N):
        if base[i // nx, i % nx]:
            k = f[i // nx, i % nx]; j = m; m += 1
            while j > 0 and hk[(j - 1) // 2] > k:
                hk[j] = hk[(j - 1) // 2]; hv[j] = hv[(j - 1) // 2]; j = (j - 1) // 2
            hk[j] = k; hv[j] = i; done[i // nx, i % nx] = True; rec[i] = i
    while m > 0:
        c = hv[0]; m -= 1; k = hk[m]; v = hv[m]; j = 0
        while True:
            a = 2 * j + 1
            if a >= m: break
            if a + 1 < m and hk[a + 1] < hk[a]: a += 1
            if hk[a] >= k: break
            hk[j] = hk[a]; hv[j] = hv[a]; j = a
        hk[j] = k; hv[j] = v
        order[no] = c; no += 1; y, x = c // nx, c % nx
        for dy, dx_ in off:
            q, r = y + dy, x + dx_
            if 0 <= q < ny and 0 <= r < nx and not done[q, r]:
                done[q, r] = True; f[q, r] = max(h[q, r], f[y, x] + 1e-3); i = q * nx + r; rec[i] = c
                k = f[q, r]; j = m; m += 1
                while j > 0 and hk[(j - 1) // 2] > k:
                    hk[j] = hk[(j - 1) // 2]; hv[j] = hv[(j - 1) // 2]; j = (j - 1) // 2
                hk[j] = k; hv[j] = i
    # receptor = vecino de máxima pendiente sobre la superficie rellena
    for y in range(ny):
        for x in range(nx):
            i = y * nx + x
            if rec[i] == i or rec[i] < 0: continue
            b = 0.; br = rec[i]
            for dy, dx_ in off:
                q, r = y + dy, x + dx_
                if 0 <= q < ny and 0 <= r < nx:
                    s = (f[y, x] - f[q, r]) / (1.41421356 if dy and dx_ else 1.)
                    if s > b: b = s; br = q * nx + r
            rec[i] = br
    return rec, order[:no], f


@njit(cache=True)
def accumulate(rec, f, w):
    N = rec.size; a = w.ravel().copy(); o = np.argsort(-f.ravel())
    for i in o:
        if rec[i] >= 0 and rec[i] != i: a[rec[i]] += a[i]
    return a


@njit(cache=True)
def hand(h, rec, f, A, thr):
    """Altura sobre el cauce más próximo aguas abajo."""
    z = np.empty(h.size); H = h.ravel()
    for i in np.argsort(f.ravel()):
        r = rec[i]
        z[i] = H[i] if A[i] >= thr or r < 0 or r == i else z[r]
    return z.reshape(h.shape)


@njit(cache=True)
def spl_step(h, U, K, rec, f, A, dt, m, dx, talus):
    """Un paso implícito de incisión fluvial (n = 1) con pendiente límite por ladera."""
    ny, nx = h.shape; H = h.ravel(); o = np.argsort(f.ravel())
    for i in o:
        r = rec[i]
        if r < 0 or r == i: continue
        d = dx * (1.41421356 if abs(i - r) != 1 and abs(i - r) != nx else 1.)
        z = H[i] + U.ravel()[i] * dt; k = K.ravel()[i] * dt * A[i] ** m / d
        v = (z + k * H[r]) / (1 + k); lim = H[r] + talus.ravel()[i] * d
        H[i] = min(v, lim) if v > H[r] else max(z, H[r]) if z < H[r] else v
    return H.reshape(ny, nx)


def evolve(h, U, K, base, dx, steps, dt, talus, diff):
    U = np.ascontiguousarray(U, np.float64)          # siempre el mismo tipo: una sola versión compilada (véase core._tri)
    for s in range(steps):
        rec, _, f = fill_receivers(h, base, dx)
        A = accumulate(rec, f, np.full(h.shape, dx * dx))
        h = spl_step(h.copy(), U, K, rec, f, A, dt, .45, dx, talus)
        if diff: h = np.where(base, h, h + diff * nd.laplace(h))
        vivo.erosion(h, dx, s, steps)
    return h


def porte(cfg):
    """Cuánto muerden los ríos cuando se pide más desnivel del que la sierra de siempre alcanza.

    Una cresta no sube más que su media anchura por la pendiente que aguanta: para ganar altura sin empinar las laderas, los macizos han de ser más anchos y
    estar menos troceados. Con menos de la quinta parte del mordisco las laderas salen lisas como tejados; ahí se para. Solo cuando el desnivel se ha pedido."""
    if "relief" not in cfg.fijos: return 1.
    return float(np.clip((cfg.relief / (450. * (cfg.size / 4096) ** .4)) ** -1.5, .2, 1.))


def build(cfg) -> World:
    G = formas.geologia(cfg); r = rng(cfg, "relieve"); M = 1024.; L = cfg.size + 2 * M; dx = 16.; n = int(L / dx) + 1; w = (n, n)
    X = (np.arange(n) * dx - M) / cfg.size; gx, gz = np.meshgrid(X, X)
    warp = noise(w, dx, 2600, r, 3.4, 420) * .06 + noise(w, dx, 800, r, 3, 170) * .016
    side = {"s": gz, "n": 1 - gz, "o": gx, "e": 1 - gx, "isla": .52 - np.hypot(gx - .5, gz - .5)}.get(cfg.sea_side)
    d_sea = (side + warp - (.13 if cfg.sea_side != "isla" else 0)) if side is not None else np.full(w, 9.) + 0 * warp
    if G["mar"]: d_sea = G["mar"](gx, gz, r, dx); side = d_sea
    elif cfg.sea_side in ("s", "n", "o", "e") and not G["directo"] and G["levanta"] is None: d_sea = formas.litoral(cfg.sea_side, gx, gz, rng(cfg, "litoral")) + warp
    if G["directo"]: return directo(cfg, G, r, d_sea, side, M, dx)
    sea = d_sea < 0
    if cfg.sea_side and cfg.sea_side != "isla" and not G["mar"]:           # bahías y cabos
        sea = nd.binary_opening(sea, iterations=3); lb, nl = nd.label(~sea); sea |= lb != 1 + np.argmax(np.bincount(lb.ravel())[1:])
    base = sea.copy(); base[0] = base[-1] = base[:, 0] = base[:, -1] = True
    up = np.exp(G["contraste"] * noise(w, dx, G["lam"], r, 3.6, 300)); up = np.minimum(up, np.percentile(up, 97)); suya = G["levanta"] is None or orografia.cuantos(cfg.valles) and G["f"].get("tipo") in ("valle", "dos valles", "fiordo"); up = up if suya else G["levanta"](up, gx, gz, d_sea, r, dx, G); up = orografia.levanta(up, gx, gz, d_sea, rng(cfg, "valles y montañas"), dx, G, cfg); up *= smooth01(np.clip(d_sea, 0, 9) / (.30 if not G["mar"] else .10)) * .92 + .08
    sal = G.get("salida") if not cfg.sea_side else None
    if sal is not None and sal.any(): base = sal
    K = 4.2e-2 * G["K"] * np.exp(.5 * noise(w, dx, 900, r, 2.6, 60))      # litología: roca blanda y dura
    K = K * porte(cfg)
    t_ = G["tal"]; tal = np.tan(np.radians(np.clip(t_[0] + t_[1] * noise(w, dx, 800, r, 2.5), t_[2], t_[3])))
    h = np.where(base, 0, 4 + 3 * np.abs(noise(w, dx, 1500, r, 3)) + r.random(w)).astype(np.float64)
    h = evolve(h, up, K, base, dx, 110, 12., tal, .11)
    W_raw = float(np.percentile(h[~base], 99.5))
    c = slice(int(M / dx), int((M + cfg.size) / dx) + 1); q = h[c, c]; k = (cfg.relief * (1 + .2 * (1 - porte(cfg))) + G["nivel"]) / max(1, np.percentile(q[q > 0], 99.5)); h *= k
    # segunda escala, 8 m: afina barrancos sin perder los valles
    z = 2; h8 = nd.zoom(h, ((n - 1) * z + 1) / n, order=3); m8 = h8.shape
    up8 = nd.zoom(up, m8[0] / n, order=1); K8 = nd.zoom(K, m8[0] / n, order=1); t8 = nd.zoom(tal, m8[0] / n, order=1); sea8 = nd.zoom(np.where(sea, np.minimum(d_sea, -.002), np.maximum(d_sea, .002)), m8[0] / n, order=1) < 0
    h8 = np.maximum(h8 + noise(m8, 8., 160, r, 2.4) * 1.1 * np.clip(h8 / 20, .05, 1), .4); base8 = sea8.copy(); base8[0] = base8[-1] = base8[:, 0] = base8[:, -1] = True
    if sal is not None and sal.any(): b_ = nd.zoom(sal.astype(np.float32), m8[0] / n, order=1) > .3; base8 = b_ & base8
    h8 = np.where(sea8, 0, h8); h8 = evolve(h8, up8 * k, K8, base8, 8., 10, 6., t8, .12)
    # fondos de valle aluviales: aplana lo que queda a pocos metros sobre el cauce
    rec, _, f = fill_receivers(h8, base8, 8.); A = accumulate(rec, f, np.full(m8, 64.))
    for thr, lo in G["aluvial"]:
        z0 = hand(h8, rec, f, A, thr); d = np.maximum(h8 - z0, 0); lo_ = lo * np.exp(.5 * noise(m8, 8., 1500, r, 3)); h8 = np.where(sea8, h8, z0 + np.minimum(h8 - z0, 0) + d * (.16 + .84 * smooth01(d / lo_)))
    h8 = nd.gaussian_filter(h8, 1.3) * .8 + h8 * .2
    if G["nivel"]:                                             # sube el mar y ahoga los valles bajos: rías, fiordos, archipiélagos
        v_ = h8[int(M / 8):int((M + cfg.size) / 8), int(M / 8):int((M + cfg.size) / 8)]; h8 = h8 - _marea(v_, min(G["nivel"], float(np.quantile(v_, G["agua"])) if G["agua"] < 1 else 1e9)); lb, _ = nd.label(h8 <= 0); e8 = np.unique(lb[sea8 & (lb > 0)]) if sea8.any() else np.unique(np.r_[lb[0], lb[-1], lb[:, 0], lb[:, -1]]); gr = np.nonzero(np.bincount(lb.ravel())[1:] > 230)[0] + 1; sea8 = np.isin(lb, np.union1d(e8[e8 > 0], gr)); h8 = np.where(sea8, 0, np.maximum(h8, .4))          # una cubeta grande por debajo del mar es un brazo interior, no una llanura rasa
    # recorte y paso a 2 m, con una deformación suave que rompe la alineación con la malla
    i0 = int(M / 8); i1 = int((M + cfg.size) / 8) + 1; N = int(cfg.size / CELL) + 1; pad = 14
    zz = (np.arange(N) * CELL / 8) + pad; GZ = np.meshgrid(zz, zz, indexing="ij"); GZ = [g + noise((N, N), CELL, 420, r, 3.4, 60) * 2.6 for g in GZ]; H = nd.map_coordinates(nd.gaussian_filter(h8[i0 - pad:i1 + pad, i0 - pad:i1 + pad], .7), GZ, order=3).astype(np.float32)
    ds = nd.map_coordinates(nd.gaussian_filter((nd.distance_transform_edt(~sea8) - nd.distance_transform_edt(sea8)) * 8. / cfg.size, 1.5)[i0 - pad:i1 + pad, i0 - pad:i1 + pad], GZ, order=3) * cfg.size
    H, W_b = calibrate(H, ds > 0, cfg, G); H = reposo(H, G, rng(cfg, "derrumbe")); H, dun = formas.remata(H, cfg, r, G)
    if side is not None or G["nivel"]:                         # lo que el ajuste del relieve hunde bajo el mar pasa a ser mar, no una explanada recortada a su nivel
        lb = nd.label((ds > 0) & (H < .35))[0]; gr = np.nonzero(np.bincount(lb.ravel())[1:] > 3750)[0] + 1
        if len(gr): g_ = np.isin(lb, gr); ds = np.minimum(ds, nd.gaussian_filter((nd.distance_transform_edt(~g_) - nd.distance_transform_edt(g_)).astype(np.float32), 5.) * CELL)
    H = np.where(ds > 0, np.maximum(H, .35), H)
    s = slope_deg(H); s = nd.gaussian_filter(s, 4)
    # detalle menor de 60 m: más áspero en ladera rocosa, casi nada en el llano
    H += noise((N, N), CELL, 60, r, 3.4, 5) * (.05 + .42 * smooth01((s - 8) / 28)) * np.clip(H / 6, 0, 1) * G["detalle"]
    if (side is not None or G["nivel"]) and np.isfinite(ds).all() and (ds < 0).any():             # playa y fondo marino; acantilado donde llega la ladera
        t = np.clip(ds, -4000, 4000); shore = np.where(t < 0, np.maximum(-38, t * .055 - .35 * np.sqrt(np.maximum(-t, 0))), H)
        beach = .02 + t * (.035 + .05 * smooth01(noise((N, N), CELL, 900, r, 3) + .3)); pl = G["playa"] * np.clip(1 + .75 * noise((N, N), CELL, 760, r, 3, 120), .12, 2.4); b = smooth01((t - .14 * pl) / pl)
        nat = H; H = np.where(t < 0, shore, beach * (1 - b) + H * b).astype(np.float32)
        if str(cfg.acantilados) != "auto":                     # la costa se abre donde llega un cauce: ahí no hay cantil que valga
            v = nd.gaussian_filter(nd.binary_dilation((A.reshape(m8) > 1.5e5) & (h8 < 16), iterations=9).astype(np.float32), 3.); v = nd.map_coordinates(v[i0 - pad:i1 + pad, i0 - pad:i1 + pad], GZ, order=1); H = orografia.costa_brava(H, nat, t, cfg, np.clip(v, 0, 1))
        H = nd.gaussian_filter(H, 1.2)
    H, bancos = desalinea(H); H, cor = orografia.cortados(H, cfg)
    W = World(cfg, H=H.astype(np.float32)); W.geo = G; W.dunas = dun; W.log["escala_relieve"] = round(float(k), 2); W.log["desnivel_bruto"] = round(W_raw); W.log["cortados"] = len(cor); W.log["bancos_repartidos"] = bancos; W.land = W.H > 0; islotes.siembra(W)
    return W


def _marea(h, z):
    """Cota del mar próxima a z que no enrasa ninguna vega: con el agua a la altura justa de un fondo llano quedaría una explanada rasa y desierta."""
    C = z + np.linspace(-14, 9, 47); C = C[C > 0]; o = np.sort(h.ravel()); n = lambda a: np.searchsorted(o, a) / len(o); raso = np.array([n(c + 3.) - n(c - .1) for c in C]); return float(C[np.argmin(raso + .0008 * np.abs(C - z))])


def orilla_viva(cfg, N, ds):
    """Entrantes, lenguas y barras de una costa de fango: en un llano, la costa lisa dibuja lagunas redondas como hechas a compás."""
    q = rng(cfg, "orilla del delta"); n = (N // 4 + 1,) * 2; f = 30. * noise(n, 8., 420, q, 2.2, 60) + 13. * noise(n, 8., 130, q, 2., 24); f = nd.zoom(f, N / n[0], order=1); f = np.pad(f, ((0, max(0, N - f.shape[0])), (0, max(0, N - f.shape[1]))), "edge")[:N, :N]
    return f * np.exp(-(ds / 260.) ** 2)


def directo(cfg, G, r, d_sea, side, M, dx):
    """Terrenos que construye el sedimento y no la erosión: el delta."""
    N = int(cfg.size / CELL) + 1; H = G["directo"](cfg, r, N); i0, i1 = int(M / dx), int((M + cfg.size) / dx) + 1; ds = nd.zoom(np.clip(d_sea[i0:i1, i0:i1], -3, 3), N / (i1 - i0), order=1)[:N, :N] * cfg.size
    if side is not None: ds = ds + orilla_viva(cfg, N, ds)
    if side is not None: H = np.where(ds < 0, np.maximum(-12, ds * .02 - .3), np.minimum(H, .25 + ds * .011)).astype(np.float32); H = nd.gaussian_filter(H, 2.)
    H, dun = formas.remata(H, cfg, r, G); H += noise((N, N), CELL, 60, r, 3.4, 5) * .035 * (H > .3); W = World(cfg, H=H.astype(np.float32)); W.geo = G; W.dunas = dun; W.land = W.H > 0; islotes.siembra(W); return W


# desviación del relieve respecto a su media a 32, 128 y 512 m: Everon 2,2 / 10 / 35
ROUGH = {32: 2.35, 128: 10.2, 512: 33.}


@njit(cache=True)
def _derrumbe(H, t):
    """Envolvente inferior de pendiente t en cada punto: lo que la ladera no sostiene cae; fondos, vaguadas y rellanos no se mueven. La distancia es la de
    verdad y no la que se anda por la malla: medida por la malla, cada cerro acababa en una pirámide de ocho caras."""
    n, m = H.shape
    for v in range(8):
        for a in range(n):
            z = a if v % 4 < 2 else n - 1 - a
            for b in range(m):
                x = b if v % 2 == 0 else m - 1 - b; k = t[z, x]
                p = min(H[z, x - 1] if x else 1e9, H[z, x + 1] if x < m - 1 else 1e9); q = min(H[z - 1, x] if z else 1e9, H[z + 1, x] if z < n - 1 else 1e9)
                if H[z, x] <= min(p, q): continue
                h = min(p, q) + k if abs(p - q) >= k else .5 * (p + q + (2. * k * k - (p - q) ** 2) ** .5)
                if h < H[z, x]: H[z, x] = h
    return H


@njit(cache=True)
def _apoya(h, rec, f, A, t, z0, dx):
    """Cada punto se sostiene en el siguiente aguas abajo: la ladera, con la pendiente que aguanta; el barranco, tanto más tendido cuanta más agua recoge."""
    n = h.shape[1]; z = h.ravel().copy(); H = h.ravel(); T = t.ravel(); Z = z0.ravel()
    for i in np.argsort(f.ravel()):
        r = rec[i]
        if r < 0 or r == i: z[i] = Z[i]; continue
        d = dx * (1.41421356 if abs(i - r) != 1 and abs(i - r) != n else 1.); z[i] = min(H[i], z[r] + T[i] * d * (1. + A[i] / 600.) ** -.1)
    return z.reshape(h.shape)


@njit(parallel=True, cache=True)
def _parabola(H, c, r, s):
    """Pasada de una parábola por filas: con s = 1, el mínimo de H + c·d²; con s = -1, el máximo de H - c·d²."""
    n, m = H.shape; o = np.empty_like(H)
    for z in prange(n):
        for x in range(m):
            v = H[z, x]
            for d in range(1, r + 1):
                e = c * d * d; a = H[z, x - d] if x >= d else H[z, 0]; b = H[z, x + d] if x + d < m else H[z, m - 1]
                v = min(v, a + e, b + e) if s > 0 else max(v, a - e, b - e)
            o[z, x] = v
    return o


def romo(H, c, t=1.9):
    """Lo que la intemperie deja de una cumbre: por debajo de ella cabe siempre un lomo de curvatura c, y lo que sobresale se gasta. Fondos y laderas no cambian."""
    r = int(np.ceil(t / (2 * c * CELL))) + 1; H = np.ascontiguousarray(H, np.float32)
    for s in (1, -1):
        for _ in (0, 1): H = np.ascontiguousarray(_parabola(H, np.float32(c * CELL * CELL), r, s).T)
    return H


def reposo(H, G, r):
    """Ladera estable. Al llevar el relieve a la altura pedida las pendientes crecen más de lo que aguanta la roca; aquí se desmoronan.

    El ángulo cambia con la litología: laderas de derrubios, roca firme y algún cantil. Medido en Kunar: p80 = 38°, p95 = 50°. La ladera no cae como un montón
    de arena, que dejaría conos y caras planas: cae hacia sus barrancos, que ahondan y le dejan estribos, y la cresta que queda en filo se gasta."""
    n4 = (H.shape[0] // 2 + 1,) * 2; up = lambda a: cv2.resize(a.astype(np.float32), H.shape[::-1]); m, s, lo, hi = G["reposo"]
    a = np.clip(m + s * (.75 * up(noise(n4, 4., 620, r, 2.6, 60)) + .7 * up(noise(n4, 4., 130, r, 2.4, 14))) + 26. * smooth01((up(noise(n4, 4., 340, r, 2.2, 26)) - .85) / .9), lo, hi)
    H = H.astype(np.float32); t = np.tan(np.radians(a)).astype(np.float32); A = _derrumbe(H.copy(), t * np.float32(CELL))
    if float((H - A).max()) < .5: return A                     # nada que se caiga: el llano se queda como está
    h = H[::2, ::2].astype(np.float64); base = h <= .05; base[0] = base[-1] = base[:, 0] = base[:, -1] = True
    rec, _, f = fill_receivers(h + noise(h.shape, 4., 46, r, 2., 9) * .9 + r.normal(0, .12, h.shape), base, 4.); z = _apoya(h, rec, f, accumulate(rec, f, np.full(h.shape, 16.)), t[::2, ::2].astype(np.float64), np.minimum(h, A[::2, ::2]).astype(np.float64), 4.)
    g = (np.arange(H.shape[0]) / 2.).astype(np.float32); gx, gy = np.meshgrid(g, g); U = cv2.remap(nd.gaussian_filter(np.minimum(z - h, 0), .9).astype(np.float32), gx, gy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    B = _derrumbe(H + np.minimum(U, 0), t * np.float32(CELL * 1.06)); w = cv2.GaussianBlur(smooth01((cv2.dilate(H - B, np.ones((9, 9), np.uint8)) - .4) / 2.5).astype(np.float32), (0, 0), 4.)
    u = smooth01(.5 + .6 * up(noise(n4, 4., 420, r, 2.4, 60))); S = romo(B, .055); return (B + (S + (romo(B, .012) - S) * u - B) * w).astype(np.float32)          # unas cumbres son lomas y otras conservan algo de filo


def calibrate(H, land, cfg, G):
    """Lleva la energía de cada escala a la de los terrenos de referencia; la sierra conserva más que el llano."""
    c4 = H[::2, ::2]; g = {s: nd.zoom(nd.gaussian_filter(c4[::4, ::4], s / 16.), H.shape[0] / c4[::4, ::4].shape[0], order=1) if s > 64 else nd.gaussian_filter(H, s / CELL, truncate=3) for s in (32, 128, 512)}
    if not G["fuerza"]: return H.astype(np.float32), {}
    k = cfg.relief / 230.; loc = np.sqrt(nd.zoom(nd.gaussian_filter((c4 - g[128][::2, ::2]) ** 2, 40)[::4, ::4], H.shape[0] / c4[::4, ::4].shape[0], order=1)); loc = np.clip(loc / max(np.median(loc[land]), .1), .25, 2.2)
    out, f = g[512].copy(), {}
    b = {512: g[128] - g[512], 128: g[32] - g[128], 32: H - g[32]}
    acc = np.zeros_like(H)
    for s, en in zip((32, 128, 512), G["energía"]):                 # de fino a grueso: cada objetivo incluye las bandas menores ya corregidas
        w = b[s] * (loc ** .45 if s < 512 else 1.); t = ROUGH[s] * k * en; v = np.std(acc[land]); need = np.sqrt(max(t * t - v * v, .05 * t * t))
        f[s] = float(np.clip(need / max(np.std(w[land]), 1e-3),   .2, 1.6)) ** G["fuerza"]; acc = acc + w * f[s]
    return (out + acc).astype(np.float32), f


AGUA = (5.2, .75)          # semiancho y calado de la lámina a escala 1, sobre el perfil medido del cauce


def hydrology(W):
    """Aguas del mapa. Al terminar se sueltan las funciones de la forma del relieve: el mundo queda como datos, y se puede guardar."""
    from . import cauce, presa
    W = bocas(_aguas(W)); presa.traza(W); paredones(W); cauce.manantial(W); W.geo = {k: v for k, v in W.geo.items() if not callable(v)}; return W


def serpentea(q, w, H, r):
    """Ningún cauce corre como una regla. Donde va recto mucho más de lo que pide su ancho se le dan dos vaivenes: uno largo, de unas treinta veces el ancho,
    que tuerce el eje, y otro corto, de unas doce, que va y viene para no dibujar un zigzag. Plenos en el llano y leves en un barranco. Lo que ya da vueltas no
    se toca. La línea viene a paso de 12 m; w es el ancho en cada punto."""
    n = len(q); i = np.arange(n); az = r.normal(size=(3, n))
    if n < 12: return q
    def onda(a, largo): s = max(largo * float(np.median(w)) / (2.4 * np.pi * 12.), 1.3); v = nd.gaussian_filter1d(a, s) - nd.gaussian_filter1d(a, 2.2 * s); return np.clip(v / max(float(v.std()), 1e-6), -1.7, 1.7)
    for a, largo, alto, corto, tol, tope in ((az[0], 32., 1.9, 14., (.6, 1.6), 34.), (az[1], 12., .7, 5., (.2, .5), 15.)):
        k = np.clip(np.rint(corto * w / 12.).astype(int), 4, 26); A, B = q[np.maximum(i - k, 0)], q[np.minimum(i + k, n - 1)]; u = (B - A) / np.maximum(np.linalg.norm(B - A, axis=1), 1e-6)[:, None]; dev = np.zeros(n)
        for f in (-.7, -.35, 0., .35, .7): v = q[np.clip(i + np.rint(f * k).astype(int), 0, n - 1)] - A; dev = np.maximum(dev, np.abs(v[:, 0] * u[:, 1] - v[:, 1] * u[:, 0]))
        recto = nd.gaussian_filter1d(1 - smooth01((dev / w - tol[0]) / tol[1]), 2.5); t = tangents(q); m = np.c_[-t[:, 1], t[:, 0]]
        z = np.array([nd.map_coordinates(H, [(q[:, 1] + m[:, 1] * o) / CELL, (q[:, 0] + m[:, 0] * o) / CELL], order=1, mode="nearest") for o in (-45., -25., 0., 25., 45.)]); llano = 1 - .75 * smooth01((nd.gaussian_filter1d(z.max(0) - z.min(0), 3.) - 5) / 14)
        o = onda(a, largo) if largo > 20 else onda(a, largo) * (.25 + .75 * smooth01(.5 + .5 * onda(az[2], 40.)))
        q = q + m * (o * np.minimum(alto * w, tope) * recto * llano * smooth01(np.minimum(i, i[::-1]) / 7))[:, None]
    return q


def remonta(u, p0, p1, largo):
    """Cuánto puede haber subido el agua a u metros de su boca: casi llana al llegar, cada vez más empinada hacia la cabecera. Con una pendiente fija,
    un arroyo corto de costa montañosa nacería en el fondo de un pozo."""
    a = np.minimum(u, largo); return p0 * a + (p1 - p0) * a * a / (2 * largo) + p1 * (u - a)


def confluye(q, R, w):
    """Lleva el final de un afluente hasta el eje del río mayor: deja de correr a su lado en cuanto se le acerca y entra en ángulo, aguas abajo. Devuelve la línea y el punto del río al que llega."""
    d, k = cKDTree(R.p).query(q); m = np.nonzero(d < R.w[k] + w + 17.)[0]; a = max(int(m[0]) if len(m) else len(q) - 1, min(14, len(q) - 1)); p, t = q[a], tangents(q)[a]; j = int(min(k[a] + round((.75 * d[a] + .6 * R.w[k[a]]) / 5.), len(R.p) - 1)); T = R.p[j]; u = tangents(R.p)[j]; v = T - p; L = float(np.linalg.norm(v))
    if L < 6.: return np.vstack([q[:a], T]), j
    n = np.array([-u[1], u[0]]); n = n if v @ n > 0 else -n; f = .77 * u + .64 * n; s = np.linspace(0, 1, max(int(L / 2.), 6))[1:, None]          # llega a unos 40° de la corriente
    c = (2 * s ** 3 - 3 * s ** 2 + 1) * p + (s ** 3 - 2 * s ** 2 + s) * t * L * .9 + (3 * s ** 2 - 2 * s ** 3) * T + (s ** 3 - s ** 2) * f * L * .9; return np.vstack([q[:a + 1], c]), j


def uniones(W):
    """Cada extremo de río que muere en otro: (río, extremo, río mayor, punto de su línea)."""
    o = []
    for i, L in enumerate(W.rivers):
        for e in (0, -1):
            b = min(((float(np.linalg.norm(R.p - L.p[e], axis=1).min()), j) for j, R in enumerate(W.rivers) if j != i), default=(1e9, 0)); R = W.rivers[b[1]]; k = int(np.argmin(np.linalg.norm(R.p - L.p[e], axis=1)))
            if b[0] < R.w[k] + 3. and (e == -1 or getattr(L, "canal", False)): o.append((i, e, b[1], k))
    return o


def sueltos(W):
    """Ríos que no acaban bien: los que mueren en mitad del campo, los que se encuentran a otra cota y los que corren pegados a otro sin llegar a unirse."""
    o = []; T = W.cfg.size
    if W.geo.get("seco"): return o
    for i, L in enumerate(W.rivers):
        p = L.p[-1]
        if min(p.min(), T - p.max()) < 14 or near(W.H, p[None])[0] < -.1 and L.y[-1] < .35 or getattr(W, "lake", None) is not None and np.shape(W.lake) and near(nd.binary_dilation(W.lake, iterations=6), p[None])[0]: continue
        b = min(((float(np.linalg.norm(R.p - p, axis=1).min()), j) for j, R in enumerate(W.rivers) if j != i), default=(1e9, 0)); R = W.rivers[b[1]]
        if b[0] > 1e8 or b[0] > R.w[int(np.argmin(np.linalg.norm(R.p - p, axis=1)))] + 1.: o.append(("río que no desemboca", i, round(float(p[0])), round(float(p[1])), round(min(b[0], 9999.), 1))); continue
        d, k = cKDTree(R.p).query(L.p); hy = abs(float(L.y[-1] - R.y[k[-1]])); franja = d - R.w[k] - L.w; m = (franja > 1.) & (franja < 9.); n = 0
        for v in m[::-1][int(np.argmax(m[::-1])):] if m.any() else ():
            if not v: break
            n += 1
        if hy > .2: o.append(("escalón de agua en la confluencia", i, round(float(p[0])), round(float(p[1])), round(hy, 2)))
        if n * 5 > 55: o.append(("río pegado a otro sin unirse", i, round(float(p[0])), round(float(p[1])), n * 5))
    return o


def bocas(W):
    """Confluencias: las dos orillas se funden en curva, el espolón entre los cauces se redondea en una lengua baja de grava y el agua se abre en abanico."""
    U = uniones(W); W.bocas = []; H = W.H; r = rng(W.cfg, "bocas")
    if not U: return W
    irr = noise((W.n // 2 + 1,) * 2, 4., 34, r, 2.2, 9)
    for i, e, j, k in U:
        L, R = W.rivers[i], W.rivers[j]; P = L.p if e else L.p[::-1]; wl = L.w if e else L.w[::-1]; dR, kR = cKDTree(R.p).query(P); fuera = np.nonzero(dR > R.w[kR] + 1.)[0]; m = P[fuera[-1]] if len(fuera) else P[-1]; a = 2.1 * wl[-1] + .9 * R.w[k]; a = float(np.clip(a * r.uniform(.85, 1.25), 11, 30)); T = 2.4 * a + R.w[k] + 12
        lo = np.maximum(((m - T) / CELL).astype(int), 0); hi = np.minimum(((m + T) / CELL).astype(int) + 2, W.n)
        if (hi - lo).min() < 4: continue
        w = (slice(lo[1], hi[1]), slice(lo[0], hi[0])); Z, X = np.mgrid[w]; q = np.c_[X.ravel(), Z.ravel()] * CELL; fino = lambda M: resample(M.p, 2.); t1, t2 = cKDTree(fino(R)), cKDTree(fino(L))
        dr, ir = t1.query(q); dl, il = t2.query(q); lr = lambda M, ix, n, v: np.interp(ix / max(n - 1, 1), np.linspace(0, 1, len(M.p)), v); yr, yl = lr(R, ir, t1.n, R.y), lr(L, il, t2.n, L.y); dr -= lr(R, ir, t1.n, R.w); dl -= lr(L, il, t2.n, L.w)
        h = np.clip(.5 + .5 * (dl - dr) / a, 0, 1); s = dl * (1 - h) + dr * h - a * h * (1 - h); cerca = 1 - smooth01((np.linalg.norm(q - m, axis=1) - .55 * T) / (.42 * T)); s += nd.map_coordinates(irr, [Z.ravel() / 2., X.ravel() / 2.], order=1, mode="nearest") * .75 * cerca; s0 = s; s = s + (1 - cerca) * 5.          # unión suave de las dos orillas, con su irregularidad
        y0 = float(R.y[k]); y = np.maximum(yl * (1 - h) + yr * h, y0 - .3); u = np.maximum(s, 0); lengua = smooth01((26. - np.maximum(dl, dr)) / 14.); orilla = y - .05 + (.10 + .05 * (1 - lengua)) * u + (.010 + .022 * (1 - lengua)) * u ** 2; fondo = y - np.minimum(.12 + .17 * np.maximum(-s, 0), 1.35 * np.sqrt(R.sc[k])); nuevo = np.where(s > 0, orilla, fondo)
        o_ = H[w].ravel(); v = np.where(cerca > 0, np.minimum(o_, nuevo), o_); ex = .36 * a + 4.; v = np.where((cerca > 0) & (s0 > .8), np.maximum(v, y + np.interp(s0, [.8, 2.5, ex, ex + 9.], [-.02, .2, .3, -1.2])), v); H[w] = v.reshape(H[w].shape); W.river_d[w] = np.minimum(W.river_d[w], np.where(cerca > .3, s + 5.2, 1e9).reshape(H[w].shape)).astype(W.river_d.dtype)
        for M, f_ in ((L, .36), (R, .30)): dm = np.linalg.norm(M.p - m, axis=1); M.lam = np.maximum(getattr(M, "lam", M.w), M.w + (f_ * a + 1.5) * (1 - smooth01((dm - 1.1 * a) / (1.3 * a))))          # la lámina cubre toda la boca; la orilla la recorta
        W.bocas.append((float(m[0]), float(m[1]), a, y0))
    W.H = H; W.land = H > 0; W.log["confluencias"] = len(W.bocas); return W


ALCANCE = 104.          # hasta dónde sube la ladera tallada, contado desde el borde de la vega


PENDIENTE = [0, 14, 44, 74, ALCANCE], [0, 9.2, 39, 84, 174]          # ladera tallada: metros desde la vega, metros que sube


def _valle(H, G, F, D, Z, S, x_, y_):
    """Cota del valle de un cauce en cada punto al que llega (inf en los demás): vega con el perfil medido y ladera que se empina al alejarse."""
    m = D < 1e8; V = np.full(D.shape, np.inf, np.float32); x = np.maximum(D[m] - 16 * S[m], 0) * F[m]
    p = nd.gaussian_filter(m.astype(np.float32), 9)[m]; z = Z[m]; z = z + (nd.gaussian_filter(np.where(m, Z, 0), 9)[m] / np.maximum(p, 1e-3) - z) * smooth01((x - 3) / 26)          # lejos del agua, la cota de referencia se mezcla: sin costura entre dos recodos
    V[m] = z + np.interp(D[m] / S[m], x_, y_) * np.sqrt(S[m]) + np.interp(x, *PENDIENTE) + np.maximum(x - ALCANCE, 0) * 3 + G[m] * smooth01((x - 4) / 26); return V


def talla(W, H, D, Z, S, x_, y_):
    """Valle de cada cauce: la ladera siempre encuentra el terreno, sin paredón al final de la talla ni valle cortado a escuadra. El ancho varía a lo
    largo del río para que la ceja no sea paralela al agua. Entre dos ríos, y entre dos tramos de un recodo empinado, manda el valle más bajo: si cada
    punto siguiera solo al agua más próxima, el suelo saltaría de golpe de una vega a la otra."""
    m = D < 1e8; k = 4; g = noise((W.n // k + 2,) * 2, CELL * k, 340, rng(W.cfg, "laderas del río"), 2.6, 90); F = np.ones(H.shape, np.float32); F[m] = 1 + .17 * np.clip(nd.map_coordinates(g, np.array(np.nonzero(m)) / k, order=1, mode="nearest"), -1.4, 2)
    G = np.clip((H - nd.gaussian_filter(H, 9)) * .6, -3.5, 3.5); antes = H.copy()          # conserva parte del grano de la montaña: barrancos y lomos no se alisan
    V = _valle(H, G, F, D, Z, S, x_, y_); B = np.full(H.shape, np.inf, np.float32)
    for L, sc, i in ((L, sc, slice(a, a + 6)) for L in W.rivers for sc in [nd.gaussian_filter1d(np.asarray(L.sc, float), 6., mode="nearest")] for a in range(0, len(L.p) - 1, 5)):          # tramos de 25 m; la vega no se ensancha de golpe
        P = L.p[i]; R = 16 * float(sc[i].max()) + ALCANCE / .75; lo = np.maximum(((P.min(0) - R) / CELL).astype(int), 0); hi = np.minimum(((P.max(0) + R) / CELL).astype(int) + 2, W.n); w = (slice(lo[1], hi[1]), slice(lo[0], hi[0])); n = V[w].shape
        if min(n) < 2 or len(P) < 2: continue
        d, z, s = np.full(n, 1e9, D.dtype), np.zeros(n, Z.dtype), np.ones(n, S.dtype); stamp(d, z, s, P - lo * CELL, L.h[i], sc[i], R); B[w] = np.minimum(B[w], _valle(H[w], G[w], F[w], d, z, s, x_, y_) + 3. * np.maximum(d - (R - 34.), 0))          # al final de su alcance el tramo cede el sitio al vecino sin escalón
    e = smooth01((D[m] / S[m] - 6) / 6); B = np.minimum(B, V); T = np.full(H.shape, np.nan, np.float32); T[m] = V[m] + (B[m] - V[m]) * e; H[m] = np.minimum(antes[m], T[m])          # el lecho y la orilla son siempre del cauce propio
    b = m & ~nd.binary_erosion(m, border_value=1)
    corto = np.zeros(H.shape, bool)
    if (antes - H)[b].max(initial=0.) > .5:                    # la montaña que ni en todo el alcance del río se deja alcanzar: la talla muere antes del límite, con el grano del monte, y no acaba en un paredón
        tope = antes - 3.4 * CELL * np.maximum(nd.distance_transform_edt(m) - 1, 0); corto = m & (T < tope); T[corto] = tope[corto]; H[corto] = tope[corto]; T[b] = H[b]; corto |= m & nd.binary_dilation(b)
    q = np.where(b, antes - H, 0); tallado = antes - H > .5
    for eje in (0, 1):                                         # un escalón en la propia talla, que sus vecinos no anuncian; las crestas y cantiles de la montaña no cuentan
        s = np.abs(np.diff(T, axis=eje)); u, v = (np.s_[:-1], np.s_[1:]) if eje == 0 else (np.s_[:, :-1], np.s_[:, 1:]); d = np.abs(np.diff(H, axis=eje)) * ~np.where(H[u] < H[v], corto[u], corto[v])
        q[u] = np.maximum(q[u], np.where((tallado[u] | tallado[v]) & (d > 2.5) & (s - 1.35 * np.fmax(np.roll(s, 1, eje), np.roll(s, -1, eje)) > 2.5 + .7 * np.abs(np.diff(antes, axis=eje))), d, 0))
    W.saltos = q; return H, m


def tiende_saltos(H, antes, D, Z, S, dique=None, tope=1.4, cerca=30.):
    """Entre dos brazos de un recodo que van a cotas muy distintas, y tan juntos que cada uno guarda su orilla, el suelo saltaba de golpe donde deja de mandar uno y empieza el otro. El salto se reparte
    en una cuesta por los dos lados, sin tocar el lecho, la orilla ni la mota que sujeta el agua. Devuelve cuántos ha repartido."""
    M = np.zeros(H.shape, bool); z = np.where(D < 1e8, Z, np.nan); tallado = antes - H > .5          # la montaña sin tallar conserva sus escarpes
    for e, (u, v) in enumerate(((np.s_[:-1], np.s_[1:]), (np.s_[:, :-1], np.s_[:, 1:]))): d = np.abs(H[u] - H[v]); k = (d > tope) & (d - 1.35 * np.maximum(np.roll(d, 1, e), np.roll(d, -1, e)) > .5 * tope) & (np.abs(z[u] - z[v]) > tope) & (tallado[u] | tallado[v]); M[u] |= k; M[v] |= k
    if not M.any(): return 0
    l, n = nd.label(cv2.dilate(M.astype(np.uint8), np.ones((9, 9), np.uint8))); R = int(cerca / CELL) + 8
    for j, a in enumerate(nd.find_objects(l), 1):
        w = tuple(slice(max(k.start - R, 0), k.stop + R) for k in a); d = nd.distance_transform_edt(~(M[w] & (l[w] == j))) * CELL; k = ((1 - smooth01((d - 4.) / (cerca - 4.))) * smooth01((D[w] / np.maximum(S[w], 1e-3) - 5.4) / 1.8)).astype(np.float32); h = h0 = H[w]
        for _ in range(60): h = h + (nd.gaussian_filter(h, 2., mode="nearest") - h) * k; h = h if dique is None else np.maximum(h, np.minimum(h0, dique[w]))
        H[w] = h
    return n


def paredones(W):
    """El paredón se busca al tallar el valle, pero solo cuenta si sigue ahí cuando las motas, las orillas y las confluencias ya están hechas. El que
    queda, al pie de una sierra muy alta, se desmorona como lo haría la ladera; si aun así sigue en pie, la auditoría lo da por fallo."""
    if getattr(W, "saltos", None) is None: return
    q0 = W.saltos; del W.saltos
    def quedan():
        H = W.H; f = np.zeros(H.shape, np.float32)
        for u, v in ((np.s_[:-1], np.s_[1:]), (np.s_[:, :-1], np.s_[:, 1:])): d = np.abs(H[u] - H[v]); f[u] = np.maximum(f[u], d); f[v] = np.maximum(f[v], d)
        return np.where(f > np.minimum(.8 * q0, 2.4), q0, 0)
    q = quedan()
    if q.max(initial=0) > .5:
        d = nd.distance_transform_edt(q <= .5) * CELL; t = np.minimum(2.2 + .06 * np.maximum(d - 10., 0) ** 1.5, 400.)          # lejos del paredón no se toca nada
        antes = W.H; W.H = _derrumbe(W.H.astype(np.float32).copy(), t.astype(np.float32)).astype(antes.dtype); W.log["paredones_desmoronados"] = int((antes - W.H > .05).sum()); q = quedan()
    if q.max(initial=0) > .5: z, x = np.unravel_index(int(q.argmax()), q.shape); W.cortes.append(("valle", int(x * CELL), int(z * CELL), round(float(q[z, x]), 2)))


def _aguas(W):
    """Traza ríos sobre el relieve final y talla el cauce con el perfil medido en las referencias."""
    cfg, H, c = W.cfg, W.H, 4.; r = rng(cfg, "agua"); bed = None
    if W.geo["trazas"]: return trazas(W, r)
    n_, l_ = orografia.cuantos(cfg.rios), orografia.cuantos(cfg.lagos); modo = cfg.encuentro
    if modo == "juntos" and n_ is None: n_ = int(round(4 * (cfg.size / 2048) ** .5))
    if l_: orografia.hoyas(W, l_)
    if W.geo["lagos"] or l_: bed = lagos(W, r); H = W.H
    h = H[::2, ::2].astype(np.float64).copy(); ny, nx = h.shape; h += np.where(h > .5, noise(h.shape, c, 260, r, 2.6, 30) * .9, 0)      # meandros en llano
    base = h <= .05; lb = nd.label(base)[0]; t_ = np.bincount(lb.ravel()) * c * c < 4000.; t_[np.unique(np.r_[lb[0], lb[-1], lb[:, 0], lb[:, -1]])] = False; mar_ = base & ~t_[lb]; base = base & (nd.distance_transform_edt(~mar_) * c < 60.) if mar_.any() else mar_          # un charco a ras de mar, tierra adentro, no es el mar: el río lo cruza y sigue
    b_ = np.zeros(h.shape, bool); b_[0] = b_[-1] = b_[:, 0] = b_[:, -1] = True; wt = np.full(h.shape, c * c)
    if "rumbo" in W.geo and not cfg.sea_side:                  # el río mayor entra por la cabecera ya crecido y solo sale por la boca
        a_ = W.geo["rumbo"]; Z_, X_ = np.mgrid[0:ny, 0:nx]; s_ = (X_ / nx - .5) * np.cos(a_) + (Z_ / ny - .5) * np.sin(a_); hd = b_ & (s_ > .1); j = np.argmin(np.where(hd, h, 1e9)); wt.ravel()[j] += 3.2e6; b_ &= s_ < -.05
    br_ = orografia.cuantos(cfg.brazos); mar_ = base
    for otra in (False, True):
        if n_ and (n_ > 1 or otra): b_, _ = orografia.entradas(W, h, b_, mar_, wt, max(n_ // 2, 1) if modo != "juntos" else max(n_ - 1, 1), rng(cfg, "ríos pedidos"), modo == "juntos")
        base = mar_ | b_; rec, _, f = fill_receivers(h, base, c); A = accumulate(rec, f, wt); W.acc = A.reshape(ny, nx)
        thr = W.geo["umbral"] if n_ is None else 1.1e5 if modo != "juntos" else 6e4; ch = (A > thr) & (h.ravel() > .3)
        if n_ == 0 or n_ is None and not br_ or ch.sum() * c > 900: break
        n_ = n_ or 1          # se ha pedido un río, o un río que se parta, y el paisaje no da ninguno: llega de fuera
    don = np.zeros(A.size, int); np.add.at(don, rec[ch], 1)
    heads = np.nonzero(ch & (don == 0))[0]; heads = heads[np.argsort(-f.ravel()[heads])]; seen = {}
    prof_x = np.array([0, 2, 4, 6, 8, 12, 16, 24.]); prof_y = np.array(par("perfil_cauce_m[0,2,4,6,8,12,16,24,40]")[:8])
    D = np.full(H.shape, 1e9, np.float32); Z = np.zeros(H.shape, np.float32); S = np.ones(H.shape, np.float32)
    paths = []
    for a in heads:
        path = [a]
        while rec[path[-1]] != path[-1] and path[-1] not in seen: seen[path[-1]] = len(paths); path.append(rec[path[-1]])
        if len(path) * c < 220:
            for q in path[:-1]: seen.pop(q, None)
            continue
        paths.append(path)
    if n_ is None and modo == "sueltos": paths, seen = orografia.escoge(paths, seen, A, len(paths), c, nx, modo)
    if n_ is not None: paths, seen = orografia.escoge(paths, seen, A, n_, c, nx, modo) if n_ else ([], {}); A = np.maximum(A, 4.6e5)          # un río que se pide por su nombre no es un hilo de agua
    end = [A[q[-2]] * len(q) if q[-1] not in seen else 0. for q in paths]; big = int(np.argmax(end)) if paths else -1          # el río mayor de la comarca
    sz, sx = np.nonzero(H[::4, ::4] < -.5); sea = np.c_[sx, sz] * CELL * 4.
    r_m = rng(cfg, "serpenteo")
    for i, path in enumerate(paths):
        ij = np.array(path); p = np.c_[ij % nx, ij // nx] * c
        if path[-1] not in seen and (np.abs(p[-1] - cfg.size / 2) < cfg.size / 2 - 9).all():          # la ría entra en el mar, no muere en la playa
            d = np.hypot(sea[:, 0] - p[-1, 0], sea[:, 1] - p[-1, 1]) if len(sea) else np.array([1e9]); k = int(np.argmin(d))
            if 8 < d[k] < 260: m_ = int(d[k] / c); p = np.vstack([p, p[-1] + (sea[k] - p[-1]) * np.linspace(0, 1, m_ + 1)[1:, None]]); ij = np.r_[ij, np.full(m_, ij[-1])]
        e = p[[0, -1]].copy(); mj = i == big; k_, am = (6., 24.) if mj else (3., 9.)
        p = resample(p, 12); q = np.c_[nd.gaussian_filter1d(p[:, 0], 2.2, mode="nearest"), nd.gaussian_filter1d(p[:, 1], 2.2, mode="nearest")]; t = tangents(q)
        q += np.c_[-t[:, 1], t[:, 0]] * (nd.gaussian_filter1d(r.normal(size=len(q)), k_) * am * smooth01(np.minimum(np.arange(len(q)), np.arange(len(q))[::-1]) / 6))[:, None]; q[0], q[-1] = e
        an = 2 * AGUA[0] * np.clip((np.interp(np.linspace(0, 1, len(q)), np.linspace(0, 1, len(ij)), A[ij]) / 1.5e6) ** .35, .55, 1.5) * (float(np.clip(cfg.river, *W.geo["caudal"])) if mj else 1.); q = serpentea(q, an, H, r_m)
        q = resample(q, 5); area = np.interp(np.linspace(0, 1, len(q)), np.linspace(0, 1, len(ij)), A[ij]); j = seen.get(path[-1]); une = j is not None and j < len(W.rivers) and j != i
        if une: R = W.rivers[j]; n0 = len(q); q, k = confluye(q, R, AGUA[0] * float(np.clip((area[-1] / 1.5e6) ** .35, .55, 1.5))); q = resample(q, 5); area = np.interp(np.linspace(0, 1, len(q)), np.linspace(0, 1, n0), area)
        t = tangents(q); n = np.c_[-t[:, 1], t[:, 0]]; hz = np.min([nd.map_coordinates(H, [(q[:, 1] + n[:, 1] * o) / CELL, (q[:, 0] + n[:, 0] * o) / CELL], order=1, mode="nearest") for o in (-16., -8., 0., 8., 16.)], 0); sc = np.clip((area / 1.5e6) ** .35, .55, 1.5)
        if mj: sc = np.clip(sc * cfg.river, *W.geo["caudal"]) * np.interp(np.arange(len(q)) * 5., [0, 350], [.55, 1.]); sc = nd.gaussian_filter1d(sc, 4)
        hz = np.minimum.accumulate(nd.minimum_filter1d(hz, 5) - .55 * sc)
        if une: dR, kR = cKDTree(R.p).query(q); yR = R.y[np.minimum(kR, k)]; dentro = dR < R.w[kR] + 1.; sube = np.maximum(np.nonzero(~dentro)[0].max(initial=0) - np.arange(len(q)), 0) * 5.; yR[~dentro] = yR[dentro][0] if dentro.any() else R.y[k]; hz = np.maximum(hz, yR - AGUA[1] * np.sqrt(sc))          # el río mayor remansa a su afluente: las dos láminas se encuentran a la misma cota
        hz = nd.gaussian_filter1d(hz, 3., mode="nearest")          # sin escalones: el agua baja de forma continua
        up_ = (len(q) - 1 - np.arange(len(q))) * 5.          # y llega enrasada al río mayor o al mar
        if une: hz = np.minimum(hz, yR - AGUA[1] * np.sqrt(sc) + remonta(np.maximum(sube - 5., 0), .03, .15, 600.))
        elif (np.abs(q[-1] - cfg.size / 2) < cfg.size / 2 - 9).all(): hz = np.minimum(hz, -.72 * np.sqrt(sc[-1]) + remonta(up_, .02, .13, 900.))
        L = Line("río", q, np.maximum(hz, -.8 * np.maximum(np.sqrt(sc), 1.)), main=mj); L.sc = sc; L.w = AGUA[0] * sc; L.y = np.minimum.accumulate(L.h + AGUA[1] * np.sqrt(sc)); 
        if une: L.une = j, int(k); L.y = np.where(dentro, yR - .05, np.maximum(L.y, yR))          # bajo la lámina del río mayor, sin asomar
        W.rivers.append(L); stamp(D, Z, S, q, L.h, sc, 16 * float(sc.max()) + ALCANCE / .75)          # semiancho y cota de la lámina
    if br_: orografia.brazos(W, H, br_, rng(cfg, "brazos"), lambda L: stamp(D, Z, S, L.p, L.h, L.sc, 16 * float(L.sc.max()) + ALCANCE / .75))
    H0 = H.copy(); H, m = talla(W, H, D, Z, S, prof_x, prof_y)
    # el agua no puede quedar colgada: donde la vega es más baja que la lámina, el río corre entre motas que mueren en la llanura
    # la mota cae cada vez más deprisa: una suave y larga rellenaría la ladera de detrás de la loma y acabaría en un paredón
    e = D[m] / S[m]; x = np.maximum(0, D[m] - 14 * S[m]); mota = Z[m] + AGUA[1] * np.sqrt(S[m]) + np.interp(e, [5.2, 7.5, 14.], [-.05, .34, .42]) - x * .09 - np.maximum(0, x - 20.) ** 2 * .0022; u = (e > 5.2) & (H[m] > .2)
    # y nace siempre en la ribera: la ladera de otra vertiente, por honda que sea, no la toca; al alejarse muere antes del borde de lo tallado
    alza = np.zeros(H.shape, np.float32); alza[m] = np.where(u, np.maximum(mota - H[m], 0), 0) * smooth01((ALCANCE / .75 - 6. - x) / 34.); lb, _ = nd.label(alza > .02); suyo = np.zeros(lb.max() + 1, bool); suyo[np.unique(lb[m][e < 8.])] = True; suyo[0] = False; H = H + np.where(suyo[lb], alza, 0).astype(H.dtype); dique = np.full(H.shape, -1e9, np.float32); dique[m] = np.where(u & (e < 14.), mota, -1e9); W.log["saltos_tendidos"] = tiende_saltos(H, H0, D, Z, S, dique); H = H if bed is None else np.where(W.lake, np.minimum(H, bed), H); W.H = H; W.land = H > 0; W.river_d = D - AGUA[0] * np.maximum(S - 1, 0); W.river_s = S          # distancia «equivalente»: la orilla queda siempre a unos 5 m
    if getattr(W, "lake", None) is not None and W.lake.any():  # el lago es agua como la del río para calles, casas, cercas y arboleda
        lg = W.lake; W.river_d = np.minimum(W.river_d, 5. + (nd.distance_transform_edt(~lg) - nd.distance_transform_edt(lg)) * CELL).astype(np.float32)
    km = sum(len(x.p) * 5 for x in W.rivers) / 1000; W.log["ríos_km"] = round(km, 2)
    return W


def lagos(W, r):
    """Toda cubeta cerrada de cierto tamaño se llena hasta su rebosadero. Devuelve el fondo; el terreno queda enrasado para que los ríos crucen por la lámina."""
    H, c = W.H, 4.; h = H[::2, ::2].astype(np.float64); base = h <= .05; base[0] = base[-1] = base[:, 0] = base[:, -1] = True; _, _, f = fill_receivers(h, base, c); hondo = f - h; lb, n = nd.label(hondo > .35); a = np.bincount(lb.ravel()) * c * c; mx = nd.maximum(hondo, lb, np.arange(n + 1)); keep = [i for i in range(1, n + 1) if a[i] > 1400 and mx[i] > .8]; keep = sorted(keep, key=lambda i: -a[i])[:int(46 * W.geo["lagos"]) if not getattr(W, "hoyas", None) else 400]; fondo = H.copy(); W.lake = np.zeros(H.shape, bool); N = H.shape[0]
    for i in keep:
        if (O := getattr(W, "hoyas", None)) and not any((lb[int(p[1] / c) - 1:int(p[1] / c) + 2, int(p[0] / c) - 1:int(p[0] / c) + 2] == i).any() for p, _ in O): continue          # si los lagos van contados, las charcas de más no se llenan
        s = nd.find_objects((lb == i).astype(int))[0]; z = float(np.median(f[lb == i])); w = tuple(slice(max(0, 2 * q.start - 8), min(N, 2 * q.stop + 8)) for q in s); near_ = nd.zoom(nd.binary_dilation(lb[tuple(slice(max(0, q.start - 4), min(h.shape[0], q.stop + 4)) for q in s)] == i, iterations=2).astype(np.float32), 2, order=0); near_ = np.pad(near_, ((0, max(0, H[w].shape[0] - near_.shape[0])), (0, max(0, H[w].shape[1] - near_.shape[1]))), mode="edge")[:H[w].shape[0], :H[w].shape[1]] > .5; y = z - .12; M = (H[w] < y) & near_; lm, k = nd.label(M)
        if not k: continue
        M = lm == 1 + np.argmax(np.bincount(lm.ravel())[1:])
        if M.sum() * 4 < 900: continue
        q = np.where(M, np.minimum(H[w], y - .25 - .16 * np.minimum(nd.distance_transform_edt(M) * CELL, 16)), H[w]); fondo[w] = np.minimum(fondo[w], q); H[w] = np.where(M, y, H[w]); W.lake[w] |= M; W.lakes.append({"y": y, "m": M, "o": (w[1].start, w[0].start), "clase": "lago"})
    W.H = H; W.log["lagos"] = [len(W.lakes), round(float(W.lake.mean()) * 100, 1)]; return fondo


def trazas(W, r):
    """Brazos y caños del delta: agua a la cota del mar entre motas. Un caño va de un cauce al siguiente, o de un cauce al mar, y no corre nunca pegado a la costa."""
    H = W.H; D = np.full(H.shape, 1e9, np.float32); Z = np.zeros(H.shape, np.float32); S = np.ones(H.shape, np.float32); W.acc = np.full(H[::2, ::2].shape, 3e4); prof_x = np.array([0, 2, 4, 6, 8, 12, 16, 24.]); prof_y = np.array(par("perfil_cauce_m[0,2,4,6,8,12,16,24,40]")[:8]); m = W.cfg.size
    mar = (nd.distance_transform_edt(H > .05) * CELL).astype(np.float32); lb, _ = nd.label(H <= .05); fuera_ = np.unique(np.r_[lb[0], lb[-1], lb[:, 0], lb[:, -1]]); abierto = np.isin(lb, fuera_[fuera_ > 0]).astype(np.float32)
    def boca(p):
        """Un brazo acaba al salir a mar abierto: no sigue excavando el fondo ni parte los islotes de delante. Una ensenada estrecha sí la cruza."""
        a = near(abierto, p) > .5; k = next((i for i in range(len(p) // 5, len(p)) if a[i:i + 22].all()), len(p)); return p[:k + 5]
    def caños(p):
        """Los trozos de una traza que valen: entre dos cauces seguidos, y del último hasta el mar o el borde del mapa. Ninguno se acaba en mitad del campo."""
        d = np.min([cKDTree(R.p).query(p)[0] for R in W.rivers], 0) if W.rivers else np.full(len(p), 1e3); c = np.nonzero(d < 8)[0]
        if not len(c): return []
        s = np.diff(c) > 3; a, b = c[np.r_[True, s]], c[np.r_[s, True]]; o = [(p[u:v + 1], d[u:v + 1], 8) for u, v in zip(b[:-1], a[1:]) if r.random() < .75]
        for q, g in ((p[b[-1]:], d[b[-1]:]), (p[a[0]::-1], d[a[0]::-1])):
            agua = np.nonzero(near(mar, q) < 1.)[0]
            if len(agua): k = int(agua[0]) + 4; o.append((q[:k], g[:k], 22))
            elif min(q[-1].min(), m - q[-1].max()) < 14: o.append((q, g, 1))
        return [q for q, g, cola in o if len(q) >= 26 and near(H, q).max() < 9 and near(mar, q[:-cola]).min() > 110 and g[9:-min(cola, 9)].min() > 48]
    for p, sc, canal in W.geo["trazas"](W.cfg, r):
        ok = ((p > -30) & (p < m + 30)).all(1); lb, k = nd.label(ok)
        if not k: continue
        p = p[lb == 1 + np.argmax(np.bincount(lb)[1:])]
        for p in caños(p) if canal else [boca(p)] if len(p) >= 18 else []:
            q = resample(p, 5); s_ = np.full(len(q), sc) * (1 if canal else 1 + .16 * nd.gaussian_filter1d(r.normal(size=len(q)), 14) * 5); L = Line("río", q, -AGUA[1] * np.sqrt(s_), main=not W.rivers); L.sc = s_; L.w = AGUA[0] * s_; L.y = np.zeros(len(q)); L.canal = canal; L.mar = True; W.rivers.append(L); stamp(D, Z, S, q, L.h, s_, 16 * float(s_.max()) + ALCANCE / .75)
    H, M = talla(W, H, D, Z, S, prof_x, prof_y); mo = np.interp(D[M] - 5.2 * S[M], [2.5, 6, 13, 24], [0, .55, .55, 0]); H[M] = np.where((D[M] > 5.2 * S[M] + 2) & (H[M] > .5) & (H[M] < 6), H[M] + mo, H[M]); W.H = H; W.land = H > 0; W.river_d = D - AGUA[0] * np.maximum(S - 1, 0); W.river_s = S; W.log["ríos_km"] = round(sum(len(x.p) * 5 for x in W.rivers) / 1000, 2); return W


@njit(cache=True)
def _stamp(D, Z, S, p, h, s, R, c):
    ny, nx = D.shape
    for i in range(len(p) - 1):
        ax, az, bx, bz = p[i, 0], p[i, 1], p[i + 1, 0], p[i + 1, 1]; L = max((bx - ax) ** 2 + (bz - az) ** 2, 1e-9)
        for z in range(max(0, int((min(az, bz) - R) / c)), min(ny, int((max(az, bz) + R) / c) + 2)):
            for x in range(max(0, int((min(ax, bx) - R) / c)), min(nx, int((max(ax, bx) + R) / c) + 2)):
                t = ((x * c - ax) * (bx - ax) + (z * c - az) * (bz - az)) / L; t = min(1., max(0., t))
                d = np.sqrt((x * c - ax - t * (bx - ax)) ** 2 + (z * c - az - t * (bz - az)) ** 2)
                if d < D[z, x]: D[z, x] = d; Z[z, x] = h[i] + t * (h[i + 1] - h[i]); S[z, x] = s[i] + t * (s[i + 1] - s[i])


@njit(cache=True)
def _stamp_edge(D, S, p, s, R, c):
    """Como _stamp, pero gana la vía cuyo borde queda más cerca, no la de eje más próximo."""
    ny, nx = D.shape
    for i in range(len(p) - 1):
        ax, az, bx, bz = p[i, 0], p[i, 1], p[i + 1, 0], p[i + 1, 1]; L = max((bx - ax) ** 2 + (bz - az) ** 2, 1e-9)
        for z in range(max(0, int((min(az, bz) - R) / c)), min(ny, int((max(az, bz) + R) / c) + 2)):
            for x in range(max(0, int((min(ax, bx) - R) / c)), min(nx, int((max(ax, bx) + R) / c) + 2)):
                t = ((x * c - ax) * (bx - ax) + (z * c - az) * (bz - az)) / L; t = min(1., max(0., t))
                d = np.sqrt((x * c - ax - t * (bx - ax)) ** 2 + (z * c - az - t * (bz - az)) ** 2)
                if d - s < D[z, x] - S[z, x]: D[z, x] = d; S[z, x] = s


def stamp(D, Z, S, p, h, s, R):
    _stamp(D, Z, S, np.asarray(p, float), np.asarray(h, float), np.asarray(s, float) * np.ones(len(p)), float(R), CELL)
