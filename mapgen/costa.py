"""El borde del mar: calle y muelle de los pueblos marineros, faro en el cabo, y las costas bajas que no son playa (manglar, marisma, brezal)."""
import cv2
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from skimage.measure import find_contours

from .core import CELL, Line, bil, has, near, noise, resample, rng, slope_deg, smooth01, tangents, pega

H_ = lambda s: [n for n in s.split() if has(n)]


def mar(W):
    """Agua unida al exterior del mapa: una laguna interior no es mar."""
    if getattr(W, "_mar", None) is None:
        lb, n = nd.label(W.H < 0); b = np.unique(np.r_[lb[0], lb[-1], lb[:, 0], lb[:, -1]]); W._mar = np.isin(lb, b[b > 0])
    return W._mar


def orilla(W, c, R):
    """Trozo de costa más cercano a c dentro del radio R: puntos cada metro y dirección tierra adentro."""
    M = mar(W); lo = np.maximum(((c - R - 60) / CELL).astype(int), 0); hi = np.minimum(((c + R + 60) / CELL).astype(int) + 1, W.n); w = (slice(lo[1], hi[1]), slice(lo[0], hi[0])); A = np.where(M[w], np.minimum(W.H[w], -.01), np.maximum(W.H[w], .01)); best = None
    for q in find_contours(nd.gaussian_filter(A, 1.2), 0.):
        p = (q[:, ::-1] + lo) * CELL
        if len(p) < 30: continue
        p = resample(p, 1.); p = np.c_[nd.gaussian_filter1d(p[:, 0], 11., mode="nearest"), nd.gaussian_filter1d(p[:, 1], 11., mode="nearest")]; d = np.linalg.norm(p - c, axis=1); ok = (d < R) & (p > 55).all(1) & (p < W.cfg.size - 55).all(1); lb, n = nd.label(ok)
        for k in range(1, n + 1):
            i = np.nonzero(lb == k)[0]
            if len(i) > 60 and (best is None or d[i].min() < best[0]): best = (d[i].min(), p[i])
    if best is None: return None
    p = resample(best[1], 1.); t = tangents(p); n_ = np.c_[-t[:, 1], t[:, 0]]; g = np.sign(np.median(bil(W.H, p + n_ * 14) - bil(W.H, p - n_ * 14))) or 1.; return p, n_ * g, float(g)


def frente(W, net):
    """Calle de la marina: corre junto al agua, a la distancia justa para que quepan el muelle y el paseo."""
    k = W.ent["cultivos"].get("puerto", .3 if W.cfg.sea_side else 0.); W.puertos = []
    if not k: return
    r = rng(W.cfg, "marina"); hechos = 0
    for N in sorted(W.nuclei, key=lambda q: -q["size"]):
        if N["size"] < 12 or r.random() > min(1., k * (1.25 if hechos == 0 else .8)): continue
        O = orilla(W, N["p"], N["r"] * 1.25 + 30)
        if O is None: continue
        q, out, g = O; off = float(r.uniform(14.5, 21.)); p = q + out * off; h = bil(W.H, p); s = near(slope_deg(nd.gaussian_filter(W.H, 3)), p); ok = (h > 1.) & (h < 7.5) & (s < 13) & (near(W.river_d, p) > 34); ok = nd.binary_closing(ok, iterations=8) & (h > .6) & (near(W.river_d, p) > 26); lb, n = nd.label(ok)
        if not n: continue
        c = 1 + int(np.argmax(np.bincount(lb)[1:])); i = np.nonzero(lb == c)[0]
        if len(i) < 72: continue
        m = i[np.argmin(np.linalg.norm(p[i] - N["p"], axis=1))]; L_ = min(len(i), r.uniform(110, 240)); a = int(np.clip(m - L_ / 2, i[0], max(i[0], i[-1] - L_))); i = np.arange(a, min(a + int(L_), i[-1] + 1)); A = p[i][::5]; T = np.vstack([L.p for L in W.roads if L.kind in ("asfalto", "tierra", "calle")]); best = []
        for e in (A[0], A[-1]):                                # los dos cabos suben a buscar la red
            v = T - e; ln = np.linalg.norm(v, axis=1); o = out[i[len(i) // 2]]; f = np.nonzero((ln < 260) & (ln > 14) & (v @ o / np.maximum(ln, 1) > .1))[0]; hit = None
            for h_ in f[np.argsort(ln[f])][:60]:
                w = e + np.linspace(0, 1, 18)[:, None] * v[h_]; z = bil(W.H, w)
                if z.min() > .9 and np.abs(np.diff(z)).max() / (ln[h_] / 17) < .22 and near(W.river_d, w).min() > 18: hit = T[h_]; break
            best.append(hit)
        if best[0] is None and best[1] is None: continue
        K = net.finish(np.vstack(([best[0][None]] if best[0] is not None else []) + [A] + ([best[1][None]] if best[1] is not None else [])), "calle", tag="ribera")
        if K is None or bil(W.H, K.p).min() < .5: continue
        net.add([K]); N["puerto"] = {"q": q[max(i[0] - 14, 0): i[-1] + 15], "out": out[max(i[0] - 14, 0): i[-1] + 15], "g": g, "off": off}; hechos += 1; W.puertos.append((N["size"], len(i)))
    W.log["puertos"] = [f"{a} casas, {b} m" for a, b in W.puertos]


def desembarcos(S):
    """El embarcadero de cada isla sin puente: tablero que entra en el agua hasta que hay calado, barca amarrada y los enseres en la orilla."""
    from .ribera import TABLA, bear, foot, has, rot
    from .solid import OBJETO
    W = S.W; r = rng(W.cfg, "desembarcos"); n = "PierWooden_01_10m"
    for D in W.desembarcos:
        v = D["v"] / np.linalg.norm(D["v"]); y = bear(-v); p = D["p"] - v * .5; top = float(np.clip(bil(W.H, p[None])[0], .55, .95)); k = 1
        while k < 4 and bil(W.H, (p + v * (10.5 * k - 1))[None])[0] > -1.5: k += 1
        for i in range(k): q = p + v * 10.512 * i; W.add("Muelle", n, *q, y, 1., dy=float(top - TABLA - .01 * i - bil(W.H, q[None])[0]), tag="isla"); S.sol.add(foot(n, *q, y), OBJETO)
        if r.random() < .45:                                   # cabecera en L para abarloar
            g = r.choice([-1, 1]); q = p + v * (10.512 * k - 1.1) + rot(y) @ np.array([g * .9, 0.]); f = foot(n, *q, y - g * 90)
            if not len(S.sol.hits(f, None)): W.add("Muelle", n, *q, y - g * 90, 1., dy=float(top - TABLA - .06 - bil(W.H, q[None])[0]), tag="e"); S.sol.add(f, OBJETO)
        if has("PedalBoat_01_blue"):
            m = str(r.choice(["PedalBoat_01_blue", "PedalBoat_01_red", "BoatWreck_01"])); q = p + v * (10.512 * k - 5.5) + rot(y) @ np.array([r.choice([-1, 1]) * 2.4, 0.]); f = foot(m, *q, y)
            if not len(S.sol.hits(f, None)): W.add("Muelle", m, *q, y + r.normal(0, 7), 1., dy=float(-.22 - bil(W.H, q[None])[0]), tag="barca"); S.sol.add(f, OBJETO)
        t = np.array([-v[1], v[0]]); g = r.choice([-1, 1])
        if has("LifeBuoy_01_stand"): S.spot("Muelle", "LifeBuoy_01_stand", *(p - v * 1.6 + t * g * 1.9), y, tilt=False)
        S.comp(str(r.choice(["barca vieja", "barca varada", "barca en dique"])), p - v * r.uniform(5, 8) - t * g * r.uniform(5, 8), y + r.normal(0, 30), free=True)


def linea(W, N, r):
    """La orilla del puerto como un cauce más, para que muros, escaleras, paseo y embarcaderos se tracen con las mismas reglas. Se draga delante del muelle."""
    P = N.get("puerto")
    if not P: return []
    q, o = P["q"], P["out"]; H = W.H; lo = np.maximum(((q.min(0) - 80) / CELL).astype(int), 0); hi = np.minimum(((q.max(0) + 80) / CELL).astype(int) + 1, W.n); w = (slice(lo[1], hi[1]), slice(lo[0], hi[0])); Z, X = np.mgrid[w]; A = np.c_[X.ravel(), Z.ravel()] * CELL; d, j = cKDTree(q).query(A); t = ((A - q[j]) * o[j]).sum(1); m = (t < 0) & (d < 70) & mar(W)[w].ravel(); h = H[w].ravel().copy(); f = smooth01(np.minimum(j, len(q) - 1 - j) / 14.) * smooth01((70 - d) / 26); z = -np.interp(d, [0, 5, 14, 40], [.2, 1.1, 2.3, 3.]); h[m] += (np.minimum(h[m], z[m]) - h[m]) * f[m]; H[w] = h.reshape(H[w].shape)
    j = np.unique(np.linspace(0, len(q) - 1, max(2, round((len(q) - 1) / 5) + 1)).round().astype(int)); p = q[j] - o[j] * 26.; L = Line("río", p); L.w = np.full(len(p), 26.); L.y = np.zeros(len(p)); L.q = q[j]; L.o = o[j]; L.g = 1.; N.setdefault("paseo", {"mar": True, "g": 1., "i": (0, len(p) - 1)}) if r.random() < .6 and N["size"] >= 16 else None; return [L]


# ---------------------------------------------------------------- costas bajas
def vegas(W, ha=4.):
    """Los llanos de más de cuatro hectáreas a menos de tres metros sobre el mar. Nadie los labra ni edifica: la marea viva los encharca."""
    H = W.H[::4, ::4]; m = nd.binary_opening((H > .1) & (H < 2.8) & (np.hypot(*np.gradient(nd.gaussian_filter(H, 1.5), 4 * CELL)) < .014), iterations=2); l, n = nd.label(m); a = np.bincount(l.ravel()) * (4 * CELL) ** 2 / 1e4; a[0] = 0.; V = np.isin(l, np.nonzero(a > ha)[0]).astype(np.float32)
    return cv2.resize(nd.gaussian_filter(nd.binary_dilation(V > 0, iterations=3).astype(np.float32), 1.5), (W.n, W.n)) if V.any() else None


def esteros(W):
    """Marisma: la llanura que casi toca el nivel del mar se la reparten caños estrechos y retorcidos por los que entra la marea. En unas costas es lo habitual; en las demás, solo donde el relieve deja una vega rasa."""
    k = W.ent["cultivos"].get("marisma", 0.); W.marisma = np.zeros(W.H.shape, np.float32)
    if not mar(W).any() or (V := vegas(W) if W.cfg.entorno != "arido" and (W.geo.get("f") or {}).get("tipo") != "delta" else None) is None and not k: return
    r = rng(W.cfg, "marisma"); H = W.H; dm = nd.distance_transform_edt(~mar(W)) * CELL; n4 = (W.n // 2 + 1,) * 2; up = lambda a: cv2.resize(a, (W.n, W.n)); s = slope_deg(nd.gaussian_filter(H, 4)); zona = up(noise(n4, 4., 900, r, 2.4, 80)); f = smooth01((2.9 - H) / 1.) * smooth01((5. - s) / 2.5) * smooth01((620 - dm) / 160) * (H > .05) * np.maximum(smooth01((zona + 2.2 * k - .9) / .5) * (k > 0), 0. if V is None else V * np.clip(.85 + .3 * zona, .3, 1.)); f = nd.gaussian_filter(f.astype(np.float32), 3)
    a = np.abs(up(noise(n4, 4., 150, r, 2.2, 26))); b = np.abs(up(noise(n4, 4., 62, r, 2., 14))); c = np.maximum(1 - a / .075, .8 * (1 - b / .07)); c = np.clip(c, 0, 1) * smooth01((f - .35) / .3); W.H = np.where(c > 0, H - (H + .55) * smooth01(c / .7), H).astype(np.float32); W.H = np.where((f > .4) & (c <= 0), np.minimum(W.H, .75 + .25 * W.H), W.H).astype(np.float32); W._mar = None; W.marisma = f; W.land = W.H > 0; W.log["marisma_ha"] = round(float((f > .5).sum()) * CELL ** 2 / 1e4, 1)


def bajas(W):
    """Carrizo y junco en la marisma; mangle con los pies en el agua en los trópicos."""
    from .cover import FLORA, sample, thin
    r = rng(W.cfg, "costas bajas"); n4 = (W.n // 2 + 1,) * 2; up = lambda a: cv2.resize(a, (W.n, W.n)); libre = (W.road_d > W.road_w + 2.5) & (W.keep_d > 5) & (W.river_d > 3); log = {}; edge = lambda p: (p > 5).all(1) & (p < W.cfg.size - 5).all(1)
    if W.marisma.any():
        nz = up(noise(n4, 4., 70, r, 2., 9)); nm = H_(" ".join(FLORA["carrizo"])) or H_("b_phragmites_australis_1 b_phragmites_australis_1b"); d = np.where(libre & (W.H > .02) & (W.H < 1.5), (W.marisma > .4) * 620. * smooth01((nz - .1) / .5), 0); p = sample(d, r); p = thin(p, r.uniform(.8, 1.7, len(p)), [], r); p = p[edge(p)]; [W.add("Arbustos", str(r.choice(nm)), *z, r.uniform(0, 360), r.uniform(.6, 1.05)) for z in p]; log["carrizo"] = len(p)
    k = W.ent["cultivos"].get("manglar", 0.); mg = [a for a in FLORA.get("manglar", ()) if has(a)]; W.mangle = np.zeros(W.H.shape, np.float32)
    if k and mg and mar(W).any():
        M = mar(W); d = nd.distance_transform_edt(~M) * CELL; e = nd.distance_transform_edt(M) * CELL; nz = up(noise(n4, 4., 420, r, 2.2, 40)); g = noise(n4, 4., 30, r, 1.6, 5); f = smooth01((34 - d) / 14) * smooth01((46 - e) / 18) * (W.H > -1.5) * (W.H < 1.5) * smooth01((nz + .9 * k - .2) / .4) * smooth01((14 - slope_deg(nd.gaussian_filter(W.H, 3))) / 5); hub = np.array([q["p"] for q in W.nuclei if q.get("puerto")]).reshape(-1, 2); X = np.arange(W.n) * CELL
        for q in hub: f = f * smooth01((np.hypot(X[None] - q[0], X[:, None] - q[1]) - 190) / 60)
        p = sample(np.where(libre, f * 230. * np.exp(.5 * up(g)), 0), r); p = thin(p, r.uniform(2.2, 3.8, len(p)), [(np.vstack(W.trees), 2.4)], r); p = p[edge(p)]; [W.add("Árboles", str(r.choice(mg)), *z, r.uniform(0, 360), s, dy=-r.uniform(0, .15)) for z, s in zip(p, r.uniform(.65, 1.15, len(p)))]; W.trees.append(p); W.mangle = f.astype(np.float32); log["mangles"] = len(p)
        alto = [a for a in ("Mangrove1", "Mangrove2", "Mangrove3", "Mangrove4", "Mangrove5", "Mangrove6") if has(a)]
        if alto:
            r2 = rng(W.cfg, "manglar alto"); g2 = up(noise(n4, 4., 85, r2, 1.8, 12)); den = np.where(libre & (W.road_d > W.road_w + 6) & (W.keep_d > 9), f * smooth01((g2 + .25) / .4) * smooth01((d - 1.5) / 6) * smooth01((W.H + .8) / .5) * 150., 0); q = sample(den, r2); s = r2.uniform(.5, .95, len(q)); q_ = thin(np.c_[q], 4.2 + 3.4 * s, [], r2) if len(q) else q; q_ = q_[edge(q_)]; [W.add("Árboles", str(r2.choice(alto)), *z, r2.uniform(0, 360), float(r2.uniform(.5, .95)), dy=-.12) for z in q_]
            if len(q_): W.trees.append(q_)
            log["mangles_altos"] = len(q_)
    W.log["costas_bajas"] = log


def brezal(W):
    """Monte bajo del litoral ventoso y de la alta tundra: cubre lo que no se labra ni se siega."""
    k = W.ent["cultivos"].get("brezal", 0.); W.brezo = np.zeros(W.H.shape, np.float32)
    if not k: return
    r = rng(W.cfg, "brezal"); n4 = (W.n // 2 + 1,) * 2; up = lambda a: cv2.resize(a, (W.n, W.n)); z = up(noise(n4, 4., 760, r, 2.4, 60)) + .8 * W.H / max(float(np.percentile(W.H, 98)), 10) + .3 * up(noise(n4, 4., 60, r, 1.8, 8)); L = (W.H > 5) & (W.fields == 0) & ~W.forest; u = np.quantile(z[L], 1 - k) if L.any() else 9.; W.brezo = nd.gaussian_filter((smooth01((z - u) / .3) * L).astype(np.float32), 1.); nm = H_("c_vaccinium_myrtillus_01"); from .cover import sample
    if nm: p = sample(np.where((W.brezo > .5) & (W.road_d > W.road_w + 1.5) & (W.keep_d > 3), 210. * smooth01((up(noise(n4, 4., 40, r, 1.8, 6)) + .2) / .6), 0), r); [W.add("Plantas", str(r.choice(nm)), *q, r.uniform(0, 360), r.uniform(.7, 1.2)) for q in p]; W.log["brezal_ha"] = round(float((W.brezo > .5).sum()) * CELL ** 2 / 1e4, 1)


# ---------------------------------------------------------------- terminal de carga
def sitio_terminal(W, r):
    """Un frente de mar recto y llano, cerca de la ciudad pero fuera de ella: (centro del cantil, dirección al mar, largo, fondo)."""
    if r.random() >= W.ent["cultivos"].get("terminal", 0.) or not mar(W).any(): return None
    N = max(W.nuclei, key=lambda q: q["size"]); O = orilla(W, N["p"], min(N["r"] + 1500., W.cfg.size))
    if O is None: return None
    q, o, _ = O; best = None; R = cKDTree(np.vstack([L.p for L in W.roads])); ajeno = [np.asarray(a, np.float32) for f in getattr(W, "reservas", []) for a in (f["todo"], *f.get("anexos", ()))]          # la mar y el suelo de la marina de guerra no se comparten
    for La, F in ((210, 74), (170, 66), (130, 58)):
        for i in range(0, len(q) - La, 12):
            a, b = q[i], q[i + La - 1]; l = np.linalg.norm(b - a)
            if l < .82 * La: continue
            v = (b - a) / l; n = np.array([-v[1], v[0]]); n = n * np.sign(n @ o[i + La // 2]); c = (a + b) / 2; fle = (q[i:i + La] - a) @ n; c = c + n * (np.percentile(fle, 60)); u, t = np.meshgrid(np.linspace(-l / 2 - 6, l / 2 + 6, 15), np.linspace(4, F + 8, 7)); P = c + u.ravel()[:, None] * v + t.ravel()[:, None] * n
            if (P < 60).any() or (P > W.cfg.size - 60).any() or min(np.linalg.norm(P - M["p"], axis=1).min() - M["r"] * .8 for M in W.nuclei) < 20: continue
            h = bil(W.H, P); d = R.query(P)[0].min(); rv = near(W.river_d, P).min()
            if d < 12 or rv < 30 or any(cv2.pointPolygonTest(A, (float(x), float(z)), True) > -90. for A in ajeno for x, z in np.vstack([P, c - n * 40., c + v * l / 2 - n * 40., c - v * l / 2 - n * 40.])): continue
            s = np.abs(h - 2.4).mean() * 9 + h.std() * 9 + fle.std() * 5 + max(d - 60, 0) / 9 + np.linalg.norm(c - N["p"]) / 45 - La / 7
            if best is None or s < best[0]: best = (s, c, n, l, F, v)
        if best is not None and best[0] < 60: break
    return best[1:] if best is not None and best[0] < 95 else None


def explanada(W, T):
    """Relleno a cota de muelle, cantil vertical y dársena dragada delante."""
    c, n, l, F, v = T; R = np.hypot(l / 2, F) + 70; lo = np.maximum(((c - R) / CELL).astype(int), 0); hi = np.minimum(((c + R) / CELL).astype(int) + 1, W.n); w = (slice(lo[1], hi[1]), slice(lo[0], hi[0])); Z, X = np.mgrid[w]; d = np.stack([X * CELL - c[0], Z * CELL - c[1]], -1); s, t = np.abs(d @ v), d @ n; H = W.H[w].copy(); f = (1 - smooth01((s - l / 2 - 1) / 20.)) * (1 - smooth01((t - F - 2) / 26.)) * (t > -.8); H += (2.35 - H) * f; g = (1 - smooth01((s - l / 2 - 4) / 18.)) * smooth01((t + 60) / 24.) * (t <= -.8); z = -np.interp(-t, [0, 6, 30], [1.6, 3.2, 4.2]); H += np.minimum(z - H, 0) * g; pega(W, w, H, "muelle")


def terminal(S, P):
    """Grúas sobre carril, calles de contenedores apilados, tinglados y verja."""
    from . import places, ribera
    from .lots import follow
    from .site import bear
    from .solid import CERCA, EDIFICIO, OBJETO, box, foot, quad
    W, r = S.W, S.r; c, n, l, F, v = P["T"]; p = lambda s, t: c + v * s + n * t; y = 2.35; a = bear(v); muro = H_("ConcreteWall_Retaining_01_8m") or H_("StoneRetainingWall_01_8m StoneRetainingWall_01_8m_V2"); ln = np.array([p(s, .35) for s in np.arange(-l / 2, l / 2 + .1, 1.)]); lc = np.array([p(s, .35) for s in np.arange(-l / 2 + .3, l / 2, .5)]); ribera.pie(W, lc, np.tile(n, (len(lc), 1)), y, 0.)
    follow(S, ln, muro, "Muelle", pitch=7.86, top=lambda s: y + .22, up=-n, road=None); B = []
    def pon(lay, q, s, t, yaw, dy=0., tag="", k=OBJETO, m=0.):
        if not has(q): return False
        z = p(s, t); f = foot(q, *z, yaw, 1., m)
        if len(S.sol.hits(f, (EDIFICIO, OBJETO, CERCA))) or (quad(f) < 4).any() or (quad(f) > W.cfg.size - 4).any(): return False
        W.add(lay, q, *z, yaw, 1., dy=dy, tag=tag, tr=False); S.sol.add(foot(q, *z, yaw), k); return True
    for g in (4.6, 13.4):                                      # carriles de las grúas
        for s in np.arange(-l / 2 + 8, l / 2 - 7, 8.): W.add("Muelle", "HarborRail_01_8m", *p(s, g), a - 90, 1., dy=.01, tag="sobre", tr=False)
    s = -l / 2 + r.uniform(20, 34); gr = H_("HarborCrane_01 HarborCrane_01_green HarborCrane_01_multicolour"); q_ = str(r.choice(gr)); ng = 0
    while s < l / 2 - 14: ng += pon("Muelle", q_, s, 9., a - 90 + (180 if r.random() < .3 else 0)); s += r.uniform(38, 62)
    pas = float(np.clip((P["p"] - c) @ v, -l / 2 + 12, l / 2 - 12))          # calle de entrada, siempre libre
    from . import towns
    for s0, q in zip((-1, 1), r.permutation([x for x in towns.NAVES if has(x) and x != "Office_E_01"])):          # tinglados al fondo, con la calle de entrada libre
        q = str(q); b = box(q); d_ = (b[5] - b[2]) / 2
        for t_, m_ in ((F - d_ - 4, 0.), (F - d_ - 3, 12.), (F - d_ - 6, -12.)):
            z = s0 * (l / 4 + m_ * s0 + r.uniform(-4, 4))
            if abs(z) + (b[3] - b[0]) / 2 < l / 2 - 5 and abs(z - pas) > (b[3] - b[0]) / 2 + 6 and S.free(q, *p(z, t_), bear(-n), m=1., slope=30, road=.6): B.append(S.put(q, *p(z, t_), bear(-n), "industrial", -1)); break
    X, Z = 2.62, 12.5; col = H_("CargoContainer_01_40ft_red CargoContainer_01_40ft_blue CargoContainer_01_40ft_green CargoContainer_01_40ft_grey CargoContainer_01_40ft_olive"); nc = 0
    for t0 in (25.5, 40.):                                     # dos calles de pilas; cada bloque es de un cargador y queda a medias
        s = -l / 2 + r.uniform(9, 14)
        while s < l / 2 - 10:
            m = int(r.integers(3, 9)); fam = [str(x) for x in r.permutation(col)[:2]]; alto = r.choice([1, 2, 2, 3])
            for i in range(m):
                z = s + i * X
                if z > l / 2 - 8 or abs(z - pas) < 7.5 or r.random() < .1: continue
                for h in range(int(np.clip(r.integers(alto - 1, alto + 1), 1, 3))):
                    q = fam[int(r.random() < .25)]
                    if h == 0:
                        if not pon("Muelle", q, z, t0, bear(n)): break
                    else: W.add("Muelle", q, *p(z + r.uniform(-.05, .05), t0 + r.uniform(-.1, .1)), bear(n) + r.uniform(-.4, .4), 1., dy=2.61 * h, tag="sobre", tr=False)
                    nc += 1
            s += m * X + r.uniform(5, 12)
    for _ in range(int(l / 7)): pon("Muelle", str(r.choice(H_("Pallet_01_Pile Pallet_01 BarrelMetal_01_blue BarrelMetal_01_rusty TireStack_01 CrateWooden_01"))), r.uniform(-l / 2 + 4, l / 2 - 4), r.uniform(15.5, 19), r.uniform(0, 360), m=.3)
    for s in np.arange(-l / 2 + 10, l / 2 - 8, r.uniform(26, 34)): pon("Muelle", "LampStreet_E_01_6m", s, 32.6, bear(-n))
    for g in (-1, 1): z = p(g * (l / 2 + 26), -34); W.add("Muelle", "Buoy_01_red" if g > 0 else "Buoy_01_green", *z, r.uniform(0, 360), 1., dy=float(-.1 - bil(W.H, z)[0]), tag="sobre")
    S.mark(np.array([p(-l / 2, 0), p(l / 2, 0), p(l / 2, F), p(-l / 2, F)]))
    u = places.compound(S, -n, B, "industria", (3, 3, 3), P["p"], frente="industrial", lado="industrial", fondo=None, area=np.array([*p(0, F / 2 + 1.), *v, l / 2, F / 2 - 2.]), paso=8.3); W.log["terminal"] = {"largo": round(l), "grúas": ng, "contenedores": nc}; W.paved.append((np.array([p(-l / 2, 0), p(l / 2, 0), p(l / 2, F), p(-l / 2, F)]), "Concrete_01")); return u
