"""Relieve construido y relieve de roca: terrazas con muro de contención, muros de calle y peñascos.

Un desnivel fuerte entre dos solares, o entre la calle y la ladera, se resuelve como lo resuelve la gente: con un escalón
limpio y un muro que lo sujeta, no con un talud que atraviesa el patio."""
import cv2
import numpy as np
from numba import njit
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from . import ladera
from .core import CELL, azar, bil, has, near, noise, resample, rng, slope_deg, smooth01, tangents, pega
from .lots import chain, follow
from .site import bear
from .solid import CONTIENE, borde, box, ROCA, foot, pen, quad

ROCAS = {"lienzo": [n for n in ("GraniteCliff_01", "GraniteCliff_02", "GraniteCliff_03") if has(n)], "copete": ["t_picea_abies_2s", "t_pinus_sylvestris_2s", "t_pinus_sylvestris_1s", "t_picea_abies_1s", "b_juniperus_communis_2w", "b_juniperus_communis_1s"]}
PIEDRA = [n for n in ("StoneRetainingWall_01_8m", "StoneRetainingWall_01_8m_V2") if has(n)]; CORTO = [n for n in ("StoneRetainingWall_01_4m", "StoneRetainingWall_01_4m_V2") if has(n)]
# paredes finas para lo que se sostiene en un jardín o en un bancal: un muro de muelle de dos metros y medio de grueso no pinta nada detrás de una casa
FINO = {k: ([n for n in v.split() if has(n)], p) for k, (v, p) in {"piedra baja": ("StoneWall_02_4m_v1 StoneWall_02_4m_v2 StoneWall_02_4m_v3", 3.), "piedra": ("StoneWall_03_4m", 4.), "tapia": ("BrickWallOld_01_4m_A BrickWallOld_01_4m_B", 1.2), "tapia parda": ("BrickWallOld_01_brown_4m_A BrickWallOld_01_brown_4m_B", 1.2), "ladrillo": ("BrickWall_02_weathered_4m", 1.), "hormigón": ("ConcreteWall_02_4m", .7)}.items()}; FINO = {k: v for k, v in FINO.items() if v[0]}


def pared(W, c, salto, campo=False):
    """Con qué se sostiene un escalón de esa altura en ese sitio: lo que se estile en el pueblo y dé la talla; nada si hace falta obra mayor."""
    A = {k: (n, min(box(x)[4] - box(x)[1] for x in n), p) for k, (n, p) in FINO.items()}; A = {k: v for k, v in A.items() if v[1] > salto + .45 and (not campo or k.startswith("piedra"))}
    if not A: return None
    N = min(W.nuclei, key=lambda n: np.hypot(*(np.asarray(n["p"]) - c)), default=None); casa = azar(W.cfg, "contención", *(N["p"] if N else (0, 0))).random(len(FINO)); w = np.array([A[k][2] * (6. if casa[list(FINO).index(k)] == max(casa[list(FINO).index(j)] for j in A) else 1.) for k in A]); r = azar(W.cfg, "contención", *c); return A[list(A)[int(r.choice(len(A), p=w / w.sum()))]][0]


def talud_y_tapia(S, q, U, hi, lo, ancho=4.):
    """El terreno se mide en celdas de dos metros y una pared fina no tapa el diente que deja un escalón a plomo. Por eso, donde va pared fina el desnivel
    se tiende en talud por detrás y la tapia queda al pie, que es como se hace en un jardín. Devuelve la fracción del desnivel que se pudo tender."""
    W = S.W; fade = smooth01(np.minimum(np.arange(len(q)), np.arange(len(q))[::-1]) * np.linalg.norm(q[1] - q[0]) / 2.5); a = np.maximum(((q.min(0) - 12) / CELL).astype(int), 0); b = np.minimum(((q.max(0) + 12) / CELL).astype(int) + 1, W.n); w = (slice(a[1], b[1]), slice(a[0], b[0])); Z, X = np.mgrid[w]; P = np.c_[X.ravel(), Z.ravel()] * CELL; d, j = cKDTree(q).query(P); t = ((P - q[j]) * U[j]).sum(1); H = W.H[w].ravel().copy(); libre = (S.edge[w].ravel() > .9) & ~S.pad[w].ravel()
    z = (t > -3.2) & (t < ancho) & (d < ancho + .5); tope = lo[j] + (hi[j] - lo[j]) * np.clip(t / ancho, 0, 1); baja = z & (H > tope); preso = float((baja & ~libre).sum() / max(baja.sum(), 1))
    if preso > .12: return False          # detrás hay una casa o una calle: ahí hace falta muro de verdad
    m = baja & libre; H[m] += ((tope - H) * fade[j])[m]; pega(W, w, H, "talud"); return True


def step(S, q, up, hi, lo, reach=(7., 6.)):
    """Convierte la ladera en escalón a lo largo de la línea q: hi por el lado «up», lo por el otro. Devuelve la cota alta final."""
    W = S.W; q = np.asarray(q, float); fade = smooth01(np.minimum(np.arange(len(q)), np.arange(len(q))[::-1]) * np.linalg.norm(q[1] - q[0]) / 3.); a = np.maximum(((q.min(0) - 12) / CELL).astype(int), 0); b = np.minimum(((q.max(0) + 12) / CELL).astype(int) + 1, W.n); w = (slice(a[1], b[1]), slice(a[0], b[0])); Z, X = np.mgrid[w]; P = np.c_[X.ravel(), Z.ravel()] * CELL; d, j = cKDTree(q).query(P); t = ((P - q[j]) * up[j]).sum(1); H = W.H[w].ravel().copy(); free = (S.edge[w].ravel() > .9) & ~S.pad[w].ravel()
    u = (t >= 0) & (t < reach[0]) & (d < reach[0]) & free; v = (t < 0) & (t > -reach[1]) & (d < reach[1]) & free; f = fade[j] * (1 - smooth01((np.abs(t) - np.where(t > 0, reach[0], reach[1]) * .55) / (np.where(t > 0, reach[0], reach[1]) * .45)))
    H[u] += ((hi[j] - H) * f)[u]; H[v] += ((lo[j] - H) * f)[v]; pega(W, w, H, "escalón"); S.moved[w] |= ((u | v) & (f > .02)).reshape(S.moved[w].shape)


def terraces(S):
    """Lindes con más de 1,6 m de desnivel entre solares: escalón y muro de piedra en lugar de cerca."""
    W, r = S.W, S.r; seen = set(); n = m_ = 0
    for u in S.units:
        P, E = u["P"], u["E"]
        if len(P) < 3 or u.get("mal") or u.get("abierto"): continue
        for k, e in enumerate(E):
            if e[0] not in ("vecino", "fondo", "libre") or e in seen and e[0] == "vecino": continue
            a, b = P[k], P[(k + 1) % len(P)]; L = np.linalg.norm(b - a)
            if L < 11: continue
            v = (b - a) / L; nn = np.array([-v[1], v[0]]); q = a + v * np.arange(1.4, L - 1.4, 1.)[:, None]; A, B = bil(W.H, q + nn * 4.5), bil(W.H, q - nn * 4.5); d = nd.gaussian_filter1d(A - B, 4.); g = 1 if d.mean() > 0 else -1; d = d * g
            if np.median(d) < 1.6 or np.median(d) > 3.9 or bil(S.edge, q).min() < 2.2 or getattr(W, "rail_d", None) is not None and bil(W.rail_d, q).min() < 17.: continue
            ok = d > .8; lab, c = nd.label(ok); i = np.nonzero(lab == 1 + np.argmax([(lab == s + 1).sum() for s in range(c)]))[0]
            if len(i) < 9: continue
            q = q[i]; hi, lo = nd.gaussian_filter1d((A if g > 0 else B)[i], 3.), nd.gaussian_filter1d((B if g > 0 else A)[i], 3.); step(S, q, np.tile(nn * g, (len(q), 1)), hi, lo); S.terr.append((q, nn * g, hi, True)); seen.add(e); n += 1; m_ += len(i)
            u.setdefault("muros", []).append((q, nn * g))
    return n, m_


def cuts(S):
    """Taludes junto a las calles del pueblo: el desmonte o el terraplén se sujeta con muro donde nadie tiene la entrada."""
    W, r = S.W, S.r; n = m_ = 0; andenes = [T.q[T.i[k]:T.i[k] + 81:20] for T in getattr(W, "aceras", ()) for k in np.nonzero(T.alta > .1)[0]]; andenes = cKDTree(np.vstack(andenes)) if andenes else None; hubs = np.array([N["p"] for N in W.nuclei]); rad = np.array([N["r"] for N in W.nuclei]) * 1.35
    for L in W.roads:
        if L.kind == "sendero" or len(L.p) < 8: continue
        inn = (np.linalg.norm(L.p[:, None] - hubs[None], axis=2) < rad).any(1)
        if inn.sum() < 5: continue
        p = resample(L.p, 1.); t = tangents(p); nn = np.c_[-t[:, 1], t[:, 0]]; inn = inn[np.clip(np.rint(np.linspace(0, len(L.p) - 1, len(p))).astype(int), 0, len(L.p) - 1)]; o = (S.half(L) + np.where(np.interp(np.linspace(0, len(L.p) - 1, len(p)), np.arange(len(L.p)), nd.binary_dilation(getattr(L, "acera", np.zeros(len(L.p), bool)), iterations=2)) > 0, 3.95, 2.5))[:, None]; z = bil(W.H, p)
        for g in (-1, 1):
            q = p + nn * g * o; h = bil(W.H, q + nn * g * 3.6); pie = np.where(o[:, 0] > S.half(L) + 3, np.maximum(bil(W.H, q - nn * g * 1.6), z), z); d = nd.gaussian_filter1d(h - pie, 4.)          # el pie del muro es la acera, si la hay
            for s_ in (1, -1):                                 # ladera por encima o por debajo de la calle
                ok = inn & (True if andenes is None else andenes.query(q)[0] > 5.5) & (d * s_ > 1.45) & (d * s_ < (8. if s_ > 0 else 4.2)) & ~near(S.occ, q).astype(bool) & ~near(S.occ, q + nn * g * 3).astype(bool) & (bil(S.edge, q) > 1.6) & (bil(S.edge, q + nn * g * 3) > 2) & (near(W.river_d, q) > 10) & (q > 20).all(1) & (q < W.cfg.size - 20).all(1); lab, c = nd.label(ok)
                for s in range(1, c + 1):
                    i = np.nonzero(lab == s)[0]
                    if len(i) < 13: continue
                    i = i[:88]; Q = np.c_[nd.gaussian_filter1d(q[i, 0], 3.), nd.gaussian_filter1d(q[i, 1], 3.)]; up = nn[i] * g * s_; zr = nd.gaussian_filter1d((pie if s_ > 0 else z)[i], 3.); hh = nd.gaussian_filter1d(h[i], 3.); hi, lo = (np.minimum(hh, zr + 3.2), zr + .05) if s_ > 0 else (zr + .05, hh); step(S, Q, up, hi, lo, (7., 2.2) if s_ > 0 else (2.2, 7.)); S.terr.append((Q, up, hi, s_ > 0)); n += 1; m_ += len(i)
    return n, m_


def carve(S):
    """Primero se talla todo el terreno; después, con el relieve ya quieto, se levantan los muros."""
    S.terr = []; a = terraces(S); S.W.log["terrazas"] = a


def tocones(W, corto=7.5):
    """Una sola pieza de muro clavada en un talud no contiene nada: se retira el trozo que no llega a dos piezas seguidas ni se apoya en una casa."""
    Q = W.items.get("Contención", [])
    if not Q: return 0
    F = np.array([foot(*q[:5])[:6] for q in Q]); L = np.maximum(F[:, 4], F[:, 5]); P = np.arange(len(Q))
    def raiz(i):
        while P[i] != i: P[i] = P[P[i]]; i = P[i]
        return i
    for a, b in cKDTree(F[:, :2]).query_pairs(12.):
        if np.hypot(*(F[a, :2] - F[b, :2])) < L[a] + L[b] + .7: P[raiz(a)] = raiz(b)
    g = np.array([raiz(i) for i in range(len(Q))]); s = np.bincount(g, 2 * L, len(Q)); B = np.array([b["f"][:6] for b in W.buildings], float).reshape(-1, 6); casa = np.array([np.maximum(np.abs((p[0] - B[:, 0]) * B[:, 2] + (p[1] - B[:, 1]) * B[:, 3]) - B[:, 4], np.abs((p[1] - B[:, 1]) * B[:, 2] - (p[0] - B[:, 0]) * B[:, 3]) - B[:, 5]).min(initial=99.) for p in F[:, :2]])
    no = {i for i in range(len(Q)) if s[g[i]] < corto and casa[g == g[i]].min() > 2.5}; W.items["Contención"] = [q for i, q in enumerate(Q) if i not in no]; return len(no)


def asoma(W, Q):
    """Lo que se ve de cada muro por su cara más despejada, de media a lo largo del paño. La hierba alta mide medio metro: lo que asoma menos no se lee como un muro."""
    B = np.array([box(q[0]) for q in Q]); R = np.array([q[1:8] for q in Q], float); a = np.radians(R[:, 2]); u = np.c_[np.cos(a), -np.sin(a)]; v = np.c_[-u[:, 1], u[:, 0]]; m = np.tan(np.radians(-R[:, 6])); y = bil(W.H, R[:, :2]) + R[:, 4] + B[:, 4] * R[:, 3]
    return np.max([np.mean([y + m * x - bil(W.H, R[:, :2] + u * x[:, None] + v * (z * 1.)[:, None]) for f in np.linspace(.08, .92, 5) for x in (B[:, 0] + (B[:, 3] - B[:, 0]) * f,)], 0) for z in (B[:, 2] - .5, B[:, 5] + .5)], 0)


def enterrados(W, minimo=.5, grueso=.8):
    """Paños de contención que casi no asoman: (índice en la capa, lo que se ve)."""
    I = [i for i, q in enumerate(W.items.get("Contención", [])) if q[8] != "sobre" and "Wall" in q[0]]
    if not I: return []
    v = asoma(W, [W.items["Contención"][i] for i in I]); return [(I[k], float(v[k])) for k in range(len(I)) if v[k] < (grueso if "Retaining" in W.items["Contención"][I[k]][0] else minimo)]


def corona(lo, hi, paso, vista=1.2):
    """Cota de la albardilla: por encima de lo que sostiene, nunca a menos de `vista` del suelo de delante y tendida, sin copiar los baches del terreno."""
    y = np.maximum(hi, lo + vista); k = max(int(round(4. / paso)), 1); return nd.gaussian_filter1d(nd.maximum_filter1d(y, 2 * k + 1, mode="nearest"), k, mode="nearest")


def walls(S):
    b = cuts(S); W = S.W; W.log["muros_de_calle"] = b
    finos = 0
    for q, up, hi, tras in S.terr:
        if near(W.river_d, q).min() < 6.5: continue             # en la orilla no hace falta: la sostiene la ribera
        x = np.linspace(0, 1, len(q)); L = (len(q) - 1) * np.linalg.norm(q[1] - q[0]); U = up if up.ndim == 2 else np.tile(up, (len(q), 1)); f = lambda m: -U[np.argmin(((q - m) ** 2).sum(1))]
        hi = np.minimum(hi, nd.gaussian_filter1d(np.max([bil(W.H, q + U * m) for m in (1.5, 3.)], 0), 1.5) + .1)          # el suelo pudo cambiar desde que se talló el escalón
        lo = np.min([bil(W.H, q - U * m) for m in (.6, 1.4, 2.4)], 0); salto = float(np.percentile(hi - lo, 92)); paso = L / max(len(q) - 1, 1); vuela = float(azar(W.cfg, "pretil", *q.mean(0)).uniform(0., .4)); alza = corona(lo, np.minimum(hi, lo + 1.3), paso) + vuela; llano = np.abs(np.gradient(alza, paso)) < .2; lab, nl = nd.label(llano); mejor = lab == 1 + int(np.argmax(np.bincount(lab[lab > 0] - 1))) if nl else llano; tras = tras and mejor.sum() * paso > max(8., .55 * L); fino = pared(W, q.mean(0), float((alza - lo).max()) - .35) if tras and salto < 2.7 and L > 8 else None
        if fino and talud_y_tapia(S, q, U, hi, nd.gaussian_filter1d(lo, 2.)): finos += 1; i0 = int(np.argmax(mejor)) if tras else 0; follow(S, q[mejor], fino, "Contención", top=lambda s, e=i0 * paso: float(np.interp((s + e) / max(L, 1), x, alza)), up=f, road=.3, dry=.6, tiende=.14); continue
        hi = nd.gaussian_filter1d(hi, 3. / paso, mode="nearest")
        cuesta = np.abs(np.diff(hi)).sum() / max(L, 1); pz = CORTO if CORTO and cuesta > .06 else PIEDRA          # en cuesta, piezas cortas: escalones la mitad de altos
        done = follow(S, q, pz, "Contención", top=lambda s: float(np.interp(s / max(L, 1), x, hi)) + .35, up=f, road=.3, dry=.6, tiende=.1); e = (max(done) + 4.) if done else 0.
        if L - e > 4.2 and pz is PIEDRA: s = np.linspace(0, L, len(q)); m = s >= e + .02; follow(S, q[m], CORTO, "Contención", top=lambda s, e=e: float(np.interp((s + e) / max(L, 1), x, hi)) + .35, up=f, road=.3, dry=.6, tiende=.1) if m.sum() > 4 else None
    W.log["tapias_al_pie"] = [finos, len(S.terr)]; no = {i for i, _ in enterrados(W)}; W.items["Contención"] = [q for i, q in enumerate(W.items.get("Contención", [])) if i not in no]; W.log["tocones"] = [len(no), tocones(W)]; S.slope = nd.gaussian_filter(slope_deg(W.H), 3)


# ---------------------------------------------------------------- peñascos
def crags(W):
    """Elige cabezos y laderas convexas y los rompe en frentes de roca de 6 a 14 m que siguen la curva de nivel, en uno o dos escalones."""
    cfg = W.cfg; r = rng(cfg, "peñascos"); W.crags = []; k = 4; h = nd.gaussian_filter(W.H, 6)[::k, ::k]; c = CELL * k; gz, gx = np.gradient(h, c); s = np.degrees(np.arctan(np.hypot(gx, gz))); T = h - nd.gaussian_filter(h, 160 / c); n = h.shape; X, Z = np.meshgrid(np.arange(n[1]) * c, np.arange(n[0]) * c); edge = np.minimum.reduce([X, Z, cfg.size - X, cfg.size - Z]); km2 = float(W.land.mean()) * (cfg.size / 1000) ** 2
    w = smooth01((s - 13) / 9) * smooth01((T + 1) / 9) * (h > 12) * (edge > 110) * (W.river_d[::k, ::k] > 45) * np.exp(.7 * noise(n, c, 600, r, 2.4)); P = []; H = W.H; Hs = nd.gaussian_filter(H, 5); Gz, Gx = np.gradient(Hs, CELL)
    u = w.copy()          # lo que queda libre, con lo que ya le han quitado los peñascos puestos
    for _ in range(int(round(cfg.crags * km2))):
        if P: u *= smooth01((np.hypot(X - P[-1][0], Z - P[-1][1]) - 150) / 160)
        if u.max() <= .02: break
        j = r.choice(u.size, p=(u ** 1.5).ravel() / (u ** 1.5).sum()); p = np.array([X.ravel()[j], Z.ravel()[j]]) + r.uniform(-8, 8, 2); P.append(p); A = float(r.uniform(6, 14))
        for tier in range(1 + int(r.random() < .6) + int(r.random() < .25)):
            o = p.copy()
            for _ in range(int(tier * r.uniform(7, 11))): g = np.array([bil(Gx, o)[0], bil(Gz, o)[0]]); o = o + g / max(np.linalg.norm(g), 1e-3) * 3.          # el escalón siguiente, ladera arriba
            arms = []
            for sg in (1, -1):
                q = o.copy(); L = r.uniform(22, 75) * (1 - .22 * tier); arm = []
                for _ in range(int(L / 3)):
                    g = np.array([bil(Gx, q)[0], bil(Gz, q)[0]]); ng = np.linalg.norm(g)
                    if ng < .12 or (q < 60).any() or (q > cfg.size - 60).any(): break
                    q = q + sg * np.array([-g[1], g[0]]) / ng * 3.; arm.append(q.copy())
                arms.append(arm)
            line = np.array(arms[1][::-1] + [o] + arms[0])
            if len(line) < 9: continue
            line = np.c_[nd.gaussian_filter1d(line[:, 0], 1.6), nd.gaussian_filter1d(line[:, 1], 1.6)]; g = np.c_[bil(Gx, line), bil(Gz, line)]; up = g / np.maximum(np.linalg.norm(g, axis=1), 1e-3)[:, None]; up = np.c_[nd.gaussian_filter1d(up[:, 0], 2), nd.gaussian_filter1d(up[:, 1], 2)]; up /= np.linalg.norm(up, axis=1)[:, None]
            amp = A * (1 - .25 * tier) * smooth01(np.minimum(np.arange(len(line)), np.arange(len(line))[::-1]) / max(4.5, .42 * len(line))) * (1 + .5 * nd.gaussian_filter1d(r.normal(size=len(line)), 4.))
            if any(len(q[0]) and cKDTree(q[0]).query(line)[0].min() < 13 for q in W.crags[-3:]): continue
            a = np.maximum(((line.min(0) - 62) / CELL).astype(int), 0); b = np.minimum(((line.max(0) + 62) / CELL).astype(int), W.n); v = (slice(a[1], b[1]), slice(a[0], b[0])); zz, xx = np.mgrid[v]; Q = np.c_[xx.ravel(), zz.ravel()] * CELL; dn = resample(line, 1.5); i_ = np.linspace(0, len(line) - 1, len(dn)); up_ = np.c_[np.interp(i_, np.arange(len(line)), up[:, 0]), np.interp(i_, np.arange(len(line)), up[:, 1])]; am = np.interp(i_, np.arange(len(line)), amp); D = cdist(Q, dn); d = D.min(1); w_ = np.exp((d[:, None] - D) / 3.); w_ /= w_.sum(1)[:, None]
            # los costados se recogen hacia atrás, con un contorno desigual: el peñasco es una lengua redondeada, no un cajón
            # Cada punto promedia los tramos de frente que tiene cerca: en un espolón, las dos caras se funden en lomo y no en una arista.
            e = np.arange(len(dn)); t = (w_ * ((Q[:, None] - dn[None]) * up_[None]).sum(2)).sum(1) * (1 + .22 * (w_ @ np.sin(e / len(e) * r.uniform(7, 13) + r.uniform(0, 6.3)))); bump = (w_ @ am) * np.where(t > 0, smooth01((t + .2) / 3.6) * (1 - smooth01((t - 12) / 46)), 0) * (1 - smooth01((d - np.abs(t) - 4) / 14)) * smooth01((w_ @ np.minimum(e, e[::-1]) - 2.) * 1.5 / (5. + 1.1 * np.maximum(t, 0))) * smooth01((W.river_d[v].ravel() - 14) / 20); H[v] += bump.reshape(H[v].shape).astype(H.dtype); W.crags.append((line, up, amp))
    W.land = H > 0; W.log["peñascos"] = len(P), len(W.crags)


def outcrops(W):
    """Viste los frentes: lienzos de granito mirando ladera abajo, bloques al pie y pinos y enebros en lo alto."""
    S = W.site; r = rng(W.cfg, "frentes"); cl = ROCAS["lienzo"]; rk = [n for n in ("GraniteRock_01", "GraniteRock_02", "GraniteRock_03") if has(n)]; bl = ["Granite_Boulder_01", "Granite_Boulder_02", "Granite_ForestCluster_01", "Granite_ForestCluster_02", "GraniteStone_01", "GraniteStone_03"]; n = 0
    free = lambda p, m: near(S.edge, p)[0] > m and near(W.keep_d, p)[0] > m and near(W.river_d, p)[0] > 12
    def add(nm, p, y, s, dy, **kw):
        f = foot(nm, *p, y, s)
        if (p < 14).any() or (p > W.cfg.size - 14).any() or bil(S.edge, borde(f)).min() < 2.5 or len(S.sol.hits(f, (1, 2, 3, 4, 5, 7))): return False
        S.sol.add(f, ROCA); W.add("Rocas", nm, *p, y, s, dy=dy, **kw); return True
    def laja(nm, p, u_, y, s, ro):
        """La roca grande, tumbada contra el monte. Se prueba a entrarla en la ladera y se queda donde más cara enseña sin zanja detrás."""
        C = [(k, ladera.apoya(W, nm, *(p + u_ * k), y, s, ro)) for k in (-1.5, 0., 1.5, 3., 4.5)]; C = [(k, a) for k, a in C if a]
        for k, (dy, pi) in sorted(C, key=lambda t: t[1][1] + 3. * abs(t[0])):
            q = p + u_ * k; f = ladera.pie(nm, *q, y, s, pi, ro)
            if (quad(f) < 6).any() or (quad(f) > W.cfg.size - 6).any() or bil(S.edge, borde(f)).min() < 2.5 or len(S.sol.hits(f, (1, 2, 3, 4, 5, 7))): continue
            S.sol.add(f, ROCA); W.add("Rocas", nm, *q, y, s, dy=dy, pitch=pi, roll=ro, tag="ladera"); return True
        return False
    for line, up, amp in W.crags:
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]; s = r.uniform(1, 5)
        while s < d[-1] - 1:
            i = int(np.argmin(np.abs(d - s))); A = float(amp[i]); p = line[i] + up[i] * r.uniform(.2, 1.4) + r.normal(0, .5, 2)
            if A < 2.2: s += 4; continue
            if free(p, 7):
                y = bear(-up[i]) + r.normal(0, 11)
                if A > 5: nm = str(r.choice(cl, p=[.36, .34, .3][: len(cl)])); sc = float(np.clip((A + 5) / 17 * r.uniform(.85, 1.15), .42, 1.05)); n += laja(nm, p, up[i], y, sc, r.normal(0, 6)); s += 13.5 * sc * r.uniform(.8, 1.15)
                else: nm = str(r.choice(rk)); sc = float(np.clip(A / 5.5 * r.uniform(.8, 1.2), .4, 1.)); n += laja(nm, p, up[i], bear(-up[i]) + r.normal(0, 24), sc, r.normal(0, 7)); s += 11 * sc * r.uniform(.8, 1.2)
            else: s += 5
        for i in range(len(line)):                             # derrubios al pie y vegetación en la cornisa
            for _ in range(r.poisson(.9)):
                p = line[i] - up[i] * (3.5 + abs(r.normal(0, 7))) + r.normal(0, 1.4, 2); sc = float(np.clip(r.lognormal(-.25, .4), .3, 1.4))
                if free(p, 4): add(str(r.choice(bl)), p, r.uniform(0, 360), sc, -.1 * sc, pitch=r.normal(0, 8), roll=r.normal(0, 8))
            if amp[i] > 3:
                for _ in range(r.poisson(.55)):
                    p = line[i] + up[i] * (5.5 + abs(r.normal(0, 7))) + r.normal(0, 1.5, 2); nm = str(r.choice(ROCAS["copete"]))
                    if free(p, 6) and has(nm): S.spot("Arbustos" if nm[:2] == "b_" or nm.startswith("Fern") else "Árboles", nm, *p, r.uniform(0, 360), r.uniform(.6, 1.05), slope=50, road=3.)
    W.log["frentes_de_roca"] = n


def cuesta(H):
    """La mayor pendiente de cada nodo hacia sus vecinos, en tanto por uno."""
    a = np.zeros(H.shape, np.float32)
    for e in (0, 1): d = np.abs(np.diff(H, axis=e)) / CELL; i, j = [slice(None)] * 2, [slice(None)] * 2; i[e], j[e] = slice(None, -1), slice(1, None); a[tuple(i)] = np.maximum(a[tuple(i)], d); a[tuple(j)] = np.maximum(a[tuple(j)], d)
    return a


def escalones(H, alto=1.4):
    """Nodos en que el suelo salta de golpe entre dos trozos tendidos: el borde sin talud de una obra."""
    m = np.zeros(H.shape, bool)
    for e in (0, 1):
        d = np.abs(np.diff(H, axis=e)); d = np.moveaxis(d, e, 0); k = np.zeros(d.shape, bool); k[1:-1] = (d[1:-1] > alto) & (d[:-2] < .4 * d[1:-1]) & (d[2:] < .4 * d[1:-1]); k = np.moveaxis(k, 0, e); i = [slice(None)] * 2; i[e] = slice(None, -1); m[tuple(i)] |= k
    return m


def murados(P):
    """Los contornos de una instalación cuyo suelo sostiene una obra: el recinto y, si los tiene, sus niveles amurallados."""
    F = P.get("F") or {}; return ([F["mundo"]] if F.get("mundo") is not None else []) + [v["P"] for v in F.get("murallas") or ()]


def remata_taludes(W, vueltas=5, pendiente=1.15):
    """La pared de tierra que dejó una obra se tiende como lo haría una excavadora: arriba se recoge, abajo se rellena, hasta una cuesta que se sostiene. Ni calzadas, ni casas, ni muros, ni riberas se mueven. Devuelve las paredes tratadas."""
    from .network import SPEC
    from .solid import quad
    n = 0
    for v in range(vueltas):
        G = []; B = cortados(W, donde=G)
        if not B: break
        for (_, junto, _, x, z, _), (gz, gx) in zip(B, G):
            pisada = junto.startswith("sendero"); c = np.array([x, z]); a = np.maximum(((c - 34.) / CELL).astype(int), 0); b = np.minimum(((c + 34.) / CELL).astype(int) + 1, W.n); w = (slice(a[1], b[1]), slice(a[0], b[0])); Z, X = np.mgrid[w]; P = np.c_[X.ravel() * CELL, Z.ravel() * CELL].astype(float); fijo = np.zeros(len(P), bool)
            for L in W.roads:
                p = L.p[np.abs(L.p - c).max(1) < 60.]
                if len(p) and not (pisada and L.kind == "sendero"): fijo |= cKDTree(np.vstack([p + (p[min(1, len(p) - 1)] - p[0]) * 0.] + [p[:-1] + (p[1:] - p[:-1]) * t for t in (.25, .5, .75)])).query(P)[0] < SPEC[L.kind][1] + .8
            K = np.zeros(X.shape, np.uint8)
            for q in W.buildings:
                if np.hypot(q["x"] - x, q["z"] - z) < 75.: cv2.fillPoly(K, [np.rint(quad(q["f"]) / CELL - a).astype(np.int32)], 1)
            fijo |= (nd.binary_dilation(K > 0, iterations=1)).ravel(); M = np.array([q[1:3] for l in ("Contención", "Muelle", "Ferrocarril", "Militar", "Industria", "Aceras") for q in W.items.get(l, [])], float).reshape(-1, 2); M = M[np.abs(M - c).max(1) < 45.]
            if len(M): fijo |= cKDTree(M).query(P)[0] < 4.2
            from .militar import mancha
            fijo = fijo.reshape(X.shape) | np.any([mancha(W, v["P"], 2.6)[w] for q in getattr(W, "pois", None) or [] for v in (q.get("F") or {}).get("murallas") or () if np.abs(np.asarray(v["P"], float) - c).max(1).min() < 140.] or [np.zeros(X.shape, bool)], 0) | (W.river_d[w] < 6.); mar = (W.H[w] < .8) & (v > 0); fijo |= (W.H[w] < .8) & ~mar; r = np.hypot(X * CELL - x, Z * CELL - z);          # junto al mar, si en tierra no cabe, el pie del terraplén entra en el agua como una escollera
            libre = smooth01((31. - r) / 9.) * ~fijo; H0 = W.H[w].astype(float); H = H0.copy(); s = pendiente - .12 * v if v < 3 else .62          # un escalón de poco más de metro y medio se deshace al final, ya sin tocar la ladera de alrededor
            if v >= 3: libre = libre * smooth01((10. - cKDTree(np.c_[gx, gz] * CELL).query(P)[0].reshape(X.shape)) / 5.)
            techo = np.full(X.shape, np.inf)                   # al pie de una muralla por fuera, la tierra no rebosa su coronación: la cuesta empieza más atrás
            for q in getattr(W, "pois", None) or []:
                for m_ in (q.get("F") or {}).get("murallas") or ():
                    if np.abs(np.asarray(m_["E"], float) - c).max(1).min() < 140.: techo = np.where(mancha(W, m_["E"], 2.4)[w], np.minimum(techo, m_["c"] + .1), techo)
            libra = (libre > .2) & np.isfinite(techo)
            for _ in range(500):
                T = np.zeros_like(H)
                for e in (0, 1):
                    d = np.diff(H, axis=e); x_ = np.clip(d, -s * CELL, s * CELL) - d; i, j = [slice(None)] * 2, [slice(None)] * 2; i[e], j[e] = slice(None, -1), slice(1, None); T[tuple(i)] -= x_ * .23; T[tuple(j)] += x_ * .23
                T = np.where(mar, np.maximum(T * libre, H0 - H), T * libre); H += T; H = np.where(libra, np.minimum(H, techo), H)
                if np.abs(T).max() < .004: break
            pega(W, w, H.astype(W.H.dtype), "talud tendido"); n += 1
            for L in W.roads if pisada else ():                # la senda no tiene firme que guardar: se amolda al talud en vez de cortarlo
                k = np.abs(L.p - c).max(1) < 40.
                if L.kind == "sendero" and k.any() and getattr(L, "h", None) is not None: L.h = np.where(k, bil(W.H, L.p), L.h)
    W.log["taludes_tendidos"] = n; return n


def sujeta(W):
    """La pared de tierra que no se puede tender, porque arriba y abajo hay calzada, acera o casa, se sujeta como en cualquier carretera: con un muro de
    contención que sigue el escalón, cara al lado bajo, y una baranda si arriba pasa alguien. Devuelve cuántos muros levanta."""
    S = getattr(W, "site", None); T = []
    if S is None or not CORTO or not cortados(W, donde=T): return 0
    n = 0
    for z, x in T:
        P = np.c_[x, z] * float(CELL); c = P.mean(0); e = np.linalg.svd(P - c)[2][0] if len(P) > 2 else np.array([1., 0.]); s0, s1 = ((P - c) @ e).min() - 14., ((P - c) @ e).max() + 14.; o = np.array([-e[1], e[0]])
        t = np.arange(s0, s1 + .5, 1.); k = np.arange(-9., 9.01, .5); base = np.interp(t, *(lambda a, b: (a[np.argsort(a)], b[np.argsort(a)]))((P - c) @ e, (P - c) @ o)); base = nd.gaussian_filter1d(base, 5.)
        X = c + e * t[:, None, None] + o * (base[:, None] + k)[:, :, None]; h = nd.gaussian_filter1d(bil(W.H, X.reshape(-1, 2)).reshape(len(t), -1), 1.2, axis=1); g = np.gradient(h, .5, axis=1); lado = np.sign(np.median([g[i, np.argmax(np.abs(g[i]))] for i in range(len(t)) if s0 + 12. <= t[i] <= s1 - 12.] or [1.])); g = np.where(np.abs(k) < 5., g * lado, 0.)
        w_ = np.clip(g - .5 * g.max(1, keepdims=True), 0, None) + 1e-9; q = c + e * t[:, None] + o * (base + nd.gaussian_filter1d((w_ * k).sum(1) / w_.sum(1), 1.5))[:, None]; up = np.tile(o * lado, (len(q), 1))
        hi = np.max([bil(W.H, q + up * m) for m in (2., 2.6)], 0); lo = np.min([bil(W.H, q - up * m) for m in (1.5, 2.5)], 0); M_ = [p[1:3] for p in W.items.get("Contención", []) if CONTIENE.search(p[0])]; ok = (hi - lo > 1.3) & (nd.maximum_filter1d(g.max(1), 5) > .8) & ((cKDTree(np.array(M_, float)).query(q)[0] > 3.6) if M_ else True); l, _ = nd.label(ok); m = np.nonzero((t >= s0 + 14.) & (t <= s1 - 14.) & ok)[0]
        if not len(m): continue
        i = np.nonzero(l == np.bincount(l[m]).argmax())[0]; q, up = q[i], up[i]; hi = nd.gaussian_filter1d(hi[i], 2.5, mode="nearest"); lo = lo[i]
        if len(q) < 4: continue
        n += _pano(S, q, up, hi, lo)
    W.log["muros_de_talud"] = n; return n


def _pano(S, q, up, hi, lo):
    """Un muro seguido por la línea q, coronado un palmo por encima de lo que sostiene; donde el escalón pasa de lo que da una pieza, otra hilada debajo.
    Se arrima al lado alto o al bajo lo que haga falta para no pisar calzada, acera ni casa."""
    W = S.W; b = box(CORTO[0]); L = b[3] - b[0] - .15; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; r = azar(W.cfg, "muro de talud", *q.mean(0)); S.chains = getattr(S, "chains", 0) + 1; tag = f"c{S.chains}"; n = max(int(np.ceil((s[-1] - .6) / L)), 1); a0 = (s[-1] - n * L) / 2
    v0, v1 = (q[1] - q[0]) / np.linalg.norm(q[1] - q[0]), (q[-1] - q[-2]) / np.linalg.norm(q[-1] - q[-2]); en = lambda x: q[0] + v0 * x if x < 0 else q[-1] + v1 * (x - s[-1]) if x > s[-1] else np.array([np.interp(x, s, q[:, 0]), np.interp(x, s, q[:, 1])])
    A_ = [p for p in W.items.get("Aceras", []) if abs(p[1] - q[:, 0].mean()) < 60. and abs(p[2] - q[:, 1].mean()) < 60.]; LO = np.array([foot(p[0], *p[1:5])[:6] for p in A_], float).reshape(-1, 6); LB = LO
    if A_: c_ = np.array([p[1:3] for p in A_], float); LB = LO[bil(W.H, c_) + np.array([p[5] for p in A_], float) < ((hi + lo) / 2)[cKDTree(q).query(c_)[1]]]          # las de abajo
    def prueba(d0, d1, LO=LO):
        out = []; d = lambda x: float(np.interp(x, [a0, a0 + n * L], [d0, d1]))
        for i in range(n):
            a, e = en(a0 + i * L), en(a0 + (i + 1) * L); v = (e - a) / max(np.linalg.norm(e - a), 1e-6); j = int(np.argmin(((q - (a + e) / 2) ** 2).sum(1))); x = np.linspace(a0 + i * L, a0 + (i + 1) * L, 7); a, e = a + up[j] * d(x[0]), e + up[j] * d(x[-1]); v = (e - a) / max(np.linalg.norm(e - a), 1e-6)
            if np.array([-v[1], v[0]]) @ -up[j] < 0: v, a = -v, e          # la cara vista mira al lado bajo
            p = a - v * (b[0] + .075); f = foot(CORTO[0], *p, float(np.degrees(np.arctan2(-v[1], v[0]))))
            if bil(S.edge, quad(f)).min() < .1 or len(S.sol.hits(f, (1,))) or len(LO) and pen(f, LO).max() > .02: continue          # ni en la calzada, ni en la acera, ni contra una casa
            out.append((p, v, np.interp(x[[0, -1]], s, hi), float(np.interp(x, s, lo).min()), float(np.sign(v @ (en(x[-1]) - en(x[0])))), i, d((x[0] + x[-1]) / 2)))
        return out
    D_ = (.3, .6, 0., .9, -.3, 1.2, -.6, 1.6, -.9); M = max((prueba(d, d) for d in D_), key=len)
    if len(M) < n: M = max([M] + [prueba(x, y) for x in D_ for y in D_ if x != y], key=len)          # entre dos aceras que se juntan, el muro va en cuña con ellas
    alto = .25
    if len(M) < n and len(LB) < len(LO):                       # y si ni así cabe, la acera de arriba se apoya en el muro, coronado a ras de su solera
        V = max((prueba(x, y, LB) for x in D_ for y in D_), key=len)
        if len(V) > len(M): M = V; alto = -.03
    for p, v, T, pie, g, i, _ in M:                            # el paño se tiende con la cuesta; en cuesta fuerte, a escalones
        nm = str(CORTO[int(r.integers(len(CORTO)))]); yaw = float(np.degrees(np.arctan2(-v[1], v[0]))); m = (T[1] - T[0]) / L * g; m = m if abs(m) <= .14 else 0.; top = float(T.mean() if m else T.max()) + alto - m * (b[0] + b[3]) / 2; W.add("Contención", nm, *p, yaw, 1., dy=float(top - b[4] - bil(W.H, p)[0]), roll=float(-np.degrees(np.arctan(m))), tag=tag); S.sol.add(foot(nm, *p, yaw), 2, S.chains)
        if top - b[4] + b[1] - abs(m) * 2 > pie - .1: u = np.array([-v[1], v[0]]); p2 = p + u * .25; W.add("Contención", nm, *p2, yaw, 1., dy=float(top - 2 * b[4] + .3 - bil(W.H, p2)[0]), roll=float(-np.degrees(np.arctan(m))), tag="sobre")
    from .aceras import BARRA
    if len(M) > 1 and BARRA and float(np.max(hi - lo)) > 1.8:  # por encima pasa gente: baranda sobre la coronación
        d = np.interp(s, *zip(*sorted((a0 + (i + .5) * L, d_) for *_, i, d_ in M)))[:, None]; k = [np.nonzero((s >= a0 + i * L - .01) & (s <= a0 + (i + 1) * L + .01))[0] for *_, i, _ in M]; k = np.unique(np.concatenate(k)); l = np.split(k, np.nonzero(np.diff(k) > 1)[0] + 1); cota = lambda x, e: float(np.interp(x + e, s, hi)) + alto - .02
        for k in l:
            if len(k) > 4 and np.abs(np.gradient(hi[k])).max() < .14 and bil(S.edge, q[k] + up[k] * (d[k] + 1.)).min() < 4.5: follow(S, q[k] + up[k] * (d[k] - .7), BARRA, "Contención", base=lambda x, e=float(s[k[0]]): cota(x, e), road=None, sigue=True)
    return int(len(M) > 0)


def cortados(W, tope=1.6, minimo=6, donde=None):
    """Paredes de tierra que ha hecho una obra donde la ladera era tendida, sin muro que las sujete ni frente de cantera: la malla las dibuja como dientes. Lista de (falta, obra más cercana, "", x, z, altura)."""
    if getattr(W, "crudo", None) is None: return []
    m = (cuesta(W.H) > tope) & (nd.maximum_filter(cuesta(W.crudo), 5) < .65) | escalones(W.H) & (nd.maximum_filter(cuesta(W.crudo), 3) < .5); m &= (W.river_d > 7) & (W.H > 1.) & (np.abs(W.H - W.crudo) > .3); m &= (W.river_d > 7) & (W.river_d > 7) & (W.H > 1.) & (np.abs(W.H - W.crudo) > .3)
    if not m.any(): return []
    pared = nd.maximum_filter(cuesta(W.crudo), 15); m &= ~((pared > 1.6) & (cuesta(W.H) <= 1.05 * pared))
    if not m.any(): return []
    P = np.array([q[1:3] for l in ("Contención", "Muelle", "Edificios", "Ferrocarril", "Militar", "Industria") for q in W.items.get(l, [])], float).reshape(-1, 2); M = np.ones(W.H.shape, bool); ij = np.rint(P / CELL).astype(int).clip(0, W.n - 1); M[ij[:, 1], ij[:, 0]] = False; m &= nd.distance_transform_edt(M) * CELL > 5. if len(P) else True
    if m.any() and getattr(W, "buildings", None):             # y el zócalo de una casa sujeta el escalón que queda justo bajo su fachada
        c = np.argwhere(m)[:, ::-1] * float(CELL); B = np.array([(b["x"], b["z"]) for b in W.buildings], float); t = cKDTree(B); cerca = {i for v in t.query_ball_point(c, 45.) for i in v}; F = np.zeros(m.shape, np.uint8)
        for i in cerca: cv2.fillPoly(F, [np.rint(quad(W.buildings[i]["f"]) / CELL * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
        m &= cv2.dilate(F, np.ones((3, 3), np.uint8)) == 0
    for s in getattr(W, "sites", None) or []:                 # el estribo sujeta la tierra del acceso al puente
        if not s.get("pieza") or not s.get("used", True): continue
        l = s["pieza"][1] * s["pieza"][3] / 2; z, x = np.nonzero(m)
        for g in (-1, 1): k = np.hypot(x * CELL - s["c"][0] - g * l * s["n"][0], z * CELL - s["c"][1] - g * l * s["n"][1]) < 9.; m[z[k], x[k]] = False
    for c, R, _ in getattr(W, "pits", []): z, x = np.nonzero(m); k = np.hypot(x * CELL - c[0], z * CELL - c[1]) < R + 16.; m[z[k], x[k]] = False
    if getattr(W, "castillo", None):                           # su muralla baja 7,5 m bajo el patio y es la que lo sujeta
        from .militar import mancha
        m &= ~mancha(W, W.castillo["Q"], 5.)
    l, n = nd.label(m, np.ones((3, 3), int)); a = np.bincount(l.ravel()); out = []
    for j in np.nonzero(a[1:] >= minimo)[0] + 1:
        z, x = np.nonzero(l == j); c = np.array([x.mean(), z.mean()]) * CELL; donde.append((z, x)) if donde is not None else None; o = min([(float(np.linalg.norm(L.p - c, axis=1).min()), L.kind) for L in W.roads] + [(float(np.linalg.norm(q["p"] - c)) - 30., q["kind"]) for q in getattr(W, "pois", None) or []], default=(0., ""))
        out.append(("talud cortado", f"{o[1]} a {o[0]:.0f} m", "", *c.round().tolist(), round(float(np.ptp(W.H[z, x])), 1)))
    return out


@njit(cache=True)
def _derrama(H, T, z, x, libre, n):
    """Reparte la tierra de lo que está más pino que T entre los nodos libres, como hace la lluvia: lo alto cede y lo bajo recibe, a pasos cortos."""
    c = 2.; g = 0
    for g in range(n):
        q = 0.
        for k in range(len(z)):
            i, j = z[k], x[k]; s = 0.; m = 0
            for a, b, l in ((-1, 0, 1.), (1, 0, 1.), (0, -1, 1.), (0, 1, 1.), (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)):
                u, v = i + a, j + b
                if u < 0 or v < 0 or u >= H.shape[0] or v >= H.shape[1]: continue
                d = H[u, v] - H[i, j]; t = T[i, j] * c * l
                if abs(d) > t: e = (d - t if d > 0 else d + t) * (.5 if libre[u, v] else 1.); s += e; m += 1
            if m: s = s / m * .8; H[i, j] += s; q = max(q, abs(s))
        if q < .01: break
    return g


def _borde_llano(S, ancho=5., casa=5.):
    """Los últimos metros de una explanada, si no hay ninguna casa cerca."""
    p = S.pad.astype(bool); C = np.ones(p.shape, np.uint8)
    for b in S.W.buildings: cv2.fillPoly(C, [np.rint(quad(b["f"]) / CELL).astype(np.int32)], 0)
    return p & (nd.distance_transform_edt(p) * CELL <= ancho) & (nd.distance_transform_edt(C) * CELL > casa)


def _borde_civil(W, ancho=7.):
    """Los metros que rodean la explanada de una instalación civil: es su propio talud, y de nadie más."""
    from .militar import mancha
    o = np.zeros(W.H.shape, bool)
    for P in W.pois:
        F = P.get("F") or {}
        if F.get("bando") == "civil" and F.get("mundo") is not None and not F.get("murallas"): o |= mancha(W, F["mundo"], ancho) & ~mancha(W, F["mundo"], 1.2)
    return o


def _al_zocalo(S, vueltas=3):
    """Entre una casa y la calle, o entre dos patios a distinta altura, queda a veces un corte sin muro ni sitio para un talud entero. La tierra se reparte contra los zócalos, que bajan varios metros; bajo las casas no se toca."""
    W = S.W; n = 0
    for v in range(vueltas):
        C = [c for c in cortados(W) if c[5] < 3.6]              # un terraplén de muchos metros es otra cosa: lo rechaza la auditoría
        if not C: break
        H = W.H.astype(np.float32).copy(); C5 = nd.maximum_filter(cuesta(getattr(W, "crudo", W.nat)), 5); T = np.where(C5 > 1.45, 1.3 * C5, .62 + .06 * v).astype(np.float32); libre = np.zeros(H.shape, bool)
        for _, _, _, x, z, _ in C:
            a = np.maximum((np.array([x, z]) / CELL - 20).astype(int), 1); w = (slice(a[1], min(a[1] + 41, W.n - 1)), slice(a[0], min(a[0] + 41, W.n - 1))); g = np.mgrid[w]; X, Z = g[1] * CELL, g[0] * CELL; M = (S.edge[w] > 1.) & (S.ajeno(w) > .95) & (getattr(W, "agua_d", W.river_d)[w] > 8) & (getattr(W, "rail_d", np.full(H.shape, 1e3))[w] > 5.); cerca = np.zeros(M.shape, bool)
            for b in W.buildings:
                f = b["f"]; dx, dz = X - f[0], Z - f[1]
                if abs(f[0] - x) + abs(f[1] - z) > 110.: continue
                d = np.maximum(np.abs(dx * f[2] + dz * f[3]) - f[4], np.abs(-dx * f[3] + dz * f[2]) - f[5]); M &= d > (.2 if (z0 := box(b["pf"])[1]) < -2. else .6 if z0 < -.9 else 1.2); cerca |= d < 14.
            if cerca.any(): libre[w] |= M
        for P in W.pois:
            from .militar import mancha                        # el recinto y cada uno de sus niveles: la ciudadela también es suelo sujeto por muralla
            for Q in murados(P): libre &= ~mancha(W, Q, 12.)
        ac = [T_.q[T_.i[0]:T_.i[-1] + T_.p + 1:20] for T_ in getattr(W, "aceras", None) or [] if len(T_.i)]
        if ac: ij = np.rint(np.vstack(ac) / CELL).astype(int).clip(0, W.n - 1); A = np.ones(H.shape, bool); A[ij[:, 1], ij[:, 0]] = False; libre &= nd.distance_transform_edt(A) * CELL > 1.5
        z, x = np.nonzero(libre)
        if not len(z): break
        H0 = H.copy(); _derrama(H, T, z, x, libre, 200); q = np.abs(H - H0) > .02; W.H[q] = H[q]; S.moved |= q; n += 1
    return n


def tiende_taludes(S, reach=15., zona=None, muro=6.):
    """Entre la explanada de una casa y su calle, o al borde de una trinchera, quedaba a veces un escalón de una sola casilla: en la malla son dientes, no un
    talud. Donde no hay muro que lo sujete la tierra se tiende hasta un talud que se sostiene, sin tocar calzadas, solares edificados, muelles ni vía."""
    W = S.W; V = getattr(W, "crudo", W.nat); C = cuesta(V); C5 = nd.maximum_filter(C, 5); T = np.where(C5 > 1.45, 1.3 * C5, np.clip(1.15 * C5, .55, 1.1)).astype(np.float32); H = W.H.astype(np.float32).copy()
    P = np.array([q[1:3] for l in ("Contención", "Muelle") for q in W.items.get(l, [])], float).reshape(-1, 2); M = np.ones(H.shape, bool); ij = np.rint(P / CELL).astype(int).clip(0, W.n - 1); M[ij[:, 1], ij[:, 0]] = False; dm = nd.distance_transform_edt(M) * CELL if len(P) else np.full(H.shape, 99.)
    libre = (S.edge > .9) & (_borde_civil(W) | (~S.pad | _borde_llano(S)) & (S.ajeno((slice(None), slice(None))) > .95)) & (getattr(W, "agua_d", W.river_d) > 8) & (W.H > 1.) & (dm > muro) & (getattr(W, "rail_d", np.full(H.shape, 1e3)) > 5.)
    for c, R, _ in getattr(W, "pits", []): z, x = np.mgrid[tuple(slice(max(int((v - R) / CELL) - 9, 0), int((v + R) / CELL) + 10) for v in c[::-1])]; k = np.hypot(x * CELL - c[0], z * CELL - c[1]) < R + 16.; z, x = z[k].clip(0, W.n - 1), x[k].clip(0, W.n - 1); libre[z, x] = False          # el tajo es una pared a propósito
    from .militar import mancha
    for P_ in W.pois:                                          # las instalaciones se proyectan a su cota y su muralla se pone después: aquí parecería un corte sin muro
        F_ = P_.get("F") or {}
        for Q_ in murados(P_): libre &= ~mancha(W, Q_, 30. if F_.get("murallas") else 1.2 if F_.get("bando") == "civil" else 12.)
    if getattr(W, "castillo", None): libre &= ~mancha(W, W.castillo["Q"], 8.)
    ac = [T_.q[T_.i[0]:T_.i[-1] + T_.p + 1:20] for T_ in getattr(W, "aceras", None) or []]          # la franja de la acera ya está a su cota: aquí no se echa tierra encima
    if ac: ij = np.rint(np.vstack(ac) / CELL).astype(int).clip(0, W.n - 1); M = np.ones(H.shape, bool); M[ij[:, 1], ij[:, 0]] = False; libre &= nd.distance_transform_edt(M) * CELL > 2.9
    if zona is not None: libre &= zona
    foco = (cuesta(H) > T + .08) & (np.abs(H - V) > .15); foco &= dm > muro - 1.; z, x = np.nonzero(nd.binary_dilation(foco, np.ones((3, 3), bool), iterations=int(reach / CELL)) & libre); W.log["taludes_tendidos"] = [int(foco.sum()), len(z)]
    if not len(z): return
    H0 = H.copy(); W.log["taludes_tendidos"].append(int(_derrama(H, T, z, x, libre, 160))); q = np.abs(H - H0) > .02; W.H[q] = H[q]; S.moved |= q; W.log["taludes_tendidos"].append(int(((cuesta(H) > T + .3) & foco).sum())); W.log["zócalos"] = _al_zocalo(S) if zona is None else W.log.get("zócalos", 0)
