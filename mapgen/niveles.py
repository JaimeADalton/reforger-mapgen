"""Obra en niveles: rellanos tallados en una ladera, muros de contención, escaleras de atajo y un vial que sube de uno a otro.

De las referencias (la ciudadela de Zimnitrita, el puerto de roca de Worthy, el penal de la bahía en Golden Gate; docs/INSTALACIONES.md):

· dos o tres rellanos grandes, no una escalinata: el mayor abajo o a media altura, el más pequeño en lo alto, con saltos de 5 a 13 m;
· el borde de cada rellano sigue la curva de nivel, así que el muro tiene la forma del monte y la obra mueve la tierra justa;
· los coches suben por un solo vial que rodea; a pie se ataja por escaleras pegadas al muro;
· lo que el muro no alcanza lo pone la roca: entre dos niveles hay muro abajo y peña arriba, o al revés.

El terreno del motor es una malla de 2 m y un muro es un corte a plomo: el salto entre dos nodos se esconde siempre bajo la coronación del muro, que mide 4,5 m."""
import cv2
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from skimage.measure import find_contours

from .core import CELL, bil, pega, resample, smooth01
from .obra import area_, bear, mio, rot, uno

MUROS = ("ConcreteRetainingWall_02_8m", "ConcreteRetainingWall_02_8m", "ConcreteRetainingWall_02_V1_8m"); FIN = "ConcreteRetainingWall_02_End"
CORONA, ALTO, HUELLO = 4.5, 4., 5.4          # ancho de la coronación; alto sobre su origen; lo más que sujeta un orden de muro
MEDIO = 2.3                                  # a esta distancia de la cara, por dentro, cambia la cota de los nodos
PASO_ = 1.                                   # paso del contorno muestreado


class Sitio:
    """Un trozo de mapa mientras se talla: terreno natural, terreno en obra y distancia al agua."""

    def __init__(s, W, lo, hi):
        s.W = W; s.lo = np.maximum(np.asarray(lo, int), 0); s.hi = np.minimum(np.asarray(hi, int), W.n); s.w = (slice(s.lo[1], s.hi[1]), slice(s.lo[0], s.hi[0])); Z, X = np.mgrid[s.w]; s.X, s.Z = X * float(CELL), Z * float(CELL); s.H0 = W.H[s.w].astype(float); s.N = s.H0.copy(); s.C = np.c_[s.X.ravel(), s.Z.ravel()]

    def at(s, p, H=None):
        q = np.asarray(p, float).reshape(-1, 2) / CELL - s.lo; return nd.map_coordinates(s.N if H is None else H, [q[:, 1], q[:, 0]], order=1, mode="nearest")

    def dentro(s, P):
        """Distancia con signo al contorno: negativa dentro."""
        M = np.zeros(s.N.shape, np.uint8); cv2.fillPoly(M, [np.rint((np.asarray(P) / CELL - s.lo) * 16).astype(np.int32)], 1, cv2.LINE_8, 4); q = resample(np.vstack([P, P[:1]]), PASO_); d, j = cKDTree(q).query(s.C); return np.where(M.ravel() > 0, -d, d).reshape(M.shape), j.reshape(M.shape), q

    def guarda(s, obra): pega(s.W, s.w, s.N, obra)


# ---------------------------------------------------------------- dónde cabe un rellano
def disco(m): k = max(int(round(m / CELL)), 1); y, x = np.mgrid[-k:k + 1, -k:k + 1]; return x * x + y * y <= k * k + .5


def mancha(H, libre, c, tol, ancho):
    """Lo que está a menos de tol metros de la cota c, sin lenguas más estrechas que «ancho»: una pieza, la mayor."""
    M = cv2.morphologyEx(((np.abs(H - c) < tol) & libre).astype(np.uint8), cv2.MORPH_OPEN, disco(ancho / 2).astype(np.uint8)); l, n = nd.label(M)
    if not n: return M > 0
    a = np.bincount(l.ravel()); a[0] = 0; return l == a.argmax()


def busca_rellano(H, libre, cotas, area, ancho=30., tope=6.2, gana=None):
    """La cota y la mancha donde un rellano de esa superficie mueve menos tierra. Devuelve (coste, cota, mancha) o None."""
    best = None
    for c in cotas:
        for tol in np.arange(1.6, tope + .01, .6):
            M = mancha(H, libre, c, tol, ancho); a = float(M.sum()) * CELL ** 2
            if a < area * .92: continue
            if a > area * 1.35:                                # sobra sitio: se queda con el corazón de la mancha, no con sus flecos
                d = nd.gaussian_filter(nd.distance_transform_edt(M) * CELL, 4.); y, x = np.nonzero(M); k = d[y, x] - .16 * np.hypot(x - np.average(x, weights=d[y, x] + .1), y - np.average(y, weights=d[y, x] + .1)) * CELL; t = np.partition(k, -int(area / CELL ** 2))[-int(area / CELL ** 2)]; K = np.zeros(M.shape, bool); K[y, x] = k >= t; K = cv2.morphologyEx(K.astype(np.uint8), cv2.MORPH_OPEN, disco(ancho / 3).astype(np.uint8)); l, n = nd.label(K)
                if not n: continue
                q = np.bincount(l.ravel()); q[0] = 0; M = l == q.argmax(); a = float(M.sum()) * CELL ** 2
                if a < area * .7: continue
            b = cv2.findContours(M.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]; per = max(cv2.arcLength(q, True) for q in b) * CELL; e = float(np.abs(H[M] - c).mean()) + .035 * per ** 2 / a + (0. if gana is None else gana(c, M))
            if best is None or e < best[0]: best = (e, float(c), M)
            break
    return best


def contorno(M, lo, lados=(5, 10), corto=13.):
    """De la mancha al polígono que se puede construir: pocos lados, ninguno corto, ninguna punta. Coordenadas del mapa, interior a la izquierda."""
    A = nd.gaussian_filter(nd.binary_fill_holes(M).astype(float), 2.2); C = find_contours(np.pad(A, 1), .5)
    if not C: return None
    q = max(C, key=len)[:, ::-1] - 1.; q = (q + lo) * CELL; q = q[:-1] if np.allclose(q[0], q[-1]) else q
    if (q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]).sum() < 0: q = q[::-1]
    for e in np.arange(3., 16., .75):
        P = cv2.approxPolyDP(q.astype(np.float32)[:, None], e, True)[:, 0].astype(float)
        for _ in range(12):                                    # las puntas se rebajan y los lados cortos se funden con el vecino
            if len(P) < 4: break
            d = np.roll(P, -1, 0) - P; L = np.linalg.norm(d, axis=1); u = d / L[:, None]; g = np.degrees(np.arctan2(np.roll(u, 1, 0)[:, 0] * u[:, 1] - np.roll(u, 1, 0)[:, 1] * u[:, 0], (np.roll(u, 1, 0) * u).sum(1)))
            i = int(np.argmin(L)); k = int(np.argmax(np.abs(g)))
            if L[i] < corto: P[i] = (P[i] + P[(i + 1) % len(P)]) / 2; P = np.delete(P, (i + 1) % len(P), 0); continue
            if abs(g[k]) > 112.: P = np.delete(P, k, 0); continue
            if abs(g).min() < 9. and len(P) > 4: P = np.delete(P, int(np.argmin(np.abs(g))), 0); continue
            break
        if lados[0] <= len(P) <= lados[1] and area_(P) > .72 * float(M.sum()) * CELL ** 2: return P
    return None


# ---------------------------------------------------------------- tallar
def nivel(P, y, **k): return {"P": np.asarray(P, float), "y": float(y), "abre": [], **k}


def talla(S, V):
    """Talla los rellanos V de abajo arriba. En cada metro de borde se decide qué lo sostiene: relleno (muro por fuera), desmonte (muro por dentro) o un simple talud."""
    for v in sorted(V, key=lambda v: v["y"]):
        P, y = v["P"], v["y"]; s, j, q = S.dentro(P); t = np.gradient(np.vstack([q[-2:-1], q, q[1:2]]), axis=0)[1:-1]; t /= np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]; n = np.c_[t[:, 1], -t[:, 0]]; D = y - np.mean([S.at(q + n * m) for m in (2.5, 4.5, 6.5)], 0); D = nd.gaussian_filter1d(D, 3., mode="wrap")
        alto = [u for u in V if u is not v and u["y"] > y + 1.]; ve = np.zeros(len(q), bool)          # si al otro lado manda un rellano más alto, el muro es suyo
        for u in alto: ve |= S.at(q + n * 6., S.dentro(u["P"])[0]) < 3.
        est = np.where(ve, 3, np.where(D > 1.05, 1, np.where(D < -1.05, 2, 0)))
        for c, w in v["abre"]: est[np.linalg.norm(q - np.asarray(c), axis=1) < w / 2 + 1.] = 0
        v.update(q=q, n=n, D=D, est=est); H = S.N; e, d = est[j], D[j]; o = np.maximum(s, 0.); T = np.where(s <= 0, y, H)
        # relleno: el pie, a la cota que tuviera el monte; si el salto pide más de un muro, repisa intermedia; y si pide más de dos, ladera de roca
        r1 = d <= HUELLO; pie1 = np.maximum(np.minimum(H, y - .25), y - HUELLO - 1.25 * o); pie2 = np.where(s < MEDIO, y - 4.6, np.maximum(np.minimum(H, y - 4.8), y - 4.6 - HUELLO - 1.25 * np.maximum(o - CORONA, 0)))
        rel = np.where(r1, pie1, pie2); T = np.where((e == 1) & (s > -MEDIO) & (s < 60.), rel, T)
        # desmonte: el rellano llega hasta media coronación y detrás el monte sigue, rebajado si hace falta
        c1 = np.where(s < MEDIO, y, np.minimum(H, y + 4.4 + 1.3 * np.maximum(o - CORONA, 0))); c2 = np.where(s < MEDIO, y, np.where(s < CORONA + MEDIO, np.minimum(H, y + 4.4), np.minimum(H, y + 8.8 + 1.3 * np.maximum(o - 2 * CORONA, 0))))
        T = np.where((e == 2) & (s > 0) & (s < 60.), np.where(-d <= 4.9, c1, c2), T)
        ab = .06 + .42 * o; T = np.where((e == 0) & (s > 0) & (s < 60.), np.clip(H, y - ab, y + ab), T); T = np.where((e == 3) & (s > 0) & (s < 9.), y, T)
        # más allá del muro la ladera se une al monte sin costuras: lo que se puede subir o bajar cambia poco a poco a lo largo del borde
        su = nd.gaussian_filter1d(np.where(est == 2, np.where(-D <= 4.9, 4.4, 8.8), 1.9), 5., mode="wrap")[j]; ba = nd.gaussian_filter1d(np.where(est == 1, np.where(D <= HUELLO, HUELLO, 10.), 1.9), 5., mode="wrap")[j]; ex = np.maximum(o - np.where((e == 2) & (-d > 4.9) | (e == 1) & (d > HUELLO), 2 * CORONA, CORONA), 0.); L_ = np.clip(H, y - ba - 1.15 * ex, y + su + 1.15 * ex); T = np.where((ex > 0) & (s < 70.) & (e != 3), T + (L_ - T) * smooth01(ex / 3.), T); S.N = T


def vial(S, Q, y, ancho=5.6, arriba=1.4, abajo=1.):
    """Calzada a media ladera: por un lado muerde el monte, por el otro se apoya en su terraplén."""
    q = resample(np.asarray(Q, float), 1.); h = np.interp(np.linspace(0, 1, len(q)), np.linspace(0, 1, len(y)), y); d, j = cKDTree(q).query(S.C, distance_upper_bound=46.); ok = np.isfinite(d); o = np.maximum(d[ok] - ancho / 2 - 1.1, 0.); T = S.N.ravel(); k = h[j[ok]]; c = T[ok] - k; g = .62 + (arriba - .62) * smooth01((c - 2.4) / 2.); T[ok] = np.clip(T[ok], k - abajo * o, k + np.minimum(arriba, g) * o); S.N          # un corte bajo hecho a pico son dientes en la malla: se tiende en dos casillas = T.reshape(S.N.shape); return q, h


# ---------------------------------------------------------------- levantar
def tramos(v):
    """Los muros de un rellano: (a, b, hacia dónde está lo alto, cota de coronación, alto que sujeta, ¿acaba por a?, ¿acaba por b?)."""
    P, y, q, est, D = v["P"], v["y"], v["q"], v["est"], v["D"]; k = len(P); ac = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; per = np.r_[0, np.cumsum(np.linalg.norm(np.roll(P, -1, 0) - P, axis=1))]; per *= ac[-1] / per[-1]; out = []
    u = np.array([uno(P[(i + 1) % k] - P[i]) for i in range(k)]); gi = np.array([np.arctan2(u[i - 1][0] * u[i][1] - u[i - 1][1] * u[i][0], u[i - 1] @ u[i]) for i in range(k)])          # giro en cada vértice: positivo si es saliente
    for i in range(k):
        L = per[i + 1] - per[i]; m = (ac >= per[i] + .2) & (ac <= per[i + 1] - .2); e, d, s = est[m], D[m], ac[m] - per[i]; lab = np.r_[0, np.cumsum(np.diff(e) != 0)] if len(e) else np.array([], int)
        for l in np.unique(lab):
            z = lab == l; t = int(e[z][0])
            if t not in (1, 2) or np.ptp(s[z]) < 2.5: continue
            a, b = float(s[z].min()), float(s[z].max()); a, b = 0. if a < 1.2 else a, L if b > L - 1.2 else b; fuera_ = np.array([u[i][1], -u[i][0]]); al = np.abs(d[z]); sube = -fuera_ if t == 1 else fuera_
            # en una esquina cuya coronación queda por fuera del ángulo los dos lienzos se alargan hasta cubrirla
            ea, eb = (CORONA * np.tan(min(max(g if t == 2 else -g, 0.), 1.75) / 2) + .3 for g in (gi[i], gi[(i + 1) % k])); a -= ea if a == 0. else 0.; b += eb if b == L else 0.; alto = float(np.percentile(al, 85))
            out.append({"a": P[i] + u[i] * a, "b": P[i] + u[i] * b, "v": u[i], "sube": sube, "top": y if t == 1 else y + float(np.clip(np.percentile(al, 70), 1.2, 4.4)), "alto": alto, "t": t, "fin": (z[0] == 0 and False or (l > 0), l < lab.max()), "lado": i})
    return out


def muro(O, M, a, b, sube, top, r, k=0, dy=0.):
    """Un lienzo de contención de a a b, con la cara en esa línea y el cuerpo hacia lo alto. Las piezas se tocan; la última monta sobre su vecina."""
    a, b = np.asarray(a, float), np.asarray(b, float); L = float(np.linalg.norm(b - a)); v = uno(b - a); nm = [n for n in MUROS if mio(n)]
    if not nm or L < 1.5: return
    n = max(1, int(np.ceil((L - .4) / 7.96))); s = np.linspace(4., L - 4., n) if L > 8.4 else np.array([L / 2])
    for i, x in enumerate(s): p, g = M.loc(a + v * x + sube * CORONA / 2 + sube * .05), bear(sube) - M.a; O.pon(str(r.choice(nm)), *p, g + (180. if r.random() < .5 else 0.), modo="cota", dy=top - ALTO + dy - .012 * ((i + k) % 3), cubre=True, tag="muelle")


def baranda(O, M, a, b, sube, top, huecos=(), hasta=None):
    """Baranda de tubo por el canto de la coronación, con hueco donde baja una escalera o pasa el vial."""
    a, b = np.asarray(a, float), np.asarray(b, float); v = uno(b - a); L = float(np.linalg.norm(b - a)); C = [(-.1, 0.)] + sorted((float((np.asarray(c) - a) @ v) - w / 2, float((np.asarray(c) - a) @ v) + w / 2) for c, w in huecos if abs((np.asarray(c) - a) @ sube) < 7.) + [(L, L + .1)]; x = 0.
    for (_, i), (j, _) in zip(C, C[1:]):
        i, j = max(i, x), min(j, L); x = max(x, i)
        while j - x > 1.4:
            l, nom = next(((l, nom) for l, nom in ((5.98, "PipeRailing_02_6m"), (2.98, "PipeRailing_02_3m"), (1.49, "PipeRailing_02_1m")) if j - x >= l), (0., ""))
            if not nom or not mio(nom): break
            O.pon(nom, *M.loc(a + v * x + sube * .32), bear(np.array([-v[1], v[0]])) - M.a, modo="cota", dy=top + .5 - .5, cubre=True, tag="baranda"); x += l


def escalera(O, M, p, fuera_, top, base, r, ancha=None):
    """Escalera pegada al muro (o de frente, si hay sitio) desde la coronación hasta el pie. Devuelve dónde se sube y dónde se pisa abajo."""
    v = np.array([-fuera_[1], fuera_[0]]); g = bear(fuera_) - M.a; de_lado = "ConcreteStairs_04_SideWays"; frente = "ConcreteStairs_02_Wide" if ancha else "ConcreteStairs_02_Narrow"
    if not ancha and mio(de_lado): O.pon(de_lado, *M.loc(np.asarray(p) + fuera_ * .02), g, modo="cota", dy=top + .02, cubre=True, tag="escalera"); return p, np.asarray(p) + rot(bear(fuera_))[:, 0] * -10.8 + fuera_ * 1.4
    if mio(frente): O.pon(frente, *M.loc(np.asarray(p) - fuera_ * .1), g, modo="cota", dy=top + .02, cubre=True, tag="escalera"); return p, np.asarray(p) + fuera_ * 6.6
    return None


def levanta(O, M, V, r, barandas=True):
    """Muros, repisas y barandas de todos los rellanos. Los huecos de baranda los dan las escaleras (v["escaleras"]) y los pasos (v["abre"])."""
    for v in V:
        T = tramos(v); hu = [(c, 3.4) for c in v.get("escaleras", ())] + [(c, w) for c, w in v["abre"]]
        for k, t in enumerate(T):
            a, b, sb = t["a"], t["b"], t["sube"]; muro(O, M, a, b, sb, t["top"], r, k)
            if t["t"] == 1 and t["alto"] > HUELLO: muro(O, M, a - t["v"] * 1.5 - sb * CORONA, b + t["v"] * 1.5 - sb * CORONA, sb, t["top"] - 4.6, r, k)
            if t["t"] == 2 and t["alto"] > 4.9: muro(O, M, a - t["v"] * 1.5 + sb * CORONA, b + t["v"] * 1.5 + sb * CORONA, sb, t["top"] + 4.4, r, k)
            if barandas and t["alto"] > 1.3 and t["t"] == 1: baranda(O, M, a, b, sb, t["top"], hu)
        v["muros"] = T


class Marco:
    """Los ejes propios de una instalación (puerta en el origen) dentro del mapa."""

    def __init__(s, a, g): s.a, s.g, s.R = float(a), np.asarray(g, float), rot(a)

    def loc(s, p): return (np.asarray(p, float) - s.g) @ s.R

    def mun(s, p): return s.g + np.asarray(p, float) @ s.R.T


def une(O, Q, a, c):
    """Cose en la obra O otra obra Q ya compuesta, girada a y con su origen en c: un rellano tiene su propio recinto."""
    from .solid import foot, kind
    R = rot(a); c = np.asarray(c, float); n0 = O.n
    for n, x, z, y, sc, o in Q.Q:
        p = c + R @ np.array([x, z]); i = O.pon(n, *p, y + a, sc, f=foot(n, *p, y + a, sc), **{**o, "cubre": True})
        if i is not None and not o["cubre"]: O.K[i] = kind(n); O.Q[-1][5]["cubre"] = False
    O.manchas += [([c + R @ np.asarray(v, float) for v in q], m) for q, m in Q.manchas]; O.rodadas += [(c + R @ np.asarray(p, float), c + R @ np.asarray(q, float), w) for p, q, w in Q.rodadas]
    if hasattr(Q, "matas"): O.matas = getattr(O, "matas", []) + [(c + R @ np.asarray(p, float), c + R @ np.asarray(q, float), R @ np.asarray(m, float), t, f) for p, q, m, t, f in Q.matas]
    if len(Q.R): O.R = np.vstack([O.R, np.c_[c + Q.R[:, :2] @ R.T, Q.R[:, 2:4] @ R.T, Q.R[:, 4:]]]); O.Ri += [n0 + j for j in Q.Ri]


# ---------------------------------------------------------------- la muralla: un muro de carga cerrado que rodea el nivel entero
# El rellano va dentro y el terreno de fuera llega a la cota que quiera: el salto queda siempre metido en el cuerpo del muro (4,5 m de coronación, 5,6 de base).
# Las piezas se tocan en toda la vuelta, las esquinas se cierran, y donde un orden no llega al suelo hay otro debajo. Lo comprueba huecos().
ANCHO, REALCE = 4.75, 2.3                    # de la línea del recinto a la cara de fuera; alto de la coronación sobre el patio: lo que baja el cimiento de una casamata
ORDEN, ORDENES, CANTO = 6.15, 3, 6.45        # lo que baja cada orden de muro, cuántos como mucho, y el alto de una pieza
PRETIL, SALE = 1.12, 1.3                     # alto del pretil sobre la coronación; lo que un bastión avanza sobre la cara
P_FONDO = np.array([[2.97, .16], [1.35, 2.96]])          # las dos esquinas de media planta del búnker: el frente va achaflanado a 60°


def lados(P, O_):
    """El contorno llevado hacia fuera, cada lado lo suyo."""
    n = len(P); V = [uno(P[(i + 1) % n] - P[i]) for i in range(n)]; N = [np.array([v[1], -v[0]]) for v in V]; Q = []; O_ = [O_] * n if np.isscalar(O_) else O_
    for i in range(n): A = np.array([N[i - 1], N[i]]); Q.append(P[i] + (np.linalg.solve(A, [O_[i - 1], O_[i]]) if abs(np.linalg.det(A)) > .3 else (N[i - 1] + N[i]) / 2 * max(O_[i - 1], O_[i], key=abs)))
    return np.array(Q)


def giros(E): n = len(E); U = [uno(E[(i + 1) % n] - E[i]) for i in range(n)]; return U, [float(np.arctan2(U[i - 1][0] * U[i][1] - U[i - 1][1] * U[i][0], U[i - 1] @ U[i])) for i in range(n)]


def muralla(P, y, nombre="", alto=REALCE):
    """P es la línea del recinto (la cara de dentro del muro), en el mapa y con el interior a la izquierda."""
    P = np.asarray(P, float); return {"P": P, "E": lados(P, ANCHO), "y": float(y), "c": float(y) + alto, "abre": [], "sube": [], "saltos": [], "casamatas": [], "bastiones": [], "bloques": [], "nombre": nombre}


def cimienta(S, V):
    """El terreno de todas las murallas a la vez. Un nodo está alto si comparte triángulo con el patio; así ni el patio pierde suelo junto al muro ni la tierra asoma por la cara de fuera."""
    F, Y = np.zeros(S.N.shape, bool), S.N.copy(); ocho = np.ones((3, 3), bool); V = sorted(V, key=lambda v: v["y"]); D = []; U = []
    for v in V:
        s, j, q = S.dentro(v["E"]); u = S.C - q[j.ravel()]; U.append((u / np.maximum(np.linalg.norm(u, axis=1), 1e-6)[:, None] * np.where(s.ravel() < 0, -1., 1.)[:, None]).reshape(*s.shape, 2)); alto = nd.binary_dilation(s <= -ANCHO + .08, ocho); D.append(s); q = resample(np.vstack([z := lados(v["P"], -.15), z[:1]]), .4); i = np.floor(q / CELL - S.lo).astype(int)
        for a in (0, 1):                                       # las puntas afiladas del patio caen a veces entre nodos: se sube la celda entera que pisan
            for b in (0, 1): alto[np.clip(i[:, 1] + a, 0, alto.shape[0] - 1), np.clip(i[:, 0] + b, 0, alto.shape[1] - 1)] = True
        for c, n, w in v["abre"]:                              # el portón atraviesa el muro a la cota del patio y sale a su rellano
            d = np.stack([S.X - c[0], S.Z - c[1]], -1); t, u = d @ n, np.abs(d @ np.array([-n[1], n[0]])); alto |= nd.binary_dilation((t > -1.) & (t < ANCHO + 2.) & (u < w / 2 + .1), ocho)
        F |= alto; Y = np.where(alto, v["y"], Y)
    N = np.where(F, Y, S.N)
    for v, s in zip(V, D):
        o = np.maximum(s, 0.); baja, sube = v["c"] - ORDENES * ORDEN + .2 - 1.05 * np.maximum(o - 1.8, 0), v["c"] - .45 + 1.25 * np.maximum(o - 2., 0); N = np.where(F | (s > 50.), N, np.clip(N, baja, sube))
    for i, l in enumerate(V):                                  # entre dos murallas que casi se tocan no queda zanja: se rellena hasta la coronación de la de abajo
        for h, sh, uh in zip(V[i + 1:], D[i + 1:], U[i + 1:]):
            g = np.maximum(D[i], 0) + np.maximum(sh, 0); cerca = ~F & (D[i] > -4.6) & (sh > -4.6) & (g < 26.); entre = cerca & ((U[i] * uh).sum(-1) < -.35)          # solo donde una mira a la otra: pasada la boca ya no hay quien sujete la tierra
            boca = np.where(cerca & ~entre, S.N, np.inf); d, (kz, kx) = nd.distance_transform_edt(~np.isfinite(boca), return_indices=True) if np.isfinite(boca).any() else (np.full(N.shape, 99.), (0, 0)); talud = np.where(np.isfinite(boca).any(), S.N[kz, kx] + .85 * CELL * d, np.inf)          # y desde la boca sube como un terraplén, no a plomo
            N = np.where(entre, np.maximum(N, np.minimum(l["c"] - .45 - 1.1 * np.maximum(g - 8., 0), talud)), N)
    T = np.full(N.shape, np.inf)                               # y ninguna muralla queda enterrada por lo que se rellenó para otra
    for v, s in zip(V, D): T = np.minimum(T, np.where(s > 50., np.inf, v["c"] - .45 + 1.25 * np.maximum(np.maximum(s, 0.) - 2., 0)))
    S.N = np.where(F, N, np.minimum(N, T)); S.fijo = (F, Y, T)
    pie = np.max([v["c"] - ORDENES * ORDEN + .2 - 1.05 * np.maximum(np.maximum(s, 0.) - 1.8, 0) for v, s in zip(V, D)], 0); junta = np.partition(np.stack(D), 1, 0)[1] < 14. if len(D) > 1 else np.zeros(N.shape, bool); entre = np.any([(U[i] * U[j]).sum(-1) < -.35 for i in range(len(V)) for j in range(i)] or [np.zeros(N.shape, bool)], 0)
    S.derrame = float((junta & ~F & ~entre & (np.min(D, 0) > 1.2) & (S.N - S.H0 > 1.5) & (S.N > pie + 1.)).sum()) * CELL ** 2          # tierra amontonada junto a dos murallas sin que ninguna la sujete


def respeta(S): S.N = np.where(S.fijo[0], S.fijo[1], np.minimum(S.N, S.fijo[2]))          # después de abrir un camino: ni se come un patio ni entierra una muralla


def paños(v, E=None, grueso=ANCHO):
    """Los lienzos de la muralla: principio, fin, dirección y hacia fuera, con los portones descontados y las esquinas cerradas.
    En una esquina saliente el lienzo que llega pasa de largo lo justo para tapar el canto del siguiente, que en el pie sobresale por el talud: un solo resalte de arriba abajo, sin ranura."""
    E = v["E"] if E is None else E; n = len(E); U, g = giros(E); out = []
    for i in range(n):
        u = U[i]; f = np.array([u[1], -u[0]]); L = float(np.linalg.norm(E[(i + 1) % n] - E[i])); ea, eb = ((min(.62 * np.sin(min(k, 1.57)) + .06, grueso) if fin else 0.) if k >= 0 else grueso * np.tan(min(-k, 1.8) / 2) + .3 for k, fin in ((g[i], False), (g[(i + 1) % n], True))); x = -ea; H = []
        for c, m, w in v["abre"]:
            d = np.asarray(c) - v["E"][i]
            if m @ f > .9 and abs(d @ f + ANCHO) < 2.5: d = np.asarray(c) - E[i]; H.append((float(d @ u) - w / 2, float(d @ u) + w / 2))
        for p, q in [*sorted(h for h in H if h[1] > 0 and h[0] < L), (L + eb, None)]:
            if p - x > .6: out.append({"a": E[i] + u * x, "b": E[i] + u * p, "u": u, "f": f, "lado": i, "corta": (x > 0, p < L)})
            x = q
    return out


def _reparte(L, l, corta):
    """Centros de las piezas de largo l que cubren L sin dejar luz. Si no cabe ni una, se arrima al lado que da al portón y monta sobre la esquina."""
    if L >= l - .04: n = max(1, int(np.ceil((L - .06) / l))); return np.linspace(l / 2, L - l / 2, n) if n > 1 else np.array([L / 2])
    return np.array([l / 2 if corta[0] and not corta[1] else L - l / 2 if corta[1] and not corta[0] else L / 2])


def levanta_muralla(O, M, S, V, r, alambre=False, pretil=True):
    """Todo el hormigón de las murallas: órdenes de muro hasta el suelo, bastiones, casamatas, pretil continuo por fuera y baranda por dentro."""
    nm = [n for n in MUROS if mio(n)]
    if not nm: return
    for v in V:
        n = len(v["E"]); tinte = [i % 2 for i in range(n)]; tinte[-1] = 2 if n % 2 else tinte[-1]          # dos lienzos que se cruzan nunca coronan a la misma cota: sin caras que parpadeen
        def bloque(p, u, f, top, i, k):
            q = p - f * (CORONA / 2 + .03 + .018 * (i % 2)); O.pon(str(r.choice(nm)), *M.loc(q), bear(-f) + (180. if r.random() < .5 else 0.) - M.a, modo="cota", dy=top - ALTO - .008 * k - .02 * (i % 2), cubre=True, tag="muralla"); v["bloques"].append([*q, *u, 4., CORONA / 2, top, top - CANTO])
        for o in range(ORDENES):                               # el orden de debajo sale lo que se ensancha la base del de arriba
            top = v["c"] - ORDEN * o; suelo = lambda p, f: o == 0 or min(S.at(p + f * d).min() for d in (.3, .8, 1.4)) < top + .3
            for t in paños(v, lados(v["E"], .55 * o) if o else None, ANCHO + .55 * o):
                for i, x in enumerate(_reparte(float(np.linalg.norm(t["b"] - t["a"])), 8., t["corta"])):
                    c = t["a"] + t["u"] * x
                    if suelo(c + t["u"] * np.linspace(-4., 4., 9)[:, None], t["f"]): bloque(c, t["u"], t["f"], top, i, tinte[t["lado"]])
            for b in v["bastiones"]:
                c = b["p"] + b["f"] * (SALE + .55 * o); u = np.array([-b["f"][1], b["f"][0]])
                if suelo(c + u * np.linspace(-4., 4., 9)[:, None], b["f"]): bloque(c, u, b["f"], top + .004, 0, 0)
        if pretil: corona(O, M, v, r, alambre)


def bastion(v, lado, x, n="Bunker_01_1fp"):
    """Un cuerpo de muro que avanza sobre la cara del lienzo, con su casamata encima: bate el pie de la muralla a un lado y a otro."""
    U, _ = giros(v["E"]); u = U[lado]; f = np.array([u[1], -u[0]]); p = v["E"][lado] + u * x; v["bastiones"].append({"p": p, "f": f}); v["casamatas"].append({"n": n, "p": p + f * (SALE - 3.02), "g": bear(f)})


def casamata(v, i, n="Bunker_01_3fp"):
    """En la esquina i, con el chaflán pegado a los dos lienzos: sus dos entradas dan al camino de ronda."""
    U, g = giros(v["E"]); h = g[i] / 2
    if not .12 < h < .95: return None
    b = uno(np.array([U[i - 1][1], -U[i - 1][0]]) + np.array([U[i][1], -U[i][0]])); d = (float((P_FONDO @ np.array([np.sin(h), np.cos(h)])).max()) + .5) / np.cos(h); return {"n": n, "p": v["E"][i] - b * d, "g": bear(b)}


def planta_casamata(c): R = rot(c["g"]); return np.array([c["p"] + R @ np.array(q) for q in ((-2.97, -3.35), (2.97, -3.35), (2.97, .16), (1.35, 2.96), (-1.35, 2.96), (-2.97, .16))])


def corona(O, M, v, r, alambre=False):
    """Lo que se levanta sobre la coronación: casamatas, pretil de hormigón por fuera, baranda por dentro, escaleras, luces y alambre."""
    c, E = v["c"], v["E"]; cota = lambda n, p, g, dy, **k: mio(n) and O.pon(n, *M.loc(p), g - M.a, modo="cota", dy=dy, cubre=True, **k); K = [(k["p"], rot(k["g"])) for k in v["casamatas"]]
    for k in v["casamatas"]: cota(k["n"], k["p"], k["g"], c + .02, tag="casamata")
    tapa = lambda q: any(abs(((q - p) @ R)[0]) < 2.9 and -3.3 < ((q - p) @ R)[1] < 2.7 for p, R in K); alzado = []
    for t in paños(v, lados(E, -.32), .3):                     # el pretil: seguido, y donde hay casamata, su frente hace de pretil
        L = float(np.linalg.norm(t["b"] - t["a"])); H = sorted((float((np.asarray(q) - t["a"]) @ t["u"]) - w / 2, float((np.asarray(q) - t["a"]) @ t["u"]) + w / 2) for q, w in v["saltos"] if abs((np.asarray(q) - t["a"]) @ t["f"]) < 2.2); x = 0.; i = 0
        for p, q in [*[h for h in H if h[1] > 0 and h[0] < L], (L, L)]:
            while p - x > .2:
                n, m = ("ConcreteWall_02_4m", 4.) if p - x > 2.2 or not mio("ConcreteWall_02_2m") else ("ConcreteWall_02_2m", 2.); k = x + m / 2 if p - x >= m else max(p - m / 2, m / 2 - .3); z = t["a"] + t["u"] * k + t["f"] * .016 * (i % 2)
                if not (tapa(z - t["u"] * (m / 2 - .3)) and tapa(z + t["u"] * (m / 2 - .3))): cota(n, z, bear(t["f"]), c + PRETIL - 1.86 - .008 * (i % 2), tag="pretil de hormigón"); alzado.append((z, t["u"], t["f"], m))
                x += m - .02; i += 1
            x = max(x, q)
    for t in paños(v, lados(E, -CORONA + .1), 0.):
        sb = -t["f"]; H = [(np.asarray(q), w) for q, w in [*v["sube"], *((p + R @ np.array([0., -2.]), 6.2) for p, R in K)] if abs((np.asarray(q) - t["a"]) @ t["f"]) < 3.]; baranda(O, M, t["a"] - sb * .32, t["b"] - sb * .32, sb, c, H)
    for q, m, w in v["abre"]:                                  # el corte del portón también se asoma al vacío
        u = np.array([-m[1], m[0]]); [baranda(O, M, np.asarray(q) + u * s * (w / 2 + .1) + m * .3, np.asarray(q) + u * s * (w / 2 + .1) + m * (ANCHO - .1), np.zeros(2), c) for s in (-1., 1.)]
    for q, _ in v["sube"]:                                     # escaleras del patio a la ronda, con sus zancas
        q = np.asarray(q); f = _hacia(v, q); g = bear(-f); R = rot(g); cota("ConcreteStairs_02_Narrow", q, g, c + .025, tag="escalera"); [cota("ConcreteStairs_02_SideLong", q + R @ np.array([s, 0.]), g, c + .02, tag="escalera") for s in (-1.02, 1.02)]
    if alambre and mio("BarbedTape_01_Long_noStake"):
        for z, u, f, m in alzado:
            if m > 3.: cota("BarbedTape_01_Long_noStake", z, bear(u), c + PRETIL + .02, tag="alambre alto")
    lejos = [np.asarray(q) for q, _ in v["sube"]] + [p for p, _ in K] + [np.asarray(q) for q, *_ in v["abre"]] + [np.asarray(q) for q, _ in v["saltos"]]; q = resample(np.vstack([lados(E, -CORONA + .75), lados(E, -CORONA + .75)[:1]]), 1.); pas = float(r.uniform(24., 34.)); x = pas / 2; v["luces"] = []
    while x < len(q) - 6 and mio("LampStreet_E_01_6m"):        # farolas a compás por el lado de dentro, con el brazo hacia la ronda
        i = next((int(x) + d for d in (0, 2, -2, 4, -4, 6, -6) if 0 <= int(x) + d < len(q) - 1 and all(np.linalg.norm(q[int(x) + d] - p) > 4.6 for p in lejos)), None); x += pas
        if i is not None: f = _hacia(v, q[i]); cota("LampStreet_E_01_6m", q[i], bear(f), c, tag="farola"); v["luces"].append(q[i])


def _hacia(v, q):
    """Hacia fuera, en el lienzo más próximo."""
    E = v["E"]; n = len(E); U, _ = giros(E); d = []
    for i in range(n): w = q - E[i]; L = np.linalg.norm(E[(i + 1) % n] - E[i]); x = np.clip(w @ U[i], 0, L); d.append(np.linalg.norm(w - U[i] * x))
    u = U[int(np.argmin(d))]; return np.array([u[1], -u[0]])


def escalas(O, M, v, r, cada=62., pega=()):
    """Dónde se sube del patio a la ronda: al pie del muro, donde no hay nada, cerca del portón y luego repartidas. No quita nada del patio."""
    C = []; E = lados(v["E"], -CORONA); n = len(E); U, _ = giros(E); per = 0.; lejos = [k["p"] for k in v["casamatas"]]
    for i in range(n):
        u = U[i]; f = np.array([u[1], -u[0]]); L = float(np.linalg.norm(E[(i + 1) % n] - E[i])); per += L
        for x in np.arange(2.2, L - 2.1, .8):
            q = E[i] + u * x; c = q - f * 1.95
            if any(abs((q - np.asarray(p)) @ u) < w / 2 + 1.6 and abs((q - np.asarray(p)) @ f) < 3. for p, _, w in v["abre"]) or any(np.linalg.norm(q - p) < 5.2 for p in lejos): continue
            z = np.array([*M.loc(c), *(rot(bear(-f) - M.a)[:, 0]), 1.25, 1.9])
            if not O.choca(z, 3, 0., ()): C.append((q, f))
    out = []; ref = [np.asarray(p) for p, *_ in v["abre"]] or [E.mean(0)]
    while C and len(out) < max(1, int(round(per / cada))):
        d = [min([np.linalg.norm(q - p) for p, _ in out] or [60. - np.linalg.norm(q - ref[0])]) for q, _ in C]; j = int(np.argmax(d))
        if out and d[j] < 22.: break
        out.append(C.pop(j))
    v["sube"] += [(q, 2.3) for q, _ in out]; return out


def contiene(P, q):
    """Qué puntos q caen dentro del polígono P."""
    a, b = P, np.roll(P, -1, 0); x, z = q[:, None, 0], q[:, None, 1]; cruza = (a[None, :, 1] > z) != (b[None, :, 1] > z); d = b[:, 1] - a[:, 1]
    return ((cruza & (x < a[:, 0] + (z - a[:, 1]) * (b[:, 0] - a[:, 0]) / np.where(np.abs(d) < 1e-9, 1e-9, d))).sum(1) % 2) > 0


def alisa(W, V, orla=4.5):
    """Lo que se hizo después (una senda, una cuneta) pudo dejar un surco al pie de la muralla: el patio vuelve a su cota en esa franja, salvo en los pasos."""
    n = 0
    for v in V:
        P, y = np.asarray(v["P"], float), v["y"]; a, b = np.maximum(((P.min(0) - 6) / CELL).astype(int), 0), np.minimum(((P.max(0) + 6) / CELL).astype(int) + 2, W.n); w = np.s_[a[1]:b[1], a[0]:b[0]]; H = W.H[w].copy(); Z, X = np.mgrid[a[1]:b[1], a[0]:b[0]] * CELL; q = np.c_[X.ravel(), Z.ravel()].astype(float); L = np.vstack([P, P[:1]]); d = np.full(len(q), 99.)
        for s, e in zip(L, L[1:]): u = e - s; t = np.clip((q - s) @ u / max(u @ u, 1e-6), 0, 1); d = np.minimum(d, np.linalg.norm(q - s - t[:, None] * u, axis=1))
        M = (contiene(P, q) | (d < .4)) & (d < orla)
        for k, m, g in v["abre"]: M &= np.linalg.norm(q - np.asarray(k), axis=1) > g / 2 + 5.
        M = M.reshape(H.shape) & (y - H > .1) & (y - H < 1.1)
        if M.any(): H[M] = y; pega(W, w, H, "patio de la muralla"); n += int(M.sum())
    return n + sum(rebaja(W, V, v) for v in V)


def rebaja(W, V, v, pie=2.6, sube=.65, R=9.):
    """Al otro lado, donde la ladera de fuera rebosa la coronación, el terreno baja hasta quedar por debajo de ella y se aleja del muro en talud."""
    E, c = np.asarray(v["E"], float), v["c"]; a, b = np.maximum(((E.min(0) - R - 4) / CELL).astype(int), 0), np.minimum(((E.max(0) + R + 4) / CELL).astype(int) + 2, W.n); w = np.s_[a[1]:b[1], a[0]:b[0]]; H = W.H[w].copy(); Z, X = np.mgrid[a[1]:b[1], a[0]:b[0]] * CELL; q = np.c_[X.ravel(), Z.ravel()].astype(float); d = np.full(len(q), 99.)
    for s, e in zip(E, np.roll(E, -1, 0)): u = e - s; t = np.clip((q - s) @ u / max(u @ u, 1e-6), 0, 1); d = np.minimum(d, np.linalg.norm(q - s - t[:, None] * u, axis=1))
    fuera_ = ~np.any([contiene(u["E"], q) for u in V], 0)
    for k, m, g in v["abre"]: fuera_ &= np.linalg.norm(q - np.asarray(k), axis=1) > g / 2 + 5.
    fuera_, d = fuera_.reshape(H.shape), d.reshape(H.shape); alto = fuera_ & (d < pie) & (H > c + .12) & (H < c + 1.8)
    if not alto.any(): return 0
    cerca = nd.distance_transform_edt(~alto) * CELL; tope = c - .1 + np.maximum(d - pie, 0) * sube + np.maximum(cerca - 3., 0) * sube; M = fuera_ & (d < R) & (H > tope) & (H < c + 4.)
    H[M] = tope[M]; pega(W, w, H, "pie de la muralla"); return int(M.sum())


def huecos(W, V, luz=.4):
    """La comprobación: que nadie vea luz por una muralla ni meta el pie en un agujero junto a ella. Devuelve [(qué, x, z, cuánto)]."""
    out = []
    for v in V:
        E, c, y = v["E"], v["c"], v["y"]; B = np.asarray(v["bloques"], float)
        if not len(B): out.append(("nivel sin muralla", *map(float, E.mean(0)), 0.)); continue
        q = resample(np.vstack([E, E[:1]]), .5); d = np.roll(q, -1, 0) - q; d[-1] = d[-2]; f = np.c_[d[:, 1], -d[:, 0]] / np.maximum(np.linalg.norm(d, axis=1), 1e-6)[:, None]
        paso = np.zeros(len(q), bool); borde = np.zeros(len(q), bool)
        for k, m, w in v["abre"]: e = q - np.asarray(k); u = np.abs(e @ np.array([-m[1], m[0]])); z = np.abs(e @ m - ANCHO) < 3.; paso |= z & (u < w / 2 + .3); borde |= z & (u < w / 2 + 2.2)
        A = B[B[:, 6] > c - 1.]; en = lambda p, Q, a, b: (np.abs(((p[:, None] - Q[None, :, :2]) * Q[None, :, 2:4]).sum(2)) < Q[:, 4] + a) & (np.abs((p[:, None] - Q[None, :, :2])[..., 0] * -Q[None, :, 3] + (p[:, None] - Q[None, :, :2])[..., 1] * Q[None, :, 2]) < Q[:, 5] + b)
        for z in (.35, 2.2, 4.1):                              # tres líneas a lo largo de la coronación: todas sobre hormigón
            n = 0
            for i, b in enumerate(~en(q - f * z, A, .03, .1).any(1) & ~paso):
                n = n + 1 if b else 0
                if n * .5 > luz + .5: out.append(("hueco en la muralla", *map(float, q[i]), n * .5)); break
        p = resample(np.vstack([z := lados(v["P"], -.15), z[:1]]), .5); b = y - bil(W.H, p); i = int(np.argmax(b)); b[i] > .3 and out.append(("zanja junto a la muralla", *map(float, p[i]), round(float(b[i]), 2)))
        p = q + f * .8; s = bil(W.H, p); T = en(q, B, .1, 2.2); fondo = np.where(T, B[None, :, 7], 99.).min(1); a = np.where(paso, -9., fondo - s); i = int(np.argmax(a)); a[i] > .02 and out.append(("muralla en el aire", *map(float, p[i]), round(float(a[i]), 2)))
        a = np.where(borde | np.any([contiene(u["E"], p) for u in V if u is not v] or [np.zeros(len(p), bool)], 0), -9., s - c); i = int(np.argmax(a)); a[i] > .3 and out.append(("tierra por encima de la muralla", *map(float, p[i]), round(float(a[i]), 2)))
    return out
