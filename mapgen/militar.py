"""Despliegue militar del mapa: de quién es, cuántas instalaciones caben, dónde va cada una y cómo se llega.

Una guarnición es un sistema, no una colección de puestos: la base mayor manda, los puestos avanzados cubren lo que ella no ve, los
controles cortan los caminos por los que se entra y los de observación miran a todo lo anterior. Las distancias y los umbrales salen de
las 18 referencias (docs/INSTALACIONES.md, data/militar.json); lo que allí no hay —que un observatorio vea de verdad su objetivo— es
regla de diseño y se comprueba con visuales sobre el terreno."""
import json

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from . import escalones, bases, niveles, puestos
from .core import bil, CELL, CIVILES, DATA, fuera, Line, near, pega, permitidos, resample, rng, slope_deg, smooth01, talud, tangents
from .obra import _piezas_de_muro, _tramo, rendijas, uno
from .site import REAL
from .solid import pf, CERCA, EDIFICIO, OBJETO, POSTE, RAMAL, box, foot, kind, pen, quad, rot

bear = lambda d: float(np.degrees(np.arctan2(d[0], d[1])) % 360)

GRANDES = ("aeródromo", "puerto naval", "isla fortificada", *CIVILES)          # las que se proyectan antes que las carreteras (aerodromo.py, puerto.py, isla.py)
PROPIOS = ("base militar", *GRANDES, "control", "observatorio", "campamento")          # lugares que levanta este módulo y nadie más toca
CIFRAS = json.loads((DATA / "militar.json").read_text("utf8"))
BANDOS = CIFRAS["bandos"]          # reparto por entorno


def reparto(W):
    """Quién guarnece el mapa, quién le disputa el terreno y cuánto cabe."""
    cfg = W.cfg; r = rng(cfg, "militar"); km2 = float(W.land.mean()) * (cfg.size / 1000) ** 2; B = BANDOS.get(cfg.entorno, BANDOS["templado"]); k = list(B); p = np.array([B[q] for q in k], float)
    b = cfg.bando if cfg.bando in ("US", "URSS", "FIA") else str(r.choice(k, p=p / p.sum())); o = {"US": ["FIA", "URSS"], "URSS": ["FIA", "US"], "FIA": ["URSS", "US"]}[b]; o = str(r.choice([q for q in o if q in B] or o)); m = max(float(cfg.militar), 0.); f = m * km2 / 14.; D = CIFRAS["densidad"]
    n = {q: int(np.floor(v * f + r.random())) if m > 0 else 0 for q, v in D.items()}; bases.MIL["atc"] = "ArmaTerrainCore" in permitidos(cfg)
    if m >= .5 and km2 > 5: n["cop"] = max(n["cop"], 1); n["control"] = max(n["control"], 1); n["op"] = max(n["op"], 2)
    q = str(getattr(cfg, "atalayas", "auto") or "auto")
    if q.isdigit() and (m > 0 or getattr(W, "ensayo_red", False)):
        n["atalaya"] = int(q)
    elif m <= 0 or q == "no" or km2 < 2.5:
        n["atalaya"] = 0
    else:
        n["atalaya"] = min(1 + int(km2 > 9 and r.random() < .6 * m) + int(km2 > 26 and r.random() < .7 * m), 4)
    n["fob"] = min(n["fob"], 2)
    for k, a in (("fob", "fob"), ("cop", "cop"), ("op", "op"), ("control", "controles"), ("campamento", "campamentos")):
        q = str(getattr(cfg, a, "auto") or "auto"); n[k] = min(int(q), 12) if q.isdigit() and m > 0 else n[k]
    W.mil = {"bando": b, "otro": o, "n": n, "r": r, "bases": [], "km2": km2, "puestos": {"OP": [], "control": [], "campamento": []}}; return W.mil


def muro(r, W, b, clase):
    """Con qué se cierra la base según quién la hace y qué hay a mano."""
    P = {k: v for k, v in CIFRAS["muros"][b][clase].items() if bases.MURO[k]["p"] and all(bases.mio(q[0].replace("$P", "burlap").replace("$N", "US")) for q in bases.MURO[k]["p"])} or {"sacos": 1.}; k = list(P); p = np.array(list(P.values())); return str(r.choice(k, p=p / p.sum()))


# ---------------------------------------------------------------- emplazamiento de bases
def _mallas(W, net):
    """Todo lo que decide el sitio, en la malla de la red (8 m)."""
    c = net.c; n = net.h.shape[0]; k = int(c / CELL); h = net.h; T = h - nd.gaussian_filter(h, 30); land = W.H[::k, ::k] > 1.5; o = np.sort(T[land]); G = {"h": h, "T": np.searchsorted(o, T) / max(len(o), 1), "sl": slope_deg(h, c)}; X, Z = np.meshgrid(np.arange(n) * c, np.arange(n) * c); G["X"], G["Z"] = X, Z; G["borde"] = np.minimum.reduce([X, Z, W.cfg.size - X, W.cfg.size - Z])
    def dist(P):
        u = np.ones((n, n), bool)
        if len(P): a = np.clip(np.rint(P / c).astype(int), 0, n - 1); u[a[:, 1], a[:, 0]] = False
        return nd.distance_transform_edt(u) * c if len(P) else np.full((n, n), 1e4)
    G["dist"] = dist; G["via"] = dist(np.vstack([L.p for L in W.roads if L.kind != "sendero"])); G["asf"] = dist(np.vstack([L.p for L in W.roads if L.kind == "asfalto"] or [np.zeros((0, 2))])); G["pue"] = np.min([np.hypot(X - N["p"][0], Z - N["p"][1]) - N["r"] for N in W.nuclei] or [np.full((n, n), 1e4)], 0)
    A = np.zeros((W.n, W.n), bool)
    for q in W.pois:
        if q["kind"] in GRANDES: mancha(W, todo(q["F"]), en=A)
    A = A[::k, ::k]; G["gran"] = nd.distance_transform_edt(~A) * c if A.any() else np.full(A.shape, 1e4)          # metros hasta el contorno del aeropuerto, el puerto o la isla: la puerta puede quedar a un kilómetro de la cerca del fondo
    A = np.zeros((W.n, W.n), bool)
    for q in W.pois:
        if q["kind"] in PROPIOS and q["kind"] not in GRANDES: mancha(W, todo(q["F"]), en=A)
    A = A[::k, ::k]; G["obras"] = nd.distance_transform_edt(~A) * c if A.any() else np.full(A.shape, 1e4)          # y hasta la obra de los demás puestos: la entrada de una atalaya queda a cien metros de su parapeto
    G["agua"] = W.river_d[::k, ::k]; mar = nd.binary_dilation(W.H[::k, ::k] < 1.2, iterations=1); G["mar"] = nd.distance_transform_edt(~mar) * c; l = W.masas[::k, ::k]; a = np.clip(np.rint(np.vstack([L.p for L in W.roads]) / c).astype(int), 0, n - 1); u = np.bincount(l[a[:, 1], a[:, 0]], minlength=l.max() + 1); G["firme"] = (u > 40)[l] & (l > 0)
    v = getattr(W, "via", None); G["tren"] = dist(np.asarray(v["p"])[:, :2]) if v else np.full((n, n), 1e4); return G


def _nucleo(F, a, c, m):
    """La huella de la base girada, como núcleo de convolución: pesos, y momentos para ajustar el plano que mejor le va."""
    P = F["P"] @ rot(a).T; o = P.mean(0); Q = P - o; R = int(np.ceil((np.abs(Q).max() + m) / c)) + 1; A = np.zeros((2 * R + 1,) * 2, np.uint8); cv2.fillPoly(A, [np.rint((Q / c + R) * 16).astype(np.int32)], 1, cv2.LINE_8, 4); it = max(1, int(round(m / c))); A = cv2.dilate(A, np.ones((3, 3), np.uint8), iterations=it); return A, o


def _abajo(A, K): return cv2.filter2D(A, cv2.CV_64F, K, borderType=cv2.BORDER_REPLICATE)


def busca(W, net, G, F, clase, r, hechas, recta, veto=None):
    """Prueba el proyecto en todos los sitios y dieciséis rumbos; devuelve los mejores: (nota, rumbo, puerta, desmonte medio)."""
    c = net.c; n = G["h"].shape[0]; Z = CIFRAS["sitio"][clase]; no = (G["via"] < 24) | (G["agua"] < 40) | (G["mar"] < 30) | (G["borde"] < 70) | (G["pue"] < Z["pueblo"][0]) | (G["tren"] < 40) | (G["gran"] < 130) | (G["obras"] < 90) | ~G["firme"]
    if veto is not None: no |= veto
    for q in W.pois: no |= np.hypot(G["X"] - q["p"][0], G["Z"] - q["p"][1]) < 130
    no8 = no.astype(np.uint8); h0 = nd.gaussian_filter(G["h"], 40); h = G["h"] - h0 * 0 - float(G["h"].mean()); h2 = h * h; T = nd.uniform_filter(G["T"], 7); out = []; far = np.full((n, n), 1e4)
    for q in hechas: far = np.minimum(far, np.hypot(G["X"] - q["g"][0], G["Z"] - q["g"][1]) / {"fob": 1.25, "cop": 1.}.get(q["clase"], 1.))
    pu = G["pue"]; base = 1.5 * Z["alto"] * T - np.clip((Z["pueblo"][1] - pu) / Z["pueblo"][1], 0, 1) ** 2 * 1.5 - np.clip((pu - Z["pueblo"][2]) / 700, 0, 2) - np.clip((Z["aparte"] - far) / 380, 0, 3) ** 2 + r.random((n, n)) * .35
    malo = (G["agua"] < 30) | (G["mar"] < 20) | (G["borde"] < 40) | (G["pue"] < 25)
    def rumbo(a):
        out = []
        A, o = _nucleo(F, a, c, 10.); m = A.shape[0]; ok = cv2.filter2D(no8, cv2.CV_32F, A.astype(np.float32), borderType=cv2.BORDER_CONSTANT) < .5; ok[:m // 2] = ok[-(m // 2):] = False; ok[:, :m // 2] = ok[:, -(m // 2):] = False
        if not ok.any(): return out
        K = A / A.sum(); y, x = np.mgrid[:m, :m] - m // 2; x, y = x * c, y * c; ex, ey = (K * x).sum(), (K * y).sum(); x, y = x - ex, y - ey; C = np.array([[(K * x * x).sum(), (K * x * y).sum()], [(K * x * y).sum(), (K * y * y).sum()]]); m0, mx, my, m2 = _abajo(h, K), _abajo(h, K * x), _abajo(h, K * y), _abajo(h2, K); I = np.linalg.inv(C); gx, gy = I[0, 0] * mx + I[0, 1] * my, I[1, 0] * mx + I[1, 1] * my; res = np.maximum(m2 - m0 ** 2 - (gx * mx + gy * my), 0); g = np.hypot(gx, gy) + 1e-9; e = np.clip(g - .045, 0, None) / g; ux, uy = gx * e, gy * e; E = np.sqrt(res + C[0, 0] * ux * ux + 2 * C[0, 1] * ux * uy + C[1, 1] * uy * uy)
        I = np.nonzero((ok & (E < 2.3 * Z["desmonte"])).ravel())[0]; fi, co = np.divmod(I, n); of = -o / c; d = -rot(a)[:, 1] / c; at = lambda M, s: M[np.clip(np.rint(fi + of[1] + d[1] * s).astype(int), 0, n - 1), np.clip(np.rint(co + of[0] + d[0] * s).astype(int), 0, n - 1)]          # valor a s metros por delante de la puerta, solo donde la base cabe
        k = np.ones(len(I), bool)
        v0, v1 = at(G["via"], 8.), at(G["via"], recta); hg = at(G["h"], 6.); rampa = np.abs(at(G["h"], recta) - hg) / recta
        for s in (16., 32., recta): k &= ~at(malo, s)
        s = base.ravel()[I] - (E.ravel()[I] / Z["desmonte"]) ** 2 - np.clip((v1 - Z["via"][0]) / Z["via"][1], 0, 2.5) ** 2 + np.clip((v0 - v1) / recta, -1, 1) * .9 - np.clip(rampa - .07, 0, 1) * 14 - .6 * np.clip((at(G["asf"], 0.) - Z["asfalto"]) / 700, 0, 2)
        s = np.where(k, s, -99.)
        for j in np.argsort(-s)[:60:6]:
            i, l = divmod(int(I[j]), n)
            if s[j] > -90: out.append((float(s[j]), float(a), np.array([l * c, i * c]) - o, float(E[i, l])))
        return out

    with ThreadPoolExecutor(4) as X_: out = sum(X_.map(rumbo, np.arange(0, 360, 22.5) + r.uniform(0, 22.5)), [])          # cada rumbo es independiente: se miran a la vez y salen en orden
    return sorted(out, key=lambda t: -t[0])[:40]


def ve(W, p, alto, Q, m=28, alza=1.4):
    """Qué puntos Q se ven desde p a «alto» metros del suelo."""
    p = np.asarray(p, float); Q = np.asarray(Q, float).reshape(-1, 2); t = np.linspace(.03, .97, m); z0 = float(bil(W.H, p[None])[0]) + alto; z1 = bil(W.H, Q) + alza; q = p + (Q - p)[:, None] * t[None, :, None]; h = bil(W.H, q.reshape(-1, 2)).reshape(len(Q), m); return (h < z0 + (z1 - z0)[:, None] * t).all(1)


def objetivos(W):
    """Lo que merece vigilarse: cruces de caminos, puentes, pueblos y las propias bases, con su peso."""
    Q = [(N["p"], 1.4 + N["size"] / 60, "pueblo") for N in W.nuclei] + [(s["c"], 1.6, "puente") for s in W.sites if s.get("used") and s.get("c") is not None] + [(f["g"], 1.5, f["clase"]) for f in W.mil["bases"]] + [(q["F"]["g"], 1.2, q["kind"]) for q in W.pois if q["kind"] in CIVILES]; E = np.vstack([L.p[[0, -1]] for L in W.roads if L.kind in ("asfalto", "tierra")] or [np.zeros((0, 2))])
    if len(E): t = cKDTree(E); n = np.array([len(q) for q in t.query_ball_point(E, 6)]); u = E[n > 1]; _, i = np.unique(np.rint(u / 25), axis=0, return_index=True); Q += [(q, 1., "cruce") for q in u[i]]
    return Q


def brusco(H, P, D, x, z, t, crudo, tope=7., n=36):
    """Cuánto más deprisa cae el talud por cada lado para que el relleno no pase de `tope` metros: 1 en una ladera corriente, hasta 5 al borde de un cantil."""
    k = ((np.arctan2(z, x) / (2 * np.pi) + .5) * n).astype(int) % n; g = np.full(n, 5.); m = D > 0
    for s in (3.2, 2.1, 1.4, 1.):
        alto = np.zeros(n); np.maximum.at(alto, k[m], (P - talud(D * s, t) - H)[m]); g[alto <= tope] = s
    gz, gx = np.gradient(nd.gaussian_filter(crudo, .7), CELL); c = m & (D < 40.) & (np.hypot(gx, gz) > 1.6); g[np.bincount(k[c], minlength=n) < 6] = 1.          # solo hacia un cantil de verdad: en una ladera, el talud de siempre
    if g.max() <= 1.: return 1.
    g = nd.gaussian_filter1d(nd.maximum_filter1d(g, 3, mode="wrap"), 1., mode="wrap"); a = (np.arctan2(z, x) / (2 * np.pi) + .5) * n - .5; return np.interp(a, np.arange(-1, n + 1), np.r_[g[-1], g, g[0]])


def explana(W, net, M, g=None, d=None, llano=.045, cae=(.45, .55), cota=None, suya=None):
    """Lleva una mancha del terreno a su mejor plano y funde los taludes con la ladera. Deja constancia para que nadie lo deshaga."""
    ij = np.argwhere(M); R = 34; lo = np.maximum(ij.min(0) - R, 0); hi = np.minimum(ij.max(0) + R + 1, W.n); w = (slice(lo[0], hi[0]), slice(lo[1], hi[1])); m = M[w]; H = W.H[w].astype(float); Z, X = np.mgrid[w]; X, Z = X * CELL, Z * CELL; o = np.array([X[m].mean(), Z[m].mean()]); A = np.c_[X[m] - o[0], Z[m] - o[1], np.ones(m.sum())]; k = np.linalg.lstsq(A, H[m], rcond=None)[0]; s = np.hypot(*k[:2]); k[:2] *= min(1., llano / max(s, 1e-9)); k[2] = np.median(H[m] - A[:, :2] @ k[:2]) if cota is None else cota
    P = k[0] * (X - o[0]) + k[1] * (Z - o[1]) + k[2]; P = np.maximum(P, W.alto(2.6)); D = nd.distance_transform_edt(~m) * CELL; v = .06 * np.minimum(D, 2.); D2 = np.maximum(D - 2., 0.); N = np.clip(H, P - v - talud(D2 * brusco(H, P - v, D2, X - o[0], Z - o[1], cae[0], getattr(W, "crudo", W.H)[w].astype(float)), cae[0]), P + v + talud(D2, cae[1])); N = np.where(m, P, N); q = N - H; q = np.where(D > 0, nd.gaussian_filter(q, 1.6) * smooth01(D / 5) + q * (1 - smooth01(D / 5)), q) * smooth01((R * CELL - 4 - D) / 20); f = np.ones(H.shape)
    if W.roads:
        e = np.vstack([L.p for L in W.roads]); e = e if suya is None else e[np.linalg.norm(e - suya, axis=1) > 45.]; e = e[(e > lo[::-1] * CELL - 30).all(1) & (e < hi[::-1] * CELL + 30).all(1)]
        if len(e): u = np.ones(H.shape, bool); a = np.rint(e / CELL).astype(int) - lo[::-1]; g_ = (a >= 0).all(1) & (a < [H.shape[1], H.shape[0]]).all(1); a = a[g_]; u[a[:, 1], a[:, 0]] = False; dr = np.maximum(nd.distance_transform_edt(u) * CELL - 6., 0.); f = np.where(m, 1., np.clip(1.7 * dr / (dr + D + 1e-3), 0, 1)) if len(a) else f          # junto a una vía ajena el talud se reparte en lo que hay: sin escalón al pie del recinto
    f = f * smooth01((W.river_d[w] - 9) / 8); f = np.where(m & (W.river_d[w] > 12), 1., f); q = (q * f).astype(np.float32); pega(W, w, W.H[w] + q, "explanada militar"); W.nat[w] += q; mov = np.abs(q) > .02; net.relleno = np.zeros(W.H.shape, bool) if net.relleno is None else net.relleno; net.relleno[w] |= mov | m; kk = net.k; net.h[lo[0] // kk:hi[0] // kk + 1, lo[1] // kk:hi[1] // kk + 1] = nd.gaussian_filter(W.H[w[0].start // kk * kk:hi[0] + kk, w[1].start // kk * kk:hi[1] + kk], 1.)[::kk, ::kk][:hi[0] // kk + 1 - lo[0] // kk, :hi[1] // kk + 1 - lo[1] // kk]
    return float(np.abs(q)[m].mean())


def centinelas(W, net, F):
    """Un nido de centinela que cae fuera de la explanada se excava en la cuesta: su propio rellano, del ancho justo."""
    R = rot(F["a"]); C = [np.asarray(F["g"]) + R @ np.asarray(foot(*q[:5])[:2]) for q in F["obra"].Q if q[5]["tag"] == "nido"]; A = np.asarray(F["mundo"], np.float32); G = []
    for c in C:
        k = next((g for g in G if np.linalg.norm(np.mean(g, 0) - c) < 6.), None)
        G.append([c]) if k is None else k.append(c)
    for g in G:
        c = np.mean(g, 0)
        if cv2.pointPolygonTest(A, (float(c[0]), float(c[1])), True) < 4.: t = np.radians(np.arange(0, 360, 20)); explana(W, net, mancha(W, c + 4.4 * np.c_[np.sin(t), np.cos(t)]), llano=.1, cae=(.75, .85))


def mancha(W, P, m=0., en=None):
    """Polígono de mundo a máscara del terreno, con margen en metros. Con «en», se añade a esa máscara y no se crea otra."""
    k = int(np.ceil(m / CELL)) if m > 0 else 0; q = np.rint(np.asarray(P) / CELL * 16).astype(np.int32); M = np.zeros((W.n, W.n), bool) if en is None else en; a = np.maximum(q.min(0) // 16 - k - 2, 0); b = np.minimum(q.max(0) // 16 + k + 4, W.n)          # solo se dibuja el trozo que ocupa: en un mapa de 10 km el resto son 26 millones de casillas
    if (a >= b).any(): return M
    A = np.zeros((b - a)[::-1], np.uint8); cv2.fillPoly(A, [(q - a * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
    if k: A = cv2.dilate(A, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1,) * 2))
    M[a[1]:b[1], a[0]:b[0]] |= A > 0; return M


def todo(F):
    """El contorno de una instalación con sus obras de fuera: entrada en eses, alambradas y erizos también son suyos."""
    if "todo" not in F:
        C = [np.asarray(F["P"], float)] + [quad(foot(*q[:5])) for q in F["obra"].Q if kind(q[0]) in (EDIFICIO, CERCA, OBJETO, POSTE) and not q[0].startswith(("Cone", "Decal")) and str(q[5].get("tag", "")) not in PASA]
        F["todo"] = np.asarray(F["g"]) + cv2.convexHull(np.vstack(C).astype(np.float32))[:, 0] @ rot(F["a"]).T
    return F["todo"]


def suelo_propio(W, F, m=0.):
    """La isla entera que ocupa una fortaleza, con m metros de agua alrededor: a ella se llega por su muelle, y ningún puente ni camino ajeno la cruza."""
    H = W.H[::4, ::4]; l = nd.label(H > .05)[0]; p = np.clip(np.rint(np.asarray(F["mundo"], float).mean(0) / (4 * CELL)).astype(int), 0, len(H) - 1); k = l[p[1], p[0]]; M = l == k
    if not k or M.mean() > .2: return np.zeros((W.n, W.n), bool)          # tierra firme: solo es suyo el recinto
    return cv2.resize((nd.distance_transform_edt(~M) * 4 * CELL <= m).astype(np.uint8), (W.n, W.n), interpolation=cv2.INTER_NEAREST) > 0


def veta(W):
    """De aquí no sale ni aquí entra otra vía: el recinto y veinte metros alrededor; en los controles, diez."""
    W.veto = np.zeros((W.n, W.n), bool); W.recinto = W.veto.copy()
    for F in getattr(W, "reservas", []): mancha(W, F["todo"], 20., W.veto); mancha(W, F["todo"], 4., W.recinto)          # el aeródromo está desde antes que las carreteras
    for F in {id(F): F for F in [*getattr(W, "reservas", []), *(P.get("F") for P in W.pois)] if F and F.get("kind") == "isla fortificada"}.values(): W.veto |= suelo_propio(W, F, 24.); W.recinto |= suelo_propio(W, F)
    for P in W.pois:
        if P["kind"] in PROPIOS: A = todo(P["F"]); mancha(W, A, 10. if P["kind"] == "control" else 20., W.veto); mancha(W, A, 4., W.recinto)          # un metro de aire más la media calzada de quien pase


def senda(W, L, P, u):
    """La vereda acaba donde toca la linde del puesto, y solo vale si llega por la espalda. Devuelve los tramos ya recortados."""
    A = mancha(W, P, .6); c = np.asarray(P).mean(0); out = []
    for K in L:
        p = K.p if np.linalg.norm(K.p[-1] - c) < np.linalg.norm(K.p[0] - c) else K.p[::-1]; i = np.nonzero(near(A, p))[0]
        if len(i): p = p[:max(int(i[0]), 0)]
        if len(p) < 3: continue
        out.append(K); K.p = resample(p, 5.); K.h = None
    if not out: return []
    e = min((K.p[-1] for K in out), key=lambda q: np.linalg.norm(q - c)); return out if (e - c) @ u < 2. else []


def cierra(net, P, m, g=None, d=None, recta=0., via=None):
    """La red no entra en la base: sobrecoste dentro y a los lados de la recta de entrada, que queda como único acceso."""
    c = net.c; n = net.h.shape[0]; A = np.zeros((n, n), np.uint8); cv2.fillPoly(A, [np.rint(np.asarray(P) / c * 16).astype(np.int32)], 1, cv2.LINE_8, 4); D = nd.distance_transform_edt(A == 0) * c < m
    if g is not None: Z, X = np.mgrid[:n, :n] * c; u = np.stack([X - g[0], Z - g[1]], -1); s, t = u @ d, np.abs(u @ np.array([-d[1], d[0]])); D |= (s > -4) & (s < recta) & (t < 30); D &= ~((t < 7) & (s > -4) & (s < recta + 9))
    if via is not None: b = np.clip(np.rint(resample(via.p, 4.) / c).astype(int), 0, n - 1); v = np.ones((n, n), bool); v[b[:, 1], b[:, 0]] = False; D &= nd.distance_transform_edt(v) * c > 9.          # por la vía del control se sigue pasando
    net.extra[D] += 900.; return D


def instantánea(W, net):
    """Estado de la red y del terreno; devuelve cómo volver a él. Un trazado que no vale no puede dejar ni explanación ni marcas de paso."""
    A = [(o, k, getattr(o, k).copy()) for o, k in ((W, "H"), (W, "nat"), (net, "extra"), (net, "used"), (net, "disc"), (net, "lock"))]; R = [(L, L.p, L.h, list(getattr(L, "x", []) or []), getattr(L, "bridge", None)) for L in W.roads]; S_ = [(s, s["used"], s.get("pieza"), "pieza" in s) for s in W.sites]

    def vuelve():
        for o, k, v in A: getattr(o, k)[...] = v
        for L, p, h, x, b in R: L.p, L.h, L.x, L.bridge = p, h, x, b
        W.roads = [L for L, *_ in R]
        for s, u, q, t in S_:
            s["used"] = u
            if t: s["pieza"] = q
            else: s.pop("pieza", None)
    return vuelve


def _orilla(lab, Q): return lab[tuple(np.clip(np.rint(np.atleast_2d(Q) / 8.).astype(int), 0, lab.shape[0] - 1).T[::-1])]


def comunicada(W, g, holgura=500.):
    """¿Se llega a ese punto desde algún pueblo sin dar un rodeo absurdo? Se mide por tierra firme y por los pasos de río practicables, no a vuelo de pájaro."""
    if not W.nuclei: return True
    if getattr(W, "orillas", None) is None:
        from skimage.graph import MCP_Geometric
        from . import cruces
        k = int(8 / CELL); C = np.where((W.river_d[::k, ::k] > 11) & (W.H[::k, ::k] > W.alto(1.6)), 1., -1.); m = C.shape[0] - 1; c = lambda Q: np.clip(np.rint(np.asarray(Q) / 8.).astype(int), 0, m)
        for s in (cruces.sites(W) if W.rivers else []) + cruces.brazos(W):
            q = c(s["c"] + s["n"] * np.arange(-s["w"] - 26., s["w"] + 27., 4.)[:, None]); C[q[:, 1], q[:, 0]] = 1.5
        q = c([N["p"] for N in W.nuclei]); C[q[:, 1], q[:, 0]] = 1.; W.orillas = MCP_Geometric(C).find_costs([(int(b), int(a)) for a, b in q])[0] * 8.
    D = W.orillas; i = np.clip(np.rint(np.asarray(g) / 8.).astype(int), 0, D.shape[0] - 1); return bool(D[i[1], i[0]] < 1.6 * min(np.linalg.norm(N["p"] - g) for N in W.nuclei) + holgura)


def abierta(W, g, d, recta):
    """¿Se puede llegar a esa puerta? Delante tiene que caber la recta con su curva, y al menos por un lado seguir setenta metros sin topar con un río, la vía o el borde del mapa."""
    g, d = np.asarray(g, float), np.asarray(d, float); w = np.array([-d[1], d[0]]); rail = getattr(W, "rail_d", None); O = [F["todo"] for F in getattr(W, "reservas", None) or []]
    def libre(Q): return bool(all(fuera(P, Q).min() > 22. for P in O) and (Q > 24.).all() and (Q < W.cfg.size - 24.).all() and near(W.river_d, Q).min() > 34. and near(W.H, Q).min() > W.alto(1.6) and (rail is None or near(rail, Q).min() > 20.))          # con menos de treinta metros a un río la carretera no llega a girar
    if not libre(np.array([g + d * s + w * t for s in np.arange(8., recta + 15., 8.) for t in (-9., 0., 9.)])): return False
    if not comunicada(W, g + d * recta): return False
    c = g + d * (recta + 8.); return any(libre(np.array([c + w * k * t for t in np.arange(8., 73., 8.)])) for k in (-1, 1))


def empinada(W, g, d, recta, cota):
    """Cuánto sube o baja la llegada a una puerta que va a quedar a esa cota: la pendiente media hasta el terreno sin tocar, por el lado más cómodo."""
    g, d = np.asarray(g, float), np.asarray(d, float); w = np.array([-d[1], d[0]]); f = lambda Q, s: float((np.abs(near(W.H, Q) - cota) / s).max()); a = np.arange(24., recta + 10., 8.); t = np.arange(8., 73., 8.)
    return max(f(g + d * a[:, None], a), min(f(g + d * (recta + 8.) + w * k * t[:, None], recta + 8. + t) for k in (-1, 1)))


def rampa(L, g, largo=70.):
    """(rampa más fuerte de los últimos metros antes de la puerta, cota con que se llega)"""
    p, h = (L.p, L.h) if np.linalg.norm(L.p[-1] - g) < np.linalg.norm(L.p[0] - g) else (L.p[::-1], L.h[::-1]); h = np.asarray(h, float); s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p[::-1], axis=0), axis=1))]; u = np.arange(0., min(s[-1], largo) + .1, 5.); z = np.interp(u, s, h[::-1])
    return (float(np.abs(z[2:] - z[:-2]).max()) / 10. if len(z) > 2 else 0.), float(h[-1])


def subida(W, M, g, cota):
    """(a cuánto queda la otra punta de una vía de verdad, rampa más fuerte hasta la puerta, cota con que se llega). Si ni con la rampa más fuerte casa con la vía de la que sale,
    la cuesta de verdad es toda la que hay entre las dos, no la que se ve en su rasante: el resto sería un escalón en el entronque."""
    e = 0 if np.linalg.norm(M.p[0] - g) > np.linalg.norm(M.p[-1] - g) else -1; une, y = min(((float(d.min()), float(K.h[int(d.argmin())])) for K in W.roads if K is not M for d in [np.linalg.norm(K.p - M.p[e], axis=1)]), default=(99., 0.)); m, h = rampa(M, g)
    if une < 9. and abs(float(M.h[e]) - y) > 1.2: llano = next((r for c, r in getattr(W, "llanos", []) if np.linalg.norm(c - g) < 1.), 0.); m = max(m, abs(cota - y) / max(5. * (len(M.p) - 1) - llano, 10.))
    return une, m, h


PEOR = {"asfalto": .28, "calle": .28}                          # la cuesta que se tolera cuando no hay otra entrada; más que eso no lo sube un camión


def acceso(W, net, g, d, recta, cls, tag, Q=None, M_=None, no=None):
    """Camino hasta la puerta: por donde quiera hasta la recta, y la recta a eje; si la entrada pide rodeos (Q, de fuera adentro), el final los sigue. Devuelve la vía que muere en la puerta."""
    from .network import desdobla, dry
    A = dry(W, True); q = g + d * recta; v = np.linalg.norm(A - q, axis=1) + 60. * ((A - g) @ d < recta * .5); no = [] if no is None else no; prueba = []
    k = int(8 / CELL); lab = nd.label((W.river_d[::k, ::k] > 11) & (W.H[::k, ::k] > W.alto(1.6)))[0]; suya = _orilla(lab, A) == _orilla(lab, g + d * 12.)[0]
    for O_, n in ((np.argsort(v + 300. * ~suya), 5), (np.nonzero(suya)[0][np.argsort(v[suya])], 9)):          # salidas repartidas, a ochenta metros unas de otras: las más cercanas y, si esas quedan al otro lado del río, también las de su propia orilla
        for i in O_:
            if len(prueba) >= n: break
            if all(np.linalg.norm(A[i] - A[j]) > 80. for j in prueba): prueba.append(i)
    e = (A - g) @ d; e = np.where((np.abs((A - g) @ np.array([-d[1], d[0]])) < 3.) & (e > 10.) & (e < recta + 30.), e, 1e9); j = int(e.argmin())          # si una vía ya cruza el eje de la puerta, basta un ramal recto: el buscador da por hecho lo que hay a dos pasos
    prueba = ([-1] if e[j] < 1e9 and Q is None else []) + prueba; cede = {}; tope = {"asfalto": .13, "calle": .13}.get(cls, .17); cota = float(near(W.nat, g[None])[0]); eje = j
    largo_ = np.linalg.norm(A - g, axis=1); llana = np.abs(bil(W.H, A) - cota) / np.maximum(1.1 * largo_, 20.); alta = (llana > .1) & (largo_ < 320.); I_ = np.nonzero(suya & ~alta)[0]; aparte = []; valla = None          # las salidas desde las que se llega a la cota de la puerta sin cuesta, aunque pillen más lejos
    for i in I_[np.argsort(v[I_])]:
        if len(aparte) >= 6 or v[i] > 900.: break
        if all(np.linalg.norm(A[i] - A[j]) > 60. for j in aparte): aparte.append(int(i))
    for i, solo in [*((i, False) for i in prueba), *((i, True) for i in aparte if alta.any()), (None, False)]:
        if valla is not None: net.extra -= valla; valla = None
        if i is None:                                          # ninguna llega con comodidad: la menos empinada de las que llegan
            if not cede: break
            i, solo = min(cede, key=cede.get); tope = PEOR.get(cls, .36)
            if cede[i, solo] > tope: no.append("demasiado en cuesta"); break
        if solo:                                               # la carretera de arriba pasa a un paso de la puerta, pero muy por encima: la rampa sale más allá, donde la cota ya casi es la misma, y baja aparte
            m_ = np.zeros(net.h.shape, np.uint8); u_ = np.clip(np.rint(A[alta] / net.c).astype(int), 0, net.h.shape[0] - 1); m_[u_[:, 1], u_[:, 0]] = 1; valla = 900. * cv2.dilate(m_, np.ones((5, 5), np.uint8)); net.extra += valla
        j = eje
        vuelve = instantánea(W, net); L = net.route(A[i], g, cls, tag=tag, minlen=12) if i >= 0 else [q_ for q_ in [net.finish(A[j] + (g - A[j]) * np.linspace(0, 1, 6)[:, None], cls, tag)] if q_ is not None]
        if not L: vuelve(); no.append("sin ruta"); continue
        K = L[-1]; K.p = K.p if np.linalg.norm(K.p[-1] - g) <= np.linalg.norm(K.p[0] - g) else K.p[::-1]
        if np.linalg.norm(K.p[-1] - g) > 14: vuelve(); no.append("no llega"); continue
        s = (K.p - g) @ d; w = np.array([-d[1], d[0]]); t = (K.p - g) @ w; j = np.nonzero(s > recta + 6)[0]; j = int(j[-1]) + 1 if len(j) else 0
        if j > 2 and abs(t[j - 1]) < 60:                       # empalme suave con la recta
            a = K.p[j - 1]; m = max(3, int(np.linalg.norm(a - q) / 5)); e = np.vstack([K.p[:j], q[None] + d * 3, g + d * np.linspace(recta - 4, 0, max(4, int(recta / 5)))[:, None]]); e = resample(nd.gaussian_filter1d(resample(e, 5.), 2.2, axis=0, mode="nearest"), 5.); e[-1] = g; k_ = np.linalg.norm(e - g, axis=1) < recta - 12; e[k_] = g + ((e[k_] - g) @ d)[:, None] * d; K.p = e; K.h = None
        elif len(K.p) > 3: k_ = s < recta - 8; f = smooth01((recta - 8 - s) / 14)[:, None]; K.p = np.where(k_[:, None], K.p + (g + s[:, None] * d - K.p) * f, K.p); K.p[-1] = g; K.h = None
        if Q is not None:
            s = (K.p - g) @ d; j = np.nonzero(s > (Q[0] - g) @ d + 5.)[0]
            if len(j): e = resample(np.vstack([K.p[:j[-1] + 1], Q]), 5.); e[-1] = g; K.p = e; K.h = None
        q_ = desdobla(K.p)
        if len(q_) != len(K.p): K.p = q_; K.h = None
        if M_ is not None and any(near(M_, K_.p[:-2]).any() for K_ in L): vuelve(); no.append("por el patio"); continue          # nadie llega a su puerta atravesando el patio
        if any(K_.kind != "sendero" and net.wet(K_.p) for K_ in L): vuelve(); no.append("por el agua"); continue          # al enderezar la llegada, la vía puede haberse salido de su puente
        N = net.add(L)
        if N:
            M = min(N, key=lambda M: min(np.linalg.norm(M.p[0] - g), np.linalg.norm(M.p[-1] - g)))
            une, m_, h_ = subida(W, M, g, cota)
            if min(np.linalg.norm(M.p[0] - g), np.linalg.norm(M.p[-1] - g)) < 9 and une < 9.:          # llega a la puerta y, por la otra punta, a una vía de verdad
                if abs(h_ - cota) > .6: vuelve(); no.append("a desnivel"); continue          # ni con la rampa más fuerte llega a la cota de la puerta
                if m_ <= tope:
                    if valla is not None: net.extra -= valla
                    return M
                cede[i, solo] = m_; vuelve(); no.append("en cuesta"); continue
        vuelve(); no.append("no se da de alta" if not N else "queda corta")
    if valla is not None: net.extra -= valla
    return None


def base(W, net, G, clase, bando, r, cuartel=False):
    """Proyecta tres bases distintas, busca a cada una su sitio y se queda con la pareja que mejor casa: es el terreno el que elige la planta."""
    Z = CIFRAS["sitio"][clase]; T_ = []; prg = "cuartel" if cuartel else clase; V = [(f["huella"], f["partido"], f["oficio"]) for f in W.mil["bases"] if f.get("kind") not in GRANDES]; ya = []
    for k in range(3):
        a_, b_ = CIFRAS["area"][prg]; F = bases.elige(r, clase, bando, muro(r, W, bando, prg), float(np.exp(r.uniform(np.log(a_), np.log(b_))) * (1. - .16 * k)), n=3, programa=prg if cuartel else None, vistas=[*V, *ya])
        if F is None: continue
        ya.append((F["huella"], F["partido"], F["oficio"])); Q = bases.camino(F); recta = max(float(r.uniform(52, 66) if clase == "fob" else r.uniform(34, 56)), -float(Q[-1, 1]) + 12.); C = busca(W, net, G, F, clase, r, W.mil["bases"], recta)
        if not C: continue
        A = np.vstack([L.p[::4] for L in W.roads if L.kind != "sendero"]); t = cKDTree(A); z = []
        for s, a, g, E in C[:24]:                              # entre los mejores sitios, el que más camino domina
            o = g + rot(a) @ F["P"].mean(0); i = t.query_ball_point(o, 900); q = A[i]; q = q[np.linalg.norm(q - o, axis=1) > 120][::max(1, len(i) // 160)]; v = ve(W, o, 6., q).mean() if len(q) > 5 else 0.; z.append((s + Z["vista"] * v - .08 * F["nota"], a, g, E, float(v)))
        T_ += [(q, F, recta, Q) for q in sorted(z, key=lambda t: -t[0])[:8]]
    T_.sort(key=lambda t: -t[0][0]); no = []; L = None
    for (s, a, g, E, v), F, recta, Q in T_:                    # del mejor sitio al peor, hasta uno al que se pueda llegar con un camión
        if len(no) >= 6: break
        if any(np.linalg.norm(g - q) < 70 for q in no): continue
        d = -rot(a)[:, 1]; M = g + F["P"] @ rot(a).T
        if len(X := np.vstack([np.zeros((0, 2)), *[L_.p for L_ in W.roads if L_.kind == "sendero"]])) and (X := X[np.abs(X - M.mean(0)).max(1) < np.ptp(M, 0).max() + 12.]).size and any(cv2.pointPolygonTest(M.astype(np.float32), (float(x), float(z)), True) > -7. for x, z in X): continue          # tampoco encima de una senda
        H0, N0, x0, h0 = W.H.copy(), W.nat.copy(), net.extra.copy(), net.h.copy(); R0 = None if net.relleno is None else net.relleno.copy(); w = rot(a)[:, 0]; l = -float(Q[-1, 1]) if F["entrada"] == "zigzag" else 26.; ap = np.array([g + w * 12 + d * -2, g + w * 12 + d * l, g - w * 12 + d * l, g - w * 12 - d * 2])
        mov = explana(W, net, mancha(W, M, 6.) | mancha(W, ap)); cierra(net, M, 20., g, d, recta); W.cabos.append((g, 6.)); W.llanos.append((g, max(l - 6., 10.))); L = acceso(W, net, g, d, recta, "asfalto" if clase == "fob" and F["entrada"] != "zigzag" and r.random() < Z["firme"] else "tierra", clase, (g + Q @ rot(a).T)[::-1] if F["entrada"] == "zigzag" else None, mancha(W, M))
        if L is not None: break
        W.H, W.nat, net.extra, net.h, net.relleno = H0, N0, x0, h0, R0; no.append(g); W.cabos.pop(); W.llanos.pop()
    if L is None: return None
    F.update(a=float(a), g=g, d=d, recta=recta, mundo=M, vista=v, desmonte=round(mov, 2)); W.mil["bases"].append(F); W.pois.append({"kind": "base militar", "p": np.array(g, float), "dir": -d, "road": L, "F": F, "claro": 34. if clase == "fob" else 18.}); veta(W); return F


# ---------------------------------------------------------------- puestos sueltos
def en_puente(W, q, aire=38.):
    """¿Cae este sitio en un puente, en su cabeza o al borde de un cauce o de un brazo de mar? Allanar ahí el patio de un puesto cegaría el agua."""
    from . import cruces
    return float(cruces.agua(W, q[None])[0]) < aire or any(s["used"] and np.linalg.norm(q - s["c"]) < s["w"] + aire for s in W.sites)


def controles(W, net, G, r, n):
    """Cortes en las vías que dan paso a algo: entrada de pueblo, cabeza de puente, cruce o camino de una base. Siempre en recta y a la vista."""
    from .network import SPEC
    C = []; J = objetivos(W); B = [f["g"] for f in W.mil["bases"]]
    for L in W.roads:
        if L.kind not in ("asfalto", "tierra") or len(L.p) < 30: continue
        p = L.p; t = tangents(p); h = bil(W.H, p)
        for i in range(12, len(p) - 12, 3):
            q = p[i]
            if (q < 90).any() or (q > W.cfg.size - 90).any(): continue
            gi = abs(np.degrees(np.arccos(np.clip(t[i - 5:i + 6] @ t[i], -1, 1)))).max(); pe = abs(h[i + 5] - h[i - 5]) / 50; k = max(12, 0)
            if gi > 9 or pe > .055 or en_puente(W, q): continue
            a, b = max(0, i - 24), min(len(p), i + 25); rec = min(np.nonzero(np.abs(np.degrees(np.arccos(np.clip(t[a:i + 1][::-1] @ t[i], -1, 1)))) > 14)[0].min(initial=24), np.nonzero(np.abs(np.degrees(np.arccos(np.clip(t[i:b] @ t[i], -1, 1)))) > 14)[0].min(initial=24)) * 5
            pu = min([np.linalg.norm(N["p"] - q) - N["r"] for N in W.nuclei] or [999]); s = 0.
            if pu < 18: continue
            s += 1.4 * np.exp(-((pu - 75) / 70) ** 2); s += max([1.3 * np.exp(-((np.linalg.norm(o - q) - 62) / 34) ** 2) for o, _, k_ in J if k_ in ("cruce", "puente")] or [0]); s += max([.8 * np.exp(-((np.linalg.norm(o - q) - 260) / 160) ** 2) for o in B] or [0]); la = np.array([q + np.array([-t[i][1], t[i][0]]) * s_ * o for s_ in (-1, 1) for o in (7, 12)]); hu = float(np.abs(bil(W.H, la) - h[i]).max()); s -= .8 * hu
            if hu > 1.6: continue                              # en una trinchera o un terraplén no hay arcén donde ponerse
            C.append((s + min(rec, 100) / 130 + .3 * (L.kind == "asfalto") + r.uniform(0, .4), q, t[i], L))
    C.sort(key=lambda c: -c[0]); out = []; intentos = 0
    for s, q, t, L in C:
        if len(out) >= n or s < .7: break
        if any(np.linalg.norm(q - o) < 620 for o in out) or any(np.linalg.norm(q - o) < 150 for o in B) or any(np.linalg.norm(q - P["p"]) < 70 for P in W.pois) or G["gran"][tuple(np.clip((q[::-1] / net.c).astype(int), 0, G["gran"].shape[0] - 1))] < 45: continue
        u = t if not len(W.nuclei) or (min(W.nuclei, key=lambda N: np.linalg.norm(N["p"] - q))["p"] - q) @ t > 0 else -t; intentos += 1
        if intentos > 4 * n + 4: break
        F = puestos.puesto(r, "control", W.mil["bando"], "recta", SPEC[L.kind][1], tandas=5, vistas=W.mil["puestos"]["control"])
        u = next((v for v in (u, -u) if not ocupa(W, F, L, q, bear(v)) and not estorba(W, F, F["obra"].Q, L, q, bear(v))), None)          # si por ese lado sale un camino, el patio va al otro; si salen por los dos, el control se pone en otra parte
        if u is None: continue
        out.append(q); a = bear(u); W.mil["puestos"]["control"].append((F["huella"], F["partido"])); F.update(a=a, g=q.copy(), mundo=q + F["P"] @ rot(a).T); explana(W, net, mancha(W, F["mundo"], 1.), llano=.055, cota=float(bil(W.H, q[None])[0])); W.pois.append({"kind": "control", "p": q.copy(), "dir": u.copy(), "road": L, "F": F, "claro": 8.}); cierra(net, F["mundo"], 4., via=L); veta(W)
    return len(out)


def observatorios(W, net, G, r, n, vez=0):
    """Cada puesto se elige por lo que ve: el hombro de una loma desde el que se domina un cruce, un pueblo o la carretera de una base."""
    from .network import dry
    c = net.c; ok = (G["sl"] < 13) & (G["agua"] > 40) & (G["mar"] > 24) & (G["borde"] > 60) & (G["pue"] > 90) & (G["via"] > 16) & (G["via"] < 300) & G["firme"] & (G["tren"] > 30) & (G["gran"] > 60) & (G["obras"] > 70) & (net.extra < 300)
    for q in W.pois: ok &= np.hypot(G["X"] - q["p"][0], G["Z"] - q["p"][1]) > (170 if q["kind"] == "base militar" else 60 if q["kind"] in GRANDES else 90)
    J = objetivos(W); K = np.array([q for q, *_ in J]); pe = np.array([v for _, v, _ in J]); out = [np.asarray(q["F"]["g"], float) for q in W.pois if vez and q["kind"] == "observatorio"]; cub = np.zeros(len(J)); Rd = np.vstack([L.p[::5] for L in W.roads if L.kind != "sendero"]); A = dry(W); tA = cKDTree(A)
    w = np.where(ok, (.15 + G["T"]) ** 2.2 * np.exp(-((G["via"] - 60) / 130) ** 2), 0).ravel()
    if w.max() <= 0: return 0
    I = np.unique(r.choice(w.size, min(700, int((w > 0).sum())), False, p=w / w.sum())); P = np.c_[G["X"].ravel()[I], G["Z"].ravel()[I]]; V = np.zeros((len(P), len(J)), bool); S0 = np.zeros(len(P)); T = G["T"].ravel()[I]
    for i, p in enumerate(P):
        d = np.linalg.norm(K - p, axis=1); m = (d > 90) & (d < 900); V[i, m] = ve(W, p, 1.7, K[m]) if m.any() else False; e = np.linalg.norm(Rd - p, axis=1); q = Rd[(e > 60) & (e < 700)][::3]; S0[i] = ve(W, p, 1.7, q, 20).mean() if len(q) > 4 else 0
    fin = 0
    for _ in range(n * 4):
        if fin >= n: break
        d = np.min([np.linalg.norm(P - o, axis=1) for o in out] or [np.full(len(P), 1e4)], 0); s = (V * pe * .55 ** cub).sum(1) * .55 + 1.7 * S0 + .8 * T - np.clip((520 - d) / 260, 0, 2) ** 2 + r.uniform(0, .25, len(P)); s[d < 180] = -9; i = int(np.argmax(s))
        if s[i] < 0: break
        p = P[i]; out.append(p); v = V[i]; b = W.mil["otro"] if r.random() < CIFRAS["disputa"] else W.mil["bando"]; j = int(np.argmax(np.where(v, pe * .55 ** cub, 0))) if v.any() else -1; ob = K[j] if j >= 0 else Rd[np.argmin(np.linalg.norm(Rd - p, axis=1))]; a = A[tA.query(p)[1]]; u = (ob - p) / max(np.linalg.norm(ob - p), 1e-6); F = puestos.puesto(r, "OP", b, paraje(W, p, float(G["via"].ravel()[I[i]]), r), tandas=6, vistas=W.mil["puestos"]["OP"]); ro = rot(bear(u)); H0, N0, h0 = W.H.copy(), W.nat.copy(), net.h.copy(); R0 = None if net.relleno is None else net.relleno.copy(); M_ = p + F["P"] @ ro.T; explana(W, net, mancha(W, M_, 1.5), llano=.09, cae=(.55, .65)); W.cabos.append((M_.mean(0), float(np.ptp(M_, 0).max()) * .7 + 9.)); L = net.route(a, p + ro @ np.array([0., F["P"][:, 1].min() - 1.5]), "sendero", tag="op", minlen=12); L = senda(W, L, p + F["P"] @ ro.T, u) if L else L; L = net.add(L) if L else L
        if not L: W.H, W.nat, net.h, net.relleno = H0, N0, h0, R0; W.cabos.pop(); continue
        M = min(L, key=lambda M: min(np.linalg.norm(M.p[0] - p), np.linalg.norm(M.p[-1] - p))); e = M.p[0] if np.linalg.norm(M.p[0] - p) < np.linalg.norm(M.p[-1] - p) else M.p[-1]
        if np.linalg.norm(e - p) > 26: continue
        cub += v; fin += 1; F.update(a=bear(u), g=p.copy(), mundo=p + F["P"] @ ro.T); W.mil["puestos"]["OP"].append((F["huella"], F["partido"])); W.pois.append({"kind": "observatorio", "p": e.copy(), "dir": u, "road": M, "F": F, "mira": ob.copy(), "ve": int(v.sum()), "claro": 3.}); cierra(net, F["mundo"], 6.); veta(W)
    if fin < n and vez < 2: fin += observatorios(W, net, _mallas(W, net), r, n - fin, vez + 1)          # los sitios que salieron en suerte no dieron para todos: se busca en otros
    return fin


def paraje(W, p, via, r):
    """En qué clase de sitio cae un puesto, leído del terreno: manda en su planteamiento."""
    a = np.radians(np.arange(0, 360, 30)); h = bil(W.H, p + 45. * np.c_[np.sin(a), np.cos(a)]) - float(bil(W.H, p[None])[0]); cae = h < -1.6
    if cae.mean() > .8: return "cumbre"
    if any(cae[i] and cae[(i + 6) % 12] and cae[(i + 1) % 12] and cae[(i + 7) % 12] for i in range(6)): return "cresta"
    if via < 34: return "camino"
    return "ladera" if np.ptp(h) > 7 or r.random() > W.cfg.forest else "bosque"


def campamentos(W, net, G, r, n):
    """Vivaque sin muros, apartado de la carretera, a media ladera o en el fondo de un valle: lo contrario de un observatorio."""
    from .network import dry
    ok = (nd.uniform_filter(G["sl"], 5) < 6.5) & (G["agua"] > 45) & (G["mar"] > 40) & (G["borde"] > 110) & (G["pue"] > 220) & (G["via"] > 70) & (G["via"] < 520) & (G["asf"] > 180) & G["firme"] & (G["tren"] > 60) & (G["gran"] > 220) & (G["obras"] > 90) & (net.extra < 300); fin = 0
    for _ in range(n * 6):
        if fin >= n: break
        for q in W.pois: ok &= np.hypot(G["X"] - q["p"][0], G["Z"] - q["p"][1]) > {"base militar": 420, "campamento": 900}.get(q["kind"], 140)
        w = np.where(ok, np.exp(-(G["sl"] / 4) ** 2) * (1.15 - G["T"]) ** 1.5 * np.clip(G["via"] / 160, .2, 1.4), 0).ravel()
        if w.max() <= 0: break
        i = int(r.choice(w.size, p=w ** 2 / (w ** 2).sum())); p = np.array([G["X"].ravel()[i], G["Z"].ravel()[i]]); A = dry(W, True); a = A[np.argmin(np.linalg.norm(A - p, axis=1))]; u = (p - a) / np.linalg.norm(p - a); L = net.route(a, p - u * 20, "pista forestal", tag="campamento", minlen=30); L = net.add(L) if L else L; ok &= np.hypot(G["X"] - p[0], G["Z"] - p[1]) > 90
        if not L: continue
        M = min(L, key=lambda M: min(np.linalg.norm(M.p[0] - p), np.linalg.norm(M.p[-1] - p))); e = 0 if np.linalg.norm(M.p[0] - p) < np.linalg.norm(M.p[-1] - p) else -1; t = tangents(M.p)[e] * (1 if e else -1)
        if np.linalg.norm(M.p[e] - p) > 45: continue
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(M.p, axis=0), axis=1))]; s = s if e == 0 else s[-1] - s; o = M.p[int(np.argmin(np.abs(s - 25.)))]; t = uno(M.p[e] - o) if np.linalg.norm(M.p[e] - o) > 8. else t          # el rumbo con que llega la pista, no el de su último metro: puede acabar en gancho
        b = W.mil["otro"] if r.random() < .6 else W.mil["bando"]; F = puestos.puesto(r, "campamento", b, "bosque" if r.random() < W.cfg.forest else "valle", n=int(r.integers(5, 11)), tandas=5, vistas=W.mil["puestos"]["campamento"]); a = bear(t); g = M.p[e] + t * (1.5 - float(F["P"][:, 1].min())); Q = g + F["P"] @ rot(a).T
        if (near(W.river_d, Q) < 24).any() or (Q < 40).any() or (Q > W.cfg.size - 40).any() or min([np.linalg.norm(Q - q["p"], axis=1).min() for q in W.pois] or [999]) < 45 or ocupa(W, F, M, g, a) or estorba(W, F, F["obra"].Q, M, g, a) or (fuera(Q, M.p) < -2.).any() or np.ptp(bil(W.H, resample(np.vstack([Q, Q[:1]]), 6.))) > 13.: continue          # ni la pista propia cruza el vivaque, ni se allana media ladera
        fin += 1; W.mil["puestos"]["campamento"].append((F["huella"], F["partido"])); F.update(a=a, g=g, mundo=Q); explana(W, net, mancha(W, Q, 2.), llano=.07, suya=M.p[e].copy()); centinelas(W, net, F); cierra(net, Q, 14.); W.pois.append({"kind": "campamento", "p": M.p[e].copy(), "dir": t, "road": M, "F": F, "claro": 3.}); veta(W)
    return fin


def despliega(W, net):
    """Todo el despliegue, de lo que más sitio pide a lo que menos. Va después de la red principal y antes de las granjas."""
    from . import aerodromo
    D = getattr(W, "mil", None) or reparto(W); r, n = D["r"], D["n"]; log = {}; W.cabos = []; W.llanos = []
    if getattr(W, "veto", None) is None: veta(W)          # un mapa sin tropa también lo consulta
    net.remarca(); aerodromo.conecta(W, net)
    if not sum(n.values()): return
    for k in ["fob"] * n["fob"] + ["cop"] * n["cop"]:
        G = _mallas(W, net); q = k == "fob" and r.random() < CIFRAS["cuartel"].get(D["bando"], 0); F = base(W, net, G, k, D["bando"], r, q)
        if F: k = "cuartel" if q else k; log[k] = log.get(k, 0) + 1
    from . import atalaya
    log["atalayas"] = atalaya.despliega(W, net, r, n["atalaya"]); G = _mallas(W, net); log["controles"] = controles(W, net, G, r, n["control"]); G = _mallas(W, net); log["observatorios"] = observatorios(W, net, G, r, n["op"]); G = _mallas(W, net); log["campamentos"] = campamentos(W, net, G, r, n["campamento"]); W.log["militar"] = {"bando": D["bando"], "otro": D["otro"], **log, "bases": [(f["programa"], f["estilo"], f["partido"], f["entrada"], round(f["area"]), f["desmonte"], round(f["vista"], 2)) for f in D["bases"]]}


# ---------------------------------------------------------------- levantar y despejar
def lejos(W):
    """Metros desde cada punto del mapa hasta el recinto militar más próximo; cero dentro."""
    D = np.full((W.n, W.n), 1e4, np.float32); L = W.pois
    for leve in (False, True):                                 # a un control o a un campamento la calle se le arrima más que a una base
        W.pois = [q for q in L if (q["kind"] in ("control", "campamento", "observatorio", *CIVILES)) == leve]; A = huellas(W); W.pois = L
        if A.any(): d = nd.distance_transform_edt(~A) * CELL; D = np.minimum(D, np.where(d > 0, d + (15. if leve else 0.), 0.)).astype(np.float32)
    return D


def lindes(W, paso=2.):
    """Puntos de todas las cercas militares y lo que un solar civil debe apartarse de ellas."""
    P, o = [], []
    for q in W.pois:
        if q["kind"] not in PROPIOS: continue
        A = np.asarray(q["F"]["mundo"]); A = resample(np.vstack([A, A[:1]]), paso); P.append(A); o.append(np.full(len(A), 14. if q["kind"] in GRANDES else 9. if q["kind"] == "base militar" else 5.))
    return list(zip(P, o))


def allana(W, desde=13., hasta=19., tope=10., solo=None):
    """Una celda de tierra o una hilada de sacos que cayó en un salto del suelo: se le hace la cama a pala, con la inclinación que aguanta, y se posa en ella. Las calzadas no se tocan. Con «solo», las piezas que se digan (nombre, x, z), estén como estén."""
    T = _piezas_de_muro(); Q = W.items.get("Militar", []); n = 0
    for i, q in enumerate(Q):
        if q[0] not in T or ":cota:" in q[8] or q[8].split(":")[-1] in ("cubre", "alambre", "erizo", "respaldo"): continue
        if not (desde < max(abs(q[6]), abs(q[7])) <= hasta if solo is None else any(q[0] == s[0] and abs(q[1] - s[1]) + abs(q[2] - s[2]) < .3 for s in solo)): continue
        f = foot(*q[:5]); c, u = np.asarray(f[:2], float), np.asarray(f[2:4], float); a = np.maximum(((c - 14.) / CELL).astype(int), 0); b = np.minimum(((c + 14.) / CELL).astype(int) + 2, W.n); w = (slice(a[1], b[1]), slice(a[0], b[0])); z, x = np.mgrid[w]; X = np.stack([x * CELL - c[0], z * CELL - c[1]], -1)
        V = [(resample(L.p[np.abs(L.p - c).max(1) < 40.], 1.), REAL.get(L.kind, 3.)) for L in W.roads if (np.abs(L.p - c).max(1) < 40.).sum() > 1]; P = np.c_[x.ravel() * CELL, z.ravel() * CELL]; libre = smooth01((np.min([cKDTree(p).query(P)[0] - e_ for p, e_ in V] or [np.full(len(P), 99.)], 0) - .4) / 1.2).reshape(x.shape)
        s, t = X @ u, X @ np.array([-u[1], u[0]]); D = np.hypot(np.maximum(np.abs(s) - f[4] - .8, 0.), np.maximum(np.abs(t) - f[5] - .8, 0.)); h0 = float(bil(W.H, c[None])[0]); k = [float((bil(W.H, (c + v * l)[None]) - bil(W.H, (c - v * l)[None]))[0]) / (2 * l) for v, l in ((u, max(f[4], 1.)), (np.array([-u[1], u[0]]), 1.))]; m = np.tan(np.radians(tope)) * .8; k = [float(np.clip(g, -m, m)) for g in k]
        H = W.H[w]; pega(W, w, H + (h0 + k[0] * s + k[1] * t - H) * (1. - smooth01(D / (6. if solo is None else 2.5))) * libre, "cama de un muro militar"); e = [float(np.clip(q[j], -tope, tope)) for j in (6, 7)]; Q[i] = (*q[:6], *e, *q[8:]); n += 1
    W.log["camas_de_muro"] = W.log.get("camas_de_muro", 0) + n; return n


def endereza(W, tope=10.8, margen=13.):
    """Los sacos de un nido que pasan por poco de lo que se sostiene se nivelan lo justo."""
    allana(W, margen); T = _piezas_de_muro(); n = 0; Q = W.items.get("Militar", [])
    for i, q in enumerate(Q):
        if q[0] in T and tope < max(abs(q[6]), abs(q[7])) <= margen: Q[i] = (*q[:6], float(np.clip(q[6], -tope, tope)), float(np.clip(q[7], -tope, tope)), *q[8:]); n += 1
    W.log["sacos_enderezados"] = n; return n


def cose(W):
    """Cierra la luz que quedó entre dos paños al llevarlos a la cuesta: se estira el paño por ese cabo, sin mover el otro. Devuelve cuántas cierra."""
    n = 0; Q = W.items.get("Militar", [])
    for P in W.pois:
        if "marca" not in (P.get("F") or {}): continue
        I = [i for i, q in enumerate(Q) if q[8].startswith(P["F"]["marca"])]; tapa = [foot(*Q[i][:5]) for i in I if Q[i][8].split(":")[-1] in ("búnker", "garita", "caseta")]; mira = lambda: rendijas([Q[i] for i in I], tapa, cerca=1.05, luz=.12)
        for _ in range(3):
            R = mira(); hechas = 0
            for j, _, _, m, e in R:
                q = Q[I[j]]; f = np.array(_tramo(q)); p = np.array(q[1:3], float); y = float(bil(W.H, p[None])[0]) + q[5]
                for k in (m + .04, m + .2):
                    x = (2 * f[4] + k) / (2 * f[4]); u = f[2:4] * e; o = f[:2] + u * k / 2 - (f[:2] - p) * x
                    if q[4] * x > max(1.13, q[4] * 1.04): break
                    baja = np.tan(np.radians(-q[7])) * float((o - p) @ rot(q[3])[:, 0]); Q[I[j]] = (q[0], float(o[0]), float(o[1]), q[3], float(q[4] * x), y + baja - float(bil(W.H, o[None])[0]), *q[6:])          # al correr su origen, su cota sigue la cuesta que lleva
                    if len(mira()) < len(R) - hechas: hechas += 1; break
                    Q[I[j]] = q
            n += hechas
            if not hechas: break
    W.log["rendijas_militares_cerradas"] = W.log.get("rendijas_militares_cerradas", 0) + n; return n


def cinto(W, F, tope=17.):
    """El segundo cinturón acaba donde empieza la ladera fuerte: una celda de tierra no se tiene en pie en ella. Queda el tramo seguido más largo, o nada."""
    O = F["obra"]; I = [i for i, q in enumerate(O.Q) if q[5]["tag"] == "cinturón"]
    if not I: return
    R = rot(F["a"]); f = np.array([_tramo(O.Q[i])[:6] for i in I], float); c, u = np.asarray(F["g"]) + f[:, :2] @ R.T, f[:, 2:4] @ R.T; l = f[:, 4:5]; h = [bil(W.H, c + u * l * s) for s in (-1, 1)]; mal = np.degrees(np.arctan2(np.abs(h[1] - h[0]), 2 * l[:, 0])) > tope
    q = np.c_[-u[:, 1], u[:, 0]]; h = [bil(W.H, c + q * s) for s in (-1., 1.)]; saco = np.array([O.Q[i][0].startswith(("Sandbag", "SandbagUS")) for i in I]); mal |= saco & (np.degrees(np.arctan(np.abs(h[1] - h[0]) / 2.)) > 9.5)          # y a lo ancho: una hilada de sacos en una cuesta se cae
    if not mal.any(): return
    m, k = nd.label(~mal); n = [l[m == j].sum() * 2 for j in range(1, k + 1)]; j = int(np.argmax(n)) + 1 if n else 0; O.quita({i for i, v in zip(I, m) if not n or v != j or n[j - 1] < 16.})


def rellanos(W, F, R=3.6, alto=.3):
    """Quien monta un nido en el filo de un talud allana antes el sitio a pala: bajo los sacos el suelo no cambia más de dos palmos. Si guarda un camino, a la cota del camino, no colgado de su desmonte."""
    Q = [np.asarray(F["g"]) + rot(F["a"]) @ np.asarray(foot(*q[:5])[:2]) for q in F["obra"].Q if q[5]["tag"] == "nido" and q[5]["modo"] == "muro"]; n = 0
    if not Q: return 0
    Q = np.array(Q); l = np.arange(len(Q))
    for i, j in cKDTree(Q).query_pairs(3.4): l[l == l[j]] = l[i]
    for v in np.unique(l):
        c = Q[l == v].mean(0); a = np.maximum(((c - 20.) / CELL).astype(int), 0); b = np.minimum(((c + 20.) / CELL).astype(int) + 2, W.n); w = (slice(a[1], b[1]), slice(a[0], b[0])); z, x = np.mgrid[w]; D = np.maximum(np.hypot(x * CELL - c[0], z * CELL - c[1]) - R, 0.); H = W.H[w]; H_ = H[D <= 0]
        if len(H_) < 5 or np.ptp(H_) < 2.2 * alto or near(W.river_d, c[None])[0] < 24.: continue
        v_ = min(((float(d_.min()), float(L.h[int(d_.argmin())])) for L in W.roads if L.h is not None and (d_ := np.linalg.norm(L.p - c, axis=1)).min() < 9.), default=None); m = float(np.median(H_)) if v_ is None else v_[1] + .1
        N = np.clip(H, m - alto - talud(D, .45), m + alto + talud(D, .45)); N = H + (N - H) * smooth01((15. - D) / 4.) * smooth01((W.road_d[w] - W.road_w[w] - .6) / 2.)
        if np.abs(N - H).max() < 2.2: pega(W, w, N, "nido"); n += 1
    return n


def levanta(S, P):
    """Pone en el mapa la obra ya proyectada: casas, muros, enseres, suelo pisado y la hierba de los rincones."""
    F, W = P["F"], S.W; O = F["obra"]; aero = P["kind"] in GRANDES; S.tropa = True
    if aero: from . import aerodromo, industria; aerodromo.pinta(W, P); S.pad |= mancha(W, F["todo"], 3.)
    else: C = np.vstack([F["P"], *[quad(foot(*q[:5])) for q in O.Q]]); C = cv2.convexHull(C.astype(np.float32))[:, 0]; S.pad |= mancha(W, F["g"] + C @ rot(F["a"]).T, 3.)          # nadie vuelve a mover la tierra de aquí ni bajo sus obras de fuera
    aero or rellanos(W, F); cinto(W, F); F["marca"] = f"m{sum('marca' in q['F'] for q in W.pois if 'F' in q)}:"; F["fuera"] = O.asienta(S, F["g"], F["a"], marca=F["marca"], propio=(RAMAL,) if "entrada_vía" in F else ())
    if "firme" in F and "tipo" in F: W.firmes.insert(0, (F["mundo"], F["firme"]))
    O.brota(S, F.get("matas") or getattr(O, "matas", []), F["g"], F["a"]); aero and P["kind"] not in CIVILES and aerodromo.matorral(S, F, .8 if W.cfg.entorno != "arido" else .35); P["kind"] in CIVILES and industria.planta(S, F); S.mark(F["mundo"]); S.tropa = False


def suelo(W, m=3.):
    """El terreno que ya tiene dueño: cada instalación con sus obras de fuera y un margen. Se reserva antes de levantar la primera casa."""
    A = np.zeros((W.n, W.n), bool)
    for P in W.pois:
        if P["kind"] in PROPIOS and "F" in P: A |= mancha(W, todo(P["F"]), m)
    return A


def inventario(W):
    """Qué hay y dónde: tipo, bando, planta y coordenadas de cada instalación, de mayor a menor."""
    T = {"aeródromo": "aeropuerto", "puerto naval": "puerto", "isla fortificada": "isla", "observatorio": "OP", "zona industrial": "industria", "estación de mercancías": "mercancías"}; out = []; orden = ["aeropuerto", "puerto", "isla", "puerto industrial", "puerto deportivo", "industria", "mercancías", "subestación", "cuartel", "FOB", "COP", "control", "OP", "campamento"]
    for P in W.pois:
        if P["kind"] not in PROPIOS or "F" not in P: continue
        F = P["F"]; t = T.get(P["kind"], P["kind"]); t = ("cuartel" if F.get("programa") == "cuartel" else F["clase"].upper()) if P["kind"] == "base militar" else t; c = np.asarray(F["mundo"], float).mean(0)
        modalidad = F.get("tipo_aero") if t == "aeropuerto" else None
        if t == "subestación" and "talla" in F: modalidad = ("pequeña", "mediana", "grande")[F["talla"]]
        out.append({"tipo": t, "bando": F["bando"], "modalidad": modalidad, "planta": str(F.get("partido") or ""), "x": round(float(c[0])), "z": round(float(c[1]))})
    return sorted(out, key=lambda q: (orden.index(q["tipo"]) if q["tipo"] in orden else 99, q["x"]))


CAPA = {"zona industrial": "Industria", "puerto industrial": "Puerto", "puerto deportivo": "Puerto", "estación de mercancías": "Mercancías", "subestación": "Electricidad"}


def capas(W):
    """Las capas tal como se exportan: lo que es obra civil sale de la militar y va a la suya."""
    K = {P["F"]["marca"]: CAPA[P["kind"]] for P in W.pois if P["kind"] in CAPA and "marca" in P.get("F", {})}; L = {k: v for k, v in W.items.items() if k != "Militar"}
    for q in W.items.get("Militar", ()): L.setdefault(K.get(q[8].split(":")[0] + ":", "Militar"), []).append(q)
    return L


def huellas(W, m=0., claro=False):
    """Todo el suelo militar como máscara, con margen; con claro=True suma además lo que cada sitio tiene desbrozado alrededor."""
    A = np.zeros((W.n, W.n), bool)
    for P in W.pois:
        if P["kind"] not in PROPIOS: continue
        F = P["F"]; A |= mancha(W, F["mundo"], m + (P["claro"] if claro else 0.))
        for q in F.get("pistas", ()) if claro else ():         # bajo la senda de aproximación no crece un bosque ni se levanta una casa
            h = q["w"] / 2 + 12.
            for x, d in ((0., -1.), (q["L"], 1.)): A |= mancha(W, F["g"] + q["M"](np.array([[x, -h], [x + d * 210., -h - 26.], [x + d * 210., h + 26.], [x, h]])) @ rot(F["a"]).T)
        for q in F.get("anexos", ()): A |= mancha(W, q, m)     # la dársena, la escollera y el fondo que rodea la isla
    return A


# ---------------------------------------------------------------- comprobaciones sobre el mapa ya hecho
PASA = bases.PASA


def estorba(W, F, Q, propia=None, g=None, a=0., aire=.9):
    """Vías ajenas que una obra corta. Q son sus piezas en el plano (con g y a, su sitio y su rumbo) o ya en el mapa. La vía propia no cuenta, ni el trozo de otra que continúe recto por ella."""
    G, A = np.asarray(F["g"] if g is None else g, float), F["a"] if g is None else a; R = rot(A); al = 125. if "contorno" not in F else float(np.abs(F["contorno"]).max()) + 40.; hp = REAL.get(propia.kind, 2.) + 1. if propia is not None else 0.; V = []
    for L in W.roads:
        if L is propia or np.abs(L.p - G).max(1).min() > al - 5.: continue
        dentro = getattr(L, "interior", False)
        p = L.p[np.abs(L.p - G).max(1) < al]; p = resample(p, 1.25) if len(p) > 1 and np.linalg.norm(np.diff(p, axis=0), axis=1).max() < 9 else p; l = (p - G) @ R
        if propia is not None: l = l[np.abs(l[:, 0]) > hp]
        if len(l): V.append((L, l, max(REAL.get(L.kind, 2.), .7) + (-.25 if dentro and F.get("kind") in CIVILES else 0. if dentro else aire if L.kind != "sendero" else .3)))
    v = getattr(W, "via", None)
    if v:
        p = np.asarray(v["p"])[:, :2]; m = np.abs(p - G).max(1) < al
        if m.any(): V.append((None, (p[m] - G) @ R, 4.5))
    if not V: return []
    out = []; q_ = []; T = _piezas_de_muro()
    for q in Q:
        o = q[5] if g is not None else {"tag": q[8]}; rol = str(o.get("tag", "")).split(":")[-1]
        if rol in PASA or o.get("cubre") or q[0].startswith(("Cone", "Decal", "CamoNet_", "CanvasCover")) or kind(q[0]) not in (EDIFICIO, CERCA, OBJETO, POSTE): continue
        f = foot(*q[:5])
        if "RetainingWall_02" in q[0]: f[5] = min(f[5], .35)          # la zapata va enterrada: lo que estorba es el alzado
        c = quad(f); q_.append(c if g is not None else (c - G) @ R)
    if not q_: return []
    C = np.array(q_); e0, e1 = C[:, 1] - C[:, 0], C[:, 3] - C[:, 0]; l0, l1 = np.linalg.norm(e0, axis=1), np.linalg.norm(e1, axis=1); m = C.mean(1); u = e0 / np.maximum(l0, 1e-6)[:, None]; w = e1 / np.maximum(l1, 1e-6)[:, None]
    for L, l, h in V:
        d = l[:, None] - m[None]; x = np.maximum(np.abs((d * u).sum(-1)) - l0 / 2, 0); y = np.maximum(np.abs((d * w).sum(-1)) - l1 / 2, 0); k = np.hypot(x, y)
        if k.min() < h: out.append((L, float(h - k.min())))
    return out


def ocupa(W, F, propia, g, a, m=1.5):
    """¿Cae alguna vía ajena dentro del recinto, aunque hoy no la toque ninguna pieza?"""
    M = (F["P"] @ rot(a).T + g).astype(np.float32); G = M.mean(0); r = np.ptp(M, 0).max() + 6; hp = REAL.get(propia.kind, 2.) + 1.; R = rot(a)
    for L in W.roads:
        if L is propia: continue
        p = L.p[np.abs(L.p - G).max(1) < r]; p = p[np.abs((p - g) @ R[:, 0]) > hp] if len(p) else p
        if any(cv2.pointPolygonTest(M, (float(x), float(z)), True) > -m for x, z in p): return True
    return False


def _paso(W, P, Q, semi=1.5):
    """¿Puede un camión recorrer la vía hasta dentro (base) o de lado a lado (control) sin rozar nada? Se mira en celdas de 25 cm."""
    F = P["F"]; g, a = np.asarray(F["g"]), F["a"]; R = rot(a); c = .25; E = 42.; L = P["road"] or Line("tierra", g + bases.camino(F)[::-1] @ R.T); n = int(2 * E / c); A = np.zeros((n, n), np.uint8); via = np.zeros((n, n), np.uint8); hw = max(REAL.get(L.kind, 2.), 1.9)
    o = g + (R @ np.array([0., -18.]) if P["kind"] in ("base militar", *GRANDES) else 0.); pt = lambda p: np.rint(((np.asarray(p) - o + E) / c) * 16).astype(np.int32)
    for q in Q:
        rol = q[8].split(":")[-1]
        if rol in PASA or q[0].startswith(("Cone", "Decal", "CamoNet_", "CanvasCover")) or kind(q[0]) not in (EDIFICIO, CERCA, OBJETO, POSTE): continue
        f = np.array(_tramo(q)) if q[0] in _piezas_de_muro() else foot(*q[:5])
        if np.abs(f[:2] - o).max() < E + 8: cv2.fillPoly(A, [pt(quad(f))], 1, cv2.LINE_8, 4)
    cv2.polylines(via, [pt(L.p)], False, 1, int(2 * (hw + (1.8 if P["kind"] == "control" else 7.)) / c), cv2.LINE_8, 4)
    if P["kind"] in ("base militar", *GRANDES): cv2.fillPoly(via, [pt(g + np.array([[-7, -3], [7, -3], [7, 9], [-7, 9.]]) @ R.T)], 1, cv2.LINE_8, 4)
    lab = nd.label((nd.distance_transform_edt(A == 0) * c > semi) & (via > 0))[0]
    def en(p, r=2.): i = np.rint((np.asarray(p) - o + E) / c).astype(int); k = int(r / c); w = lab[max(i[1] - k, 0):i[1] + k + 1, max(i[0] - k, 0):i[0] + k + 1]; return set(w[w > 0].tolist())
    d = np.linalg.norm(L.p - g, axis=1)
    if P["kind"] in ("base militar", *GRANDES): lejos = L.p[np.argmin(np.abs(d - 38) + 99. * (np.abs(L.p - o).max(1) > E - 3.))]; return bool(en(lejos) & en(g + R @ np.array([0., 5.])))
    s = (L.p - g) @ R[:, 1]; m = d < 40; f, b = L.p[m & (s > 0)], L.p[m & (s < 0)]
    return not len(f) or not len(b) or bool(en(f[np.argmin(np.abs(np.linalg.norm(f - g, axis=1) - 34))]) & en(b[np.argmin(np.abs(np.linalg.norm(b - g, axis=1) - 34))]))


def _pie(W, q, B, lz):
    """Cota del pie de un paño y del suelo en cinco puntos de su largo."""
    n, a, b, y, sc, dy, pi, ro, tag = q; u = rot(y)[:, 1 if lz else 0]; l0, l1 = (B[2], B[5]) if lz else (B[0], B[3]); s = np.linspace(l0 + .3, l1 - .3, 5) * sc; m = np.tan(np.radians(-(pi if lz else ro))); p0 = np.array([a, b]); h = bil(W.H, p0 + u * s[:, None])
    return float(bil(W.H, p0[None])[0]) + dy + m * s + B[1] * sc, h


def aparta(W, tope=2.5):
    """Las vías que se trazan después de elegir un sitio —el acceso a una subestación, un ramal— pueden pasar rozando lo que tiene suelto por fuera: el erizo o el bidón que pisa el arcén se corre lo que falte, y si no hay dónde, sobra."""
    Q = W.items.get("Militar", []); I = [i for i, q in enumerate(Q) if q[8].split(":")[-1] in ("erizo", "menudo", "acopio")]; n = [0, 0]
    if not I: return n
    suya = {P["F"]["marca"]: P.get("road") for P in W.pois if "marca" in (P.get("F") or {})}; X = np.array([q[1:3] for q in Q], float); F = np.array([foot(*q[:5])[:6] for q in Q]); fuera = set()
    for L in W.roads:
        if getattr(L, "interior", False) or len(L.p) < 2: continue
        h = max(REAL.get(L.kind, 2.), .7) + (.3 if L.kind == "sendero" else .9); p = resample(L.p, 1.); d, k = cKDTree(p).query(X[I])
        for i, di, ki in zip(I, d, k):
            if i in fuera or di > h + 4. or suya.get(next((m for m in suya if Q[i][8].startswith(m)), "")) is L: continue
            c = quad(F[i]); falta = h - float(np.linalg.norm(c[:, None] - p[None, max(ki - 6, 0):ki + 7], axis=2).min())
            if falta <= 0: continue
            v = X[i] - p[ki]; v = v / max(np.linalg.norm(v), 1e-6) * (falta + .15); f = F[i].copy(); f[:2] += v; N = np.nonzero(np.abs(X - f[:2]).max(1) < 9.)[0]; N = N[N != i]
            if falta > tope or len(N) and (pen(f, F[N]) > 0).any(): fuera.add(i); n[1] += 1; continue
            q = Q[i]; Q[i] = (q[0], float(f[0]), float(f[1]), *q[3:]); X[i] = f[:2]; F[i] = f; n[0] += 1
    if fuera: W.items["Militar"] = [q for i, q in enumerate(Q) if i not in fuera]
    W.log["apartadas_del_arcén"] = n; return n


def posa(W):
    """Si el terreno cedió un palmo bajo un paño ya puesto, el paño baja con él. Es lo último que se mira: después nadie mueve la tierra."""
    from . import niveles
    W.log["patios_alisados"] = sum(niveles.alisa(W, P["F"]["murallas"]) for P in W.pois if (P.get("F") or {}).get("murallas"))
    T = _piezas_de_muro(); n = 0; Q = W.items.get("Militar", [])
    for i, q in enumerate(Q):
        if q[0] not in T or ":cota:" in q[8]: continue
        z, h = _pie(W, q, box(q[0]), T[q[0]][3]); v = float((z - h).max())
        if .14 < v < .45: Q[i] = (*q[:5], q[5] - (v - .08), *q[6:]); n += 1
    ruedan = lambda q: max(abs(q[6]), abs(q[7])) > 17. and q[8].split(":")[-1] not in ("cubre", "alambre", "erizo") and q[0] not in T and (box(q[0])[4] - box(q[0])[1]) * q[4] > .8          # ni una pila de cajas ni un bidón se tienen en pie en un talud: quien llegó allí los puso en llano
    W.items["Militar"] = [q for q in Q if not ruedan(q)]; W.log["enseres_en_talud"] = len(Q) - len(W.items["Militar"]); W.log["paños_posados"] = W.log.get("paños_posados", 0) + n; return n


def revisa(W):
    """Lo que hace que una instalación se tenga en pie, mirado en el mapa y no en el plano: muros enteros y sin luz, nada en el aire ni enterrado, y paso libre."""
    out = []; G = {}; T = _piezas_de_muro(); out += [("pieza con zona de partida", q[0], round(float(q[1]), 1), round(float(q[2]), 1)) for q in W.items.get("Militar", []) if (pf(q[0]).get("zona") or [""])[-1] == "SCR_MilitaryBaseAreaMeshComponent"]          # en el editor pintan un cilindro blanco que lo tapa todo
    for q in W.items.get("Militar", []): G.setdefault(q[8].split(":")[0] + ":", []).append(q)
    C = [(P, resample(np.vstack([P["F"]["mundo"], P["F"]["mundo"][:1]]), 3.), np.asarray(todo(P["F"]), np.float32)) for P in W.pois if "F" in P and "mundo" in P["F"]]
    for i, (P, a, _) in enumerate(C):                          # cada instalación en su terreno
        for j, (q, _, b) in enumerate(C):
            if i != j and (np.abs(a - b.mean(0)).max(1).min() < 1500) and any(cv2.pointPolygonTest(b, (float(u), float(v)), True) > 1. for u, v in a): out.append(("instalación encima de otra", f'{P["kind"]} en {q["kind"]}', *(round(float(v), 1) for v in P["F"]["g"]), 0))
    for P in W.pois:
        if "F" not in P or "marca" not in P["F"]: continue
        F = P["F"]; Q = G.get(F["marca"], []); O = F["obra"]; x, z = (round(float(v), 1) for v in F["g"]); quien = f'{P["kind"]} {F["partido"]}'
        de = lambda V: sum(q[0] in T and not q[0].startswith("Barbed") for q in V); falta = de(O.Q) - de(Q)
        if falta > 0: out.append(("muro militar incompleto", quien, x, z, falta))
        if len(F.get("fuera", ())) > 3: out.append(("instalación mermada", quien, x, z, len(F["fuera"])))          # lo proyectado que no cupo al bajarlo al terreno: debería ser nada
        if F.get("murallas"): out += [(k, quien, round(u, 1), round(v, 1), round(m, 2)) for k, u, v, m in niveles.huecos(W, F["murallas"])]
        if F.get("derrame", 0.) > 40.: out.append(("tierra derramada junto a la muralla", quien, x, z, round(F["derrame"])))
        if "niveles" in F: out += [(k, quien, round(u, 1), round(v, 1), m) for k, u, v, m in escalones.huecos(W, F)]
        tapa = [foot(*q[:5]) for q in Q if q[8].split(":")[-1] in ("búnker", "garita", "caseta")]
        postes = np.array([q[1:3] for q in Q if "_Pole" in q[0]], float).reshape(-1, 2)
        for i, a, b, m, _ in rendijas(Q, tapa, cerca=1.05, luz=.12):
            if m < .35 and len(postes) and np.linalg.norm(postes - (a, b), axis=1).min() < .35: continue          # la valla que acaba en su poste, a un palmo de la garita, está bien acabada
            out.append(("muro militar con rendija", Q[i][0], round(a, 1), round(b, 1), round(m, 2)))
        if P["kind"] != "control":
            A = F["mundo"].astype(np.float32); al = 90. if P["kind"] not in GRANDES else float(np.abs(F["contorno"]).max()) + 10.
            for L in W.roads:
                if not getattr(L, "interior", False) and np.abs(L.p - F["g"]).max(1).min() < al and sum(cv2.pointPolygonTest(A, (float(u), float(v)), True) > 2.5 for u, v in L.p[np.abs(L.p - F["g"]).max(1) < al + 40.]) > 0: out.append(("vía dentro de un recinto militar", f"{quien}: {L.kind} {L.tag}", x, z, 0)); break
        for L, d in estorba(W, F, Q, P["road"]): out.append(("vía cortada por una obra militar", f"{quien}: " + (f"{L.kind} {L.tag}" if L is not None else "ferrocarril"), x, z, round(d, 2)))
        if P["kind"] in ("base militar", *GRANDES) and P.get("road") is not None and F["entrada"] != "zigzag":
            m_, h_ = rampa(P["road"], np.asarray(F["g"], float)); R_ = rot(F["a"]); s_ = float(np.median(near(W.H, np.asarray(F["g"]) + np.array([[u, v] for u in (-9., 9.) for v in (14., 18., 22.)]) @ R_.T)))
            if abs(h_ - s_) > 2.2: out.append(("acceso a desnivel", quien, x, z, round(h_ - s_, 1)))          # la vía entra por encima o por debajo de la explanada
        if P["kind"] in GRANDES and P["F"].get("recta") and P.get("road") is None: out.append(("instalación sin camino", quien, x, z, 0))
        if P["kind"] in ("base militar", *GRANDES, "control") and not _paso(W, P, Q): out.append(("acceso militar cegado", quien, x, z, 0))
        for q in Q:
            n, a, b, y, sc, dy, pi, ro, tag = q
            if max(abs(pi), abs(ro)) > 18. and tag.split(":")[-1] not in ("cubre", "alambre", "erizo") and n not in T and (box(n)[4] - box(n)[1]) * sc > .8: out.append(("enser militar volcado", n, round(a, 1), round(b, 1), round(max(abs(pi), abs(ro)))))          # una pila de cajas no se sostiene en un talud
            if n in T and max(abs(pi), abs(ro)) > 11. and tag.split(":")[-1] not in ("cubre", "alambre", "erizo", "respaldo"): out.append(("muro militar vencido", n, round(a, 1), round(b, 1), round(max(abs(pi), abs(ro)))))          # una hilada de sacos sigue la cuesta suave; a partir de ahí se cae
            if n not in T or ":cota:" in tag: continue
            B = box(n); base_, h = _pie(W, q, B, T[n][3])
            if n.startswith(("HBarrier", "BigHBarrier")) and max(abs(pi), abs(ro)) > 20.: out.append(("muro militar volcado", n, round(a, 1), round(b, 1), round(max(abs(pi), abs(ro)))))          # una celda de tierra no se tiene en pie en una cuesta así
            if (base_ - h).max() > .16: out.append(("muro militar en el aire", n, round(a, 1), round(b, 1), round(float((base_ - h).max()), 2)))
            elif (h - base_ - max(-B[1] * sc, 0)).min() > .45 * (B[4] - max(B[1], 0)) * sc: out.append(("muro militar enterrado", n, round(a, 1), round(b, 1), round(float((h - base_).min()), 2)))
    return out
