"""Estaciones eléctricas: la subestación de 110 kV, la caseta de barrio y las líneas que las unen.

De las 77 subestaciones de referencia (docs/INSTALACIONES.md): los pórticos van en bloque, pegados de costado cada 13 m y en una, dos o tres filas, todos con el mismo
rumbo; el bloque tiene su propia cerca, ceñida, dentro del recinto; al lado, el edificio de mando, un patio de barras y bobinas con la caseta que da la media tensión, y
el repuesto arrimado a la valla: carretes, un transformador de reserva en su zócalo, un contenedor. La línea de alta llega por la espalda de los pórticos."""
import numpy as np

from . import aerodromo, industria as ind
from .core import CELL, bil, resample, rng, smooth01
from .industria import CONJUNTO, FILAS, OFICIOS, TEMAS, Solar
from .obra import Obra, bear, box, mio, rot, uno

PASO_X, FILA = 13., {"TransformerStation110kV_E_01_simple_v1": 21.6, "TransformerStation110kV_E_01_simple_v2": 26.3}          # cada cuánto se repite un pórtico
VUELO = 3.6                                  # de los pórticos a su cerca
FILAS.update({"carretes": ("carrete", 3, 8, .35, 1, .9, "grava"), "transformadores": ("transformador", 1, 3, 1.7, 1, 1., "hormigón")})


# ---------------------------------------------------------------- lo que hay en cada recinto
def pórticos(S):
    """El bloque de pórticos, todos iguales y con la línea por la espalda; al pie, sus cuadros de mando; delante, el paso del camión que trae el transformador."""
    r, O = S.r, S.O; G = [n for n in FILA if mio(n)]; G = [n for n in G if S.d - 2 * VUELO - 4.4 >= FILA[n] - .3] or G[:1]
    if not G: return None
    n = str(r.choice(G)); p = FILA[n]; nc = int((S.w - 2 * VUELO + .1) // PASO_X); nf = max(int((S.d - 2 * VUELO - 4.4 + .4) // p), 1)
    if nc < 1: return None
    S.puerta(float(r.choice([-1, 1])) * max(S.w / 2 - 6.5, 0.), 6., 4.); O.rodadas.append((S.p(-S.w / 2 + 3.4, 3.4), S.p(S.w / 2 - 3.4, 3.4), 4.)); S.claro((-S.w / 2 + 1.6, 3.2), (S.w / 2 - 1.6, 3.2), 3.6); B = box(n); ya = []; F = S.F; v1 = S.d - VUELO
    for f in range(nf):
        for c in range(nc):
            u = (c - (nc - 1) / 2) * PASO_X; v = v1 - f * p + B[2]; j = S.pon(n, u, v, 180., "pórtico", "recto", centro=False, salvo=ya)          # el pórtico, de cara al fondo
            if j is None: continue
            ya.append(j)
            if f == 0: F["amarres"].append((S.p(u, S.d - VUELO), S.g))
            if f == nf - 1 and mio("ControlBox110kV_E_01"): S.pon("ControlBox110kV_E_01", u + 5.2 * float(r.choice([-1, 1])), v - B[5] - .55, 0., "menudo", "recto", salvo=ya)
    if not ya: return None
    for u in np.arange(-S.w / 2 + 3., S.w / 2 - 2., r.uniform(6., 9.)):          # arriates de armarios contra la cerca
        if r.random() < .4: S.pon("armario de mando", u, S.d - .95, 180., "menudo", "recto")
    F["pórticos"] = F.get("pórticos", 0) + len(ya); return {"abierto": False}


def barras(S):
    """El patio de media tensión: transformadores en su foso, embarrados en tríos, bobinas de onda y la caseta de la que salen las líneas del pueblo."""
    r, O = S.r, S.O; S.puerta(0., 5.5, 5.); n = O.nombre("caseta de barrio"); k = 0
    if n:
        j = S.casa(n, float(r.choice([-1, 1])) * (S.w / 2 - 3.4), S.d - 3.4, 180., aire=.3, borde=.3); k += j is not None
        if j: q = O.Q[j[0]]; S.F.setdefault("salidas", []).append((np.array(q[1:3], float), S.g, "caseta"))
    v = 7.4
    while v < S.d - 3.:
        t = str(r.choice(["tríos", "tríos", "bobinas", "transformadores"] if k else ["tríos", "transformadores"])); d = {"tríos": 3.4, "bobinas": 4.4, "transformadores": 5.4}[t]
        for u in np.arange(-S.w / 2 + 3.4, S.w / 2 - 2.6, {"tríos": 5.2, "bobinas": 5.4, "transformadores": 7.6}[t]):
            if t == "tríos": [mio("TransformerStation110kV_E_01_busbars") and S.pon("TransformerStation110kV_E_01_busbars", u + e, v + d / 2, 0., "poste", "recto") for e in (-1.25, 0., 1.25)]
            else: S.pon("bobina de onda" if t == "bobinas" else "transformador", u, v + d / 2, 0. if t == "bobinas" else 90. * int(r.integers(2)), "servicios", "recto")
        if t == "transformadores": S.era("hormigón", v0=v, v1=min(v + d, S.d), u0=-S.w / 2 + 1., u1=S.w / 2 - 1.)
        v += d + r.uniform(1.6, 2.6); k += 1
    return {"abierto": False}


def mando(S):
    """El edificio de mando, con el aparcamiento de los de turno y los armarios contra la pared."""
    r = S.r; u = float(r.choice([-1, 1])) * (S.w / 2 - 5.); S.puerta(u, 6.5, 8.); N = [n for n in ("TransformerStation_E_01", "TransformerStation_E_02", "TransformerStation_USSR_02") if mio(n)]
    for n in r.permutation(N):
        w, d = S.mide(n) if ind.frente(n) % 180 == 0 else S.mide(n)[::-1]
        if w > S.w - 2. or d > S.d - 5.: continue
        for t in np.linspace(0, 1, 5):
            e = float(np.clip(-np.sign(u) * (S.w / 2 - w / 2 - 1.) * (1 - 2 * t * .5), -S.w / 2 + w / 2 + .8, S.w / 2 - w / 2 - .8)); v = S.d - d / 2 - 1.2
            if S.casa(str(n), e, v, 180.) is not None: return {"abierto": False}
    return None


def reserva(S):
    """El patio de repuesto: un transformador en su zócalo, carretes de cable, un contenedor y la caseta de la brigada."""
    r = S.r; S.puerta(float(r.uniform(-.25, .25)) * S.w, 6.5, 9.)
    if mio("TransformerStand110kV_E_01") and mio("Transformer110kV_E_01"):
        T = S.encaja(8., 6.4, libre=3.)
        if T: T.era("hormigón"); j = T.pon("TransformerStand110kV_E_01", 0., 3.2, 0., "servicios", "recto"); j is not None and r.random() < .75 and T.pon("Transformer110kV_E_01", 0., 3.2, 0., "encima", "recto", cubre=True, dy=.68)
    return {"abierto": False}


TEMAS.update({
    "pórticos": (pórticos, 16, 34, 90, 30, 90, ["bobinas"], {}, ("grava",), ("malla alta", "malla"), 1.),
    "barras": (barras, 16, 24, 40, 20, 60, ["bobinas", "tubo suelto"], {"rincón": 1.}, ("grava",), ("malla alta", "malla"), .7),
    "mando": (mando, 26, 32, 50, 18, 60, ["bobinas", "cajas de madera"], {"coches": 1.2, "rincón": .8, "generador": .6, "jardín": .8, "furgones": .6, "carretes": .5, "torre de luz": .4}, ("hormigón", "asfalto"), ("malla", "malla verde"), .5),
    "reserva": (reserva, 16, 28, 50, 16, 60, ["tubo suelto", "bobinas", "cajas grandes"], {"carretes": 2.2, "transformadores": .8, "contenedores chicos": 1., "acopio": 1.6, "caseta": .9, "cubas": .5, "torre de luz": .7, "camiones": .7, "furgones": .6, "compresores": .5}, ("grava", "hormigón"), ("malla", "malla alta"), .42)})
OFICIOS["subestación"] = {"mando": 2., "reserva": 1.6, "barras": 1.}


# ---------------------------------------------------------------- el recinto
def proyecta(r, talla, partido=None):
    """Una subestación en ejes propios: puerta en el origen, z hacia dentro. talla: 0 pequeña (1 a 3 pórticos), 1 mediana (4 a 8), 2 grande (9 a 18)."""
    b = 5.2; q = partido or str(r.choice(["frontal", "lateral"] if talla else ["frontal", "frontal", "lateral"])); n = str(r.choice([k for k in FILA if mio(k)] or list(FILA))); fila = FILA[n]
    nc, nf = [(int(r.integers(2, 4)), 1), (int(r.integers(2, 5)), 2), (int(r.integers(4, 6)), int(r.integers(2, 4)))][talla]; wb, db = nc * PASO_X + 2 * VUELO, nf * fila + 2 * VUELO + 4.4; N = []; dos = talla == 2 and r.random() < .5
    if q == "frontal":                                         # la calle de servicio cruza de lado a lado: delante mando y reserva, detrás los pórticos y las barras
        d1 = float(r.uniform(21., 27.)); zc = d1 + b; wx = float(r.uniform(18., 26.)) if talla else (float(r.uniform(16., 20.)) if r.random() < .5 else 0.); W_ = max(wb + wx, 2 * b + 27. + 17.); wx = W_ - wb; wx = wx if wx >= 16. else 0.; wb = W_ - wx; D = zc + b + db; s = 1. if r.random() < .5 else -1.; li = float(r.uniform(27., max(27.5, W_ - 2 * b - 16.))); li = li if s > 0 else W_ - 2 * b - li; xa = -(li + b); xb = W_ + xa
        N.append(("mando" if s > 0 else "reserva", np.array([-b - li / 2, d1]), 180., li, d1)); N.append(("reserva" if s > 0 else "mando", np.array([b + (xb - b) / 2, d1]), 180., xb - b, d1)); z0 = zc + b; e = 1. if r.random() < .5 else -1.; xm = xa + wb if e > 0 else xb - wb; N.append(("pórticos", np.array([(xa + xm) / 2 if e > 0 else (xb + xm) / 2, z0]), 0., wb, db))
        if wx: N.append(("barras", np.array([(xm + xb) / 2 if e > 0 else (xa + xm) / 2, z0]), 0., wx, db if db < 60 else db))
        V = [((0., 0.), (0., zc)), ((xa + 4.5, zc), (xb - 4.5, zc))]; cabos = [((xa, zc - b), (xa, zc + b), 0.), ((xb, zc - b), (xb, zc + b), 0.)]
    else:                                                      # la calle entra de frente: a un lado los pórticos, al otro todo lo demás
        L = max(wb, 46. if talla else 36.); wb = L; do = float(r.uniform(24., 32.)); s = 1. if r.random() < .5 else -1.; D = L; lm = float(r.uniform(27., min(34., L - 16.5))) if L >= 44 else L; N.append(("pórticos", np.array([-s * b, D / 2]), 270. if s > 0 else 90., wb, db)); xa, xb = (-b - db, b + do) if s > 0 else (-b - do, b + db)
        P2 = [("mando", lm)] + ([("reserva" if r.random() < .5 or L - lm < 20 else "barras", L - lm)] if L - lm >= 16. else []); P2 = P2 if P2[-1][1] + sum(v for _, v in P2[:-1]) >= L - .1 else [("mando", L)]; z = 0.
        for t, w in P2: N.append((t, np.array([s * b, z + w / 2]), 90. if s > 0 else 270., w, do)); z += w
        V = [((0., 0.), (0., D - 4.5))]; cabos = [((-b, D), (b, D), 0.)]
    P = np.array([[xa, 0.], [xb, 0.], [xb, D], [xa, D]]); O = Obra(r, "civil"); F = {"r": r, "obra": O, "P": P, "contorno": P.copy(), "zona": P.copy(), "bando": "civil", "clase": "subestación", "partido": q, "talla": talla, "vocación": "energía", "modo": "factoría", "b": b, "U": 8.6, "claros": np.array([[0., 4., 0., 1., 8., 4.]]), "solares": [], "pretiles": [], "arboles": [], "cabos": [((-b, 0.), (b, 0.), 8.6), *cabos], "pav": [], "líneas": [], "números": [], "fila": [], "alveolos": [], "helis": [], "torres": [], "gasto": float(r.beta(2, 4)), "berma": str(r.choice(["grava", "hierba"])), "abiertos": (), "amarres": [], "salidas": [], "relevo": ["reserva", "barras"]}
    k = [e for e in ("paneles", "malla alta", "malla") if O.piezas_muro(e)]; F["estilo"] = str(r.choice(k)); F["viales"] = [{"Q": np.array(v, float), "kind": "asfalto", "w": 8.} for v in V]
    ind.puerta(F); ind.instala(r, F, N); ind.cercas(F); ind.finales(F); ind.farolas(F); ind.acera(F); ind.remata(F); return F


def limpia(F): return F is not None and not F["obra"].rendijas() and not F["obra"].huecos and F.get("pórticos", 0) > 0 and any(S.tema == "mando" for S in F["solares"])


# ---------------------------------------------------------------- sitio
def decide(W, r):
    """Cuántas subestaciones y de qué talla: depende de lo que haya que alimentar."""
    q = str(getattr(W.cfg, "electricidad", "auto") or "auto"); km2 = float((W.H > 1).mean()) * (W.cfg.size / 1000) ** 2; T = {"pequeña": 0, "mediana": 1, "grande": 2}
    if q in ("no", "0"): return []
    if q in T: return [T[q]]
    p = {"urbano": .95, "templado": .72, "artico": .6, "costero": .5, "mediterraneo": .6, "montana": .45, "arido": .5, "tropical": .32, "sabana": .36}.get(W.cfg.entorno, .6)
    if q == "auto" and (km2 < 3. or r.random() > p): return []
    n = 1 + int(km2 > 22. and r.random() < .55) + int(km2 > 60. and r.random() < .6); w = np.array([.55, .4, .05] if km2 < 8. else [.28, .47, .25]); w = w * ([.4, 1., 1.9] if W.cfg.entorno == "urbano" else [1., 1., 1.]); return sorted((int(r.choice(3, p=w / w.sum())) for _ in range(n)), reverse=True)


def trazar(W):
    """Las subestaciones, a las afueras y en llano, con la puerta hacia el pueblo y la espalda libre para la línea."""
    r = rng(W.cfg, "electricidad"); W.log["electricidad"] = []; pedido = str(getattr(W.cfg, "electricidad", "auto") or "auto") != "auto"
    with ind.paquetes(W):
        for t in decide(W, r):
            hecho = False; G = ind.malla(W)
            for i in range(5):
                F = next((F for F in (proyecta(r, max(t - i // 2, 0)) for _ in range(6)) if limpia(F)), None)
                if F is None: continue
                Q = []
                for s, a, g, E in ind.busca(W, F["P"], G, r, (70., 520.))[:7]: o, k, me, pe = ind.rasante(W, g + F["P"] @ rot(a).T); Q.append((pe + 1.4 * me - .7 * s, len(Q), a, g, o, k, pe))
                Q = [q for q in sorted(Q, key=lambda q: q[:2]) if q[6] < (9. if pedido else 6.)]
                if not Q: continue
                _, _, a, g, o, k, pe = Q[0]; ind.asienta(W, F, a, g, o, k, "subestación", 26.); W.log["electricidad"].append({"talla": F["talla"], "partido": F["partido"], "pórticos": F["pórticos"], "recintos": [str(S.tema) for S in F["solares"]], "desmonte": F["desmonte"], "máx": round(pe, 1)}); hecho = True; break
            if not hecho: W.log["electricidad"].append("sin sitio")


# ---------------------------------------------------------------- las líneas
LINEA = {  # poste: cuánto vano, dónde van los hilos (x, y)
    "PowerLine_EHV_01_pole": (128., ((-3.35, 16.5), (-2.54, 20.06), (-2.55, 12.98), (3.35, 16.5), (2.54, 20.06), (2.55, 12.98))),
    "PowerLine_HV_02_pole": (76., ((-2.22, 11.86), (-1.69, 14.59), (-1.69, 9.13), (2.22, 11.86), (1.69, 14.59), (1.69, 9.13))),
    "PowerLine_HV_01_pole": (45., ((-1.35, 9.15), (.06, 9.15), (1.45, 9.15)))}
PORTICO, CASETA = ((-3.5, 10.15), (.1, 10.15), (3.52, 10.15)), ((-.9, 5., 2.35), (0., 5., 2.35), (.9, 5., 2.35))          # (de lado, altura y, si no cae en el eje, hacia delante): la altura cuenta desde el suelo del eje
C_ = 16.                                     # celda en la que se busca el corredor
TRAMO = 2.9                                  # hasta cuántos vanos salva un hilo sin apoyo (un barranco, un río); más allá no hay línea
LUZ = 5.                                     # metros que deja libres sobre el suelo el hilo más bajo


def _terreno(W, S, propia):
    """Por dónde no quiere pasar una línea: encima de las casas, dentro de un pueblo, sobre una base ni mar adentro."""
    from scipy import ndimage as nd
    from .militar import mancha
    k = int(C_ / CELL); H = W.H[::k, ::k]; n = H.shape[0]; z, x = np.mgrid[:n, :n] * C_; d = (nd.distance_transform_edt(S.occ == 0) * CELL)[::k, ::k]; C = 1. + 9. * (d < 20.) + 11. * (H < .3); gz, gx = np.gradient(nd.gaussian_filter(W.H, 4)[::k, ::k], C_); C += 3. * smooth01((np.hypot(gx, gz) - .4) / .3)
    agua = H < .3; C += 90. * (agua & (nd.distance_transform_edt(agua) * C_ > 130.))                 # un río se cruza; un brazo de mar, no
    for N in W.nuclei: C += 7. * (np.hypot(x - N["p"][0], z - N["p"][1]) < N["r"] * 1.05)
    for F in getattr(W, "reservas", []): C += (160. if F is not propia else 60.) * mancha(W, F["todo"], 140. if F.get("kind") == "aeródromo" else 14.)[::k, ::k]
    return C


def _corredor(C, a, b=None, r=None, veto=()):
    """El camino más barato de a hasta b (un punto) o hasta el borde del mapa. Pocos quiebros. Devuelve (coste, vértices) o None."""
    import cv2
    from skimage.graph import MCP_Geometric
    n = C.shape[0]; ij = lambda p: (int(np.clip(round(p[1] / C_), 0, n - 1)), int(np.clip(round(p[0] / C_), 0, n - 1))); m = MCP_Geometric(C); D, _ = m.find_costs([ij(a)])
    if b is not None: e = ij(b)
    else:
        L = {"o": D[:, 0], "e": D[:, -1], "s": D[0], "n": D[-1]}; T = sorted((float(v[4:-4].min()) * float(r.uniform(.8, 1.3)), k, int(v[4:-4].argmin()) + 4) for k, v in L.items() if k not in veto)
        if not T: return None
        _, k, i = T[0]; e = {"o": (i, 0), "e": (i, n - 1), "s": (0, i), "n": (n - 1, i)}[k]
    q = np.array(m.traceback(e), np.int32)
    if len(q) < 2: return float(D[e]), np.array([a, b if b is not None else a], float), "?"
    v = cv2.approxPolyDP(q[:, None, ::-1].astype(np.int32), 2.4, False)[:, 0].astype(float) * C_; v[0] = a
    if b is not None: v[-1] = b
    return float(D[e]), v, (k if b is None else "")


def _postes(W, S, n, V, r, fin=False):
    """Reparte los postes de una línea por sus vértices: vano parejo, y cada uno donde no estorbe. [(punto, rumbo)]"""
    vano = LINEA[n][0]; out = []; V = np.asarray(V, float); cabe = lambda p, g, m=34.: not ((p < 6) | (p > W.cfg.size - 6)).any() and float(bil(W.H, p[None])[0]) >= .5 and S.ok(n, *p, g, road=2.6, m=.5, slope=m) is not None; u = [uno(b - a) for a, b in zip(V, V[1:]) if np.linalg.norm(b - a) > 1.]
    for i, (a, b) in enumerate(zip(V, V[1:])):
        L = float(np.linalg.norm(b - a))
        if L < 1.: continue
        t = (b - a) / L; k = max(int(round(L / vano)), 1)
        for j in range(0 if i == 0 else 1, k + (1 if fin or i < len(V) - 2 else 0)):
            g = bear(t if 0 < j < k else uno(t + (u[i - 1] if j == 0 and i else u[i + 1] if j == k and i < len(u) - 1 else t))); c = None
            for d in (0., 6., -6., 12., -12., 18., -18., 26., -26.):
                p = a + t * (L * j / k + d)
                if cabe(p, g): c = p; break
            if c is not None and (not out or np.linalg.norm(c - out[-1][0]) > vano * .45): out.append((c, g))
    return _apoya(W, n, out, cabe)


def _luz(W, n, a, b):
    """Lo más cerca que pasa del suelo el hilo más bajo entre dos postes, y a qué altura del vano."""
    y = min(q[1] for q in LINEA[n][1]); t = np.linspace(.08, .92, max(int(np.linalg.norm(b - a) / 6.), 5)); h = bil(W.H, a + (b - a) * t[:, None]); e = bil(W.H, np.array([a, b])) + y; d = e[0] + (e[1] - e[0]) * t - np.maximum(h, 0.); i = int(d.argmin())
    return float(d[i]), float(t[i])


def _apoya(W, n, T, cabe):
    """Un poste más donde el hilo rozaría la loma o el vano se queda largo, algo apartado de la recta si en ella no hay sitio."""
    vano = LINEA[n][0]; i = 0; T = list(T)
    while i < len(T) - 1:
        (a, ga), (b, gb) = T[i], T[i + 1]; L = float(np.linalg.norm(b - a)); d, u = _luz(W, n, a, b); c = None
        if L > vano * .7 and (d < LUZ or L > vano * 1.55):
            t = (b - a) / L; l = np.array([t[1], -t[0]]); g = bear(t); o = u if d < LUZ else .5; P = [(abs(x - o) * L + 1.6 * abs(y), a + t * x * L + l * y) for x in np.arange(.14, .87, .06) for y in (0., 7., -7., 14., -14., 22., -22.) if min(x, 1. - x) * L > vano * .3]
            for m in (34., 42.):
                c = next((p for _, p in sorted(P, key=lambda q: q[0]) if cabe(p, g, m) and (d >= LUZ or min(_luz(W, n, a, p)[0], _luz(W, n, p, b)[0]) > d + .5)), None)
                if c is not None: break
        if c is None or len(T) > 400: i += 1
        else: T.insert(i + 1, (c, g))
    return T


def _entera(W, n, T):
    """¿Hay apoyo para el hilo de punta a punta?"""
    return all(np.linalg.norm(b[0] - a[0]) <= LINEA[n][0] * TRAMO and _luz(W, n, a[0], b[0])[0] > 1.5 for a, b in zip(T, T[1:]))


def _hilo(W, a, ga, A, b, gb, B, m="alta"):
    """Un vano: los hilos salen de los puntos A (ejes del poste a) y mueren en los B, sin cruzarse."""
    f = lambda p, g, Q: [(np.array([np.cos(np.radians(g)), -np.sin(np.radians(g))]) * x + np.array([np.sin(np.radians(g)), np.cos(np.radians(g))]) * (z[0] if z else 0.), y) for x, y, *z in Q]; P, Q = f(a, ga, A), f(b, gb, B); v = uno(np.asarray(b, float) - a); l = np.array([v[1], -v[0]]); P, Q = sorted(P, key=lambda q: (round(float(q[0] @ l), 1), q[1])), sorted(Q, key=lambda q: (round(float(q[0] @ l), 1), q[1])); n = max(len(P), len(Q)); P = [P[i * len(P) // n] for i in range(n)]; Q = [Q[i * len(Q) // n] for i in range(n)]
    W.hilos.append((np.asarray(a, float), np.asarray(b, float), [(p[0], p[1], q[0], q[1]) for p, q in zip(P, Q)], m))


def sin_poste(W):
    """Los vanos que ningún hilo salva o que rozan el suelo: [(índice, metros, luz)]. No debería haber ninguno."""
    out = []; tope = max(v for v, _ in LINEA.values()) * TRAMO
    for i, (a, b, Q, m) in enumerate(getattr(W, "hilos", [])):
        L = float(np.linalg.norm(b - a)); y0, y1 = min(q[1] for q in Q), min(q[3] for q in Q); t = np.linspace(.08, .92, max(int(L / 6.), 5)); e = bil(W.H, np.array([a, b])); d = float((e[0] + y0 + (e[1] + y1 - e[0] - y0) * t - np.maximum(bil(W.H, a + (b - a) * t[:, None]), 0.)).min())
        if L > tope + 1. or d < .5: out.append((i, L, d))
    return out


def recoge(W):
    """Quita los hilos que se han quedado sin apoyo."""
    no = {i for i, *_ in sin_poste(W)}; W.hilos = [h for i, h in enumerate(getattr(W, "hilos", [])) if i not in no]; return len(no)


def _linea(W, S, n, T, capa="Tendido"):
    for p, g in T: S.spot(capa, n, *p, g, road=1.5, tilt=False, slope=40.)
    for (a, ga), (b, gb) in zip(T, T[1:]): _hilo(W, a, ga, LINEA[n][1], b, gb, LINEA[n][1])


def tiende(W):
    """Todas las líneas que faltan: la alta desde el borde del mapa hasta cada subestación, la media de allí a los pueblos, y en cada barrio su caseta. En un mapa sin subestación, a veces, una línea de paso."""
    S = W.site; r = rng(W.cfg, "tendido"); W.hilos = []; L = W.log["líneas"] = {"alta": 0, "media": 0, "casetas": 0}; F_ = [F for F in getattr(W, "reservas", []) if F.get("kind") == "subestación"]; usado = set(); q = str(getattr(W.cfg, "electricidad", "auto") or "auto")
    if q in ("no", "0"): return
    for F in F_:
        C = _terreno(W, S, F); R = rot(F["a"]); M = lambda p: F["g"] + R @ np.asarray(p, float); A = [(M(p), (F["a"] + g) % 360) for p, g in F["amarres"]]; libres = list(range(len(A))); n = "PowerLine_EHV_01_pole"
        for _ in range(1 + (F["talla"] > 0 and len(A) > 3 and r.random() < .7)):          # alta: entra por la espalda, dos ternas a dos pórticos vecinos
            if not libres: break
            J = libres[:2]; e = np.mean([A[j][0] for j in J], 0); d = rot(A[J[0]][1])[:, 1]; s = e + d * float(r.uniform(38., 52.)); T = []; no = set(usado)
            while ((s > 20) & (s < W.cfg.size - 20)).all() and len(no) < 4:                    # si por ese lado no hay dónde apoyarla, viene por otro
                c = _corredor(C, s, None, r, no)
                if c is None or c[0] > 1500.: break
                T = _postes(W, S, n, c[1], r)
                if T and np.linalg.norm(T[0][0] - e) <= 170. and _entera(W, n, T): break
                no.add(c[2]); T = []
            if not T: break
            usado.add(c[2]); _linea(W, S, n, T); L["alta"] += len(T); h = LINEA[n][1]; lado = lambda k: rot(T[0][1])[:, 0] * k; O_ = sorted(J, key=lambda j: float((A[j][0] - e) @ lado(1.))); T0 = T[0]
            for j, w in zip(O_ if len(O_) > 1 else O_ * 2, (h[:3], h[3:])): _hilo(W, A[j][0], A[j][1], PORTICO, T0[0], T0[1], w)
            libres = [j for j in libres if j not in J]
        P = np.array([[q[1], q[2], q[3]] for q in W.items.get("Tendido", []) if q[0] == "PowerLine_HV_01_pole"]).reshape(-1, 3); sal = [(M(p), (F["a"] + g) % 360, CASETA) for p, g, _ in F["salidas"]] + [(*A[j], PORTICO) for j in libres[::-1]]; n = "PowerLine_HV_02_pole"
        if not sal and A: sal = [(*A[-1], PORTICO)]
        N = sorted(W.nuclei, key=lambda N: np.linalg.norm(N["p"] - F["g"]) - N["r"] - .1 * N["size"])[:1 + F["talla"] + int(r.random() < .5)]; k = 0
        for N_ in N:                                           # media: del embarrado al primer poste de cada pueblo
            if not len(P) or not sal: break
            m = P[np.linalg.norm(P[:, :2] - N_["p"], axis=1) < N_["r"] * 1.7 + 60.]
            if not len(m): continue
            p, g, w = sal[k % len(sal)]; s = p + rot(g)[:, 1] * (13. + 9. * (k // len(sal)))
            if not ((s > 12) & (s < W.cfg.size - 12)).all(): continue
            j = int(np.argmin(np.linalg.norm(m[:, :2] - s, axis=1))); fin = m[j]; c = _corredor(C, s, fin[:2])
            if c is None or np.linalg.norm(np.diff(c[1], axis=0), axis=1).sum() > 2600.: continue
            T = _postes(W, S, n, c[1], r)
            while T and np.linalg.norm(T[-1][0] - fin[:2]) < 22.: T.pop()
            if not T or np.linalg.norm(T[0][0] - p) > 100. or not _entera(W, n, T): continue
            _linea(W, S, n, T); _hilo(W, p, g, w, T[0][0], T[0][1], LINEA[n][1]); _hilo(W, T[-1][0], T[-1][1], LINEA[n][1], fin[:2], fin[2], LINEA["PowerLine_HV_01_pole"][1]); L["media"] += len(T); k += 1
    if not F_ and q == "auto" and W.cfg.entorno not in ("tropical", "sabana") and float((W.H > 1).mean()) > .55 and r.random() < .42:          # la línea que solo pasa
        C = _terreno(W, S, None); z = W.cfg.size; e = {"o": (0., 1.), "s": (1., 0.)}[str(r.choice(["o", "s"]))]; t = r.uniform(.12, .88) * z; a = np.array([20., t] if e[0] == 0. else [t, 20.])
        if float(bil(W.H, a[None])[0]) > 1.:
            c = _corredor(C, a, None, r, ("o", "s"))
            T = _postes(W, S, "PowerLine_EHV_01_pole", c[1], r) if c and c[0] < 1800. else []
            if len(T) > 2 and _entera(W, "PowerLine_EHV_01_pole", T): _linea(W, S, "PowerLine_EHV_01_pole", T); L["alta"] += len(T); L["de paso"] = True
    casetas(W, S, r)


def casetas(W, S, r):
    """La caseta de transformación de cada barrio: junto a un poste de la línea que lo cruza, con los aisladores hacia él y la puerta al otro lado."""
    N = [n for n in ("TransformerSubstation_01", "TransformerSubstation_01_white") if mio(n)]; Q = [(np.array([q[1], q[2]]), q[3]) for q in W.items.get("Tendido", []) if q[0] == "PowerLine_HV_01_pole"]; ya = []
    if not N: return
    n = str(r.choice(N))                                       # la compañía las pinta todas igual
    for c in np.argsort([-M["size"] for M in W.nuclei]):
        M = W.nuclei[c]; tope = 1 + int(M["size"] > 28) + int(M["size"] > 70) + int(M["size"] > 140); k = 0
        for i in r.permutation(len(Q)):
            p, g = Q[i]
            if k >= tope: break
            if np.linalg.norm(p - M["p"]) > M["r"] * 1.35 + 20. or ya and min(np.linalg.norm(p - q) for q in ya) < 120.: continue
            t = rot(g)[:, 1]; m = rot(g)[:, 0]; hecho = False
            for s in r.permutation([-1., 1.]):
                for l in (6., 8., 10.5):
                    for o in (0., 1.8, -1.8, 3.4, -3.4):
                        q = p + t * s * l + m * o; y = bear(t * s)
                        if S.ok(n, *q, y, road=1.3, m=.5, slope=9.) is None: continue
                        S.spot("Electricidad", n, *q, y, road=1.2, tilt=False); W.firmes.append((np.array([q + rot(y) @ np.array(v) for v in ((-3., -3.2), (3., -3.2), (3., 3.6), (-3., 3.6))]), "grava")) if hasattr(W, "firmes") else None
                        _hilo(W, q, (y + 180) % 360, CASETA, p, g, LINEA["PowerLine_HV_01_pole"][1], "baja"); ya.append(q); k += 1; hecho = True; break
                    if hecho: break
                if hecho: break
    W.log["líneas"]["casetas"] = len(ya)
