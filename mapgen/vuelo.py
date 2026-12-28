"""Cómo se compone un aeródromo. No hay un esquema con variantes: hay doce plantas distintas, cada una sacada de cómo resolvieron el problema
los aeródromos de referencia, y tres maneras de colocar los servicios respecto a ellas.

  fila          hangares en línea sobre una plataforma rectangular y rodaje paralelo a la pista            (Fallujah, Worthy)
  islas         el rodaje es la propia plataforma, ancha y larga; entre ella y la pista, islas de hierba    (Kunar)
  dispersa      plataforma mínima y un camino de rodaje quebrado que se mete entre refugios a los dos lados (Zimnitrita, el grande)
  cruzada       segunda pista que corta a la primera; la plataforma queda en la cuña                        (Zimnitrita, el de las dos pistas)
  ramal         sin rodaje paralelo: una sola calle en ese desde la pista hasta una plataforma apartada     (Anizay, Mogadiscio)
  dos orillas   una segunda plataforma, más pequeña, al otro lado de la pista                               (Bérgamo, Chernarus)
  horquilla     un rodaje tan ancho como la pista, unido a ella por un solo extremo                         (Zagoria)
  lazo          un anillo poligonal de rodaje en una punta, con apartaderos alrededor                       (Serhiivka)
  central, cabeza, apartada, paseo   las cuatro de las pistas de avanzada                                   (Congo, Gogland, Texas, Zimnitrita)

Ejes de la fachada (Marco V): x a lo largo de los hangares, +z hacia la pista. Los servicios se colocan de frente a la puerta, sesgados o
de costado: el proyecto entero gira con ellos y la puerta sigue estando en el origen."""
import cv2
import numpy as np
from scipy import ndimage as nd
from skimage.graph import route_through_array

from .obra import mio, rot, bear

COMPOSICIONES = {
    "base": {"fila": .16, "islas": .16, "dispersa": .22, "cruzada": .14, "dos orillas": .14, "horquilla": .06, "lazo": .12},
    "aeródromo": {"fila": .12, "islas": .13, "dispersa": .08, "ramal": .22, "dos orillas": .1, "horquilla": .13, "lazo": .12, "cruzada": .1},
    "pista": {"central": .22, "cabeza": .28, "apartada": .28, "paseo": .22}}
PLANTAS = {"frontal": .34, "sesgada": .2, "costado": .28, "escalón": .18}


class Marco:
    """Ejes propios de una parte del conjunto: un origen y un rumbo; +z es su frente."""
    def __init__(s, o, g): s.o, s.g, s.R = np.asarray(o, float), float(g), rot(g)
    def __call__(s, x, z=None): return s.o + np.asarray(x if z is None else [x, z], float) @ s.R.T
    def a(s, p): return (np.asarray(p, float) - s.o) @ s.R


def arco(P, R=22., paso=4.):
    """Quebrada con las esquinas en arco: por donde de verdad gira un avión o un camión."""
    P = [np.asarray(p, float) for p in P]; out = [P[0]]
    for a, b, c in zip(P, P[1:], P[2:]):
        u, v = b - a, c - b; lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        if lu < 1e-6 or lv < 1e-6: continue
        d = min(R, lu * .48, lv * .48); p, q = b - u / lu * d, b + v / lv * d; n = max(3, int(d * 1.6 / paso)); t = np.linspace(0, 1, n)[:, None]; out += list((1 - t) ** 2 * p + 2 * t * (1 - t) * b + t ** 2 * q)
    return np.array(out + [P[-1]])


uno = lambda v: np.asarray(v, float) / max(float(np.linalg.norm(v)), 1e-9)


class Vuelo:
    """La zona de vuelo que se va dibujando: pavimentos, líneas, plataformas, refugios y lo que todo ello ocupa."""
    def __init__(s, r, V, w, tw, tierra, duro):
        s.r, s.V, s.w, s.tw, s.tierra, s.duro = r, V, w, tw, tierra, duro; s.pav, s.guia, s.pistas, s.plats, s.esperas, s.sitios, s.cajas, s.rodajes, s.fila, s.oblicua, s.polvorín = [], [], [], [], [], [], [], [], [], False, None

    def pista(s, a, b, w=None, tierra=None):
        """Pista entre dos puntos de los ejes de la fachada."""
        w = w or s.w; tierra = s.tierra if tierra is None else tierra; A, B = s.V(a), s.V(b); u = uno(B - A); n = np.array([-u[1], u[0]]); L = float(np.linalg.norm(B - A)); s.pistas.append({"a": A, "b": B, "u": u, "n": n, "L": L, "w": w, "tierra": tierra, "M": Marco(A, float(np.degrees(np.arctan2(-u[1], u[0]))))})
        s.pav.append(("tierra" if tierra else f"RG_Runway_{w:.0f}m", np.array([A, B]), w)); e, f = s.r.uniform(34, 50, 2); h = w / 2 + s.r.uniform(24, 33); s.cajas.append(("poli", np.array([A - u * e - n * h, B + u * f - n * h, B + u * f + n * h, A - u * e + n * h]), 0.)); s.oblicua |= abs((np.degrees(np.arctan2(u[1], u[0])) + 1) % 90 - 1) > .5

    def rodaje(s, Q, w=None, ini=None, fin=None, R=None, guia=True, m=13.):
        """Calle de rodaje. ini y fin: pista a la que da ese cabo (su índice), donde se espera permiso y la línea amarilla entra hasta el eje."""
        w = w or s.tw; Q = [s.V(q) for q in Q]; G0, G1 = [], []
        for e, i in ((0, ini), (-1, fin)):
            if i is None: continue
            p = s.pistas[i]; u = uno(Q[e] - Q[1 if e == 0 else -2]); c = abs(float(u @ p["u"])); f = abs(float(u @ p["n"])); s.esperas.append((Q[e] - u * (15. + 9. * c), float(bear(u)), w)); x = Q[e] + u * (p["w"] / 2) / max(f, .4); (G0 if e == 0 else G1).append(x); Q[e] = Q[e] + u * (.5 + w / 2 * c / max(f, .4))
        C = arco(Q, R or (26. if w > 12 else 17.)); s.pav.append(("tierra" if s.tierra else f"RG_Runway_{w:.0f}m", C, w)); s.rodajes.append((C, w)); s.cajas.append(("línea", C, w / 2 + m)); d = np.diff(C, axis=0); s.oblicua |= bool(any(abs((np.degrees(np.arctan2(v[1], v[0])) + 6) % 90 - 6) > 12 and np.linalg.norm(v) > 30 for v in d))
        if guia: s.guia.append(np.vstack([*[g[None] for g in G0], C, *[g[None] for g in G1]]))
        return C

    def franja(s, a, b, D):
        """Plataforma corrida: pavimento ancho con su eje entre dos puntos."""
        s.pav.append(("tierra" if s.tierra else f"RG_Runway_{60 if D > 50 else 40 if D > 26 else 20}m", np.array([s.V(a), s.V(b)]), D)); s.cajas.append(("línea", np.array([s.V(a), s.V(b)]), D / 2 + 12.))

    def plat(s, x0, x1, z0, D, giro=0., conex=(), pinta=True):
        """Plataforma de estacionamiento; giro=180 si mira a la pista desde la otra orilla."""
        M = Marco(s.V((x0 + x1) / 2, z0), s.V.g + giro); L = x1 - x0; sg = 1. if giro == 0 else -1.; s.plats.append({"M": M, "L": L, "D": D, "conex": [sg * (x - (x0 + x1) / 2) for x in conex]})
        if pinta: z = z0 + sg * D / 2; s.franja((x0, z), (x1, z), D)
        return M

    def sitio(s, c, g, t):
        """Refugio (o revellín, si no hay hormigón) con la boca en c mirando a g y su ramal hasta t metros por delante."""
        M = Marco(s.V(c), s.V.g + g); Q = np.array([[-24, 3], [26, 3], [26, -56], [-24, -56.]]) if s.duro else np.array([[-22, 2], [22, 2], [22, -38], [-22, -38.]]); C = M(Q); p, g_, c_ = ("RG_Runway_20m", np.array([M(0, -4. if s.duro else -30.), M(0, t)]), 20.), np.array([M(0, -14.), M(0, t)]), ("poli", C, 13.); s.sitios.append({"M": M, "C": C, "suyo": (p, g_, c_)}); s.pav.append(p); s.guia.append(g_); s.cajas.append(c_); s.oblicua = True

    def depura(s):
        """Un refugio que pisa un rodaje, una plataforma, un edificio u otro refugio no se construye."""
        bien = []
        for q in s.sitios:
            A = q["C"].astype(np.float32); d = lambda p: cv2.pointPolygonTest(A, (float(p[0]), float(p[1])), True); otros = [(p, w) for _, p, w in s.pav if not any(p is o["suyo"][0][1] for o in s.sitios)]
            mal = any(d(a + (b - a) * u) > -(w / 2 + 2.) for p, w in otros for a, b in zip(p, p[1:]) for u in np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 4)))) or any(d(f["c"]) > -(max(f["w"], f["d"]) / 2 + 3.) for f in s.fila) or any(d(p) > -3. or cv2.pointPolygonTest(o["C"].astype(np.float32), (float(x[0]), float(x[1])), True) > -3. for o in bien for p, x in zip(o["C"], q["C"])) or s.polvorín is not None and d(s.polvorín.o) > -30.
            if not mal: bien.append(q); continue
            p, g, c = q["suyo"]; s.pav = [x for x in s.pav if x is not p]; s.guia = [x for x in s.guia if x is not g]; s.cajas = [x for x in s.cajas if x is not c]
        s.sitios = bien

    @property
    def hondo(s): return 56. if s.duro else 38.
    @property
    def paso(s): return 68. if s.duro else 56.


# ---------------------------------------------------------------- las plantas (k: clase, largo, ax, ap, xl, xr, s, hondo de los servicios)
def _coloca(r, k, q, holgura=12.):
    """Dónde empieza la pista para que los servicios caigan a la altura q de su largo."""
    c = (k["ax"][0] + k["ax"][1]) / 2; return float(np.clip(c - q * k["largo"], k["xr"] + holgura - k["largo"], k["xl"] - holgura))


def _espiga(Z, k, zt, n):
    """Refugios en fila sobre el rodaje, todos con el mismo giro, en el lado donde queda más pista."""
    r, p = Z.r, Z.pistas[0]; x0, x1 = Z.V.a(p["a"])[0], Z.V.a(p["b"])[0]; s = 1 if x1 - k["xr"] > k["xl"] - x0 else -1; e = k["xr"] if s > 0 else k["xl"]; hueco = (x1 - e if s > 0 else e - x0) - 60.; n = int(min(n, (hueco - 20.) // Z.paso))
    if n < 2: return
    g = float(r.choice([-1, 1]) * r.uniform(15, 30)); b = 15. if Z.duro else 12.
    for i in range(n): Z.sitio((e + s * (48. + i * Z.paso), zt - Z.tw / 2 - b - 9.), g, (b + 9. + Z.tw / 2) / np.cos(np.radians(g)))
    fin = e + s * (48. + (n - 1) * Z.paso) + (b + 9. + Z.tw / 2) * np.tan(np.radians(g))
    if r.random() < .6 and hueco > n * Z.paso + 80. and mio("AmmoDump_E_02"): Z.polvorín = Marco(Z.V(e + s * (48. + n * Z.paso + 14.), zt - Z.tw / 2 - 58.), Z.V.g); Z.cajas.append(("poli", Z.polvorín(np.array([[-27, -26], [27, -26], [27, 30], [-27, 30.]])), 10.))
    return s, fin


def fila(Z, k):
    r, (a0, a1), ap, G, hw, ht = Z.r, k["ax"], k["ap"], k["largo"], Z.w / 2, Z.tw / 2; base = k["clase"] == "base"; zt = ap + ht - .4; zr = zt + (r.uniform(78, 92) if base else r.uniform(58, 74)); total = base or r.random() < .45
    x0 = _coloca(r, k, float(r.choice([.5, .33, .67, .2, .8]))); x1 = x0 + G; Z.pista((x0, zr), (x1, zr)); a, b = x0 + ht + 1., x1 - ht - 1.; izq = (a0 + a1) / 2 - x0 > G / 2
    Z.rodaje([(a, zr - hw), (a, zt), (b, zt), (b, zr - hw)] if total else [(a, zr - hw), (a, zt), (a1 - 2., zt)] if izq else [(a0 + 2., zt), (b, zt), (b, zr - hw)], ini=0 if total or izq else None, fin=0 if total or not izq else None)
    C = [float(np.clip((a0 + a1) / 2 + r.uniform(-.25, .25) * (a1 - a0), a0 + 12, a1 - 12))]; C += [x0 + G * f for f in (r.uniform(.22, .3), r.uniform(.7, .78)) if abs(x0 + G * f - C[0]) > 150] if base and G > 900 else []
    for x in C: Z.rodaje([(x, zt), (x, zr - hw)], fin=0)
    Z.plat(a0 - 6., a1 + 6., 0., ap, conex=C[:1]); _espiga(Z, k, zt, int(r.integers(2, 6))) if base else None


def islas(Z, k):
    r, G, hw = Z.r, k["largo"], Z.w / 2; D = 40.; zr = D + r.uniform(48, 64) + hw; L = max(G * r.uniform(.42, .62), k["ax"][1] - k["ax"][0] + 44.); c = (k["ax"][0] + k["ax"][1]) / 2 + r.uniform(-.06, .06) * G; a, b = c - L / 2, c + L / 2; x0 = float(np.clip(c - r.choice([.5, .4, .6, .34, .66]) * G, b + 14. - G, a - 14.)); Z.pista((x0, zr), (x0 + G, zr)); Z.franja((a, D / 2), (b, D / 2), D)
    m = float(np.clip(c + r.uniform(-.16, .16) * L, a + 60, b - 60)); X = [(a + 10., 20.), (m, 40. if Z.w > 30 and r.random() < .6 else 20.), (b - 10., 20.)]; X += [((X[1][0] + X[2][0]) / 2, 20.)] if L > 480 else []
    for x, w in X: Z.rodaje([(x, D - 14.), (x, zr - hw)], w, fin=0, guia=x == m)
    Z.guia.append(np.vstack([Z.V(a + 10., zr), arco([Z.V(a + 10., zr - hw), Z.V(a + 10., 27.), Z.V(b - 10., 27.), Z.V(b - 10., zr - hw)], 20.), Z.V(b - 10., zr)])); H = sorted(q["x"] for q in k["fila"] if q["z"] == "hangar")
    for x in H: Z.guia.append(arco([Z.V(x - 26., 27.), Z.V(x, 27.), Z.V(x, 6.)], 18.))
    lo, hi = k["ax"]; Z.plat(lo - 6., hi + 6., 0., D, conex=[x for x, _ in X] + H, pinta=False); e = _espiga(Z, {**k, "xl": min(k["xl"], a), "xr": max(k["xr"], b)}, D / 2, int(r.integers(2, 4))) if r.random() < (.75 if k["clase"] == "base" else .25) else None
    if e: s, x = e; Z.rodaje([((b if s > 0 else a) - s * 6., D / 2), (x + s * 9., D / 2)], 20.)          # la plataforma se prolonga hasta el último refugio


def dispersa(Z, k):
    r, G, hw, ht, s = Z.r, k["largo"], Z.w / 2, Z.tw / 2, k["s"]; m = lambda Q: [(s * x, z) for x, z in Q]; X1 = (k["ax"][1] if s > 0 else -k["ax"][0]) + 6.; X0 = (k["ax"][0] if s > 0 else -k["ax"][1]) - 6.; XP = k["xr"] if s > 0 else -k["xl"]; b = 15. if Z.duro else 12.; zt = k["ap"] + ht - .4; zl = zt + r.uniform(-8., 22.); hueco = Z.hondo + b + ht; zr = zl + hueco + 28. + hw
    d1, d2 = r.uniform(.45, .95, 2); XL = max(X1 + 62., XP + 48.); libre = G - (XL - X0 + 60.) - (zr - zt) * d1 - (zr - zl) * d2 - 90.; n = int(np.clip((libre // Z.paso) + 1, 1, r.integers(3, 6) if k["clase"] == "base" else r.integers(2, 4))); LL = (n - 1) * Z.paso + 34.
    xi = X0 - 20. - (zr - hw - zt) * d1; xf = XL + LL + 26. + (zr - hw - zl) * d2; q = r.uniform(.25, .75); x0 = xi - 30. - q * max(G - (xf - xi) - 60., 0.); x1 = max(x0 + G, xf + 30.); Z.pista(*(m([(x0, zr), (x1, zr)]) if s > 0 else m([(x1, zr), (x0, zr)]))); t = [(xi, zr - hw), (X0 - 20., zt), (X1 + 16., zt), (XL - 24., zl), (XL + LL + 26., zl), (xf, zr - hw)]; Z.rodaje(m(t), ini=0, fin=0, R=46.)
    if r.random() < .6: c = (X0 + X1) / 2; Z.rodaje(m([(c, zt), (c, zr - hw)]), fin=0)
    g = r.uniform(12, 26) * r.choice([-1, 1]); g2 = g if r.random() < .5 else -g
    for i in range(n):
        x = XL + 8. + i * Z.paso; j = r.uniform(-4, 4); Z.sitio((s * x, zl - ht - b - 9.), g, (b + 9. + ht) / np.cos(np.radians(g)))
        if i < n - (r.random() < .4): Z.sitio((s * (x + Z.paso * .42 + j), zl + ht + b + 7.), 180. + g2, (b + 7. + ht) / np.cos(np.radians(g2)))
    Z.plat(*k["ax_"], 0., k["ap"], conex=())
    if r.random() < .7 and mio("AmmoDump_E_02"): Z.polvorín = Marco(Z.V(s * (XL + LL + 72.), zl - 40.), Z.V.g); Z.cajas.append(("poli", Z.polvorín(np.array([[-27, -26], [27, -26], [27, 30], [-27, 30.]])), 10.))


def cruzada(Z, k):
    r, (a0, a1), ap, G, hw, ht, s = Z.r, k["ax"], k["ap"], k["largo"], Z.w / 2, Z.tw / 2, k["s"]; w2 = 20. if Z.w < 30 or r.random() < .4 else Z.w; zt = ap + ht - .4; zr = zt + r.uniform(66, 90); th = np.radians(r.uniform(46, 68)); XP = k["xr"] if s > 0 else -k["xl"]; X1 = a1 if s > 0 else -a0; X0 = a0 if s > 0 else -a1; cot = 1 / np.tan(th); xc = max(XP + 52. + w2 / 2 / np.sin(th) - zr * cot, X1 + 30.)
    G2 = G * r.uniform(.55, .78); l1 = (zr + k["fondo"] * r.uniform(.3, .92)) / np.sin(th); l2 = max(G2 - l1, 130.); x0 = min(X0 - 60. - r.uniform(0, .25) * G, xc - G * r.uniform(.45, .68)); x1 = max(x0 + G, xc + 150.); D = np.array([s * np.cos(th), -np.sin(th)]); O = np.array([s * xc, zr]); Z.pista(*(((x0, zr), (x1, zr)) if s > 0 else ((-x1, zr), (-x0, zr)))); A, B = O + D * l1, O - D * l2; A, B = (A, B) if A[0] < B[0] else (B, A); Z.pista(A, B, w2)
    e = xc + (zr - zt) * cot; x = x0 + ht + 1.; Q = [(s * x, zr - hw), (s * x, zt), (s * (e - w2 / 2 / np.sin(th)), zt)]; Z.rodaje(Q, ini=0, fin=1); c = float(np.clip((X0 + X1) / 2 + r.uniform(-.2, .2) * (X1 - X0), X0 + 12, X1 - 12)); Z.rodaje([(s * c, zt), (s * c, zr - hw)], fin=0); Z.plat(*k["ax_"], 0., ap, conex=[s * c])


def ramal(Z, k):
    r, G, hw, s = Z.r, k["largo"], Z.w / 2, k["s"]; ap = k["ap"]; zr = ap + r.uniform(92, 158) + hw; X = [s * x for x in k["ax_"]]; e = max(X); c = r.uniform(min(X) + 14., e - 14.); u = c + r.uniform(50, 150); x0 = float(np.clip((c + u) / 2 - r.uniform(.25, .75) * G, u + 60. - G, c - 80.)); P = [(s * x0, zr), (s * (x0 + G), zr)]; Z.pista(*(P if s > 0 else P[::-1])); z1 = ap + r.uniform(14, 30); z2 = zr - hw - r.uniform(22, 40)
    Z.rodaje([(s * c, ap - 6.), (s * c, z1), (s * u, z2), (s * u, zr - hw)], fin=0, R=40.); Z.plat(*k["ax_"], 0., ap, conex=[s * c])
    if r.random() < .75:                                       # los helicópteros no necesitan pista: posaderos sueltos al borde del ramal
        n = int(r.integers(2, 5)); xh = c - r.uniform(34, 46); Z.helis = [Z.V(s * (xh - i * 27.), ap + 26.) for i in range(n) if xh - i * 27. > min(X) - 90.]; Z.cajas += [("línea", np.array([p, p + .1]), 25.) for p in Z.helis]


def orillas(Z, k):
    fila(Z, {**k, "clase": "aeródromo"}); r, p = Z.r, Z.pistas[0]; x0, zr = Z.V.a(p["a"]); G = p["L"]; hw, ht = Z.w / 2, Z.tw / 2; n = int(r.integers(1, 4)) if k["clase"] == "base" else int(r.integers(1, 3)); L = {1: 78., 2: 112., 3: 150.}[n]; c0 = (k["ax"][0] + k["ax"][1]) / 2; Q = [x for x in (x0 + G * f for f in (.2, .3, .5, .7, .8)) if L / 2 + 30 < x - x0 < G - L / 2 - 30 and abs(x - c0) > 110.] or [x0 + G / 2]; c = float(r.choice(Q)) + r.uniform(-12, 12); z0 = zr + hw + r.uniform(40, 58); D = 40.
    Z.rodaje([(c + (L / 2 - 16.) * k["s"], z0 + 6.), (c + (L / 2 - 16.) * k["s"], zr + hw)], fin=0); M = Z.plat(c - L / 2, c + L / 2, z0 + D, D, giro=180., conex=[c + (L / 2 - 16.) * k["s"]]); H = [("Hangar_01", 0.)] + ([("Hangar", 180.)] if mio("Hangar") else []); n_, g = H[int(r.random() < .5) if len(H) > 1 else 0]; from .obra import box; B = box(n_); w, d = B[3] - B[0], B[5] - B[2]; m = min(n, int((L - 6.) // (w + 6.))) or 1; paso = w + r.uniform(6, 11); T = [t for t in ("ControlTowerMilitary_E_02", "Shed_03", "PortableCabin_E_01_v2") if mio(t)]
    for i in range(m): Z.fila.append({"z": "hangar", "n": n_, "M": M, "c": M((i - (m - 1) / 2) * paso, -d / 2 - 1.5), "w": w, "d": d, "g": M.g + g, "x": 0., "lejos": True})
    if T: t = str(r.choice(T)); B = box(t); a = B[3] - B[0]; sg = r.choice([-1, 1]); Z.fila.append({"z": "caseta", "n": t, "M": M, "c": M(sg * (m * paso / 2 + a / 2 + 4.), -(B[5] - B[2]) / 2 - 3.), "w": a, "d": B[5] - B[2], "g": M.g + 180., "x": 0., "lejos": True})
    Z.cajas.append(("poli", M(np.array([[-L / 2 - 4, 0], [L / 2 + 4, 0], [L / 2 + 4, -d - 6.], [-L / 2 - 4, -d - 6.]])), 12.)); Z.otra = M


def horquilla(Z, k):
    r, G, hw, s = Z.r, k["largo"], Z.w / 2, k["s"]; w = Z.w; ap = k["ap"]; zt = ap + hw - .4; zr = zt + w + r.uniform(48, 62); X1 = (k["ax"][1] if s > 0 else -k["ax"][0]) + 6.; X0 = (k["ax"][0] if s > 0 else -k["ax"][1]) - 6.; xe = max(X1 + r.uniform(16, 70), (k["xr"] if s > 0 else -k["xl"]) + 6.); f = max(G * r.uniform(.55, .85), xe - X0 + 20.); P = [(s * (xe - G), zr), (s * xe, zr)]; Z.pista(*(P if s > 0 else P[::-1])); Z.rodaje([(s * (xe - f), zt), (s * (xe - w / 2), zt), (s * (xe - w / 2), zr - hw)], w, fin=0, R=8.); Z.plat(*k["ax_"], 0., ap, conex=())
    if r.random() < .4: x = xe - f * r.uniform(.5, .8); Z.rodaje([(s * x, zt + hw - 1.), (s * x, zr - hw)], min(w, 20.), fin=0)


def lazo(Z, k):
    r, G, hw, ht, s = Z.r, k["largo"], Z.w / 2, Z.tw / 2, k["s"]; ap = k["ap"]; zt = ap + ht - .4; rho = r.uniform(50, 66); XP = k["xr"] if s > 0 else -k["xl"]; X1 = (k["ax"][1] if s > 0 else -k["ax"][0]) + 6.; X0 = (k["ax"][0] if s > 0 else -k["ax"][1]) - 6.; b = 15. if Z.duro else 12.; cx = max(XP + Z.hondo + b + rho + 26., X1 + rho + 70.); zr = zt + rho * r.uniform(1.15, 1.45) + 42. + hw; cz = zr - hw - 40. - rho; n = int(r.integers(6, 9)); ph = r.uniform(0, 45); T = [(cx + rho * np.sin(np.radians(ph + 360 / n * i)) * r.uniform(.94, 1.1), cz + rho * np.cos(np.radians(ph + 360 / n * i)) * r.uniform(.9, 1.)) for i in range(n)]
    x1 = cx + rho + r.uniform(40, 110); x0 = min(x1 - G, X0 - 40.); P = [(s * x0, zr), (s * x1, zr)]; Z.pista(*(P if s > 0 else P[::-1])); Q = [(s * x, z) for x, z in T]; C = arco([np.array(q) for q in Q[-1:] + Q + Q[:1]], 20.); i0 = len(arco([np.array(q) for q in Q[-1:] + Q[:2]], 20.)); C = np.vstack([Q[-1], C[1:-1], Q[0]]); Z.rodaje([(np.array(Q[-1]) + Q[0]) / 2, *[np.array(q) for q in Q], (np.array(Q[-1]) + Q[0]) / 2], R=20.)
    iz = min(T, key=lambda t: abs(np.degrees(np.arctan2(t[0] - cx, t[1] - cz)) + 100)); de = min(T, key=lambda t: abs(np.degrees(np.arctan2(t[0] - cx, t[1] - cz)) - 60)); Z.rodaje([(s * (X1 - 12.), zt), (s * (X1 + 14.), zt), (s * iz[0], iz[1])], R=30.); Z.rodaje([(s * de[0], de[1]), (s * (de[0] + 22.), de[1] + 24.), (s * min(de[0] + 26., x1 - 12.), zr - hw)], fin=0, R=22.); c = r.uniform(X0 + 14., X1 - 20.); Z.rodaje([(s * c, zt - ht + 2.), (s * c, zr - hw)], fin=0); Z.plat(*k["ax_"], 0., ap, conex=[s * c])
    for g in np.linspace(118, 242, int(r.integers(3, 5))) + r.uniform(-6, 6): d = np.array([np.sin(np.radians(g)), np.cos(np.radians(g))]); R_ = rho * .97 + ht + b + 4.; Z.sitio((s * (cx + d[0] * R_), cz + d[1] * R_), s * (g + 180.), b + 4. + ht)


def _avanzada(q0, lejos=(34., 48.), helis=False, curva=False):
    def f(Z, k):
        r, G, hw, ap, s = Z.r, k["largo"], Z.w / 2, k["ap"], k["s"]; zr = ap + r.uniform(*lejos) + hw; a0, a1 = k["ax_"]; q = float(r.choice(q0)); q = q if s > 0 else 1 - q; c = (a0 + a1) / 2; x0 = c - q * G; Z.pista((x0, zr), (x0 + G, zr)); x = float(np.clip(c + r.uniform(-.3, .3) * (a1 - a0), max(a0 + 12, x0 + 16), min(a1 - 12, x0 + G - 16))); d = r.uniform(24, 60) * (1 if x0 + G - x > G / 2 else -1) if curva else 0.
        if ap > 0: Z.rodaje([(x, ap - 6.), (x, ap + 10.), (x + d, zr - hw - 14.), (x + d, zr - hw)] if curva else [(x, ap - 6.), (x, zr - hw)], fin=0, R=16.); Z.plat(a0, a1, 0., ap, conex=[x])
        if helis: n = int(r.integers(2, 4)); sg = -1 if d > 0 else 1; Z.helis = [Z.V(x + sg * (32. + i * 26.), ap + 24.) for i in range(n)]; Z.cajas += [("línea", np.array([p, p + .1]), 24.) for p in Z.helis]
    return f


PLANTA = {"fila": fila, "islas": islas, "dispersa": dispersa, "cruzada": cruzada, "ramal": ramal, "dos orillas": orillas, "horquilla": horquilla, "lazo": lazo, "central": _avanzada((.5, .38, .62)), "cabeza": _avanzada((.06, .1)), "apartada": _avanzada((.3, .7, .5), (74., 118.), True, True), "paseo": _avanzada((.5, .3, .7, .15), (16., 24.))}


# ---------------------------------------------------------------- la cerca
def cerco(r, P, Z, modo, abierto):
    """El contorno que abraza los servicios y la zona de vuelo: a escuadra o siguiendo de cerca lo que encierra. El primer lado es el de la puerta."""
    G = [q for _, q, _ in Z.cajas]; T = np.vstack([P, *G]); lo = np.floor(T.min(0)) - 95; n = (np.ceil(T.max(0)) + 95 - lo).astype(int); A = np.zeros((n[1], n[0]), np.uint8); px = lambda q: np.rint((np.asarray(q) - lo - .5) * 16).astype(np.int32)
    for t, q, m in Z.cajas:
        if t == "poli" and modo == "recto": q = np.array([q.min(0), [q[:, 0].max(), q[:, 1].min()], q.max(0), [q[:, 0].min(), q[:, 1].max()]])
        if t == "poli": cv2.fillPoly(A, [px(q)], 1, cv2.LINE_8, 4)
        if t == "línea" and modo == "recto":
            for a, b in zip(q, q[1:]): u, v = np.minimum(a, b) - m, np.maximum(a, b) + m; cv2.fillPoly(A, [px([u, [v[0], u[1]], v, [u[0], v[1]]])], 1, cv2.LINE_8, 4)
        elif m > 0: cv2.polylines(A, [px(q)], t == "poli", 1, int(2 * m), cv2.LINE_8, 4)
    zz, xx = np.mgrid[:n[1], :n[0]]; xx, zz = xx + lo[0] + .5, zz + lo[1] + .5; K = (zz < 0) & (xx > P[0, 0] - 26) & (xx < P[1, 0] + 26)
    if (A[K] > 0).any(): return None                           # algo del campo de vuelo cae delante de la puerta
    B = np.zeros_like(A); cv2.fillPoly(B, [px(P)], 1, cv2.LINE_8, 4); A |= B
    if modo == "recto": c = 2 * int(r.uniform(26, 44)) + 1; A = cv2.morphologyEx(A, cv2.MORPH_CLOSE, np.ones((c, c), np.uint8))
    else: c = r.uniform(34, 56); D = nd.distance_transform_edt(A == 0) < c; D = nd.distance_transform_edt(D) > c; A |= cv2.GaussianBlur(D.astype(np.float32), (0, 0), 6.) > .5
    A[K] = 0; A |= B; A = nd.binary_fill_holes(A); lab, m = nd.label(A); A = lab == np.argmax(np.bincount(lab[A])) if m > 1 else A; C = max(cv2.findContours(A.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len); Q = cv2.approxPolyDP(C, 1.6 if modo == "recto" else r.uniform(3.6, 6.), True)[:, 0].astype(float) + lo + .5
    x, z = Q.T; Q = Q[::-1] if (x * np.roll(z, -1) - np.roll(x, -1) * z).sum() < 0 else Q; m = len(P); lado = [(P[i], P[(i + 1) % m]) for i in range(m) if i != abierto]
    for i, q in enumerate(Q):                                  # lo que nace de los servicios cae justo en su linde
        d = np.linalg.norm(P - q, axis=1)
        if d.min() < 3.2: Q[i] = P[d.argmin()]; continue
        for a, b in lado:
            v = b - a; l = np.linalg.norm(v); v = v / l; s = (q - a) @ v; h = (q - a) @ np.array([-v[1], v[0]])
            if 0 < s < l and abs(h) < 2.: Q[i] = a + v * s; break
    fijo = lambda q: np.linalg.norm(P - q, axis=1).min() < .05
    for _ in range(60):                                        # ni quiebros mínimos ni vértices que no doblan
        n_ = len(Q); hecho = False
        for i in range(n_):
            a, b, c = Q[i - 1], Q[i], Q[(i + 1) % n_]; l = np.linalg.norm(b - a)
            if l < .6: Q = np.delete(Q, i if not fijo(b) else i - 1, 0); hecho = True; break
            v = (c - a) / max(np.linalg.norm(c - a), 1e-6)
            if abs((b - a) @ np.array([-v[1], v[0]])) < (.45 if fijo(b) or modo == "recto" else .9) and (b - a) @ v > 0 and (c - b) @ v > 0: Q = np.delete(Q, i, 0); hecho = True; break
            if l < 11. and not (fijo(a) and fijo(b)):
                if fijo(a) or fijo(b): Q = np.delete(Q, i if fijo(a) else (i - 1) % n_, 0)
                else: Q[i] = (a + b) / 2; Q = np.delete(Q, (i - 1) % n_, 0)
                hecho = True; break
        if not hecho: break
    m = len(Q); k = [i for i in range(m) if abs(Q[i][1]) < 1.3 and abs(Q[(i + 1) % m][1]) < 1.3 and Q[i][0] < -8 and Q[(i + 1) % m][0] > 8]
    if not k: return None
    Q = np.roll(Q, -k[0], 0); Q[:2, 1] = 0.; u = np.roll(Q, -1, 0) - Q; u /= np.linalg.norm(u, axis=1)[:, None]; w = np.roll(u, 1, 0); cr, dt = w[:, 0] * u[:, 1] - w[:, 1] * u[:, 0], (w * u).sum(1)
    if np.degrees(np.arctan2(np.abs(cr), dt)).max() > 116.: return None          # ninguna esquina en punta
    x, z = Q.T
    if (x * np.roll(z, -1) - np.roll(x, -1) * z).sum() < 0: return None
    A32 = Q.astype(np.float32)
    if any(cv2.pointPolygonTest(A32, (float(p[0]), float(p[1])), True) < 5.4 for t, q, _ in Z.cajas for p in q[::max(1, len(q) // 40)] if t == "línea") : return None
    return Q


def medianeras(P, C, abierto):
    """Los lados de los servicios que han quedado por dentro: la cerca de su propio recinto."""
    A = C.astype(np.float32); out = []; m = len(P)
    for i in range(m):
        if i in (0, abierto): continue
        a, b = P[i], P[(i + 1) % m]; l = np.linalg.norm(b - a); v = (b - a) / l; s = np.arange(.5, l, 1.); d = np.array([cv2.pointPolygonTest(A, (float(x), float(z)), True) for x, z in a + v * s[:, None]]) > 1.6; lab, n = nd.label(d)
        for j in range(1, n + 1):
            t = s[lab == j]; t0, t1 = t[0] - .5, t[-1] + .5
            if t1 - t0 > 9.: out.append((a + v * t0, a + v * t1, i, t0 > 1., t1 < l - 1.))
    return out


# ---------------------------------------------------------------- por dónde se circula
class Suelto:
    """La hierba de la zona de vuelo, a dos metros: dónde queda sitio y por dónde puede ir un camión sin pisar pavimento de aviones."""
    c = 2.
    def __init__(s, F, Z):
        P, C = F["P"], F["contorno"]; s.lo = np.floor(C.min(0)) - 6; n = ((C.max(0) + 6 - s.lo) / s.c).astype(int) + 1; s.n = n; px = s.px = lambda q: np.rint((np.asarray(q) - s.lo - s.c / 2) / s.c * 16).astype(np.int32); D = np.zeros((n[1], n[0]), np.uint8); cv2.fillPoly(D, [px(C)], 1, cv2.LINE_8, 4); s.cerca = nd.distance_transform_edt(np.pad(D, 1))[1:-1, 1:-1] * s.c; F_ = np.zeros_like(D); cv2.fillPoly(F_, [px(P)], 1, cv2.LINE_8, 4); s.serv = F_ > 0; s.firme = np.zeros_like(D); s.obra = np.zeros_like(D)
        for _, q, w in F["pav"]: s.traza(s.firme, q, w)
        for q in Z.sitios: cv2.fillPoly(s.obra, [px(q["C"])], 1, cv2.LINE_8, 4)
        for q in Z.fila: cv2.fillPoly(s.obra, [px(Marco(q["c"], q["M"].g)(np.array([[-1, -1], [1, -1], [1, 1], [-1, 1.]]) * [q["w"] / 2, q["d"] / 2]))], 1, cv2.LINE_8, 4)
        if Z.polvorín is not None: cv2.fillPoly(s.obra, [px(Z.polvorín(np.array([[-24, -23], [24, -23], [24, 23], [-24, 23.]])))], 1, cv2.LINE_8, 4)
        for p in getattr(Z, "helis", []): cv2.circle(s.obra, tuple(int(v) for v in ((p - s.lo) / s.c)), 7, 1, -1)
        s.vial = np.zeros_like(D); s.franja = np.zeros_like(D); s.pista = np.zeros_like(D); [s.traza(s.pista, np.array([p["a"], p["b"]]), p["w"] + 4.) for p in F["pistas"]]
        for p in F["pistas"]: s.traza(s.franja, np.array([p["a"] - p["u"] * 60, p["b"] + p["u"] * 60]), p["w"] + 44.)

    def traza(s, A, q, w): cv2.polylines(A, [s.px(q)], False, 1, max(1, int(round(w / s.c))), cv2.LINE_8, 4)

    def libre(s): return (s.cerca > 6) & ~s.serv & (s.firme == 0) & (s.obra == 0) & (s.vial == 0)

    def hueco(s, r, radio, pega=None):
        """Un punto con ese radio despejado; pega: distancia preferida a la pista."""
        D = nd.distance_transform_edt(s.libre() & (s.franja == 0)) * s.c; J = np.argwhere(D > radio)
        if not len(J): return None
        j = J[int(r.integers(len(J)))]; return s.lo + (j[::-1] + .5) * s.c

    def ruta(s, a, b, cruza=False):
        """Camino de a hasta b por la hierba, a distancia de lo construido. Con cruza, también a través de una calle de rodaje; por encima de una pista, nunca: se rodea su cabecera."""
        L = (s.cerca > 6.5) & ~s.serv & (s.obra == 0) & (True if cruza else s.firme == 0); D = nd.distance_transform_edt(np.pad(L, 1))[1:-1, 1:-1] * s.c; K = np.where(D > 3.2, 1. + 6. / np.maximum(D, 3.2), np.where(D > 0, 30., 1e6)); K = np.where((s.firme > 0) & (s.cerca > 6.5), 14. if cruza else 40., K); K = np.where(s.pista > 0, 1e6, K); ij = lambda p: tuple(np.clip(((np.asarray(p) - s.lo) / s.c).astype(int), 0, s.n - 1)[::-1]); q, e = route_through_array(K, ij(a), ij(b), fully_connected=True, geometric=True); m = np.array([K[i] for i in q[2:-2]] or [0.])
        if (m > 9e5).any() or (m > 29).sum() > (70 if cruza else 6): return None
        q = s.lo + (np.array(q, float)[:, ::-1] + .5) * s.c; q = nd.gaussian_filter1d(q, 4., axis=0, mode="nearest"); q[0], q[-1] = a, b; return q[np.unique(np.r_[np.arange(0, len(q), 4), len(q) - 1])]


def ronda(r, F, Z, S, cabos):
    """El camino de ronda: pegado a la cerca por dentro, de un extremo a otro de la plataforma, dando la vuelta a la pista."""
    from .bases import separa
    Q = separa(F["contorno"], -8.8); Q = arco([Q[0] * .5 + Q[-1] * .5, *Q, Q[0] * .5 + Q[-1] * .5], 13., 3.); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; t = np.arange(0, l[-1], 4.); Q = np.c_[np.interp(t, l, Q[:, 0]), np.interp(t, l, Q[:, 1])]; A = F["P"].astype(np.float32); ok = np.array([cv2.pointPolygonTest(A, (float(x), float(z)), True) < -5. for x, z in Q]); L = S.libre(); D = nd.distance_transform_edt(L) * S.c; i = np.clip(((Q - S.lo) / S.c).astype(int), 0, S.n - 1); ok &= D[i[:, 1], i[:, 0]] > 2.1
    if ok.all(): return []
    k = int(np.argmin(ok)); Q, ok = np.roll(Q, -k, 0), np.roll(ok, -k); lab, n = nd.label(ok)
    if not n: return []
    j = np.argmax(np.bincount(lab[lab > 0])); q = Q[lab == j]
    if len(q) < 30: return []
    for e, c in ((0, cabos[0]), (-1, cabos[1])):
        if c is None: continue
        d = np.linalg.norm(q - c, axis=1) * 1.35; n = len(q); i = int(np.argmin(d[:n // 3] + (n // 3 - np.arange(n // 3)) * 4.)) if e == 0 else n - 1 - int(np.argmin(d[::-1][:n // 3] + (n // 3 - np.arange(n // 3)) * 4.)); q = q[i:] if e == 0 else q[:i + 1]
        p = S.ruta(q[e], c); p = S.ruta(q[e], c, True) if p is None else p
        if p is not None: q = np.vstack([p[:0:-1], q]) if e == 0 else np.vstack([q, p[1:]])
    return q


def trocea(q, pav, minimo=9.):
    """Una calle que cruza el pavimento de los aviones se interrumpe de borde a borde: por ahí se rueda sobre el propio hormigón."""
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t = np.linspace(0, l[-1], max(2, int(l[-1] / .5) + 1)); p = np.c_[np.interp(t, l, q[:, 0]), np.interp(t, l, q[:, 1])]; pisa = np.zeros(len(p), bool)
    for _, c, w in pav:
        c = np.asarray(c, float)
        for a, b in zip(c, c[1:]): v = b - a; n = max(float(np.linalg.norm(v)), 1e-6); v = v / n; s = (p - a) @ v; pisa |= (s > -.2) & (s < n + .2) & (np.abs((p - a) @ np.array([-v[1], v[0]])) < w / 2 - .3)
    lab, k = nd.label(~pisa); return [p[np.unique(np.r_[np.arange(i[0], i[-1], 6), i[-1]])] for j in range(1, k + 1) for i in [np.nonzero(lab == j)[0]] if len(i) * .5 > minimo]
