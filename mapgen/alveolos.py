"""Lo que hay dentro de cada alvéolo de una base: una función, un modo de amueblarla, y el rastro de quien la usa.

Reglas sacadas de las referencias (analysis/composicion.py):
· cada cosa tiene apoyo: la pared, un tabique, una tienda, su mesa. Mediana de menudo a soporte: 0 a 0,8 m;
· lo igual va junto y en hilera: 89 % de las cajas, 87 % de mesas y sillas, 85 % de los palés tienen a los suyos a menos de 3 m;
· entre una quinta parte y la mitad de lo menudo está subido a algo: cajas sobre cajas, cuadernos en la mesa, el farol en el cajón;
· lo principal se alinea a 2° con su muro; lo que mueve la gente, a 4–9°.

u corre a lo largo del muro (0 en el centro) y v sale de él hacia el patio."""
import numpy as np

from .obra import BANDO, box, piezas, quad, rot


class Alveolo:
    """Banco de trabajo de un alvéolo sobre la obra. Nada se coloca fuera de sus lados ni pisando a nadie."""

    def __init__(s, O, F, Z):
        s.O, s.r, s.F, s.b, s.Z = O, O.r, F, F["bando"], Z; s.W, s.D = Z["W"] - .2, Z["D"]; s.x0, s.x1 = -s.W / 2, s.W / 2; s.R = rot(Z["g"]); s.o = np.asarray(Z["o"], float); s.g = Z["g"]; s.us = s.b == "US"; s.suelo = None; s.mios = []

    def a(s, u, v): return s.o + s.R @ np.array([u, v], float)

    def hay(s, t): return bool(piezas(t, s.b))

    def pon(s, t, u, v, y=0., m=0., fuera=0., n=None, cubre=False, tuerce=0., tag=""):
        """Pieza con el centro de su caja en (u, v). Devuelve su índice en la obra, o None si no cabe."""
        n = n or s.O.nombre(t)
        if n is None or not s.hay(n) and n not in (piezas(t, s.b) if t else ()): return None
        y = y + (s.r.normal(0, tuerce) if tuerce else 0.); B = box(n); e = quad(np.array([u, v, *rot(y)[:, 0], (B[3] - B[0]) / 2, (B[5] - B[2]) / 2]))
        if e[:, 0].min() < s.x0 - .03 - fuera or e[:, 0].max() > s.x1 + .03 + fuera or e[:, 1].min() < -.03 or e[:, 1].max() > s.D + .3 + fuera: return None
        j = s.O.pon(n, *s.a(u, v), s.g + y, centro=True, cubre=cubre, m=m, tag=tag); s.mios += [j] if j is not None else []; return j

    def mide(s, t, y=0., n=None):
        n = n or s.O.nombre(t)
        if n is None: return None, 99., 99.
        B = box(n); e = quad(np.array([0, 0, *rot(y)[:, 0], (B[3] - B[0]) / 2, (B[5] - B[2]) / 2])); return n, float(np.ptp(e[:, 0])), float(np.ptp(e[:, 1]))

    def fila(s, ts, u0, u1, v=.12, y=0., h=.1, tope=99, centra=False, tuerce=2.2, alto=0.):
        """Hilera prieta con la espalda en v. Con varias familias, cada una hace su tanda. alto: probabilidad de una segunda altura."""
        ts = [t for t in ([ts] if isinstance(ts, str) else ts) if s.hay(t)]; I = []; u = u0; L = (u1 - u0) / max(len(ts), 1); fondo = 0.
        for i, t in enumerate(ts):
            fin = u1 if i == len(ts) - 1 else u0 + L * (i + 1); k = 0
            while u < fin - .2 and len(I) < tope and k < 40:
                n, w, d = s.mide(t, y); k += 1
                if u + w > u1 + .01: break
                I.append((n, u + w / 2, v + d / 2, t)); u += w + h; fondo = max(fondo, d)
        k = (u1 - u + h) / 2 if centra else 0.; J = []
        for n, a, b, t in I:
            j = s.pon(None, a + k, b, y, n=n, tuerce=tuerce)
            if j is None: continue
            J.append(j)
            if alto and s.r.random() < alto and box(n)[4] < 1.15: s.sube(j, t)
        return J, fondo

    def sube(s, j, t, tuerce=3.):
        """Una caja encima de otra de su clase."""
        n0, x, z, y, sc, o = s.O.Q[j]; q = [n for n in s.O.gusto.get(t, []) if box(n)[3] - box(n)[0] <= box(n0)[3] - box(n0)[0] + .12 and box(n)[5] - box(n)[2] <= box(n0)[5] - box(n0)[2] + .12] or [n0]; n = str(s.r.choice(q)); B = box(n0); c = np.array([x, z]) + rot(y) @ np.array([(B[0] + B[3]) / 2, (B[2] + B[5]) / 2]); return s.O.pon(n, *c, y + s.r.normal(0, tuerce), dy=B[4] + o["dy"], cubre=True, centro=True, tag="encima")

    def deja(s, j, *ts):
        """Menaje sobre una mesa o un cajón."""
        if j is not None:
            for t in ts: s.O.encima(j, t)

    def tarima(s, u0, u1, v0, v1):
        """Suelo de rejillas de madera, seguido de lado a lado."""
        if u1 - u0 < 1.2 or v1 - v0 < 1.: return
        nu, nv = max(1, int((u1 - u0 + .12) // 3.84)), max(1, int((v1 - v0 + .12) // 1.27))
        if u1 - u0 < 3.5: s.O.tarima(s.a((u0 + u1) / 2, (v0 + v1) / 2), s.g + 90., v1 - v0, u1 - u0); return
        s.O.tarima(s.a((u0 + u1) / 2, (v0 + v1) / 2), s.g, nu * 3.84, nv * 1.27)

    def pretil(s, v, pasos, e=None, ancho=2.):
        """El murete de delante, con un solo paso. Nace en un tabique y muere en el paso: un trozo que no arranca de ningún muro sería un montón de sacos en mitad del patio."""
        e = e or s.F["pretil"]; iz, de = s.Z.get("apoyo", (False, False)); pasos = sorted(pasos)
        if not (iz or de) or not pasos: return
        c = float(s.r.choice(pasos)) if iz and de else pasos[-1] if iz else pasos[0]          # con apoyo a un lado solo, el paso va al otro
        for hay, a, b in ((iz, s.x0, c - ancho / 2), (de, c + ancho / 2, s.x1)):
            if hay and b - a > .94 * min([q[1] for q in s.O.piezas_muro(e)] or [9.]): s.O.muro(s.a(a, v), s.a(b, v), e, "pretil")          # si no cabe ni la pieza más corta, el paso llega hasta el tabique

    def espolon(s, u, v0, v1, e=None):
        """Murete perpendicular a la pared."""
        if v1 - v0 > 1.: s.O.muro(s.a(u, v0), s.a(u, v1), e or s.F["pretil"], "pretil")

    def mesa(s, u, v, y=0., sillas=2, sobre=(), t="mesa"):
        """Mesa con quien se sienta a ella y lo que dejó encima."""
        j = s.pon(t, u, v, y)
        if j is None: return None
        B = box(s.O.Q[j][0]); a, d = (B[3] - B[0]) / 2, (B[5] - B[2]) / 2; R = rot(y); k = 0
        for x, z, g in ((-.35 * a, d + .42, 180.), (.45 * a, -d - .42, 0.), (.5 * a, d + .46, 180.), (-.5 * a, -d - .46, 0.), (a + .45, 0., 270.)):
            if k >= sillas: break
            p = np.array([u, v]) + R @ np.array([x, z]); k += s.pon("silla", *p, y + g, tuerce=16.) is not None
        s.deja(j, *sobre); return j

    def desorden(s, u, v, ts, n=3, radio=.9):
        """Rastro de uso junto a algo: pocas cosas pequeñas y juntas."""
        for i in range(n): a = s.r.uniform(0, 6.28); q = radio * np.sqrt(s.r.random()); s.pon(str(s.r.choice(ts)), u + q * np.cos(a), v + q * np.sin(a), s.r.uniform(0, 360))


def _lona(A, u, v, y=0., t="toldo mediano"): return A.pon(t, u, v, y, cubre=True, fuera=.4)


def _entre(A, u, a, f):
    """El callejón entre dos tiendas: lo que la escuadra guarda a mano, siempre pegado a la pared del fondo."""
    if a < 1.05: return
    r = A.r; k = r.random()
    if k < .4: A.fila("cajón", u - a / 2 + .1, u + a / 2 - .1, .3, tope=1, centra=True, alto=.5); A.pon("bidón lleno", u, 2.4)
    elif k < .7: A.fila("garrafa", u - a / 2 + .15, u + a / 2 - .15, .2, h=.05); A.pon("sacos de grano", u, 1.3, 90.) if a > 1.3 else None
    else: A.pon("cajas munición", u, 1.2, 90.) or A.pon("cajón", u, 1., 90.)
    if r.random() < .45: A.pon("generador chico", u, 4.2, 90.)
    if a > 1.9: A.O.muro(A.a(u - a / 2 + .1, f - .8), A.a(u + a / 2 - .1, f - .8), "sacos medios", "pretil")


def _dormir(A):
    r = A.r; Y = 180. if A.us else 0.; n0, w, d = A.mide("tienda", Y); g = 1.25; fam = "tienda"
    if A.W > d + 3.2 and A.D > 2 * w + 1.6 and r.random() < .4 or d > A.D - .9:          # tendidas a lo largo del muro, con la puerta al callejón del costado
        s = r.choice([-1, 1]); y = 90. * s if not A.us else -90. * s; k = min(2, max(1, int((A.D - .8) // (w + .7)))); u = -s * (A.W / 2 - d / 2 - .35); V = [.6 + w / 2 + i * (w + .7) for i in range(k)]
        for v in V: A.pon(fam, u, v, y, tuerce=.6)
        e = u + s * (d / 2 + .2); f = s * A.W / 2; lo, hi = sorted((e, f)); A.tarima(lo + .05, min(hi - .1, lo + 1.5) if s > 0 else hi - .05, .7, V[-1] + w / 2) if s > 0 else A.tarima(max(lo + .1, hi - 1.5), hi - .05, .7, V[-1] + w / 2)
        if hi - lo > 3.4: b0, b1 = (e + 1.7, f - .15) if s > 0 else (f + .15, e - 1.7); A.fila(["cajón", "bidón lleno"], b0, b1, .15, alto=.4); A.mesa((b0 + b1) / 2, 3.4, 90., 2, ("cenicero", "cuaderno")) if abs(b1 - b0) > 2.2 else None; A.pon(None, (b0 + b1) / 2, 7.2, 90., n="Clothesline01") if abs(b1 - b0) > 1.6 else None
        v = V[-1] + w / 2 + .75
        if A.D - v > .5: A.pretil(min(v, A.D - .5), [(e + f) / 2], ancho=max(1.6, min(abs(f - e) - .4, 3.)))
        return
    n = max(1, int((A.W - .4 + g) // (w + g)))
    if n == 1 and A.hay("tienda red") and r.random() < .6:
        n1, w1, d1 = A.mide("tienda red", Y)
        if w1 < A.W - .4 and d1 < A.D - 1.6: fam, w, d = "tienda red", w1, d1
    G = A.W - n * w; hu = min(G / (n + 1), r.uniform(1.3, 2.4)); lado = r.choice([-1, 1]); sobra = G - hu * (n + 1); u = A.x0 + hu + (sobra if lado < 0 and sobra > 2 else sobra / 2 if sobra <= 2 else 0) + w / 2; P = []
    for i in range(n):
        if A.pon(fam, u, .55 + d / 2, Y, tuerce=.7) is not None: P.append(u)
        u += w + hu
    f = .55 + d + .12; porche = A.D - f
    if P: A.tarima(max(A.x0 + .1, P[0] - w / 2), min(A.x1 - .1, P[-1] + w / 2), f, f + (2.6 if porche > 4.4 else 1.3))
    if porche > 2.6 and P: A.pretil(A.D - .6, P)
    for a_, b_ in zip(P, P[1:]): _entre(A, (a_ + b_) / 2, b_ - a_ - w, f)
    for u0 in P:
        if r.random() < .7: s = r.choice([-1, 1]); A.pon("cubo" if r.random() < .5 else "botellas", u0 + s * (w / 2 - .5), f + .3, r.uniform(0, 360)); A.pon("silla", u0 + s * (w / 2 - 1.3), f + .55, 0., tuerce=20.)
    if sobra > 2:                                              # el lado que sobra es donde la tropa hace vida
        s0, s1 = (A.x0, A.x0 + sobra + hu) if lado < 0 else (A.x1 - sobra - hu, A.x1); m = (s0 + s1) / 2; a = s1 - s0
        A.fila(["cajón", "ración"], s0 + .15, s1 - .15, .12, alto=.45)
        if a > 4.7: _lona(A, m, 4.2, 0., "toldo chico"); A.mesa(m, 4.3, 90., 4, ("botellas", "cenicero", "cuaderno")); A.pon("papelera", s0 + .5 if lado < 0 else s1 - .5, 2.4)
        elif a > 2.4: A.pon("generador chico", m, 3., 90.); A.fila("garrafa", s0 + .3, s1 - .3, 1.9, h=.05, tope=6)
        if a > 2.6 and f > 11: A.pon(None, m, min(9.4, f - 2), 90. if a < 4.8 else 0., n="Clothesline01")


def _mando(A):
    r = A.r; Y = 180. if A.us else 0.; C = sorted((A.mide(None, Y, n=x) for x in piezas("mando", A.b)), key=lambda q: -q[1]); C = [c for c in C if c[1] < A.W - 5. and c[2] < A.D - 1.2] or C[-1:]; n, w, d = C[0]; lado = r.choice([-1, 1]); u = lado * (A.W / 2 - w / 2 - .45); A.pon(None, u, .6 + d / 2, Y, n=n, tuerce=.8); f = .6 + d + .15; s0, s1 = (A.x0, u - w / 2) if lado > 0 else (u + w / 2, A.x1); m = (s0 + s1) / 2; a = s1 - s0; e = s0 if lado > 0 else s1
    A.tarima(max(A.x0 + .1, u - w / 2), min(A.x1 - .1, u + w / 2), f, f + 1.35)
    if a > 5.:                                                 # al costado, la transmisión y la mesa de situación bajo lona
        A.pon("antena", e + lado * 2.1, 2.1); x = u - lado * (w / 2 + .75); A.pon("generador chico", x, .8, 0.); A.fila("garrafa", *sorted((x - .6, x + .6)), 1.6, h=.04, tope=4)
        c = m + lado * .2; v = min(8., f - 4.4); _lona(A, c, v, 90., "toldo mediano") if a > 5.4 and v > 6.5 else _lona(A, c, v, 0., "toldo chico"); A.espolon(m, 0, 0); j = A.pon("mesa radio", c - .95, v - 1.7, 0.); A.pon("silla", c - .95, v - .55, 180., tuerce=14.); j = A.pon("escritorio", c + .95, v - 1.7, 0.); A.pon("silla", c + .95, v - .55, 180., tuerce=14.); A.mesa(c, v + 1.3, 0., 3, ("cuaderno", "cenicero", "farol")); A.tarima(c - 1.9, c + 1.9, v + 2.7, v + 4.) if v + 4.2 < f else None
    else: A.fila(["generador chico", "bidón"], s0 + .15, s1 - .15, .15); A.fila("cajón", s0 + .15, s1 - .15, 2.2, tope=2, alto=.6)
    if A.D - f > 2.2: A.pretil(A.D - .6, [u] + ([m] if a > 6 else []))
    q = u - lado * (w / 2 + .55); A.pon("bandera", q, f + .7); A.pon("tablón", q - lado * 1.7, f + .5, 0.) if a > 3 else None; A.pon("cenicero", q, f + 1.4)


def _sanidad(A):
    r = A.r; y = 180. if A.us else 0.; n, w, d = A.mide("botiquín", y); lado = r.choice([-1, 1]); u = lado * (A.W / 2 - w / 2 - .5); A.pon(None, u, .55 + d / 2, y, n=n); f = .7 + d; A.tarima(max(A.x0, u - w / 2), min(A.x1, u + w / 2), f, f + 1.35); s0, s1 = (A.x0, u - w / 2) if lado > 0 else (u + w / 2, A.x1); m = (s0 + s1) / 2; a = s1 - s0
    if a > 4.8: _lona(A, m, 3.2, 0., "toldo chico"); [A.pon("catre", m + x, 3.2, 0., tuerce=2.) for x in (-1.35, 0., 1.35)]; A.fila("cajón", s0 + .2, s1 - .2, .1, tope=3); A.pon("generador chico", s0 + .8 if lado > 0 else s1 - .8, 6.6, 90.); A.pon("bidón lleno", m, 6.8)
    elif a > 1.6: A.fila(["cajón", "bidón lleno"], s0 + .2, s1 - .2, .15, alto=.4)
    A.pon(None, u - lado * (w / 2 + .5), f + .8, n="Sign_SupplyStorage_02_Hospital_US" if A.us else "Sign_SupplyStorage_02_Hospital_USSR"); A.suelo = "tierra"
    if A.D - f > 2.4: A.pretil(A.D - .6, [u], ancho=3.2)


def _municion(A):
    r = A.r; n, w, d = A.mide("polvorín"); g = 1.7; k = min(3, max(1, int((A.W - .4 + g) // (w + g)))); u = A.x0 + .3 + w / 2; X = []
    for i in range(k):
        if A.pon("polvorín" if i < 2 or not A.hay("abrigo") else "abrigo", u, .35 + d / 2) is not None: X.append(u)
        if i < k - 1: A.espolon(u + w / 2 + g / 2, .1, min(d, A.D - 2.5), "sacos")
        u += w + g
    s0 = (X[-1] if X else A.x0) + w / 2 + .3; v = .2
    while A.x1 - s0 > 2.2 and v < d - .6: _, q = A.fila("cajas munición", s0 + .4, A.x1 - .1, v, alto=.25); v += q + .12
    v = d + 1.7
    if A.D - v > 2.2: A.fila("palé munición", A.x0 + .3, A.x1 - .3, v, centra=True, h=.4, tope=4); A.pon("basura munición", X[0] if X else 0., d + 1.2, r.uniform(0, 360))
    A.pon("extintor", A.x1 - .5, A.D - 1.4, 270.); A.suelo = "grava"


def _cubeto(A):
    """Munición a cielo cubierto: hileras de tabique a tabique con pasillo, murete delante y red encima."""
    r = A.r; s = r.choice([-1, 1]); paso = s * (A.W / 2 - 1.3); v = .15; i = 0; fam = ["cajas munición", "palé munición"] if r.random() < .6 else ["palé munición", "cajas munición"]; fin = A.D - 2.1
    while v < fin - .8:
        a0, a1 = (A.x0 + .12, A.x1 - .12 - (2.2 if s > 0 and i else 0)) if s > 0 else (A.x0 + .12 + (2.2 if i else 0), A.x1 - .12); J, q = A.fila(fam[(i // 2) % 2], a0, a1, v, h=.06, alto=.22)
        if not J: break
        v += q + (.1 if i % 2 == 0 else 1.25); i += 1
    A.pretil(A.D - .6, [paso], "sacos" if r.random() < .4 else "sacos medios", ancho=2.)
    if A.W > 8.2 and A.D > 8.6: A.pon("red chica", 0., A.D / 2 - .1, 0., cubre=True, fuera=.8)
    A.pon("extintor", paso, .5, 0.); A.pon("basura munición", paso, A.D / 2, r.uniform(0, 360))


def _combustible(A):
    r = A.r; n, w, d = A.mide("cisterna"); u = A.x0 + .5 + w / 2; k = 0
    while k < (2 if A.W > 15 else 1) and u + w / 2 < 2.: A.pon(None, u, .7 + d / 2, 0., n=n); u += w + 1.3; k += 1
    s0 = u - w / 2 - .7; m = s0 + (A.x1 - s0) * .52; v = .2
    for t in ("palé combustible", "palé combustible"): J, q = A.fila(t, s0, m, v, h=.15); v += q + .15
    v = .2
    for i in range(int(r.integers(3, 5))): J, q = A.fila("bidón", m + .4, A.x1 - .1, v, h=.04, tuerce=30., tope=99 if i < 2 else 5); v += q + .05
    A.fila("garrafa", s0, m, 4.4 if v < 4.4 else v + .4, h=.05, tope=10)
    A.pretil(A.D - .55, [(A.x0 + s0) / 2], "sacos medios", ancho=max(s0 - A.x0 + .6, 4.6)) if A.W > 13 else None; A.pon("extintor", A.x1 - .5, 5.6, 270.); A.pon("extintor", A.x0 + .5, A.D - 2., 90.); A.pon(None, A.x1 - .45, 7., 270., n="SignGeneric_01_NoSmoking"); A.pon("carretilla", m, 5.6, 35.) if r.random() < .3 else None; A.suelo = "grava"


def _vehiculos(A):
    """Plazas de aparcamiento: tope de rueda, material de mantenimiento contra el muro y, si la hay, lona sobre un par de ellas."""
    r = A.r; n = max(2, int((A.W - .4) // 4.6)); a = (A.W - .4) / n; U = [A.x0 + .2 + a * (i + .5) for i in range(n)]; tope = r.random()
    for u in U:
        if tope < .5: A.pon(None, u, 2.5, 0., n="VehicleObstacle_USSR_02")
    j = int(r.integers(0, n - 1)) if n > 2 and A.D > 10.6 and r.random() < .6 else None
    if j is not None: A.pon("red grande" if r.random() < .5 else "toldo grande", (U[j] + U[j + 1]) / 2, 6., 0., cubre=True, fuera=1.6)
    M = [["neumático"], ["bidón"], ["herramientas", "bidón lleno"], ["cajón"], ["palé"], ["garrafa"], ["ruedas sueltas"]]; r.shuffle(M); desnudas = set(r.permutation(n)[:max(1, int(n * .45))].tolist())
    for i, u in enumerate(U):
        if i in desnudas: continue
        J, q = A.fila(M[i % len(M)], u - a / 2 + .2, u + a / 2 - .2, .1, h=.06, tope=5, alto=.3)
        if r.random() < .35: A.desorden(u, q + .7, ["cubo", "papeles", "caja de herramientas"], 2, .5)
    if A.Z["cerrado"][1] and r.random() < .5: A.pon("foco", A.x1 - 1.4, A.D - 1.2, 225.)
    A.suelo = "grava"


def _taller(A):
    r = A.r; lado = r.choice([-1, 1]); n, w, d = A.mide("toldo taller"); u = lado * (A.W / 2 - w / 2 - .35); A.pon(None, u, .4 + d / 2, 0., n=n); s0, s1 = (A.x0, u - w / 2) if lado > 0 else (u + w / 2, A.x1); m = (s0 + s1) / 2; _, q = A.fila(["neumático", "herramientas", "bidón"], s0 + .15, s1 - .2, .12, alto=.0)
    N = [x for x in piezas("averiado", A.b) if box(x)[3] - box(x)[0] < s1 - s0 - 1.4 and box(x)[5] - box(x)[2] < A.D - 3.2]
    if N: x = str(r.choice(N)); h = box(x)[5] - box(x)[2]; c = q + 1.1 + h / 2; j = A.pon(None, m, c, 180. * (r.random() < .5), n=x, tuerce=2.); A.pon("ruedas sueltas", m + lado * 1.8, c + h / 2 + .2, r.uniform(0, 360)); A.pon("motor", m, c + h / 2 + 1.5, 180.); A.desorden(m - 1., c + h / 2 + 1., ["caja de herramientas", "cubo", "papeles"], 3, .8); A.pon("basura taller", m, c + h / 2 + 2.4, r.uniform(0, 360))
    e = s0 + .55 if lado > 0 else s1 - .55; j = A.pon("banco taller", e, q + 2.2, 90. if lado > 0 else 270.); A.pon("soldador", e, q + 4.4, 90. if lado > 0 else 270.); A.suelo = "tierra"


def _suministros(A):
    r = A.r; k = r.random()
    if k < .45 and A.W > 11 and A.hay("contenedor"):           # contenedores de espaldas al muro y el género delante
        J, q = A.fila("contenedor", A.x0 + .2, A.x0 + A.W * r.uniform(.45, .7), .15, h=.12, tuerce=.6); c = A.x0 + sum(box(A.O.Q[j][0])[3] - box(A.O.Q[j][0])[0] + .12 for j in J) + .6; v = .15
        for t in ("cajón grande", "ración", "palé"): J, q2 = A.fila(t, c, A.x1 - .15, v, h=.12, alto=.3); v += q2 + .3
        A.fila("lote", A.x0 + .4, c - 1.2, q + 1.6, h=.6, tope=2) if A.D > 10.5 else None
    elif k < .8:                                               # calles de género bajo lona
        _lona(A, -A.W / 2 + 4.6, 2.8, 0.) if A.W > 10 else None; v = .15; F_ = ["ración", "cajón grande", "palé", "cajón"]; r.shuffle(F_)
        for i, t in enumerate(F_[:3]): J, q = A.fila(t, A.x0 + .15, A.x1 - .15 - (0 if i == 0 else A.W * r.uniform(.15, .4)), v, h=.1, alto=.35); v += q + (.12 if i == 0 else 1.5)
    else:                                                      # lotes entoldados, uno por plaza
        n = max(1, int((A.W - .5) // 3.8)); [A.pon("lote", A.x0 + (i + .5) * A.W / n, 2.4, 0.) or A.pon("acopio", A.x0 + (i + .5) * A.W / n, 2.4, 0.) for i in range(n)]; A.fila("palé", A.x0 + .3, A.x1 - .3, 5.6, h=.3, tope=4, alto=.5)
    A.pon("carretilla", A.x1 - 1.2, A.D - 1.6, 200.) if r.random() < .4 else None; A.desorden(A.x1 - 1.4, 5.8, ["cartones", "papeles", "sacos vacíos"], 2, .7); A.suelo = "grava"


def _letrinas(A):
    r = A.r; w = A.mide(None, n="ToiletStall_01_gray")[1] + .05; n = int(np.clip((A.W - 2.6) // w, 2, 7)); lado = r.choice([-1, 1]); u = A.x0 + .15 if lado > 0 else A.x1 - .15 - n * w
    for i in range(n): A.pon(None, u + w * (i + .5), .95, 0., n="ToiletStall_01_gray")
    q0, q1 = (u + n * w, A.x1) if lado > 0 else (A.x0, u); m = (q0 + q1) / 2; A.pon(None, m, .45, 0., n="Sink_02"); A.pon("bidón lleno", q1 - .45 if lado > 0 else q0 + .45, 1.5); A.tarima(A.x0, A.x1, 1.85, 3.2); A.pon("cubo", m, 1.4); A.pon("papelera", q1 - .4 if lado > 0 else q0 + .4, 2.5)
    A.pretil(A.D - .65, [lado * (A.W / 2 - 1.1)], "red" if r.random() < .5 else None, ancho=1.9)


def _cocina(A):
    r = A.r; lado = r.choice([-1, 1]); n, w, d = A.mide("cocina"); ch = A.W > 18.5; u = lado * (A.W / 2 - 5.8); A.pon("toldo grande", u, 4.7, 90., cubre=True, fuera=.6)
    for i in range(3):
        for v in (3.1, 6.6):
            j = A.pon(None, u + (i - 1) * 3.1, v, 0., n="PicnicTable_01", tuerce=2.5)
            if j is not None and r.random() < .7: A.deja(j, str(r.choice(["bandeja", "botellas", "cenicero"])), *(["bandeja"] if r.random() < .5 else []))
    s0, s1 = (A.x0, u - 5.5) if lado > 0 else (u + 5.5, A.x1); m = (s0 + s1) / 2; A.fila(["ración", "cajón"], s0 + .15, s1 - .15, .12, alto=.5); A.pon(None, s0 + w / 2 + .3 if lado > 0 else s1 - w / 2 - .3, 1.7 + d / 2, 0., n=n); x = s1 - .8 if lado > 0 else s0 + .8; [A.pon("comida", x, v, 90. * -lado) for v in (3.2, 5.)]; A.pon("sacos de grano", x, 6.6, 90.); A.fila("garrafa", *sorted((x - .8, x + .8)), 7.4, h=.05, tope=5)
    if ch and A.D > 12.6: A.pon("aljibe", m, A.D - 3., 90.)
    q = u - lado * 1.; A.fila("papelera", q - 1.2, q + 1.6, 9.6 if A.D > 11 else A.D - 1.2, h=.15, tope=3); A.pon("basura comida", q + 2.4, 9.9 if A.D > 11 else A.D - 1., r.uniform(0, 360)); A.suelo = "tierra"
    if A.D > 12: A.pretil(A.D - .6, [m, u], ancho=3.4)


def _generador(A):
    r = A.r; y = 0. if A.us else 90.; n, w, d = A.mide("generador", y)
    if w > A.W - 1.6 or d > A.D - 2.2: y += 90; n, w, d = A.mide(None, y, n=n)
    lado = r.choice([-1, 1]); u = lado * max(A.W / 2 - w / 2 - .6, 0.); A.pon(None, u, .7 + d / 2, y, n=n); s = u - lado * (w / 2 + .3); s0, s1 = (A.x0 + .12, s) if lado > 0 else (s, A.x1 - .12); J, q = A.fila("palé combustible", s0, s1, .12, tope=1); q = q or 0.; A.fila("bidón", s0, s1, q + .25, h=.04, tuerce=30., tope=4); A.fila("garrafa", s0, s1, q + 1.2, h=.05, tope=5); A.pon("extintor", (s0 + s1) / 2, A.D - 1.9, 0.); A.pretil(A.D - .6, [-lado * (A.W / 2 - 1.3)], "sacos" if r.random() < .5 else None, ancho=2.); A.pon("carrete", u, .7 + d + 1.1) if A.D - d > 3.4 else None; A.suelo = "grava"


def _electricidad(A):
    """La estación eléctrica de la base: caseta de transformación o transformador a la vista, con su grupo de respaldo y los carretes de la red."""
    r = A.r; t = "caseta de barrio" if r.random() < .62 else "transformador"; n, w, d = A.mide(t)
    if n is None: return _generador(A)
    lado = r.choice([-1, 1]); u = lado * max(A.W / 2 - w / 2 - .5, 0.); j = A.pon(t, u, .45 + d / 2, 0., n=n); s = u - lado * (w / 2 + .4); s0, s1 = (A.x0 + .15, s) if lado > 0 else (s, A.x1 - .15); y = 90.; g, a, b = A.mide("generador", y)
    if a > s1 - s0: y = 0.; g, a, b = A.mide(None, y, n=g)
    A.pon("generador", (s0 + s1) / 2, .3 + b / 2, y, n=g) if g and a <= s1 - s0 else None; q = .6 + (b if g and a <= s1 - s0 else 0.); A.fila("bidón", s0, s1, q, h=.04, tuerce=30., tope=3); A.fila("carrete", s0, s1, q + 1., h=.15, tope=2); A.pon("extintor", s0 + .3, A.D - 1.7, 0.); A.suelo = "grava"; A.pretil(A.D - .6, [-lado * (A.W / 2 - 1.3)], None, ancho=2.)


def _radio(A):
    r = A.r; lado = r.choice([-1, 1]); u = lado * (A.W / 2 - 2.6); _lona(A, u, 2.9, 0., "toldo chico"); j = A.pon("mesa radio", u - .95, 1.1, 0.); A.pon("escritorio", u + .95, 1.1, 0.); [A.pon("silla", u + x, 2.3, 180., tuerce=15.) for x in (-.95, .95)]; j = A.pon("cajas munición", u + lado * 1.5, 4., 90.); A.deja(j, "cuaderno"); A.tarima(u - 1.95, u + 1.95, 5.6, 6.9)
    n, w, d = A.mide("antena grande"); q = -lado * (A.W / 2 - w / 2 - .5); f = .5 + d; j = A.pon(None, q, .5 + d / 2, 0., n=n) or A.pon("antena", -lado * (A.W / 2 - 2.2), 2.2); f = f if j is not None else 4.6; q = -lado * (A.W / 2 - 1.2); A.pon("generador chico", q, f + .7, 0.); A.pon("carrete", q + lado * 1.7, f + .7); A.pretil(A.D - .6, [u]) if A.D > 8.5 else None


def _agua(A):
    r = A.r; n, w, d = A.mide("aljibe"); lado = r.choice([-1, 1]); u = lado * max(A.W / 2 - w / 2 - .4, 0.); A.pon(None, u, .4 + d / 2, 0., n=n); s0, s1 = (A.x0 + .12, u - w / 2 - .25) if lado > 0 else (u + w / 2 + .25, A.x1 - .12); _, q = A.fila(["bidón lleno", "palé"] if s1 - s0 > 2.4 else "bidón lleno", s0, s1, .12); A.fila("garrafa", s0, s1, q + .3, h=.05, tope=9); A.fila("garrafa", s0, s1, q + .85, h=.05, tope=5); A.tarima(A.x0, A.x1, min(d + .6, A.D - 1.5), min(d + 1.95, A.D - .1)); A.pon("cubo", (s0 + s1) / 2, q + 1.7)


def _mortero(A):
    r = A.r; y = 180.; A.pon("mortero", 0., A.D / 2 + .3, y, fuera=.8); A.fila("cajas munición", A.x0 + .1, A.x1 - .1, .05, h=.08, tope=5, alto=.3)


def _descanso(A):
    r = A.r; k = r.random()
    if k < .5 and A.W > 8.8: _lona(A, 0., 2.7, 0.); [A.deja(A.pon(None, x, 2.7, 0., n="PicnicTable_01", tuerce=3.), "botellas", "cenicero") for x in (-2.2, 1.6)]; A.fila(["cajón"], A.x0 + .15, A.x0 + 2.2, .1, tope=1, alto=.6); A.pon("papelera", 3.8, .6); A.pon("bidón corte", A.x0 + .7, 4.6)
    elif k < .75: j = A.pon(None, 0., .3 + A.mide(None, n="SmokingShed_E_01_gray")[2] / 2, 0., n="SmokingShed_E_01_gray"); d = A.mide(None, n="SmokingShed_E_01_gray")[2]; A.pon("cubo", 1.6, d + .8); A.desorden(-1., d + .7, ["botellas", "papeles"], 2, .7); A.fila("leña", A.x0 + .1, -2.6, .1, tope=2)
    else: [A.pon(None, 0., 1. + 1.5 * i, 0., n="Clothesline01") for i in range(3)]; A.fila("bidón lleno", A.x0 + .1, A.x0 + 1.6, .1); A.pon("cubo", A.x0 + .5, 1.5); A.fila("cajón", A.x1 - 1.6, A.x1 - .1, .1, tope=1)


def _quema(A):
    r = A.r; A.fila("bidón corte", A.x0 + .15, A.x0 + 3.2, .15, h=.15, tuerce=30.); A.pon("palé", A.x0 + .8, 2.1, tuerce=6.); A.pon(None, 0., 2.6, r.uniform(0, 360), n="DirtPile_01_large"); A.pon(None, A.x1 - 2., 1.3, 0., n="GarbageStack_01_Short"); A.pon(None, A.x1 - 2., 3.2, r.uniform(0, 360), n="GarbageGeneric_01_plentiful"); A.desorden(0., 5., ["papeles", "cartones"], 3, 1.6); A.suelo = "tierra"


def _guardia(A):
    r = A.r; _lona(A, 0., 2.7, 0., "toldo chico" if A.W < 9 else "toldo mediano"); j = A.pon("mesa radio", -1.05, .75, 0.); A.pon("silla", -1.05, 1.95, 180., tuerce=14.); A.mesa(1.05, .85, 0., 1, ("cuaderno", "cenicero", "farol")); A.pon("armero", A.x1 - .6, 1.6, 270.); A.pon("cajas munición", A.x0 + .6, 1.4, 90.); A.pretil(A.D - .55, [0.], "sacos medios", ancho=1.8); A.pon("papelera", A.x0 + .45, 3.2); A.pon("silla", A.x1 - .8, 3.6, 300., tuerce=15.)


def _instruccion(A):
    r = A.r
    if r.random() < .5:                                        # galería: espaldón contra el muro, siluetas delante y tablas de tiradores
        n = int(A.W // 6.1); [A.pon(None, (i - (n - 1) / 2) * 6., 1.5, 0., n="DirtCover_01_long_v1", fuera=.6) for i in range(n)]; m = int((A.W - 2) // 2.4); [A.pon(None, (i - (m - 1) / 2) * 2.4, 3.8, 0., n="TargetInfantry_01") for i in range(m)]; k = int((A.W - 2) // 2.4); [A.pon(None, (i - (k - 1) / 2) * 2.4, A.D - 1.9, 0., n="Duckboard_01") for i in range(k)]; A.pon("cajas munición", A.x1 - .5, A.D - 2., 270.); A.pon("basura munición", 0., A.D - 1.6, 20.)
    else:                                                      # aula al aire libre: tablón, mástiles y bancos en filas
        A.pon("tablón", 0., .5, 0.); [A.pon("bandera", x, .5) for x in (-3., 3.)]; [A.pon(None, x, 3. + 1.5 * j, 0., n="BenchWooden_03", tuerce=2.) for j in range(3) for x in (-4., -2., 0., 2., 4.)]; A.fila("cajón", A.x0 + .15, A.x0 + 4., .12, alto=.4); A.fila("bidón", A.x1 - 3., A.x1 - .15, .12)
    A.suelo = "tierra"


def _acopio(A):
    """Almacenaje contra el muro: una sola clase de cosa por tanda, en hileras de la pared hacia fuera."""
    r = A.r; O = [["cajón grande", "cajón"], ["palé"], ["bidón"], ["neumático"], ["contenedor"], ["leña"], ["palé munición"], ["tablones"], ["ración"]]; q = np.array([3, 2, 2.4, 1.6, 1.6 if A.D > 4.4 and A.W > 6.5 else 0, .9 if not A.us else .2, 1.4, 1.2, 1.5]); T = O[int(r.choice(len(O), p=q / q.sum()))]; a = A.W * (r.uniform(.6, 1.) if A.W > 7 else 1.); s = r.choice([-1, 1]); u0, u1 = (A.x0 + .1, A.x0 + a - .1) if s < 0 else (A.x1 - a + .1, A.x1 - .1); alto = .35 if T[0] in ("cajón grande", "palé", "ración") else 0.; J, d = A.fila(T, u0, u1, .1, h=.06, alto=alto, tuerce=30. if T[0] == "bidón" else 1.5); v = .2 + d
    if d and v + d + .9 < A.D and T[0] not in ("contenedor", "tablones"): L = a * r.uniform(.35, .85); J, d = A.fila(T[:1], *((u0, u0 + L) if s < 0 else (u1 - L, u1)), v, h=.06, alto=alto, tuerce=30. if T[0] == "bidón" else 2.); v += d
    if T[0] == "tablones": A.pon("chapas", (u0 + u1) / 2, v + 1.1, 0.); A.pon("carretilla", u1 - .8, v + 1.2, 160.)
    e = (u1 if s < 0 else u0) - .5 * -s; A.desorden(np.clip(e, A.x0 + .6, A.x1 - .6), min(v + .4, A.D - .6), ["cubo", "papeles", "sacos vacíos", "cartones"], 2, .5) if r.random() < .6 else None


def _parapeto(A):
    """Banqueta de tiro: palés contra el muro para asomarse por encima, con su munición en un extremo."""
    r = A.r; s = r.choice([-1, 1]); q = 1.7; u, fin = (A.x0 + .1, A.x1 - .1 - q) if s > 0 else (A.x0 + .1 + q, A.x1 - .1)
    while u + 1.42 <= fin: A.pon(None, u + .71, .56, 90., n="Pallet_01_Pile"); u += 1.44
    j = A.pon("cajas munición", s * (A.W / 2 - .85), .6, 0.); A.pon("basura munición", s * (A.W / 2 - 2.4), 1.7, r.uniform(0, 360)) if r.random() < .5 else None; A.pon("silla", s * (A.W / 2 - 1.), 1.7, 180., tuerce=30.) if r.random() < .5 else None


def _casa(A):
    """Barracón o cochera de obra: al muro de espaldas, con su acera de tarima, bancos y cubos a la puerta."""
    n = A.Z["casa"]; B = box(n); d = B[5] - B[2]; w = B[3] - B[0]; h = 1.4 if A.Z["z"] in ("barracón", "jefatura") else .5; j = A.O.pon(n, *A.a(0., h + d / 2), A.g, centro=True, modo="casa"); f = h + d
    if j is None: return
    if A.Z["z"] in ("barracón", "jefatura"): x = w / 2 - 1.5; A.pon(None, -x, f + .7, 0., n="BenchWooden_03"); A.pon("papelera", -x + 1.6, f + .6); A.pon("cubo", x, f + .5); A.fila("leña", A.x0 + .1, -w / 2 - .1, 2., tope=1)
    else:                                                      # cochera: la boca libre y lo suyo contra los costados
        A.suelo = "grava"
        for s in (-1, 1):
            if A.W / 2 - w / 2 > 1.3: A.fila([["neumático"], ["bidón", "bidón lleno"], ["palé"], ["cajón"]][int(A.r.integers(4))], *((A.x0 + .1, -w / 2 - .1) if s < 0 else (w / 2 + .1, A.x1 - .1)), A.r.uniform(1., max(1.1, d - 4)), tope=1)


AMUEBLA = {"dormir": _dormir, "mando": _mando, "sanidad": _sanidad, "munición": _municion, "cubeto": _cubeto, "combustible": _combustible, "vehículos": _vehiculos, "taller": _taller, "suministros": _suministros, "letrinas": _letrinas, "cocina": _cocina, "generador": _generador, "electricidad": _electricidad, "radio": _radio, "agua": _agua, "mortero": _mortero, "descanso": _descanso, "quema": _quema, "guardia": _guardia, "instrucción": _instruccion, "acopio": _acopio, "parapeto": _parapeto, "barracón": _casa, "garaje": _casa, "jefatura": _casa, "cobertizo": _casa, "refugio": _casa}


def amuebla(O, F, Z):
    A = Alveolo(O, F, Z); AMUEBLA[Z["z"]](A); Z["mios"] = A.mios
    if A.suelo: O.manchas.append(([A.a(A.x0 - .2, .1), A.a(A.x1 + .2, .1), A.a(A.x1 + .2, A.D + 1.2), A.a(A.x0 - .2, A.D + 1.2)], A.suelo))
    return A
