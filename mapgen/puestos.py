"""Puestos pequeños: observatorios (OP), controles de carretera, campamentos y asentamientos de morteros.

Cada tipo tiene varios planteamientos y el sitio elige (analysis/composicion.py y las láminas de las referencias):
· OP: ceñido y denso (13 piezas por 100 m², 5 m de claro). Un nido, un claro con torre, dos bancales enfrentados, una terraza de rejilla
  sobre la roca, una línea quebrada que sigue la cresta, una casamata terrera, una torre calzada con sacos.
· Control: gobierna la carretera sin cortarla. Obstáculos al tresbolillo, nidos a los dos lados y algo donde vive quien vigila.
· Campamento: tiendas que miran a un sitio común: calle, arco en el lindero, cuadro o hilera.

Ejes propios: +z es el frente en un OP; en un control +z es la carretera; en un campamento se llega desde −z."""
import numpy as np

from . import critica
from .alveolos import amuebla
from .bases import helipuerto, sorteo
from .obra import MURO, Obra, box, mio, piezas, quad, rot, uno

polar = lambda a, R: np.array([np.sin(np.radians(a)), np.cos(np.radians(a))]) * R


def ficha(tipo, partido, bando, O, P, firme="tierra", **k): return {"tipo": tipo, "partido": partido, "bando": bando, "obra": O, "P": np.asarray(P, float), "firme": firme, "matas": k.pop("matas", []), **k}


def junto(O, t, c, v, n, u, y=0., sep=.1, fondo=None, **k):
    """Arrima una pieza a un muro: c origen en la cara del muro, v a lo largo, n hacia dentro, u sitio a lo largo."""
    nm = O.nombre(t) if t in O.gusto or piezas(t, O.b) else t
    if nm is None: return None
    B = box(nm); g = float(np.degrees(np.arctan2(n[0], n[1]))); e = quad(np.array([0, 0, *rot(y)[:, 0], (B[3] - B[0]) / 2, (B[5] - B[2]) / 2])); d = float(np.ptp(e[:, 1])) / 2; p = np.asarray(c) + np.asarray(v) * u + np.asarray(n) * (d + sep); return O.pon(nm, *p, g + y + O.r.normal(0, 3.), centro=True, **k)


def nido(O, c, g, R=2.6, abre=130., alto="curvo", arma=True, red=False, dentro=("cajas munición", "silla"), suelto=True):
    """Media luna de sacos que mira a g, abierta por detrás, con lo suyo apoyado en el parapeto."""
    r = O.r; c = np.asarray(c, float); I = O.arco(c, R, g - 180 + abre / 2, g + 180 - abre / 2, alto, "nido"); w = lambda a, d: c + polar(g + a, d)
    if arma and R > 2.3: n = O.nombre("ametralladora"); O.pon(n, *w(0, max(R - 1.75, .3)), g, centro=True, tag="arma")
    s = r.choice([-1, 1])
    for i, t in enumerate(dentro):
        a = s * (62 + 34 * i); n = O.nombre(t)
        if n: B = box(n); d = (B[5] - B[2]) / 2; O.pon(n, *w(a, R - .72 - d), g + a + 180 + r.normal(0, 8), centro=True)
    if R > 2.9: O.tarima(w(180, .5), g, 3.8, 1.3 if R < 3.6 else 2.5)
    if red: n = O.nombre("red chica" if R < 4.5 else "red grande"); O.pon(n, *w(170, .4), g + r.normal(0, 4), centro=True, cubre=True)
    if suelto:
        for _ in range(int(r.integers(1, 4))): O.pon(O.nombre("saco suelto"), *w(r.uniform(-90, 90), R + .75 + r.uniform(0, .35)), r.uniform(0, 360), centro=True)
        if r.random() < .6: O.pon(O.nombre("basura munición"), *w(-s * 70, max(R - 1.5, .5)), r.uniform(0, 360), centro=True)
    return I


def quebrada(O, Q, e, tag="muro", dy=0.): return O.cadena(np.asarray(Q, float), e, False, (), tag, dy)


def frente(O, Q, k, sep=5.5):
    """Obstáculos por delante, paralelos a la línea."""
    if k == "nada": return
    Q = np.asarray(Q, float)
    for a, b in zip(Q, Q[1:]):
        v = uno(b - a); n = np.array([-v[1], v[0]]); n = n if n[1] > 0 or abs(n[1]) < .05 and n[0] > 0 else -n; l = np.linalg.norm(b - a)
        if k == "espino": O.muro(a + n * sep + v * .6, b + n * sep - v * .6, "espino", "alambre", margen=.06)
        else:
            for s in np.arange(1.2, l - .5, 3.4): O.pon("CzechHedgehog_01_rusty", *(a + v * (s + O.r.normal(0, .3)) + n * (sep - 1. + O.r.normal(0, .3))), O.r.uniform(0, 90), centro=True, tag="erizo")


def vida(O, c, g, lado, n=2):
    """Donde descansa la escuadra: vivacs en fila, hoguera o cajones para sentarse, y sus cosas."""
    r = O.r; R = rot(g); c = np.asarray(c, float); nm = O.nombre("vivac"); w = box(nm)[3] - box(nm)[0] + .7
    for i in range(n): O.pon(nm, *(c + R @ np.array([(i - (n - 1) / 2) * w, 0.])), g + 180 * (r.random() < .3) + r.normal(0, 5), centro=True)
    q = c + R @ np.array([0, 3.4]); j = O.pon(O.nombre("hoguera"), *q, r.uniform(0, 360), centro=True)
    if j is not None:
        for a in r.permutation([20, 140, 260])[:2]: O.pon(O.nombre("banco") if r.random() < .5 else O.nombre("cajón"), *(q + polar(g + a, 1.75)), g + a + r.normal(0, 7), centro=True)
        O.pon(O.nombre("botellas"), *(q + polar(g + 80, 1.1)), 0., centro=True)


# ---------------------------------------------------------------- observatorios
def _op_nido(r, O):
    """Un nido grande bajo red, con su tarima y la radio, y un ramal corto a un lado."""
    R = r.uniform(3.4, 4.6); s = r.choice([-1, 1]); nido(O, (0, 0), 0., R, r.uniform(110, 150), "curvo", True, True, ("mesa radio", "cajas munición", "silla")); a = polar(s * 98, R) + [0, -.4]; b = a + polar(s * 98 + s * r.uniform(5, 30), r.uniform(6, 10)); quebrada(O, [a, b], "sacos medios"); v = uno(b - a); n = np.array([v[1], -v[0]]); n = n if n[1] < 0 else -n; f = a + n * .65; l = np.linalg.norm(b - a)
    J = junto(O, "cajas munición", f, v, n, l * .35); junto(O, "cajas munición", f, v, n, l * .35 + 1.3); junto(O, "palé munición", f, v, n, l - 1.2); O.encima(J, "farol") if J is not None else None; vida(O, polar(180 - s * 25, R + 5.2), 0., s, int(r.integers(1, 3))); k = str(r.choice(["espino", "erizos", "nada"])); frente(O, [polar(-60, R + .5), polar(-20, R + 1.5), polar(20, R + 1.5), polar(60, R + .5)], k)
    return [polar(t, 9.5 if abs(t) < 100 else 11.5) for t in range(-180, 180, 30)]


def _op_claro(r, O):
    """Claro de tierra pisada ceñido por un muro que sigue el borde: torre en una esquina, red sobre otra y salida atrás."""
    n = int(r.integers(6, 8)); a, b = r.uniform(8.5, 11.5), r.uniform(6.5, 9.); T = np.sort((np.arange(n) + r.uniform(-.22, .22, n)) / n * 360 + 180. / n + 180); P = np.array([polar(t, 1.) * [a, b] * r.uniform(.9, 1.1) for t in T]); P = P[::-1]; e = str(r.choice(["sacos medios", "sacos", "sacos medios"])); L = [np.linalg.norm(P[(i + 1) % n] - P[i]) for i in range(n)]; m = [(P[i] + P[(i + 1) % n])[1] for i in range(n)]; i0 = int(np.argmin(m)); O.cadena(P, e, True, [(i0, L[i0] / 2, 2.6)]); cen = P.mean(0); t = MURO[e]["t"]
    nm = O.nombre("torre chica"); B = box(nm); hecho = False; orden = sorted(range(n), key=lambda i: -P[i][1])
    for i in orden[:3]:
        for d in np.arange(2.2, 9., .3):
            q = P[i] + uno(cen - P[i]) * d; j = O.pon(nm, *q, float(np.degrees(np.arctan2(*(P[i] - cen)))) if box(nm)[3] - box(nm)[0] < 4 else 0., centro=True, modo="recto", tag="torre")
            if j is not None: hecho = True; break
        if hecho: break
    k = [i for i in orden if not hecho or np.linalg.norm(P[i] - q) > 7]; c = P[k[0]] if k else P[orden[-1]]; g = float(np.degrees(np.arctan2(*(c - cen)))); w = c + uno(cen - c) * 3.1; O.pon(O.nombre("red chica"), *w, g, centro=True, cubre=True); j = O.pon(O.nombre("mesa radio"), *(c + uno(cen - c) * 2.4), g + 180, centro=True); O.pon(O.nombre("silla"), *(c + uno(cen - c) * 3.5), g + r.normal(0, 12), centro=True)
    for i in r.permutation(n):                                 # a lo largo del muro, tandas de una cosa; la mitad de los lienzos queda desnuda
        A, B_ = P[i], P[(i + 1) % n]; l = L[i]
        if i == i0 or r.random() < .45: continue
        v = (B_ - A) / l; m_ = np.array([-v[1], v[0]]); m_ = m_ if m_ @ (cen - A) > 0 else -m_; tt = str(r.choice(["cajas munición", "cajón", "bidón", "palé munición", "garrafa"])); u = r.uniform(1.2, max(1.3, l - 4))
        for _ in range(int(r.integers(2, 5))): N = O.nombre(tt); wd = box(N)[3] - box(N)[0]; junto(O, tt, A + m_ * t, v, m_, u + wd / 2); u += wd + .1
    k = str(r.choice(["espino", "erizos", "erizos", "nada"])); F = [P[i] for i in range(n) if P[i][1] > 0]; F.sort(key=lambda p: p[0]); frente(O, F, k, r.uniform(3.5, 6.)); return [cen + (p - cen) * 1.3 for p in P]


def _op_bancales(r, O):
    """Dos medias lunas escalonadas que se cubren entre sí, unidas por un ramal, con toldo y vida detrás."""
    d = r.uniform(5.5, 8.); s = r.choice([-1, 1]); A, B = np.array([-s * d, r.uniform(1, 3)]), np.array([s * d, r.uniform(-2., .5)]); g = r.uniform(18, 38); nido(O, A, -s * g, r.uniform(2.6, 3.2), 140., "curvo", True, r.random() < .7); nido(O, B, s * g, r.uniform(2.4, 3.), 150., "curvo", True, False, ("cajas munición",)); p, q = A + [s * 3.4, -1.], B + [-s * 3.4, -.6]; m = (p + q) / 2 + [0, r.uniform(1.6, 3.)]; quebrada(O, [p, m, q], "parapeto" if r.random() < .5 else "sacos medios")
    v = uno(q - m); n = np.array([v[1], -v[0]]); n = n if n[1] < 0 else -n; f = m + n * .65; junto(O, "cajas munición", f, v, n, 1.4); junto(O, "cajas munición", f, v, n, 2.75); O.pon(O.nombre("toldo chico"), *((p + q) / 2 + [0, -5.]), r.normal(0, 4), centro=True, cubre=True); c = (p + q) / 2 + [0, -5.]; j = O.pon(O.nombre("mesa"), *c, 90., centro=True); [O.pon(O.nombre("silla"), *(c + [x, .2]), y, centro=True) for x, y in ((-1.1, 90.), (1.1, 270.))]; O.encima(j, "cuaderno") if j is not None else None; vida(O, c + [s * 6., -1.], 0., s, int(r.integers(1, 3))); frente(O, [A + [-s * 2, 3], (A + B) / 2 + [0, 4.5], B + [s * 2, 3.5]] if s > 0 else [B + [s * 2, 3.5], (A + B) / 2 + [0, 4.5], A + [-s * 2, 3]], str(r.choice(["espino", "erizos", "nada"])))
    return [np.array(p_) for p_ in ((-d - 5, -8), (d + 5, -8), (d + 6, 2), (d + 2, 7), (-d - 2, 7), (-d - 6, 2))]


def _op_terraza(r, O):
    """Terraza de rejilla con pretil a tres lados, asomada a la cuesta: poca cosa y toda contra el pretil."""
    w, d = 3.84 * int(r.integers(2, 4)), 1.27 * int(r.integers(4, 7)); O.tarima((0, 0), 0., w, d); s = r.choice([-1, 1]); a, b, h = w / 2 + .75, d / 2 + .75, r.uniform(.4, .9); quebrada(O, [(-a, -b * h * (1 if s > 0 else .2)), (-a, b), (a, b), (a, -b * h * (1 if s < 0 else .2))], "sacos medios" if r.random() < .6 else "parapeto"); f = np.array([-w / 2 - .1, d / 2 + .1]); v, n = np.array([1., 0]), np.array([0., -1.]); j = junto(O, "mesa radio" if r.random() < .5 else "mesa", f, v, n, w * (.25 if s > 0 else .75)); junto(O, "silla", f, v, n, w * (.25 if s > 0 else .75), 0., 1.1); u = w * (.55 if s > 0 else .1)
    for t in ("cajas munición", "cajas munición", "cajón"): junto(O, t, f, v, n, u + .65); u += 1.35
    O.pon(O.nombre("red chica" if w < 9 else "red grande"), 0., -.2, 0., centro=True, cubre=True); O.pon(O.nombre("ametralladora"), s * w * .3, b + .1, 0., centro=True, cubre=False); vida(O, (-s * (w / 2 - 1), -b - 7.), 0., s, int(r.integers(1, 3))); frente(O, [(-a, b + .5), (a, b + .5)], str(r.choice(["espino", "nada", "nada"])), 4.); return [np.array(p) for p in ((-a - 3, -b - 10), (a + 3, -b - 10), (a + 3, b + 3), (-a - 3, b + 3))]


def _op_quebrada(r, O):
    """Línea de tiradores en quiebros a lo largo de la cresta, con pozos en los vértices y el abrigo a cubierto detrás."""
    n = int(r.integers(4, 6)); x = np.linspace(-1, 1, n) * r.uniform(11, 16); z = np.array([(1.8 if i % 2 else -.6) + r.normal(0, .5) - .028 * x[i] ** 2 * r.uniform(.5, 1.) for i in range(n)]); Q = np.c_[x, z]; quebrada(O, Q, str(r.choice(["sacos medios", "parapeto", "sacos medios"]))); k = int(np.argmax(z)); O.pon(O.nombre("ametralladora"), *(Q[k] + [0, -1.7]), 0., centro=True)
    for i in range(n - 1):
        a, b = Q[i], Q[i + 1]; v = uno(b - a); m = np.array([v[1], -v[0]]); m = m if m[1] < 0 else -m; l = np.linalg.norm(b - a); f = a + m * .65; t = str(r.choice(["rejilla", "cajas munición", "cajón", ""], p=[.4, .3, .15, .15]))
        if t == "rejilla": O.tarima(a + v * l / 2 + m * 1.35, float(np.degrees(np.arctan2(-v[1], v[0]))), min(l - 1.5, 7.7), 1.27)
        elif t: [junto(O, t, f, v, m, 1.6 + 1.35 * q) for q in range(int(r.integers(1, 4)))]
    s = r.choice([-1, 1]); c = np.array([s * r.uniform(3, 6), Q[:, 1].min() - 6.]); O.pon(O.nombre("toldo mediano"), *c, r.normal(0, 5), centro=True, cubre=True); nm = O.nombre("cajas munición"); [O.pon(O.nombre("cajas munición"), *(c + [i * 1.32 - 2.6, 1.2]), 0., centro=True) for i in range(3)]; j = O.pon(O.nombre("mesa radio"), *(c + [2.4, 1.]), 180., centro=True); O.pon(O.nombre("silla"), *(c + [2.4, -.2]), 0., centro=True); vida(O, c + [-s * 9., -.5], 0., s, int(r.integers(2, 4))); frente(O, Q, str(r.choice(["espino", "erizos", "espino"])), r.uniform(5, 8)); return [np.array(p) for p in ((x[0] - 3, c[1] - 5), (x[-1] + 3, c[1] - 5), (x[-1] + 4, 3), (0, 7), (x[0] - 4, 3))]


def _op_casamata(r, O):
    """Casamata con su faldón de sacos y tierra echada a los lados; a la espalda, un patinillo con red."""
    N = [n for n in (("Bunker_01_1fp_Camo", "Bunker_01_1fp") if O.b != "US" else ("Bunker_01_1fp",)) if mio(n)]; nm = str(r.choice(N)); B = box(nm); w, d = B[3] - B[0], B[5] - B[2]; O.pon(nm, 0., 0., 0., centro=True, modo="recto", tag="búnker"); z = d / 2
    for s in (-1, 1): O.pon("DirtCover_01_long_v1", s * (w / 2 + 2.), z - 1.9, s * 82., centro=True)
    s = r.choice([-1, 1]); X = w / 2 + .5; C = [(-s * X, -z + 1.2), (-s * X, -z - 4.6), (s * (w / 2 - 1.4), -z - 4.6)]; quebrada(O, C if s > 0 else C[::-1], "sacos medios"); C = [(s * X, -z + 1.2), (s * X, -z - 2.6)]; quebrada(O, C if s < 0 else C[::-1], "sacos medios"); O.pon(O.nombre("red chica"), 0., -z - 2.2, 0., centro=True, cubre=True); f = np.array([-w / 2 - .1, -z - 3.9]); [junto(O, "cajas munición", f, (1., 0.), (0., 1.), 1. + 1.35 * i) for i in range(2)]; O.pon(O.nombre("silla"), s * -1.4, -z - .7, 180., centro=True); vida(O, (-s * 6.5, -z - 6.), 0., s, 2); frente(O, [(-w / 2 - 4, z), (w / 2 + 4, z)], "espino" if r.random() < .6 else "erizos", 6.); return [np.array(p) for p in ((-10, -z - 10), (9, -z - 10), (8, z + 2), (0, z + 5), (-8, z + 2))]


def _op_caseta(r, O):
    """Caseta de guardia con una torre al lado, abrazadas por una herradura de sacos que nace en la pared."""
    n = "GuardHouse_01" if mio("GuardHouse_01") else None
    if n is None: return _op_torre(r, O)
    B = box(n); w, d = B[3] - B[0], B[5] - B[2]; s = r.choice([-1, 1]); O.pon(n, 0., 0., 0., centro=True, modo="casa", tag="caseta"); R = r.uniform(5., 6.4); c = np.array([s * (w / 2 + R - 1.4), 1.]); f = 180. / np.pi * np.arccos((R - 1.9) / R) if R > 1.9 else 60.; g = 90. * s; O.arco(c, R, g - (180 - f), g + (180 - f), str(r.choice(["curvo", "sacos medios"])), "nido"); O.pon(O.nombre("torre chica"), *(c + polar(g - s * 38, R - 2.6)), g - s * 38 + 180, centro=True, modo="recto", tag="torre")
    a = g + s * 40; O.pon(O.nombre("ametralladora"), *(c + polar(a, R - 1.75)), a, centro=True, tag="arma"); a = g + s * 95; [O.pon(O.nombre("cajas munición"), *(c + polar(a + i * 15, R - 1.25)), a + i * 15 + 180, centro=True) for i in range(2)]; O.pon(O.nombre("banco"), -s * (w / 2 - 1.6), d / 2 + .5, 0., centro=True); O.pon(O.nombre("bidón corte"), -s * (w / 2 + .5), 1., 0., centro=True); O.pon(O.nombre("cubo"), s * (w / 2 - .6), -d / 2 - .5, 0., centro=True)
    O.manchas.append(([c + polar(t, R - .4) for t in range(0, 360, 30)], "tierra")); frente(O, [(-w / 2 - 2, d / 2 + 2), (w / 2 + 6, d / 2 + 3)] if s > 0 else [(-w / 2 - 6, d / 2 + 3), (w / 2 + 2, d / 2 + 2)], str(r.choice(["erizos", "nada"])), 5.); x = w / 2 + 2 * R; return [np.array(p) for p in ((-w / 2 - 3 if s > 0 else -x, -d / 2 - 4), (x if s > 0 else w / 2 + 3, -d / 2 - 4), (x if s > 0 else w / 2 + 3, d / 2 + 4), (-w / 2 - 3 if s > 0 else -x, d / 2 + 4))]


def _op_torre(r, O):
    """Torre calzada con sacos, foco y un abrigo pequeño a su sombra."""
    nm = O.nombre("torre" if r.random() < .5 else "torre chica"); B = box(nm); w, d = B[3] - B[0], B[5] - B[2]; O.pon(nm, 0., 0., 0., centro=True, modo="recto", tag="torre"); a, b = max(w / 2 + 1.2, 3.), max(d / 2 + 1.2, 3.); s = r.choice([-1, 1]); Q = [(-a, -b), (-a, b), (a, b), (a, -b)]; quebrada(O, Q, "sacos medios" if r.random() < .7 else "sacos"); f = np.array([-s * (a + .65), -b]); v, n = np.array([0., 1.]), np.array([-s, 0.]); t = str(r.choice(["cajón", "bidón", "cajas munición"])); [junto(O, t, f, v, n, 1. + 1.35 * i) for i in range(int(r.integers(2, 4)))]; c = np.array([s * (a + 3.6), -1.]); O.pon(O.nombre("toldo pequeño"), *c, 90., centro=True, cubre=True); j = O.pon(O.nombre("mesa radio"), *(c + [-s * 1.2, 0]), 90. * -s + 180, centro=True); O.pon(O.nombre("silla"), *(c + [s * .1, 0]), -90. * s, centro=True); O.pon(O.nombre("generador chico"), s * (a + 1.2), -b - .4, 0., centro=True); O.pon(O.nombre("foco"), -s * (a + 1.9), b + .6, 45. * -s, centro=True) if r.random() < .5 else None; vida(O, (0., -b - 6.), 0., s, int(r.integers(1, 3))); frente(O, [(-a - 2, b), (a + 2, b)], str(r.choice(["erizos", "espino", "nada"])), 5.); return [np.array(p) for p in ((-a - 5, -b - 9), (a + 6.5, -b - 9), (a + 6.5, b + 3), (-a - 5, b + 3))]


OP = {"nido": _op_nido, "claro": _op_claro, "bancales": _op_bancales, "terraza": _op_terraza, "quebrada": _op_quebrada, "casamata": _op_casamata, "torre": _op_torre, "caseta": _op_caseta}
# qué pide cada sitio: cumbre redonda, cresta larga, ladera, bosque o borde de camino
OP_SITIO = {"cumbre": {"claro": 3, "torre": 2, "bancales": 1.5, "terraza": 1, "nido": 1}, "cresta": {"quebrada": 3, "bancales": 2, "claro": 1.5, "terraza": 1, "torre": 1}, "ladera": {"terraza": 2.5, "nido": 2.5, "casamata": 1.5, "bancales": 1}, "bosque": {"nido": 2.5, "claro": 1.5, "casamata": 1.5, "quebrada": 1}, "camino": {"caseta": 3, "torre": 2, "casamata": 1.5, "nido": 1.5, "claro": 1}}


# ---------------------------------------------------------------- controles
def _garita(O, s, x, z, g):
    """Garita ceñida por sacos hasta la ventana."""
    n = "GuardBox_01_beige" if O.b != "US" else "GuardBox_01_blue"; O.pon(n, x, z, g, centro=True, modo="recto", tag="garita"); R = rot(g); c = np.array([x, z]); Q = [c + R @ np.array(p) for p in ((-1.6, .1), (-1.6, 1.58), (1.6, 1.58), (1.6, -.8))]; quebrada(O, Q, "sacos medios")


def _tresbolillo(O, hw, zs, s0=1, pieza=None):
    """Media calzada cortada, luego la otra: se pasa haciendo eses y despacio."""
    r = O.r; P = pieza or sorteo(r, {"bloques": 1., "erizos": 1., "sacos": .7}); s = s0
    for z in zs:
        if P == "bloques": n = "CNCBlock" if mio("CNCBlock") else "RoadBlock_01"; w = 2.54 if n == "CNCBlock" else 2.2; k = max(1, int((hw + 1.2) // w)); [O.pon(n, s * (hw + 1.1 - w * (i + .5)), z, r.normal(0, 1.5), centro=True, tag="corte") for i in range(k)]
        elif P == "erizos": [O.pon("CzechHedgehog_01_rusty", s * (hw + .4 - 1.9 * i), z + r.normal(0, .15), r.uniform(0, 90), centro=True, tag="corte") for i in range(max(1, int((hw + .8) // 1.9)))]
        else: O.muro((s * (hw + 1.4), z), (s * .15, z), "sacos medios", "corte")
        O.pon("ConeTraffic_01_red", s * -.35, z - .7, 0., centro=True); O.pon("ConeTraffic_01_red", s * -.35, z + .7, 0., centro=True); s = -s


def _señales(O, hw, z):
    for s, y in ((1, 0.), (-1, 180.)): O.pon("SignCheckpoint_01_stop", s * (hw + 1.2), s * -z, y + 180., centro=True, modo="recto", tag="señal")


def _alas(O, hw, z, l, e="espino"):
    for s in (-1, 1): O.muro((s * (hw + 6.5), z), (s * (hw + 6.5 + l * O.r.uniform(.7, 1.2)), z + O.r.normal(0, 1.5)), e, "alambre", margen=.05)


def _cn_portal(r, O, hw):
    """Dos nidos a la misma altura mirando a un lado y otro del camino, corte al tresbolillo entre ellos y alas de alambre."""
    x = hw + 3.7; s = r.choice([-1, 1]); nido(O, (s * x, 5.), 0., 2.6, 150., "curvo", True, r.random() < .6); nido(O, (-s * x, -5.), 180., 2.6, 150., "curvo", True, False, ("cajón", "silla")); d = r.uniform(12, 15); _tresbolillo(O, hw, (-d, 0., d), s); _garita(O, s, -s * (hw + 3.2), 3.5, 90. * s) if r.random() < .7 else None; _alas(O, hw, 6., r.uniform(8, 14)); _señales(O, hw, d + 12); O.pon(O.nombre("bidón corte"), s * (hw + 1.9), -1.5, 0., centro=True); c = np.array([s * (x + 2.4), -4.]); amuebla(O, {"bando": O.b, "pretil": "sacos medios"}, {"z": "guardia", "o": c + [s * 3.6, 0], "g": -90. * s, "W": 9.5, "D": 6.8, "cerrado": (0, 0)}); O.muro(c + [s * 4.25, -4.8], c + [s * 4.25, 4.8], "sacos medios", "muro"); return x + 9.


def _cn_patio(r, O, hw):
    """Patio de registro a un lado: tres muros abiertos a la carretera, con tienda, mesa y sitio para apartar un coche."""
    e = str(r.choice(["hesco", "sacos", "hesco bajo"] if O.b == "US" else ["sacos", "sacos medios", "hormigón"])); s = r.choice([-1, 1]); w = r.uniform(18, 24); d = r.uniform(12.5, 15.5); t = MURO[e]["t"]; x0 = hw + 2.2; x1 = x0 + d; Q = [(s * x0, -w / 2), (s * x1, -w / 2), (s * x1, w / 2), (s * x0, w / 2)]; quebrada(O, Q if s > 0 else Q[::-1], e); F = {"bando": O.b, "pretil": "sacos medios"}; k = r.choice([-1, 1])
    A = {"z": str(r.choice(["guardia", "descanso"])), "o": np.array([s * (x1 - t), k * (w / 2 - t - 4.8)]), "g": -90. * s, "W": 9., "D": 6.8, "cerrado": (1, 1)}; amuebla(O, F, A); B_ = {"z": str(r.choice(["generador", "acopio", "agua"])), "o": np.array([s * (x1 - t), -k * (w / 2 - t - 4.4)]), "g": -90. * s, "W": 8.2, "D": 6.5, "cerrado": (1, 1)}; amuebla(O, F, B_); nido(O, (-s * (hw + 3.6), k * 6.), 0. if k > 0 else 180., 2.6, 150., "curvo", True, r.random() < .5); nb = O.nombre("búnker"); O.pon(nb, s * (x0 + 2.), -k * (w / 2 + t * .5 + 2.2), 180. if k > 0 else 0., centro=True, modo="recto", tag="búnker") if r.random() < .7 else None; g = r.uniform(11, 14); _tresbolillo(O, hw, (-g, g) if r.random() < .5 else (-g - 5, 0, g + 5), s); O.muro((-s * (hw + 6.8), k * 6.), (-s * (hw + r.uniform(14, 19)), k * 6. + r.normal(0, 1.5)), "espino", "alambre", margen=.05); _señales(O, hw, g + 16); return x1 + 3.


def _cn_herraduras(r, O, hw):
    """Herraduras enfrentadas y corridas a lo largo de la carretera: ninguna tira contra la otra."""
    d = r.uniform(7., 11.); s = r.choice([-1, 1]); R = r.uniform(3., 3.9)
    for q in (-1, 1): c = np.array([q * s * (hw + R + 1.8), q * d]); nido(O, c, -90. * q * s + q * s * 0, R, 170., "curvo" if r.random() < .6 else "sacos medios", True, r.random() < .5, ("mesa radio", "silla", "cajas munición")); O.muro(c + [q * s * -1., q * (R + 1.6)], c + [q * s * 6., q * (R + 1.6)], "sacos medios", "ala")
    _tresbolillo(O, hw, (-d - 9, -3., d + 4), -s); c = np.array([s * (hw + 8.5), -d + 1.]); O.muro(c + [s * 3.4, -5.], c + [s * 3.4, 5.], "sacos medios", "muro"); amuebla(O, {"bando": O.b, "pretil": "sacos medios"}, {"z": "descanso", "o": c + [s * 2.75, 0], "g": -90. * s, "W": 9.6, "D": 5.5, "cerrado": (0, 0)}); _señales(O, hw, d + 20); return hw + 13.


def _cn_curva(r, O, hw):
    """Muro largo en arco por fuera de la calzada, con el nido en medio, y un corte antes y otro después."""
    s = r.choice([-1, 1]); R = r.uniform(12, 17); c = np.array([s * (hw + 2.6 - R + 4.), 0.]); a = 90. * s; f = r.uniform(34, 46); e = "sacos medios"; O.arco(c + [s * 0., 0], R, a - f, a + f, e, "muro"); q = c + polar(a, R - 3.4)
    for i, t in enumerate(("cajas munición", "cajas munición", "cajón", "bidón")): b = a - 16 + 6.2 * i; n = O.nombre(t); O.pon(n, *(c + polar(b, R - .72 - (box(n)[5] - box(n)[2]) / 2)), b + 180, centro=True)
    O.pon(O.nombre("red chica"), *(c + polar(a + f * .55, R - 2.8)), a + f * .55, centro=True, cubre=True); b = a + f * .55; j = O.pon(O.nombre("mesa radio"), *(c + polar(b, R - 1.4)), b + 180, centro=True); O.pon(O.nombre("silla"), *(c + polar(b, R - 2.6)), b, centro=True); z = r.uniform(4, 7) * r.choice([-1, 1]); nido(O, (-s * (hw + 3.6), z), 0. if z > 0 else 180., 2.6, 150.); y = -s * (hw + 9.5); O.muro((y, -z - 5.), (y, -z + 5.), "sacos medios", "muro"); amuebla(O, {"bando": O.b, "pretil": "sacos medios"}, {"z": str(r.choice(["guardia", "descanso"])), "o": np.array([y + s * .65, -z]), "g": 90. * s, "W": 9.4, "D": 6.6, "cerrado": (0, 0)}); d = r.uniform(11, 14); _tresbolillo(O, hw, (-d, d), s); _señales(O, hw, d + 14); return hw + 11.


def _cn_isla(r, O, hw):
    """Carretera ancha: una isla de bloques en el eje parte los sentidos, con un búnker en cada punta; a un lado, el apartadero de registro con su herradura."""
    l = r.uniform(17, 25); a = 1.5; n = "CNCBlock" if mio("CNCBlock") else "RoadBlock_01"; w = 2.54 if n == "CNCBlock" else 2.2; s = r.choice([-1, 1]); k = int(l // w); z = lambda i: (i - (k - 1) / 2) * w; hueco = int(r.integers(1, max(2, k - 2)))
    for q in (-1, 1): [O.pon(n, q * a, z(i), 90. + r.normal(0, .8), centro=True, tag="corte") for i in range(k) if not (q == s and i == hueco)]
    nb = O.nombre("búnker"); B = box(nb); bd = B[5] - B[2]; bw = B[3] - B[0]; e = k * w / 2
    for q in (-1, 1): O.pon(nb, 0., q * (e + bd / 2 + .03), 0. if q > 0 else 180., centro=True, modo="recto", tag="búnker") if bw < 4.6 else O.arco((0., q * (e + .3)), 1.62, -102 + 90 * (1 - q), 102 + 90 * (1 - q), "curvo", "nido"); [O.pon("Dragonsteeth_01_new", x, q * (e + bd + 2.4 + abs(x)* -.6), r.uniform(0, 90), centro=True, tag="erizo") for x in (-1.2, 1.2)]; [O.pon("ConeTraffic_01_red", 0., q * (e + bd + 5. + 4.5 * i), 0., centro=True) for i in range(3)]
    x = hw + 4.6; nido(O, (s * x, r.uniform(-7, 7)), -90. * s, 3., 170., "sacos medios" if r.random() < .5 else "curvo", True, r.random() < .7, ("mesa radio", "silla", "cajas munición")); y = -s * (hw + 9.); O.muro((y, -5.), (y, 5.), "sacos medios", "muro"); amuebla(O, {"bando": O.b, "pretil": "sacos medios"}, {"z": str(r.choice(["guardia", "descanso", "generador"])), "o": np.array([y + s * .65, 0.]), "g": 90. * s, "W": 9.4, "D": 6.4, "cerrado": (0, 0)}); [O.pon("CzechHedgehog_01_rusty", -s * (hw + 1.6), v, r.uniform(0, 90), centro=True, tag="erizo") for v in (-e - 3, -e - .6, e + .6, e + 3)]; _señales(O, hw, e + 26); return hw + 11.


CONTROL = {"isla": _cn_isla, "portal": _cn_portal, "patio": _cn_patio, "herraduras": _cn_herraduras, "curva": _cn_curva}


# ---------------------------------------------------------------- campamentos
def _tienda(O, n, p, g, suya=True):
    """Una tienda con su lecho de tierra y lo que se deja a la puerta."""
    r = O.r; j = O.pon(n, *p, g + (180. if O.b == "US" else 0.) + r.normal(0, 1.4), centro=True, tag="tienda")
    if j is None: return None
    B = box(n); w, d = B[3] - B[0], B[5] - B[2]; R = rot(g); q = lambda u, v: np.asarray(p) + R @ np.array([u, v]); O.manchas.append(([q(-w / 2 - 1., -d / 2 - .8), q(w / 2 + 1., -d / 2 - .8), q(w / 2 + 1., d / 2 + 2.4), q(-w / 2 - 1., d / 2 + 2.4)], "tierra"))
    if suya:
        s = r.choice([-1, 1]); O.tarima(q(0, d / 2 + .8), g, 3.84, 1.27) if r.random() < .6 else None; T = str(r.choice(["cajón", "bidón lleno", "cajas munición", "silla", "carrete"])); m = O.nombre(T); b = box(m); j = O.pon(m, *q(s * (w / 2 - .8), d / 2 + .25 + (b[5] - b[2]) / 2), g + r.normal(0, 6), centro=True); O.encima(j, str(r.choice(["botellas", "farol", "cuaderno", "cenicero"]))) if j is not None and T != "silla" else None
        if r.random() < .5: O.pon(O.nombre("generador chico" if r.random() < .4 else "garrafa"), *q(-s * (w / 2 + .5), r.uniform(-d / 4, d / 4)), g + 90, centro=True)
        if r.random() < .35: O.pon(O.nombre("cubo"), *q(-s * (w / 2 - .5), d / 2 + .4), 0., centro=True)
    return j


def _servicio(O, z, c, g, W, D, e="sacos medios"):
    """Un servicio del campamento con su propio respaldo: pantalla de red o murete."""
    R = rot(g); c = np.asarray(c, float); q = lambda u, v: c + R @ np.array([u, v]); O.muro(q(-W / 2, -D / 2 - MURO[e]["t"] - .05), q(W / 2, -D / 2 - MURO[e]["t"] - .05), e, "respaldo"); amuebla(O, {"bando": O.b, "pretil": "sacos medios"}, {"z": z, "o": q(0, -D / 2), "g": g, "W": W, "D": D, "cerrado": (0, 0)})


SERVICIO = {"cocina": (20., 11.8), "letrinas": (9.5, 6.4), "generador": (8.4, 6.6), "agua": (8., 6.4), "suministros": (14., 9.6), "cubeto": (9.5, 8.8), "descanso": (10., 6.), "vehículos": (18., 9.), "sanidad": (12., 13.)}


def _tiendas(O): N = O.nombre("tienda"); B = box(N); return B[3] - B[0], B[5] - B[2]


def _cp_calle(r, O, n):
    """Dos hileras enfrentadas a una avenida que se cierra al fondo con la tienda de mando."""
    w, d = _tiendas(O); k = max(2, n // 2); a = r.uniform(5.5, 8.); p = w + r.uniform(1.6, 3.2); L = k * p
    for s in (-1, 1): m = k - (s > 0 and r.random() < .4); [_tienda(O, O.nombre("tienda"), (s * (a + d / 2), 4 + p * (i + .5) + r.normal(0, .3)), -90. * s) for i in range(m)]
    N = O.nombre("mando"); B = box(N); z = 4 + L + 3.5 + (B[5] - B[2]) / 2; _tienda(O, N, (r.uniform(-1, 1), z), 180.); S_ = [str(x) for x in r.permutation(["letrinas", "generador", "agua", "suministros", "descanso", "cubeto"])]; s = r.choice([-1, 1]); W, D = SERVICIO[S_[0]]; _servicio(O, S_[0], (s * ((B[3] - B[0]) / 2 + 3 + W / 2), z), 180., W, D); W, D = SERVICIO[S_[1]]; _servicio(O, S_[1], (-s * ((B[3] - B[0]) / 2 + 3 + W / 2), z + 1), 180., W, D, "red"); W, D = SERVICIO["cocina"] if n > 5 else SERVICIO["suministros"]; _servicio(O, "cocina" if n > 5 else "suministros", (s * (a + d + 5. + D / 2), 4 + L * .45), -90. * s, W, D); O.rodadas.append(((0, -8), (0, 4 + L), 4.5)); O.pon(O.nombre("bandera"), 2.4, 4 + L + 1., 0., centro=True); x = a + d + 4; return [(-x - 4, -4), (x + 4, -4), (x + 6, z + 6), (-x - 6, z + 6)]


def _cp_arco(r, O, n):
    """Tiendas en arco contra el lindero mirando a un claro con la cocina en medio."""
    w, d = _tiendas(O); p = w + r.uniform(1.8, 3.4); R = max(p * n / np.radians(r.uniform(150, 200)), 14.); f = np.degrees(p * n / R); c = np.array([0., 6.]); [_tienda(O, O.nombre("tienda"), c + polar(-f / 2 + f * (i + .5) / n, R + d / 2), 180. - f / 2 + f * (i + .5) / n) for i in range(n)]; q = O.pon(O.nombre("toldo grande"), *(c + [0, R * .18]), r.uniform(-12, 12), centro=True, cubre=True); g = c + [0, R * .18]; [O.pon("PicnicTable_01", *(g + [x, y]), r.normal(0, 3), centro=True) for x in (-2.6, 0, 2.6) for y in (-2.4, 1.6)]; O.pon(O.nombre("cocina"), *(g + [0, 7.4]), 90., centro=True); s = r.choice([-1, 1]); a = f / 2 + 8; T = [str(x) for x in r.permutation(["letrinas", "generador", "agua", "cubeto", "suministros"])]
    for i, q in enumerate((s, -s)): W, D = SERVICIO[T[i]]; b = q * (a + np.degrees((W / 2 + 1.5) / (R + 4))); _servicio(O, T[i], c + polar(b, R + 3.5), 180. + b, W, D, "red" if r.random() < .5 else "sacos medios")
    O.rodadas += [((0, -8), (0, 2), 4.), ((-R * .6, 6), (R * .6, 6), 3.)]; o = R + d + 3; return [c + polar(t, o if abs(t) < 110 else o * .75) for t in range(-180, 180, 30)]


def _cp_cuadro(r, O, n):
    """Plaza de armas: tiendas a tres lados, mástil en medio y puesto de guardia en la boca."""
    w, d = _tiendas(O); p = w + r.uniform(1.5, 2.6); k = max(1, round(n / 3)); m = max(2, n - 2 * k); W = max(m * p, 2 * k * 1. + 16.) / 2; [_tienda(O, O.nombre("tienda"), ((i - (m - 1) / 2) * p, 8 + k * p + d / 2 + 2.5), 180.) for i in range(m)]; [_tienda(O, O.nombre("tienda"), (s * (W + d / 2 - 1.), 6 + p * (i + .5)), -90. * s) for s in (-1, 1) for i in range(k)]; z = 6 + k * p * .5; O.pon(O.nombre("bandera"), 0., z, 0., centro=True); O.arco((0., z), 2.7, 20, 340, "curvo bajo", "plaza"); s = r.choice([-1, 1]); _servicio(O, "descanso", (s * (W + 1.5), -3.), 180. * 0, 10., 6.); T = [str(x) for x in r.permutation(["letrinas", "generador", "agua", "suministros"])]; Wd, D = SERVICIO[T[0]]; _servicio(O, T[0], (-s * (W + 1.5), -3.5), 0., Wd, D, "red"); Wd, D = SERVICIO[T[1]]; _servicio(O, T[1], (s * (m * p / 2 + Wd / 2 + 2.5), 9 + k * p + D / 2 + 2), 180., Wd, D); O.rodadas.append(((0, -10), (0, z - 3), 4.2)); x = W + d + 2; return [(-x, -8), (x, -8), (x, 11 + k * p + d), (-x, 11 + k * p + d)]


def _cp_hilera(r, O, n):
    """Una sola hilera al abrigo de un lindero o un talud, y enfrente los servicios, cada uno con su pantalla."""
    w, d = _tiendas(O); p = w + r.uniform(1.4, 3.6); a = 0.; x0 = -(n - 1) / 2 * p; [_tienda(O, O.nombre("tienda"), (x0 + i * p, 15 + d / 2 + .06 * abs(i - n / 2) ** 2 + r.normal(0, .35)), 180.) for i in range(n)]; T = [str(x) for x in r.permutation(["letrinas", "generador", "agua", "suministros", "cubeto", "descanso"])]; T = (["cocina"] if n > 4 else []) + T; u = x0 - w / 2
    for t in T:
        W, D = SERVICIO[t]
        if u + W > -x0 + w / 2 + 3: continue
        if abs(u + W / 2) < W / 2 + 3.2 and u < 3.2: u = max(u, 3.4) if u > -W else u
        if u < 3.2 < u + W + 3.2 and u > -W - 3.2: u = 3.4
        if u + W > -x0 + w / 2 + 5: continue
        _servicio(O, t, (u + W / 2, D / 2 - 2.), 0., W, D, str(r.choice(["red", "sacos medios"]))); u += W + 2.4
    O.rodadas += [((0, -8), (0, 12), 4.), ((x0, 12.4), (-x0, 12.4), 3.4)]; return [(x0 - w - 2, -6), (-x0 + w + 2, -6), (-x0 + w + 2, 18 + d), (x0 - w - 2, 18 + d)]


CAMPO = {"calle": _cp_calle, "arco": _cp_arco, "cuadro": _cp_cuadro, "hilera": _cp_hilera}


def _guardas(r, O, P, k):
    """Nidos en las esquinas del campamento, mirando afuera."""
    P = np.asarray(P, float); c = P.mean(0); J = r.permutation(len(P))[:k]
    for j in J: g = float(np.degrees(np.arctan2(*(P[j] - c)))); nido(O, P[j], g, 2.5, 160., "curvo", True, r.random() < .4)


# ---------------------------------------------------------------- lo que hierba y tiempo hacen al pie
def matas(O):
    """Al pie de todo lo que lleva tiempo quieto crece lo que no se pisa: muros, tiendas y cajones."""
    M = []
    for (n, x, z, y, s, o), f in zip(O.Q, O.F):
        if o["cubre"] or o["dy"] > .2 or f[4] * f[5] < .3: continue
        if o["tag"] in ("muro", "nido", "ala", "respaldo", "tienda", "búnker", "torre", "tabique", "cinturón") or max(f[4], f[5]) > 1.2 and not n.startswith("Duck"): v = np.array([f[2], f[3]]); m = np.array([-v[1], v[0]]); c = f[:2]; [M.append((c - v * f[4] + q * m * 0, c + v * f[4] + q * m * 0, q * m, f[5], .5)) for q in (-1, 1)]
    return M


# ---------------------------------------------------------------- elección
def puesto(r, tipo, bando, sitio="cumbre", hw=3., n=6, tandas=8, vistas=()):
    """Compone varios y se queda con el que mejor cae en los márgenes de las referencias y menos se parece a los ya hechos."""
    M = None; T = {"OP": OP_SITIO.get(sitio, OP_SITIO["ladera"]), "control": {"isla": 4. if hw > 4.4 else 0., "portal": 1.2, "patio": 1.3, "herraduras": 1., "curva": .8 if sitio != "curva" else 3.}, "campamento": {"calle": 1.1, "arco": 1.3 if sitio == "bosque" else .8, "cuadro": 1., "hilera": 1.}}[tipo]
    V = [q for _, q in vistas[-8:]]; p = sorteo(r, {k: v * .3 ** V.count(k) for k, v in T.items()})          # se decide el planteamiento y luego se afina; si compitieran, ganaría siempre el mismo
    for _ in range(tandas):
        O = Obra(r, bando)
        if tipo == "OP": P = OP[p](r, O)
        elif tipo == "control": x = CONTROL[p](r, O, hw); P = [(-x, -26), (x, -26), (x, 26), (-x, 26)]
        else: P = CAMPO[p](r, O, n); _guardas(r, O, P, int(r.integers(1, 3)))
        O.sella(True); F = ficha(tipo, p, bando, O, P, sorteo(r, {"tierra": .6, "hierba": .4}) if tipo != "OP" else "tierra"); o = critica.de_obra(O, F["P"])
        if o is None: continue
        e, D = critica.nota(o, tipo); h = critica.huella(o); F["rendijas"] = O.rendijas(); e += .8 * len(O.huecos) + 1.5 * len(F["rendijas"]) + sum(1.6 * np.exp(-np.linalg.norm(h - g) ** 2 / .5) for g, q in vistas[-8:]); F["nota"], F["defectos"], F["huella"] = e, D, h
        if M is None or e < M["nota"]: M = F
    M["matas"] = matas(M["obra"]); return M
