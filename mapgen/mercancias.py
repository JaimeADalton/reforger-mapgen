"""Estación de mercancías: un haz de vías muertas que nace de la línea general, con sus muelles, su grúa y sus almacenes.

En las referencias (la de Zimnitrita llega a 27 vías) las vías van en manojos de 4,3 a 5,2 m entre ejes, separados por un andén o un camino, y
todas acaban en topera. Aquí la línea suelta una aguja, el ramal entra por un costado del recinto y una escalera de agujas, tendida a diez
grados, va soltando una vía por peldaño. El recinto se calcula en ejes propios: puerta en el origen, x a lo largo de las vías y z hacia dentro,
con la línea general por detrás de la cerca del fondo."""
import numpy as np
from scipy.spatial import cKDTree

from . import bases, industria as ind
from .core import CELL, bil, has, rng
from .ferro import AGUJA, CARRIL, GIRO, RECTA, poner, rumbo
from .industria import OFICIOS, TEMAS, Solar, batería, rincón
from .militar import abierta
from .obra import MURO, Obra, mio, uno
from .solid import box, foot, kind, pen, quad, rot

CURVA = "railsN_curve_L30_20"; PEND = np.radians(10.); TOPE = ("rails_linebreak_concrete", "rails_linebreak_iron"); ALZA = .02          # la escalera de agujas; las toperas; cuánto levanta el origen de la vía sobre la explanada
ANDEN, LARGO_ANDEN = 3.52, 5.5                                 # eje del andén al de la vía, y paso de sus piezas


# ---------------------------------------------------------------- vías
def recta(p, a, l, Q):
    """Vía recta de cualquier largo: piezas de 25 m y la última montada sobre la anterior."""
    w = np.array([np.cos(a), np.sin(a)]); y = rumbo(w); n = int(l // 25.)
    for i in range(n): Q.append((RECTA, *(p + w * (25. * i + 2.45)), y))
    if l - 25. * n > .05: Q.append((RECTA, *(p + w * (l - 25. + 2.45)), y))
    return p + w * l


def aguja(p, a, s, Q):
    """Aguja que se abre a la izquierda (s = 1) o a la derecha (−1). Devuelve (fin recto, fin desviado, rumbo desviado)."""
    w = np.array([np.cos(a), np.sin(a)]); Q.append(("railsN_turnout_L" if s > 0 else "railsN_turnout_R", *(p + w * 2.45), rumbo(w))); return p + w * 25., p + w * (AGUJA[1] + 2.45) + np.array([-w[1], w[0]]) * s * AGUJA[0], a + s * np.radians(20.)


def curva(p, a, s, Q): n, c, y, _, e, b = poner(p, a, CURVA, s); Q.append((n, *c, y)); return e, b


def escalera(k, E, saltos, xe):
    """Haz de vías muertas desde la junta E. k = 1: crece hacia +x; −1, hacia −x. saltos: lo que avanza la escalera antes de cada aguja. Devuelve (piezas, vías de atrás adelante, camino de la escalera)."""
    Q, T = [], []; s = float(k); a = -PEND if k > 0 else np.pi + PEND; p = np.asarray(E, float); P = [p]; w = np.array([k, 0.])
    for i, t in enumerate(saltos):
        if t > .1: p = recta(p, a, t, Q)
        p, q, b = aguja(p, a, s, Q); q, _ = curva(q, b, -s, Q); T.append(q); P.append(p)
    q, _ = curva(p, a, s, Q); T.append(q); V = []
    for i, q in enumerate(T):
        l = (xe - q[0]) * k; e = recta(q, 0. if k > 0 else np.pi, l, Q); V.append({"z": float(q[1]), "x0": float(q[0]), "x1": float(e[0]), "largo": float(l)})
    return Q, V, np.array([*P, T[-1]])


def ramal(p, a, s, giros, n):
    """De la línea al recinto: aguja, las curvas que hagan falta y n metros de recta. Devuelve (piezas, junta final, rumbo, eje cada pocos metros)."""
    Q = []; _, q, b = aguja(p, a, s, Q); X = [p, p + np.array([np.cos(a), np.sin(a)]) * 8. , (p + q) / 2 + np.array([np.cos(a), np.sin(a)]) * 1.5, q]
    for g in giros: q0 = q; q, b2 = curva(q, b, g, Q); m = (b + b2) / 2; X += [q0 + (q - q0) / 2, q]; b = b2
    X.append(recta(q, b, n, Q)); return Q, X[-1], b, np.array(X)


# ---------------------------------------------------------------- oficios de andén: la espalda de la parcela da a la vía
def muelle(S):
    """Almacén de tránsito: nave larga con el muelle a pie de vía y el patio de camiones a la calle."""
    r = S.r; C = []
    for n in ("Warehouse_01", "Warehouse_01_V2", "Warehouse_01_V3", "Hangar Civilian", "Garage_02_Industrial"):
        if mio(n) and S.w - (w := S.mide(n, 180. - ind.frente(n))[0]) > 1.4 and S.d - (d := S.mide(n, 180. - ind.frente(n))[1]) > 7.: C.append((n, w, d))
    if not C: return None
    n, w, d = C[int(r.integers(len(C)))]; u = r.uniform(-.5, .5) * (S.w - w - 1.4); v = S.d - d / 2 - .55; e = S.casa(n, u, v, 180.)
    if not e: return None
    G = [q for q in e[1] if q[0] == "portón" and abs(q[3] - 180) < 40] or [("portón", u, v - d / 2, 180.)]; ug = float(np.clip(G[int(r.integers(len(G)))][1], -S.w / 2 + 4.2, S.w / 2 - 4.2)); S.puerta(ug, 8.); S.via((ug, 0.), (ug, G[0][2] - 1.)); S.era("hormigón", v1=v - d / 2); S.cuenta["muelle"] = 1; return {"ug": ug, "abierto": True}


def cobertizo(S):
    """Cubierta corrida que abriga a la vez la última vía y el muelle, como los tinglados de Zimnitrita: el vagón entra bajo techo y la mercancía espera en tandas."""
    r = S.r; n = "Shed Large"; F = S.F
    if not mio(n) or S.w < 18: return None
    B = box(n); w, d = B[3] - B[0], B[5] - B[2]; vía = S.d + 2.7; k = max(1, int((S.w - 1.) // (w + .05))); u0 = -(k - 1) * (w + .05) / 2; v1 = vía + 3.4; v = v1 - d / 2          # v1: la hilera de pies del fondo, en medio del hueco entre las dos últimas vías
    if S.d + 6.1 - d < 4.: return None
    S.puerta(0. if S.w < 60 else r.uniform(-.3, .3) * S.w, 9.); S.era("hormigón"); [S.O.pon(n, *S.p(u0 + i * (w + .05), v), S.g + 180., 1., "nave", 0., "casa", True, centro=True) for i in range(k)]; v0 = v1 - d; S.claro((-S.w / 2 + 1., S.d - 1.9), (S.w / 2 - 1., S.d - 1.9), 2.6); f = [q for q in ("palés vacíos", "cajas de madera", "cajas grandes", "madera empacada", "chapa empacada", "bobinas", "bidones") if S.O.nombre(q)]
    for i in range(k + 1): S.claro((u0 + (i - .5) * (w + .05), v0 - .4), (u0 + (i - .5) * (w + .05), v0 + .5), 1.)
    x = u0 - w / 2 + 1.4; g = str(r.choice(f))
    while x < u0 + (k - .5) * w - 2.:
        m = S.O.nombre(g); a, b = S.mide(m); v_ = v0 + 1.6
        while v_ + b < S.d - 3.4:
            r.random() < .8 and S.pon(m, x + a / 2, v_ + b / 2, 180. * (r.random() < .5), "acopio", giro=r.normal(0, 1.5)); v_ += b + .45
        x += a + (.5 if r.random() < .62 else 2.4); g = g if r.random() < .62 else str(r.choice(f))
    S.cuenta["cobertizo"] = k; return {"ug": 0., "abierto": True}


def playa(S):
    """Playa de contenedores bajo grúas pórtico que corren a lo largo de la vía: las pilas entre sus patas, el vagón bajo un voladizo y el camión bajo el otro."""
    r = S.r; g = "GantryCrane_E_01"; n = S.O.nombre("contenedor civil")
    if n is None or not mio(g) or S.w < 34 or S.d < 21: return None
    W, D = S.w, S.d; vc = D - 6.3; riel = "HarborRail_01_8m"; ug = r.uniform(-.25, .25) * W; S.puerta(ug, 8.); S.era("hormigón")          # vc: el eje de la grúa
    if mio(riel):
        for v in (vc - 5.5, vc + 5.5): [S.O.pon(riel, *S.p(-W / 2 + 5. + 8. * i, v), S.g, 1., "carril", .012, "recto", True) for i in range(int((W - 6.) // 8.))]
    for i, u in enumerate([r.uniform(-.38, .38) * W] if W < 62 else [r.uniform(-.4, -.12) * W, r.uniform(.12, .4) * W]): S.O.pon(g, *S.p(u, vc), S.g + 90., 1., "", 0., "recto", True, centro=True); S.cuenta["pórtico"] = i + 1
    c = vc - 8.4; S.claro((-W / 2 + 1., c), (W / 2 - 1., c), 3.8); S.O.rodadas.append((S.p(-W / 2 + 1., c), S.p(W / 2 - 1., c), 4.)); l = S.mide(n)[1]; u = -W / 2 + 1.6 + l / 2; n_ = 0
    while u < W / 2 - l / 2 - 1.2:                             # pilas a lo largo de la vía, de tres en fondo
        if r.random() < .14: u += l * .7; continue
        for j in (-1, 0, 1):
            if r.random() < .14: continue
            v = vc + 2.72 * j; m = S.O.nombre("contenedor civil")
            if S.pon(m, u, v, 90. + 180. * (r.random() < .5), "contenedor", "recto") is None: continue
            n_ += 1
            for h in range(1, 3):
                if r.random() > .7 - .2 * h: break
                S.pon(S.O.nombre("contenedor civil"), u, v, 90., "encima", "recto", cubre=True, dy=2.61 * h); n_ += 1
        u += l + .45 + (3.2 if r.random() < .12 else 0.)
    S.cuenta["contenedores en playa"] = n_; return {"ug": ug, "abierto": True}


def andén(S):
    """Muelle de carga alto y ancho, con rampas en las puntas para los camiones, bultos en tandas encima y, si toca, una grúa pórtico a horcajadas."""
    r = S.r; n = "platform" if mio("platform") else "platform_new"
    if not mio(n) or S.w < 52 or S.d < 21: return None
    B = box(n); an, la, h = B[3] - B[0], B[5] - B[2], 1.27; u0 = r.uniform(-.5, .5) * (S.w - la - 2.); v = S.d + 2.7 - ANDEN + 1.72 - an / 2; q = S.p(u0, v); y = S.g + 90. if S.k > 0 else S.g + 90.          # su cara lisa, la de −x, queda a pie de vía
    S.O.pon(n, *q, y % 360, 1., "andén", ALZA, "recto", True, centro=True); m = np.array([*q, *(S.R @ np.array([1., 0.])), la / 2, an / 2]); S.raiz.ocupa(m); ug = float(np.clip(u0 + r.uniform(-.3, .3) * la, -S.w / 2 + 5., S.w / 2 - 5.)); S.puerta(ug, 9.); S.era("hormigón"); G = "GantryCrane_E_01"; f = [q for q in ("palés vacíos", "cajas de madera", "cajas grandes", "madera empacada", "chapa empacada", "bobinas", "bidones", "contenedor civil") if S.O.nombre(q)]
    if mio(G) and r.random() < .6: S.O.pon(G, *S.p(u0 + r.uniform(-.25, .25) * la, v), S.g + 90., 1., "", h, "recto", True, centro=True); S.cuenta["pórtico"] = 1
    for v_ in (v - 3.6, v + .2, v + 3.8):                      # tres hileras de mercancía; entre ellas y en los bordes, paso para la carretilla
        x = u0 - la / 2 + 9.
        while x < u0 + la / 2 - 10.:
            g = str(r.choice(f)); e = S.O.nombre(g); a, b = S.mide(e); y_ = 0. if a >= b or g != "contenedor civil" else 90.; a, b = (a, b) if y_ == 0. else (b, a)
            if b > 3.2 or r.random() < .3: x += r.uniform(1.5, 4.); continue
            for _ in range(int(r.integers(1, 4)) if a < 3. else 1): S.O.pon(e, *S.p(x + a / 2, v_), S.g + y_ + r.normal(0, 1.5), 1., "encima", h, "recto", True, centro=True); x += a + .35
            x += r.uniform(.6, 2.6)
    S.cuenta["andén ancho"] = 1; return {"ug": ug, "abierto": True}


def graneles(S):
    """Carga de graneles: silo, cinta y montones a pie de vía."""
    r = S.r; n = "CoalSilo_USSR_01"; t = "CoalLoader_01_tower"
    if mio(n) and S.w > 52 and S.d > 23 and r.random() < .75:
        w, d = S.mide(n); u = r.uniform(-.5, .5) * (S.w - w - 3.)
        if S.pon(n, u, S.d - d / 2 - .4, 0., "torre", "recto") is None: return None
        S.cuenta["silo de carbón"] = 1; ug = float(np.clip(u + r.uniform(-.3, .3) * w, -S.w / 2 + 5., S.w / 2 - 5.))
    else:
        ug = r.uniform(-.3, .3) * S.w; k = 1 + (S.w > 48)
        for i in range(k): mio(t) and S.pon(t, (i + .5) / k * S.w - S.w / 2, S.d - box(t)[5] / 2 - 4.8, 0., "torre", "recto")
    S.puerta(ug, 8.); S.via((ug, 0.), (ug, S.d - 22. if S.d > 30 else 6.)); S.era("tierra"); ind.bahías(S, fam=("grava",)); ind.cinta(S); return {"ug": ug, "abierto": True}


def parque(S):
    """Parque de madera, tubos y chapa a pie de vía."""
    r = S.r; ug = r.uniform(-.3, .3) * S.w; S.puerta(ug, 8.); S.via((ug, 0.), (ug, S.d - 7.)); S.via((-S.w / 2 + 2., S.d - 5.), (S.w / 2 - 2., S.d - 5.), 4.)
    for _ in range(3): batería(S, "troncos"); ind.acopio(S)
    return {"ug": ug, "abierto": True}


def trasvase(S):
    """Descarga de cisternas: tubería a pie de vía, tanques y bombas."""
    r = S.r; ug = r.uniform(-.25, .25) * S.w; S.puerta(ug, 8.); S.era("grava"); S.via((ug, 0.), (ug, 9.)); l = min(8. * int((S.w - 8.) // 8.), 48.); ind.tubería(S, (-l / 2, S.d - 1.8), (l / 2, S.d - 1.8)); batería(S, "cisternas"); batería(S, "depósitos"); ind.cargadero(S); return {"ug": ug, "abierto": True}


TEMAS.update({  # función, ancho mínimo, usual y máximo, fondo mínimo y máximo, género, conjuntos, suelos, cercas, cuánto queda libre
    "muelle": (muelle, 34, 48, 74, 22, 40, ["palés vacíos", "cajas de madera", "cajas grandes"], {"contenedores": .8, "acopio": 1.2, "remolques": .8, "torre de luz": .5, "caseta": .4}, ("hormigón",), (None,), .5),
    "cobertizo": (cobertizo, 26, 50, 84, 27, 40, ["palés vacíos", "cajas de madera", "bobinas"], {"acopio": 1., "torre de luz": .4}, ("hormigón",), (None,), .5),
    "playa": (playa, 40, 66, 110, 22, 40, ["palés vacíos", "cajas grandes"], {"remolques": 1., "torre de luz": .7, "caseta": .7, "contenedores": .6}, ("hormigón",), (None,), .42),
    "andén": (andén, 54, 60, 78, 22, 40, ["palés vacíos", "cajas de madera", "bobinas"], {"acopio": 1., "remolques": 1., "torre de luz": .6, "caseta": .6, "contenedores": .5}, ("hormigón",), (None,), .5),
    "graneles": (graneles, 34, 58, 84, 23, 40, ["tubo suelto", "bidones"], {"bahías": 1., "acopio": .6, "camiones": .7, "torre de luz": .4}, ("tierra",), (None,), .45),
    "parque": (parque, 28, 44, 70, 21, 40, ["tablas", "tubos", "madera empacada", "chapa empacada", "tubo suelto"], {"acopio": 4., "troncos": 1.4, "tractores": .4}, ("grava", "tierra"), (None,), .42),
    "trasvase": (trasvase, 36, 48, 70, 21, 40, ["bidones", "tubo suelto"], {"depósitos": .8, "cisternas": 1., "acopio": .6}, ("grava",), (None,), .45)})
OFICIOS.update({"andén": {"muelle": 1.5, "cobertizo": 1.4, "playa": 1.4, "andén": 1.4, "graneles": 1.3, "parque": 1., "trasvase": 1.1}, "delante": {"almacén": 2.4, "talleres": 1.6, "materiales": 1.4, "contenedores": 1.4, "oficinas": 1.2, "remolques": 1.2, "naves": 1., "cocheras": 1., "aparcamiento": .9, "gran nave": .8, "cisternas": .4, "cantina": .4}})


# ---------------------------------------------------------------- trenes
def color(t, o): return [x for x in (f"{t}_{c}" for c in o.split()) if mio(x)]


def tren(O, r, x0, x1, z, k, clase, máquina=False, lleno=1.):
    """Composición enganchada entre dos abscisas; los vagones de plataforma llevan carga."""
    caja, llano, cuba, loco = color("wagon_box", "red green blue yellow old plain"), color("wagon_flat", "red green grey black old"), color("wagon_tanker", "black grey green red old"), color("loco_chme3", "blue green red old"); P = {"caja": caja, "plataforma": llano, "cisterna": cuba}; n = 0; x = x0
    if máquina and loco: P0 = [(str(r.choice(loco)), "loco")]
    else: P0 = []
    G = [q for q in ("caja", "plataforma", "cisterna") if P[q]]
    if not G: return 0
    while True:
        if P0: m, c = P0.pop()
        else: c = clase if clase in G and r.random() < .85 else str(r.choice(G)); m = str(r.choice(P[c]))
        b = box(m); l = b[5] - b[2]
        if x + l > x1 or n and r.random() > lleno: return n
        q = np.array([x + l / 2, z]); y = 90. if k > 0 else 270.; dy = ALZA + CARRIL - (.16 if c == "loco" else .02); O.pon(m, *q, y, 1., "vagón", dy, "recto", True, centro=True); n += 1
        if c == "plataforma" and r.random() < .62:             # lo que lleva: un contenedor, dos, o madera
            h = dy + b[4] if b[4] < 1.9 else dy + 1.28; f = str(r.choice(["contenedor civil", "contenedor civil", "troncos", "madera empacada"])); e = O.nombre(f)
            if e: a = box(e); la, an = max(a[5] - a[2], a[3] - a[0]), min(a[5] - a[2], a[3] - a[0]); u = min(int((l - 1.) // (la + .3)), 3); g = 0. if a[5] - a[2] >= a[3] - a[0] else 90.; [O.pon(e, q[0] + (i - (u - 1) / 2) * (la + .3), z, y + g, 1., "encima", h, "recto", True, centro=True) for i in range(u) if an < 3.]
        x += l + .55


# ---------------------------------------------------------------- composición
TALLAS = ((4, 5), (5, 7), (7, 10))                             # cuántas vías


def plan(r, t):
    """Los números de la estación antes de buscarle sitio: saltos de la escalera, fondo de cada banda y tamaño del recinto."""
    n = int(r.integers(*TALLAS[t])); S = [0.] * (n - 1); isla = 0
    if n >= 5: i = int(r.integers(2, n - 1)); S[i] = 34.9; isla = i          # entre dos manojos, un andén de isla: 10,4 m entre ejes
    Q, V, L = escalera(1, (0., 0.), S, 1e3); z = [v["z"] for v in V]; x = V[-1]["x0"]; útil = float(r.uniform(*((84, 112), (104, 140), (124, 172))[t])); b = 4. + float(r.choice([1., 1.4, 1.8])); df = float(r.uniform(29, 40) if t < 2 else r.uniform(32, 48)); dc = float(r.uniform(27.5, 34.)); W = 4. + x + útil + 7. + 2 * b + .6; D = df + 2 * b + dc + 2.7 - z[-1] + z[0] + 4.9
    return {"t": t, "saltos": S, "isla": isla, "b": b, "df": df, "dc": dc, "W": float(W), "D": float(D), "zE": float(D - 4.9 - z[0]), "n": n}


def proyecta(r, p, k, frac=None):
    """La estación en ejes propios. k = 1: el ramal entra por la izquierda."""
    W, D, b = p["W"], p["D"], p["b"]; f = frac if frac is not None else r.uniform(.35, .65); xa, xb = -W * f, W * (1 - f); P = np.array([[xa, 0.], [xb, 0.], [xb, D], [xa, D]]); O = Obra(r, "civil")
    F = {"r": r, "obra": O, "P": P, "contorno": P.copy(), "zona": P.copy(), "bando": "civil", "clase": "mercancías", "vocación": "mercancías", "modo": "factoría", "b": b, "U": 8.6, "claros": np.array([[0., 4., 0., 1., 8., 4.]]), "solares": [], "pretiles": [], "arboles": [], "cabos": [], "pav": [], "líneas": [], "números": [], "fila": [], "alveolos": [], "helis": [], "torres": [], "gasto": float(r.beta(3, 2)), "berma": str(r.choice(["grava", "grava", "hormigón"])), "abiertos": (), "k": k}
    e = {"paneles": 3., "malla alta": 1.2, "ladrillo": 1., "chapa vieja": .4}; q = [n for n in e if O.piezas_muro(n)]; F["estilo"] = str(r.choice(q, p=np.array([e[n] for n in q]) / sum(e[n] for n in q))); lado, fin = (xa, xb) if k > 0 else (xb, xa); X = lambda x: lado + k * x
    # vías
    E = np.array([X(4.), p["zE"]]); xe = X(W - 2 * b - .6 - 7.); Q, V, L = escalera(k, E, p["saltos"], xe); F["vías"] = V; F["partido"] = f"{len(V)} vías"; F["entrada_vía"] = E
    if len(V) < 3 or V[-1]["largo"] < 60: return None
    for v in V:                                                # no todas llegan igual de lejos
        c = 0. if v is V[-1] else float(r.choice([0., 0., r.uniform(6, 22)])); v["corta"] = c
    I = []
    for n, x, z, y in Q:
        v = next((v for v in V if n == RECTA and abs(z - v["z"]) < .05), None); j = O.pon(n, x, z, y, 1., "vía", ALZA, "recto", True); I.append(j) if j is not None else None
    for v in V: t = str(r.choice([m for m in TOPE if mio(m)] or [""])); w = np.array([float(k), 0.]); t and O.pon(t, *(np.array([v["x1"], v["z"]]) - w * 2.45), rumbo(-w), 1., "vía", ALZA, "recto", True)
    F["Q"] = Q; z1, zl = V[0]["z"], V[-1]["z"]; franja = np.array([(xe + V[-1]["x0"]) / 2, (z1 + zl) / 2, 1., 0., abs(xe - V[-1]["x0"]) / 2 + 6., (z1 - zl) / 2 + 2.3]); F["claros"] = np.vstack([F["claros"], franja])
    for a, c in zip(L, L[1:]): v = c - a; l = np.linalg.norm(v); F["claros"] = np.vstack([F["claros"], [*(a + c) / 2, *(v / l), l / 2, 2.3]])
    for v in V: F["claros"] = np.vstack([F["claros"], [(v["x0"] + v["x1"]) / 2, v["z"], 1., 0., abs(v["x1"] - v["x0"]) / 2, 2.3]])
    O.manchas.append(([[X(0.2), zl - 2.6], [xe + k * 6., zl - 2.6], [xe + k * 6., D - .2], [X(.2), D - .2]], "grava"))
    # calles: la de la puerta, la que corre delante de los muelles y la que rodea las toperas
    zr = p["df"] + b; xr = fin - k * (b + .3); K = [((0., 0.), (0., zr)), ((X(0.), zr), (xr, zr)), ((xr, zr), (xr, D))]; F["viales"] = [{"Q": np.array(q, float), "kind": "asfalto", "w": 8.} for q in K]; F["viales"][1]["Q"][0][0] += k * 4.5; F["viales"][2]["Q"][1][1] -= 4.5
    F["cabos"] += [((-b, 0.), (b, 0.), F["U"]), ((X(0.), zr - b), (X(0.), zr + b), 0.), ((min(xe + k * 6., fin), D), (max(xe + k * 6., fin), D), 0.)]
    ze = E[1] + np.sin(PEND) * 4.; F["cabos"] += [((X(0.), ze - 3.3), (X(0.), ze + 3.3), 6.6, ze)] ; F["cabos"] += [((X(0.), ze + 3.3), (X(0.), D), 0.), ((min(X(0.), xe + k * 6.), D), (max(X(0.), xe + k * 6.), D), 0.), ((fin, zr - b), (fin, D), 0.)]
    # parcelas de delante, con la espalda en la cerca de la calle, y las de andén, con la espalda en la vía
    H1 = []
    for x0, x1 in ((xa, -b), (b, xb)):
        if x1 - x0 > 9.: H1.append((np.array([x1, p["df"]]), 180., x1 - x0, p["df"]))
    F["portería"] = 1.; j = [i for i, (c0, g, L_, d) in enumerate(H1) if L_ > 40.]; ind.puerta(F)
    H2 = []; a0, a1 = V[-1]["x0"], xe; zb = zr + b; fondo = zl - 2.7 - zb; x0, x1 = min(a0, a1), max(a0, a1); H2.append((np.array([x0, zb]), 0., x1 - x0, fondo))
    # la cuña entre la calle y la escalera: parcelas cada vez menos hondas
    c0, c1 = X(0.), V[-1]["x0"]; l = abs(c1 - c0); m = 1 if l < 70 else 2 if l < 130 else 3; cz = lambda x: float(np.interp(k * x, k * L[:, 0], L[:, 1])); C = [c0 + (c1 - c0) * i / m for i in range(m + 1)]; H3 = []
    for u, v in zip(C, C[1:]): d = min(cz(u), cz(v)) - 3.4 - zb; d > 12. and H3.append((np.array([min(u, v), zb]), 0., abs(v - u), min(d, 80.)))
    F["cabos"].append(((X(0.), zb + (min(H3[0][3], 80.) if H3 else 0.)), (X(0.), ze - 3.3), 0.)); cuenta = {}
    ind.puebla(r, F, H2, "andén"); ind.puebla(r, F, H3, "delante"); ind.puebla(r, F, H1, "delante"); interior(F, p); ind.cercas(F); ind.finales(F); ind.farolas(F); ind.acera(F); ind.remata(F); return F


def interior(F, p):
    """Lo que hay entre las vías: andén de isla, trenes, señales, postes de luz y material de vía."""
    O, r, V, k = F["obra"], F["r"], F["vías"], F["k"]; q = "platform_segment"; i = p["isla"]
    if i and mio(q) and i < len(V):
        A, B = V[i - 1], V[i]; x0, x1 = sorted((B["x0"], B["x1"])); a, b = (x0 + 4., x1 - 8.) if k > 0 else (x0 + 8., x1 - 4.); n = int((b - a - 14.) // LARGO_ANDEN)
        if n > 3:
            c = (a + b) / 2; ya = []
            for z, y in ((A["z"] - ANDEN, 270.), (B["z"] + ANDEN, 90.)):
                s = 1. if y == 90. else -1.
                for j in range(n): O.pon(q, c + (j - (n - 1) / 2) * LARGO_ANDEN + s * .79, z, y, 1., "andén", ALZA, "recto", True)
                for g in (-1, 1): mio("platform_start") and O.pon("platform_start", c + g * (n * LARGO_ANDEN / 2 + 2.95), z, 90. if g < 0 else 270., 1., "andén", ALZA, "recto", True)
            m = (A["z"] + B["z"]) / 2; x = c - n * LARGO_ANDEN / 2 + 2.
            while x < c + n * LARGO_ANDEN / 2 - 2.:            # sobre la isla: faroles a paso fijo y bultos entre ellos
                f = O.nombre(str(r.choice(["cajas de madera", "palés vacíos", "bobinas", "cajas grandes", "bidones", "carro"])))
                if f and r.random() < .5: O.pon(f, x + r.uniform(-.4, .4), m + r.uniform(-1., 1.), 90. * r.integers(4) + r.normal(0, 4), 1., "encima", ALZA + 1.009, "recto", True, centro=True)
                x += r.uniform(2.4, 5.5)
            if mio("LampStreet_E_01_4m"): [O.pon("LampStreet_E_01_4m", x_, m, 90., 1., "encima", ALZA + 1.009, "recto", True) for x_ in np.arange(c - n * LARGO_ANDEN / 2 + 6., c + n * LARGO_ANDEN / 2 - 4., 18.)]
    # trenes: unas vías llenas, otras a medias y alguna libre
    N = 0; libre_ = int(r.integers(0, len(V))); D_ = {"playa": "plataforma", "trasvase": "cisterna", "parque": "plataforma", "muelle": "caja", "cobertizo": "caja", "graneles": "caja"}; t = [S.tema for S in F["solares"] if S.tema in D_]
    for i, v in enumerate(V):
        if i == libre_ and len(V) > 4 or r.random() < .08: continue
        x0, x1 = sorted((v["x0"], v["x1"])); a, b = (x0 + 9., x1 - 4.5) if k > 0 else (x0 + 4.5, x1 - 9.); l = (b - a) * float(np.clip(r.beta(3.2, 1.6), .28, 1.)); s = r.uniform(0, b - a - l); clase = D_[t[int(r.integers(len(t)))]] if i == len(V) - 1 and t else str(r.choice(["caja", "plataforma", "cisterna"], p=[.45, .33, .22])); N += tren(O, r, a + s, a + s + l, v["z"], k, clase, r.random() < .34)
    F["vagones"] = N
    if mio("Signal"): v = V[0]; O.pon("Signal", F["entrada_vía"][0] + k * 3., F["entrada_vía"][1] - 3.5, 270. if k > 0 else 90., 1., "", 0., "recto")
    # alumbrado alto y material de vía entre los topes y la calle
    x = V[-1]["x1"] + k * 6.4
    for z in np.arange(V[-1]["z"], V[0]["z"], 9.): f = str(r.choice(["torre de luz", "tubo suelto", "bobinas", "bidón suelto", "tablas"])); n = O.nombre(f); n and r.random() < .6 and O.pon(n, x + r.uniform(-.2, .2), z + r.uniform(-2, 2), 90. * r.integers(4), 1., "acopio", 0., centro=True)


# ---------------------------------------------------------------- sitio en el mapa
def decide(W, r):
    q = str(getattr(W.cfg, "mercancias", "auto") or "auto"); km2 = float((W.H > 1).mean()) * (W.cfg.size / 1000) ** 2
    if not W.via or q in ("no", "0"): return None
    if q == "auto" and r.random() > (.9 if W.cfg.entorno == "urbano" else .6) * min(km2 / 8., 1.): return None
    return int(r.choice(3, p=[.4, .45, .15] if km2 < 12 else [.2, .45, .35]))


def busca(W, p, r, pedido):
    """Todas las rectas de la línea, a los dos lados y en los dos sentidos, con el recinto paralelo o abierto hasta treinta grados: gana donde menos tierra se mueve, sin quedar lejos de un pueblo."""
    V = W.via; J, y, K = V["J"], V["y"], V["K"]; m = W.cfg.size; e = V["est"]; T = cKDTree(V["p"]); X, Z = np.meshgrid(np.r_[np.arange(0., p["W"], 12.), p["W"]], np.r_[np.arange(0., p["D"], 11.), p["D"]]); U = np.c_[X.ravel(), Z.ravel()]; C = np.array([N["p"] for N in W.nuclei] or [np.full(2, 1e5)], float); R_ = np.array([N["r"] for N in W.nuclei] or [1.]); out = []
    for i, (_, _, n, _) in enumerate(K):
        if n != RECTA or e and e["i"] - 1 <= i <= e["j"] or any(K[j][2] != RECTA and "bridge" in K[j][2] for j in range(max(i - 1, 0), min(i + 2, len(K)))) or (J[i:i + 2] < 70).any() or (J[i:i + 2] > m - 70).any(): continue
        for dr in (1, -1):
            p0, p1 = (J[i], J[i + 1]) if dr > 0 else (J[i + 1], J[i]); y0, y1 = (y[i], y[i + 1]) if dr > 0 else (y[i + 1], y[i]); a = float(np.arctan2(*(p1 - p0)[::-1])); yd = y0 + (y1 - y0) * .97
            for s in (1, -1):
                for giros in ((-s,), (), (s,), (s, s)):
                    for n_ in (26., 42., 64.):
                        _, E, aE, _ = ramal(p0, a, s, giros, n_); k = -s; th = aE + PEND if k > 0 else aE - np.pi - PEND; g_ = float(-np.degrees(th)) % 360; R = rot(g_); o = E - R @ np.array([0. if k > 0 else p["W"], 0.]) - R @ np.array([4. * k, p["zE"]]); q = o + U @ R.T          # o: la esquina de abajo a la izquierda del recinto
                        if (q < 46).any() or (q > m - 46).any(): continue
                        d, j = T.query(q)
                        if d.min() < 7.: continue
                        L = 20. * len(giros) + n_; h = bil(W.H, q); c = float(np.clip(np.median(h), yd - .017 * L, yd + .017 * L)); dz = np.abs(h - c)
                        if np.percentile(dz, 97) > (9. if pedido else 7.) or (np.abs(V["h"][j] - c) > .3 + np.maximum(d - 5.6, 0) * .5)[d < 20].any() or h.min() < W.alto(1.6) or bil(W.agua_d, q).min() < 26: continue
                        D = np.linalg.norm(C[:, None] - q[None], axis=2) - R_[:, None]; pu = float(D.min())
                        if pu < 34: continue
                        v = C[int(D.min(1).argmin())] - q.mean(0); s_ = -1.4 * dz.mean() - .3 * float(np.percentile(dz, 97)) - 1.2 * max(pu - 450., 0.) / 500. - .5 * max(90. - pu, 0.) / 50. + .6 * float(-R[:, 1] @ v / max(np.linalg.norm(v), 1.)) + .4 * r.random(); out.append((s_, i, dr, s, giros, n_, k, g_, o, c, yd, float(dz.mean()), float(np.percentile(dz, 97))))
    C = []
    for q in sorted(out, key=lambda q: -q[0])[:90]:            # la puerta puede ir en varios puntos del frente: valen los que tienen delante sitio para la carretera
        R = rot(q[7]); F_ = [f for f in np.linspace(.32, .68, 7) if abierta(W, q[8] + R @ np.array([p["W"] * f, 0.]), -R[:, 1], 28.)]
        if F_: C.append((*q, F_))
        if len(C) == 4: break
    return C


def tiende(W, i, dr, s, giros, n, c):
    """Cambia la pieza de la línea por una aguja y deja el ramal listo para tenderse, cada pieza a su cota."""
    V = W.via; J, y = V["J"], V["y"]; p0, p1 = (J[i], J[i + 1]) if dr > 0 else (J[i + 1], J[i]); y0, y1 = (y[i], y[i + 1]) if dr > 0 else (y[i + 1], y[i]); a = float(np.arctan2(*(p1 - p0)[::-1])); Q, E, aE, X = ramal(p0, a, s, giros, n); w = np.array([np.cos(a), np.sin(a)]); yd = y0 + (y1 - y0) * .97; l0 = 24.35; L = 20. * len(giros) + n
    V["V"][i][:] = [Q[0][0], *Q[0][1:4], float(np.degrees(np.arctan((y1 - y0) / 25.))), float(y0 + (y1 - y0) * 2.45 / 25.)]
    S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; j = 3; H = np.interp(S, [0., S[j], S[-1]], [y0, yd, c + ALZA]); P = [X[0]]; h = [H[0]]
    for a_, b_, u, v in zip(X, X[1:], H, H[1:]): m = max(1, int(np.linalg.norm(b_ - a_) // 4.)); P += [a_ + (b_ - a_) * t for t in np.arange(1, m + 1) / m]; h += [u + (v - u) * t for t in np.arange(1, m + 1) / m]
    P, h = np.array(P), np.array(h); g = (c + ALZA - yd) / max(S[-1] - S[j], 1.)
    for q in Q[1:]:
        z = np.array([np.sin(np.radians(q[3])), np.cos(np.radians(q[3]))]); o = np.array(q[1:3]); t = cKDTree(P).query(o)[1]; u = P[min(t + 1, len(P) - 1)] - P[max(t - 1, 0)]; e = (o - P[t]) @ uno(u); V["extra"].append([*q, float(np.degrees(np.arctan(g * np.sign(z @ u)))), float(h[t] + g * e)])
    V.setdefault("ramales", []).append((P, h)); return P


def trazar(W):
    """Va justo detrás del ferrocarril: es la obra que menos sitios puede elegir."""
    from . import ferro
    r = rng(W.cfg, "mercancías"); W.reservas = getattr(W, "reservas", []); t = decide(W, r)
    if t is None: return
    pedido = str(getattr(W.cfg, "mercancias", "auto")) not in ("auto", ""); W.log["mercancías"] = "sin sitio"
    with ind.paquetes(W):
        for t_ in range(t, -1, -1):
            for _ in range(2):
                p = plan(r, t_); C = busca(W, p, r, pedido)
                for s_, i, dr, s, giros, n, k, a, o, c, yd, me, pe, F_ in C[:3]:
                    f = float(r.choice(F_)); F = next((F for F in (proyecta(r, p, k, f) for _ in range(5)) if F and not F["obra"].rendijas() and not F["obra"].huecos), None)
                    if F is None: continue
                    R = rot(a); g = o + R @ np.array([p["W"] * f, 0.]); rail = W.rail_d.copy(); ind.asienta(W, F, a, g, g, np.array([0., 0., c]), "estación de mercancías", 28., rail=rail, orilla=(5.4, 1.7)); P = tiende(W, i, dr, s, giros, n, c); ferro.explanar(W); V = W.via; q = F["mundo"]; lado = np.vstack([a_ + (b_ - a_) * t[:, None] for a_, b_, t in zip(q, np.roll(q, -1, 0), [np.linspace(0, 1, 40)] * len(q))]); X = np.vstack([lado, P]); V["pasos"] = [z for z in V["pasos"] if np.linalg.norm(X - z["c"], axis=1).min() > 46.]; W.river_d = np.minimum(W.agua_d, np.maximum(W.rail_d - 3.5, 0)).astype(np.float32)
                    W.log["mercancías"] = {"vías": len(F["vías"]), "vagones": F["vagones"], "ha": round(p["W"] * p["D"] / 1e4, 1), "piezas": F["obra"].n, "empresas": [S.tema for S in F["solares"]], "desmonte": F["desmonte"], "máx": round(pe, 1), "abre": 10 * (len(giros) if giros and giros[0] == s else -len(giros)) + 10}; W.orillas = None; return
