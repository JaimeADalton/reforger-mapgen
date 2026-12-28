"""Puertos civiles: el industrial y el deportivo. Comparten con el naval (puerto.py) el cantil, la escollera y la búsqueda de costa; lo de tierra es otro mundo.

· Industrial: factoría cerrada con su garita; dos hileras de parcelas (tinglados, tanques, silos, almacenes) y, entre la segunda y el agua, la explanada con las
  grúas sobre carril y los acopios por lotes: contenedores, graneles, madera, acero, chatarra. Cargueros de cabotaje amarrados al cantil.
· Deportivo: abierto al pueblo. Avenida, paseo adoquinado con árboles, bancos, terrazas y quioscos, el rincón de los pescadores, la rampa con sus remolques y los
  pantalanes de madera con las barcas entre dedos.

Ejes propios: la puerta en el origen, +z hacia el mar; el cantil es la recta z = Df."""
import numpy as np

from . import aerodromo, bases, escalones, industria as ind, puerto
from .core import rng
from .industria import OFICIOS, TEMAS, Solar, batería, frente, jardín, llena, merienda
from .obra import JUEGO, MURO, Obra, bear, box, mio, piezas, rot
from .puerto import COTA

LADERA = 5.                                  # lo peor que puede encajar un puerto escalonado en la costa para que valga la pena
CLASES = ("puerto industrial", "puerto deportivo")
LARGOS = {"puerto industrial": (320, 280, 240, 200, 160), "puerto deportivo": (220, 180, 160, 140, 120)}
TABLA = .9                                                     # la escalera del muelle baja 1,4 m: el tablero del pantalán queda ahí
BUQUES = (("ShipWreckMetal_02", 25., 5.8), ("ShipWreckMetal_01", 20., 6.), ("ShipWreckMetal_03", 23.4, 7.), ("ShipWreckWooden_01", 23.4, 6.6))          # cascos de cabotaje, viejos pero a flote: (pieza, eslora, manga)
BARCAS = ("smallboat_01", "smallboat_02")
FONDA = ()                                                     # edificios de la fonda del puerto donde la taberna centroeuropea no pinta nada; vacío, la de siempre
JUEGO.update({
    "banco de paseo": "BenchStreet_01_green BenchStreet_01_red BenchStreet_02 BenchWooden_02_Painted", "jardinera": "FlowerpotStreet_01_octa_begonia_pink FlowerpotStreet_01_octa_begonia_red FlowerpotStreet_01_octa_Tagetes_yellow FlowerpotStreet_01_rect_long_begonia_white FlowerpotStreet_01_rect_long_Tagetes_orange FlowerpotStreet_01_rect_long_begonia_red",
    "sombrilla": "Sunshade_01 Sunshade_01_blue Sunshade_01_yellow Sunshade_01_rainbow", "mesa de terraza": "TableRecreation_01 TableRecreation_01_red TableRecreation_01_redyellow", "silla de terraza": "ChairRecreation_01_red ChairRecreation_01_white", "quiosco": "NewspaperBooth_E_01 NewspaperBooth_E_01_grey NewspaperBooth_E_01_redwhite NewspaperBooth_E_01_redyellow NewspaperBooth_USSR_01_grey",
    "papelera de paseo": "TrashBin_01 TrashBin_03_empty TrashBin_03_full TrashBin_02", "caseta de pescador": "FishermanShed_01 FishermanShed_01_V1 FishermanShed_01_V2 FishermanShed_02 FishermanShed_02_V1 FishermanShed_02_V2 FishermanShed_E_03_Addon_green", "red de pesca": "FishingNet_01 FishingNet_02 FishingNet_03", "nasa": "LobsterTrapWooden_01 LobsterTrapWooden_02",
    "secadero": "NetHanger_01_long", "secadero chico": "NetHanger_01_short", "fonda": "PubVillage_E_1L01 PubVillage_E_2L01 PubVillage_E_2L01_V1 PubVillage_E_2L01_V2 PubVillage_E_2L01_V7_Kamzik Pub~Rural RecreationCenter_01"})


# ---------------------------------------------------------------- oficios propios
def tinglado(S):
    """Almacén de tránsito: dos portones, uno a la calle y otro al muelle, y la mercancía entre medias."""
    X = ind.almacén(S)
    if X: S.cuenta["tinglado"] = 1; X["abierto"] = False
    return X


def lonja(S):
    """Casetas de pescadores en hilera mirando a la calle, con sus redes tendidas detrás y las cajas a la puerta."""
    r, W, D = S.r, S.w, S.d; N = piezas("caseta de pescador", "civil")
    if not N: return None
    S.puerta(ug := r.uniform(-.2, .2) * W, 6.); S.era("tierra"); u = -W / 2 + 1.; k = 0; v0 = r.uniform(6.5, 8.)
    while True:
        n = str(r.choice(N)); w, d = S.mide(n, 180. - frente(n))
        if u + w > W / 2 - .8: break
        if abs(u + w / 2 - ug) < w / 2 + 2.6: u += .8; continue
        if S.casa(n, u + w / 2, v0 + d / 2 + r.uniform(0, .5), 180.): k += 1; [S.pon(S.O.nombre(str(r.choice(["nasa", "red de pesca", "cajas de madera", "bidón suelto"]))) or "", u + w * f, v0 - .8, r.uniform(0, 360), "menudo") for f in (.12, .88) if r.random() < .7]
        u += w + r.uniform(.7, 2.4)
    if not k: return None
    S.via((ug, 0.), (ug, D - 3.), 4.); redes(S, int(r.integers(2, 5))); S.cuenta["casetas"] = k; return {"ug": ug, "abierto": True}


def redes(S, n):
    """Secaderos en paralelo con una red al lado."""
    f = S.O.nombre("secadero") or S.O.nombre("secadero chico")
    if not f: return
    a, b = S.mide(f); T = S.encaja(n * 2.1, b + .6, libre=1.4)
    if T: [T.pon(f, -T.w / 2 + 1. + 2.1 * i, T.d / 2, 0., "menudo", "recto", giro=S.r.normal(0, 2)) for i in range(n)]; m = S.O.nombre("red de pesca"); q = S.encaja(4.4, 3.8, libre=1.); m and q and q.pon(m, 0., q.d / 2, S.r.uniform(0, 360), "menudo")


def remolque(S, T, u, v, y):
    """Una barca en su remolque."""
    if not mio("BoatTrailer_01"): return
    if T.pon("BoatTrailer_01", u, v, y, "acopio") is not None and S.r.random() < .78 and mio(BARCAS[0]): T.pon(str(S.r.choice(BARCAS)), u, v, y, "encima", "recto", cubre=True, dy=1.72)


def varadero(S):
    """Taller de ribera: la nave, las barcas invernando en remolques y los aparejos."""
    r, W, D = S.r, S.w, S.d; N = [n for f in ("taller chico", "nave chica", "taller") for n in piezas(f, "civil")]; e = None
    for n in r.permutation(N)[:6]:
        n = str(n); w, d = S.mide(n, 180. - frente(n))
        if w < W - 10. and d < D - 9.: e = S.casa(n, -(W / 2 - w / 2 - .9), D - d / 2 - .8, 180.)
        if e: break
    ug = W / 2 - 5.; S.puerta(ug, 7.); S.via((ug, 0.), (ug, D - 3.), 5.); S.era("grava"); k = 0
    for q in (5, 4, 3, 3, 2):
        T = S.encaja(q * 3.1 + .4, 7., libre=3.)
        if T: [remolque(S, T, -T.w / 2 + 1.7 + 3.1 * i, T.d / 2, 180. * (r.random() < .5)) for i in range(q)]; k += q
    redes(S, 2); S.cuenta["remolques de barca"] = k; return {"ug": ug, "abierto": False} if k else None


def terraza(O, r, at, g, w, d, mesas=None):
    """Mesas con sombrilla y sillas alrededor, en filas. at(u, v) va de los ejes de la terraza a los del recinto."""
    s = O.nombre("sombrilla"); m = O.nombre("mesa de terraza"); k = O.nombre("silla de terraza"); n = 0
    if not (m and k): return 0
    nu, nv = max(1, int(w // 3.)), max(1, int(d // 2.9))
    for i in range(nu):
        for j in range(nv):
            if r.random() < .12: continue
            c = np.array([(i - (nu - 1) / 2) * 3. + r.normal(0, .1), (j + .5) * d / nv + r.normal(0, .1)])
            if O.pon(m, *at(*c), g + r.normal(0, 5), centro=True, tag="menudo") is None: continue
            n += 1; s and r.random() < .85 and O.pon(s, *at(*c), g, centro=True, cubre=True, tag="menudo", modo="recto"); q0 = r.uniform(0, 360)
            for q in range(int(r.integers(2, 5))): t = np.radians(q0 + 90. * q); v = np.array([np.sin(t), np.cos(t)]) * .92; O.pon(k, *at(*(c + v)), g + q0 + 90. * q + 180. + r.normal(0, 9), centro=True, cubre=True, tag="menudo")
    return n


def fonda(S):
    """El restaurante del puerto: edificio al fondo, terraza delante y unas plazas de aparcamiento."""
    r, W, D = S.r, S.w, S.d; C = [n for n in FONDA or piezas("fonda", "civil") if S.mide(n, 180. - frente(n))[0] < W - 7.5 and S.mide(n, 180. - frente(n))[1] < D - 8.]
    if not C: return None
    n = str(r.choice(C)); w, d = S.mide(n, 180. - frente(n)); u = -(W / 2 - w / 2 - .8); v = D - d / 2 - .8
    if not S.casa(n, u, v, 180.): return None
    ug = W / 2 - 4.6; S.puerta(ug, 6.4); S.via((ug, 0.), (ug, D - 3.), 4.6); S.era("adoquín", max(u - w / 2 - .4, -W / 2), min(u + w / 2 + .4, W / 2), 0., v - d / 2); h = v - d / 2 - 3.4
    if h > 3.: S.cuenta["mesas"] = terraza(S.O, r, lambda a, b: S.p(u + a, 1.6 + b), S.g, w - 2., min(h, 6.4)); S.claro((u - w / 2, 1.6 + min(h, 6.4) / 2), (u + w / 2, 1.6 + min(h, 6.4) / 2), min(h, 6.4) / 2)
    [S.pon(S.O.nombre("jardinera") or "", a, .75, 0., "menudo") for a in np.arange(u - w / 2 + 1., u + w / 2, 3.4)]; batería(S, "coches", 4); jardín(S); return {"ug": ug, "abierto": True}


def jardines(S):
    """Parque de paseo: dos sendas que se cruzan en una glorieta, bancos mirando al centro, césped y árboles."""
    r, W, D = S.r, S.w, S.d; O = S.O; S.era("hierba"); S.valla = S.frente = None; c = np.array([r.uniform(-.08, .08) * W, D * r.uniform(.44, .56)]); R0 = min(5.4, D * .2); q = np.linspace(0, 2 * np.pi, 17)[:-1]; O.manchas.append(([S.p(*(c + R0 * np.array([np.sin(t), np.cos(t)]))) for t in q], "adoquín")); P = []
    for a, b in (((c[0], 0.), (c[0], D)), ((-W / 2, c[1]), (W / 2, c[1]))): a, b = np.array(a), np.array(b); O.manchas += aerodromo._banda(np.array([S.p(*a), S.p(*b)]), 2.6, "adoquín"); P.append((a, b)); S.claro(tuple(a), tuple(b), 1.4)
    M = [n for n in ("Fountain_01", "StatueAnchor_01", "MonumentStone_01", "FlagpoleSquare") if mio(n)]; m = str(r.choice(M)) if M else None; m and O.pon(m, *S.p(*c), S.g + 180., centro=True, modo="recto", tag="")
    for t in np.radians([45., 135., 225., 315.]): v = np.array([np.sin(t), np.cos(t)]); p = c + v * (R0 - .7); n = O.nombre("banco de paseo"); n and O.pon(n, *S.p(*p), bear(S.p(*c) - S.p(*p)), centro=True, tag="menudo"); n = O.nombre("jardinera"); w = np.array([v[1], -v[0]]); n and O.pon(n, *S.p(*(p + w * 1.9)), S.g + np.degrees(t), centro=True, tag="menudo")
    for a, b in P:                                             # bancos, luz y papeleras a lo largo de las sendas
        l = np.linalg.norm(b - a); t = (b - a) / l; m = np.array([-t[1], t[0]])
        for i, s in enumerate(np.arange(4., l - 3., 6.5)):
            p = a + t * s
            if np.linalg.norm(p - c) < R0 + 1.6: continue
            e = 1. if i % 2 else -1.; n = O.nombre("banco de paseo") if i % 2 == 0 else "LampStreet_E_01_4m" if mio("LampStreet_E_01_4m") else None; n and O.pon(n, *S.p(*(p + m * e * 1.75)), bear(S.p(*p) - S.p(*(p + m * e))), centro=True, tag="menudo" if i % 2 == 0 else "farola", modo=None if i % 2 == 0 else "recto")
    A = []
    for _ in range(int(W * D / 9.)):
        p = np.array([r.uniform(-W / 2 + 1.8, W / 2 - 1.8), r.uniform(1.8, D - 1.8)])
        if min(abs(p[0] - c[0]), abs(p[1] - c[1])) > 2.6 and np.linalg.norm(p - c) > R0 + 1.6 and all(np.linalg.norm(p - z) > 5.6 for z in A): A.append(p); S.F["arboles"].append((*S.p(*p), "paseo"))
    return {"ug": 0., "abierto": True}


TEMAS.update({
    "tinglado": (tinglado, 34, 56, 78, 30, 60, ["palés vacíos", "cajas de madera", "cajas grandes", "bobinas"], {"acopio": 2., "contenedores": 1., "remolques": .8, "camiones": .6, "torre de luz": .5, "caseta": .4}, ("hormigón", "asfalto"), ("paneles", "malla alta"), .42),
    "lonja": (lonja, 22, 34, 50, 18, 44, ["cajas de madera", "bidones", "palés vacíos"], {"acopio": .8, "coches": .5}, ("tierra", "grava"), (None,), .56),
    "varadero": (varadero, 28, 38, 54, 22, 44, ["tablas", "bidones", "palés vacíos"], {"acopio": 1., "coches": .5, "rincón": .6}, ("grava", "tierra"), ("malla azul", "malla", "malla verde"), .4),
    "fonda": (fonda, 24, 30, 40, 22, 44, ["palés vacíos"], {"coches": .6, "jardín": .6}, ("hierba", "grava"), (None, "malla verde"), .5),
    "jardines": (jardines, 22, 32, 52, 20, 44, ["palés vacíos"], {}, ("hierba",), (None,), 1.)})
OFICIOS["dársena"] = {"tinglado": 3., "almacén": 1.2, "tanques": 1.2, "contenedores": 1.6, "silos": 1., "materiales": .8, "remolques": .7, "gran nave": .7, "talleres": .5, "oficinas": .4, "aparcamiento": .3}
OFICIOS["trasera de puerto"] = {"almacén": 1.6, "oficinas": .9, "talleres": 1., "remolques": 1.2, "cisternas": .7, "naves": .8, "aparcamiento": .7, "cantina": .4, "contenedores": 1., "materiales": .8, "cocheras": .6, "chatarrería": .4, "gran nave": .7}
OFICIOS["marina"] = {"varadero": 1.7, "lonja": 1.5, "fonda": 2.2, "jardines": 2.2, "aparcamiento": 1.5, "verde": 1e-7, **{k: 1e-7 for k in ("almacén", "talleres", "materiales", "naves", "contenedores", "remolques", "chatarrería")}}


# ---------------------------------------------------------------- lo común
def ficha(r, clase, P, Df, b, voc, modo, U):
    F = {"r": r, "obra": Obra(r, "civil"), "P": P, "contorno": P.copy(), "zona": P.copy(), "bando": "civil", "clase": clase, "tipo_puerto": clase, "partido": clase, "vocación": voc, "modo": modo, "b": b, "U": U, "claros": np.array([[0., 4., 0., 1., 8., 4.]]), "solares": [], "pretiles": [], "arboles": [], "cabos": [], "pav": [], "líneas": [], "números": [], "fila": [], "alveolos": [], "helis": [], "torres": [], "gasto": float(r.beta(2, 3)), "berma": "hormigón", "abiertos": (2,)}
    F.update(espigones=[], mole=None, foso=None, rampa=None, sb=1, Df=Df, largo=float(np.ptp(P[:, 0]))); return F


def ocupado(F, p, h):
    """¿Sale de este punto del cantil un espigón, un pantalán o la rampa? h: media eslora de quien quiere atracar."""
    if abs(p[1] - F["Df"]) > 1.: return False
    return any(abs(p[0] - e) < 4.8 + h for e, _ in F["espigones"]) or bool(F["mole"] and abs(p[0] - F["mole"][0]) < F["mole"][1] / 2 + h + 1.) or any(abs(p[0] - x) < h + (12.5 if F["dedos"] else 9.) for x, _ in F.get("pantalanes", ())) or bool(F["rampa"] and abs(p[0] - F["rampa"][0]) < h + 11.)


def flota(r, F):
    """Barcos amarrados a lo largo del cantil: cargueros viejos en el puerto industrial, pesqueros en el otro. Uno por hueco, con aire entre proa y popa."""
    O = F["obra"]; rico = F["clase"] == "puerto industrial"; N = [q for q in BUQUES if mio(q[0])] if rico else []; P = [("fishing_boat", 14., 4.8, 0.)] if mio("fishing_boat") else []; B = [(n, l, w, -1.5) for n, l, w in N]; F["barcos"] = 0; F["amarre"] = float(r.uniform(.35, .75) if rico else r.uniform(.3, .6))
    if not (B or P): return
    for a, c, g in F["atraque"]:
        a, c = np.array(a, float), np.array(c, float); L = np.linalg.norm(c - a); t = (c - a) / max(L, 1e-6); m = rot(g)[:, 1]; s = r.uniform(5., 22.)
        while s < L - 20.:
            G = B if B and (not P or r.random() < .72) else P; n, l, w, y = G[int(r.integers(len(G)))]; q = a + t * (s + l / 2) + m * (w / 2 + .75)
            if s + l > L - 4.: break
            if not ocupado(F, a + t * (s + l / 2), l / 2) and r.random() < F["amarre"]: O.pon(n, *q, bear(t * (1 if r.random() < .5 else -1)) + r.normal(0, .8), centro=True, modo="cota", dy=y, cubre=True, tag="barco"); F["barcos"] += 1; s += l
            s += r.uniform(5., 34.)


def en_tierra(F, n, x, z, y=0., **k):
    """Una pieza sobre el muelle: en los cajones, a su cota; más adentro, sobre el terreno."""
    if z > F["Df"] - 6.2: k.update(modo="cota", dy=COTA - .06 + k.get("dy", 0.))          # la losa del cajón está gastada: hace aguas de hasta ocho centímetros
    return F["obra"].pon(n, x, z, y, centro=True, **k)


# ---------------------------------------------------------------- el industrial
def industrial(r, largo):
    Lq = 20. * round(largo / 20.); f = r.uniform(.32, .68); xa = -round(f * Lq / 2) * 2.; xb = xa + Lq; b = 4. + float(r.choice([1.4, 1.8, 2.2])); df = float(r.uniform(28., 42.)); dc = float(r.uniform(32., 46.)); ap = float(r.uniform(35., 41.)); zr = df + b; zq = zr + b + dc; Df = zq + ap; P = np.array([[xa, 0.], [xb, 0.], [xb, Df], [xa, Df]])
    F = ficha(r, "puerto industrial", P, Df, b, "dársena", "factoría", 8.6); O = F["obra"]; e = {"paneles": 3., "malla alta": 1.4, "ladrillo": .7}; q = [n for n in e if O.piezas_muro(n)]; F["estilo"] = str(r.choice(q, p=np.array([e[n] for n in q]) / sum(e[n] for n in q))); F["ap"], F["zq"], F["zr"] = ap, zq, zr
    s = 1. if r.random() < .5 else -1.; fin, otro = (xb, xa) if s > 0 else (xa, xb); xr = fin - s * (b + .3); X = [xr] + ([0.] if Lq >= 200 and r.random() < .8 else []); V = [((0., 0.), (0., zr)), ((otro + s * 4.5, zr), (xr, zr))] + [((x, zr), (x, zq + 3.)) for x in X]; F["viales"] = [{"Q": np.array(v, float), "kind": "asfalto", "w": 8.} for v in V]; F["accesos"] = X
    F["cabos"] += [((-b, 0.), (b, 0.), F["U"]), ((otro, zr - b), (otro, zr + b), 0.), ((fin, zr - b), (fin, zq), 0.), ((xa, zq), (xa, Df - .3), 0.), ((xb, zq), (xb, Df - .3), 0.)]; F["sin_cerca"] = (("z", round(zq, 2)),)
    # el agua: dedos, muelle ancho o cantil corrido
    if Lq >= 240 and r.random() < .34: wm = 40.; xm = float(np.clip(r.uniform(-.3, .3) * Lq + (xa + xb) / 2, xa + 50., xb - 50.)); F["mole"] = (xm, wm, 20. * int(r.integers(4, 7)) + 8.1)
    elif r.random() < .55: F["espigones"] = [(float(r.uniform(xa + 60., xb - 60.)), 20. * int(r.integers(3, 6)))] if Lq >= 160 else []
    ind.puerta(F); H1 = [(np.array([x1, df]), 180., x1 - x0, df) for x0, x1 in ((xa, -b), (b, xb)) if x1 - x0 > 9.]; x0, x1 = (xa, xr - b) if s > 0 else (xr + b, xb); C = [x0, *([-b, b] if 0. in X else []), x1]; H2 = [(np.array([u, zr + b]), 0., v - u, dc) for u, v in zip(C[::2], C[1::2]) if v - u > 9.]
    j = [i for i, h in enumerate(H1) if h[2] > 30.]
    if j: F["portería"] = 1.
    O.manchas.append(([[xa, zq], [xb, zq], [xb, Df], [xa, Df]], "hormigón")); m = Df - ap / 2; F["pav"] = [("RG_Runway_40m", np.array([[xa + .6, m - 2.], [xb - .6, m - 2.]]), ap - 4.2)]
    if F["mole"]: xm, wm, lm = F["mole"]; F["pav"].append(("RG_Runway_40m", np.array([[xm, Df - 7.], [xm, Df + lm - 7.4]]), wm - 14.2))
    ind.puebla(r, F, H2, "dársena"); ind.puebla(r, F, H1, "trasera de puerto"); puerto._escollera(r, F, r.random() < .55); puerto._cantil(r, F); explanada(r, F); ind.cercas(F)
    for q in O.Q:                                              # los últimos paños de cada costado van sobre los cajones, no en el agua de debajo
        if q[2] > Df - 16. and q[5].get("tag") in ("cerca", "tabique", "poste"): q[5].update(modo="cota", dy=COTA - .03)
    ind.finales(F); ind.farolas(F); ind.acera(F); ind.remata(F); return F


LOTES = {"contenedores": 3., "graneles": 1.5, "madera": 1.1, "acero": 1.2, "chatarra": .7, "bultos": 1.4, "camiones": .8}
GÉNERO = {"madera": ["madera empacada", "tablas"], "acero": ["bobinas", "chapa empacada", "tubos", "chapa"], "bultos": ["cajas grandes", "cajas de madera", "palés vacíos", "bobinas"]}


def explanada(r, F):
    """Entre los tinglados y el agua: carriles y grúas junto al borde y, detrás, los acopios por lotes con calles entre ellos."""
    O, Df, ap, zq = F["obra"], F["Df"], F["ap"], F["zq"]; xa, xb = F["P"][0, 0], F["P"][1, 0]; z1, z2 = Df - 9.6, Df - 18.4; G = [n for n in puerto.GRUAS if mio(n)]; raíl = mio("HarborRail_01_8m") and bool(G); a, c = xa + 9., xb - 9.; n = 0
    if raíl:
        k = int((c - a) // 8.); x0 = (a + c) / 2 - k * 4. + 4.; [O.pon("HarborRail_01_8m", x0 + 8. * i, z, 0., modo="recto", cubre=True, dy=.012, tag="carril") for z in (z1, z2) for i in range(k)]; [O.pon("HarborRail_01_4m_end", x0 + e, z, 0. if e > 0 else 180., modo="recto", tag="carril") for z in (z1, z2) for e in (-6., 8. * k - 2.)]
        g = str(r.choice(G)); x = a + r.uniform(12, 26)
        while x < c - 10.: n += O.pon(g if r.random() < .7 else str(r.choice(G)), x, (z1 + z2) / 2, 180. if r.random() < .5 else 0., centro=True, modo="recto", tag="grúa") is not None; x += r.uniform(38, 66)
    F["grúas"] = n; X = sorted(F["accesos"]); cortes = [xa + 1.6]; [cortes.extend((x - 4.6, x + 4.6)) for x in X]; cortes.append(xb - 1.6); w_ = ap - 20.2 - 3.4; ant = None; F["lotes"] = []
    for u, v in zip(cortes[::2], cortes[1::2]):
        x = u
        while v - x > 12.:
            w = float(min(r.uniform(20., 46.), v - x)); w = v - x if v - x - w < 17. else w; p = np.array([q * (.12 if t == ant else 1.) for t, q in LOTES.items()]); t = str(r.choice(list(LOTES), p=p / p.sum())); ant = t; lote(r, F, t, x + w / 2, Df - 20.2, w - 2.4, w_); x += w
    N = [O.nombre(q) for q in ("torre de luz",) if O.nombre(q)]
    if N: [O.pon(N[0], x, zq + 1.7, 180., centro=True, modo="recto", tag="farola") for x in np.arange(xa + r.uniform(12, 30), xb - 8., r.uniform(48., 62.)) if all(abs(x - q) > 6.5 for q in X)]
    C = piezas("contenedor civil", "civil"); F["mole"] and puerto._mole(r, F, C, G, bool(raíl)); flota(r, F); borde(r, F)


def lote(r, F, t, x, z, w, d):
    """Un trozo de explanada con un solo género. Se mira desde el muelle: la v crece hacia los tinglados."""
    S = Solar(F, (x, z), 180., w, d); S.gen = GÉNERO.get(t, ["palés vacíos"]); S.tema = t; O = F["obra"]; n = O.n
    if t == "contenedores":
        a, b = S.mide(O.nombre("contenedor civil") or "CargoContainer_01_20ft_blue"); k = int((w + .1) // (a + .1)); m = max(1, int((d + .3) // (b + .3))); p = r.uniform(0, max(k - 1, 1)); marca = O.nombre("contenedor civil")
        for j in range(m):
            for i in range(k):
                if i in (0, k - 1) and r.random() < .2: continue
                n_ = marca if r.random() < .5 else O.nombre("contenedor civil"); u, v = (i - (k - 1) / 2) * (a + .1), b / 2 + .1 + j * (b + .3); y = 180. * (r.random() < .5)
                if S.pon(n_, u + r.normal(0, .03), v, y, "contenedor", "recto") is None: continue
                for h in (1, 2, 3):
                    if r.random() > .8 - .1 * abs(i - p) - .22 * (h - 1): break
                    S.pon(marca if r.random() < .5 else O.nombre("contenedor civil"), u, v, y, "encima", "recto", cubre=True, dy=2.61 * h)
    elif t == "graneles":                                      # montones entre paños de hormigón, con la boca al muelle
        k = max(2, int(w // 9.)); a = w / k; T = "bloques" if O.piezas_muro("bloques") else None; f = str(r.choice(["grava grande", "arena", "grava"]))
        if T: O.muro(S.p(-w / 2, d - .3), S.p(w / 2, d - .3), T, "pretil"); [O.muro(S.p(-w / 2 + a * i, d - .45), S.p(-w / 2 + a * i, 1.6), T, "pretil") for i in range(k + 1)]
        for i in range(k):
            m = O.nombre(f if r.random() < .6 else str(r.choice(["grava grande", "arena", "grava"])))
            if m and r.random() < .9: q = min(1., (a - 1.) / max(S.mide(m))); O.pon(m, *S.p(-w / 2 + a * (i + .5), d - 1. - S.mide(m)[1] * q / 2), S.g + r.choice([0., 180.]), q, centro=True, tag="acopio", modo="pisa")
    elif t == "camiones": [batería(S, q) for q in ("remolques", "camiones", "contenedores largos") if r.random() < .9]
    elif t == "chatarra": llena(S, {"chatarra": 2., "desguace": 1.2, "cubas": .8}, .3)
    else: [ind.acopio(S) for _ in range(7)]
    F["lotes"].append((t, O.n - n))


def borde(r, F):
    """El filo del muelle: cabrestantes, escalas ya puestas, palés a medio cargar y neumáticos."""
    O, Df = F["obra"], F["Df"]; xa, xb = F["P"][0, 0], F["P"][1, 0]; x = xa + r.uniform(6, 14)
    while x < xb - 6.:
        t = str(r.choice(["palés vacíos", "cajas de madera", "bidones", "HarborWinch_01", "bobinas", "papelera civil", "Bollard Pier"])); n = O.nombre(t) if piezas(t, "civil") else None
        if n and not ocupado(F, np.array([x, Df]), 1.5): en_tierra(F, n, x, Df - r.uniform(2.2, 3.4), 180. if t == "HarborWinch_01" else r.choice([0., 90.]) + r.normal(0, 4), tag="muelle")
        x += r.uniform(9., 24.)


# ---------------------------------------------------------------- el deportivo
def deportivo(r, largo):
    Lq = 20. * round(largo / 20.); f = r.uniform(.34, .66); xa = -round(f * Lq / 2) * 2.; xb = xa + Lq; b = 5.4; dt = float(r.uniform(26., 40.)); zs = dt + b; pa = float(r.uniform(17., 24.)); Df = zs + b + pa; P = np.array([[xa, 0.], [xb, 0.], [xb, Df], [xa, Df]])
    F = ficha(r, "puerto deportivo", P, Df, b, "marina", "polígono", 2 * b - .4); O = F["obra"]; F["estilo"] = str(r.choice([q for q in ("malla verde", "malla azul") if O.piezas_muro(q)] or ["malla"])); F["viales"] = [{"Q": np.array(q, float), "kind": "asfalto", "w": 8.} for q in (((0., 0.), (0., zs)), ((xa + 1.5, zs), (xb - 1.5, zs)))]; F["zs"], F["pa"] = zs, pa
    F["cabos"].append(((-b, 0.), (b, 0.), F["U"])); F["berma"] = str(r.choice(["adoquín", "hormigón"])); F["relevo"] = ["aparcamiento", "jardines", "lonja"]
    s = 1. if r.random() < .5 else -1.; F["rampa"] = (xb - 16. if s > 0 else xa + 16., s) if r.random() < .85 else None; pantalanes(r, F, s)
    H = [(np.array([x1, dt]), 180., x1 - x0, dt) for x0, x1 in ((xa, -b), (b, xb)) if x1 - x0 > 9.]
    ind.puerta(F); ind.puebla(r, F, H, "marina"); puerto._escollera(r, F, r.random() < .5); puerto._cantil(r, F); O.manchas.append(([[xa, zs + b - .2], [xb, zs + b - .2], [xb, Df - 5.], [xa, Df - 5.]], F.setdefault("firme", str(r.choice(["adoquín", "adoquín", "hormigón"]))))); paseo(r, F, s); amarra(r, F); flota(r, F); ind.cercas(F); ind.finales(F); ind.farolas(F); ind.acera(F); ind.remata(F); return F


def pantalanes(r, F, s):
    """Cuántos, dónde y cómo son: con dedos o de costado, de uno o dos tramos, alguno rematado en te."""
    xa, xb = F["P"][0, 0], F["P"][1, 0]; a, c = xa + 15., xb - 15.; ra = F["rampa"]
    if ra: a, c = (a, ra[0] - 26.) if s > 0 else (ra[0] + 26., c)
    dedos = r.random() < .6; paso = 36. if dedos else 27.; n = max(1, int((c - a) // paso) + 1); n = min(n, int(r.integers(2, 6))); w = (n - 1) * paso; x0 = r.uniform(a, max(a, c - w)); F["pantalanes"] = [(x0 + i * paso, 1 if r.random() < .4 else 2) for i in range(n) if x0 + i * paso < c + 1.]; F["dedos"] = dedos; F["pantalán"] = max([t for _, t in F["pantalanes"]], default=1) * 23.6 + 8.


def amarra(r, F):
    """Pantalanes de madera al pie de las escaleras del muelle, con sus barcas."""
    O, Df = F["obra"], F["Df"]; n, m = "PierWooden_01_25m", "PierWooden_01_10m"; y = TABLA - 1.; k = 0; V = [q for q in BARCAS if mio(q)]; pon = lambda n_, x, z, g, dy=y, tag="muelle": O.pon(n_, x, z, g, centro=False, modo="cota", dy=dy, cubre=True, tag=tag)
    if not mio(n) or not mio(m): F["barcas"] = 0; return
    def barca(x, z, g, grande=False):
        q = "seafox" if grande and mio("seafox") else str(r.choice(V)) if V and r.random() < .9 else next((p for p in ("PedalBoat_01_blue", "PedalBoat_01_red") if mio(p) and r.random() < .5), None)
        return bool(q) and pon(q, x, z, g + r.normal(0, 1.6), 0., "barco") is not None
    for x, t in F["pantalanes"]:
        pon("Pier_Stairs02" if mio("Pier_Stairs02") else "Pier_Stairs01", x, Df + .05, 0., COTA); z0 = Df + 2.1; [pon(n, x, z0 + 11.7 + 23.6 * i, 0.) for i in range(t)]; z9 = z0 + 23.6 * t; lleno = r.uniform(.45, .92)
        if F["dedos"]:
            z = z0 + 6.2
            while z < z9 - 1.:
                for s in (-1, 1):
                    pon(m, x + s * 11.1, z, 90. * s)
                    for o in (-2.2, 2.2):                      # dos barcas por dedo, una a cada banda, con la proa al pantalán
                        if r.random() < lleno and z + o < z9 + 2.: k += barca(x + s * (.8 + 4.4 + r.uniform(0, .6)), z + o, -90. * s if r.random() < .75 else 90. * s)
                z += 8.6
        te = r.random() < .5
        if not F["dedos"]:
            for s in (-1, 1):
                z = z0 + 4.2
                while z < z9 - (3.4 if te else 1.6): k += r.random() < lleno and barca(x + s * (.8 + 4.1 + r.uniform(0, .5)), z, -90. * s if r.random() < .8 else 90. * s); z += r.uniform(3.1, 3.7)
        if te: [pon(m, x + s * 11.1, z9 - .9, 90. * s) for s in (-1, 1)]; k += barca(x + r.uniform(-4, 4), z9 + 1.9, 90., True); mio("LampStreet_E_01_4m") and O.pon("LampStreet_E_01_4m", x, z9 - .9, 0., centro=True, modo="cota", dy=TABLA, cubre=True, tag="farola")
        for z in np.arange(z0 + 3., z9 - 2., 11.8): q = str(r.choice(["LifeBuoy_01_stand", "nasa", "red de pesca"])); q = O.nombre(q) if piezas(q, "civil") else None; q and r.random() < .5 and max(box(q)[3] - box(q)[0], .1) < 1.3 and O.pon(q, x + r.choice([-.45, .45]), z, 90., centro=True, modo="cota", dy=TABLA, cubre=True, tag="muelle")
    F["barcas"] = k


SALAS = {"terraza": 2.2, "estar": 2.6, "quiosco": 1.3, "mercado": 1.4, "monumento": 1., "juegos": 1.}


def paseo(r, F, s):
    """El paseo entre la avenida y el muelle: hilera de árboles junto a la calle, farolas a compás y, entre ellas, estancias distintas. En el lado de la rampa, los pescadores."""
    O, Df, zs, b, pa = F["obra"], F["Df"], F["zs"], F["b"], F["pa"]; xa, xb = F["P"][0, 0], F["P"][1, 0]; z0 = zs + b; zm = Df - 8.1; esp = float(r.uniform(8.5, 12.)); xs = np.arange(xa + 4., xb - 3., esp); F["arboles"] += [(float(x), z0 + 1.2, "paseo") for x in xs if r.random() < .94]; O.manchas += [([[x - .8, z0 + .4], [x + .8, z0 + .4], [x + .8, z0 + 2.], [x - .8, z0 + 2.]], "tierra") for x in xs]
    for i, x in enumerate(np.arange(xa + 4. + esp / 2, xb - 3., esp)):          # entre árbol y árbol, banco o jardinera mirando al mar; en el filo del adoquín, la luz
        n = O.nombre("banco de paseo" if i % 2 else "jardinera"); n and O.pon(n, x, z0 + 1.1, 0., centro=True, tag="menudo"); i % 2 and r.random() < .4 and O.nombre("papelera de paseo") and O.pon(O.nombre("papelera de paseo"), x + 1.7, z0 + 1.1, 0., centro=True, tag="menudo")
        if i % 2 == 0 and mio("LampStreet_E_01_4m"): O.pon("LampStreet_E_01_4m", x, zm - .6, 0., centro=True, modo="recto", tag="farola")
    a, c = xa + 3., xb - 3.; ra = F["rampa"]; p0 = None
    if ra: p0 = (ra[0] - 13., c) if s > 0 else (a, ra[0] + 13.); a, c = (a, p0[0]) if s > 0 else (p0[1], c); pescadores(r, F, *p0, s)
    x = a; ant = None; F["salas"] = []; alto = zm - 1.5 - (z0 + 2.6)          # el fondo útil de cada estancia
    while c - x > 7.:
        w = float(min(r.uniform(11., 24.), c - x)); w = c - x if c - x - w < 8. else w; p = np.array([q * (.1 if t == ant else 1.) * (.4 if t in F["salas"] and t in ("monumento", "juegos", "quiosco") else 1.) for t, q in SALAS.items()]); t = str(r.choice(list(SALAS), p=p / p.sum())); ant = t
        if sala(r, F, t, x + w / 2, z0 + 2.6, w - 2., alto): F["salas"].append(t)
        x += w
    # sobre el muelle: aparejos, pescantes y algún banco al sol
    x = xa + r.uniform(5, 12)
    while x < xb - 5.:
        t = str(r.choice(["nasa", "red de pesca", "banco de paseo", "Davit_01", "cajas de madera", "FishingRope_01", "FishingBuoy_01"])); n = O.nombre(t) if piezas(t, "civil") else None
        if n and not (ra and abs(x - ra[0]) < 11.5) and all(abs(x - q) > 4. for q, _ in F["pantalanes"]): en_tierra(F, n, x, Df - (1.1 if t == "Davit_01" else r.uniform(1.8, 3.2)), 0. if t in ("Davit_01", "banco de paseo") else r.uniform(0, 360), tag="muelle")
        x += r.uniform(5., 14.)


def sala(r, F, t, x, z, w, d):
    """Una estancia del paseo, de w por d, con su asunto."""
    O = F["obra"]; at = lambda u, v: np.array([x + u, z + v]); P = lambda f, u, v, y=0., **k: (n := O.nombre(f) if piezas(f, "civil") else None) and O.pon(n, *at(u, v), y, centro=True, tag=k.pop("tag", "menudo"), **k)
    if d < 3.: return False
    if t == "terraza":
        q = r.random() < .6 and w > 14. and d > 5.4; u = w / 2 - 2.8 if r.random() < .5 else -w / 2 + 2.8
        if q: P("quiosco", u, d / 2, 90. if u < 0 else 270., modo="recto", tag="casa")
        l = w - (6.2 if q else 0.); c = -np.sign(u) * 3.1 if q else 0.; n = terraza(O, r, lambda a, v: at(c + a, v), 0., l, d); [P("jardinera", c + e * (l / 2 + .1), d * k, 90.) for e in (-1, 1) for k in (.2, .8)]; return n > 0
    if t == "estar":
        for k in range(max(1, int(w // 6.))): u = (k - (max(1, int(w // 6.)) - 1) / 2) * 6.; P("banco de paseo", u - 1.3, d * .3, 0.); P("banco de paseo", u + 1.3, d * .3, 0.); P("jardinera", u + 3., d * .3, 0.); d > 5.5 and (P("banco de paseo", u, d * .82, 180.), P("papelera de paseo", u + 1.6, d * .82, 0.))
        return True
    if t == "quiosco": P("quiosco", 0., d / 2, r.choice([0., 180.]), modo="recto", tag="casa"); [P("jardinera", e * 3.6, d / 2, 90.) for e in (-1, 1)]; mio("PhoneBooth_E_01") and O.pon("PhoneBooth_E_01", *at(w / 2 - 1.2, d / 2), 0., centro=True, modo="recto", tag="menudo"); [P("banco de paseo", e * 5.4, d * .4, 0.) for e in (-1, 1) if w > 14.]; return True
    if t == "mercado":                                         # el pescado de la mañana: puestos en dos filas cara a cara
        if not mio("MarketStand_01"): return False
        for j, y in ((.24, 180.), (.78, 0.)) if d > 5. else ((.5, 0.),):
            for u in np.arange(-w / 2 + 1.8, w / 2 - 1.2, 3.1):
                if r.random() < .14: continue
                O.pon("MarketStand_01", *at(u, d * j), y + r.normal(0, 2), centro=True, tag="menudo"); mio("MarketStand_01_Umbrella") and r.random() < .8 and O.pon("MarketStand_01_Umbrella", *at(u, d * j), y, centro=True, cubre=True, modo="recto", tag="menudo"); r.random() < .5 and P(str(r.choice(["cajas de madera", "nasa", "palés vacíos"])), u + 1.5, d * j + (.9 if y == 0. else -.9), r.uniform(0, 360))
        return True
    if t == "monumento":
        n = next((q for q in r.permutation(["StatueAnchor_01", "Fountain_01", "FlagpoleSquare", "MonumentStone_01"]) if mio(str(q))), None)
        if n is None: return False
        n = str(n); mio("StatueAnchor_01_stand") and n == "StatueAnchor_01" and O.pon("StatueAnchor_01_stand", *at(0., d / 2), 0., centro=True, modo="pisa", cubre=True, tag=""); O.pon(n, *at(0., d / 2), r.choice([0., 180.]), centro=True, modo="recto", cubre=True, dy=.2 if n == "StatueAnchor_01" else 0., tag=""); [P("jardinera", 4.2 * np.sin(q), d / 2 + min(4.2, d / 2 - .4) * np.cos(q), np.degrees(q)) for q in np.radians([45., 135., 225., 315.])]; [P("banco de paseo", e * 5.4, d / 2, 90. * e + 180.) for e in (-1, 1) if w > 13.]; return True
    if t == "juegos":
        N = [n for n in ("PlaygroundSlide_01", "PlaygroundSwing_01", "PlaygroundSphere_01", "PlaygroundClimber_01", "PlaygroundClimber_02") if mio(n)]
        if not N: return False
        O.manchas.append(([at(-w / 2, 0.), at(w / 2, 0.), at(w / 2, d), at(-w / 2, d)], "tierra")); u = -w / 2 + .5
        for n in r.permutation(N): B = box(str(n)); a, h = B[3] - B[0], B[5] - B[2]; (y := 0. if h < d else 90.); a, h = (a, h) if y == 0. else (h, a); ok = u + a < w / 2 and h < d and O.pon(str(n), *at(u + a / 2, d / 2), y, centro=True, modo="recto", tag="menudo") is not None; u += a + 1.4 if ok else 0.
        [P("banco de paseo", e * (w / 2 + .3), d / 2, 270. if e > 0 else 90.) for e in (-1, 1)]; return True
    return False


def pescadores(r, F, a, c, s):
    """El rincón de la rampa: casetas con la espalda a la avenida, secaderos, nasas apiladas y remolques."""
    O, zs, b, Df = F["obra"], F["zs"], F["b"], F["Df"]; z0 = zs + b + 2.6; ra = F["rampa"][0]; N = piezas("caseta de pescador", "civil"); x = a + .8; k = 0
    while N and k < 6:
        n = str(r.choice(N)); y = (0. - frente(n)) % 360; B = box(n); w, d = (B[3] - B[0], B[5] - B[2]) if round(y / 90) % 2 == 0 else (B[5] - B[2], B[3] - B[0])
        if x + w > c - .6: break
        if abs(x + w / 2 - ra) < w / 2 + 4.6: x += .9; continue          # a la rampa se entra derecho desde la avenida
        O.pon(n, x + w / 2, z0 + d / 2, y, centro=True, modo="casa", tag="casa"); q = O.nombre(str(r.choice(["nasa", "red de pesca", "cajas de madera", "bidón suelto"]))); q and O.pon(q, x + w / 2 + r.choice([-1., 1.]) * w * .36, z0 + d + 1.1, r.uniform(0, 360), centro=True, tag="menudo"); x += w + r.uniform(.8, 2.2); k += 1
    F["casetas"] = k
    for u in (-7.4, -10.2, 7.4, 10.2):
        if a + 1.6 < ra + u < c - 1.6 and mio("BoatTrailer_01") and r.random() < .75: i = en_tierra(F, "BoatTrailer_01", ra + u, Df - 11.8, r.normal(0, 4), tag="acopio"); i is not None and mio(BARCAS[0]) and r.random() < .6 and en_tierra(F, str(r.choice(BARCAS)), ra + u, Df - 11.8, 0., cubre=True, modo="recto", dy=1.72, tag="encima")


# ---------------------------------------------------------------- sitio en el mapa
def decide(W, r):
    """Qué puertos civiles tiene la costa: depende del mar que haya y del carácter de la comarca, y muchas veces no hay ninguno."""
    q = str(getattr(W.cfg, "puertos", "auto") or "auto"); agua = float((W.H < -1).mean()); km2 = float((W.H > 1).mean()) * (W.cfg.size / 1000) ** 2
    if q in ("no", "0") or agua < .01: return []
    if q == "escalonado": return [CLASES[0]]
    if q != "auto": return [c for c in CLASES if q in ("ambos", "si", "sí", "todos") or q in c]
    if agua < .06 or km2 < 4: return []
    e = W.cfg.entorno; pi = {"urbano": .6, "templado": .34, "costero": .36, "artico": .4, "mediterraneo": .3, "tropical": .3, "arido": .34}.get(e, .3); pd = {"mediterraneo": .66, "costero": .6, "urbano": .5, "templado": .46, "tropical": .4}.get(e, .3)
    return [c for c, p in zip(CLASES, (pi * min(km2 / 9., 1.), pd)) if r.random() < p]


def escalonado(W, r, costa, V, tope):
    """El mejor puerto en niveles que admite la costa, o nada: hace falta una ladera que ya suba como él, y si no la hay el puerto es llano."""
    mejor = None
    for l in (240., 220., 200., 180.)[int(r.integers(2)):]:
        F = next((F for F in (escalones.proyecta(r, l) for _ in range(6)) if limpia(F)), None)
        if F is None: continue
        for e, a, g in puerto.busca(W, F, r, costa, V)[:1]:
            if mejor is None or e < mejor[0]: mejor = (e, F, a, g, e)
        if mejor and mejor[0] < tope * .7: break
    return mejor if mejor and mejor[0] < tope else None


def limpia(F): return F is not None and not F["obra"].rendijas() and not F["obra"].huecos and len(F["solares"]) >= 2


def trazar(W):
    r = rng(W.cfg, "puertos civiles"); W.reservas = getattr(W, "reservas", []); C = decide(W, r); W.log["puertos"] = []
    if not C: return
    costa = puerto._costa(W); pedido = str(getattr(W.cfg, "puertos", "auto")) not in ("auto", "")
    with ind.paquetes(W):
        for cl in C:
            mejor = None; V = [f["todo"] for f in W.reservas]; cerca = {"cerca": 60., "peso": 260.} if cl == "puerto deportivo" else {}
            if cl == CLASES[0] and (str(W.cfg.puertos) == "escalonado" or r.random() < .6): mejor = escalonado(W, r, costa, V, 22. if str(W.cfg.puertos) == "escalonado" else LADERA)
            for i, l in enumerate(() if mejor else LARGOS[cl][int(r.choice(3, p=[.45, .3, .25])):]):          # no todos los puertos son del mayor tamaño que cabe
                F = next((F for F in ((industrial if cl == CLASES[0] else deportivo)(r, l) for _ in range(5)) if limpia(F)), None)
                if F is None: continue
                for e, a, g in puerto.busca(W, F, r, costa, V, **cerca)[:1]:
                    if mejor is None or e + .5 * i < mejor[0]: mejor = (e + .5 * i, F, a, g, e)
                if mejor and mejor[4] < 3.4: break
            if mejor is None or mejor[4] > (22. if pedido else 11.): W.log["puertos"].append((cl, "la costa no lo admite")); continue
            _, F, a, g, e = mejor; R = rot(a); F["obra"].llano = True; mv = puerto.nivela(W, F, a, g); puerto._baja(F, R, g); W._mar = None; aerodromo.registra(W, F, a, g, mv, 40., cl); F["anexos"] = [F["g"] + F["mar"] @ R.T]
            W.log["puertos"].append({"clase": cl, "muelle": F["largo"], "empresas": [S.tema for S in F["solares"]], "barcos": F.get("barcos", 0) + F.get("barcas", 0), "desmonte": F["desmonte"], "máx": round(mv[1], 1), **({"grúas": F["grúas"], "lotes": F["lotes"], "partido": F["partido"]} if cl == CLASES[0] else {"pantalanes": len(F["pantalanes"]), "salas": F["salas"]})})
