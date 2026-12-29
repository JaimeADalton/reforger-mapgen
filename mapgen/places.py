"""Lugares con uso propio: granjas, cantera, aserradero, cementerio, parque, campo de juego… Cada uno con sus composiciones."""
import cv2
import numpy as np

from . import castillo, costa, decor as D, espacios, ladera, patio, terrazas
import re

from .core import bil, has, near, suerte, tangents, trad
from .lots import inside
from .network import rural
from .site import bear
from .solid import EDIFICIO, LOSA, ROCA, box, foot, quad, rot

TEMPLO = re.compile("Church|A_Mosque|CongoCathedral|Mission")


def court(S, q, a, items, nuc=-1, jit=1., p0=None):
    """Edificios alrededor de un patio común orientado según el rumbo a. Si uno no cabe se prueba más lejos o más cerca."""
    R = rot(a); out = []
    for name, x, z, yaw, t in items:
        name = trad(name, int(S.r.integers(97)))
        if name is None or not has(name): continue
        for f in (1., 1.15, 1.35, .85, 1.6):
            p = R @ (np.array([x, z]) * f) + q + S.r.uniform(-1, 1, 2) * jit; b = box(name); p = p - rot(a + yaw) @ np.array([(b[0] + b[3]) / 2, (b[2] + b[5]) / 2]); y = a + yaw + S.r.normal(0, 1.2)
            if p0 is not None and ((quad(foot(name, *p, y)) - p0) @ R[:, 1]).min() < 4.6: continue          # nunca por delante de la entrada
            if S.free(name, *p, y, m=1.5, slope=17) and whole(S, [b["f"] for b in out] + [foot(name, *p, y)]): out.append(S.put(name, *p, y, t, nuc)); break
    if out: S.mark(hull([b["f"] for b in out]))               # el patio queda reservado: nadie construye dentro
    return out


def hull(F): return cv2.convexHull(np.vstack([quad(f) for f in F]).astype(np.float32))[:, 0]


def whole(S, F):
    """¿El patio que forman estas huellas queda entero, sin vías ni agua que lo atraviesen?"""
    H = hull(F); lo, hi = H.min(0), H.max(0); g = np.stack(np.meshgrid(np.arange(lo[0], hi[0], 2.), np.arange(lo[1], hi[1], 2.)), -1).reshape(-1, 2); g = g[inside(H, g) > 0]; return not len(g) or bil(S.edge, g).min() > 1.6 and near(S.W.river_d, g).min() > 12


def compound(S, d, B, oficio, m, entrada=None, area=None, **kw):
    """Un solo solar para varios edificios. m = márgenes (lados, frente, fondo)."""
    e2 = d / np.linalg.norm(d); e1 = np.array([e2[1], -e2[0]]); F = [b["f"] for b in B] + ([area] if area is not None else []); q = np.vstack([quad(f) for f in F]); x, z = q @ e1, q @ e2; c = e1 * (x.min() + x.max()) / 2 + e2 * (z.min() + z.max()) / 2; hw, hd = np.ptp(x) / 2, np.ptp(z) / 2
    u = {"builds": B, "boxes": F, "c": c, "e1": e1, "e2": e2, "hw": hw, "hd": hd, "yaw": bear(e2), "nuc": -1, "via": -1, "oficio": oficio, "rect": (hw + m[0], hw + m[0], max(hd + 3, float((c - entrada) @ e2) - 3.3) if entrada is not None else hd + m[1], hd + m[2]), "entrada": entrada, "frente": None, "lado": None, "fondo": None, **kw}; S.units.append(u); return u


def viajeros(S, c, a):
    """Edificio de viajeros, su sitio y su giro. Para todas las demás casas la vía cuenta como un cauce y las aparta; esta es la única que debe arrimarse, y lo hace al hueco más próximo al andén; donde la estación grande no cabe, un apeadero."""
    R = rot(a)
    for n, g in (("Railwaystation", 180), ("MunicipalOffice_E_01", 0), ("TicketBooth", 180), ("BusShed_01", 180)):
        if not has(n): continue
        b = box(n); m = rot(a + g) @ np.array([(b[0] + b[3]) / 2, (b[2] + b[5]) / 2])
        for z in (0., -2., -3.5, -5., -7., -10.):
            for x in (0., -8., 8., -16., 16., -26., 26.):
                p = c + R @ np.array([x, z])
                if S.free(n, *(p - m), a + g, m=1.9, slope=17) and whole(S, [foot(n, *(p - m), a + g)]): S.W.log["estación_viajeros"] = [n, x, z]; return n, p, g
    S.W.log["estación_viajeros"] = ["sin sitio"]; return None, c, 0


def pois(S):
    from . import militar
    W = S.W
    for P in W.pois:
        r = S.dado("sitio", P["p"])
        if P["kind"] in militar.PROPIOS: militar.levanta(S, P); P["u"] = None; continue
        if castillo.toca(S, P["kind"]) and castillo.levanta(S, P): P["u"] = None; P["castillo"] = True; continue
        d = P["dir"] / np.linalg.norm(P["dir"]); p0 = P["p"]; q = p0 + d * 17; a = bear(d); k = P["kind"]; f = str(r.choice(["palos", "madera", "piedra"])); u = None
        if k == "granja":
            from .campo import farmyard
            P["planta"], I = farmyard(r); B = court(S, q + d * 9, a, I, p0=p0)
            if B: u = compound(S, d, B, "granja", (r.uniform(9, 15), 14, r.uniform(9, 16)), p0, frente=f, lado=f, fondo=str(r.choice([f, "palos"])), paso=5.)
        elif k == "terminal": u = costa.terminal(S, P)
        elif k == "estación":
            c = p0 + d * max(9.5, float((W.via["est"]["a"] - p0) @ d) - 16.4); agua_ = W.river_d; W.river_d = np.minimum(W.agua_d, W.rail_d + 8.5); n_, c, g_ = viajeros(S, c, a); B = court(S, c, a, [(n_, 0, 0, g_, "servicios"), ("Shed_03", 25, -2, 180, "anexo"), ("Garage_02_Industrial", -31, 0, 180, "anexo")], jit=.1) if n_ else []; W.river_d = agua_; u = compound(S, d, B, "", (5, 7, 2), p0, frente=None, lado="forja", fondo=None, abierto=True) if B else None
            if u: u["oficio"] = "oficina"
        elif k == "polígono":                                  # nave frente a nave a los dos lados de una calle de servicio
            from . import towns
            N_ = [n for n in towns.NAVES if has(n)]; o = list(r.permutation(N_))[: int(r.integers(4, 8))]; z_ = [14., 14.]; I = []
            for i, n in enumerate(o):
                s_ = i % 2; b_ = box(str(n)); w_ = b_[3] - b_[0]; h_ = b_[5] - b_[2]; z_[s_] += w_ / 2 + 5; I.append((str(n), (1 if s_ else -1) * (h_ / 2 + r.uniform(8.5, 12)), z_[s_], -90 if s_ else 90, "industrial")); z_[s_] += w_ / 2 + r.uniform(3, 9)
            B = court(S, q, a, I, p0=p0); u = compound(S, d, B, "industria", (r.uniform(6, 12), 8, r.uniform(8, 16)), p0, frente="industrial", lado=str(r.choice(["hormigón", "industrial"])), fondo="hormigón", paso=8.3) if B else None
        elif k == "faro":
            B = court(S, q + d * 4, a, [(str(r.choice([n for n in ("Lighthouse_01_small", "Lighthouse_02_medium", "LighthouseSmall_01") if has(n)])), 0, 6, 180, "servicios"), (str(r.choice([n for n in ("Cottage_E_01", "House_Village_E_1I07", "House_Wooden_E_1I01") if has(n)])), -15, 0, 90, "vivienda"), ("Shed_01", 11, 2, 270, "anexo")], p0=p0); u = compound(S, d, B, "", (7, 7, 7), p0, frente="piedra", lado="piedra", fondo="piedra", paso=4.4) if B else None
            if u: u["oficio"] = "pescador"
        elif k == "cantera":
            S.quarry(p0, d)
            B = court(S, q + d * 6, a, [("Workshop_02_grey", -21, 2, 0, "industrial"), ("PortableCabin_E_01_beige", -11, -13, 90, "anexo")], p0=p0); u = compound(S, d, B, "cantera", (24, 14, 34) if B else (30, 26, 30), p0, area=None if B else np.array([*S.pit[0], 1., 0., 6., 6.]), abierto=True)
        elif k == "aserradero":
            B = court(S, q + d * 12, a, [("Sawmill_E_01", 0, 14, 0, "industrial"), ("Shed_03", -23, -7, 90, "anexo")], p0=p0); u = compound(S, d, B, "aserradero", (15, 16, 9), p0, abierto=True) if B else None
        elif k == "cabaña":
            B = court(S, q - d * 3, a, [(str(r.choice([n for n in ("Cottage_E_01", "House_Wooden_E_1I01", "House_Wooden_E_1I01_panels", "House_Wooden_USSR_1I01_panels", "House_Mountain_E_1I01_short", "House_Wooden_E_1I02") if has(n)])), 0, 6, 180, "vivienda"), ("Shed_01", 11, 3, 90, "anexo")], p0=p0); u = compound(S, d, B, "", (8, 7, 9), p0, frente=None, lado="palos", fondo="palos", abierto=bool(r.random() < .45)) if B else None
            if u: u["oficio"] = str(r.choice(["leñador", "leñador", "apicultor", "hortelano", "descuidada"]))
        elif k == "ermita":
            B = court(S, q - d * 4, a, [(str(r.choice([n for n in ("Chapel_01_white", "Chapel_01_yellow", "Chapel_01_pink") if has(n)] if cristiana() else ["Chapel_01_white"])), 0, 0, 180, "servicios")], p0=p0); u = compound(S, d, B, "ermita", (8, 9, 8), p0, frente=None, lado="piedra", fondo="piedra", abierto=bool(r.random() < .4)) if B else None
        elif k == "ruina":
            B = []; clase = str(r.choice(["templo", "aldea", "sola"], p=[.24, .33, .43])); clase = "aldea" if clase == "templo" and (not cristiana() or any(q_[0].startswith("Church_Ruin") for q_ in W.items.get("Ruinas", ()))) else clase; casas = [n for n in ("House_Ruin_1I01_V1", "House_Ruin_1I01_V2", "House_Ruin_1I01_V3", "House_Ruin_2I01_V1", "House_Ruin_2I01_V2", "House_Ruin_2I01_V5", "House_Wooden_Ruin_1I01", "House_Wooden_Ruin_1I02", "Barn_Ruin_01_V1", "Barn_Ruin_01_V2", "Chapel_Ruin_01") if has(n)]; lado = np.array([-d[1], d[0]])
            def cae(n, p, y, cuesta=18.):                      # la ruina, sobre su terreno rebajado lo justo
                if not S.free(n, *p, y, m=1.5, slope=cuesta): return False
                S.level(quad(foot(n, *p, y), 1.)); W.add("Ruinas", n, *p, y); f_ = foot(n, *p, y); S.sol.add(f_, EDIFICIO); S.mark(quad(f_, 1)); B.append({"pf": n, "f": f_, "type": "ruina", "nuc": -1}); return True
            if clase == "templo": any(cae(n, p0 + d * k_, a + g_, 11.) for n in r.permutation([n for n in ("Church_Ruin_01", "Church_Ruin_02") if has(n)]) for k_ in (31., 36.) for g_ in (0., 90., 180.))
            if clase == "aldea":                               # tres o cuatro casas que se fueron quedando vacías alrededor del mismo camino
                for i, n in enumerate(r.choice(casas, 4, False)): cae(str(n), p0 + d * r.uniform(14, 24) * (1 if i % 2 == 0 else 1.9) + lado * (i - 1.5) * r.uniform(12, 17), a + r.choice([0, 90, 180, 270]) + r.normal(0, 7))
            if not B: next((n for n in r.permutation(casas) if cae(str(n), q, a + r.choice([0, 90, 180]) + r.normal(0, 6))), None)
            if B: u = compound(S, d, B, "ruina", (6, 6, 6), p0, abierto=True)
        elif k == "repetidor":
            B = court(S, q + d * 2, a, [("TransmitterTower_01", 0, 3, 0, "servicios"), ("TransformerSubstation_01_white", 10, -5, 0, "anexo")], jit=.2, p0=p0); u = compound(S, d, B, "repetidor", (6, 6, 6), p0, frente="industrial", lado="industrial", fondo="industrial", paso=5.) if B else None
        P["u"] = u
        if u: u["propia"] = P["road"]


def cristiana():
    """¿Hay iglesias en esta tierra? Donde se reza en mezquita no se levantan ermitas de colores."""
    from . import towns
    return not re.search("Mosque|Temple|Congo", str(towns.SERVICIOS)) and "Church" in str(towns.SERVICIOS)


def plot(S, c, reach, w, h, tries=260, slope=7., close=False, borde=0.):
    """Busca un rectángulo libre y llano de w×h junto a una vía, alineado con ella. borde: lo que ocupa mucho se va a las afueras, a esa distancia o más del centro."""
    W, r = S.W, S.r; C = [(L, i) for L in W.roads if L.kind in ("asfalto", "calle", "tierra") and (borde or not rural(L)) for i in np.nonzero(np.linalg.norm(L.p - c, axis=1) < reach * (1.25 if borde else 1.))[0] if 2 < i < len(L.p) - 3 and (not borde or np.linalg.norm(L.p[i] - c) > borde)]
    if not C: return None
    Z_ = np.array([L.p[i] for L, i in C]); u = suerte(Z_, r); lado = suerte(Z_, r) < .5
    for j in np.argsort(u if not close else np.linalg.norm(Z_ - c, axis=1) * (1. + .3 * u))[:tries]:
        L, i = C[j]; t = tangents(L.p)[i]; n = np.array([-t[1], t[0]]) * (1 if lado[j] else -1); q = L.p[i] + n * (S.half(L) + 4.5 + h / 2); f = np.array([*q, t[0], t[1], w / 2, h / 2]); X, Z = np.meshgrid(np.linspace(-1, 1, int(w / 2) + 2) * (w / 2 + 1), np.linspace(-1, 1, int(h / 2) + 2) * (h / 2 + 1)); p = q + X.ravel()[:, None] * t + Z.ravel()[:, None] * np.array([-t[1], t[0]])
        if (p < 10).any() or (p > W.cfg.size - 10).any() or near(S.occ, p).any() or bil(S.edge, p).min() < 2.6 or near(W.H, p).min() < W.alto(2) or near(W.river_d, p).min() < 16 or near(S.slope, p).mean() > slope: continue
        return f, n, L
    return None


def square(S, k, N):
    """La plaza se reserva antes que las casas, pegada al cruce mayor: la iglesia, la tienda y los vecinos se colocan luego a su alrededor."""
    r = S.r; big = N["size"] >= 34
    if N["size"] < 13 or not big and r.random() > .85: return
    w, h = (r.uniform(27, 33), r.uniform(23, 28)) if big else (r.uniform(18, 23), r.uniform(16, 20))
    for f in (1., .88, .76, .64):
        g = plot(S, N["hub"], N["r"] * .75, w * f, h * f, slope=7., close=True)
        if g: f_, n, R = g; S.mark(quad(f_, 1)); S.level(quad(f_)); u = compound(S, n, [], "plaza", (.8, 8, .8), area=f_, abierto=True, centro=True); u["nuc"] = k; N["plaza_en"] = u["c"]; return
    S.fail["sin sitio: plaza"] = S.fail.get("sin sitio: plaza", 0) + 1


def civic(S):
    """Equipamientos de pueblo: cementerio, parque infantil, campo de juego y plaza con monumento."""
    W = S.W
    for k_, N in enumerate(W.nuclei):
        r = S.dado("equipamientos", N["p"]); ch = [b for b in W.buildings if b["nuc"] == k_ and TEMPLO.match(b["pf"])]; L = []
        if N["size"] >= 20: L.append(("cementerio", ch[0]["f"][:2] if ch else N["hub"], 210, 24 + N["size"] / 8, 27, "tapia blanca"))
        if N["size"] >= 24 and not any(o == "parque" for o, *_ in N.get("espacios", ())): L.append(("parque", N["hub"], N["r"], 21, 17, "estacas"))
        if N["size"] >= 34: L.append(("campo", N["p"], N["r"] * 1.7, 54, 34, None))
        for k, c, reach, w, h, st in L:
            for f_ in (1., .8, .64) if k != "campo" else (1., .85):          # si no cabe entero, uno más recogido
                if g := plot(S, c, reach, w * f_, h * f_, slope=7. if k != "campo" else 6.): break
            if not g: S.fail["sin sitio: " + k] = S.fail.get("sin sitio: " + k, 0) + 1; continue
            f, n, R = g; S.mark(quad(f, 1)); S.level(quad(f)); u = compound(S, n, [], k, (.8, 8, .8), area=f, frente=st, lado=st, fondo=st, abierto=st is None, paso=2.2, centro=True); u["nuc"] = k_


GRANJA = [("banco sencillo", "F", .8), ("macetas", "FS", .6), ("leñera", "SB", .8), ("cubos", "S", .4), ("butano", "BS", .25), ("heno en caballetes", "LA", .4), ("patatal", "C", .4), ("coles", "LC", .35), ("rueda de repuestos", "A", .3), ("conejar grande", "L", .3), ("retrete", "L", .4), ("bici", "S", .3), ("perrera", "SA", .8), ("balas", "AL", .95), ("rollos", "AL", .7), ("estercolero", "LA", .9), ("maquinaria", "LA", .95), ("maquinaria", "AL", .7), ("rollos", "CD", .6), ("remolque", "CD", .8), ("bidones", "AS", .7), ("montón de arena", "L", .4), ("abrevadero", "LA", .9), ("gasoil", "A", .8), ("sacos y pienso", "A", .85), ("sacos y pienso", "A", .4), ("heno al resguardo", "A", .8), ("lecheras", "A", .8), ("aperos", "A", .85), ("ruedas", "A", .6), ("palés", "A", .7), ("piezas", "A", .4), ("gallinero", "LA", .6), ("conejeras", "LA", .5), ("trastero", "L", .6), ("tablones", "A", .4), ("compost", "L", .4), ("carro de heno", "CD", .8), ("cercado de carga", "C", .7), ("almiar", "C", .7), ("pozo", "DC", .6), ("mesa vieja", "D", .5), ("tendedero", "D", .5), ("todoterreno desguazado", "C", .3), ("agua de lluvia", "SA", .7)]
INDUSTRIA = [("muelle de carga", "FS", .95), ("muelle de carga", "S", .5), ("contenedores", "LBS", .9), ("acopio de tubos", "LS", .7), ("chapas", "LB", .7), ("paneles", "LS", .7), ("bobinas", "LS", .7), ("residuos", "LS", .9), ("bidones industriales", "SBL", .85), ("depósito", "LB", .55), ("camión parado", "CD", .6), ("palés", "SBL", .8), ("ruedas", "SA", .6), ("banco de taller", "SA", .4), ("contenedor", "LS", .6), ("barras", "FA", .7), ("cuadro", "SB", .8), ("cajas", "SA", .5), ("pila de ladrillos", "L", .3), ("montón de arena", "C", .4), ("trastero", "L", .4)]
LISTA = {"oficina": [("bancos de calle", "F", .9), ("barras", "FS", .8), ("contenedor", "BLS", .8), ("cubos", "SB", .6), ("cuadro", "S", .8), ("cajas", "B", .4), ("palés", "BL", .3), ("bancos simples", "FL", .5)],
         "cantera": [("contenedores", "SB", .9), ("residuos", "SB", .7), ("bidones industriales", "S", .9), ("muelle de carga", "FS", .7), ("ruedas", "S", .8), ("piezas", "SB", .6), ("banco de taller", "SF", .7), ("camión parado", "CD", .9), ("camión parado", "C", .5), ("paneles", "S", .5), ("barras", "A", .8), ("cubos", "A", .8), ("tertulia vieja", "A", .4)],
         "aserradero": [("serrar troncos", "A", .9), ("serrar troncos", "D", .7), ("tablones", "SFB", .9), ("tablones", "S", .7), ("carpintero", "A", .9), ("leñera", "A", .8), ("apeo", "D", 1.), ("apeo", "DC", .9), ("apeo", "CD", .6), ("tocón y madera", "DC", .9), ("palés", "SB", .8), ("bidones", "A", .8), ("cubos", "A", .7), ("aperos", "A", .5), ("mesa vieja", "D", .4), ("camión parado", "D", .4)],
         "ermita": [("bancos simples", "F", .8), ("macetas", "FS", .7), ("banco sencillo", "S", .5)],
         "ruina": [("pila de ladrillos", "SB", .9), ("pila de ladrillos", "FS", .5), ("cacharros", "B", .4), ("fuego", "DC", .5), ("colchón y tablas", "S", .3), ("bidones", "S", .3)],
         "repetidor": [("cuadro", "AS", .9), ("bobinas", "AL", .7), ("bidones", "A", .7), ("cajas", "A", .5), ("palés", "L", .5)],
         "bloque": [("bancos de calle", "F", .9), ("bancos simples", "FS", .7), ("contenedor", "SBL", .95), ("cubos", "S", .5), ("alfombras", "CL", .9), ("tender la ropa", "C", .9), ("tender la ropa", "C", .6), ("tendedero", "C", .6), ("columpio", "C", .8), ("fuego", "C", .2), ("coche averiado", "C", .4), ("mesa de merienda", "C", .6), ("cuadro", "S", .8), ("bancos simples", "C", 0)]}
TIENDA = {"Pub": [("barriles de cerveza", "SB", .9), ("terraza", "F", .95), ("bici", "FS", .5), ("barras", "FS", .5), ("cubos", "SB", .9), ("cajas", "BS", .9), ("contenedor", "BS", .8), ("butano", "B", .6), ("leche y pan", "BS", .5)], "Shop": [("escaparate", "F", .95), ("bancos simples", "FS", .7), ("cajas", "BS", .9), ("palés", "BS", .8), ("contenedor", "BS", .9), ("muelle de carga", "B", .4), ("quiosco de prensa", "FS", .5)], "Church": [("bancos de calle", "FS", .9), ("bancos simples", "S", .8), ("macetas", "F", .7), ("bancos simples", "S", .5), ("cubos", "B", .5)],
          "Munic": [("bancos de calle", "F", .95), ("servicios públicos", "S", .5), ("bancos simples", "S", .7), ("contenedor", "B", .7), ("cuadro", "S", .9)], "Fire": [("bidones", "SB", .9), ("ruedas", "SB", .8), ("banco de taller", "SB", .7), ("barras", "S", .8), ("contenedor", "B", .7), ("cajas", "B", .5)], "Chapel": [("bancos simples", "FS", .8), ("macetas", "F", .8)]}


def dress(S, u):
    W, r = S.W, S.r; P = u["P"]; k = S.tema = u["oficio"]; ar = D.area(P); a = u["yaw"]; R = rot(a); T = lambda x, z: u["c"] + R @ np.array([x, z])
    if u.get("traza"): return espacios.viste(S, u, T, a)
    if k in ("cementerio", "parque", "campo", "plaza"): return globals()[k](S, u, T, a)
    if k == "conjunto": return terrazas.viste(S, u)
    by = {"F": [], "S": [], "B": [], "A": []} if not u["builds"] else D.prep(S, u, doors=k not in ("cantera", "aserradero", "ruina"))
    if k == "granja":
        patio.reparte(S, u); D.run(S, u, by, GRANJA); D.orchard(S, u, int(r.poisson(4))); D.top_up(S, u, by, GRANJA, 150 * W.cfg.detail); D.shade(S, u, 2); D.weeds(S, u, .95)
    elif k == "industria": D.run(S, u, by, INDUSTRIA); D.top_up(S, u, by, [x for x in INDUSTRIA if x[0] not in ("depósito", "contenedores")], min(ar / 28, 85) * W.cfg.detail); D.weeds(S, u, .8)
    elif k == "servicio":
        q_ = u["builds"][0]["pf"]; L = next((v for n, v in TIENDA.items() if q_.startswith(n)), TIENDA["Church" if TEMPLO.match(q_) else "Shop" if re.search("Shop|pumpa|Fuel", q_) else "Munic"]); D.run(S, u, by, L); D.shade(S, u, 2 if TEMPLO.match(q_) else int(r.random() < .5)); D.weeds(S, u, .3)
        if "Church" in u["builds"][0]["pf"]: [S.spot("Detalle", "CalvarySmall_01", *D.walls(u["builds"][0], -u["e2"])[i][0] + D.walls(u["builds"][0], -u["e2"])[i][3] * 3.2, a + 180, P=P) for i in (0,)]
    elif k == "cantera":
        for n, m, layer in ((["GravelPile_01_medium", "GravelPile_01_large", "SandPile_01"], 7, "Detalle"), (["GraniteStone_01", "GraniteStone_03", "Granite_Boulder_02"], 30, "Rocas")):
            for _ in range(m * 5):
                if m <= 0: break
                q = T(r.uniform(-1, 1) * (u["hw"] + 20), r.uniform(-.2, 1) * (u["hd"] + 30)); m -= S.spot(layer, str(r.choice(n)), *q, r.uniform(0, 360), r.uniform(.6, 1.05) if layer == "Rocas" else r.uniform(.6, 1.), P=P, slope=40) is not None
        quarry_face(S, S.pit); S.spot("Detalle", "ConveyorPortable_E_01", *T(-u["hw"] - 5, 8), a + r.uniform(-30, 30), P=P, tilt=False)
        D.run(S, u, by, LISTA[k]); S.spot("Detalle", "CrawlerCraneWreck_01_yellow", *T(u["hw"] + 4, 9), a + r.uniform(0, 360), P=P); D.weeds(S, u, .6)
    else:
        D.run(S, u, by, LISTA[k]); D.weeds(S, u, {"ruina": 1.5, "repetidor": .8}.get(k, .5)); D.shade(S, u, {"ermita": 3, "bloque": 4, "oficina": 1}.get(k, 0))
        if k == "ermita": S.spot("Detalle", "CalvarySmall_02", *T(u["hw"] + 3, -u["hd"] - 2), a + 180, P=P)
        if k == "repetidor": S.spot("Detalle", "GeneratorPortable_US_01", *T(6, 4), a, P=P)
        if k == "bloque": D.top_up(S, u, by, LISTA[k], 34)


def quarry_face(S, pit):
    """Frente de cantera: roca viva al pie y en la berma, mirando al tajo."""
    c, R, floor = pit; r, W = S.r, S.W
    for a in np.arange(0, 360, 9.):
        v = rot(a)[:, 1]; top = bil(W.H, c + v * (R + 11))[0] - floor
        if top < 4: continue
        for rad, sc, dy in ((R + 1.8, .5, -.6), (R + 8.6, .42, -.5)):
            if rad > R + 5 and top < 8.5: continue
            q = c + v * (rad + r.uniform(-.5, .8)) + r.normal(0, .5, 2); n = str(r.choice(["GraniteRock_01", "GraniteRock_02", "GraniteRock_03"])); y = bear(-v) + r.normal(0, 14); s = sc * r.uniform(.8, 1.25); ro = r.normal(0, 5); a_ = ladera.apoya(W, n, *q, y, s, ro)
            if a_ is None: continue
            f = ladera.pie(n, *q, y, s, a_[1], ro)
            if not len(S.sol.hits(f)) and bil(S.edge, q)[0] > 5: W.add("Rocas", n, *q, y, s, dy=a_[0], pitch=a_[1], roll=ro, tag="ladera"); S.sol.add(f, ROCA)
        for _ in range(3): S.spot("Rocas", str(r.choice(["GraniteStone_01", "GraniteStone_02", "Granite_Boulder_01"])), *(c + v * (R - r.uniform(1.5, 6)) + r.normal(0, 1.2, 2)), r.uniform(0, 360), r.uniform(.35, .9), slope=50)


def cementerio(S, u, T, a):
    r, W, P = S.r, S.W, u["P"]; g = max(u["pasos"], key=lambda t: t[1])[0] if u["pasos"] else T(0, -u["hd"]); S.path(g, T(0, u["hd"] - 4), 2.4); W.wear.append((g, T(0, u["hd"] - 4), 1.8)); S.spot("Detalle", str(r.choice(["CalvaryLarge_01_09", "CalvaryLarge_02"])), *T(0, u["hd"] - 2.2), a + 180, P=P, tilt=False, cam=False)
    for z in np.arange(-u["hd"] + 4.2, u["hd"] - 4, 4.3):
        for x in np.arange(-u["hw"] + 1.7, u["hw"] - 1, 1.95):
            if abs(x) > 2. and r.random() < .86: S.comp("tumba", T(x, z), a + r.normal(0, 1.4), P, free=True, layer="Cementerio", need=.3)
    for s in (-1, 1): S.comp("bancos simples", T(s * 1.7, u["hd"] - 5.5), a + s * 90, P, need=.3, layer="Cementerio"); [S.spot("Árboles", str(r.choice(["t_tilia_cordata_3s", "t_picea_abies_2s", "t_betula_pendula_2s"])), *T(s * (u["hw"] - .9), z), r.uniform(0, 360), r.uniform(.7, .95), P=P) for z in (-u["hd"] + 1.6, 0., u["hd"] - 1.4)]
    S.comp("aperos", T(-u["hw"] + 4, u["hd"] - .3), a + 180, P, layer="Cementerio"); D.weeds(S, u, .55)


def parque(S, u, T, a):
    r, P = S.r, u["P"]; S.path(max(u["pasos"], key=lambda t: t[1])[0], u["c"], 1.8) if u["pasos"] else None
    for n in ("PlaygroundSwing_01", "PlaygroundSlide_01", "PlaygroundSphere_01", "PlaygroundClimber_01", "PlaygroundClimber_02", "PlaygroundSwing_01"):
        for _ in range(40):
            if S.spot("Parque", n, *T(r.uniform(-.75, .75) * u["hw"], r.uniform(-.7, .7) * u["hd"]), a + 90 * r.integers(4), P=P, m=.7, tilt=False) is not None: break
    for c, w in (("bancos de calle", 4), ("bancos simples", 5)):
        for _ in range(w): D.on_fence(S, c, u, 8, layer="Parque")
    D.on_ground(S, "mesa de merienda", u, "C", layer="Parque"); D.on_ground(S, "alfombras", u, "C", layer="Parque"); D.shade(S, u, 5); D.weeds(S, u, .3)


def campo(S, u, T, a):
    P = u["P"]; w = u["hw"]
    for s in (-1, 1): S.spot("Parque", "GoalPost_01", *T(s * (w - 2.2), 0), a - s * 90, P=P, tilt=False)
    S.path(T(-w + 5, 0), T(w - 5, 0), 2 * u["hd"] - 6)
    for x in (-13, -6.5, 0, 6.5, 13): S.spot("Parque", "BenchStadium_01" if abs(x) < 7 else "BenchWooden_02_Worn", *T(x, u["hd"] - 1.4), a + 180, P=P, tilt=False)
    for x in (-20, 20): S.comp("bancos simples", T(x, u["hd"] - .6), a + 180, P, layer="Parque")
    D.weeds(S, u, .5); D.shade(S, u, 3)


def plaza(S, u, T, a):
    """La plaza cuenta de qué vive el pueblo: el árbol del concejo, la fuente, el monumento, el mercado, la terraza o la estatua marinera.
    Cada motivo tiene su planta, su suelo y su manera de sentarse; la escala la da el tamaño del pueblo."""
    W, r, P = S.W, S.r, u["P"]; N = W.nuclei[u["nuc"]]; me = N["id"]; th = u.get("motivo") or me["plaza"][0]
    if th in espacios.TRAZAS: return espacios.monta(S, u, T, a, th)
    w, h = u["hw"], u["hd"]; big = w > 12; g = int(r.choice([-1, 1])); tr = me["árbol"][0]
    put = lambda n, x, z, y=0., sc=1., layer="Parque": S.spot(layer, n, *T(x * g, z), a + y * g, sc, P=P, tilt=False)
    comp = lambda n, x, z, y=0.: S.comp(n, T(x * g, z), a + y * g, P, free=True, layer="Parque", need=.4)
    arb = lambda x, z, n=tr, lo=.7, hi=1.: S.spot("Árboles", n, *T(x * g, z), r.uniform(0, 360), float(r.uniform(lo, hi)), P=P, road=.6)
    lamp = lambda x, z, y=180.: put(me.get("luminaria", me["farola"]) if big else me["farola"], x, z, y, layer="Infraestructura")
    pave = lambda q, m: W.paved.append((np.array([T(x * g, z) for x, z in q]), m)); caja = lambda x0, x1, z0, z1: [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]; blob = lambda x, z, ra, rb: [(x + ra * np.cos(t) * r.uniform(.86, 1.1), z + rb * np.sin(t) * r.uniform(.86, 1.1)) for t in np.linspace(0, 2 * np.pi, 15)[:-1]]
    pots = [n for n in ("FlowerpotStreet_01_octa_begonia_red", "FlowerpotStreet_01_octa_begonia_white", "FlowerpotStreet_01_octa_begonia_pink", "FlowerpotStreet_01_octa_Tagetes_orange", "FlowerpotStreet_01_octa_Tagetes_yellow") if has(n)]; pot = str(r.choice(pots))
    if th == "árbol":                                          # el árbol viejo, algo descentrado; tierra pisada debajo y sillas donde da la sombra
        x0, z0 = w * r.uniform(.08, .22), h * r.uniform(.0, .2); arb(x0, z0, str(r.choice([n for n in ("t_tilia_cordata_3s", "t_carpinus_betulus_3s", "t_quercus_robur_3s", "t_aesculus_hippocastanum_3s") if has(n)])), 1.05, 1.25); pave(blob(x0, z0, w * .62, h * .6), "Dirt_01"); pave([(x0 - 1.4, -h - 6), (x0 + 1.4, -h - 6), (x0 + 1.1, z0), (x0 - 1.1, z0)], "Pebbles_02")
        for y in r.permutation([20, 95, 165, 250, 310])[: 4 if big else 3]: q = rot(a + y * g)[:, 1] * 2.9; S.comp("banco sencillo" if r.random() < .5 else "bancos simples", T(x0 * g, z0) + q, a + y * g, P, free=True, layer="Parque")
        put(str(r.choice([n for n in ("Well_01", "Well_02_green", "Well_02_red") if has(n)])), -w * .55, h * .35); comp("mesa de merienda" if big else "mesa vieja", -w * .5, -h * .35, r.uniform(-25, 25)); comp("poste de avisos", w * .7, -h * .72, 180)
        for _ in range(3 + 3 * big): arb(r.uniform(-.9, .9) * w, h * r.uniform(.72, .95), tr, .45, .8)
    elif th == "fuente":                                       # planta redonda: el agua en medio, bancos en corro y cuatro entradas
        n = "Fountain_01"; f = foot(n, *T(0, 0), a); (not len(S.sol.hits(f, (1, 2, 3, 4, 5, 6)))) and (S.sol.add(f, 1), W.add("Parque", n, *T(0, 0), a, 1. if big else .8)); k = 5.4 if big else 4.6; pave([(min(w, h, 11.5) * np.cos(t), min(w, h, 11.5) * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 25)[:-1]], "Cobblestone_01_Wave"); pave(caja(-1.7, 1.7, -h - 6, -h * .6), "Cobblestone_01_Wave")
        for y in ((45, 135, 225, 315) if big else (60, 180, 300)): q = rot(a + y)[:, 1] * (k + 1.1); S.comp("bancos simples", T(0, 0) + q, a + y + 180, P, free=True, layer="Parque")
        for y in ((0, 90, 180, 270) if big else (0, 120, 240)): S.spot("Parque", pot, *(T(0, 0) + rot(a + y)[:, 1] * (k + .6)), a, P=P, tilt=False)
        for x in np.linspace(-.85, .85, 5 if big else 3): arb(x * w, h * .84, tr, .6, .85); [lamp(x * w * .7, -h * .62) for x in ((-1, 1) if big else (1,))]
        comp("quiosco de prensa", w * .72, -h * .5, 200) if big else None
    elif th == "monolito":                                     # eje solemne: paseo, bancos enfrentados, monumento al fondo y setos recortados
        n = "MemorialTown_01" if big and r.random() < .5 else str(r.choice(["StatueSoldier_02", "Monument_USSR_01"])); z0 = h * .42; put(n, 0, z0, 180); pave(caja(-1.8, 1.8, -h - 6, z0 + 1), "Concrete_01"); pave(caja(-5.6, 5.6, z0 - 4.6, z0 + 4.4), "Concrete_01")
        for i, z in enumerate(np.arange(-h * .72, z0 - 5.4, 4.2)): [comp("bancos simples", x * 3.1, z, -x * 90) if i % 2 else put(pot, x * 2.6, z) for x in (-1, 1)]
        for x in (-1, 1): put("FlagPole_01_empty", x * 5., z0 + 2.4); [arb(x * w * .86, z, tr, .62, .8) for z in np.linspace(-h * .75, h * .85, 4 if big else 3)]; [S.spot("Arbustos", "b_juniperus_communis_2w", *T(x * 4.3 * g, z), r.uniform(0, 360), r.uniform(.36, .44), P=P) for z in np.arange(z0 - 3.4, z0 + 4, 1.25)]
        [lamp(x * 3.6, -h * .8) for x in (-1, 1)]
    elif th == "mercado":                                      # puestos en dos filas que nunca quedan a cordel, cajas detrás y un árbol en la esquina
        pave(caja(-w * .92, w * .92, -h - 5, h * .62), "Cobblestone_01_Wave"); row = np.arange(-w * .68, w * .66, 4.7)
        for z, y in ((-h * .16, 180), (h * .42, 180)) if big else ((h * .25, 180),):
            for x in row:
                if r.random() < .16: continue
                x_, z_ = x + r.normal(0, .3), z + r.normal(0, .35); k = put("MarketStand_01_Umbrella" if r.random() < .6 else "MarketStand_01", x_, z_, y + r.normal(0, 5)); k is not None and (comp(str(r.choice(["cajas", "leche y pan", "setas y cestas", "sacos y pienso"])), x_ + r.uniform(-.6, .6), z_ + 2.1, y + r.normal(0, 14)))
        arb(w * .84, h * .82, tr, .8, 1.05); arb(-w * .86, h * .8, tr, .5, .8); comp("servicios públicos", -w * .5, -h * .82, 180); comp("contenedor", w * .84, h * .3, -90); lamp(0, h * .74); big and lamp(w * .8, -h * .7)
    elif th == "terraza":                                      # la plaza del bar: mesas a la sombra a un lado y un claro para la partida al otro
        from .ribera import terrace
        pave(caja(-w * .9, w * .2, -h - 5, h * .7), "Cobblestone_01_Wave"); pave(blob(w * .56, 0, w * .34, h * .62), "Pebbles_02"); [terrace(S, T(-w * .38 * g, z), a, r, 4 if big else 3) for z in ((-h * .2, h * .32) if big else (h * .1,))]
        [arb(x, z, tr, .75, 1.) for x, z in ((-w * .82, h * .8), (-w * .1, h * .84), (w * .5, h * .82), (w * .88, -h * .3))]; [comp("bancos simples", w * .86, z, -90) for z in ((-h * .55, h * .3) if big else (h * .2,))]; comp("tertulia vieja", w * .5, h * .1, r.uniform(-30, 30)); comp("quiosco de prensa", -w * .82, -h * .6, 90); lamp(w * .12, -h * .75); put(pot, -w * .9, -h * .82); put(pot, w * .1, h * .5)
    else:                                                      # estatua marinera, mirando a la calle, con sus bancos en abanico
        n = "StatueAnchor_01" if has("StatueAnchor_01") and r.random() < .55 else "StatueCharacter_01"; pave([(min(w, h, 9) * .9 * np.cos(t), min(w, h, 9) * .9 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 21)[:-1]], "Pebbles_02"); pave(caja(-1.4, 1.4, -h - 6, -h * .3), "Pebbles_02"); put(n, 0, .6, 180)
        for y in (-62, 0, 62): q = rot(a + y)[:, 1] * 5.6; S.comp("bancos de calle" if y == 0 and big else "bancos simples", T(0, .6) + q, a + y + 180, P, free=True, layer="Parque")
        for x in (-1, 1): put("FlagPole_01_empty", x * w * .62, -h * .3); put(pot, x * 2.7, -1.6); [arb(x * w * .84, z, tr, .55, .85) for z in (-h * .1, h * .5, h * .88)]
        comp("barca vieja", -w * .5, h * .74, r.uniform(60, 120)) if big else None; comp("poste de avisos", w * .7, -h * .8, 180); lamp(w * .34, -h * .8)
    for x in (-1, 1): comp("servicios públicos" if x > 0 and big and th not in ("mercado",) else "bancos simples", x * w * .62, h * .9, 180) if th not in ("fuente", "árbol") else None
    D.weeds(S, u, .12)


def finish(S):
    """Escenas pequeñas fuera de los pueblos: miradores, caza, apeos, acampadas, cruces de término, playa."""
    W, r = S.W, S.r; castillo.viste(S)
    for Q in W.pois:
        if Q.get("castillo"): continue
        d = Q["dir"] / np.linalg.norm(Q["dir"]); p = Q["p"]; a = bear(d)
        if Q["kind"] == "mirador":
            cr = has("SummitCross_01") and cristiana() and r.random() < .42 and S.spot("Detalle", "SummitCross_01", *(p + d * 11), a + 90, tilt=False); S.comp("mirador", p + d * 7, a, free=True); S.spot("Señales", "SignHeritage_01_HeritageSite", *(p + np.array([d[1], -d[0]]) * 2.6), a + 180, tilt=False, road=.7); S.comp("fuego", p + d * 8 - np.array([d[1], -d[0]]) * 9, a, free=True) if r.random() < .5 else None
            for _ in range(9): S.spot("Rocas", str(r.choice(["GraniteStone_01", "GraniteStone_03", "Granite_Boulder_01"])), *(p + d * 11 + r.normal(0, 7, 2)), r.uniform(0, 360), r.uniform(.5, 1.))
        elif Q["kind"] == "caza":
            for s in (1, -1):
                if S.spot("Detalle", "DeerStand_01", *(p + d * 5 + np.array([d[1], -d[0]]) * 5 * s), a, tilt=False) is not None: break
            S.comp("cebadero", p + d * 26, a + r.uniform(0, 360), free=True); S.comp("tocón y madera", p + d * 12 - np.array([d[1], -d[0]]) * 9, a, free=True) if r.random() < .5 else None
    L = {"pista forestal": [("apeo", 6.8, .0040), ("tocón y madera", 4.6, .0030), ("cebadero", 5., .0008)], "sendero": [("descanso", 2.6, .0014), ("acampada", 9., .0009), ("fuego", 6., .0009), ("tocón y madera", 4.4, .0012)], "tierra": [("descanso", 2.8, .0007), ("colchón y tablas", 2.6, .0007), ("rollos", 4., .0012), ("montón de arena", 5.6, .0006)], "asfalto": [("bancos simples", 1.6, .0004), ("montón de arena", 5.6, .0004)]}
    for R in W.roads:
        t = tangents(R.p)
        for name, off, dens in L.get(R.kind, []):
            for _ in range(r.poisson(dens * len(R.p) * 5 * W.cfg.detail)):
                i = int(r.integers(4, max(5, len(R.p) - 4))); i = min(i, len(R.p) - 1); g = r.choice([-1, 1]); right = np.array([t[i][1], -t[i][0]]) * g; q = R.p[i] + right * (S.half(R) + off)
                if near(S.occ, q)[0] or near(S.slope, q)[0] > 13: continue
                S.comp(name, q, bear(-right), free=True, layer="Monte", road=.5)
    J = [(R.p[e], tangents(R.p)[e]) for R in W.roads if R.kind in ("asfalto", "tierra") for e in (0, -1)]
    for p, t in J:                                             # cruces y crucifijos en los empalmes
        if r.random() < .16:
            q = p + np.array([t[1], -t[0]]) * 6.5 * r.choice([-1, 1]) + t * r.choice([-7, 7])
            cruz = str(r.choice(["CalvarySmall_01", "CalvarySmall_02", "Calvary_01"]))
            if not near(S.occ, q)[0] and not len(S.sol.hits(foot(cruz, *q, bear(p - q)), (LOSA,))) and S.spot("Detalle", cruz, *q, bear(p - q), tilt=False) is not None: S.spot("Detalle", "FlowerpotFlowers_01_begonia_red", *(q + (p - q) / np.linalg.norm(p - q) * .8), 0.); S.spot("Detalle", "BenchWooden_03", *(q + rot(bear(p - q)) @ np.array([1.7, .2])), bear(p - q))
    H = W.H; z, x = np.nonzero((H[::4, ::4] > .5) & (H[::4, ::4] < 1.7)); n = int(len(z) * 64 / 1e4 * 1.3 * W.cfg.detail)
    for j in r.choice(len(z), min(n, len(z)), False) if len(z) else []:          # playa: barcas viejas, nasas, algas
        q = np.array([x[j], z[j]]) * 8. + r.uniform(-3, 3, 2); u = r.random()
        if near(W.river_d, q)[0] < 25: continue
        if u < .12: S.comp("barca varada", q, r.uniform(0, 360), free=True, layer="Costa", road=1.)
        elif u < .3: S.spot("Costa", str(r.choice(["FishingBuoy_01", "LobsterTrapWooden_01", "FishingRope_01", "Crate_01_white", "Tire_Stack_USSR_02"])), *q, r.uniform(0, 360))
        else: S.spot("Costa", str(r.choice(["p_fucus_fesiculosus_01", "p_fucus_fesiculosus_02"])), *q, r.uniform(0, 360), r.uniform(.7, 1.3))
