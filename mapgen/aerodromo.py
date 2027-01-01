"""Aeródromos: de la pista de tierra de una avanzada a la base aérea con refugios.

Medido en los 20 aeródromos de 14 mapas de referencia (docs/INSTALACIONES.md):

· la pista es casi horizontal (menos del 1 % en 17 de 20), de 420 a 1 700 m, y su ancho es uno de tres: 20, 40 o 60 m;
· no hay dos con la misma planta: de ahí salen las doce composiciones de vuelo.py, que deciden pistas, rodajes, plataformas y refugios;
· luces blancas cada 20–30 m a un metro del borde, azules en el rodaje, verdes y rojas cruzando la cabecera;
· dentro hay carreteras de verdad: la de acceso sigue hasta la plataforma, una calle pasa por detrás de los hangares y une barracones,
  depósito y servicios, y un camino de ronda da la vuelta a la pista por dentro de la cerca.

Un aeródromo manda sobre el territorio: se elige antes que las carreteras, el terreno se nivela para él y la red lo rodea. Lo demás —la
puerta, las parcelas de servicio, los muebles— lo proyecta el mismo oficio que hace las bases (bases.py), sobre su franja de servicios.

Ejes propios: la puerta en el origen y +z hacia dentro; hacia dónde cae la pista lo decide cada proyecto."""
import cv2
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from . import bases, critica, vuelo
from .core import CELL, bil, resample, rng, smooth01, slope_deg, pega
from .obra import MURO, Lienzo, Obra, area_, bear, box, mio, piezas, rot
from .site import REAL
from .solid import CERCA, OBJETO, POSTE, foot, kind
from .vuelo import Marco, arco as _arco, uno

CLASES = ("pista", "aeródromo", "base")
# clase: largo de pista de más a menos deseado, según lo que dé el terreno
LARGOS = {"base": (1300., 1150., 1000., 900.), "aeródromo": (950., 820., 700., 600.), "pista": (560., 480., 420.)}
CERCAS = {"base": {"US": ("alambrada", "hormigón pintado"), "URSS": ("hormigón", "alambrada"), "FIA": ("alambrada",)}, "aeródromo": {"US": ("alambrada",), "URSS": ("alambrada", "hormigón"), "FIA": ("alambrada",)}, "pista": {"US": ("hesco",), "URSS": ("sacos",), "FIA": ("sacos",)}}
bases.PROGRAMA["base aérea"] = [("electricidad", (1, 1), 0.9), ("guardia", (1, 1), 1.), ("jefatura", (1, 1), .9), ("dormir", (2, 3), 1.), ("mando", (1, 1), .6), ("garaje", (1, 1), .9), ("vehículos", (1, 2), 1.), ("taller", (1, 2), 1.), ("suministros", (2, 3), 1.), ("combustible", (1, 1), 1.), ("cubeto", (1, 1), .6), ("cobertizo", (1, 2), .8), ("generador", (1, 2), 1.), ("cocina", (1, 1), 1.), ("letrinas", (1, 2), 1.), ("radio", (1, 1), 1.), ("agua", (1, 1), .8), ("sanidad", (1, 1), .8), ("descanso", (1, 2), .9), ("quema", (1, 1), .5)]
bases.PROGRAMA["aeródromo"] = [("electricidad", (1, 1), 0.5), ("guardia", (1, 1), 1.), ("jefatura", (1, 1), .7), ("dormir", (1, 1), .9), ("vehículos", (1, 1), 1.), ("taller", (1, 1), .9), ("suministros", (1, 2), 1.), ("combustible", (1, 1), 1.), ("cobertizo", (1, 1), .7), ("generador", (1, 1), 1.), ("letrinas", (1, 1), .9), ("radio", (1, 1), .8), ("agua", (1, 1), .6), ("cocina", (1, 1), .4), ("descanso", (1, 1), .8)]
bases.PROGRAMA["pista"] = [("guardia", (1, 1), 1.), ("dormir", (1, 2), 1.), ("mando", (1, 1), 1.), ("combustible", (1, 1), 1.), ("cubeto", (1, 1), .8), ("suministros", (1, 2), 1.), ("generador", (1, 1), .9), ("radio", (1, 1), .9), ("letrinas", (1, 1), .8), ("vehículos", (1, 1), .8), ("agua", (1, 1), .5), ("sanidad", (1, 1), .4), ("descanso", (1, 1), .5)]


# ---------------------------------------------------------------- el proyecto
def _fachada(r, clase, bando):
    """Lo que da la cara a la plataforma, de un lado y otro del eje: (función, modelo, ancho, fondo, vuelta)."""
    m = lambda n: (box(n)[3] - box(n)[0], box(n)[5] - box(n)[2]); H = [("Hangar_01", 0.)] + ([("Hangar", 180.)] if mio("Hangar") else []); h, g = H[int(r.random() < .4) if len(H) > 1 else 0]; T = [n for n in (("ControlTower_01", "ControlTowerMilitary_E_01_camo_v2") if bando != "URSS" else ("ControlTowerMilitary_E_01_camo_v2", "ControlTowerMilitary_E_01", "ControlTower_01")) if mio(n)]
    k = {"base": int(r.integers(2, 6)), "aeródromo": int(r.integers(1, 4)), "pista": 0}[clase]; A = [("hangar", h, *m(h), g)] * k; B = []
    if len(H) > 1 and k > 2 and r.random() < .35: h2, g2 = next(q for q in H if q[0] != h); A[-1] = ("hangar", h2, *m(h2), g2)
    if clase == "pista":
        t = next((n for n in r.permutation(["ControlTowerMilitary_E_02", "GuardTower_01"]) if mio(str(n))), None); t = str(t) if t is not None else None; return [("torre", t, *m(t), 180.)] if t else [], []
    t = str(r.choice(T)); B.append(("torre", t, *m(t), 0. if "Military" in t else 180.)); b = next((n for n in ("FireStation_E_01_white", "FireStation_E_01") if mio(n)), None)
    if b and r.random() < (.9 if clase == "base" else .5): B.append(("bomberos", b, *m(b), 0.))
    B = B[::-1] if r.random() < .5 else B
    if k >= 3 and r.random() < .4: A, B = A[:-1], B + A[-1:]          # a veces un hangar queda aparte, al otro lado de la torre
    elif k and r.random() < .3: A, B = B[:1] + A, B[1:]                # o la torre se arrima a los hangares
    return A, B


def _servicios(r, clase, comp, planta, A, B):
    """Dónde va cada edificio de la fachada, por dónde pasa la calle de detrás y qué recinto los encierra. Devuelve el marco de la fachada y sus medidas."""
    base = clase == "base"; s = 1. if r.random() < .5 else -1.; gap = r.uniform(6.5, 13.); X = {1: 8., -1: 8.}; it = []; H = [q for q in A + B if q[0] == "hangar"]
    if comp == "islas" and len(H) > 1: resto = [q for q in A + B if q[0] != "hangar"]; c = (len(H) + 1) // 2; A, B = resto + ["claro"] + H[:c], ["claro"] + H[c:]          # dos grupos de hangares separados y la torre en medio
    for lado, G in ((s, A), (-s, B)):
        for q in G:
            if q == "claro": X[lado] += r.uniform(14., 40.); continue
            z, n, a, d, g = q; x = X[lado] + a / 2 + gap * (.6 if X[lado] < 9 else 1.); it.append({"z": z, "n": n, "x": lado * x, "w": a, "d": d, "zv": -d / 2 - (1.5 if z == "hangar" else r.uniform(2., 7.)), "gv": g}); X[lado] = x + a / 2
    m = {"base": 46., "aeródromo": 34., "pista": 40.}[clase]; f = {"base": 84., "aeródromo": 60., "pista": 44.}[clase] if planta == "costado" else {"base": 122., "aeródromo": 76., "pista": 56.}[clase]; xl, xr = min(-(X[-1] + r.uniform(.7, 1.25) * m), -f * r.uniform(.86, 1.1)), max(X[1] + r.uniform(.7, 1.25) * m, f * r.uniform(.86, 1.1)); hondo = max([q["d"] + 1.5 for q in it if q["z"] != "torre"] + [15.]); dv = hondo + r.uniform(6., 9.); lado = 0
    if planta == "costado":                                    # la carretera entra en paralelo a los hangares y los servicios quedan enfrente
        lado = 1 if r.random() < .5 else -1; xr, xl = (max(xr, X[1] + 34.), xl) if lado > 0 else (xr, min(xl, -(X[-1] + 34.))); Wy = {"base": r.uniform(62, 86), "aeródromo": r.uniform(52, 68), "pista": r.uniform(34, 44)}[clase]; L = xr - xl; V = Marco((lado * dv, xr if lado > 0 else -xl), 90. * lado); P = np.array([[-Wy, 0], [dv, 0], [dv, L], [-Wy, L]] if lado > 0 else [[-dv, 0], [Wy, 0], [Wy, L], [-dv, L]], float); ab = 1 if lado > 0 else 3; prof = Wy
    else:
        D = {"base": r.uniform(92., 114.), "aeródromo": r.uniform(76., 98.), "pista": r.uniform(46., 58.)}[clase]; D = max(D, dv + (44. if base else 34. if clase != "pista" else 22.)); fi = float(r.choice([-1, 1]) * r.uniform(6., 13.)) if planta == "sesgada" else 0.; V = Marco((dv * np.sin(np.radians(fi)), D), fi); a, b = V(xl, 0.), V(xr, 0.); prof = D - dv; low_ = min(a[1], b[1])
        if low_ < dv + 24.: V.o = V.o + [0., dv + 24. - low_]; a, b = V(xl, 0.), V(xr, 0.); prof = V.o[1] - dv
        P = [[a[0], 0.], [b[0], 0.], b, a]; ab = 2; calle_z = min(V(xl, -dv)[1], V(xr, -dv)[1])
        if planta == "escalón":                                # un costado de los servicios tiene menos fondo que el otro
            sd = 1 if r.random() < .5 else -1; e = r.uniform(24., 56.); z1 = min(r.uniform(.4, .62) * D, calle_z - 15.)
            if z1 > 14. and (b[0] - e if sd > 0 else -(a[0] + e)) > 34.: P = [[a[0], 0.], [b[0] - e, 0.], [b[0] - e, z1], [b[0], z1], b, a] if sd > 0 else [[a[0] + e, 0.], [b[0], 0.], b, a, [a[0], z1], [a[0] + e, z1]]; ab = 4 if sd > 0 else 2
        elif r.random() < .4:                                  # esquinas cortadas
            c = r.uniform(12., 26., 2); u, w_ = r.random(2) < .7; Q = ([[a[0] + c[0], 0.]] if u else [[a[0], 0.]]) + ([[b[0] - c[1], 0.], [b[0], c[1] * r.uniform(.8, 1.4)]] if w_ else [[b[0], 0.]]); ab = len(Q); P = Q + [b, a] + ([[a[0], c[0] * r.uniform(.8, 1.4)]] if u else [])
        P = np.array(P, float)
    return {"it": it, "V": V, "P": P, "abierto": ab, "xl": float(xl), "xr": float(xr), "dv": float(dv), "prof": float(prof), "lado": lado}


def traza(r, clase, bando, largo, comp=None, planta=None):
    """La planta entera, sin una sola pieza: servicios, zona de vuelo, cerca y carreteras de dentro. Con esto basta para buscarle sitio."""
    est = str(r.choice([e for e in CERCAS[clase][bando] if bases.MURO[e]["p"]])); comp = comp or bases.sorteo(r, vuelo.COMPOSICIONES[clase]); planta = planta or bases.sorteo(r, vuelo.PLANTAS if clase != "pista" else {"frontal": .4, "costado": .35, "escalón": .25}); tierra = clase == "pista" and r.random() < .6
    w = {"base": 40., "aeródromo": 20. if r.random() < .6 or largo < 650 else 40., "pista": 20.}[clase]; w = 40. if comp == "paseo" and tierra else w; tw = 20. if clase == "base" or comp in ("islas", "lazo") else 10.; tw = 10. if clase == "pista" else tw; A, B = _fachada(r, clase, bando); S_ = _servicios(r, clase, comp, planta, A, B); V, P, xl, xr = S_["V"], S_["P"], S_["xl"], S_["xr"]; ap = {"base": r.uniform(48., 64.), "aeródromo": r.uniform(36., 46.), "pista": r.uniform(30., 42.)}[clase]; ap = 0. if comp == "paseo" else ap
    duro = bool(mio("AircraftShelter_E_01_green") and (bando == "URSS" or r.random() < .5)); Z = vuelo.Vuelo(r, V, w, tw, tierra, duro); H = [q for q in S_["it"] if q["z"] == "hangar"]; a0, a1 = (min(q["x"] - q["w"] / 2 for q in H), max(q["x"] + q["w"] / 2 for q in H)) if H else (xl + 18., xr - 18.)
    if a1 - a0 < 84.: c = (a0 + a1) / 2; a0, a1 = max(c - 42., xl + 12.), min(c + 42., xr - 12.)
    for q in S_["it"]: Z.fila.append({"z": q["z"], "n": q["n"], "M": V, "c": V(q["x"], q["zv"]), "w": q["w"], "d": q["d"], "g": V.g + q["gv"], "x": q["x"]})
    k = {"clase": clase, "largo": largo, "ax": (a0, a1), "ax_": (a0 - 6., a1 + 6.), "ap": ap, "xl": xl, "xr": xr, "s": -S_["lado"] or (1 if r.random() < .5 else -1), "fondo": S_["prof"] + S_["dv"], "fila": S_["it"]}; Z.helis = []; vuelo.PLANTA[comp](Z, k); Z.depura(); modo = "recto" if not Z.oblicua and r.random() < .55 else "ceñido"; C = vuelo.cerco(r, P, Z, modo, S_["abierto"])
    if C is None: return None
    p0 = Z.pistas[0]; F = {"clase": "fob", "tipo_aero": clase, "comp": comp, "planta": planta, "cerco": modo, "programa": {"base": "base aérea"}.get(clase, clase), "bando": bando, "estilo": est, "U": bases.MODULO[est], "r": r, "partido": comp, "oficio": "aviación", "largo": p0["L"], "P": P, "abiertos": (S_["abierto"],), "contorno": C, "area": area_(P), "pav": Z.pav, "guia": Z.guia, "pistas": Z.pistas, "plats": Z.plats, "esperas": Z.esperas, "rodajes": Z.rodajes, "sitios": Z.sitios, "duro": duro, "polvorín": Z.polvorín, "helis_fuera": Z.helis, "fila": Z.fila, "V": V, "u": p0["u"], "medianeras": vuelo.medianeras(P, C, S_["abierto"]), "pista_de": "tierra" if tierra else "hormigón", "gasto": float(r.beta(1.6, 2.2)), "zona": P, "S": S_, "w": w, "tw": tw}
    F["suelto"] = S = vuelo.Suelto(F, Z); _viales(r, F, Z, S, k); _recorta(F); return F if _cabe(F) else None


def _viales(r, F, Z, S, k):
    """La red de dentro: el acceso sigue hasta la plataforma, la calle de detrás de los hangares une los servicios y la ronda da la vuelta a la pista."""
    Q = F["S"]; V, dv, xl, xr, lado = F["V"], Q["dv"], Q["xl"], Q["xr"], Q["lado"]; cl = "tierra" if F["tipo_aero"] == "pista" else "asfalto"; an = {"asfalto": 8., "tierra": 4.2}[cl]; pl = next((p for p in F["plats"] if p["M"].g == V.g), None); pe = {s: s * float(V.a(pl["M"](s * pl["L"] / 2, 0.))[0]) for s in (-1, 1)} if pl else None; out = []; cab = {}
    if F["comp"] == "islas": q = F["pav"][1][1]; pe = {s: max(s * float(V.a(p)[0]) for p in q) for s in (-1, 1)}
    fin = 1.5 if pl else k["ap"] + F["pistas"][0]["w"] * 0. + float(V.a(F["pistas"][0]["a"])[1]) - F["pistas"][0]["w"] / 2 - .4; xe = {}
    for s in (-1, 1): e = max([abs(q["x"]) + q["w"] / 2 for q in F["fila"] if q["x"] * s > 0] + [12.]) + 6.4; xe[s] = min(e, (xr if s > 0 else -xl) - 7.5)
    def enlace(s):                                             # de la calle a la plataforma por el costado del último edificio
        x = s * xe[s]
        if pe is None: return [V(x, -dv), V(x, 6.)]
        return [V(x, -dv), V(x, 1.5)] if xe[s] < pe[s] - 1. else [V(x, -dv), V(x, 8.5), V(s * (pe[s] - .6), 8.5)]
    usa = {s: r.random() < .85 and any(q["x"] * s > 0 for q in F["fila"]) for s in (-1, 1)}; usa[1] = usa[1] or not usa[-1]; xe[1] = max(xe[1], 26.)
    if pe is None: usa = {-1: True, 1: True}; xe[-1] = max(xe[-1], 26.)          # sin plataforma, la ronda solo puede morir en un ramal
    if lado: L_, c_ = (xr, xl) if lado > 0 else (-xl, -xr), None; n, f = (1, -1) if lado > 0 else (-1, 1); q = enlace(f); out.append([np.zeros(2), *q]); out.append([V(0., -dv), V(0., fin)]); usa[n] and out.append(enlace(n)); usa[f] = True
    else: out.append([np.zeros(2), V(0., -dv), V(0., fin)]); out.append([V(xl + 9.5, -dv), V(xr - 9.5, -dv)]); [out.append(enlace(s)) for s in (-1, 1) if usa[s]]
    F["viales"] = [{"Q": _arco(q, 11., 3.), "kind": cl, "w": an} for q in out]
    for v in F["viales"]: S.traza(S.vial, v["Q"], v["w"])
    F["calle"] = (Marco(V(0., -dv), V.g + 180.), -(xr - (32. if lado > 0 else 11.)), -(xl + (32. if lado < 0 else 11.)), Q["prof"])
    for s in (-1, 1): p = V(s * (pe[s] + 4.6), 10.) if pe and (xe[s] < pe[s] - 1. or not usa[s]) else V(s * (xe[s] + (0. if pe is None else 6.5)), 8.5 if pe else 6.); cab[s] = p
    if r.random() > {"base": .08, "aeródromo": .25, "pista": .5}[F["tipo_aero"]]:
        q = vuelo.ronda(r, F, Z, S, (cab[1], cab[-1]))
        if len(q):
            for e, s in ((0, 1), (-1, -1)):                    # el último paso, hasta el borde de la plataforma o hasta el enlace
                if np.linalg.norm(q[e] - cab[s]) < .1: b = V(s * (pe[s] - .4), 10.) if pe and (xe[s] < pe[s] - 1. or not usa[s]) else V(s * xe[s], 8.5 if pe else 6.); q = np.vstack([b, q]) if e == 0 else np.vstack([q, b])
            F["ronda"] = True; F["viales"] += [{"Q": c, "kind": "tierra", "w": 4.2, "ronda": True} for c in vuelo.trocea(q, F["pav"])]
    red = lambda: np.vstack([v["Q"] for v in F["viales"]]); D = []
    if getattr(Z, "otra", None) is not None: M = Z.otra; L = next(p["L"] for p in F["plats"] if p["M"] is M); D.append((M(-L / 2 + .4, 12.), M(-L / 2 - 4.6, 12.), M(L / 2 - .4, 12.), M(L / 2 + 4.6, 12.)))
    if Z.polvorín is not None: D.append((Z.polvorín(0., 24.), Z.polvorín(0., 28.)))
    for d in D:                                                # la otra orilla y el polvorín cuelgan de la ronda
        N = red(); H = [(d[i], d[i + 1]) for i in range(0, len(d), 2)]; H.sort(key=lambda h: np.linalg.norm(N - h[1], axis=1).min())
        for a, b in H:
            c = N[np.argmin(np.linalg.norm(N - b, axis=1))]; q = S.ruta(b, c); q = S.ruta(b, c, True) if q is None else q
            if q is None: continue
            q = resample(np.vstack([a, q]), 2.); V_ = np.vstack([resample(np.asarray(v["Q"], float), 1.) for v in F["viales"]]); l, i = cKDTree(V_).query(q); j = np.nonzero((l < 4.6) & (np.arange(len(q)) > 3))[0]          # el punto más cercano puede quedar al otro lado de la pista: rodeándola se alcanza antes otro tramo, y ahí acaba el ramal
            if len(j): q = np.vstack([q[:j[0]], V_[i[j[0]]]])
            F["viales"] += [{"Q": c, "kind": "tierra", "w": 4.2, "ramal": True} for c in vuelo.trocea(q, F["pav"])]; break
    for v in F["viales"]: S.traza(S.vial, v["Q"], v["w"])


def _recorta(F):
    """Ninguna calle muere pegada al muro: si su cabo cae a menos de media calzada y un arcén de la cerca, y no sale a un pavimento, se acorta."""
    P = F["P"].astype(np.float32); pav = {"pav": F["pav"], "viales": ()}
    for v in F["viales"]:
        if v["kind"] != "asfalto": continue
        for k in (0, -1):
            Q = resample(np.asarray(v["Q"], float), 1.)[::1 if k else -1]
            if len(Q) < 22 or np.abs(Q[-1]).max() < 6. or en_firme(pav, Q[-1], 1.5): continue
            d = [cv2.pointPolygonTest(P, (float(x), float(z)), True) for x, z in Q[-20:]]
            if not d[-1] < v["w"] / 2 + 1.6: continue
            n = next((i for i, e in enumerate(d[::-1]) if e >= v["w"] / 2 + 1.6), 0)
            if n: q = Q[:-n]; v["Q"] = q[::1 if k else -1]


def _cabe(F):
    """La cerca nunca corta una calle: todas van por dentro con su media calzada y el grueso del muro. Solo el acceso la cruza, por la puerta."""
    C = F["contorno"].astype(np.float32); r = MURO[F["estilo"]]["r"]; M = [(a, b) for a, b, *_ in F["medianeras"]]
    for v in F["viales"]:
        Q = resample(np.asarray(v["Q"], float), 1.); Q = Q[(np.abs(Q[:, 0]) > 6.) | (Q[:, 1] > 9.)]; h = REAL.get(v["kind"], 2.) + r + .25
        if any(cv2.pointPolygonTest(C, (float(x), float(z)), True) < h for x, z in Q): return False
        for a, b in M:
            u = uno(b - a); s = np.clip((Q - a) @ u, 0., np.linalg.norm(b - a))
            if len(Q) and np.linalg.norm(Q - a - s[:, None] * u, axis=1).min() < h: return False
    return True


def _empalma(F):
    """El camino de tierra entra de frente en la calle, o en el otro camino del que cuelga: donde lo toca por primera vez, acaba. No corre pegado a él buscando la esquina."""
    fija = lambda v: not (v.get("ronda") or v.get("ramal")); A = [(resample(np.asarray(v["Q"], float), 1.), v["w"]) for v in F["viales"] if fija(v)]          # el acceso, la calle y sus enlaces no se tocan, sean de asfalto o de tierra
    X = np.array([a[k] for a, _ in A for k in (0, -1)]).reshape(-1, 2)
    for v in F["viales"]:
        if fija(v): continue
        for k in (0, -1) if len(X) else ():                    # si la calle se acortó al recortarla, el camino que salía de su punta la sigue
            Q = np.asarray(v["Q"], float)[::1 if k == 0 else -1]; d = np.linalg.norm(X - Q[0], axis=1); i = int(d.argmin())
            if .05 < d[i] < 4. and len(Q) > 3: m = max(1, int(np.argmax(np.linalg.norm(Q - X[i], axis=1) > d[i] + .5))); v["Q"] = np.vstack([X[i], Q[m:]])[::1 if k == 0 else -1]
        if A:
            E = np.vstack([a for a, _ in A]); w = np.concatenate([np.full(len(a), l) for a, l in A]); t = cKDTree(E)
            for k in (-1,) if v.get("ramal") else (0, -1):
                Q = resample(np.asarray(v["Q"], float), 1.)[::1 if k else -1]
                if len(Q) < 12: continue
                d, i = t.query(Q); lim = (w[i] + v["w"]) / 2 + 2.4; cerca = d < lim; lejos = d > lim + 4.; sale = int(np.argmax(lejos)); j = np.nonzero(cerca)[0]; j = j[j >= max(0 if v.get("ramal") else len(Q) - 46, 6, sale)]          # el trecho con el que arranca no cuenta: primero tiene que haberse separado. Y si a la ronda aún le queda camino por delante, es que cruza, no que acaba
                if not lejos.any(): continue
                if len(j) and j[0] < len(Q) - 1: q = np.vstack([Q[:j[0] + 1], E[i[j[0]]]]); v["Q"] = q[::1 if k else -1]
        A.append((resample(np.asarray(v["Q"], float), 1.), v["w"]))


def _libra(F, salvo=()):
    """Ningún mueble, torre ni murete pisa una calle de dentro: lo que la roza se quita, con lo que tuviera encima. Un bordillo solo sobra si cruza la calzada."""
    from .militar import PASA
    O = F["obra"]; V = [(resample(np.asarray(v["Q"], float), 1.), REAL.get(v["kind"], 2.) + .12) for v in F["viales"] if len(v["Q"]) > 1]
    H = [(q["M"], float(q["M"].a(q["c"])[0]), q["w"] * .4) for q in F.get("fila", ()) if q["z"] == "hangar"]          # delante del portón de un hangar tampoco queda nada: por ahí sale el avión
    def tapa(p): return any(abs(x - x0) < w and -.6 < z < 26. for M, x0, w in H for x, z in [M.a(p)])
    if not V: return 0
    P = np.vstack([p for p, _ in V]); h = np.concatenate([np.full(len(p), l) for p, l in V]); t = cKDTree(P); fuera = []
    for i, q in enumerate(O.Q):
        o = q[5]; rol = str(o.get("tag", ""))
        borde = rol == "bordillo"
        if not borde and (rol in PASA or rol in ("muro", "puerta") or rol in salvo or o.get("cubre") or o["modo"] == "casa" or q[0].startswith(("Cone", "Decal", "CamoNet_", "CanvasCover")) or kind(q[0]) not in (CERCA, OBJETO, POSTE)): continue
        f = foot(*q[:5])
        if not borde and tapa(f[:2]): fuera.append((i, f)); continue
        J = t.query_ball_point(f[:2], float(np.hypot(f[4], f[5])) + h.max())
        if not J: continue
        d = P[J] - f[:2]; u = np.array([f[2], f[3]]); x = np.maximum(np.abs(d @ u) - f[4], 0); z = np.maximum(np.abs(d @ np.array([-u[1], u[0]])) - f[5], 0)
        if (np.hypot(x, z) < h[J] - (.7 if borde else 0.)).any(): fuera.append((i, f))
    if not fuera: return 0
    no = {i for i, _ in fuera}
    for i, q in enumerate(O.Q):
        if q[5].get("cubre") and q[5].get("tag") == "encima" and any(np.hypot(*(np.array(q[1:3]) - f[:2])) < max(f[4], f[5]) + .1 for _, f in fuera): no.add(i)
    O.quita(no); return len(no)


def viste(r, F):
    """Parcelas, cuarteles, muros y muebles sobre la planta ya decidida. False si los servicios no caben."""
    b, est, clase, P = F["bando"], F["estilo"], F["tipo_aero"], F["P"]; O = Obra(r, b); tb = "sacos medios" if est.startswith(("alam", "horm")) else {"hesco": "hesco bajo"}.get(est, "sacos medios"); t = MURO[est]["t"]; L = Lienzo(P, t); V = F["V"]
    F.update(tabique=tb, pretil="sacos medios", obra=O, tabiques=[], tabiques_planta=[], interiores=[], torres=[], torre=O.nombre("torre"), L=L, barrios=np.zeros(L.d.shape, np.int32), nombre_barrio=[], traviesa=None, plaza=None, vial=None, eje=None, helis=[], hileras=[], apoyos=[], pies=[(0., 14., 1.7)], líneas=[], números=[])
    _recorta(F); _empalma(F)
    for v in F["viales"]:
        for p, q in zip(v["Q"], v["Q"][1:]): L.vial |= L.linea(p, q, v["w"]); L.paso |= L.linea(p, q, v["w"] + 1.4)
        if v["kind"] == "asfalto" or clase == "pista": m = v["Q"][len(v["Q"]) // 2]; L.dentro[L.ij(m)][0] and F["pies"].append((*m, 1.7))
    for f in F["fila"]:
        if f.get("lejos"): continue
        M = Marco(f["c"], V.g); L.libre &= ~L.poli(M(np.array([[-1, -1], [1, -1], [1, 1], [-1, 1.]]) * [f["w"] / 2 + .5, f["d"] / 2 + .5]))
        if f["z"] != "torre":
            L.paso |= L.linea(M(-f["w"] / 2 + 2., -f["d"] / 2 - 2.), M(f["w"] / 2 - 2., -f["d"] / 2 - 2.), 3.4)
            if -V.a(f["c"])[1] + f["d"] / 2 < F["S"]["dv"] - 9.: F["apoyos"].append({"a": M(f["w"] / 2, -f["d"] / 2 - .5), "v": -V.R[:, 0], "n": -V.R[:, 1], "L": f["w"], "i": -1})
    _canton(r, F, L, {"base": (3, 7), "aeródromo": (1, 4)}.get(clase, (0, 0))); bases.espinas(r, F, L, {"base": 3, "aeródromo": 2}.get(clase, 1)); F["firme"] = bases.sorteo(r, {"hierba": .6, "grava": .4} if clase != "pista" else {"tierra": .5, "grava": .3, "hierba": .2}); Z = bases.reparte(r, F, L); F["alveolos"] = F["hileras"] + Z
    if len(Z) < {"base": 8, "aeródromo": 5, "pista": 5}[clase]: return False
    if clase == "pista": bases.helipuertos(r, F, L)
    _levanta(r, F, L); return bases.limpia(F)


def proyecta(r, clase, bando, largo, comp=None, planta=None):
    """Planta y obra de una vez. None si esa tirada no sale."""
    F = traza(r, clase, bando, largo, comp, planta); return F if F is not None and viste(r, F) else None


# ---------------------------------------------------------------- la obra
def _cercas(O, F):
    """El muro de los servicios y la cerca del campo de vuelo, que cuando el muro es de sacos o de hesco es más ligera."""
    C, P, est, U = F["contorno"], F["P"], F["estilo"], F["U"]; t = MURO[est]["t"]; n = len(C); ligera = "alambrada" if mio("NetFence_USSR_01_6m_V1") and F["tipo_aero"] != "pista" else "espino triple"; tira = F["tira"] = ligera if est in ("hesco", "sacos") or est.startswith("hormigón") and F["mixta"] else est
    if tira == est: O.cadena(C, est, True, [(0, -C[0][0], U)])
    else:
        A = P.astype(np.float32); en = lambda p: abs(cv2.pointPolygonTest(A, (float(p[0]), float(p[1])), True)) < .7; on = [en(C[i]) and en(C[(i + 1) % n]) and en((C[i] + C[(i + 1) % n]) / 2) for i in range(n)]; on[0] = True; j = 1
        while j < n and on[j]: j += 1
        i = 0
        while i > j - n + 1 and on[i - 1]: i -= 1
        K = [C[m % n] for m in range(i, j + 1)]; O.cadena(np.array(K), est, False, [(-i, -C[0][0], U)]); T = np.array([C[m % n] for m in range(j, i + n + 1)]); f = lambda a, b: np.array([-uno(b - a)[1], uno(b - a)[0]]); T[0] = T[0] + f(K[-2], K[-1]) * t; T[-1] = T[-1] + f(K[0], K[1]) * t; O.cadena(T, tira, False, tag="alambre" if tira.startswith("esp") else "muro")
    for a, b, _, la, lb in F["medianeras"]: v = uno(b - a); O.muro(a + v * (.3 if la else t + .1), b - v * (1. if lb or np.linalg.norm(P - b, axis=1).min() < .1 else t + .1), est, "tabique", remate=True)


def _levanta(r, F, L):
    """Cerca, puerta, fachada, servicios y zona de vuelo, en ese orden: cada cosa encuentra ya puesto lo que manda sobre ella."""
    from .alveolos import amuebla
    O = F["obra"]; F["mixta"] = r.random() < .5; _cercas(O, F); bases.entrada(r, F, L); [O.muro(a, b, k, "tabique", remate=True) for a, b, k in F["interiores"]]; O.sella()
    for q in F["fila"]: O.pon(q["n"], *q["c"], q["g"], centro=True, modo="casa" if q["z"] != "torre" or "Tower" in q["n"] else "recto", tag="casa")
    _vigias(r, F); [amuebla(O, F, Z) for Z in F["alveolos"]]; [bases.helipuerto(r, O, c, g) for c, g in F["helis"]]; _refugios(r, F); _marcas(r, F); _balizas(r, F); _ayudas(r, F); [_plataforma(r, F, p) for p in F["plats"]]; _deposito(r, F); _luminarias(r, F); bases.suelo(r, F, L)
    for v in F["viales"]: O.manchas += _banda(v["Q"], v["w"] + (1.2 if v["kind"] == "asfalto" else .4), "grava" if v["kind"] == "asfalto" else "tierra")
    for q in F["hileras"]: M = Marco(q["fr"], F["calle"][0].g + 180.); O.manchas.append((M(np.array([[-1.3, -2.5], [1.3, -2.5], [1.3, 3.], [-1.3, 3.]])), "hormigón"))
    for nom, q, w in F["pav"]: O.manchas += _banda(q, w, "grava" if nom == "tierra" else "hormigón")
    O.sella(True); bases.abre(F); bases.rastro(r, F, L); _juntas(r, F)


def _juntas(r, F):
    """La hierba que levanta el hormigón: en los bordes de todo pavimento y, si nadie lo cuida, en sus juntas."""
    k = F["gasto"]; O = F["obra"]
    for nom, q, w in F["pav"]:
        q = np.asarray(q); d = np.diff(q, axis=0); l = np.linalg.norm(d, axis=1)
        for a, v, L in zip(q, d, l):
            if L < .5: continue
            u = v / L; n = np.array([-u[1], u[0]]); [O.matas.append((a + s * n * w / 2, a + v + s * n * w / 2, s * n, -.05, .1 + .45 * k)) for s in (-1, 1)]
            if nom != "tierra" and k > .35 and L > 24: O.matas += [(a + u * x - n * w / 2, a + u * x + n * w / 2, u, -.1, .5 * (k - .3) * r.uniform(.2, 1.)) for x in np.arange(20., L - 4., 20.)]


def _canton(r, F, L, cuantos):
    """Donde vive la guarnición: barracones en fila con el testero a la calle; al otro lado, la plaza de armas y el depósito de combustible, que nunca están pared con pared."""
    F["depósito"] = None
    if not cuantos[1]: return
    if "calle" not in F: P, zv = F["P"], F["zv"]; F["calle"] = (Marco((0., zv), 180.), -(P[:, 0].max() - 14.), -(P[:, 0].min() + 14.), zv)
    C, x0, x1, prof = F["calle"]; recto = abs((C.g + 45.) % 90. - 45.) < 1.; N = [n for n in bases.CASA["barracón"] if mio(n) and ("USSR" in n) == (F["bando"] != "US") or n == "Barracks_01_military_camo" and mio(n)]; s = 1 if r.random() < x1 / (x1 - x0) else -1; H = []; caja = lambda x, z, w, d, m: L.poli(C(np.array([[x - w / 2 - m, z - d / 2 - m], [x + w / 2 + m, z - d / 2 - m], [x + w / 2 + m, z + d / 2 + m], [x - w / 2 - m, z + d / 2 + m]]))); cabe = lambda sg, x, w: x + w / 2 < (x1 if sg > 0 else -x0); hueco = 7. if F["bando"] != "US" else 8.; h0 = 6.6 + r.uniform(0., 1.6)
    if N:
        n = str(r.choice(N)); w, d = box(n)[3] - box(n)[0], box(n)[5] - box(n)[2]; giro = 0. if d > w else 90.; ww, dd = (w, d) if giro == 0. else (d, w)
        if h0 + dd > prof - 15. or r.random() < .25 and h0 + ww < prof - 15.: ww, dd, giro = dd, ww, 90. - giro          # si de punta no cabe, de costado
        paso = ww + r.uniform(7., 12.); k = int(r.integers(cuantos[0], cuantos[1] + 1)); z = h0 + dd / 2; filas = [z] + ([z + dd + hueco + 2.] if h0 + 2 * dd + hueco + 2. < prof - 15. and r.random() < .7 else [])
        for sg in (s, -s):
            for z in filas:
                x = 8.5 + ww / 2
                while len(H) < k and cabe(sg, x, ww):
                    M = caja(sg * x, z, ww, dd, .6)
                    if L.libre[M].all() and not (L.vial & M).any(): L.libre &= ~M; H.append({"z": "barracón", "q": C(sg * x, z), "g": C.g + 180. + giro, "W": w, "D": d, "fr": C(sg * x, z - dd / 2 - 2.4), "coche": False, "casa": n, "o": C(sg * x, z + dd / 2 + 1.4) if giro == 0. else C(sg * x + ww / 2 + 1.4, z), "cerrado": (False, False)})
                    x += paso
            if r.random() < .6 or len(H) >= k: break
        for q in H: F["pies"].append((*q["fr"], .75))
    F["hileras"] = H; gira = recto and abs(C.R[0, 1]) > .7
    for _ in range(80):                                        # plaza de armas
        w, d = r.uniform(24, 34), r.uniform(18, 25); sg = float(r.choice([-1, 1])); x, z = sg * (6.2 + w / 2 + abs(r.normal(0, 12.))), 5. + d / 2 + r.uniform(0, 5)
        if z + d / 2 > prof - 15. or not cabe(sg, abs(x), w): continue
        M = caja(x, z, w, d, 1.2)
        if not L.libre[M].all() or (L.vial & M).any(): continue
        c = C(x, z); L.libre &= ~caja(x, z, w, d, 0.); F["plaza"] = (c, *((d, w) if gira else (w, d)), float(np.sign(c[0]) or 1.)); F["pies"].append((*C(x, z + d / 2 + 2.), .75)); break
    if [n for n in DEPOSITO if mio(n)]:
        for _ in range(80):
            sg = -s if r.random() < .8 else s; w, d = 27., 16.; x = (x1 if sg > 0 else -x0) - 1.5 - w / 2 - abs(r.normal(0, 9.)); z = 5.8 + d / 2 + r.uniform(0, 3); c = C(sg * x, z)
            if x < 24. or z + d / 2 > prof - 15.: continue
            M = caja(sg * x, z, w, d, 1.2)
            if not L.libre[M].all() or (L.vial & M).any() or any(np.linalg.norm(q["q"] - c) < 40 for q in H): continue
            F["depósito"] = (Marco(c, C.g + 180.), w, d); L.libre &= ~M; L.muro |= caja(sg * x, z, w, d, 0.); L.paso |= caja(sg * x, z - d / 2 - 2., 7., 4., 0.); F["pies"].append((*C(sg * x, z - d / 2 - 2.5), 1.7)); break


DEPOSITO = ("FuelTank_02_grey", "FuelTank_02_green", "FuelTank_02_yellow")


def _deposito(r, F):
    """Dos o tres cisternas tumbadas en su cubeto de sacos, tras una alambrada con una sola boca a la calle, y la isla de repostaje delante."""
    if not F.get("depósito"): return
    O = F["obra"]; b = F["bando"]; at, w, d = F["depósito"]; g = at.g; N = [n for n in DEPOSITO if mio(n)]; n = str(r.choice([m for m in N if "yellow" not in m] or N)); e = "alambrada" if O.piezas_muro("alambrada") else "sacos medios"; h = w / 2, d / 2
    O.cadena([at(-3.6, h[1]), at(-h[0], h[1]), at(-h[0], -h[1]), at(h[0], -h[1]), at(h[0], h[1]), at(3.6, h[1])], e, False, tag="cubeto"); k = int(r.integers(2, 4)); lado = 1. if r.random() < .5 else -1.
    for i in range(k): O.pon(n, *at(lado * 6.4, -h[1] + 3.2 + i * 4.1), g + (0. if lado > 0 else 180.), centro=True, modo="recto", dy=0., tag="depósito")
    [O.pon(O.nombre(t), *at(x * -lado, z), g + y, centro=True) for t, x, z, y in (("bidón lleno", 9.6, -4.6, 0.), ("palé combustible", 9.8, -1.6, 90.), ("bidón", 6.9, -5.4, 0.), ("extintor", 11.6, 4.6, 90. * lado), ("generador", 4.4, -5.6, 0.)) if piezas(t, b)]; O.manchas.append(([at(-h[0], -h[1]), at(h[0], -h[1]), at(h[0], h[1] + 2.), at(-h[0], h[1] + 2.)], "hormigón")); O.pon("SignLarge_MilitaryBase", *at(6.4 * (1 if r.random() < .5 else -1), h[1] + .7), g, centro=True, modo="recto")


def _luminarias(r, F):
    """Mástiles en el borde de las plataformas y farolas en las calles, a tresbolillo."""
    O = F["obra"]; alto = next((n for n in ("LampStreet_E_03_single", "LampStreet_E_02_single") if mio(n)), None); baja = next((n for n in ("LampStreet_E_02_single", "LampStreet_E_01_6m") if mio(n)), None); hechas = []
    fines = np.array([v["Q"][k] for v in F.get("viales", ()) for k in (0, -1)] or [np.full(2, 1e4)])

    def farola(n, p, g):
        if np.linalg.norm(fines - p, axis=1).min() < 5.6: return          # ni en el fondo de una calle ni en su boca
        if hechas and np.linalg.norm(np.array(hechas) - p, axis=1).min() < 11. or en_firme(F, p, .35): return
        if O.pon(n, *p, g, modo="recto", tag="farola") is not None: hechas.append(p)
    if alto and F.get("plats") and F["tipo_aero"] != "pista":
        for p in F["plats"]:                                   # entre edificio y edificio: delante de un hangar no hay postes
            M, l = p["M"], p["L"] / 2; B = sorted((float(M.a(q["c"])[0]), q["w"] / 2) for q in F["fila"] if abs((q["M"].g - M.g + 180) % 360 - 180) < 3 and -44. < M.a(q["c"])[1] < 3.)
            X = np.arange(3. - l, l - 1., 46.) if not B else [B[0][0] - B[0][1] - 3.5, *[(a + u + b - w) / 2 for (a, u), (b, w) in zip(B, B[1:]) if b - w - a - u > 1.4], B[-1][0] + B[-1][1] + 3.5, *np.arange(B[-1][0] + B[-1][1] + 46., l - 1., 46.), *np.arange(B[0][0] - B[0][1] - 46., 1. - l, -46.)]
            [farola(alto, M(x, -.9), M.g) for x in X if abs(x) < l]
    if alto and "Df" in F:
        xa, xb = F["zona"][0][0], F["zona"][1][0]; H = [(q["c"][0], q["w"] / 2) for q in F["fila"]]; X = []
        for x in np.arange(xa + 9., xb - 6., 41.):             # en el puerto, el poste va a la esquina del tinglado, nunca ante su puerta
            for c, m in H:
                if abs(x - c) < m: x = c + (m + .8) * (1. if x > c else -1.)
            if xa + 4. < x < xb - 4. and all(abs(x - c) >= m for c, m in H) and all(abs(x - o) > 18. for o in X) and not (F.get("foso") and F["foso"][0] - 9. < x < F["foso"][1] + 9.): X.append(x); O.pon(alto, x, F["Df"] - F["ap"] + .7, 0., modo="recto", tag="farola")
    if baja and (F.get("tipo_aero") in ("base", "aeródromo") or "Df" in F):
        for v in F["viales"]:
            if v["kind"] != "asfalto": continue
            q = resample(v["Q"], 2.); t = np.gradient(q, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1), 1e-6)[:, None]; [farola(baja, q[i] + sg * np.array([-t[i][1], t[i][0]]) * 4.75, bear(-sg * np.array([-t[i][1], t[i][0]]))) for j, i in enumerate(range(9, len(q) - 4, 13)) for sg in (1 if j % 2 else -1,)]


def matorral(S, F, k=1.):
    """Lo que nadie siega: matas en corros contra las vallas, los costados de los edificios y los claros entre pavimentos, nunca en la franja de la pista ni en el paso."""
    from . import cover
    W, r = S.W, F["r"]; N = [n for n in cover.FLORA.get("linde", [])]
    if not N: return
    N = [str(n) for n in r.permutation(N)[:3]]; C = F["contorno"]; lo, hi = C.min(0), C.max(0); R = rot(F["a"]); ph = r.uniform(0, 6.28, 6); A, B = C.astype(np.float32), F["P"].astype(np.float32); n = int(np.prod(hi - lo) / 95 * k * (1.4 if F.get("pistas") else 1.)); P = np.c_[r.uniform(lo[0], hi[0], n), r.uniform(lo[1], hi[1], n)]; hechos = 0
    for x, z in P:
        d = cv2.pointPolygonTest(A, (float(x), float(z)), True)
        if d < 1.4 or d > 9. and cv2.pointPolygonTest(B, (float(x), float(z)), True) > 0 and r.random() < .6: continue
        p = np.array([x, z])
        if any(-60 < (p - q["a"]) @ q["u"] < q["L"] + 60 and abs((p - q["a"]) @ q["n"]) < q["w"] / 2 + 21. for q in F.get("pistas", ())) or en_firme(F, p, 3.) or abs(x) < 7. and z < 30. or "zv" in F and abs(z - F["zv"]) < 6.5: continue
        f = np.sin(x / 13. + ph[0]) * np.sin(z / 11. + ph[1]) + .6 * np.sin(x / 5.3 + z / 6.1 + ph[2]) + .5 * (d < 5.) + .35 * (F.get("gasto", .3) - .4)
        if f < .55 or f < 1.1 and r.random() < .5: continue
        q = F["g"] + R @ p; hechos += S.spot("Arbustos", N[int(r.choice(3, p=[.6, .28, .12])) % len(N)], *q, r.uniform(0, 360), r.uniform(.6, 1.05), P=None) is not None
    F["matorral"] = hechos


def _banda(q, w, m):
    """El firme que va debajo de un pavimento, por tramos."""
    q = np.asarray(q, float); d = np.diff(q, axis=0); l = np.linalg.norm(d, axis=1); u = d / np.maximum(l, 1e-6)[:, None]; k = w / 2 - (.6 if m == "hormigón" else 0.); out = []
    for a, b, v in zip(q, q[1:], u): n = np.array([-v[1], v[0]]) * k; e = v * (.5 if len(q) > 2 else -.6); out.append(([a - e - n, b + e - n, b + e + n, a - e + n], m))
    return out


def _bandas(F):
    """Todos los tramos de pavimento y de calle, para preguntar por ellos de una vez."""
    if "_b" not in F: Q = [(q, w) for _, q, w in F["pav"]] + [(v["Q"], v["w"]) for v in F.get("viales", ())]; F["_b"] = tuple(np.concatenate(x) for x in zip(*[(np.asarray(q, float)[:-1], np.diff(np.asarray(q, float), axis=0), np.full(len(q) - 1, w)) for q, w in Q])) if Q else (np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0))
    return F["_b"]


def en_firme(F, p, m=.4):
    """¿Cae este punto sobre algún pavimento o calle?"""
    A, D, w = _bandas(F); l = np.maximum(np.hypot(D[:, 0], D[:, 1]), 1e-6); u = D / l[:, None]; d = np.asarray(p, float) - A; s = (d * u).sum(1); t = np.abs(d[:, 1] * u[:, 0] - d[:, 0] * u[:, 1]); return bool(((s > -m) & (s < l + m) & (t < w / 2 + m)).any())


def _refugios(r, F):
    """Cada refugio con su cuadro de luz y su apartadero de equipo; el que no tiene techo lleva tres paños de hesco. El polvorín, aparte."""
    O, b = F["obra"], F["bando"]; n = str(r.choice([m for m in ("AircraftShelter_E_01_green", "AircraftShelter_E_01_camo", "AircraftShelter_E_01_camo_v2") if mio(m)])) if F["duro"] else None; vacío = r.random() < .3
    for s in F["sitios"]:
        at = s["M"]; g = at.g
        if F["duro"]: O.pon(n, *at.o, g, modo="casa", tag="casa"); [O.pon(O.nombre(t), *at(x, z), g + y, centro=True) for t, x, z, y in (("generador", 27.6, -3., 90.), ("extintor", -24.6, 1.4, 0.), ("bidón lleno", 28., -7., 0.)) if piezas(t, b) and r.random() < .8]
        else:
            e = "hesco" if MURO["hesco"]["p"] and O.piezas_muro("hesco") else "sacos"; O.cadena([at(-19, 0), at(-19, -33), at(19, -33), at(19, 0)], e, False, tag="revellín")
            if not vacío or r.random() < .5: [O.pon(O.nombre(t), *at(x, z), g + y, centro=True) for t, x, z, y in (("cajas munición", -15.6, -28., 90.), ("palé munición", -15.4, -24., 90.), ("bidón lleno", 15.4, -28., 0.), ("generador", 15.2, -22., 90.), ("extintor", 15.8, -4., -90.)) if piezas(t, b) and r.random() < .8]
    if F["polvorín"] is not None: M = F["polvorín"]; O.pon("AmmoDump_E_02", *M.o, M.g + float(r.choice([0., 180.])), centro=True, modo="casa", tag="casa"); O.pon("SignLarge_MilitaryBase", *M(-9., 27.), M.g, centro=True, modo="recto")


def _vigias(r, F):
    """Torres por dentro de la cerca, mirando afuera: en las esquinas y cada doscientos y pico metros."""
    O, P = F["obra"], F["contorno"]; n = len(P); nm = F["torre"]
    if not nm: return
    B = box(nm); d = (B[5] - B[2]) / 2 + MURO[F["estilo"]]["t"] + .7; paso = r.uniform(210., 270.); C = []
    for i in range(n):
        a, b_, c = P[i - 1], P[i], P[(i + 1) % n]; u, v = bases.uno(b_ - a), bases.uno(c - b_); l = np.linalg.norm(c - b_); m = np.array([-v[1], v[0]])
        if u[0] * v[1] - u[1] * v[0] > .5: C.append((b_ + v * (d + 1.2) + m * d, bear(-m)))
        k = int(l // paso); C += [(b_ + v * l * (j + 1) / (k + 1) + m * d, bear(-m)) for j in range(k)]
    out = []
    for p, g in C:
        if np.linalg.norm(p) < 30 or out and min(np.linalg.norm(p - q) for q in out) < 95 or en_firme(F, p, 3.9): continue
        j = O.pon(nm, *p, g, centro=True, modo="recto", tag="torre")
        if j is None: continue
        out.append(p); L = F["L"]; q = rot(g); c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1.]]) * [(B[3] - B[0]) / 2 + .3, (B[5] - B[2]) / 2 + .3]; L.libre &= ~L.poli(p + c @ q.T)
    F["vigías"] = len(out)


def _marcas(r, F):
    """La pintura: cabeceras, números, eje, zona de contacto, rodaje, esperas y rodadas de neumático. Los números dependen del rumbo: se pintan al bajar al mapa."""
    O = F["obra"]; gast = F["gasto"]
    if F["pista_de"] == "tierra": return
    def pon(n, M, x, z, y=0., sc=1., dy=.035, otra=None):
        p = M(x, z)
        if otra is None or not any(q is not otra and -4 < (p - q["a"]) @ q["u"] < q["L"] + 4 and abs((p - q["a"]) @ q["n"]) < q["w"] / 2 + 14. for q in F["pistas"]): O.pon(n, *p, M.g + y, sc, centro=True, cubre=True, dy=dy, tag="señal")
    for j_, q in enumerate(F["pistas"]):
        M, G, w = q["M"], q["L"], q["w"]; k = 1. if w > 30 else .82; o_ = q if len(F["pistas"]) > 1 and j_ else None
        for x, d in ((0., 1.), (G, -1.)):
            [pon("Runway_CrossWalk_2x30", M, x + d * 18., o, 0., k * (.86 if w > 30 else 1.)) for o in ((-9.6, 9.6) if w > 30 else (0.,))]; F["números"].append((M, x + d * (42. if w > 30 else 39.), d, 1.7 if w > 30 else 1.15)); [pon("Runway_Line_6x30", M, x + d * min(210., .27 * G), o, 0., k * .8, otra=o_) for o in ((-8.6, 8.6) if w > 30 else (-5., 5.))]
            for j, m in enumerate((110., 300., 390.)):
                if m < G * .4 and not j_: [pon("Runway_Line_2x30", M, x + d * m, s * ((7.2 if w > 30 else 4.4) + i * 3.), 0., k * .72) for s in (-1, 1) for i in range(max(1, 2 - j))]
            a = x + d * r.uniform(120, 170); [F["líneas"].append(("RG_SkidMarks_01" if r.random() < .5 else "RG_SkidMarks_01_Light", M(np.array([[a + d * e, s * (3.1 + .4 * e / 60)], [a + d * (e + r.uniform(90, 190)), s * (2.8 + r.uniform(-.6, .9))]])))) for s in (-1, 1) for e in (0., r.uniform(25, 60))]
        m = 62. if w > 30 else 56.
        for x in np.arange(m + 15., G - m - 14., 60.): pon("Runway_Line_1x30", M, x, 0., 0., .85, otra=o_)
        T = [(1., G - 1.)]
        if j_: p = F["pistas"][0]; c, h = M.a(p["a"]), M.a(p["b"]); x = c[0] + (h[0] - c[0]) * (0 - c[1]) / (h[1] - c[1]); e = (p["w"] / 2 + 2.) / abs(float(q["u"] @ p["n"])) + 6.; T = [(1., x - e), (x + e, G - 1.)]
        F["líneas"] += [("RG_Runway_Line80_01", M(np.array([[u, z], [v, z]]))) for z in (-w / 2 + .9, w / 2 - .9) for u, v in T if v - u > 8]
        for _ in range(int(gast * G * w / 760)): pon(f"DecalModel_Runway_Cracks_0{r.integers(1, 4)}", M, r.uniform(6, G - 12), r.uniform(-w / 2 + 2, w / 2 - 9), r.uniform(0, 360), r.uniform(.6, 1.1), .02)
    F["líneas"] += [("RG_Runway_Line50_01_Yellow", np.asarray(q)) for q in F["guia"]]
    for p, g, w in F["esperas"]: O.pon("Runway_Line_WaitStart", *p, g, min(w, 20.) / 20. * .96, centro=True, cubre=True, dy=.035, tag="señal")
    for p in F["plats"]:
        M = p["M"]
        for x in _plazas(p):
            z = p["D"] * .5; F["líneas"].append(("RG_Runway_Line50_01_Yellow", M(np.array([[x, p["D"] - .5], [x, z - 8.]])))); F["líneas"].append(("RG_Runway_Line20_01", M(np.array([[x - 4., z - 8.], [x + 4., z - 8.]]))))
        for _ in range(int(gast * p["L"] / 9)): pon(f"DecalModel_Runway_Cracks_0{r.integers(1, 4)}", M, r.uniform(-p["L"] / 2 + 4, p["L"] / 2 - 10), r.uniform(3, max(p["D"] - 10, 4)), r.uniform(0, 360), r.uniform(.6, 1.1), .02)


def _plazas(p, paso=48.): X = np.arange(-p["L"] / 2 + 27., p["L"] / 2 - 24., paso); return [float(x) for x in X if min([abs(x - c) for c in p["conex"]] or [99.]) > 15.]


def _balizas(r, F):
    """Luces: blancas en los bordes, verdes y rojas en las cabeceras, azules en el rodaje, naranjas en la aproximación."""
    O = F["obra"]; tierra = F["pista_de"] == "tierra"; bl, vr, az, na = ("RunwayLightPortable_01_yellow", "RunwayLightPortable_01_red", None, None) if tierra else ("LightRunway_01_white", "LightRunway_01_green_red", "LightRunway_01_blue", "LightRunway_01_orange"); luz = lambda n, p: O.pon(n, *p, 0., centro=True, tag="señal") if n and mio(n) and not en_firme(F, p, .2) else None
    for q in F["pistas"]:
        M, G, w = q["M"], q["L"], q["w"]; paso = 20. if G < 700 else 30.; n = int(G // paso); [luz(bl, M(x, s * (w / 2 + 1.3))) for x in np.linspace(3, G - 3, n + 1) for s in (-1, 1)]; [luz(vr, M(x, z)) for x in (-1.4, G + 1.4) for z in np.linspace(-w / 2, w / 2, 7 if w < 30 else 11)]
        for x, d in ((0., -1.), (G, 1.)):
            for j in range(3): [luz(na, M(x + d * (9. + 9. * j), o)) for o in ((-3., 0., 3.) if j < 2 else (-9., -6., -3., 0., 3., 6., 9.))]
    if not az: return
    for q, a in F["rodajes"]:
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; s = np.linspace(4., max(l[-1] - 4., 4.), max(2, int(l[-1] // 26))); P = np.c_[np.interp(s, l, q[:, 0]), np.interp(s, l, q[:, 1])]; t = np.gradient(P, axis=0) if len(P) > 1 else np.array([[1., 0.]]); t /= np.maximum(np.linalg.norm(t, axis=1), 1e-6)[:, None]; [luz(az, p + sg * (a / 2 + 1.1) * np.array([-v[1], v[0]])) for p, v in zip(P, t) for sg in (-1, 1)]


def _ayudas(r, F):
    """Lo que hace que se pueda aterrizar: mangas, indicador de senda, radar, antenas, letreros y grupos. Todo busca su claro en la hierba."""
    O, b, S = F["obra"], F["bando"], F["suelto"]; q = F["pistas"][0]; M, G, w = q["M"], q["L"], q["w"]; pi = F["tipo_aero"] == "pista"; A = F["contorno"].astype(np.float32); dentro = lambda p: cv2.pointPolygonTest(A, (float(p[0]), float(p[1])), True)
    for x in ((.16, .84) if not pi else (float(r.choice([.16, .84])),)):
        for sg in (r.permutation([1., -1.])):
            p = M(x * G, sg * (w / 2 + 14.))
            if not en_firme(F, p, 2) and dentro(p) > 4 and O.pon("Windsock_01", *p, r.uniform(0, 360), centro=True, modo="recto") is not None: break
    if pi: return
    [O.pon("LightRunway_02", *p, M.g + 90., centro=True) for i in range(4) for p in [M(min(230., .3 * G), w / 2 + 9. + 4.5 * i)] if dentro(p) > 3 and not en_firme(F, p, .6)]
    for p, g, a in F["esperas"]: N = Marco(p, g); [O.pon("AirfieldMark_01", *N(o * (a / 2 + 3.2), -1.), g, centro=True, modo="recto") for o in (-1, 1) if not en_firme(F, N(o * (a / 2 + 3.2), -1.), 1.)]
    N = [n for n in ("ApproachRadar_RPL5_01_on" if b != "US" else "ApproachRadar_TPN19_01", "ApproachRadar_RPL5_01") if mio(n)]; p = S.hueco(r, 15.) if N else None
    if p is None and N: p = S.hueco(r, 12.5)
    if p is not None:
        D = M.a(p); T = Marco(p, M.g + (0. if D[1] < 0 else 180.) + r.uniform(-20, 20)); O.pon(N[0], *p, T.g, centro=True, modo="recto"); O.pon(O.nombre("generador"), *T(7.4, 1.), T.g + 90., centro=True); O.pon(O.nombre("bidón lleno"), *T(7.2, -3.2), T.g, centro=True); O.cadena([T(-8.6, 6.4), T(-8.6, -6.), T(10.6, -6.), T(10.6, 6.4)], "sacos medios", False, tag="pretil"); F["radar"] = p; cv2.circle(S.obra, tuple(int(v) for v in ((p - S.lo) / S.c)), 7, 1, -1)
    An = [m for m in ("AntennaAirport_01", "AntennaAirport_01_Silver") if mio(m)]
    for _ in range(2 if F["tipo_aero"] == "base" else 1):
        p = S.hueco(r, 6.)
        if p is not None and An: O.pon(str(r.choice(An)), *p, r.uniform(0, 360), centro=True, modo="recto"); cv2.circle(S.obra, tuple(int(v) for v in ((p - S.lo) / S.c)), 3, 1, -1)
    H = [n for n in ("MonumentMiG15_01_soviet",) if b == "URSS" and mio(n)]
    if H and r.random() < .7: s = -1 if r.random() < .5 else 1; O.pon(H[0], s * (F["U"] / 2 + 13.), -9., 180. + s * 25., centro=True, modo="casa", tag="casa")


def _plataforma(r, F, P):
    """La plataforma vive: aviones y helicópteros parados con lo suyo alrededor, grupos de arranque, escaleras, carritos; y contra los hangares, lo que se saca y no se guarda."""
    O, b, M, L, D = F["obra"], F["bando"], P["M"], P["L"], P["D"]; tipo = F["tipo_aero"]; X = [x for x in _plazas(P) if min([abs(x - c) for c in P["conex"]] or [99.]) > 26.]; r.shuffle(X); pon = lambda t, x, z, y=0., **k: O.pon(O.nombre(t), *M(x, z), M.g + y, centro=True, **k) if piezas(t, b) else None
    if tipo == "pista":
        for x in X[:2]: O.pon("Decal_Helipad_01", *M(x, D / 2), M.g, 1.15, centro=True, cubre=True, dy=.05, tag="señal")
    elif mio("c130") and b != "URSS" and D > 43.:
        for x in X[:int(r.integers(1, 2 + (tipo == "base")))]:
            z = D * .5 - 2.
            if O.pon("c130", *M(x, z), M.g + 180. + r.normal(0, 1.2), centro=True, modo="recto", tag="avión") is None: continue
            [pon(t, x + u, z + v, y) for t, u, v, y in (("extintor", 9., -17., 0.), ("generador", -8., -16., 90.), ("cajón", 4.5, 17., 0.), ("palé", -5., 17.5, 0.)) if r.random() < .75]
    H = [n for n in (("UH1H_wreck_static",) if b == "US" else ("Mi8MT_wreck_static",)) if mio(n)]
    if H and r.random() < .3:                                  # el aparato que ya no vuela, apartado en una esquina con sus piezas
        x = (L / 2 - 8.) * (1 if r.random() < .5 else -1); z = 10.
        if min([abs(x - c) for c in P["conex"]] or [99.]) > 18.: O.pon(H[0], *M(x, z), r.uniform(0, 360), centro=True, tag="avión"); [pon(t, x + r.uniform(-7, 7), z + r.uniform(-6, 8), r.uniform(0, 360)) for t in ("neumático", "bidón", "cajón", "herramientas", "basura taller")]
    for q in F["fila"]:
        if q["z"] != "hangar" or q["M"] is not M and not (P["M"].g == F["V"].g and q["M"] is F["V"]): continue
        N = Marco(q["c"], q["M"].g); d = q["w"] / 2                   # a los lados de cada portón
        for sg in (-1, 1):
            z = q["d"] / 2 - 4.
            for t, y in [(("generador", 0.), ("bidón lleno", 0.), ("neumático", 0.), ("extintor", 0.), ("banco taller", 90.), ("palé", 90.), ("cajón grande", 90.), ("carrete", 0.), ("escalera", 90.))[i] for i in r.permutation(9)[:int(r.integers(3, 6))]]:
                if not piezas(t, b): continue
                n = O.nombre(t); B = box(n); a, e = B[3] - B[0], B[5] - B[2]; a, e = (e, a) if y else (a, e); p = N(sg * (d + .35 + a / 2), z - e / 2)
                if not en_firme(F, p, max(a, e) / 2) and O.pon(n, *p, N.g + y + (180. if sg < 0 and y else 0.) + r.normal(0, 3), centro=True) is not None: z -= e + r.uniform(.2, .7)


# ---------------------------------------------------------------- el sitio
def _malla(W):
    c = 16.; k = int(c / CELL); h = nd.gaussian_filter(W.H, 3)[::k, ::k].astype(np.float64); n = h.shape[0]; X, Z = np.meshgrid(np.arange(n) * c, np.arange(n) * c); mar = W.H[::k, ::k] < W.alto(2.2); l = nd.label(~mar)[0]; ha = np.bincount(l.ravel()); ha[0] = 0; firme = l == ha.argmax()
    pu = np.min([np.hypot(X - N["p"][0], Z - N["p"][1]) - N["r"] for N in W.nuclei] or [np.full((n, n), 1e4)], 0); borde = np.minimum.reduce([X, Z, W.cfg.size - X, W.cfg.size - Z]); rail = getattr(W, "rail_d", np.full(W.H.shape, 1e3))[::k, ::k]
    return {"c": c, "h": h, "X": X, "Z": Z, "no": ~firme | (W.river_d[::k, ::k] < 34) | (borde < 48) | (pu < 95) | (rail < 40), "pu": pu, "n": n}


def busca(W, F, G, r):
    """El proyecto, probado en todo el mapa y en veinticuatro rumbos: gana donde menos tierra hay que mover, a mano de un pueblo pero sin caerle encima."""
    from .militar import _nucleo, abierta, empinada
    c, h, n = G["c"], G["h"] - G["h"].mean(), G["n"]; h2 = h * h; no8 = G["no"].astype(np.uint8); out = []; f2 = lambda A, K: cv2.filter2D(A, cv2.CV_64F, K, borderType=cv2.BORDER_REPLICATE); V = {"P": F["contorno"]}; pu = nd.uniform_filter(G["pu"], 9)
    for a in np.arange(0, 360, 15.) + r.uniform(0, 15):
        A, o = _nucleo(V, a, c, 12.); m = A.shape[0]
        if m >= n - 2: continue
        ok = cv2.filter2D(no8, cv2.CV_32F, A.astype(np.float32), borderType=cv2.BORDER_CONSTANT) < .5; ok[:m // 2] = ok[-(m // 2):] = False; ok[:, :m // 2] = ok[:, -(m // 2):] = False
        if not ok.any(): continue
        K = A / A.sum(); y, x = np.mgrid[:m, :m] - m // 2; x, y = x * c, y * c; x, y = x - (K * x).sum(), y - (K * y).sum(); R = rot(a + F["pistas"][0]["M"].g); u, v = x * R[0, 0] + y * R[1, 0], x * R[0, 1] + y * R[1, 1]; Vu, Vv, uv = (K * u * u).sum(), (K * v * v).sum(), (K * u * v).sum(); m0, mu, mv, m2 = f2(h, K), f2(h, K * u), f2(h, K * v), f2(h2, K); D = Vu * Vv - uv * uv; gu, gv = (Vv * mu - uv * mv) / D, (Vu * mv - uv * mu) / D; res = np.maximum(m2 - m0 ** 2 - gu * mu - gv * mv, 0); E = np.sqrt(res * .62 + np.maximum(np.abs(gu) - .009, 0) ** 2 * Vu + np.maximum(np.abs(gv) - .003, 0) ** 2 * Vv)
        s = np.where(ok, -E - np.clip((pu - 1500) / 1500, 0, 2) - 1.2 * np.clip((260 - pu) / 260, 0, 1) ** 2 + r.random((n, n)) * .25, -99.); of = -o
        for j in np.argsort(-s.ravel())[:40:8]:
            i, l = divmod(int(j), n)
            if s[i, l] > -90 and abierta(W, np.array([l * c, i * c]) + of, -rot(a)[:, 1], 46.) and (em := empinada(W, np.array([l * c, i * c]) + of, -rot(a)[:, 1], 46., float(m0[i, l] + G["h"].mean()))) < .34: out.append((float(s[i, l]) - 9. * max(0., em - .06), float(a), np.array([l * c, i * c]) + of, float(E[i, l])))
    return sorted(out, key=lambda t: -t[0])[:16]


def rasante(W, F, a, g):
    """Cota de la explanada a lo largo de la pista: la del terreno, alisada, sin pasar del 1 % ni cambiar de golpe."""
    M = F["pistas"][0]["M"]; R = rot(a); C, P = M.a(F["contorno"]), M.a(F["P"]); x = np.arange(C[:, 0].min() - 30, C[:, 0].max() + 31, 10.); z = np.arange(C[:, 1].min() + 4., C[:, 1].max(), 8.); D = np.zeros((len(z), len(x)), np.uint8); cv2.fillPoly(D, [np.rint((C - [x[0], z[0]]) / [10., 8.] * 16).astype(np.int32)], 1, cv2.LINE_8, 4); D = D.T > 0; X, Z = np.meshgrid(x, z, indexing="ij"); H = bil(W.H, g + M(np.c_[X.ravel(), Z.ravel()]) @ R.T).reshape(X.shape); s_ = D.sum(1); D_ = D | (s_[:, None] < 1); m = (H * D_).sum(1) / D_.sum(1); pe = np.maximum(s_, .02).astype(float); s = 11.; k = lambda q: nd.gaussian_filter1d(q, s, mode="nearest"); y = k(m * pe) / k(pe); lim = np.where((x > P[:, 0].min() - 20) & (x < P[:, 0].max() + 20), .006, .0095) * 10.
    for _ in range(60):
        d = np.diff(y); e = d - np.clip(d, -np.minimum(lim[1:], lim[:-1]), np.minimum(lim[1:], lim[:-1]))
        if np.abs(e).max() < .004: break
        y[1:] -= e / 2; y[:-1] += e / 2; y = nd.gaussian_filter1d(y, 1.2, mode="nearest")
    y = np.maximum(nd.gaussian_filter1d(y, 5., mode="nearest"), W.alto(3.2)); q = np.abs(H - y[:, None])[D]; return x, y, float(q.mean()), float(np.percentile(q, 96))


def nivela(W, F, a, g, x, y, talud=.52, R_=70.):
    """Explanada a cota de rasante, y desmontes y terraplenes que se pierden en la ladera."""
    from .militar import mancha
    p0 = F["pistas"][0]; o, v = g + rot(a) @ p0["M"].o, rot(a) @ p0["u"]; M = mancha(W, F["mundo"], 7.); l = 40. if F.get("entrada") == "zigzag" else 14.          # la antepuerta va a la cota de la explanada: los muros del zigzag no se plantan en el talud
    M |= mancha(W, g + np.array([[-11., 0.], [11., 0.], [11., -l], [-11., -l]]) @ rot(a).T, 1.) & (W.river_d > 17.) & (getattr(W, "rail_d", np.full(W.H.shape, 1e3)) > 15.); C = np.nonzero(M); lo = np.maximum(np.array([C[0].min(), C[1].min()]) - int(R_ / CELL), 0); hi = np.minimum(np.array([C[0].max(), C[1].max()]) + int(R_ / CELL) + 1, W.n); w = (slice(lo[0], hi[0]), slice(lo[1], hi[1])); m = M[w]; H = W.H[w].astype(float); Z, X = np.mgrid[w]; u = (X * CELL - o[0]) * v[0] + (Z * CELL - o[1]) * v[1]; P = np.interp(u, x, y); D = nd.distance_transform_edt(~m) * CELL; ab = np.interp(D, [0, 3, 13, 30, 48, R_ + 20], np.cumsum([0, .1, 10 * talud, 17 * (talud + .15), 18 * (talud + .6), (R_ - 28) * (talud + 2.)])); N = np.clip(H, P - ab, P + ab); N = np.where(m, P, N); q = N - H; q = np.where(D > 0, nd.gaussian_filter(q, 2.2) * smooth01(D / 7) + q * (1 - smooth01(D / 7)), q)
    f = np.where(m, 1., smooth01((W.river_d[w] - 8) / 9) * smooth01((getattr(W, "rail_d", np.full(W.H.shape, 1e3))[w] - 7) / 8) * smooth01((R_ - D) / 14)); q *= f; pega(W, w, H + q, "aeródromo"); return float(np.abs(q)[m].mean()), float(np.percentile(np.abs(q)[m], 97))


def decide(W, r):
    """Qué aeródromo pide este mapa: el que se haya pedido o el que dé su entorno y su tamaño. En las referencias, 16 de 18 mapas tienen pista."""
    if W.cfg.militar <= 0 and not getattr(W, "ensayo_red", False): return []
    q = str(getattr(W.cfg, "aeropuerto", "auto") or "auto"); km2 = float((W.H > 1).mean()) * (W.cfg.size / 1000) ** 2
    if q in ("no", "0"): return []
    if q != "auto": q = {"si": "aeródromo", "sí": "aeródromo", "base aérea": "base", "aerodromo": "aeródromo"}.get(q, q); i = CLASES.index(q) if q in CLASES else 1; return [CLASES[i], *CLASES[:i][::-1]]
    if W.cfg.militar <= 0 or km2 < 6 or r.random() > {"montana": .55, "urbano": .8, "artico": .75}.get(W.cfg.entorno, .72): return []
    p = np.array([.45, .4, .15] if km2 < 14 else [.25, .45, .3] if km2 < 40 else [.12, .4, .48]); i = int(r.choice(3, p=p / p.sum())); return [CLASES[i], *CLASES[:i][::-1]]


def trazar(W):
    """Decide si hay aeródromo, dibuja varias plantas distintas, le busca sitio a cada una y se queda con la que mejor se acomoda; solo entonces la viste y nivela el terreno. Va detrás de los pueblos y del ferrocarril, y delante de las carreteras."""
    from . import militar
    W.aero = None; W.reservas = getattr(W, "reservas", []); r = rng(W.cfg, "aeródromo"); C = decide(W, r)
    if not C: return
    if getattr(W, "mil", None) is None: militar.reparto(W)
    b = W.mil["bando"]; G = _malla(W); pedido = str(getattr(W.cfg, "aeropuerto", "auto") or "auto") not in ("auto",); T = []; lim = 13. if pedido else 9.5
    for cl in C:
        D = vuelo.COMPOSICIONES[cl]; n = list(D); orden = r.choice(n, len(n), False, p=np.array([D[q] for q in n]) / sum(D.values()))
        for j, comp in enumerate(orden[:4 if cl == C[0] else 3]):
            for i, l in enumerate(LARGOS[cl]):
                if l > W.cfg.size * .34: continue
                F = next((f for f in (traza(r, cl, b, l * r.uniform(.95, 1.05), str(comp)) for _ in range(7)) if f), None)
                if F is None: continue
                for s, a, g, E in busca(W, F, G, r)[:10]: x, y, me, pe = rasante(W, F, a, g); T.append((pe + 1.6 * me + .8 * i + .9 * j + (0. if cl == C[0] else 12. if pedido else 4.), len(T), F, a, g, x, y, me, pe))
                if T and min(T)[8] < 5.5: break
            if T and min(T)[8] < 5.5: break
        if T and min(T)[8] < lim: break
    mejor = None; malos = []
    for q in sorted(T):
        if q[8] > lim + 1.5 or any(q[2] is f for f in malos): continue
        if any(viste(r, q[2]) for _ in range(5)): mejor = q; break
        malos.append(q[2])
        if len(malos) > 4: break
    if mejor is None: W.log["aeródromo"] = "el relieve no lo admite"; return
    _, _, F, a, g, x, y, me, pe = mejor; R = rot(a); F.update(a=float(a), g=np.asarray(g, float), d=-R[:, 1], mundo=g + F["contorno"] @ R.T); mv = nivela(W, F, a, F["g"], x, y); registra(W, F, a, g, mv, 46., "aeródromo"); W.aero = F; F.pop("suelto", None); W.log["aeródromo"] = {"clase": F["tipo_aero"], "planta": F["comp"], "servicios": F["planta"], "pista": round(F["largo"]), "ancho": F["w"], "firme": F["pista_de"], "refugios": len(F["sitios"]), "calles": round(sum(np.linalg.norm(np.diff(v["Q"], axis=0), axis=1).sum() for v in F["viales"])), "desmonte": F["desmonte"], "máx": round(mv[1], 1), "rumbo": round((a + F["pistas"][0]["M"].g + 90) % 180), "bando": b}


def registra(W, F, a, g, mv, recta, tipo):
    """Deja la ficha de una gran instalación lista para el mapa: rumbo, puerta, contornos y su firma. A partir de aquí ese suelo es suyo."""
    R = rot(a); g = np.asarray(g, float); l = 38. if F["entrada"] == "zigzag" else 15.; C = bases.separa(F["contorno"], 2.); F.update(kind=tipo, a=float(a), g=g, d=-R[:, 1], mundo=g + F["contorno"] @ R.T, todo=g + np.vstack([C[:1], [[-13., -2.], [-13., -l], [13., -l], [13., -2.]], C[1:]]) @ R.T, area=area_(F["contorno"]), desmonte=round(mv[0], 2), vista=0., recta=recta); F["huella"] = critica.huella(critica.de_obra(F["obra"], F["zona"])); F["rendijas"] = F["obra"].rendijas(); W.reservas.append(F)


def reserva(W, net):
    """La red ya no puede entrar: las rodea y solo llega por la puerta."""
    from .militar import cierra, suelo_propio, veta
    for F in getattr(W, "reservas", []): cierra(net, F["todo"], 18., F["g"], F["d"], F["recta"]) if F["recta"] else cierra(net, F["todo"], 18.)
    for F in getattr(W, "reservas", []):
        if F.get("kind") == "isla fortificada": k = int(net.c / CELL); net.extra[suelo_propio(W, F, 12.)[::k, ::k][:net.h.shape[0], :net.h.shape[1]]] += 900.
    if getattr(W, "reservas", None): W.pois = []; veta(W)


def _llega(W, net, F):
    """Busca el camino hasta la barrera de una gran instalación: (vía o nada, por qué no)."""
    from . import militar
    a, g, d = F["a"], F["g"], F["d"]; Q = bases.camino(F); suyas = W.reservas; W.reservas = [q for q in suyas if q is not F]; militar.veta(W); L = None; no = []          # solo para ella se levanta la barrera
    for cls in ("asfalto", "tierra") if F.get("tipo_aero") != "pista" else ("tierra",):
        L = militar.acceso(W, net, g, d, F["recta"], cls, F["kind"], (g + Q @ rot(a).T)[::-1] if F["entrada"] == "zigzag" else None, militar.mancha(W, F["mundo"]), no)
        if L is not None: break
    W.reservas = suyas; return L, no


def repesca(W, net):
    """Con los caminos del campo ya trazados, segunda oportunidad para la instalación a la que no se llegaba."""
    from . import militar
    P = [P for P in W.pois if P["kind"] in militar.GRANDES and P["road"] is None and P["F"].get("recta")]
    for q in P:
        O = W.pois; W.pois = [p for p in O if p is not q]; L, no = _llega(W, net, q["F"]); W.pois = O; militar.veta(W)
        if L is not None: q["road"] = L; W.log["sin_camino"].pop(next((i for i, (k, _) in enumerate(W.log["sin_camino"]) if k == q["kind"]), 0))
    if P and not W.log.get("sin_camino"): W.log.pop("sin_camino", None)


def conecta(W, net):
    """La carretera de acceso de cada gran instalación, hasta su barrera. A la isla no llega ninguna."""
    from . import militar
    for F in list(getattr(W, "reservas", [])):
        a, g, d = F["a"], F["g"], F["d"]; L = None
        if F["recta"]:
            W.cabos.append((g, 6.)); W.llanos.append((g, 36. if F["entrada"] == "zigzag" else 10.)); L, no = _llega(W, net, F)
            if L is None: W.log["sin_camino"] = W.log.get("sin_camino", []) + [(F["kind"], no)]
        if F["bando"] != "civil": W.mil["bases"].append(F)
        W.pois.append({"kind": F["kind"], "p": np.array(g, float), "dir": -d, "road": L, "F": F, "claro": 14.}); militar.veta(W)


def viales(W):
    """Las calles de dentro de cada instalación, en el mapa y como carreteras de verdad. Van las últimas: nadie las mueve, las corta ni se empalma a ellas."""
    from .core import CIVILES, Line
    for P in W.pois:
        F = P.get("F")
        if not F or not F.get("viales"): continue
        R = rot(F["a"]); W.log["calles_libradas"] = W.log.get("calles_libradas", 0) + _libra(F, () if P["kind"] not in CIVILES else ("cerca", "tabique", "poste", "fin", "hoja"))          # en una factoría las cercas ya van con sus pasos medidos: quitarles un paño dejaría una rendija
        for v in F["viales"]:
            p = resample(F["g"] + np.asarray(v["Q"]) @ R.T, 5.)
            if len(p) < 2: continue
            L = Line(v["kind"], p, tag="interior"); L.interior = True; L.h = np.asarray(bil(W.H, p), float); L.x = []; L.bridge = np.zeros(len(p), bool); W.roads.append(L)


def pinta(W, P):
    """Baja al mapa lo que no es una pieza: pavimentos y líneas, y los números que manda el rumbo."""
    F = P["F"]; R, g, a = rot(F["a"]), F["g"], F["a"]; W.pavimento = getattr(W, "pavimento", []); al = lambda q: g + np.asarray(q, float) @ R.T; O = F["obra"]
    for n, q, w in F["pav"]:
        if n != "tierra": W.pavimento.append((n, al(q), w))
    for n, q in F["líneas"]: W.pavimento.append((n, al(q), None))
    for M, x, d, sc in F["números"]:
        n = int(round(((a + M.g + (90. if d > 0 else 270.)) % 360) / 10)) or 36
        for c, o in zip(f"{n:02d}", (-1.25, 1.25)): O.pon(f"Runway_Num{c}", *M(x, -d * o * sc), M.g + 90. * d, sc, centro=True, cubre=True, dy=.035, tag="señal")
