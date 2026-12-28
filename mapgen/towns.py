"""Núcleos, casas, anexos e industria: qué edificio va dónde y qué solar le toca. Los solares se trazan en lots.py y se visten en decor.py."""
import cv2
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

from . import aceras, caracter, decor as D, encuentros, guerra, lots, vivo
from .core import CELL, azar, bil, has, near, pf, rifa, rng, suerte, tangents
from .network import rural
from .lots import reasienta, recimenta, portones, separator, solares, trace
from .campo import barns, hamlets, mills
from .identidad import assign, fence, houses
from .poblados import FORMA, cerca, coherencia
from .site import REAL, Site, bear
from .solid import EDIFICIO, OBJETO, box, foot, quad, rot

VILLAGE = ["House_Village_E_1I01", "House_Village_E_1I01_beige", "House_Village_E_1I02", "House_Village_E_1I02_white", "House_Village_E_1I03", "House_Village_E_1I03_yellow", "House_Village_E_1I05s", "House_Village_E_1I05t", "House_Village_E_1I06",
           "House_Village_E_1I06_brown", "House_Village_E_1I08t", "House_Village_E_1L02t", "House_Village_E_1L03t", "House_Wooden_E_1I01", "House_Wooden_E_1I02", "House_Village_E_1I04sr", "House_Mountain_E_1I01_short"]
TOWN = ["House_Town_E_2I01", "House_Town_E_2I01_orange", "House_Town_E_2I02", "House_Town_E_2I02_v2", "House_Town_E_2I03", "House_Town_E_2I03_v2", "House_Prefab_2I02t", "House_Prefab_2I01t", "Villa_E_2I01"]
BLOCK = ["ApartmentBuilding_USSR_3I01", "ApartmentPrefab_USSR_5I01_gray"]
SERVICIOS = {"mayor": ["Church_01_yellow_nocellar", "ShopModern_E_01", "PubVillage_E_2L01_V1", "MunicipalOffice_E_01", "FireStation_E_01"], "medio": ["ChurchSmall_E_01", "PubVillage_E_1L01", "ShopHouse_E_2I01t_foodstore"], "menor": ["Chapel_01_white"]}          # núcleos de 60, 26 y menos edificios
GEMELOS = [("Church_01_yellow_nocellar", "Church_01_blue_nocellar", "Church_01_white"), ("ChurchSmall_E_01", "ChurchSmall_E_01_weathered"), ("Chapel_01_white", "Chapel_01_yellow", "Chapel_01_pink"), ("ShopHouse_E_2I01t_foodstore", "ShopHouse_E_2I01t_drugstore", "ShopHouse_E_2I01t_householdwares", "ShopHouse_E_2I01t_clothesstore", "ShopHouse_E_2I01t_shoestore"),
           ("PubVillage_E_2L01_V1", "PubVillage_E_2L01_V2", "PubVillage_E_2L01_V3_UCeperu", "PubVillage_E_2L01_V4_UGrocha", "PubVillage_E_2L01_V5_Mortonka", "PubVillage_E_2L01_V6_Upirata", "PubVillage_E_2L01_V7_Kamzik", "PubVillage_E_2L01_V8_ProgresBar"), ("ShopModern_E_01", "ShopModern_USSR_01_shop", "ShopModern_USSR_01_cafe"), ("MunicipalOffice_E_01", "MunicipalOffice_E_01_beige"), ("FireStation_E_01", "FireStation_E_01_white")]          # el mismo edificio con otra cara
GEMELO = {n: [x for x in g if has(x)] for g in GEMELOS for n in g if has(n)}; COMERCIO = [n for n in GEMELOS[3] if has(n)]; TABERNA = [n for n in GEMELOS[4] if has(n)]
NAVES = ["Warehouse_01", "Workshop_02_grey", "Office_E_01", "Workshop_02", "FactoryHall_E_01"]
MEZCLA = {"bloque": .10, "alta": 0., "grande": 60}          # parte de bloques y de casa alta en el centro, y tamaño desde el que aparecen
ANNEX = [("Garage_E_01", 3), ("Shed_01", 3), ("Shed_02_square", 2), ("Shed_02_line", 2), ("Shed_03", 2), ("Shed_02_big_V1", 2), ("Shed_03_wide", 1), ("Shed_02_small", 1), ("Greenhouse_01", 1.5), ("Shed_06_grey", .5), ("Shed_06_red", .5)]


def face(name, bearing):
    """Giro para que la fachada principal deducida mire hacia el rumbo dado."""
    f = pf(name).get("frente") or next((pf(x).get("frente") for x in GEMELO.get(name, ()) if pf(x).get("frente")), None); return (bearing - (f[0] if f else 0)) % 360


def extent(name, yaw, t):
    """Semiancho paralelo y semifondo perpendicular a la dirección t, y desplazamiento del centro."""
    q = quad(foot(name, 0, 0, yaw)); c = q.mean(0); n = np.array([-t[1], t[0]]); return np.ptp(q @ t) / 2, np.ptp(q @ n) / 2, c


def sitio(L, i):
    """El punto del eje que toca a un índice con decimales: la seña de un solar. Depende de dónde está, no de dónde empieza la calle."""
    a = int(i); return L.p[a] + (L.p[min(a + 1, len(L.p) - 1)] - L.p[a]) * (i - a)


def street_house(S, L, i, side, name, setback, r, loose=.12, **kw):
    a = int(i); T_ = tangents(L.p); t = T_[a] + (T_[min(a + 1, len(T_) - 1)] - T_[a]) * (i - a); t = t / np.linalg.norm(t); o = L.p[a] + (L.p[min(a + 1, len(L.p) - 1)] - L.p[a]) * (i - a); n = np.array([-t[1], t[0]]) * side; yaw = face(name, bear(-n)); yaw += r.uniform(-30, 30) if r.random() < loose else r.normal(0, .5 if loose < .05 else 1.4); hw, hd, c = extent(name, yaw, t); p = o + n * (S.half(L) + setback + hd) - c
    return (p, yaw, hw, hd, t, n) if S.free(name, *p, yaw, **kw) else None


def distinta(pal, p, vistas, r):
    """Una casa de la paleta que no sea la de al lado: las tres últimas de la acera salen mucho menos."""
    q = p * np.array([.12 if n in vistas[-3:] else 1. for n in pal]); return str(pal[rifa(q, r.random(len(pal)))])


def unit(S, b, n, t, L=None, **kw):
    """Registra un edificio con derecho a solar propio."""
    f = b["f"]; yaw = b["yaw"]; k = np.argmax([f[2:4] @ n, -f[2:4] @ n, np.array([-f[3], f[2]]) @ n, -np.array([-f[3], f[2]]) @ n]); e2 = [f[2:4], -f[2:4], np.array([-f[3], f[2]]), -np.array([-f[3], f[2]])][k]; e1 = np.array([e2[1], -e2[0]]); hw, hd = (f[5], f[4]) if k < 2 else (f[4], f[5]); u = {"builds": [b], "boxes": [f], "c": f[:2].copy(), "e1": e1, "e2": e2, "hw": hw, "hd": hd, "yaw": bear(e2), "nuc": b["nuc"], "via": next((i for i, q in enumerate(S.W.roads) if q is L), -1), **kw}
    S.units.append(u); return u


def apart(S, u, f, gap=.7):
    """¿Seguiría habiendo una recta limpia entre este solar y todos sus vecinos si se añade la huella f?"""
    if not hasattr(S, "ut") or S.utn != len(S.units): S.ut = cKDTree(np.array([q["c"] for q in S.units])); S.utn = len(S.units)
    return all(S.units[j] is u or separator([*u["boxes"], f], S.units[j]["boxes"])[0] > gap for j in S.ut.query_ball_point(u["c"], 75))


def annex(S, u, k, p=.56, kinds=ANNEX):
    r = S.r
    if r.random() > p: return
    nm = [a for a, _ in kinds]; w = np.array([a for _, a in kinds], float)
    for _ in range(12):
        a = str(r.choice(nm, p=w / w.sum())); yaw = face(a, bear(-u["e2"])) + r.choice([0, 0, 90, 180]) + r.normal(0, 1.2); hw, hd, c = extent(a, yaw, u["e1"]); s = r.random() < .5; x = r.choice([-1, 1]) * (u["hw"] + hw + r.uniform(2.2, 7)) if s else r.uniform(-1, 1) * u["hw"]; z = r.uniform(-.3, .6) * u["hd"] if s else u["hd"] + hd + r.uniform(3.5, 10); q = u["c"] + u["e1"] * x + u["e2"] * z - c; f = foot(a, *q, yaw)
        if S.free(a, *q, yaw, m=.9) and bil(S.edge, u["c"] + (q + c - u["c"]) * np.linspace(0, 1, 24)[:, None]).min() > .9 and apart(S, u, f): b = S.put(a, *q, yaw, "anexo", k, m=.5); u["builds"].append(b); u["boxes"].append(b["f"]); return b


def nucleus(S, k, N):
    W, r = S.W, S.dado("pueblo", N["p"]); Fo = caracter.forma(N, FORMA[N["forma"]]); size = N["size"]; big = size >= 40; pal = houses(N, r, VILLAGE, 7) + list(r.choice(TOWN, 5, False)) if big else houses(N, r, VILLAGE, min(9, 4 + size // 5)) + list(r.choice(TOWN, 1)); c = N["p"]; target = size * (.6 + .4 * N.get("denso", 0.)); done = 0; pp = caracter.estrechas(pal, N.get("prieto", 1.), r, lambda n: 2 * extent(n, face(n, 0.), np.array([1., 0.]))[0])
    main = [L for L in W.roads if L.kind in ("asfalto", "tierra", "calle")]; J = np.array([L.p[e] for L in W.roads if not rural(L) for e in (0, -1)] or [L.p[e] for L in W.roads for e in (0, -1)]); hub = J[np.argmin(np.linalg.norm(J - c, axis=1))]; N["hub"] = hub
    if size >= 20:                                             # aceras en el centro, a los dos lados de la vía asfaltada
        for L in main:
            if L.kind == "asfalto": L.acera = getattr(L, "acera", np.zeros(len(L.p), bool)) | (np.linalg.norm(L.p - hub, axis=1) < N["r"] * (.75 if big else .5))
    from .espacios import reserva
    from .places import square
    S.dado("plaza", c); square(S, k, N); S.dado("sitios públicos", c); reserva(S, k, N); heart = N.get("plaza_en", hub)            # iglesia, bar, tienda y ayuntamiento dan a la plaza
    serv = SERVICIOS["mayor"] if size >= 60 else SERVICIOS["medio"] if size >= 26 else SERVICIOS["medio"][:1] if size >= 22 else SERVICIOS["menor"][:1]
    r = S.dado("rótulos", c); usados = set()
    def cara(n):                                               # cada pueblo tiene su iglesia, su taberna y su tienda: el modelo es el mismo; la fachada y el rótulo, no
        G = [x for x in GEMELO.get(n, (n,)) if x not in usados] or [n]; x = str(r.choice(G)); usados.add(x); return x
    serv = [cara(n) for n in serv]
    if size >= 40 and "ShopHouse_E_2I01t_foodstore" in SERVICIOS["medio"] and COMERCIO: serv += [cara(COMERCIO[0]) for _ in range(1 + (size >= 60) + int(size >= 90) + int(r.random() < .4))] + [cara(TABERNA[0])] * bool(size >= 80 and TABERNA) + [x for x in ("MunicipalOffice_E_01_school", "RecreationCenter_USSR_01") if has(x) and size >= 75 and r.random() < .6]          # la villa que crece tiene calle de tiendas, escuela y casa de cultura
    Q = [(np.linalg.norm(L.p[i] - heart), L, i, s) for L in [L for L in main if not rural(L)] or main for i in np.nonzero(np.linalg.norm(L.p - c, axis=1) < N["r"] * .8)[0] if 2 < i < len(L.p) - 2 for s in (-1, 1)]
    D_, Z_ = np.array([q[0] for q in Q]), np.array([q[1].p[q[2]] + q[3] * .5 for q in Q]).reshape(-1, 2)
    for n in serv:
        r = S.dado("servicio " + n, c)
        for d, L, i, s in [Q[j] for j in np.argsort(D_ * (.6 + suerte(Z_, r)))[:260]]:
            r = S.dado("servicio " + n, L.p[i], s); h = street_house(S, L, i, s, n, r.uniform(6, 11), r, 0, m=3., slope=9)
            if h: b = S.put(n, *h[0], h[1], "servicios", k); unit(S, b, h[5], h[4], L, oficio="servicio"); break
    hay = Counter(); cupo = lambda q: hay[q] >= max(4, .05 * target)          # en la ciudad densa, ningún bloque pasa de una de cada veinte casas
    centro = lambda L: L.p[np.argmin(np.linalg.norm(L.p - c, axis=1))]          # por dónde pasa la calle más cerca del centro: su nombre, le recorten o no los cabos
    for R in (*caracter.corro(N), N["r"], N["r"] * 1.35, N["r"] * 1.8):
        A = [(L, s) for L in main for s in (-1, 1) if (np.linalg.norm(L.p - c, axis=1) < R).sum() > 4]; A.sort(key=lambda t: np.linalg.norm(t[0].p - hub, axis=1).min() + azar(W.cfg, "turno", centro(t[0]), t[1], R).uniform(0, R * .5 * min(N.get("prieto", 1.), 1.)) - (R if t[0].tag == "ribera" or getattr(t[0], "ribera", False) else 0) + 9. * R * rural(t[0]))          # el frente del río se edifica primero y los caminos de labor, al final: que llegue uno más no cambia las casas de las calles
        for L, s in A:
            r = S.dado("acera de casas", centro(L), s); vistas = []; cola = None; veda = -1.; i = 3 + int(r.integers(0, 4)); base = max(r.uniform(*Fo.ret) - (1. if L.kind == "calle" and Fo.ret[0] > 3 else 0), 1. if L.kind == "calle" else 2.2)
            while i < len(L.p) - 3 and done < target:
                if np.linalg.norm(L.p[int(i)] - c) > R: i += 1; continue
                r = S.dado("casa", sitio(L, i), s)          # la casa sale del punto donde cae, no de las anteriores: si algo ocupa un hueco, la fila vuelve a su sitio a las pocas casas
                if cola: name = cola[0] if i - cola[1] < 5 else None
                if cola and name is None: veda, i, cola = i, cola[1] + (1 / 3 if Fo.fino else 1), None; continue          # no cupo: se vuelve atrás y ese tramo es de casas
                if cola: pass
                elif not vistas or r.random() > .28: dc = np.linalg.norm(L.p[int(i)] - hub) / N["r"]; name = (distinta(BLOCK, np.array([1e-9 if cupo(q) else 1. for q in BLOCK]), vistas, r) if N.get("denso") else str(r.choice(BLOCK))) if big and size > MEZCLA["grande"] and r.random() < MEZCLA["bloque"] and i >= veda else str(r.choice(TOWN)) if MEZCLA["alta"] and big and r.random() < MEZCLA["alta"] * (1.3 - dc) else distinta(pal, pp, vistas, r)
                else: name = vistas[-1]
                if not cola and name not in BLOCK and not guerra.derruida(name) and (x_ := guerra.hundida(W, name, L.p[int(i)], r)): name = x_
                h = street_house(S, L, i, s, name, base + (r.choice([0., 0., .35, .8]) if Fo.fino else abs(r.normal(0, 1.5))), r, Fo.suelto, m=Fo.m, slope=Fo.cuesta)
                if h is None and name in BLOCK and i >= veda and (MEZCLA["bloque"] >= .26 or MEZCLA.get("busca")):          # en la ciudad, y donde los bloques son estrechos («busca»), un bloque casi nunca cabe a la primera: se le busca sitio en los metros siguientes, a él o a otro más estrecho, antes de renunciar
                    if cola is None: cola = (name, i)
                    ancho = lambda q: extent(q, face(q, 0.), np.array([1., 0.]))[0]; otro = [q for q in dict.fromkeys(BLOCK) if ancho(q) < ancho(name) - .5 and not (N.get("denso") and (q in vistas[-3:] or cupo(q)))]
                    if otro and i - cola[1] >= 2: name = str(r.choice(otro)); h = street_house(S, L, i, s, name, base + 1., r, 0., m=Fo.m, slope=Fo.cuesta)
                if h is None: i += 1 / 3 if Fo.fino else 1; continue
                cola = None; hay[name] += 1; p, yaw, hw, hd, t, n = h; caida = guerra.derruida(name); b = S.put(name, *p, yaw, "ruina" if caida else "vivienda", k, m=.3 if Fo.fino and Fo.m < 1. else 1.); caida or unit(S, b, n, t, L, oficio="bloque" if name in BLOCK else ""); done += 1; caida or vistas.append(name); gap = max(Fo.hueco[2], r.lognormal(np.log(Fo.hueco[0]), Fo.hueco[1])); caida or S.units[-1].update(forma=N["forma"]); st = (2 * hw + min(gap, 60)) / 5
                if Fo.fino and r.random() < .13: st += r.uniform(.5, 1.7)          # de vez en cuando, un callejón o el portón de un corral
                i = round((i + max(1., st)) * 3) / 3 if Fo.fino else i + max(2, int(st))          # por tercios de tramo
        if done >= target: break
    if caracter.corro(N): rellena(S, k, N, Fo, pal, main, int(target * 1.15) - done)


def rellena(S, k, N, Fo, pal, main, faltan):
    """En un pueblo apretado, el solar que quedó entre dos casas se edifica: la casa más ancha que quepa, de las estrechas de la paleta."""
    c = N["p"]; an = {n: 2 * extent(n, face(n, 0.), np.array([1., 0.]))[0] for n in dict.fromkeys(pal)}; chicas = sorted(an, key=an.get)[:5][::-1]; vistas = []; hechas = 0
    P = sorted(((float(np.linalg.norm(L.p[i] - c)), s, q, i) for q, L in enumerate(main) for i in range(2, len(L.p) - 2) for s in (-1, 1) if np.linalg.norm(L.p[i] - c) < N["r"]))
    for _, s, q, i in P:
        if hechas >= faltan: break
        L = main[q]; r = S.dado("hueco", L.p[i], s); ret = max(r.uniform(*Fo.ret), 1. if L.kind == "calle" else 2.2)
        for n in sorted(chicas, key=lambda n: n in vistas[-3:]):
            h = next((h for e in (0., .33, .66) if (h := street_house(S, L, i + e, s, n, ret, r, 0., m=Fo.m, slope=Fo.cuesta))), None)
            if h is None: continue
            p, yaw, hw, hd, t, m_ = h; b = S.put(n, *p, yaw, "vivienda", k, m=.3 if Fo.fino and Fo.m < 1. else 1.); unit(S, b, m_, t, L, oficio=""); S.units[-1]["forma"] = N["forma"]; vistas.append(n); hechas += 1; break
    N["relleno"] = hechas


def households(S):
    """Anexo, oficio y estilo de cerca de cada casa. Los vecinos comparten afición por los mismos cercados."""
    W = S.W; coast = lambda p: near(W.sea_d, p)[0] < 260
    for u in [q for q in S.units if q["oficio"] in ("", "bloque", "servicio")]:
        r = S.dado("hogar", u["c"])
        if u["oficio"] == "bloque": annex(S, u, u["nuc"], .7, [("Garage_E_01", 3), ("Shed_02_line", 1)]); continue
        if u["oficio"] == "servicio": continue
        N = W.nuclei[u["nuc"]] if u["nuc"] >= 0 else None; w = {**PESO_}; w = {k: v * (N["id"]["oficios"].get(k, 1.) if N else {"criador": 3., "hortelano": 2.2, "leñador": 1.8, "apicultor": 2., "familia": .7, "de obras": .4}.get(k, 1.)) for k, v in w.items()}; w["pescador"] = max(w["pescador"], 1.6) * (3.2 if N and N["id"]["papel"] == "marinero" else 1.) if coast(u["c"]) else 0.; k = list(w); q = np.array([w[a] for a in k]); u["oficio"] = str(r.choice(k, p=q / q.sum())); f = D.CERCAS[u["oficio"]].split(); fe = (lambda: fence(N, u, f, r, N["hub"], N["r"])) if N else (lambda: str(r.choice([*RURAL, *f]))); Fo = FORMA[u.get("forma", "calle")]; cerca(Fo, u, N, r, fe, lots.STYLE); a = annex(S, u, u["nuc"], Fo.anexo) if N else None
        if not N and u.get("campo"): barns(S, u, r)
        if a and r.random() < .15: annex(S, u, u["nuc"], 1.)
        r = S.dado("solar", u["c"]); u["rect"] = tuple(m + r.uniform(*Fo.solar[0]) for m in (u["hw"], u["hw"])) + (u["hd"] + 60, u["hd"] + r.uniform(*Fo.solar[1]))
        if u.get("campo"): u["rect"] = tuple(m + r.uniform(8, 21) for m in (u["hw"], u["hw"])) + (u["hd"] + 60, u["hd"] + r.uniform(16, 38))
        for f in u["boxes"][1:]:                               # el solar abarca siempre los anexos
            q = quad(f) - u["c"]; x, z = q @ u["e1"], q @ u["e2"]; l_, r_, a_, b_ = u["rect"]; u["rect"] = (max(l_, -x.min() + 2.5), max(r_, x.max() + 2.5), a_, max(b_, z.max() + 2.5))
    for u in S.units:
        if u["oficio"] == "conjunto": u["rect"] = (u["hw"] + 5, u["hw"] + 5, u["hd"] + 60, u["hd"] + 4); u.update(frente=None, lado=None, fondo=None, abierto=True)
        if u["oficio"] == "servicio": u["rect"] = (u["hw"] + 6, u["hw"] + 6, u["hd"] + 60, u["hd"] + 9); u.update(frente=None, lado=None, fondo=None, abierto=True)
        elif u["oficio"] == "bloque": u["rect"] = (u["hw"] + 14, u["hw"] + 14, u["hd"] + 60, u["hd"] + 24); u.update(frente=None, lado=None, fondo=None, abierto=True)


PESO_ = D.PESO
RURAL = ["piedra", "piedra", "palos", "madera"]          # con qué se cierra una casa de campo, además de lo propio de su oficio


def industry(S):
    """Naves junto al asfalto. Que estén en las afueras no es una regla medida; aquí es una elección."""
    W = S.W
    for k in np.argsort([-n["size"] for n in W.nuclei])[:3]:
        N = W.nuclei[k]; A = [L for L in W.roads if L.kind in ("asfalto", "tierra")]
        for n in NAVES[: 2 + N["size"] // 18]:
            C = [(L, i, s) for L in A for i in np.nonzero(np.abs(np.linalg.norm(L.p - N["p"], axis=1) - N["r"]) < 95)[0] if 2 < i < len(L.p) - 2 for s in (-1, 1)]; r = azar(W.cfg, "nave " + n, N["p"])
            for j in np.argsort(suerte([L.p[i] + s * .5 for L, i, s in C], r))[:160]:
                L, i, s = C[j]; r = S.dado("nave " + n, L.p[i], s); h = street_house(S, L, i, s, n, r.uniform(12, 18), r, 0, m=6., slope=9)
                if not h: continue
                b = S.put(n, *h[0], h[1], "industrial", k); u = unit(S, b, h[5], h[4], L, oficio="oficina" if "Office" in n else "industria", paso=8.3); u["rect"] = (u["hw"] + r.uniform(9, 17), u["hw"] + r.uniform(9, 17), u["hd"] + 60, u["hd"] + r.uniform(14, 24)); st = str(r.choice(["hormigón", "industrial", "industrial"])); u.update(frente="industrial", lado=st, fondo=st); annex(S, u, k, .6, [("PortableCabin_E_01_beige", 2), ("Garage_E_01", 1), ("Shed_03_wide", 1)]); break


def build(W):
    from . import costa, detail, electrica, ferro, places, relieve, ribera, street, terrazas
    from . import militar, presa
    S = Site(W); W.mil_d = militar.lejos(W); W.wear = []; W.plots = []; W.rd = rng(W.cfg, "detalle"); from scipy import ndimage as nd; W.sea_d = nd.distance_transform_edt(W.H > .1) * 2.; W.keep_d = np.full(W.H.shape, 99., np.float32)
    detail.bridges(W); [S.sol.add(foot(n, x, z, y), EDIFICIO) for n, x, z, y, h in W.bridges]; [S.mark(quad(foot(n, x, z, y), 2)) for n, x, z, y, h in W.bridges]
    ferro.explanar(W, True); ferro.rampas(W) if W.via else None; ferro.tender(S); ribera.quays(S); presa.viste(S); costa.desembarcos(S); places.pois(S)
    W.keep_d = np.minimum(W.keep_d, nd.distance_transform_edt(~militar.huellas(W, 2.)) * CELL).astype(np.float32)
    assign(S)
    for k in np.argsort([-n["size"] for n in W.nuclei]): nucleus(S, int(k), W.nuclei[k]); vivo.paso()
    industry(S); places.civic(S); mills(S); hamlets(S); street.surface(W); street.alleys(S); encuentros.recorta(W, S.half); households(S)
    for k, N in enumerate(W.nuclei): N["built"] = sum(b["nuc"] == k for b in W.buildings)
    S.soften(); detail.signs(W); detail.lamps(W); detail.poles(W); electrica.tiende(W)
    solares(S, S.units); coherencia(S.units, S.dado); portones(S, S.units); aceras.plan(S); aceras.bench(S); relieve.carve(S); terrazas.repasa(S); [S.mark(u["P"]) for u in S.units if len(u["P"]) > 2]; relieve.walls(S); relieve.tiende_taludes(S); ribera.dress(S); aceras.lay(S); trace(S, S.units)
    W.built = np.zeros_like(S.occ); [cv2.fillPoly(W.built, [np.rint(quad(b["f"], .8) / CELL).astype(np.int32)], 1) for b in W.buildings]          # lo pisado nace de las paredes, no de la parcela entera
    for u in S.units:
        if len(u["P"]) > 2: S.mark(u["P"])
        u["d0"] = 0
    for u in S.units:
        u["d0"] = len(W.items.get("Detalle", []))
        if len(u["P"]) < 3: continue
        S.dado("parcela", u["c"])          # cada solar se viste con su propio dado: lo que haya en él no depende de cuántos se vistieron antes
        if u["oficio"] in D.OFICIOS: D.lot(S, u)
        else: places.dress(S, u)
    S.tema = "calle"; street.furniture(S); S.tema = "monte"; places.finish(S); guerra.grado(W) > 0 and (guerra.cascotes(S), guerra.quemados(S)); caracter.fronda(S); S.clear(("Plantas", "Rocas", "Arbustos", "Árboles"))
    reasienta(W); recimenta(W)
    W.river_d = W.agua_d; W.occ = S.occ > 0; n = len(W.buildings); t = [b["type"] for b in W.buildings]; W.log["surtido"] = W.surtido.resumen() if getattr(W, "surtido", None) else {}; W.surtido = None; W.log["edificios"] = n; W.log["edificios_km2"] = round(n / (W.land.mean() * (W.cfg.size / 1000) ** 2), 1); W.log["mezcla"] = {k: round(t.count(k) / n, 2) for k in sorted(set(t))}; W.log["núcleos"] = [f"{n['built']}/{n['size']}" for n in W.nuclei]; W.log["solares"] = [len(S.units), sum(bool(u.get("mal")) for u in S.units)]; W.log["no_caben"] = dict(sorted(S.fail.items(), key=lambda t: -t[1])[:12])
    return W
