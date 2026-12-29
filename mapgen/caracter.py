"""El carácter de la comarca: qué clase de poblamiento tiene el mapa, por encima del entorno y de la variante.

Las 18 referencias medidas con la misma vara (casas de pueblo, círculos de una hectárea) van de 4 a 23 casas y de 6 a 180 árboles por hectárea, con el
vecino a 10–33 m y el núcleo mayor entre 10 y 700 casas. Un solo juego de valores medios da siempre el mismo pueblo; aquí cada semilla saca un perfil, y
«equilibrada», la más corriente, también se mueve dentro de su margen. No es una norma: es el abanico."""
import dataclasses

import numpy as np

from .core import CELL, near, rng

# peso: lo frecuente que es. cfg: factor sobre lo que dice el entorno (o suma, en «más»). prieto: separación entre vecinos, del núcleo mayor y del resto (1 = la de su forma).
# verde: árboles por hectárea dentro del pueblo. vida: plazas, parques y mercados. formas: factor sobre los pesos de cada trazado. orla: cuánto se aparta el bosque de las casas (1 = del todo)
CARACTER = {
    "equilibrada": {"peso": 3., "prieto": ((.72, 1.1), (.78, 1.25)), "verde": (18, 48), "vida": (.9, 1.25)},
    "ciudad": {"peso": 1.3, "cfg": {"biggest": (1.7, 2.3), "rank_exp": (1.2, 1.45), "nuclei_km2": (.75, .95), "scattered": (.7, .95), "forest": (.75, .95), "ways": (1.02, 1.12)}, "prieto": ((.34, .55), (.6, 1.)), "verde": (10, 30), "vida": (1.4, 1.9), "formas": {"malla": 1.8, "apiñado": 1.6, "calle": 1.2, "disperso": .1, "aldea": .3}, "bloques": True},
    "villas": {"peso": 1.3, "cfg": {"biggest": (.8, 1.05), "rank_exp": (.62, .75), "nuclei_km2": (.6, .8), "scattered": (.25, .45)}, "prieto": ((.32, .55), (.34, .62)), "verde": (12, 40), "vida": (1.2, 1.6), "formas": {"apiñado": 2.4, "escalonado": 1.6, "disperso": .05, "aldea": .3}},
    "frondosa": {"peso": 1.3, "cfg": {"forest": (1.25, 1.55), "crops": (.6, .85), "scattered": (.7, 1.)}, "más": {"forest": (.03, .08)}, "prieto": ((.8, 1.2), (.85, 1.35)), "verde": (70, 125), "vida": (.9, 1.3), "formas": {"aldea": 1.6, "disperso": 1.4, "malla": .5}, "orla": .3},
    "caseríos": {"peso": 1., "cfg": {"biggest": (.45, .65), "nuclei_km2": (.7, .95), "scattered": (1.5, 2.), "plots": (1.1, 1.4)}, "prieto": ((1., 1.4), (1.1, 1.6)), "verde": (30, 75), "vida": (.7, 1.), "formas": {"disperso": 3.5, "aldea": 2.6, "apiñado": .15, "malla": .1}, "orla": .7},
    "huerta": {"peso": .9, "cfg": {"crops": (1.15, 1.4), "plots": (1.6, 2.1), "forest": (.6, .85), "scattered": (1.05, 1.35)}, "prieto": ((.6, .95), (.7, 1.15)), "verde": (25, 60), "vida": (1.1, 1.5), "formas": {"canal": 1.8}},
    "obrera": {"peso": .9, "cfg": {"biggest": (1.15, 1.45), "ways": (1.02, 1.12), "forest": (.75, .95)}, "prieto": ((.5, .8), (.6, 1.)), "verde": (10, 28), "vida": (1., 1.4), "formas": {"malla": 1.8, "calle": 1.3, "disperso": .4}, "bloques": True, "taller": True},
    # los extremos: pocas veces, y entonces de verdad. extremo: sale de un sorteo aparte. mínimo: con cuántos núcleos se conforma. pide: lo que aquí no pinta nada. tope: hasta dónde puede pasarse del de todos
    "solitaria": {"extremo": True, "peso": 1., "mínimo": 1, "cfg": {"biggest": (.16, .3), "nuclei_km2": (.1, .28), "scattered": (.08, .2), "ways": (.3, .46), "crops": (.15, .5), "plots": (.3, .6), "militar": (.0, .3), "forest": (.9, 1.2)}, "prieto": ((.9, 1.3), (1., 1.5)), "verde": (12, 60), "vida": (.3, .7), "formas": {"disperso": 2.5, "aldea": 2., "malla": .05, "apiñado": .4},
                  "pide": {k: "no" for k in ("aeropuerto", "puertos", "puerto_naval", "isla_fortificada", "industria", "electricidad", "mercancias", "atalayas")}},
    "silenciosa": {"extremo": True, "peso": 1.1, "mínimo": 2, "cfg": {"biggest": (.3, .5), "nuclei_km2": (.35, .6), "scattered": (.28, .5), "ways": (.55, .72), "militar": (.15, .5), "forest": (1., 1.25)}, "prieto": ((.7, 1.1), (.8, 1.3)), "verde": (35, 85), "vida": (.6, 1.), "formas": {"aldea": 2., "malla": .1}, "orla": .5,
                   "pide": {k: "no" for k in ("aeropuerto", "industria", "mercancias", "puertos")}},
    "aldeas": {"extremo": True, "peso": 1.2, "cfg": {"biggest": (.24, .36), "rank_exp": (.22, .4), "nuclei_km2": (1.4, 1.8), "scattered": (.25, .45), "ways": (1.02, 1.15)}, "prieto": ((.45, .8), (.45, .95)), "verde": (30, 90), "vida": (.9, 1.3), "formas": {"aldea": 2.4, "apiñado": 1.6, "malla": .2}, "orla": .6, "tope": {"nuclei_km2": 1.35}},
    "densísima": {"extremo": True, "peso": .8, "cfg": {"biggest": (2.7, 3.5), "rank_exp": (1.25, 1.5), "nuclei_km2": (.6, .8), "scattered": (.35, .6), "forest": (.7, .95), "ways": (1.08, 1.2)}, "prieto": ((.3, .4), (.45, .8)), "verde": (6, 20), "vida": (1., 1.3), "denso": 1., "formas": {"malla": 2.2, "apiñado": 2., "calle": 1., "disperso": .02, "aldea": .1}, "bloques": True, "tope": {"biggest": 420}},
    "frente": {"extremo": True, "peso": .9, "guerra": (.65, 1.), "cfg": {"militar": (1.35, 1.75), "scattered": (.8, 1.)}, "prieto": ((.6, 1.1), (.7, 1.25)), "verde": (12, 42), "vida": (.5, .9)},
}
EXTREMO = .3          # de cada diez comarcas, tres se van a un extremo
# dónde pega cada uno: un desierto no es frondoso y en una ciudad no hay comarca de caseríos
ENTORNO = {"urbano": {"ciudad": 2.4, "villas": .4, "frondosa": .35, "caseríos": 0., "huerta": .4, "obrera": 2., "solitaria": 0., "silenciosa": 0., "aldeas": .2, "densísima": 3.}, "arido": {"solitaria": 1.4, "aldeas": 1.3, "frondosa": .0, "villas": 1.8, "huerta": 1.3, "ciudad": 1.2}, "artico": {"solitaria": 2., "densísima": .1, "huerta": 0., "ciudad": .4, "caseríos": 1.4}, "montana": {"silenciosa": 1.8, "densísima": .3, "ciudad": .5, "villas": 1.8, "obrera": .4}, "sabana": {"frondosa": .4, "ciudad": .5, "obrera": .5, "densísima": .2, "aldeas": 1.8, "solitaria": 1.5}, "tropical": {"frondosa": 1.7, "caseríos": 1.4, "aldeas": 1.6, "densísima": .5}, "costero": {"solitaria": 2.2, "silenciosa": .7}, "mediterraneo": {"aldeas": 1.4}}
TOPE = {"forest": .68, "crops": .46, "ways": 9.8, "plots": 2.6, "scattered": 13., "nuclei_km2": 1.05, "biggest": 260, "rank_exp": 1.5}


def aplica(cfg, clave):
    """Sortea el perfil (o toma el pedido) y ajusta los parámetros que nadie haya fijado. Devuelve la ficha que leen pueblos, bosque y plazas."""
    q = str(cfg.caracter or "auto"); r = rng(cfg, "carácter")
    if q != "auto" and q not in CARACTER: raise ValueError(f"carácter desconocido: {q}. Hay {', '.join(CARACTER)}")
    def saca(ex, d): k = [a for a in CARACTER if bool(CARACTER[a].get("extremo")) == ex]; w = np.array([CARACTER[a]["peso"] * ENTORNO.get(clave, {}).get(a, 1.) for a in k]); return str(d.choice(k, p=w / w.sum()))
    s = saca(False, r); d = rng(cfg, "extremo")               # con su propio dado: la comarca que no es extrema sale igual que antes
    if d.random() < EXTREMO: s = saca(True, d)
    n = s if q == "auto" else q; C = CARACTER[n]; u = lambda t: float(r.uniform(*t))
    for modo in ("cfg", "más"):
        for a, t in C.get(modo, {}).items():
            v = u(t)
            if a in cfg.fijos: continue
            x = getattr(cfg, a); y = x * v if modo == "cfg" else x + v; setattr(cfg, a, type(x)(min(y, max({**TOPE, **C.get("tope", {})}.get(a, y), x))))
    if C.get("taller"):                                        # comarca de talleres: la industria no se deja a la suerte
        for a in ("industria", "electricidad"):
            if a not in cfg.fijos and str(getattr(cfg, a)) == "auto": setattr(cfg, a, "si")
    for a, v in C.get("pide", {}).items():
        if a not in cfg.fijos and str(getattr(cfg, a)) == "auto": setattr(cfg, a, v)
    cfg.caracter = n
    return {"nombre": n, "prieto": (u(C["prieto"][0]), u(C["prieto"][1])), "verde": u(C["verde"]) * {"arido": .55, "sabana": .5, "artico": .8, "montana": .7}.get(clave, 1.), "vida": u(C["vida"]), "formas": C.get("formas", {}), "orla": C.get("orla", 1.), "bloques": bool(C.get("bloques")), "mínimo": C.get("mínimo", 4), "denso": C.get("denso", 0.), "guerra": u(C["guerra"]) if "guerra" in C else 0.}


def aprieta(W, N, r):
    """Cada pueblo hereda la apretura de la comarca con su propia desviación."""
    c = W.ent.get("carácter") or {}; a, b = c.get("prieto", (1., 1.)); mayor = N["size"] == max(q["size"] for q in W.nuclei); N["denso"] = c.get("denso", 0.) * mayor; N["prieto"] = float(np.clip((a if mayor else b) * r.lognormal(0, .13), .3, 1.7))


def forma(N, F):
    """La forma del poblado con la separación que le toca: vecinos más juntos, fachadas más cerca de la calle y menos metros de vía por casa."""
    k = N.get("prieto", 1.)
    if abs(k - 1.) < .04: return F
    m, s, lo = F.hueco; a, b = F.ret; lados, fondo = F.solar; z = np.clip(k, .5, 1.5); g = .55 + .45 * z
    prieto = {"fino": True, "m": min(F.m, .62 + max(0., k - .4) * 2.4), "suelto": F.suelto * .35} if k < .8 else {}          # apretar de verdad pide medir al palmo, no de cinco en cinco metros
    return dataclasses.replace(F, **prieto, hueco=(max(m * k, 1.9), s * (.8 if k < .7 else 1.), max(min(lo, lo * k), 1.4)), ret=(max(a * z, 1.1), max(b * z, 2.2)), frente=F.frente * (k ** .85 if k < 1. else .45 + .55 * k), anexo=F.anexo * np.clip(k, .55, 1.15), holgura=F.holgura * np.clip(.45 + .7 * k, .74, 1.), boca=F.boca * np.clip(.4 + .6 * k, .58, 1.2), solar=((max(lados[0] * z, .6), max(lados[1] * z, 2.2)), (fondo[0] * g, fondo[1] * g)))


def trama(N):
    """Cuánta calle de más se abre y con qué tirón hacia el centro: la ciudad apretada parte sus manzanas con callejones."""
    k = N.get("prieto", 1.); d = N.get("denso", 0.); return (1. + .8 * (.8 - k) + .9 * d, 5. * (.8 - k) * (1. - .5 * d)) if k < .8 and N["size"] >= 20 else (1., 0.)


def corro(N):
    """Un pueblo apretado se llena de dentro afuera; los demás se estiran a lo largo de sus caminos desde el principio."""
    k = N.get("prieto", 1.); return (N["r"] * .5, N["r"] * .72) if k < .8 else ()


def publicos(W, N):
    """Cuántas plazas, parques y mercados tendrá más o menos: esa fachada también hay que trazarla."""
    n = N["size"]; return (W.ent.get("carácter") or {}).get("vida", 1.) * float(np.clip((n - 24) / 30., 0., 3.) + np.clip((n - 18) / 26., 0., 3.4) + np.clip((n - 16) / 36., 0., 2.))


def estrechas(P, k, r, ancho):
    """Con el pueblo apretado, la casa da a la calle por lo estrecho: las de fachada corta salen más."""
    w = np.array([ancho(n) for n in P], float); q = (max(w.min(), 9.) / np.maximum(w, 9.)) ** (2.4 * np.clip((1. - k) / .6, 0., 1.)); return q / q.sum()


def fronda(S):
    """Los árboles que le faltan al pueblo para el arbolado de su comarca: en los huertos, en los corrales, en las esquinas que nadie usa y en los bordes de las calles. Lo último de todo, donde quede hueco."""
    W = S.W; c = W.ent.get("carácter") or {}; meta = c.get("verde", 0.); r = rng(W.cfg, "arbolado"); W.log["arbolado"] = []
    if not meta: return
    from scipy.spatial import cKDTree
    casas = np.array([b["f"][:2] for b in W.buildings if b["type"] != "anexo"])
    if len(casas) < 2: return
    K = cKDTree(casas); pav = np.zeros(S.occ.shape, np.uint8)
    import cv2
    for p, _ in W.paved: cv2.fillPoly(pav, [np.rint(np.asarray(p) / CELL).astype(np.int32)], 1)
    for N in sorted(W.nuclei, key=lambda q: -q["size"]):
        h = casas[np.linalg.norm(casas - N["p"], axis=1) < N["r"] * 1.35]
        if len(h) < 4: continue
        T = np.array([q[1:3] for q in W.items.get("Árboles", [])] or [[-1e4, -1e4]], float); t = cKDTree(T); hay = float(np.median([len(x) for x in t.query_ball_point(h, 56.4)])); R = N["r"] * 1.35 + 20; m = int(np.pi * R * R / 1e4 * 1100); obj = meta * r.lognormal(0, .16)
        C = N["p"] + R * np.sqrt(r.random(m))[:, None] * (lambda a: np.c_[np.cos(a), np.sin(a)])(r.uniform(0, 2 * np.pi, m)); d = K.query(C)[0]; ok = (d < 30) & (near(W.keep_d, C) > 3) & (near(pav, C) == 0) & (near(W.H, C) > W.alto(1.2)) & (near(W.river_d, C) > 6) & (near(W.road_d, C) > near(W.road_w, C) + 1.5); C = C[ok]
        sp = N["id"]["árbol"]; n = 0; nuevos = []; r0 = 4.4 if meta > 60 else 6.; tr_ = [0, 0, 0]; falta = max(0., obj - hay)
        if not falta or not len(C): W.log["arbolado"].append((N["size"], round(hay), round(hay))); continue
        dens = np.array([len(x) for x in t.query_ball_point(C, 56.4)], float)          # se planta donde falta, no donde ya hay
        for i in r.permutation(len(C)):
            if dens[i] >= obj: tr_[0] += 1; continue
            if np.min(np.hypot(*(T - C[i]).T)) < r0 * .8 or nuevos and np.min(np.hypot(*(np.array(nuevos) - C[i]).T)) < r0: tr_[1] += 1; continue
            a = str(sp[int(r.random() < .45) * int(r.integers(len(sp)))])
            if S.spot("Árboles", a, *C[i], r.uniform(0, 360), float(np.clip(r.normal(.84, .15), .5, 1.12)), m=.4) is None: tr_[2] += 1; continue
            nuevos.append(C[i]); n += 1; dens += np.hypot(*(C - C[i]).T) < 56.4
        T = np.vstack([T, *([np.array(nuevos)] if nuevos else [])]); W.log["arbolado"].append((N["size"], round(hay), round(float(np.median([len(x) for x in cKDTree(T).query_ball_point(h, 56.4)]))), round(obj), len(C), *tr_))


def mide(W):
    """La vara de las referencias sobre el mapa terminado: vecino más próximo, casas y árboles por hectárea dentro de los pueblos y cuántas casas van sueltas. Una pila de ladrillos o una caseta de obra no es una casa."""
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    H = np.array([b["f"][:2] for b in W.buildings if b["type"] != "anexo" and 4 * b["f"][4] * b["f"][5] > 24]); T = np.array([q[1:3] for q in W.items.get("Árboles", [])] or [[-1e4, -1e4]], float)
    if len(H) < 9: return {}
    k = cKDTree(H); l = connected_components(k.sparse_distance_matrix(k, 45.))[1]; n = np.bincount(l); P = H[n[l] >= 8]
    if not len(P): return {"núcleos": 0, "sueltas_%": 100}
    return {"núcleos": int((n >= 8).sum()), "mayor": int(n.max()), "sueltas_%": round(100 * float((n[l] < 8).mean())), "vecina_m": round(float(np.median(k.query(P, 2)[0][:, 1])), 1), "casas_ha": round(float(np.mean([len(x) - 1 for x in k.query_ball_point(P, 56.4)])), 1), "árboles_ha": round(float(np.median([len(x) for x in cKDTree(T).query_ball_point(P, 56.4)])), 1)}
