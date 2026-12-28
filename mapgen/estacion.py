"""La estación del año: el mismo pueblo no es el mismo en abril que en octubre.

La elige el entorno y la semilla (o quien pide el mapa) y gobierna tres cosas. Qué hay sembrado: en primavera brotes y tierra labrada, en otoño calabazas, coles y rastrojo.
De qué color está el arbolado: cada especie vira a su tiempo, antes en lo alto, y por corros. Y qué se deja fuera de casa: donde hay nieve no hay tomates, ni macetas en flor,
ni una sombrilla abierta, sea en un huerto, en la plaza o en el andén. Esa última regla se aplica pieza a pieza, así que vale para cualquier escena, presente o futura."""
import re

import numpy as np

from .core import azar, bil, has, near, noise, rng

ESTACIONES = ("primavera", "verano", "otoño", "invierno")
PESO = {"templado": {"verano": .42, "primavera": .18, "otoño": .40}, "costero": {"verano": .50, "primavera": .20, "otoño": .30}, "urbano": {"verano": .40, "primavera": .20, "otoño": .40}, "mediterraneo": {"verano": .60, "primavera": .18, "otoño": .22}, "montana": {"verano": .45, "otoño": .55}, "artico": {"verano": .45, "otoño": .55}}          # donde no hay reparto no hay estaciones: desierto y trópico

# qué gana y qué pierde cada labor
LABOR = {"primavera": {"labrado": 1.7, "barbecho": 1.8, "patata": 1.4, "col": 1.3, "tomate": .6, "pimiento": .4, "calabaza": .15, "rastrojo": .1, "alfalfa": 1.3}, "otoño": {"cereal": .35, "labrado": 1.5, "rastrojo": 2.2, "barbecho": 1.7, "calabaza": 2.4, "col": 1.8, "patata": .7, "tomate": .4, "pimiento": .5, "trigo": .35, "frutal": 1.3}, "invierno": {"col": 0., "patata": 0., "tomate": 0., "pimiento": 0., "calabaza": 0., "trigo": 0., "rastrojo": .6, "leñera": 1.6}}
VIRA = {"betula": .95, "sorbus": .92, "tilia": .86, "populus": .9, "prunus": .78, "carpinus": .74, "corylus": .8, "larix": .85, "salix": .52, "malus": .55, "sambucus": .6, "rosa": .66, "rubus": .55, "alnus": .34, "juniperus": 0.}          # parte de los pies que ya han virado en pleno otoño

HUERTA = re.compile(r"^(Cabbage|Tomato|Capsicum|Potato|Pumpkin)Crop_01"); CALIDO = re.compile(r"^(Tomato|Capsicum|Pumpkin)Crop_01")
FLOR = re.compile(r"^Flowerpot(Flowers|Pelargonia)"); MACETON = re.compile(r"^(FlowerpotStreet_01_(?:octa|rect_long|rect_short))_(?!Empty)\w+$")
SOL = re.compile(r"^(Sunshade_01|Lounger_|DeckChair_|AirMattress_|BlanketBeach_|SkewerGrill|Hotbed_01|Scarecrow|PicnicTable_01_umb)"); MATA = re.compile(r"^(p_(?!hedera|fucus)|c_(?!branches|fallen|vaccinium))")


def elige(cfg, clave, rasgos):
    P = PESO.get(clave); u = rng(cfg, "estación"); a, b, g = u.random(), u.random(), float(u.uniform(.45, 1.))
    if cfg.estacion != "auto":
        if cfg.estacion not in ESTACIONES: raise ValueError(f"estación desconocida: {cfg.estacion}. Hay {', '.join(ESTACIONES)}")
        e = cfg.estacion
    elif "nevado" in rasgos: e = "invierno"
    elif not P: e = ""
    else: k = list(P); e = k[int(np.searchsorted(np.cumsum([P[x] for x in k]) / sum(P.values()), a))]
    return {"nombre": e, "grado": g if e == "otoño" else 0., "frío": clave == "artico" or "alpina" in rasgos}


def siembra(E, pinta, valor):
    """Ajusta lo que se cultiva. pinta(módulo, nombre, valor) y valor(módulo, nombre) leen y escriben las reglas del entorno."""
    L = LABOR.get(E["nombre"], {})
    if E["nombre"] == "otoño" and "cereal" in (X := valor("cultivos", "EXTENSO")): X.setdefault("rastrojo", X["cereal"] * .5); pinta("cultivos", "EXTENSO", X)          # segado el cereal, queda el rastrojo
    for m, n in (("cultivos", "EXTENSO"), ("huertas", "HUERTA"), ("huertas", "HUECO"), ("huertas", "CERCADO")):
        if L: X = valor(m, n); X2 = {k: v * L.get(k, 1.) for k, v in X.items()}; pinta(m, n, X2 if sum(X2.values()) > 0 else X)
    if E["nombre"] == "primavera": X = valor("cultivos", "LISTA"); X["cereal"] = ("Crop_Verde",); pinta("cultivos", "LISTA", X); X = valor("huertas", "TERRENO"); X["trigo"] = "Crop_Verde"; pinta("huertas", "TERRENO", X)


def nevado(W, x, z):
    return getattr(W, "nieva", False) and float(near(W.nieve, np.array([[x, z]]))[0]) > .45


def sirve(W, n, x, z):
    """La pieza que de verdad se dejaría fuera en este sitio y en esta época: la misma, su versión de temporada o ninguna."""
    if n is None: return None
    E = W.ent.get("estación") or {}; e = E.get("nombre", ""); c = n[0]
    if c not in "CTPFSLDABHpc": return n
    helado = e == "invierno" or nevado(W, x, z)
    if helado:
        if HUERTA.match(n) or FLOR.match(n) or SOL.match(n): return None
        m = MACETON.match(n)
        if m: q = m[1] + "_Empty"; return q if has(q) else None
        return None if MATA.match(n) and nevado(W, x, z) else n
    if E.get("frío") and CALIDO.match(n): return None          # el verano corto no madura un tomate al raso
    if e == "otoño" and SOL.match(n) and n[:3] in ("Sun", "Lou", "Dec", "Air", "Bla"): return n if azar(W.cfg, "sombrilla", (x, z)).random() < .3 else None
    if e == "primavera" and CALIDO.match(n) and n[0] == "P": return None
    return n


def intrusos(W):
    """Lo que no estaría a la intemperie en esta época: huerta y flor sobre la nieve, sombrillas en enero, calabazas en abril."""
    E = W.ent.get("estación") or {}; helado = E.get("nombre") == "invierno" or getattr(W, "nieva", False); o = []
    if not helado and E.get("nombre") != "primavera" and not E.get("frío"): return o
    for l, Q in W.items.items():
        if l == "Marcas": continue
        for i, q in enumerate(Q):
            n = q[0]
            if n[0] in "CTPFSLDABH" and (HUERTA.match(n) or FLOR.match(n) or MACETON.match(n) or SOL.match(n)) and sirve(W, n, q[1], q[2]) != n: o.append((l, i))
    return o


def _virado(W, X, esp, r):
    """Probabilidad de que cada pie haya virado: su especie, el grado de la estación, la altura y el corro en que está."""
    E = W.ent["estación"]; N = W.n // 2 + 1; c = 4.; F = .55 * noise((N, N), c, 170, r, 2., 9) + .45 * noise((N, N), c, 34, r, 1.8, 5); f = near(F, X, c)
    h = bil(W.H, X); rel = max(float(np.percentile(W.H, 98)), 30.); return np.clip(esp * (.30 + .85 * E["grado"]) + .20 * f + .28 * E["grado"] * (h / rel - .4), 0, 1) * (esp > 0)


def viste(W):
    """Último paso del campo: el arbolado y las matas toman el color de la época. Cada modelo de otoño mide lo mismo que el suyo de verano, así que nada deja de encajar."""
    E = W.ent.get("estación") or {}; e = E.get("nombre", ""); n = {}
    if e == "otoño":
        r = rng(W.cfg, "hojas"); U = r.random((512, 512)); V = {}
        def par(m):
            if m not in V: q = m + "_aut"; s = m.split("_")[1] if "_" in m else ""; V[m] = (q, VIRA.get(s, .62)) if m[:2] in ("t_", "b_", "p_", "c_") and has(q) else None
            return V[m]
        for l, Q in W.items.items():
            I = [i for i, q in enumerate(Q) if par(q[0])]
            if not I: continue
            X = np.array([Q[i][1:3] for i in I], float); p = _virado(W, X, np.array([V[Q[i][0]][1] for i in I]), rng(W.cfg, "corros de otoño")); ij = (np.floor(X * 7.3).astype(int)) % 512; u = U[ij[:, 0], ij[:, 1]]
            for i, a, b in zip(I, p, u):
                if b < a: Q[i] = (V[Q[i][0]][0], *Q[i][1:]); n[l] = n.get(l, 0) + 1
    if e != "otoño" and getattr(W, "nieva", False) and W.log.get("nieve_%", 0) > 22:          # con el país nevado no queda hoja verde cerca de la nieve; con nieve solo en las cumbres, el valle sigue en su época
        from scipy import ndimage as nd
        M = nd.gaussian_filter((W.nieve > .45).astype(np.float32), 25.); m_ = {}
        for l, Q in W.items.items():
            for i, q in enumerate(Q):
                if q[0][:2] not in ("t_", "b_") or q[0].endswith("_aut"): continue
                if q[0] not in m_: m_[q[0]] = has(q[0] + "_aut")
                if m_[q[0]] and azar(W.cfg, "hoja seca", *q[1:3]).random() < min(max((float(near(M, q[1:3])[0]) - .03) * 9, 0), .985): Q[i] = (q[0] + "_aut", *q[1:]); n["hoja seca"] = n.get("hoja seca", 0) + 1
    if e == "primavera":                                       # lo recién plantado aún no ha crecido
        for l, Q in W.items.items():
            for i, q in enumerate(Q):
                if q[0][0] in "CT" and re.match(r"(Cabbage|Tomato|Capsicum)Crop", q[0]): Q[i] = (*q[:4], q[4] * .62, *q[5:]); n["brotes"] = n.get("brotes", 0) + 1
    k = 0
    if e == "invierno" or getattr(W, "nieva", False):
        for l, Q in W.items.items():                           # repaso: lo que haya alcanzado la nieve definitiva, que se calcula con el relieve ya hecho
            o = []
            for q in Q:
                v = sirve(W, q[0], q[1], q[2]) if HUERTA.match(q[0]) or FLOR.match(q[0]) or MACETON.match(q[0]) or SOL.match(q[0]) else q[0]; k += v != q[0]
                if v: o.append(q if v == q[0] else (v, *q[1:]))
            Q[:] = o
    W.log["estación"] = {"nombre": e or "sin estaciones", **({"grado": round(E["grado"], 2)} if e == "otoño" else {}), **n, **({"fuera de tiempo": k} if k else {})}
