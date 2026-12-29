"""Jerarquía de la red viaria: cada destino pide una clase de vía, y la clase no se interrumpe hasta la red principal.

  continuidad  un polígono se alcanza por asfalto desde la carretera, una granja por camino, un aserradero por pista. Donde falta un trecho, el trecho
               sube de clase; si no hay a quién servir, el tramo suelto baja a la clase de lo que lo rodea
  cabos        un camino que muere en un mirador o en un puesto de caza no es mejor que una pista
  lazos        el ramal que sale y vuelve a la misma vía sin servir a nadie sobra
  cuestas      el tramo que une dos cruces muy juntos a cotas muy distintas no se puede subir bien: se quita si no aísla a nadie
  huecos       dos calles que se quedaron a unos pasos se unen"""
import heapq

import numpy as np
from scipy.spatial import cKDTree

from .core import Line, bil

NIVEL = {"asfalto": 3, "calle": 2, "tierra": 2, "pista forestal": 1, "sendero": 0}
CLASE = {3: "asfalto", 2: "tierra", 1: "pista forestal", 0: "sendero"}
PIDE = {"polígono": 3, "terminal": 3, "zona industrial": 3, "puerto industrial": 3, "puerto deportivo": 3, "estación de mercancías": 3, "subestación": 3, "aeródromo": 3, "puerto naval": 3, "granja": 2, "cantera": 2, "faro": 2, "estación": 2, "base militar": 2,
        "aserradero": 1, "repetidor": 1, "campamento": 1, "puesto militar": 1}
AL_MENOS = {"granja": 1, "cantera": 2, "faro": 1, "base militar": 1}          # por debajo de esto no se llega de ninguna manera
CABE = {"mirador": 1, "caza": 1, "ruina": 1, "ermita": 1, "cabaña": 1}          # lo más que merece un camino que acaba aquí
RAMPA = {3: .2, 2: .3, 1: .36}
LEJOS = {3: 1100., 2: 900., 1: 900.}


def grafo(W, R=9.):
    """La red como grafo: cada tramo entre dos empalmes es una arista (vía, desde, hasta, nudo, nudo, metros)."""
    Ls = W.roads; n = [len(L.p) for L in Ls]; P = np.vstack([L.p for L in Ls]); I = np.concatenate([np.full(m, i) for i, m in enumerate(n)]); J = np.concatenate([np.arange(m) for m in n]); t = cKDTree(P); corta = [{0, m - 1} for m in n]; U = []
    for r, L in enumerate(Ls):
        for e in (0, n[r] - 1):
            c = {}
            for j in t.query_ball_point(L.p[e], R):
                s = int(I[j]); d = float(((P[j] - L.p[e]) ** 2).sum())
                if s != r and (s not in c or d < c[s][0]): c[s] = (d, int(J[j]))
            for s, (_, j) in c.items(): corta[s].add(j); U.append(((r, e), (s, j)))
    q = t.query_pairs(3.7, output_type="ndarray"); q = q[I[q[:, 0]] != I[q[:, 1]]]; ya = {}          # y donde dos vías se cruzan en aspa, sin acabar ninguna
    for a, b in q[np.argsort(((P[q[:, 0]] - P[q[:, 1]]) ** 2).sum(1), kind="stable")]:
        r, s, i, j = int(I[a]), int(I[b]), int(J[a]), int(J[b]); v = ya.setdefault((min(r, s), max(r, s)), [])
        if any(abs(i - x[r]) < 8 for x in v): continue
        v.append({r: i, s: j}); corta[r].add(i); corta[s].add(j); U.append(((r, i), (s, j)))
    K = []; cabe = {}
    for r, c in enumerate(corta):
        k = [0, n[r] - 1]; [k.append(j) for j in sorted(c) if min(abs(j - x) for x in k) >= 3]; k = sorted(set(k)); K.append(k); cabe.update({(r, j): (r, min(k, key=lambda x: abs(x - j))) for j in c})
    up = {(r, j): (r, j) for r, k in enumerate(K) for j in k}
    def f(x):
        while up[x] != x: up[x] = up[up[x]]; x = up[x]
        return x
    for a, b in U: up[f(cabe[a])] = f(cabe[b])
    E = []
    for r, k in enumerate(K):
        L = Ls[r]; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L.p, axis=0), axis=1))]; z = np.asarray(L.h if L.h is not None and len(L.h) == n[r] else bil(W.H, L.p), float)
        for a, b in zip(k, k[1:]): q = z[a:b + 1]; m = min(4, len(q) - 1); E.append({"r": r, "a": a, "b": b, "u": f((r, a)), "v": f((r, b)), "l": float(d[b] - d[a]), "k": NIVEL.get(L.kind, 0), "g": float(np.abs(q[m:] - q[:-m]).max() / (5. * m)), "fijo": bool(getattr(L, "interior", False)), "vado": vado(W, L, a, b), "q": []})
    return E


def vado(W, L, a, b):
    """¿Cruza a pie el agua o la vía del tren, sin puente ni paso? Lo que vale para un caminante no vale para un coche."""
    if L.kind != "sendero" or getattr(W, "river_d", None) is None: return False
    p = L.p[a:b + 1]; m = bil(W.river_d, p) < 1.
    if getattr(W, "rail_d", None) is not None: m |= bil(W.rail_d, p) < 4.5
    for i in getattr(L, "x", None) or (): m &= np.linalg.norm(p - W.sites[i]["c"], axis=1) > W.sites[i]["w"] + 12.
    return bool(m.any())


def _trozos(E, k):
    """Partes unidas por tramos de nivel k o más: nudo → representante."""
    up = {}
    def f(x):
        up.setdefault(x, x)
        while up[x] != x: up[x] = up[up[x]]; x = up[x]
        return x
    for e in E:
        if e["k"] >= k: up[f(e["u"])] = f(e["v"])
    return f, up


def _principales(W, E, k):
    """De cada comarca conectada, la parte de nivel k que manda; y las que salen del mapa por su cuenta."""
    g, _ = _trozos(E, 0); f, _ = _trozos(E, k); T = {}; m = W.cfg.size
    for e in E:
        if e["k"] < k: continue
        L = W.roads[e["r"]]; c = T.setdefault(f(e["u"]), [0., g(e["u"]), False]); c[0] += e["l"] * (20. if L.main else 1.); q = L.p[[e["a"], e["b"]]]; c[2] |= bool(((q < 45) | (q > m - 45)).any() and (L.main or e["l"] > 150))
    best = {}
    for c, (l, z, _) in T.items():
        if z not in best or l > T[best[z]][0]: best[z] = c
    return f, {c for c, q in T.items() if q[2] or best[q[1]] == c}


def _camino(E, desde, hasta, k):
    """Los tramos que hay que recorrer desde unos nudos hasta otros, prefiriendo lo que ya tiene la clase. Devuelve (metros por mejorar, tramos)."""
    V = {}
    for i, e in enumerate(E):
        if e["k"] >= k or not e["fijo"] and not e["vado"] and e["g"] <= RAMPA[k]: V.setdefault(e["u"], []).append((e["v"], i)); V.setdefault(e["v"], []).append((e["u"], i))
    D = {x: 0. for x in desde}; A = {}; h = [(0., i, x) for i, x in enumerate(sorted(desde))]; heapq.heapify(h); c = len(h)
    while h:
        d, _, x = heapq.heappop(h)
        if d > D[x]: continue
        if x in hasta:
            out = []
            while x in A: x, i = A[x]; out.append(i)
            return sum(E[i]["l"] for i in out if E[i]["k"] < k), out
        for y, i in V.get(x, ()):
            e = E[i]; w = d + e["l"] * (.1 if e["k"] >= k else 1. + .35 * (k - e["k"]))
            if w < D.get(y, 1e9): D[y] = w; A[y] = (x, i); c += 1; heapq.heappush(h, (w, c, y))
    return 1e9, []


def _allana(W, E, k, mover=2.5):
    """La cuesta que cuenta es la que quedará al hacer el firme, no la del monte: un repecho corto que se salva moviendo un par de metros de tierra no cierra el paso a un camino."""
    from .network import _rasante
    n = 0; st = RAMPA[k] * .92
    for e in E:
        if e["fijo"] or e["vado"] or e["k"] >= k or not RAMPA[k] < e["g"] < RAMPA[k] + .12: continue
        z = bil(W.H, W.roads[e["r"]].p[e["a"]:e["b"] + 1]).astype(float)
        if len(z) > 3 and float(np.abs(_rasante(z, st * 5.)[0] - z).max()) <= mover: e["g"] = st; n += 1
    return n


def _destinos(W, E):
    """Apunta en cada tramo los destinos que caen en él."""
    por = {}
    for e in E: por.setdefault(e["r"], []).append(e)
    idx = {id(L): i for i, L in enumerate(W.roads)}
    for q in getattr(W, "pois", None) or []:
        r = idx.get(id(q.get("road"))); C = por.get(r) or E; p = np.asarray(q["p"], float); d = [float(np.linalg.norm(W.roads[e["r"]].p[e["a"]:e["b"] + 1] - p, axis=1).min()) for e in C]; i = int(np.argmin(d))
        if d[i] < 45.: C[i]["q"].append(q)


def niveles(W, E, tag=None):
    """Decide la clase de cada tramo. Cambia e["k"] y no toca la red."""
    calle = lambda e: W.roads[e["r"]].kind == "calle"; movible = lambda e: not (e["fijo"] or W.roads[e["r"]].main or calle(e)); n = {"suben": 0., "bajan": 0.}
    for e in E:
        for q in e["q"]:
            if e["k"] < AL_MENOS.get(q["kind"], 0) and not e["fijo"] and not e["vado"] and e["g"] < .4: n["suben"] += e["l"]; e["k"] = AL_MENOS[q["kind"]]
    for k in (3, 2, 1):
        ya = set()
        for _ in range(400):
            f, P = _principales(W, E, k); C = {}
            for i, e in enumerate(E):
                if e["k"] >= k and (c := f(e["u"])) not in P: C.setdefault(c, []).append(i)
            C = {c: v for c, v in C.items() if frozenset(v) not in ya}
            if not C: break
            v = max(C.values(), key=lambda v: (sum(E[i]["l"] for i in v), v)); ya.add(frozenset(v)); pide = max([PIDE.get(q["kind"], 0) for i in v for q in E[i]["q"]] + [2 if calle(E[i]) else 0 for i in v]); aldea = any(calle(E[i]) for i in v)
            corto = sum(E[i]["l"] for i in v) < 700.; tronco = not corto and any(W.roads[E[i]["r"]].main and E[i]["k"] == k for i in v)          # una carretera principal larga que se quedó sin la que la continuaba no espera a que nadie la pida: se une
            if pide >= k or tronco:
                va = lambda: _camino(E, {x for i in v for x in (E[i]["u"], E[i]["v"])}, {x for e in E if e["k"] >= k and f(e["u"]) in P for x in (e["u"], e["v"])}, k); l, T = va()
                if not T and _allana(W, E, k): l, T = va()
                if l <= (3500. if aldea and k < 3 else LEJOS[k]):
                    for i in T:
                        if E[i]["k"] < k: n["suben"] += E[i]["l"]; E[i]["k"] = k
                    continue
            for i in v:                                        # un resto de carretera principal que se quedó sin las demás, y sin manera de llegar a ellas, ya no lo es
                if E[i]["k"] == k and (movible(E[i]) or (corto or tronco) and not E[i]["fijo"] and not calle(E[i])): n["bajan"] += E[i]["l"]; E[i]["k"] = k - 1
    # cabos: el camino que muere en un mirador no es una carretera
    for _ in range(3):
        V = {}
        for i, e in enumerate(E):
            if e["k"] >= 1: V.setdefault(e["u"], []).append(i); V.setdefault(e["v"], []).append(i)
        cambia = False
        for x, v in list(V.items()):
            if len(v) != 1: continue
            i = v[0]; e = E[i]; m = W.cfg.size; L = W.roads[e["r"]]; p = L.p[e["a"] if e["u"] == x else e["b"]]
            if (p < 45).any() or (p > m - 45).any() or any(np.linalg.norm(p - N["p"]) < N["r"] for N in W.nuclei): continue
            tope = max([max(CABE.get(q["kind"], 0), PIDE.get(q["kind"], 0)) for q in e["q"]] + [1])
            while e["k"] > tope and movible(e) and tag_libre(L):
                n["bajan"] += e["l"]; e["k"] = tope; cambia = True; y = e["v"] if e["u"] == x else e["u"]; w = [j for j in V[y] if j != i]
                if len(w) != 1 or E[w[0]]["q"]: break
                i, x = w[0], y; e = E[i]; L = W.roads[e["r"]]
        if not cambia: break
    return n


def tag_libre(L):
    """Los accesos de una instalación conservan la clase que les dio su proyecto."""
    return L.tag in ("", "camino", "enlace", "granja", "cantera", "aserradero", "repetidor", "cabaña", "ruina", "ermita", "caza", "mirador")


def lazos(W, E, vuelta=430.):
    """Tramos que solo rodean un pañuelo de campo: salen y vuelven a la red en un paso, sin nadie a quien servir."""
    out = []; quita = set()
    for i in sorted(range(len(E)), key=lambda i: (E[i]["k"], -E[i]["l"])):
        e = E[i]; L = W.roads[e["r"]]
        if e["fijo"] or L.main or L.kind == "calle" or e["q"] or not tag_libre(L) or e["l"] > vuelta or e["l"] < 12.: continue
        c = L.p[(e["a"] + e["b"]) // 2]
        if any(np.linalg.norm(c - N["p"]) < N["r"] for N in W.nuclei): continue
        if e["u"] == e["v"]: out.append(i); quita.add(i); continue
        V = {}
        for j, x in enumerate(E):
            if j != i and j not in quita: V.setdefault(x["u"], []).append((x["v"], x["l"])); V.setdefault(x["v"], []).append((x["u"], x["l"]))
        D = {e["u"]: 0.}; h = [(0., 0, e["u"])]; n = 1; tope = min(e["l"], vuelta - e["l"])
        while h:
            d, _, x = heapq.heappop(h)
            if x == e["v"] or d > tope: break
            for y, l in V.get(x, ()):
                if d + l < D.get(y, 1e9): D[y] = d + l; heapq.heappush(h, (d + l, n, y)); n += 1
        if D.get(e["v"], 1e9) <= tope: out.append(i); quita.add(i)
    return out


def empinados(W, E, quita=()):
    """Tramos entre dos cruces tan juntos y a cota tan distinta que ninguna rasante los sube bien. Sobran si la red sigue unida sin ellos."""
    from .network import SPEC
    alto = {}; V = {}; out = []; quita = set(quita)
    for i, e in enumerate(E):
        L = W.roads[e["r"]]
        if L.h is None or len(L.h) != len(L.p) or i in quita: continue
        for x, j in ((e["u"], e["a"]), (e["v"], e["b"])):
            c = (-e["k"], not L.main, i)
            if x not in alto or c < alto[x][0]: alto[x] = (c, float(L.h[j]), SPEC[L.kind][1])          # en el nudo manda la vía de más clase
            V.setdefault(x, set()).add(i)
    for i, e in enumerate(E):
        L = W.roads[e["r"]]; tope = {"calle": .27, "tierra": .36, "pista forestal": .41}.get(L.kind)
        if tope is None or i in quita or L.main or e["fijo"] or e["q"] or not tag_libre(L) and L.kind != "calle" or e["u"] == e["v"] or e["l"] > 90. or len(V.get(e["u"], ())) < 2 or len(V.get(e["v"], ())) < 2: continue
        (_, h0, w0), (_, h1, w1) = alto[e["u"]], alto[e["v"]]
        if abs(h0 - h1) < 1.5 or abs(h0 - h1) / max(e["l"] - w0 - w1, 2.) <= tope: continue
        visto = {e["u"]}; cola = [e["u"]]
        while cola and e["v"] not in visto:
            x = cola.pop()
            for j in V.get(x, ()):
                if j == i or j in quita: continue
                for y in (E[j]["u"], E[j]["v"]):
                    if y not in visto: visto.add(y); cola.append(y)
        if e["v"] in visto: out.append(i); quita.add(i)
    return out


def sobrantes(W, E, malos, rodeo=420.):
    """De los puntos en que la rasante ya terminada no sale bien, los tramos entre cruces que sobran: sin ellos se sigue llegando a los dos cabos por otra vía de la misma clase y con poco rodeo."""
    import heapq
    V = {}; out = []
    for i, e in enumerate(E): V.setdefault(e["u"], []).append(i); V.setdefault(e["v"], []).append(i)
    for c in malos:
        def lejos(e): p = W.roads[e["r"]].p[e["a"]:e["b"] + 1]; return float(np.linalg.norm(p - c, axis=1).min())
        i = min(range(len(E)), key=lambda i: (round(lejos(E[i]), 0), E[i]["l"])); C = sorted((i for i, e in enumerate(E) if lejos(e) < 6.), key=lambda i: E[i]["l"]) or [i]
        for i in C:
            e = E[i]; L = W.roads[e["r"]]
            if i in out or L.main or e["fijo"] or e["q"] or e["vado"] or e["u"] == e["v"] or not 16. < e["l"] <= 120. or L.kind in ("sendero", "asfalto"): continue
            if min(sum(j != i and j not in out for j in V[e[x]]) for x in ("u", "v")) < 2: continue          # la que llegaba al cruce ha de seguir por él, no quedarse en un muñón
            d = {e["u"]: 0.}; Q = [(0., e["u"])]
            while Q:
                l, x = heapq.heappop(Q)
                if x == e["v"] or l > rodeo: break
                for j in V[x]:
                    f = E[j]; y = f["v"] if f["u"] == x else f["u"]
                    if j == i or j in out or f["k"] < min(e["k"], 2) or l + f["l"] >= d.get(y, 1e9): continue
                    d[y] = l + f["l"]; heapq.heappush(Q, (d[y], y))
            if d.get(e["v"], 1e9) <= rodeo: out.append(i); break
    return out


def atajos(W, H, E, malos, cerca=90., rodeo=420.):
    """Una carretera sube a una horquilla dando la vuelta y otra la ataja de brazo a brazo, monte arriba: nadie hace ese atajo, y su cuesta obliga a hundir la que sigue. Los tramos de asfalto cortos y empinados
    que hay cerca de una rasante imposible, si por la propia horquilla se llega al mismo sitio con poco rodeo."""
    import heapq
    V = {}; out = []
    for i, e in enumerate(E): V.setdefault(e["u"], []).append(i); V.setdefault(e["v"], []).append(i)
    for i in sorted(range(len(E)), key=lambda i: E[i]["l"]):
        e = E[i]; L = W.roads[e["r"]]; p = L.p[e["a"]:e["b"] + 1]
        if L.kind != "asfalto" or e["fijo"] or e["q"] or e["vado"] or e["u"] == e["v"] or not 8. < e["l"] <= 70. or L.main and 0 < e["a"] and e["b"] < len(L.p) - 1: continue
        if min(float(np.linalg.norm(p - c, axis=1).min()) for c in malos) > cerca or abs(float(np.diff(bil(H, p[[0, -1]]))[0])) < .2 * e["l"] or min(sum(j != i and j not in out for j in V[e[x]]) for x in ("u", "v")) < 2: continue
        d = {e["u"]: 0.}; Q = [(0., e["u"])]
        while Q:
            l, x = heapq.heappop(Q)
            if x == e["v"] or l > rodeo: break
            for j in V[x]:
                f = E[j]; y = f["v"] if f["u"] == x else f["u"]
                if j == i or j in out or f["k"] < e["k"] or l + f["l"] >= d.get(y, 1e9): continue
                d[y] = l + f["l"]; heapq.heappush(Q, (d[y], y))
        if d.get(e["v"], 1e9) <= rodeo: out.append(i)
    return out


def aplica(W, net, E, sobra=()):
    """Lleva a la red lo decidido: parte cada vía donde cambia de clase y quita lo que sobra."""
    por = {}; subidas = []; n = 0
    for i, e in enumerate(E): por.setdefault(e["r"], []).append((e, i in sobra))
    R0 = list(W.roads); W.roads = []
    for r, L in enumerate(R0):
        T = []
        for e, fuera in sorted(por.get(r, []), key=lambda t: t[0]["a"]):
            k = None if fuera else L.kind if e["k"] == NIVEL.get(L.kind, 0) else CLASE[e["k"]]
            if T and T[-1][0] == k: T[-1][2] = e["b"]
            else: T.append([k, e["a"], e["b"]])
        if len(T) == 1 and T[0][0] == L.kind: W.roads.append(L); continue
        n += 1; p, h, b = L.p, L.h, getattr(L, "bridge", None); k0 = NIVEL.get(L.kind, 0); N = []
        for k, i, j in T:
            if k is None: continue
            M = L if not N else Line(L.kind, L.p, main=L.main, tag=L.tag)
            if M is not L: [setattr(M, a, v) for a, v in vars(L).items() if a not in ("kind", "p", "h", "main", "tag", "bridge", "x")]
            N.append(M); M.kind = k; M.p = p[i:j + 1].copy(); M.h = None if h is None or len(h) != len(p) else h[i:j + 1].copy(); M.bridge = None if b is None or len(b) != len(p) else np.asarray(b)[i:j + 1].copy()
        W.roads += N
        for M in N:
            if M.bridge is None: M.bridge = np.zeros(len(M.p), bool)
            net.tablero(M)
            if NIVEL[M.kind] > k0: subidas.append(M)
        for q in getattr(W, "pois", None) or []:
            if q.get("road") is L and N: q["road"] = min(N, key=lambda M: np.linalg.norm(M.p - q["p"], axis=1).min())
        if not N: W.pois = [q for q in W.pois if q.get("road") is not L]
    for M in sorted(subidas, key=lambda M: -NIVEL[M.kind]):
        for i in M.x if M.kind == "asfalto" else ():          # el puente de un camino no da para una carretera
            s = W.sites[i]
            if s.get("pieza") and "via" not in s and s.get("clase") != "asfalto": s["pieza"] = None
        M.h = None; net.profile(M); net.grade(M)
    return n


def huecos(W, net, cerca=34., aislada=75.):
    """Dos cabos a unos pasos, sin nada a lo que llegar: el que muere ahí sigue hasta la otra vía. La calle a la que solo se llega por una pista busca un poco más lejos: antes un trozo de calle nueva que asfaltar el monte."""
    from .network import SPEC, alarga
    from . import encuentros
    hw = lambda L: SPEC[L.kind][1]; n = 0; m = W.cfg.size; mal = None; sola = {id(W.roads[e["r"]]) for v in _sueltos(W, grafo(W), 2) for e in v if W.roads[e["r"]].kind == "calle"} if W.roads else ()
    for L in [L for L in W.roads if L.kind != "sendero" and not getattr(L, "interior", False)]:
        for e in (0, -1):
            p = L.p[e]
            if (p < 45).any() or (p > m - 45).any() or any(np.linalg.norm(p - q["p"]) < 30. for q in W.pois): continue
            best = None
            for M in W.roads:
                if M is L or M.kind == "sendero" or id(L) in sola and (id(M) in sola or NIVEL[M.kind] < 2): continue
                d = np.linalg.norm(M.p - p, axis=1)
                if id(L) in sola: k = min(3, len(L.p) - 1); t = p - L.p[k if e == 0 else -1 - k]; d = np.where((M.p - p) @ t > .4 * np.linalg.norm(t) * d, d, 1e9)          # el punto más cercano al que se llega sin doblar en seco
                i = int(d.argmin())
                if best is None or d[i] < best[0]: best = (float(d[i]), M.p[i].copy())
            if best is None or not 9. < best[0] < (aislada if id(L) in sola else cerca): continue
            mal = len(encuentros.montadas(W.roads, hw)) if mal is None else mal; H0, K0 = W.H.copy(), net.lock.copy(); foto = [(M, M.p, M.h, getattr(M, "x", []), getattr(M, "bridge", None)) for M in W.roads]
            if alarga(W, net, p.copy(), best[1]):
                if len(encuentros.montadas(W.roads, hw)) <= mal: n += 1; continue
                W.H, net.lock = H0, K0
                for M, p_, h_, x_, b_ in foto: M.p, M.h, M.x, M.bridge = p_, h_, x_, b_
    return n


def ordena(W, net, traza=True):
    """Una vuelta completa: huecos, lazos y clases. Con traza=False solo se bajan y suben clases, sin mover ni quitar vías."""
    g = huecos(W, net) if traza else 0; E = grafo(W); _destinos(W, E); s = set(lazos(W, E)) if traza else set(); m = empinados(W, E, s) if traza else []; nl = len(s); s |= set(m); z = [e for i, e in enumerate(E) if i not in s]; n = niveles(W, z); c = aplica(W, net, E, s); L = W.log.setdefault("jerarquía", {"huecos": 0, "lazos": 0, "empinados": 0, "suben_m": 0, "bajan_m": 0}); L["huecos"] += g; L["lazos"] += nl; L["empinados"] += len(m); L["suben_m"] += round(n["suben"]); L["bajan_m"] += round(n["bajan"]); return c + g


def faltas(W, minimo=25.):
    """Lo que rompe la jerarquía, para la auditoría: (falta, clase, etiqueta, x, z, metros)."""
    if not W.roads: return []
    E = grafo(W); out = []
    for k, que in ((3, "asfalto suelto"), (2, "camino suelto entre pistas"), (1, "pista suelta entre senderos")):
        for v in _sueltos(W, E, k):
            l = sum(e["l"] for e in v)
            if l >= minimo: e = max(v, key=lambda e: e["l"]); L = W.roads[e["r"]]; out.append((que, L.kind, L.tag, *L.p[(e["a"] + e["b"]) // 2].round().tolist(), round(l)))
    return out


def _sueltos(W, E, k):
    """Los trozos de red de clase k o más que no enganchan con la principal."""
    f, P = _principales(W, E, k); C = {}
    for e in E:
        if e["k"] >= k and not e["fijo"] and f(e["u"]) not in P: C.setdefault(f(e["u"]), []).append(e)
    return list(C.values())
