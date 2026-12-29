"""Lo que se pide por su número: valles, montañas, acantilados, ríos, brazos y lagos.

Nada de esto se pinta encima del mapa. Los valles y las montañas mandan en el levantamiento, y es la erosión la que los talla; los ríos salen de la red de
drenaje, y los que hacen falta de más entran ya crecidos por donde el terreno baja hacia dentro; un brazo sale de su río y vuelve a él, o al mar, siempre aguas
abajo; un lago ocupa una hoya con su umbral, y rebosa. Lo que no cabe no se fuerza: se queda en los que caben y el informe lo dice.

Sin pedir nada, este módulo no toca el mapa ni gasta un solo dado de los demás.
"""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from .core import CELL, Line, bil, near, noise, resample, rng, smooth01, tangents

RUMBO = {"s": np.pi / 2, "n": -np.pi / 2, "o": 0., "e": np.pi}          # hacia dónde sube un valle que baja a ese mar


def cuantos(x):
    """El número pedido, o None si no se ha pedido ninguno."""
    x = str(x).strip(); return int(x) if x.isdigit() else None


# ---------------------------------------------------------------- valles y montañas: se levantan antes de que llueva
def _eje(gx, gz, r, a, o, amp):
    """Un valle sinuoso: distancia a su eje y recorrido, de 0 en la boca a 1 en la cabecera."""
    u, v = np.cos(a), np.sin(a); s = (gx - .5) * u + (gz - .5) * v; t = -(gx - .5) * v + (gz - .5) * u; f1, f2, k1, k2 = r.uniform(1.1, 1.9), r.uniform(2.6, 4.2), *r.uniform(0, 6.3, 2); amp = amp * r.uniform(.6, 1.5)
    f = lambda s: amp * np.sin(2 * np.pi * f1 * s + k1) + .3 * amp * np.sin(2 * np.pi * f2 * s + k2) + o; q = np.linspace(-.7, .7, 57); y = f(q); p = np.c_[.5 + q * u - y * v, .5 + q * v + y * u]
    return np.abs(t - f(s)), np.clip(s + .7, 0, 1.4) / 1.4, p[((p > .06) & (p < .94)).all(1)]


def _rama(gx, gz, r, J, s0, a, amp):
    """Un valle que baja a otro: nace en la confluencia J, a la altura s0 de su recorrido, y sube en la dirección a."""
    u, v = np.cos(a), np.sin(a); x, z = gx - J[0], gz - J[1]; s, t = x * u + z * v, -x * v + z * u; f1, f2, k1, k2 = r.uniform(1.3, 2.2), r.uniform(3., 4.8), *r.uniform(0, 6.3, 2); amp = amp * r.uniform(.7, 1.5)
    f = lambda s: smooth01(s / .16) * (amp * np.sin(2 * np.pi * f1 * s + k1) + .3 * amp * np.sin(2 * np.pi * f2 * s + k2)); q = np.linspace(0, 1.1, 60); y = f(q); p = np.c_[J[0] + q * u - y * v, J[1] + q * v + y * u]
    return np.where(s > 0, np.abs(t - f(s)), np.hypot(x, z)), np.clip(s0 + np.maximum(s, 0) / 1.4, 0, 1.4), p[((p > .06) & (p < .94)).all(1)]


def convergen(gx, gz, r, a, n):
    """Un valle mayor y los que bajan a él, uno por cada lado y a distinta altura: todas las aguas acaban en la misma boca."""
    D, s, p = _eje(gx, gz, r, a, r.uniform(-.12, .12), .075); o = [(D, s, p)]; m = n - 1; lado = r.choice([-1, 1]); u = np.array([np.cos(a), np.sin(a)])
    for j in range(m):
        q = np.clip(-.24 + .50 * (j + .5) / m + r.uniform(-.10, .10) / m, -.30, .30); i = int(np.argmin(np.abs((p - .5) @ u - q))); J = p[i]; o.append(_rama(gx, gz, r, J, float((q + .7) / 1.4), a + lado * (-1) ** j * r.uniform(.72, 1.15), .05))
    return o


def valles(up, gx, gz, r, G, cfg, n):
    """Tantos valles como se piden, separados por divisorias. Con mar, todos bajan a él; sin mar, cada uno tiene su boca en el borde del mapa."""
    from .formas import salida
    a = RUMBO.get(cfg.sea_side, r.uniform(0, 2 * np.pi)); a = a + r.uniform(-.3, .3); C = np.ones(up.shape); S = np.zeros(up.shape); cerca = np.full(up.shape, 9.); boca = np.zeros(up.shape, bool); E = []; flanco = {1: r.uniform(.12, .21), 2: .115}.get(n, .27 / n); juntos = n > 1 and (cfg.encuentro == "juntos" or cfg.encuentro == "auto" and r.random() < .5); V = convergen(gx, gz, r, a, n) if juntos else []
    if juntos: flanco = {2: .13, 3: .105, 4: .085}.get(n, .07); G["juntos"] = True
    for i in range(n):
        o = 0. if juntos else r.uniform(-.16, .16) if n == 1 else ((i + .5) / n - .5) * .94 + r.uniform(-.13, .13) / n
        D, s, p = V[i] if juntos else _eje(gx, gz, r, a + r.uniform(-.24, .24) / max(1., n / 2), o, .11 / n ** .8); E.append(p); w = r.uniform(.012, .030) / n ** .5; C = np.minimum(C, smooth01((D - w) / (flanco * r.uniform(.85, 1.15)))); S = np.where(D < cerca, s, S); cerca = np.minimum(cerca, D); boca |= salida(D, s) if not juntos or not i else False
    if not cfg.sea_side: G["salida"] = boca; G["rumbo"] = a
    G["fondo"] = C; G["ejes"] = [q.tolist() for q in E]; return up * (.10 + .90 * C) * C + .012 + .05 * S


def cumbres(gx, gz, d_sea, r, n, libre):
    """Dónde va cada montaña: lejos de las demás, del mar y del fondo de los valles. Devuelve centros y sitio que tiene cada una."""
    q = r.uniform(.07, .93, (700, 2)); i = lambda A, p: A[np.clip(np.rint(np.interp(p[:, 1], gz[:, 0], np.arange(len(gz)))).astype(int), 0, len(gz) - 1), np.clip(np.rint(np.interp(p[:, 0], gx[0], np.arange(len(gx)))).astype(int), 0, len(gx) - 1)]
    peso = np.minimum(i(d_sea, q) / .16, 1.) * (.25 + .75 * i(libre, q)) if libre is not None else np.minimum(i(d_sea, q) / .16, 1.); q, peso = q[peso > .3], peso[peso > .3]
    if not len(q): return np.zeros((0, 2)), np.zeros(0)
    P = [q[int(np.argmax(peso * r.uniform(.6, 1., len(q)) - .5 * np.abs(q - .5).max(1)))]] if n > 1 else [q[int(np.argmax(peso - .9 * np.linalg.norm(q - .5, axis=1) + r.uniform(0, .12, len(q))))]]
    while len(P) < n:
        d = np.min([np.linalg.norm(q - p, axis=1) for p in P], 0); borde = np.minimum(np.minimum(q, 1 - q).min(1) + .10, .3); k = int(np.argmax(np.minimum(d, 2.2 * borde) * peso * r.uniform(.85, 1., len(q))))
        if d[k] < .11: break
        P.append(q[k])
    P = np.array(P); D = np.linalg.norm(P[:, None] - P[None], axis=2) + 9 * np.eye(len(P)); return P, np.minimum(D.min(1), .62)


def montanas(up, gx, gz, d_sea, r, dx, G, cfg, n):
    """Tantas montañas como se piden, cada una con su tamaño, su orientación y su contorno roto; entre una y otra, el monte bajo y los collados."""
    P, sitio = cumbres(gx, gz, d_sea, r, n, G.get("fondo")); M = np.zeros(up.shape); w = [noise(up.shape, dx, .55 * cfg.size, r, 3., 200) for _ in range(2)]
    for k, (p, s) in enumerate(zip(P, sitio)):
        R = float(np.clip(.52 * s, .07, .26)) * r.uniform(.88, 1.1); a = r.uniform(0, np.pi); e = r.uniform(.72, 1.); x, z = gx - p[0] + .16 * R * w[0], gz - p[1] + .16 * R * w[1]; u, v = x * np.cos(a) + z * np.sin(a), -x * np.sin(a) + z * np.cos(a)
        M = np.maximum(M, (1. if not k else r.uniform(.70, .96)) * np.clip(1 - np.hypot(u * e, v / e) / R, 0, 1) ** .95)
    G["montañas"] = [(float(a), float(b)) for a, b in P]; f = 1. if G.get("fondo") is None else .3 + .7 * G["fondo"]
    return up * .13 * (1 if G.get("fondo") is None else G["fondo"]) + f * M * (1.55 + .45 * np.minimum(up, 2.)) + .012


def levanta(up, gx, gz, d_sea, r, dx, G, cfg):
    """Pone los valles y las montañas pedidos en el levantamiento que traía el paisaje."""
    v, m = cuantos(cfg.valles), cuantos(cfg.montanas)
    if v is None and cfg.encuentro == "juntos" and (n := cuantos(cfg.rios)) != 0 and G["f"].get("tipo") not in ("cerros", "fiordo") and not G["mar"]: v = 2 if (n or 4) < 4 else 3          # para que las aguas se junten, el relieve tiene que llevarlas
    if v: up = valles(up, gx, gz, r, G, cfg, v)
    if m: up = montanas(up, gx, gz, d_sea, r, dx, G, cfg, m)
    return up


# ---------------------------------------------------------------- acantilados
PARTE = {"pocos": .24, "bastantes": .52, "muchos": .86}          # qué parte de la costa rompe en acantilado
CORTADOS = {"pocos": 2., "bastantes": 4., "muchos": 7.}          # tierra adentro: cuántos escarpes en un mapa de 2 km


def _grande(a, N): a = nd.zoom(a, N / a.shape[0], order=1)[:N, :N]; return np.pad(a, ((0, N - a.shape[0]), (0, N - a.shape[1])), mode="edge")


def costa_brava(H, nat, t, cfg, agua):
    """La costa, cortada a pico donde toca. t: metros a la orilla (negativos en el mar); nat: el terreno antes de tenderle la playa; agua: 1 junto a un cauce, donde la costa se abre."""
    q = str(cfg.acantilados); N = H.shape[0]; r = rng(cfg, "acantilados"); n8 = (N // 4 + 1,) * 2; f = lambda lam, lo: _grande(noise(n8, CELL * 4, lam, r, 2.6, lo), N)
    if q == "no":                                              # la ladera se tiende hasta el agua, pero conserva sus lomos y vaguadas
        b = nd.gaussian_filter(H, 11.); c = np.minimum(b, np.interp(t, [0, 25, 90, 220, 420, 900], [.5, 1.8, 13., 50., 130., 2e3])); c = nd.gaussian_filter(c, 9.); f = np.clip(c / np.maximum(b, .5), 0, 1); return np.where(t > 0, np.minimum(H, np.maximum(c + (H - b) * f * smooth01(t / 60.), .35)), H).astype(np.float32)
    n = f(620., 140.); orilla = np.abs(t) < 14
    if not orilla.any() or not (t > 0).any(): return H
    # todo se decide en la orilla y se lleva tierra adentro y mar afuera promediando la costa de alrededor, tanto más ancha cuanto más lejos: el cantil sigue la costa, no unas manchas, y no quedan aristas a mitad de camino entre dos orillas
    k = 4; o = (np.abs(t[::k, ::k]) < 7.).astype(np.float32); t8 = np.abs(t[::k, ::k]); capas = [(s, nd.gaussian_filter(o, s / 8.)) for s in (24., 60., 150., 380.)]
    def lleva(a, _=0):
        v = [nd.gaussian_filter(o * a[::k, ::k], s / 8.) / np.maximum(g, 1e-7) for s, g in capas]; u = np.interp(t8, [16., 70., 190., 480.], [0., 1., 2., 3.]); i = np.minimum(u.astype(int), 2); V = np.stack(v); L = np.take_along_axis(V, i[None], 0)[0]; M = np.take_along_axis(V, i[None] + 1, 0)[0]; return _grande((L + (M - L) * smooth01(u - i)).astype(np.float32), N)
    m = lleva(smooth01((n - np.quantile(n[orilla], 1 - PARTE[q])) / .85 + .5) * (1 - agua), 14.); alto = m * float(np.clip(cfg.relief * r.uniform(.17, .25), 9., 40.)) * np.clip(1. + .26 * lleva(f(420., 90.), 14.), .55, 1.5); w = np.clip(9. + 2.2 * lleva(f(130., 40.)), 5.5, 14.); pie = np.clip(3.5 + 3. * lleva(f(170., 50.)), .5, 10.); m = smooth01(m / .30)          # el pie, con su playita de cantos o sin ella
    cima = np.maximum(nat, alto * np.exp(-(np.maximum(t - 20., 0) / 260.) ** 2) + .35 * np.minimum(nat, alto)); tierra = .35 + (cima - .35) * smooth01((t - pie) / w); mar = np.maximum(-38., t * .17 - .6 * np.sqrt(np.maximum(-t, 0)))
    return (H * (1 - m) + np.where(t > 0, np.maximum(tierra, .35), np.minimum(H, mar)) * m).astype(np.float32)


def cortados(H, cfg):
    """Escarpes tierra adentro: un banco de roca dura que rompe la ladera siguiendo la curva de nivel y se pierde por los dos lados."""
    q = str(cfg.acantilados)
    if q in ("auto", "no"): return H, []
    n = CORTADOS[q] * (cfg.size / 2048) ** 1.3 * (.35 if cfg.sea_side else 1.); r = rng(cfg, "cortados"); n = int(round(n)); N = H.shape[0]; k = 8; hs = nd.gaussian_filter(H, 7.); h = hs[::k, ::k]; c = CELL * k; g = np.hypot(*np.gradient(h, c)); Z, X = np.mgrid[:h.shape[0], :h.shape[1]] * c; L = []
    peso = smooth01((g - .09) / .10) * (1 - smooth01((g - .42) / .2)) * (h > 14) * (np.minimum(np.minimum(X, Z), cfg.size - np.maximum(X, Z)) > 130); u = nd.gaussian_filter(_grande(noise((N // 4 + 1,) * 2, CELL * 4, 230, r, 2.8, 50), N), 4.); u2 = nd.gaussian_filter(u, 26.); z, x = np.mgrid[:N, :N].astype(np.float32) * CELL; H = H.astype(np.float32).copy()
    for _ in range(n):
        if peso.max() <= .05: break
        j = int(r.choice(peso.size, p=(peso / peso.sum()).ravel())); p = np.array([X.ravel()[j], Z.ravel()[j]]); peso = peso * smooth01((np.hypot(X - p[0], Z - p[1]) - 210) / 200); R = r.uniform(170, 330); S = float(np.clip(cfg.relief * r.uniform(.11, .19), 9., 32.)); a = np.maximum(((p - 1.5 * R) / CELL).astype(int), 0); b = np.minimum(((p + 1.5 * R) / CELL).astype(int), N); w = (slice(a[1], b[1]), slice(a[0], b[0]))
        d = np.hypot(x[w] - p[0], z[w] - p[1]) / R + .15 * u2[w]; m = 1 - smooth01((d - .30) / .85); ancho = float(np.clip(g.ravel()[j] * r.uniform(7., 11.), .9, 4.)); s = smooth01((hs[w] + 1.1 * u[w] - hs[int(p[1] / CELL), int(p[0] / CELL)]) / ancho + .5); H[w] += (m * S * (s - .35)).astype(np.float32); L.append((float(p[0]), float(p[1]), round(S, 1)))
    return H, L


# ---------------------------------------------------------------- lagos
def hoyas(W, n):
    """Las hoyas donde estarán los lagos pedidos: en rellanos y fondos, lejos del borde y del mar, cada una con su contorno y su umbral. El agua la pone después terrain.lagos."""
    cfg = W.cfg; H = W.H; T = cfg.size; r = rng(cfg, "lagos pedidos"); e = (T / 2048) ** .45; k = 4; c = CELL * k; h = nd.gaussian_filter(H, 3.)[::k, ::k]; Z, X = np.mgrid[:h.shape[0], :h.shape[1]] * c; borde = np.minimum(np.minimum(X, Z), T - np.maximum(X, Z)); mar = nd.distance_transform_edt(h > .8) * c if (h <= .8).any() else np.full(h.shape, 1e4)
    W.hoyas = []; duda = noise(h.shape, c, 700, r, 2.6, 80)
    for i in range(n):
        for R in ((r.uniform(62, 98) if not i else r.uniform(30, 70)) * e * f for f in (1., .72, .5)):          # si no cabe uno grande, uno menor
            lado = 2 * int(np.ceil(1.15 * R / c)) + 1; des = nd.maximum_filter(h, lado) - nd.minimum_filter(h, lado); hundido = nd.gaussian_filter(h, 1.6 * R / c) - h; nota = des - 1.3 * np.clip(hundido, -6, 8) + 1.6 * duda; mal = (borde < 1.3 * R + 60) | (mar < 1.3 * R + 70) | (des > min(.24 * R, 13.))
            for q, R2 in W.hoyas: mal |= np.hypot(X - q[0], Z - q[1]) < 1.35 * (R + R2) + 70
            if not mal.all(): break
        else: break
        j = int(np.argmin(np.where(mal, 1e9, nota))); p = np.array([X.ravel()[j], Z.ravel()[j]], float); W.hoyas.append((p, R)); m = 2.1 * R + 60; a = np.maximum(((p - m) / CELL).astype(int), 0); b = np.minimum(((p + m) / CELL).astype(int) + 1, W.n); w = (slice(a[1], b[1]), slice(a[0], b[0])); z, x = np.mgrid[w] * CELL
        g = r.uniform(0, np.pi); f = r.uniform(.74, 1.); u, v = (x - p[0]) * np.cos(g) + (z - p[1]) * np.sin(g), -(x - p[0]) * np.sin(g) + (z - p[1]) * np.cos(g); lob = nd.zoom(noise((z.shape[0] // 4 + 3, z.shape[1] // 4 + 3), CELL * 4, 2.2 * R, r, 3., .9 * R), 4, order=1)[:z.shape[0], :z.shape[1]]; dentro = np.hypot(u * f, v / f) + .20 * R * np.clip(lob, -1.7, 1.7) < R
        lb = nd.label(dentro)[0]; dentro = nd.binary_fill_holes(lb == lb[tuple(np.clip(((p[::-1] / CELL) - a[::-1]).astype(int), 0, np.array(lb.shape) - 1))]); a_, b_ = np.maximum(a - 60, 0), np.minimum(b + 60, W.n); dentro = np.pad(dentro, ((a[1] - a_[1], b_[1] - b[1]), (a[0] - a_[0], b_[0] - b[0]))); w = (slice(a_[1], b_[1]), slice(a_[0], b_[0])); d = (nd.distance_transform_edt(~dentro) - nd.distance_transform_edt(dentro)) * CELL; o = H[w]; anillo = (d > 0) & (d < 16); y = float(np.quantile(o[anillo], .10)) - .05; hondo = r.uniform(2.2, 4.6) * (R / 60) ** .5
        orilla = y + np.interp(d, [0, 9, 26, 60, 140, 400], [.12, .75, 5.5, 21., 90., 900.]); fondo = y - .5 - hondo * smooth01(-d / (.55 * R)); o_ = np.where(d <= 0, fondo, np.maximum(np.minimum(o, orilla), y + .12 - np.maximum(d - 9., 0) * .22 - np.maximum(d - 60., 0) ** 2 * .006)); H[w] = o_.astype(H.dtype)          # la ladera de alrededor se rebaja o se recrece cada vez menos: al llegar al borde de lo tocado ya no cambia nada
    W.land = H > 0; return W


# ---------------------------------------------------------------- ríos
def entradas(W, h, b_, base, wt, n, r, juntos=False):
    """Ríos que llegan de fuera: entran por donde el borde del mapa baja hacia dentro. Cada puerta que se elige deja de ser desagüe y trae el agua de su cuenca."""
    from .terrain import fill_receivers
    c = 4.; ny, nx = h.shape; T = W.cfg.size; s = np.arange(40, nx - 40, 8); L = [np.c_[s, np.zeros(len(s), int)], np.c_[s, np.full(len(s), ny - 1)], np.c_[np.zeros(len(s), int), s], np.c_[np.full(len(s), nx - 1), s]]; C = []
    for l in L:
        y = nd.gaussian_filter1d(h[l[:, 1], l[:, 0]], 1.5); v = np.minimum(np.roll(y, 9), np.roll(y, -9)) - y; fondo = (y == nd.minimum_filter1d(y, 9)) & (y > 3.); C += [(tuple(l[i]), float(v[i])) for i in np.nonzero(fondo)[0]]
    if not C: return b_, []
    libre = b_.copy(); ventana = lambda q: (slice(max(q[1] - 24, 0), q[1] + 25), slice(max(q[0] - 24, 0), q[0] + 25))
    for q, _ in C: libre[ventana(q)] = False
    if not libre.any() and not base.any(): return b_, []
    rec, _, _ = fill_receivers(h, base | libre, c); E = []; pisado = np.zeros(h.size, bool)
    def baja(q):
        k = q[1] * nx + q[0]; P = [k]
        while rec[k] != k and not pisado[rec[k]] and len(P) < 40000: k = rec[k]; P.append(k)
        return np.array(P)
    tronco = juntos and wt.max() > 1e6
    if tronco: pisado[baja(np.unravel_index(int(wt.argmax()), wt.shape)[::-1])] = True          # el río mayor ya entra por la cabecera
    for _ in range(n):
        M = None
        for q, v in C:
            if any(np.hypot(q[0] - e[0], q[1] - e[1]) * c < .20 * T for e in E): continue
            P = baja(q); x, z = P % nx * c, P // nx * c; orla = float((np.minimum(np.minimum(x, z), T - np.maximum(x, z)) < 45).mean()); largo = len(P) * c
            llega = bool(pisado[rec[P[-1]]]); suelto = juntos and (tronco or len(E)) and not llega
            if largo < (.30 if not juntos else .18) * T or orla > .30 or suelto: continue
            nota = min(largo / T, 1.4) * (1 - orla) * r.uniform(.8, 1.) + .02 * np.clip(v, 0, 10)
            if M is None or nota > M[0]: M = nota, q, P
        if M is None: break
        E.append(M[1]); pisado[M[2]] = True
    for q in E: b_[ventana(q)] = False; wt[q[1], q[0]] += r.uniform(.8, 2.6) * 1e6
    return b_, E


def escoge(paths, seen, A, n, c, nx, modo="auto"):
    """De todos los cauces que da la red, los n que más cuentan: largos, con agua y lejos unos de otros. Un afluente solo vale si vale el río al que va.
    modo: juntos, solo los que acaban en un mismo río; sueltos, ninguno que desemboque en otro."""
    if not paths or n >= len(paths) and modo == "auto": return paths, seen
    P = [np.c_[np.array(q) % nx, np.array(q) // nx] * c for q in paths]; padre = [seen.get(q[-1], -1) for q in paths]; padre = [-1 if j == i else j for i, j in enumerate(padre)]; V = np.array([len(q) * c * (max(A[q[max(len(q) - 3, 0)]], 1.) / 1e6) ** .22 for q in paths]); van = []; raiz = list(range(len(paths)))
    for i in range(len(paths)):
        while padre[raiz[i]] >= 0: raiz[i] = padre[raiz[i]]
    vale = np.ones(len(paths), bool)
    if modo == "sueltos": vale = np.array(padre) < 0
    elif modo == "juntos": vale = np.array(raiz) == max(set(raiz), key=lambda k: float(np.sort(V[np.array(raiz) == k])[::-1][:n].sum()))
    while len(van) < n:
        M = None
        for i in range(len(paths)):
            if i in van or not vale[i] or padre[i] >= 0 and padre[i] not in van: continue
            f = 1. if not van else float(np.clip(np.median(np.min([cKDTree(P[j][::4]).query(P[i][::6])[0] for j in van], 0)) / 170., .15, 1.))
            if M is None or V[i] * f > M[0]: M = V[i] * f, i
        if M is None: break
        van.append(M[1])
    van.sort(); new = {i: k for k, i in enumerate(van)}; return [paths[i] for i in van], {q: new[i] for q, i in seen.items() if i in new}


# ---------------------------------------------------------------- brazos
def _curva(q):
    """Lo que se tuerce la línea cada cinco metros, suavizado."""
    t = tangents(q); return np.abs(nd.gaussian_filter1d(np.gradient(np.unwrap(np.arctan2(t[:, 1], t[:, 0]))), 2.)) / 5.


def _lateral(R, a, b, lado, comba, ancho):
    """Un brazo que deja el río en a y vuelve en b, con una isla en medio. Las puntas salen y entran en ángulo agudo, siguiendo la corriente."""
    p = R.p[a:b + 1]; t = tangents(np.c_[nd.gaussian_filter1d(R.p[:, 0], 5.), nd.gaussian_filter1d(R.p[:, 1], 5.)])[a:b + 1]; u = np.linspace(0, 1, len(p)); q = p + np.c_[-t[:, 1], t[:, 0]] * (lado * comba * np.sin(np.pi * u) ** .72)[:, None]; q = np.c_[nd.gaussian_filter1d(q[:, 0], 2.5, mode="nearest"), nd.gaussian_filter1d(q[:, 1], 2.5, mode="nearest")]; q[0], q[-1] = p[0], p[-1]; return q


def brazos(W, H, n, r, traza):
    """Bifurcaciones: el río se parte y se vuelve a juntar, o se abre en dos bocas antes del mar. Solo en vega llana, donde el agua puede de verdad elegir camino. traza(L) lo suma al valle que se va a tallar."""
    from .terrain import AGUA
    T = W.cfg.size; e = (T / 2048) ** .3; hechos = []; R0 = list(W.rivers); hs = nd.gaussian_filter(H, 4.); lg = nd.binary_dilation(W.lake[::4, ::4], iterations=2).astype(np.float32).repeat(4, 0).repeat(4, 1)[:W.n, :W.n] if np.shape(getattr(W, "lake", None)) and W.lake.any() else None
    def cuesta(q, y, w):
        """Metros de más que habría que excavar, y si el sitio vale."""
        if (q < 50).any() or (q > T - 50).any() or _curva(q)[4:-4].max(initial=0) > 1 / 16.: return 1e9
        if lg is not None and near(lg, q).max() > .1: return 1e9          # dentro de un lago no hay brazo que valga
        z = np.max([near(hs, q + np.c_[-tangents(q)[:, 1], tangents(q)[:, 0]] * o) for o in (-w - 4., 0., w + 4.)], 0) - y; return float(np.maximum(z - 1.6, 0).mean() + .35 * np.maximum(z - 7., 0).max() + .8 * np.maximum(-z - 1.2, 0).mean())
    def solo(q, w, R, cola):
        """Fuera de las puntas, el brazo no roza ningún cauce: la isla tiene cuerpo."""
        m = q[cola:-cola] if cola else q; s = min((float((cKDTree(M.p).query(m)[0] - M.w.max() - w).min()) for M in W.rivers if M is not R), default=1e3); return s > 30.
    for _ in range(n):
        M = None
        for R in R0:
            if len(R.p) < 60 or getattr(R, "canal", False): continue
            wr = float(np.median(R.w))
            for _k in range(90 if R.main else 40):
                largo = r.uniform(190, 430) * e; m_ = int(largo / 5); a = int(r.integers(8, max(9, len(R.p) - m_ - 10))); b = a + m_
                if b > len(R.p) - 10 or any(h_[0] is R and a < h_[2] + 14 and b > h_[1] - 14 for h_ in hechos): continue
                w = wr * r.uniform(.55, .82); lado = r.choice([-1, 1]); comba = max(largo * r.uniform(.15, .25), 2 * (wr + w) + 20.); q = _lateral(R, a, b, lado, comba, w); y = np.interp(np.linspace(0, 1, len(q)), np.linspace(0, 1, m_ + 1), R.y[a:b + 1])
                d = cKDTree(R.p).query(q)[0]; cu = len(q) // 4
                if d[cu:-cu].min() < R.w[a:b + 1].max() + w + 13.: continue          # una isla más estrecha sería una raya de tierra
                k = cuesta(q, y, w)
                if k < 1e8 and (M is None or k - .004 * largo < M[0]) and solo(q, w, R, cu): M = k - .004 * largo, R, a, b, q, y, w, k
            if R.p[-1].min() > 60 and R.p[-1].max() < T - 60 and near(H, R.p[-1:])[0] < .3 and not any(h_[0] is R and h_[3] for h_ in hechos):          # segunda boca
                for _k in range(40):
                    a = len(R.p) - int(r.uniform(230, 520) * e / 5)
                    if a < 10 or any(h_[0] is R and a < h_[2] + 14 for h_ in hechos): continue
                    t = tangents(R.p)[a]; g = r.choice([-1, 1]) * r.uniform(.55, .95); L = (len(R.p) - a) * 5. * r.uniform(1., 1.5); s = np.linspace(0, 1, int(L / 5))[1:, None]; v = np.array([t[0] * np.cos(g) - t[1] * np.sin(g), t[0] * np.sin(g) + t[1] * np.cos(g)]); q = np.vstack([R.p[a], R.p[a] + (t * s * (1 - s) + v * s * s) * L]); mar = np.nonzero(near(H, q) < -.4)[0]
                    if not len(mar) or mar[0] < 24: continue
                    q = q[:mar[0] + 5]; w = wr * r.uniform(.6, .9); y = R.y[a] * (1 - np.linspace(0, 1, len(q))) ** .9; d = cKDTree(R.p).query(q)[0]
                    if d[len(q) // 3:].min() < wr + w + 14.: continue
                    k = cuesta(q[:-5], y[:-5], w)
                    if k < 1e8 and (M is None or k - 1.2 < M[0]): M = k - 1.2, R, a, len(R.p) - 1, q, y, w, k
        if M is None or M[-1] > 4.5: break
        _, R, a, b, q, y, w, k = M; mar = near(H, q[-1:])[0] < -.3; s = np.full(len(q), w / AGUA[0]); L = Line("río", q, np.zeros(len(q)), main=False); L.sc = s; L.w = AGUA[0] * s; L.y = np.minimum.accumulate(y); L.h = L.y - AGUA[1] * np.sqrt(s); L.canal = True; L.brazo = True; W.rivers.append(L); traza(L); hechos.append((R, a, b, bool(mar)))
    W.log["brazos"] = len(hechos); return W


def recuento(W):
    """Lo que de verdad ha quedado de cada cosa pedida: para el informe."""
    c = W.cfg; o = {}
    if cuantos(c.rios) is not None: o["rios"] = len(_propios(W)) if (W.geo.get("f") or {}).get("tipo") != "delta" else len(W.rivers)
    if cuantos(c.brazos) is not None: o["brazos"] = W.log.get("brazos", 0) if (W.geo.get("f") or {}).get("tipo") != "delta" else sum(not getattr(L, "canal", False) for L in W.rivers) - 1
    if cuantos(c.lagos) is not None: o["lagos"] = sum(l.get("clase") == "lago" for l in W.lakes) - bool(getattr(W, "presa", None))
    if cuantos(c.montanas) is not None: o["montanas"] = sum(_cumbre(W, np.array(p)) for p in W.geo.get("montañas", ()))
    if cuantos(c.valles) is not None: o["valles"] = sum(_hondo(W, np.array(q)) for q in W.geo.get("ejes", ()))
    if c.encuentro in ("juntos", "sueltos"): o["encuentro"] = encuentros(W)
    if str(c.acantilados) in PARTE: o["acantilados"] = [round(cantil(W) * 100), W.log.get("cortados", 0)]
    return o


def _propios(W):
    """Los ríos, sin contar los brazos ni dos veces el que cruza un embalse."""
    return [i for i, L in enumerate(W.rivers) if not getattr(L, "brazo", False) and not getattr(L, "sale", False)]


def encuentros(W):
    """[ríos que acaban en el que más recoge, contándolo; ríos en total]."""
    R = _propios(W); s = next((i for i, L in enumerate(W.rivers) if getattr(L, "sale", False)), None)
    def fin(i, n=0): u = getattr(W.rivers[i], "une", None); u = (s,) if u is None and s is not None and getattr(W.rivers[i], "vaso", False) else u; return i if u is None or n > 40 else fin(u[0], n + 1)
    F = [fin(i) for i in R]; return [max((F.count(k) for k in F), default=0), len(F)]


def _cumbre(W, p):
    """¿Se ve esa montaña? Su cima domina el terreno que la rodea por casi todos los lados."""
    T = W.cfg.size; h = nd.gaussian_filter(W.H[::4, ::4], 2.); c = 4 * CELL; Z, X = np.mgrid[:h.shape[0], :h.shape[1]] * c; q = np.where(np.hypot(X - p[0] * T, Z - p[1] * T) < .07 * T, h, -1e9); z, x = np.unravel_index(int(q.argmax()), q.shape); a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    R = np.array([[X[0, x] + np.cos(a) * u, Z[z, 0] + np.sin(a) * u] for u in np.linspace(.05, .22, 8) * T]).transpose(0, 2, 1); v = np.where(((R > 0) & (R < T - c)).all(2), near(h.repeat(4, 0).repeat(4, 1)[:W.n, :W.n], np.clip(R, 0, T - c - 1).reshape(-1, 2)).reshape(R.shape[:2]), np.nan); return bool(np.nanmean(np.nanmin(np.where(np.isnan(v), q.max(), v), 0) < q.max() - .16 * W.cfg.relief) > .6)


def _hondo(W, p):
    """¿Se ve ese valle? A la mayor parte de su recorrido, el fondo queda claramente por debajo de lo que tiene a los lados."""
    if len(p) < 6: return False
    p = p * W.cfg.size; t = tangents(p); T = W.cfg.size; k = 8; d = nd.distance_transform_edt(W.H[::k, ::k] > .5) * CELL * k if (W.H <= .5).any() else np.full((W.n // k + 1,) * 2, 1e4); van = d[tuple(np.minimum(p[:, ::-1] / (CELL * k), min(d.shape) - 1).astype(int).T)] > .10 * T          # en la llanura de la costa ya no hay laderas
    if van.sum() < 5: return False
    p, t = p[van], t[van]; n = np.c_[-t[:, 1], t[:, 0]]; h = nd.gaussian_filter(W.H, 8.); en = lambda q: near(h, np.clip(q, 0, W.cfg.size - 2)); o = np.linspace(40, (.36 if len(W.geo["ejes"]) == 1 else .24) * T, 14); alto = min(max(.08 * W.cfg.relief, 3.5), 50.); fondo = np.min([en(p + n * u) for u in (-60., -30., 0., 30., 60.)], 0); return bool(((np.max([en(p + n * u) for u in o], 0) - fondo > alto) & (np.max([en(p - n * u) for u in o], 0) - fondo > alto)).mean() > .45)


def cantil(W):
    """Qué parte de la orilla del mar cae a pico."""
    H = W.H[::2, ::2]; mar = H < 0
    if not mar.any(): return 0.
    d = nd.distance_transform_edt(~mar) * CELL * 2; s = np.degrees(np.arctan(np.hypot(*np.gradient(H, CELL * 2)))); orilla = (d > 0) & (d < 5); return float((nd.maximum_filter(np.where((d > 0) & (d < 45), s, 0), 11) > 46)[orilla].mean())
