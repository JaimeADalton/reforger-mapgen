"""Islotes naturales: los trozos de costa que el mar dejó sueltos. Los hace el terreno, no una obra: existen haya o no alguien que los ocupe.

Cada uno nace como el resto del relieve: una planta con cabos y calas, levantada poco a poco mientras la lluvia la gasta (el mismo proceso que talla las sierras,
terrain.evolve), y un mar que la muerde por la banda por donde rompe el temporal. De ahí salen, sin dibujarlos, una cara brava con cantiles y otra mansa donde se
puede desembarcar. Cinco hechuras: rasa (vieja plataforma marina, llana y con cantil), cabezo (la misma plataforma
alrededor de un cerro que resistió), cuesta (estratos inclinados), lomo (cresta) y peñas (dos cabezos y un collado)."""
import numpy as np
from scipy import ndimage as nd
from skimage.morphology import reconstruction

from . import formas
from .core import CELL, noise, rng, smooth01

HECHURAS = {"rasa": .26, "cabezo": .28, "cuesta": .2, "lomo": .13, "peñas": .13}


def planta(r, R, hechura):
    """Planta de una isla de radio medio R en la malla del mapa, centrada en ella: distancia con signo a su orilla, en metros."""
    n = int(np.ceil((R * 1.75 + 110) / CELL)); g = np.arange(-n, n + 1) * CELL; X, Z = np.meshgrid(g, g); sh = X.shape; a = r.uniform(0, 2 * np.pi); D = lambda t, l: np.array([np.cos(a + t), np.sin(a + t)]) * l * R
    if hechura == "peñas": q = r.uniform(.42, .58); T = [(D(0, q), D(r.uniform(-.8, .8), q * .75), r.uniform(.5, .62) * R, .42 * R), (D(np.pi, q), D(np.pi + r.uniform(-.9, .9), q * .8), r.uniform(.42, .55) * R, .36 * R), (D(0, q * .8), D(np.pi, q * .8), .36 * R, .3 * R)]
    elif hechura == "lomo": m = 4; t = np.cumsum(r.normal(0, .34, m)); t -= t.mean(); P = np.cumsum([D(x, .5) for x in t], 0); P -= P.mean(0); e = r.uniform(.4, .6, m) * R; T = [(P[i], P[i + 1], e[i], e[i + 1]) for i in range(m - 1)]
    else: q = r.uniform(.1, .4); T = [(D(0, q), D(np.pi + r.uniform(-.5, .5), q), r.uniform(.66, .86) * R, r.uniform(.54, .78) * R)] + [(D(x, .3), D(x + r.uniform(-.3, .3), r.uniform(.8, 1.02)), r.uniform(.36, .5) * R, r.uniform(.16, .26) * R) for x in r.uniform(0, 6.28, int(r.integers(1, 3)))]
    d = np.full(sh, -9e3)
    for A, B, x, y in T: d = np.maximum(d, formas._tramo(X, Z, A, B, x, y))
    for _ in range(int(r.integers(1, 3))):                     # la cala: un bocado que el mar abre donde la roca es más blanda
        t = r.uniform(0, 6.28); c = D(t, r.uniform(.85, 1.05)); d = np.minimum(d, -formas._tramo(X, Z, c, D(t + r.uniform(-.3, .3), r.uniform(.5, .66)), r.uniform(.16, .26) * R, .09 * R))
    d = nd.gaussian_filter(d, 5.) + R * (.07 * noise(sh, CELL, R * .9, r, 3., 70) + .02 * noise(sh, CELL, 70, r, 2.6, 18)); l, k = nd.label(d > 0)
    if k > 1: a_ = np.bincount(l.ravel()); a_[0] = 0; d = np.where((d > 0) & (l != a_.argmax()), -1., d)
    M = nd.binary_fill_holes(d > 0); return X, Z, nd.gaussian_filter((nd.distance_transform_edt(M) - nd.distance_transform_edt(~M)) * CELL, 1.5)


def talla(r, R, alto, hechura):
    """La isla entera, fondo incluido: (X, Z, cota sobre el mar). El temporal viene de un rumbo y por ahí la costa es un cantil."""
    from .terrain import evolve
    X, Z, dt = planta(r, R, hechura); sh = X.shape; k = 4; d8 = dt[::k, ::k]; M = d8 > 0; s8 = M.shape; b = r.uniform(0, 2 * np.pi); s = (X * np.cos(b) + Z * np.sin(b)) / R          # s > 0: la banda del temporal
    up = np.exp(.6 * noise(s8, 8., R, r, 3.2, 60)) * (.3 + .7 * smooth01(d8 / (R * .5))); K = .03 * np.exp(.4 * noise(s8, 8., 120, r, 2.6, 30)); tal = np.tan(np.radians(np.clip(30 + 4 * noise(s8, 8., 120, r, 2.4), 22, 40)))
    h = evolve(np.where(M, 1. + .4 * r.random(s8), 0.), np.where(M, up, 0.), K, ~M, 8., 40, 2.4, tal, .16); h = nd.zoom(nd.gaussian_filter(h, .8), (np.array(sh) - 1) / (np.array(s8) - 1), order=3)[:sh[0], :sh[1]] if s8[0] * k - k + 1 == sh[0] else nd.map_coordinates(nd.gaussian_filter(h, .8), np.mgrid[:sh[0], :sh[1]] / k, order=3, mode="nearest"); h = np.maximum(h, 0) * alto / max(float(np.percentile(h[dt > 0], 97)), 1e-3); suave = lambda e, l: noise(sh, CELL, e, r, 3., l)
    if hechura == "rasa": cima = alto * (.8 + .10 * s + .045 * suave(R, 60)); h = np.where(h > cima, cima + (h - cima) * .12, h); h = np.maximum(h, cima * smooth01((dt - 4.) / (.42 * R)) - .16 * np.maximum(cima - h, 0))          # la plataforma que la ola cepilló hace milenios: arriba, casi llana y con vaguadas someras
    elif hechura == "cuesta": cima = alto * np.clip(.62 + .44 * s, .2, 1.12); h = np.where(h > cima, cima + (h - cima) * .2, h); h = np.maximum(h, cima * smooth01((dt - 3.) / (.45 * R)) - .22 * np.maximum(cima - h, 0))
    elif hechura == "cabezo":                                  # plataforma a media altura y, descentrado, el cerro que la ola no llegó a comerse
        q = nd.gaussian_filter(np.maximum(dt, 0), 12.) + 9. * suave(R, 90); i = np.unravel_index(int(np.argmax(np.where(dt > .34 * R, q, -99.))), sh); t = r.uniform(0, 6.28); c = np.array([X[i], Z[i]]) + r.uniform(.05, .22) * R * np.array([np.cos(t), np.sin(t)]); e = r.uniform(1.15, 1.7); u, v = (X - c[0]) * np.cos(t) + (Z - c[1]) * np.sin(t), (Z - c[1]) * np.cos(t) - (X - c[0]) * np.sin(t); d = np.hypot(u / e, v * e ** .5) * (1 + .12 * suave(110, 30)); rk = r.uniform(.30, .42) * R; cima = alto * r.uniform(.42, .56) * (1 + .1 * s + .05 * suave(R, 60)); w = smooth01((rk * 1.25 - d) / (rk * .8)); h = np.where(h > cima, cima + (h - cima) * (.1 + .25 * w), h); h = np.maximum(h, cima * smooth01((dt - 4.) / (.36 * R)) - .16 * np.maximum(cima - h, 0)); h = h + np.maximum(alto - h, 0) * w * (.86 + .07 * suave(60, 16)) * smooth01(dt / 16.)
    # el borde: por la banda brava la ladera se corta a pico; por la mansa baja hasta una playa o un cantil bajo de tierra
    brava = smooth01((s + .3 + .32 * suave(130, 40)) / .8); ancho = 7. + (1 - brava) * R * .36; h = h * smooth01((dt + 2.) / ancho); h = np.maximum(h, brava * np.minimum(np.minimum(alto * .5, .8 * np.maximum(h, 0) + 3.), 1.7 * dt) + (1 - brava) * np.minimum(dt * .07, 1.6)); h = np.where(dt > 0, nd.gaussian_filter(np.maximum(h, .3), .8), 0.)
    h = np.where(dt > 0, np.maximum(h, .3), 0.); h = np.maximum(h, reconstruction(np.where(dt > 0, h.max(), h), h, method="erosion") * (dt > 0) - .12)          # ningún hoyo sin salida: la lluvia los habría colmado
    f = np.maximum(-dt, 0); mar = nd.gaussian_filter(np.interp(f, [0., 10., 40., 100., 200.], [.3, 2., 8., 22., 44.]) * (.7 + .5 * brava), 3.); T = np.where(dt > 0, h, -np.maximum(mar - .9 * np.exp(-f / 9.), .3)); return X, Z, T + (nd.gaussian_filter(T, 1.) - T) * np.exp(-(dt / 7.) ** 2)          # la malla es de 2 m: sin esto la orilla sale en dientes de sierra


def siembra(W):
    """Cuántos islotes caben en este mar y dónde: a la vista de la costa, nunca pegados a ella ni al borde del mapa."""
    cfg = W.cfg; r = rng(cfg, "islotes"); H = W.H; agua = float((H < -1).mean()); W.log["islotes"] = []; pedida = str(cfg.isla_fortificada) not in ("auto", "no", "0", "")
    if agua < .05 or not cfg.sea_side: return
    n = int(r.choice([0, 1, 2, 3], p=[.22, .36, .27, .15] if agua > .12 else [.5, .4, .1, 0.])); n = max(n, 1) if pedida or agua > .12 and r.random() < .5 else n; k = 8; c = CELL * k; m = W.n; S = cfg.size; sitios = []
    g = np.arange(H[::k, ::k].shape[0]) * c; X, Z = np.meshgrid(g, g); borde = np.minimum.reduce([X, Z, S - X, S - Z]); fuera = nd.distance_transform_edt(H[::k, ::k] <= .1) * c
    for i in range(n):
        for _ in range(12):
            R = float(r.uniform(150, 215) if i == 0 and (pedida or r.random() < .6) else r.uniform(100, 190)) * (1. if agua > .12 or pedida else .8); hec = [*HECHURAS][int(r.choice(len(HECHURAS), p=list(HECHURAS.values())))]; hec = "cabezo" if i == 0 and r.random() < .4 else hec; ok = (fuera > R * 1.3 + 75.) & (borde > R * 1.35 + 40.)
            for q, e in sitios: ok &= np.hypot(X - q[0], Z - q[1]) > (R + e) * 1.25 + 60.
            if ok.any(): break
        if not ok.any(): break
        w = np.where(ok, np.exp(-((fuera - R - r.uniform(130, 420)) / 170.) ** 2) + .02, 0.); j = int(r.choice(w.size, p=(w / w.sum()).ravel())); p = np.array([X.ravel()[j], Z.ravel()[j]]) + r.uniform(-9, 9, 2); alto = float(np.clip(r.lognormal(np.log(19.), .32), 11., 40.)) * (R / 155.) ** .4; pon(W, p, R, alto, hec, r); sitios.append((p, R)); W.log["islotes"].append([hec, round(R), round(alto)])
    W.land = W.H > 0


def pon(W, p, R, alto, hechura, r):
    """La isla se asienta en el fondo: emerge de él con su propio talud, sin escalón donde los dos se encuentran."""
    X, Z, h = talla(r, R, alto, hechura); o = np.rint(p / CELL).astype(int); n = h.shape[0] // 2; lo, hi = np.maximum(o - n, 0), np.minimum(o + n + 1, W.n); w = (slice(lo[1], hi[1]), slice(lo[0], hi[0])); h = h[lo[1] - o[1] + n: hi[1] - o[1] + n, lo[0] - o[0] + n: hi[0] - o[0] + n]; sh = h.shape; k = max(sh); s = np.hypot(*np.gradient(nd.gaussian_filter(h, 2.), CELL)); H = W.H[w].astype(float)
    e = nd.distance_transform_edt(h <= 0) * CELL; h = np.where(h < 0, h - .0026 * np.maximum(e - 32., 0) ** 2, h)          # lejos de la orilla el talud se hunde bajo cualquier fondo: el trozo cuadrado no levanta el mar que lo rodea
    n1 = noise((k, k), CELL, 60, r, 3.4, 5)[:sh[0], :sh[1]]; h = np.where(h > 0, h + n1 * (.05 + .42 * smooth01((s - .14) / .5)) * np.clip(h / 6, 0, 1), h); t = np.clip((h - H) / 16. + .5, 0, 1); N = np.where(h > .2, np.maximum(h, H), np.where(H > -.25, H, np.minimum(H * (1 - t) + h * t + 4. * t * (1 - t), -.25)))
    z, x = np.mgrid[w]; b = np.minimum.reduce([z - (o[1] - n), o[1] + n - z, x - (o[0] - n), o[0] + n - x]) * CELL; N = np.where(h > .2, N, H + (N - H) * smooth01(b / 44.)); W.H[w] = N.astype(W.H.dtype)          # el talud muere en el fondo antes de llegar al borde del trozo
