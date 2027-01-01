"""Isla fortificada: una guarnición que ocupa un islote que ya estaba ahí.

El islote lo hace el terreno (islotes.py, o el propio archipiélago); aquí solo se lee y se ocupa. De las referencias (la ciudadela de Zimnitrita, el penal de la
bahía en Golden Gate, la fortaleza de Worthy; docs/INSTALACIONES.md):

· el recinto mayor va en el rellano más ancho que da la isla, a media altura, y su muro sigue la curva de nivel hasta el borde del cantil;
· encima, si queda monte, una ciudadela más pequeña con el mando y la radio, colgada sobre el patio: se sube por escaleras pegadas al muro;
· se desembarca en la cala más abrigada de la banda de tierra, y un solo vial sube de allí al portón por donde la ladera lo permite;
· lo que dispara mira a mar abierto desde un cabo, y en las demás puntas hay puestos de centinela unidos por una senda de ronda;
· el resto de la isla se queda como estaba: roca, pinos y viento.

No llega ninguna carretera: se va en barco o en helicóptero. Ejes propios: el portón en el origen y +z hacia dentro del recinto mayor."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from . import aerodromo, bases, niveles as T_
from .core import bil, CELL, fuera, resample, rng, smooth01
from .obra import area_, bear, box, foot, mio, piezas, quad, rot, uno

bases.PROGRAMA["isla"] = [("electricidad", (1, 1), 0.7), ("guardia", (1, 1), 1.), ("barracón", (1, 2), .9), ("jefatura", (1, 1), .8), ("dormir", (0, 1), .6), ("mando", (1, 1), 1.), ("munición", (1, 1), 1.), ("refugio", (1, 1), .75), ("cobertizo", (1, 2), .9), ("cubeto", (1, 1), .6), ("suministros", (1, 2), 1.), ("combustible", (1, 1), .9), ("generador", (1, 1), 1.), ("radio", (1, 1), 1.), ("agua", (1, 1), .9), ("cocina", (1, 1), .8), ("letrinas", (1, 1), 1.), ("sanidad", (1, 1), .6), ("descanso", (1, 1), .8)]
bases.PROGRAMA["ciudadela"] = [("mando", (1, 1), 1.), ("radio", (1, 1), 1.), ("guardia", (0, 1), .6), ("dormir", (0, 1), .7), ("generador", (1, 1), .8), ("munición", (1, 1), .7), ("agua", (0, 1), .6), ("descanso", (0, 1), .6), ("letrinas", (0, 1), .6)]
bases.PROGRAMA["arsenal"] = [("suministros", (1, 2), 1.), ("combustible", (1, 1), .8), ("cobertizo", (1, 1), .8), ("munición", (1, 1), .6), ("agua", (0, 1), .6), ("generador", (0, 1), .6), ("vehículos", (0, 1), .5), ("quema", (0, 1), .4), ("descanso", (0, 1), .4)]
bases.PARTIDOS["isla"] = {"anillo": .62, "patio": .28, "terraza": .1}; bases.PARTIDOS["ciudadela"] = bases.PARTIDOS["arsenal"] = {"anillo": 1.}
bases.LEYES["isla"] = ("mando", "radio"); bases.LEYES["ciudadela"] = ("mando",); bases.LEYES["arsenal"] = ("suministros",)
ANCHO, SEPARA = T_.ANCHO, 2 * T_.ANCHO          # grueso del muro de carga; lo que separa dos recintos cuyas murallas se tocan
BAJO, FONDO = 2.3, -5.1                      # cota del muelle; calado


# ---------------------------------------------------------------- qué isla
def naturales(W):
    """Islas del mapa donde cabe una guarnición, de la que mejor se deja a la que peor: (nota, máscara a 8 m, centro, hectáreas, metros a tierra, rumbo a tierra)."""
    k = int(8 / CELL); H = W.H[::k, ::k]; c = k * CELL; l, n = nd.label(H > .3); a = np.bincount(l.ravel()) * c * c / 1e4; a[0] = 0; gr = int(a.argmax()); out = []; q = np.argwhere(l == gr) * c; t = cKDTree(q[:, ::-1]); S = W.cfg.size
    for i in range(1, n + 1):
        if i == gr or not 2.2 <= a[i] <= 34.: continue
        M = l == i; y, x = np.nonzero(M); p = np.c_[x, y] * c; m = p.mean(0); d, j = t.query(p); alto = float(np.percentile(H[M], 95))
        if any(np.hypot(*(p - N["p"]).T).min() < N["r"] + 60 for N in W.nuclei) or p.min() < 60 or p.max() > S - 60 or alto < 6.: continue
        e = abs(np.log(a[i] / 8.)) * 1.2 + max(d.min() - 700., 0) / 400. + max(70. - d.min(), 0) / 40. + max(9. - alto, 0) * .25; out.append((float(e), M, m, float(a[i]), float(d.min()), uno(t.data[j[d.argmin()]] - m)))
    return sorted(out, key=lambda t: t[0])


# ---------------------------------------------------------------- leer la isla
def desembarco(S, dt, tierra, c1):
    """La cala: resguardada, de cara a tierra, con la orilla baja y agua delante. Devuelve (orilla, rumbo al mar) de mejor a peor."""
    from skimage.measure import find_contours
    s = nd.gaussian_filter(dt, 4.); gz, gx = np.gradient(s); out = []; rayo = np.arange(8., 130., 8.); A = np.linspace(0, 2 * np.pi, 24, False); D = np.c_[np.cos(A), np.sin(A)]
    for q in find_contours(dt, 0.):
        p = (q[:, ::-1] + S.lo) * CELL
        if len(p) < 30: continue
        for e in resample(p, 6.):
            i = tuple(np.clip(np.rint(e / CELL - S.lo).astype(int)[::-1], 0, np.array(dt.shape) - 1)); u = -np.array([gx[i], gz[i]])
            if np.linalg.norm(u) < 1e-3: continue
            u = uno(u); w = np.array([-u[1], u[0]]); x, z = np.meshgrid(np.linspace(-20, 20, 6), np.linspace(-15, 3, 4)); h = S.at(e + w * x.ravel()[:, None] + u * z.ravel()[:, None], S.H0); x, z = np.meshgrid(np.linspace(-16, 16, 5), np.linspace(18, 62, 6)); m = S.at(e + w * x.ravel()[:, None] + u * z.ravel()[:, None], S.H0)
            if (m > -.3).mean() > .12: continue
            r = e + u * 26. + (D[:, None] * rayo[:, None]); cubre = (S.at(r.reshape(-1, 2), S.H0).reshape(len(A), -1) > .5).any(1).mean(); out.append((float(np.abs(h - BAJO).mean() * .55 + np.maximum(h - 9., 0).mean() * .5 - 3.2 * cubre - 1.5 * (u @ tierra) + np.maximum(-m - 14., 0).mean() * .1), e, u))
    out.sort(key=lambda t: t[0]); fin = []
    for t in out:
        if all(np.linalg.norm(t[1] - f[1]) > 45. for f in fin): fin.append(t)
        if len(fin) >= 3: break
    return fin


def planta(P, i, U, abiertos=(), paso=None):
    """El polígono del terreno, en ejes propios con el portón en medio del lado i, para que a los dos flancos haya muralla: (contorno, rumbo, origen, lados abiertos)."""
    k = len(P); Q = np.roll(P, -i, 0); v = uno(Q[1] - Q[0]); L = float(np.linalg.norm(Q[1] - Q[0])); a = float(np.degrees(np.arctan2(-v[1], v[0]))); g = Q[0] + v * L / 2; q = (Q - g) @ rot(a); q[0], q[1] = [-L / 2, 0.], [L / 2, 0.]; q = bases.encaja(q, paso or U); return q, a, g, tuple((x - i) % k for x in abiertos)


def ruta(S, H, a, b, veto, dt, gmax=.17, c=4., hecho=None):
    """El vial de a a b por el terreno: rodea lo que haga falta para no pasarse de rampa y, si hay camino hecho, lo aprovecha. Devuelve (traza, coste) o None."""
    from .network import _route
    k = int(c / CELL); h = nd.gaussian_filter(H, 1.6)[::k, ::k].astype(np.float64); e = np.where(veto[::k, ::k], 400., 0.) + np.where(dt[::k, ::k] < 6., 60., 0.) + .10 * np.maximum(np.degrees(np.arctan(np.hypot(*np.gradient(h, c)))) - 9., 0); e = e if hecho is None else np.where(hecho[::k, ::k], 0., e + .9); n = h.shape[1]; id_ = lambda p: int(np.clip(round((p[1] / CELL - S.lo[1]) / k), 0, h.shape[0] - 1) * n + np.clip(round((p[0] / CELL - S.lo[0]) / k), 0, n - 1))
    ij = _route(h, e, np.ones(h.shape), id_(a), id_(b), c, .075, gmax)
    if ij is None or len(ij) < 3: return None
    q = np.c_[ij % n, ij // n] * c + S.lo * CELL; s = float(e.ravel()[ij].sum() * c + len(ij) * c); return q.astype(float), s


# ---------------------------------------------------------------- ocupar la isla
def ocupa(W, isla, r, bando, partido=False):
    """Todo el proyecto sobre una isla concreta. Devuelve (ficha, sitio, rumbo, origen) o None si la isla no se deja."""
    _, M8, m, ha, lejos, tierra = isla; y, x = np.nonzero(M8); lo, hi = np.array([x.min(), y.min()]) * 4 - 60, np.array([x.max(), y.max()]) * 4 + 60; S = T_.Sitio(W, lo, hi); lb = nd.label(S.H0 > .3)[0]; c_ = np.bincount(lb[np.kron(M8, np.ones((4, 4), bool))[S.w] & (lb > 0)]); L = lb == c_.argmax(); dt = (nd.distance_transform_edt(L) - nd.distance_transform_edt(~L)) * CELL; H = S.H0; no = W.log["isla_no"].append
    # 1. el nivel mayor: el rellano más ancho que da la isla, un poco realzado para que la muralla levante por los cuatro costados
    A = float(np.clip(ha * 1e4 * r.uniform(.085, .125), 3600, 8800)); U = bases.MODULO["muralla"]; pc = np.percentile(H[L], [30, 98]); B = P1 = None
    for f in (1., .8, .62, .48):
        B = T_.busca_rellano(H, L & (dt > 11.5), np.arange(max(5.5, pc[0]), max(pc[1], 7.), 1.), A * f, 32., 6.6, lambda c, M: .12 * max(8. - c, 0) - 1.7 * min(float((nd.binary_dilation(M, iterations=15) & (H > c + 4.) & (dt > 8.)).sum()) * CELL ** 2 / 1600., 1.))
        P1 = T_.contorno(B[2], S.lo, (5, 9), 15.) if B else None
        if P1 is not None: break
    if P1 is None: no("sin rellano"); return None
    c1 = B[1]; s1 = S.dentro(P1)[0]; y1 = c1 + float(r.uniform(1.3, 3.1))
    # 2. la ciudadela: el monte que asoma sobre el patio; y si la isla es rasa, un macizo levantado contra él. Pegada, se sube por escalera; en la cumbre, por su ramal
    P2 = y2 = None; cosida = False; fuera_ = L & (dt > 8.) & (s1 > SEPARA - .4) & (s1 < 110.); monte = fuera_ & (H > c1 + 1.2)
    q = None if partido else T_.busca_rellano(H, monte, np.arange(c1 + 4.8, max(float(H[L].max()), c1 + 6.) - .4, 1.15), float(r.uniform(700, 1400)), 19., 5.8, lambda c, M: .10 * max(float(s1[M].min()) - SEPARA, 0.) - .06 * (c - c1)) or T_.busca_rellano(H, monte, np.arange(c1 + 4.4, max(float(H[L].max()), c1 + 6.) - .4, 1.15), 560., 16., 6.4)
    if q is None and not partido and r.random() < .8: q = T_.busca_rellano(H, fuera_ & (s1 < 42.) & (H > c1 - 7.), np.arange(c1 - 5., c1 + 5., 1.), float(r.uniform(620, 1100)), 18., 5.8, lambda c, M: .05 * float(s1[M].min()) + .12 * abs(c - c1 - 2.))
    if q is not None: P2 = T_.contorno(q[2], S.lo, (4, 7), 13.)
    if P2 is None and (partido or r.random() < .9):                         # la isla no da un alto aparte: se parte el patio y el lado que más asoma se levanta un piso
        q2 = parte(P1, S, H, tierra)
        if q2: P1, P2 = q2; s1 = S.dentro(P1)[0]; y2 = y1 + float(r.uniform(5.4, 6.)); cosida = True
    elif P2 is not None: cosida = float(s1[q[2]].min()) < SEPARA + 4.5 and q[1] - c1 < 8.5; y2 = y1 + float(np.clip(q[1] - c1, 5.4, 6.)) if cosida else max(q[1], c1 + 4.8) + float(r.uniform(.4, 1.4))
    # 3. la cala, el muelle y por qué lado se entra; y el nivel de abajo, si la falda da para él
    D = desembarco(S, dt, tierra, c1)
    if not D: no("sin cala"); return None
    P3 = y3 = None; s2 = S.dentro(P2)[0] if P2 is not None else np.full(H.shape, 99.); mejor3 = 1e9
    if r.random() < (.8 if P2 is not None else .97):
        for salto in (5.2, 6.2, 7.4, 9.):
            c = c1 - salto
            if c < 4.2: break
            q = T_.busca_rellano(H, L & (dt > 7.5) & (s1 > SEPARA + .3) & (s2 > SEPARA + 1.) & (s1 < 64.) & (H < c1 - .8), (c,), float(r.uniform(800, 1600)), 19., 6.2, lambda c, M: .06 * float(s1[M].min()) + .004 * float(np.linalg.norm(np.c_[S.X[M], S.Z[M]].mean(0) - D[0][1]))); p = T_.contorno(q[2], S.lo, (4, 7), 13.) if q else None
            if p is not None and q[0] < mejor3: P3, y3, mejor3 = p, q[1], q[0]
    n = len(P1); mid = (P1 + np.roll(P1, -1, 0)) / 2; v = np.roll(P1, -1, 0) - P1; ll = np.linalg.norm(v, axis=1); nn = np.c_[v[:, 1], -v[:, 0]] / ll[:, None]; s3 = S.dentro(P3)[0] if P3 is not None else np.full(H.shape, 99.); dm = np.minimum.reduce([s1, s2, s3]); best = None
    pisa = np.any([(s < ANCHO + 9.) & (H > y_ + T_.REALCE - 1.6) for s, y_ in ((s1, y1), (s2, y2), (s3, y3)) if y_ is not None], 0)          # un camino más alto que la ronda no pasa pegado a ella: se saltaría el pretil
    for t in D[:2]:
        e, u = t[1], t[2]; atras = e - u * 11.; dx_, dz_ = S.X - e[0] - u[0], S.Z - e[1] - u[1]; lx_, lz_ = np.abs(dx_ * u[1] - dz_ * u[0]), dx_ * u[0] + dz_ * u[1]; cava = (lx_ < 52.) & (lz_ > -1.5) | (lx_ < 25.) & (lz_ > -10.8)          # la orilla que se lleva la dársena y la explanada, que es llana: se sale por detrás
        for i in sorted(range(n), key=lambda i: np.linalg.norm(mid[i] + nn[i] * 14 - atras))[:6]:
            sale = mid[i] + nn[i] * (ANCHO + 9.); dh = abs(S.at(sale)[0] - y1)
            if ll[i] < 15. or dh > 6.5 or S.at(sale, dt)[0] < 7. or min(S.at(mid[i] + nn[i] * d, np.minimum(s2, s3))[0] for d in (6., 12., 18., 24.)) < ANCHO + 4.: continue
            veto = ((dm < ANCHO + 3.4) | pisa | cava) & (np.hypot(S.X - sale[0], S.Z - sale[1]) > 9.); q = ruta(S, H, atras, sale, veto, dt)
            if q is None or pide(q[0], BAJO, y1, 27.) > RAMPA: continue          # sin sitio para subir rodando, ese portón no vale
            s = q[1] + 26. * dh + 45. * t[0] + 5. * max(26. - ll[i], 0.) + 6. * max((y1 - BAJO) / .13 - resample(q[0], 2.).shape[0] * 2., 0.)
            if best is None or s < best[0]: best = (s, i, e, u, q[0], sale)
    if best is None: no("sin subida"); return None
    _, i, e, u, Q, sale = best
    # 4. las plantas. La línea de cada recinto es la cara de dentro de su muralla
    P, a, g, _ = planta(P1, i, U, (), 4.); M = T_.Marco(a, g)
    if area_(P) < 2300: no("planta corta"); return None
    F = bases.elige(r, "fob", bando, "muralla", area_(P), n=3, oficio="artillería", programa="isla", forma=(P, ()))
    if F is None: no("sin proyecto"); return None
    O = F["obra"]; O.llano = True; solar(O, P, r); F.update(contorno=P, zona=P, pav=[], líneas=[], números=[], guia=[], tipo_isla=1, alto=y1); V = [T_.muralla(M.mun(P), y1, "patio")]; V[0]["abre"].append((M.mun([0., 0.]), M.R @ np.array([0., -1.]), U)); ramales = []; tronco = resample(Q, 2.); red = [(tronco, _alzado(S, tronco, BAJO, y1))]          # lo ya trazado, con la cota que llevará

    def anejo(nombre, P_, y_, programa, cose):
        """Un recinto menor en su propio nivel. Si va cosido al patio no tiene portón: se entra por la ronda. Si no, mira al vial y, si no pasa por delante, se le lleva un ramal."""
        u3 = 6.2; mi = (P_ + np.roll(P_, -1, 0)) / 2; vv = np.roll(P_, -1, 0) - P_; l3 = np.linalg.norm(vv, axis=1); n3 = np.c_[vv[:, 1], -vv[:, 0]] / l3[:, None]; via = cKDTree(np.vstack([q_ for q_, _ in red])); cota = np.concatenate([h_ for _, h_ in red]); s0 = S.dentro(V[0]["P"])[0]
        for j in sorted((j for j in range(len(P_)) if l3[j] > (9. if cose else 12.)), key=lambda j: float(S.at(mi[j] + n3[j] * 9., s0)[0]) - .1 * l3[j] if cose else float(via.query(mi[j] + n3[j] * 13.)[0]) + 7. * abs(float(S.at(mi[j] + n3[j] * 13.)[0]) - y_) - .6 * l3[j])[:4]:
            p3, a3, g3, _ = planta(P_, j, u3, (), 4.)
            if area_(p3) < 330: no(nombre + ": corto"); continue
            m3 = T_.Marco(a3, g3); v3 = T_.muralla(m3.mun(p3), y_, nombre); tr = None; borde = resample(np.vstack([v3["E"], v3["E"][:1]]), 2.)
            if any(float(S.at(borde, S.dentro(w["E"])[0]).min()) < -1.6 or float(S.at(resample(np.vstack([w["E"], w["E"][:1]]), 2.), S.dentro(v3["E"])[0]).min()) < -1.6 for w in V): no(nombre + ": se cruza"); continue          # dos murallas se pueden tocar, no atravesarse
            if not cose:
                sal = m3.mun([0., -ANCHO - 10.]); d_ = np.linalg.norm(via.data - sal, axis=1); d_ = np.where(1.1 * np.abs(cota - y_) <= RAMPA * np.maximum(d_ - 4., 0.), d_, 1e9); k_ = int(d_.argmin()); d3 = float(d_[k_])          # nace del punto más cercano desde el que se puede llegar rodando
                if d3 > 1e8: no(nombre + ": sin rampa"); continue
                junto = np.any([(d_ < 3.2) | (d_ < 9.) & (H > w["c"] - 1.6) for w in (*V, v3) for d_ in [S.dentro(w["E"])[0]]], 0); junto &= (np.hypot(S.X - sal[0], S.Z - sal[1]) > 7.) & (np.hypot(S.X - via.data[k_][0], S.Z - via.data[k_][1]) > 9.); t = ruta(S, H, via.data[k_], sal, junto, dt, .26) if d3 > 9. else None
                if t is None and d3 > 9.: no(nombre + ": sin ramal"); continue
                t_ = resample(np.vstack([t[0][:-1] if t is not None else via.data[k_][None], sal[None]]), 2.); i_ = np.nonzero(via.query(t_)[0] < 6.4)[0]          # mientras va pegado a lo ya trazado, es el mismo camino: se separa donde de verdad se va
                if len(i_) and i_[-1] < len(t_) - 1: k_ = int(via.query(t_[i_[-1]])[1]); t_ = np.vstack([via.data[k_][None], t_[i_[-1] + 1:]])
                if pide(t_, float(cota[k_]), y_, 9.) > RAMPA: no(nombre + ": ramal pino"); continue
                tr = np.vstack([t_, m3.mun([0., -ANCHO - 1.])[None]])
            sk = np.linspace(0, 1, len(tronco)); sobre = [(tronco, np.clip(S.at(tronco, H), y1 - .15 * (1 - sk) * len(tronco) * 2., np.minimum(BAJO + .15 * sk * len(tronco) * 2., y1 + .15 * (1 - sk) * len(tronco) * 2.)))]
            if tr is not None: t_ = resample(tr, 2.); st = np.linspace(0, 1, len(t_)); y0_ = float(cota[k_]); sobre.append((t_, np.clip(S.at(t_, H), np.maximum(y0_ - .16 * st * len(t_) * 2., y_ - .16 * (1 - st) * len(t_) * 2.), np.minimum(y0_ + .16 * st * len(t_) * 2., y_ + .16 * (1 - st) * len(t_) * 2.))))
            if any(((S.at(t_, S.dentro(w["E"])[0]) < 7.) & (h_ > w["c"] - .7)).any() for w in (*V, v3) for t_, h_ in sobre): no(nombre + ": camino por encima"); continue
            f3 = bases.elige(r, "cop", bando, "muralla", area_(p3), n=2, oficio="guarnición", programa=programa, forma=(p3, (), "cerrada" if cose else "portón", u3))
            if f3 is None or not cose and not bases.limpia(f3, 3.): no(nombre + ": sin proyecto"); continue
            nor = m3.R @ np.array([0., -1.])
            if cose: v3["sube"].append((m3.mun([0., 0.]) + nor * (ANCHO - T_.CORONA), 2.3)); v3["mira"] = nor
            else: v3["abre"].append((m3.mun([0., 0.]), nor, u3)); ramales.append((tr, y_)); t_ = resample(tr, 2.); red.append((t_, _alzado(S, t_, y0_, y_, .16)))
            V.append(v3); F[nombre] = {"F": f3, "a": a3 - a, "c": M.loc(g3), "mundo": m3.mun(p3), "P": v3["P"]}; return
    no(f"niveles: {'alto ' if P2 is not None else ''}{'cosido ' if cosida else ''}{'bajo' if P3 is not None else ''}")
    if P2 is not None: anejo("ciudadela", P2, y2, "ciudadela", cosida)
    if P3 is not None and y3 < y1 - 4.: anejo("arsenal", P3, y3, "arsenal", False)
    F["partido"] = "ciudadela" if "ciudadela" in F else "arsenal" if "arsenal" in F else "recinto"
    # 5. el terreno: murallas, muelle y viales
    c = e + u * 1.; F["muelle"] = {"c": M.loc(c), "u": u @ M.R, "g": bear(u) - a, "l": 40., "d": 19.}; l, h = 40., 9.5; w_ = np.array([u[1], -u[0]]); X, Z = (S.X - c[0]) * w_[0] + (S.Z - c[1]) * w_[1], (S.X - c[0]) * u[0] + (S.Z - c[1]) * u[1]; T_.cimienta(S, V)
    ll_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; Q = np.vstack([c - u * 7., c - u * 11., Q[(ll_ > 7.) & (ll_ < ll_[-1] - 8.)], M.mun([0., -ANCHO - 9.]), M.mun([0., -ANCHO - 1.])]); q = resample(Q, 2.); q = np.c_[nd.gaussian_filter1d(q[:, 0], 3., mode="nearest"), nd.gaussian_filter1d(q[:, 1], 3., mode="nearest")]; q[0], q[-1] = Q[0], Q[-1]; q = resample(q, 2.); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; hn = nd.gaussian_filter1d(S.at(q), 6., mode="nearest"); y = perfil(s, hn, BAJO, y1); T_.vial(S, q, y); F["vial_isla"] = M.loc(q); F["rampa_máx"] = float(np.abs(np.diff(y) / np.maximum(np.diff(s), .1)).max()); F["camino"] = np.vstack([[[0., 0.]], F["vial_isla"][::-1][::3][:16]])
    F["ramales"] = []; qs, ys = [q], [y]
    for R_, y_ in ramales:
        t = resample(R_, 2.); t = np.c_[nd.gaussian_filter1d(t[:, 0], 3.2, mode="nearest"), nd.gaussian_filter1d(t[:, 1], 3.2, mode="nearest")]; t[-1] = R_[-1]; ya_ = np.vstack(qs); k_ = np.linalg.norm(ya_ - R_[0], axis=1).argmin(); t[0] = ya_[k_]; sr = np.r_[0, np.cumsum(np.linalg.norm(np.diff(t, axis=0), axis=1))]; yr = perfil(sr, nd.gaussian_filter1d(S.at(t), 4., mode="nearest"), float(np.concatenate(ys)[k_]), y_, .16); T_.vial(S, t, yr, 4.4); F["ramales"].append(M.loc(t)); qs.append(t); ys.append(yr)
    for q_, y_ in zip(qs, ys): T_.vial(S, q_, y_, 5.6 if q_ is q else 4.4, 1.4, 1.) if len(qs) > 1 else None
    T_.respeta(S); muelle(S, X, Z, l, h)
    if (g_ := max(rampa(q_, S.at) for q_ in qs)) > ROTO: no(f"vial quebrado: {g_:.2f}"); return None          # dos caminos a distinta cota o uno que pisa una muralla: por ahí no se sube
    S.guarda("isla"); W.land = W.H > 0
    # 6. lo que se levanta
    for nom in ("ciudadela", "arsenal"):
        if nom in F: C_ = F[nom]; T_.une(O, C_["F"]["obra"], C_["a"], C_["c"]); O.manchas.append(([M.loc(p) for p in C_["P"]], "hormigón"))
    if cosida and "ciudadela" in F: escala_alta(O, M, V[0], next(v_ for v_ in V if v_["nombre"] == "ciudadela"), F)
    artilla(O, M, S, V, r, np.array([S.X[L].mean(), S.Z[L].mean()]))
    for v_ in V: T_.escalas(O, M, v_, r)
    T_.levanta_muralla(O, M, S, V, r, r.random() < .5); adarve(O, M, V, r)
    for t in F["ramales"]: F["pav"].append(("RG_Runway_10m", t, 4.2)); O.rodadas += [(p_, q_, 3.) for p_, q_ in zip(t, t[1:])]
    poda(S, M, O); embarcadero(r, F); F["vial_mundo"] = q; F["viales_mundo"] = qs; F["cotas"] = ys; F["pav"].append(("RG_Runway_10m", F["vial_isla"], 5.2)); O.rodadas += [(p_, q_, 3.6) for p_, q_ in zip(F["vial_isla"], F["vial_isla"][1:])]
    F["murallas"] = V; F["derrame"] = S.derrame; puntas(S, M, F, V, np.vstack(qs), dt, L, tierra, r); playa(S, M, F, dt, r); caja = lambda x0, x1, z0, z1: np.array([c + w_ * x_ + u * z_ for x_, z_ in ((x0, z0), (x1, z0), (x1, z1), (x0, z1))]); F["obras"] = [caja(-l / 2, l / 2, -h, h)]; F["anexos"] = [caja(-l / 2 - 4, l / 2 + 4, -h - 3, h + 48)] + [T_.lados(v_["E"], 1.2) for v_ in V] + F.pop("sitios", []) + [np.array([p_ + w__ * 5., q_ + w__ * 5., q_ - w__ * 5., p_ - w__ * 5.]) for p_, q_ in (t_ for q__ in qs for t_ in zip(q__[::6], np.vstack([q__[6::6], q__[-1:]]))) for w__ in [np.array([-(q_ - p_)[1], (q_ - p_)[0]]) / max(np.linalg.norm(q_ - p_), 1e-6)]]; F["rellanos"] = [(v_["nombre"], round(v_["y"], 1), round(area_(v_["P"]))) for v_ in V if v_["nombre"] != "batería"]; return F, S, a, g


def corta(P, n, d):
    """El trozo del polígono con x·n ≤ d."""
    Q = []; k = len(P)
    for i in range(k):
        a, b = P[i], P[(i + 1) % k]; u, v = float(a @ n) - d, float(b @ n) - d
        if u <= 0: Q.append(a)
        if u * v < 0: Q.append(a + (b - a) * u / (u - v))
    Q = np.array(Q)
    return Q[np.linalg.norm(Q - np.roll(Q, 1, 0), axis=1) > 3.] if len(Q) else Q


def lima(P, corto):
    """Quita los lados cortos sin salirse nunca del polígono."""
    while len(P) > 4:
        l = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1); i = int(l.argmin())
        if l[i] >= corto: break
        P = min((np.delete(P, j % len(P), 0) for j in (i, i + 1)), key=lambda Q: area_(P) - area_(Q))
    return P


def parte(P, S, H, tierra):
    """Divide el patio en dos por donde el monte más se levanta y más lejos queda de tierra: (patio, ciudadela), separados lo que miden sus dos murallas. None si no caben."""
    A = area_(P); best = None; lo, hi = P.min(0), P.max(0); g = np.stack(np.meshgrid(np.arange(lo[0], hi[0], 3.), np.arange(lo[1], hi[1], 3.)), -1).reshape(-1, 2); g = g[T_.contiene(P, g)]; h = S.at(g, H)
    for a in np.linspace(0, 2 * np.pi, 24, False):
        n = np.array([np.cos(a), np.sin(a)]); x = g @ n
        for f in (.17, .22, .28):
            d = float(np.quantile(x, 1. - f)); C, B = lima(corta(P, -n, -d), 8.), lima(corta(P, n, d - SEPARA - .15), 9.)
            if len(C) < 4 or len(B) < 4: continue
            l = [np.linalg.norm(np.roll(q, -1, 0) - q, axis=1).min() for q in (B, C)]; ancho = float(np.ptp(C @ n)); largo = float(np.ptp(C @ np.array([-n[1], n[0]])))
            if area_(C) < 470. or area_(B) < 3000. or min(l) < 6. or min(ancho, largo) < 17. or max(max(T_.giros(q)[1]) for q in (B, C)) > np.radians(122.): continue
            e = float(h[x < d].mean() - h[x >= d].mean()) * .35 + .6 * float(n @ tierra) + abs(area_(C) - .2 * A) / 900. + .03 * max(largo / max(ancho, 1.) - 2., 0.) * 10.
            if best is None or e < best[0]: best = (e, B, C)
    return best and best[1:]


def solar(O, P, r):
    """El suelo del patio: hormigón donde se forma, se maniobra y aterriza; grava al pie del muro, que es por donde escurre el agua."""
    O.manchas = [q for q in O.manchas if q[1] != "hierba" and len(q[0]) != len(P)]; Q = T_.lados(P, -float(r.uniform(4.5, 8.))); O.manchas.insert(0, (list(P), "grava")); area_(Q) < area_(P) and O.manchas.insert(1, (list(Q), "hormigón"))


def playa(S, M, F, dt, r):
    """Obstáculos en la orilla: donde una lancha podría varar, dos filas de dientes de hormigón al tresbolillo. Cerca del muelle primero, que es por donde se intenta."""
    from skimage.measure import find_contours
    O = F["obra"]; N = [n for n in ("Dragonsteeth_01_new", "Dragonsteeth_01_old", "Dragonsteeth_01_old_V1", "Dragonsteeth_01_old_V2") if mio(n)]; F["dientes"] = 0
    if not N: return
    H = S.N; sl = nd.uniform_filter(np.degrees(np.arctan(np.hypot(*np.gradient(nd.gaussian_filter(H, 1.2), CELL)))), 5); gz, gx = np.gradient(nd.gaussian_filter(dt, 3.)); q0 = M.mun(F["muelle"]["c"]); no = [np.asarray(v, float) for v in F.get("sitios", [])]; via = np.vstack(F["viales_mundo"]); T = []
    for c in find_contours(dt, 4.6):
        q = (c[:, ::-1] + S.lo) * CELL
        if len(q) < 12: continue
        q = resample(q, 1.55); ok = (S.at(q, sl) < 15.) & (S.at(q) > .45) & (S.at(q) < 3.4) & (np.linalg.norm(q - q0, axis=1) > F["muelle"]["l"] / 2 + 9.) & (np.linalg.norm(via[None] - q[:, None], axis=2).min(1) > 7.)
        for v in no: ok &= np.linalg.norm(q - v.mean(0), axis=1) > np.linalg.norm(v - v.mean(0), axis=1).max() + 3.5
        l, n = nd.label(ok); T += [q[l == i] for i in range(1, n + 1) if (l == i).sum() >= 14]
    T.sort(key=lambda q: float(np.linalg.norm(q - q0, axis=1).min()) - .12 * len(q)); nm = str(r.choice(N))
    for q in T[:int(r.integers(2, 5))]:
        k = int(np.argmin(np.linalg.norm(q - q0, axis=1))); m = int(r.integers(22, 52)); q = q[max(0, min(k - m // 2, len(q) - m)):][:m]
        for i, p in enumerate(q):
            u = np.array([S.at(p, gx)[0], S.at(p, gz)[0]]); u = uno(u); p = p + u * (2.1 * (i % 2)) + r.normal(0, .1, 2); F["dientes"] += O.pon(nm, *M.loc(p), bear(-u) - M.a + r.normal(0, 6), centro=True, tag="erizo") is not None


def escala_alta(O, M, bajo, alto, F):
    """De la ronda de abajo a la de arriba: una escalera de hormigón pegada a la cara de la ciudadela, por el lado que da al patio."""
    E = alto["E"]; U, _ = T_.giros(E); f = [np.array([u[1], -u[0]]) for u in U]; i = max(range(len(E)), key=lambda i: f[i] @ alto["mira"]); L = float(np.linalg.norm(E[(i + 1) % len(E)] - E[i])); u = U[i]; x = float(np.clip(L / 2 - 4.4, 1.6, max(L - 10.4, 1.7))); p = E[i] + u * x
    if mio("ConcreteStairs_04_SideWays"): O.pon("ConcreteStairs_04_SideWays", *M.loc(p + f[i] * .04), bear(f[i]) - M.a, modo="cota", dy=alto["c"] + .02, cubre=True, tag="escalera"); alto["saltos"].append((p - u * .4, 2.4)); F["escaleras"] = [(p, alto["c"])]
    q = resample(np.vstack([bajo["E"], bajo["E"][:1]]), 1.); d = cKDTree(resample(np.vstack([E, E[:1]]), 1.)).query(q)[0]; bajo["saltos"] += [(k, 1.3) for k in q[d < 5.4]]          # donde la ronda pasa al pie de la ciudadela no hace falta pretil: la cubre su muro


def artilla(O, M, S, V, r, centro):
    """Qué lleva casamata: los dos flancos del portón, y las esquinas que más dominan. Del patio solo se quita lo menudo que pise."""
    quita = set()
    for v in V:
        E = v["E"]; n = len(E); U, _ = T_.giros(E); otras = [cKDTree(resample(np.vstack([w["E"], w["E"][:1]]), 1.)) for w in V if w is not v]; per = float(np.linalg.norm(np.roll(E, -1, 0) - E, axis=1).sum()); tope = int(np.clip(round(per / 62.), 1, 5)) if v["nombre"] == "patio" else 1 + (per > 95.); hechos = []

        def cabe(k):
            c = T_.planta_casamata(k).mean(0); J = O.choca(foot(k["n"], *M.loc(k["p"]), k["g"] - M.a), 1, .15); return all(t.query(k["p"])[0] > 7. for t in otras) and all(np.linalg.norm(k["p"] - q) > 5. for q, _ in v["saltos"] + v["sube"]) and all(np.linalg.norm(c - q) > 13. for q in hechos) and not any(O.Q[j][5]["modo"] in ("casa", "muro") or O.Q[j][5]["tag"] in ("puerta", "muro", "tabique") for j in J), J
        for c, m, w in v["abre"]:
            i = max(range(n), key=lambda i: (np.array([U[i][1], -U[i][0]]) @ m > .95) * 100. - abs((np.asarray(c) - E[i]) @ np.array([U[i][1], -U[i][0]]) + ANCHO)); L = float(np.linalg.norm(E[(i + 1) % n] - E[i])); x0 = float((np.asarray(c) - E[i]) @ U[i])
            for s in r.permutation([-1, 1]):
                x = x0 + s * (w / 2 + 4.02)
                if not 3.4 < x < L - 3.4 or len(hechos) >= tope or v["nombre"] != "patio" and hechos: continue
                k = dict(v); k["bastiones"], k["casamatas"] = [], []; T_.bastion(k, i, x); ok, J = cabe(k["casamatas"][0])
                if ok or not J and all(np.linalg.norm(k["casamatas"][0]["p"] - q) > 9. for q in hechos): v["bastiones"] += k["bastiones"]; v["casamatas"] += k["casamatas"]; hechos.append(k["casamatas"][0]["p"]); quita |= set(J)
        C = [(k, i) for i in range(n) for k in [T_.casamata(v, i, "Bunker_01_3fp_Camo" if mio("Bunker_01_3fp_Camo") and r.random() < .35 else "Bunker_01_3fp")] if k is not None]; r.shuffle(C)
        while C and len(hechos) < tope:
            j = max(range(len(C)), key=lambda j: min([np.linalg.norm(C[j][0]["p"] - q) for q in hechos] or [30.]) + .25 * np.linalg.norm(C[j][0]["p"] - centro)); k, _ = C.pop(j); ok, J = cabe(k)
            if ok and all(np.linalg.norm(k["p"] - q) > 22. for q in hechos): v["casamatas"].append(k); hechos.append(k["p"]); quita |= set(J)
    if quita: O.quita(quita)


def adarve(O, M, V, r):
    """Lo que la guardia tiene a mano en la ronda: munición, sacos y un banco, siempre al abrigo del pretil."""
    for v in V:
        E = T_.lados(v["E"], -1.15); U, _ = T_.giros(E); lejos = [(k["p"], 4.4) for k in v["casamatas"]] + [(np.asarray(q), 4.4) for q, *_ in [*v["sube"], *v["saltos"]]] + [(np.asarray(q), w / 2 + 1.1) for q, _, w in v["abre"]]; libre = lambda p: all(np.linalg.norm(p - q) >= d for q, d in lejos)
        for i in range(len(E)):
            L = float(np.linalg.norm(E[(i + 1) % len(E)] - E[i])); f = np.array([U[i][1], -U[i][0]]); x = float(r.uniform(3., 9.))
            while x < L - 2.5:
                p = E[i] + U[i] * x; x += float(r.uniform(7., 17.))
                if not libre(p): continue
                for k, n in enumerate(r.permutation(["cajas munición", "cajón", "saco suelto", "garrafa", "silla", "bidón lleno"])[:int(r.integers(1, 4))]):
                    if piezas(n, O.b) and libre(p + U[i] * 1.15 * k): O.pon(O.nombre(n), *M.loc(p + U[i] * 1.15 * k), bear(-f) - M.a + r.normal(0, 7), centro=True, modo="cota", dy=v["c"], cubre=True, tag="adarve")


def perfil(s, h, y0, y1, g=.135):
    """La rasante: sigue al terreno sin pasarse de rampa y llega clavada a los dos extremos."""
    L = s[-1]; g = max(g, abs(y1 - y0) / max(L - 14., 1.) * 1.05); d = np.maximum(s - 5., 0), np.maximum(L - 9. - s, 0); y = np.clip(h, np.maximum(y0 - g * d[0], y1 - g * d[1]), np.minimum(y0 + g * d[0], y1 + g * d[1]))
    for _ in range(60): y = np.clip(nd.gaussian_filter1d(y, 2., mode="nearest"), np.maximum(y0 - g * d[0], y1 - g * d[1]), np.minimum(y0 + g * d[0], y1 + g * d[1]))
    return y


RAMPA, ROTO = .24, .34          # lo que sube un camión cargado, y lo que ya no sube nadie


def _alzado(S, t, y0, y1, g=.135): return perfil(np.r_[0, np.cumsum(np.linalg.norm(np.diff(t, axis=0), axis=1))], nd.gaussian_filter1d(S.at(t), 4., mode="nearest"), y0, y1, g)


def pide(t, y0, y1, mas=0.):
    """La rampa que pediría ese camino, descontado lo llano de sus dos cabos."""
    return abs(y1 - y0) * 1.05 / max(float(np.linalg.norm(np.diff(t, axis=0), axis=1).sum()) + mas - 14., 1.)


def rampa(q, h):
    """La mayor cuesta que de verdad queda en un camino, medida cada cuatro metros."""
    q = resample(np.asarray(q, float), 2.); y = h(q); return float(np.abs(y[2:] - y[:-2]).max() / 4.) if len(q) > 2 else 0.


def muelle(S, x, z, l, h):
    """Explanada a cota de muelle, cantil a plomo bajo los cajones y la dársena dragada delante."""
    H = S.N; f = np.hypot(np.maximum(np.abs(x) - l / 2 - .6, 0.), np.maximum(-h - z, 0.)); baja = BAJO - np.interp(f, [0., 1.5, 8., 40., 90.], [0., .2, 6., 22., 44.]); sube_ = BAJO + np.interp(f, [0., 1.5, 8., 60.], [0., .2, 8.5, 86.]); T = z < h - 5.6; N = np.where(T, np.minimum(np.maximum(H, np.where(f < 9., baja, -99.)), sube_), H); N = np.where(T & (f <= 0.), BAJO - .02, N)
    da = smooth01((z - (h - 5.4)) / 3.4) * (z > h - 5.4) * (np.abs(x) < l / 2 + 26.) * (1 - smooth01((z - h - 40.) / 16.)); fo = np.where(np.abs(x) < l / 2 + 8., FONDO, FONDO + np.maximum(np.abs(x) - l / 2 - 8., 0) * .6); S.N = np.where(da > 0, N * (1 - da) + da * np.where(np.abs(x) < l / 2 + 2., np.minimum(np.maximum(N, FONDO - 1.6), FONDO), np.minimum(N, fo)), N)


def poda(S, M, O, tope=.55):
    """Lo suelto que quedaba fuera del llano (los sacos de delante de un portón, un depósito junto al muro) no se cuelga de la ladera: se quita."""
    fijo = ("muelle", "escalera", "baranda", "muralla", "casamata", "muro", "puerta", "batería", "faro", "torre", "carril"); out = set()
    for i, q in enumerate(O.Q):
        if q[5]["tag"] in fijo or q[5]["modo"] == "cota": continue
        c = quad(foto_(q)); h = S.at(M.mun(np.vstack([c, c.mean(0)]))); np.ptp(h) > max(tope, .22 * float(np.linalg.norm(c[2] - c[0]))) and out.add(i)
    if out: O.quita(out)
    O.quita(set(O.sueltos()))                                 # y los sacos que se quedaron sin el muro que remataban se van con él


def foto_(q): return foot(*q[:5])


def dentro(p, P):
    e = np.roll(P, -1, 0) - P; c = e[:, 0] * (p[1] - P[:, 1]) - e[:, 1] * (p[0] - P[:, 0]); return bool((c > 0).all() or (c < 0).all())


def embarcadero(r, F):
    """Cajones de hormigón, un dedo mar adentro, garita, cabrestante y cuanto se acaba de desembarcar."""
    O, b, M = F["obra"], F["bando"], F["muelle"]; c, u, g, l = M["c"], M["u"], M["g"], M["l"]; w = np.array([-u[1], u[0]]) * -1.; at = lambda x, z: c + w * x + u * z; h = M["d"] / 2
    sobre = lambda p: abs(float((p - c) @ w)) < l / 2 + 1.4 and abs(float((p - c) @ u)) < h + 1.4; estorban = {i for i, q in enumerate(O.Q) if q[5].get("tag") == "erizo" and sobre(np.array(q[1:3], float))}
    if estorban: O.quita(estorban)                             # los dientes de la playa acaban donde empieza el muelle: ahí ya cierra su parapeto
    cota = lambda n, x, z, y=0., dy=BAJO, **k: O.pon(n, *at(x, z), g + y, modo="cota", dy=dy, tag="muelle", **k)
    if mio("PierConcrete_01_20m"):
        for i in range(int(l // 20)): cota("PierConcrete_01_20m", -l / 2 + 10 + 20 * i, h - 4.05, dy=BAJO - 4.02, cubre=True)
        x = (l / 2 - 5.) * (1 if r.random() < .5 else -1); [cota("PierConcrete_01_20m", x, h + 10. + 20. * i, 90., dy=BAJO - 4.02, cubre=True) for i in range(2)]; cota("Ladder_Pier_520_B", x - np.sign(x) * 4.07, h + 20., -90. * np.sign(x), cubre=True); cota("LampStreet_E_01_6m", x, h + 38.4, centro=True); F["dique"] = x
    k = -np.sign(F.get("dique", 1.)); mio("HarborWinch_01") and cota("HarborWinch_01", k * (l / 2 - 5.), h - 3., 180., centro=True); e = "sacos medios" if O.piezas_muro("sacos medios") else "sacos"
    O.cadena([at(k * (l / 2 - .8), -h + 8.), at(k * (l / 2 - .8), -h + 1.), at(k * (l / 2 - 9.), -h + 1.)], e, False, tag="pretil"); piezas("búnker", b) and O.pon(O.nombre("búnker"), *at(k * (l / 2 - 3.6), -h + 3.8), g + 180., centro=True, modo="recto", tag="búnker")
    for i, n in enumerate(r.permutation(["palé munición", "cajón grande", "palé", "bidón lleno", "palé combustible", "ración", "cajas munición", "contenedor"])[:6]):          # lo recién desembarcado, en fila contra el talud
        if piezas(n, b): O.pon(O.nombre(n), *at(-k * (l / 2 - 4. - 3.1 * i), -h + 1.9), g + r.normal(0, 3), centro=True)
    O.manchas.append(([at(-l / 2, -h), at(l / 2, -h), at(l / 2, h), at(-l / 2, h)], "hormigón"))


def puntas(S, M, F, V, via, dt, L, tierra, r):
    """Los cabos: en el que da a mar abierto, la batería si cabe sin mover el monte; en los demás, centinelas. Todos unidos por la senda de ronda."""
    from . import puestos
    O, b = F["obra"], F["bando"]; ds = np.min([S.dentro(v["E"])[0] for v in V], 0); dv = cKDTree(via).query(S.C)[0].reshape(ds.shape); H = S.N; sl = np.degrees(np.arctan(np.hypot(*np.gradient(nd.gaussian_filter(H, 1.5), CELL)))); dm = nd.gaussian_filter(dt, 5.); gz, gx = np.gradient(dm); F["batería"] = None; sitios = []; puertas = [(M.mun([0., -ANCHO - 4.]))]
    ex = ((S.X - S.X[L].mean()) * -tierra[0] + (S.Z - S.Z[L].mean()) * -tierra[1]) / 100.
    if mio("CoastalBattery_USSR_01"):                          # hoyo de 36 m con su cañón: solo donde el cabo es ancho y casi llano
        ok = L & (dt > 13.) & (ds > 25.) & (dv > 28.) & (H > 5.); mov = np.sqrt(np.maximum(nd.uniform_filter(H ** 2, 17) - nd.uniform_filter(H, 17) ** 2, 0)); n_ = np.where(ok, mov - 1.1 * ex + .02 * np.abs(dt - 22.), 99.); i = np.unravel_index(int(n_.argmin()), n_.shape)
        if n_[i] < 98. and mov[i] < 2.2:
            p = np.array([S.X[i], S.Z[i]]); u = uno(np.array([-gx[i], -gz[i]]) if np.hypot(gx[i], gz[i]) > 1e-3 else -tierra); u = uno(u - tierra * .5); y = float(np.median(H[np.hypot(S.X - p[0], S.Z - p[1]) < 18.])); k = np.linspace(0, 2 * np.pi, 13)[:-1] + np.arctan2(-u[1], -u[0]) + np.pi / 12; C = p + 16.6 * np.c_[np.cos(k), np.sin(k)]; v = T_.muralla(C, y, "batería", 0.); v["abre"].append((p - u * 16.6 * np.cos(np.pi / 12), -u, 5.)); N0 = S.N.copy(); T_.cimienta(S, [v]); S.N = np.where((ds > 2.5) & (dv > 5.), S.N, N0); S.guarda("isla"); T_.levanta_muralla(O, M, S, [v], r, pretil=False); F["murallas"] = [*V, v]; g = bear(u) - M.a; q = M.loc(p); F["batería"] = q; O.pon("CoastalBattery_USSR_01", *q, g, centro=True, modo="cota", dy=y - .1, cubre=True, tag="batería"); sitios.append(T_.lados(C, ANCHO + 1.)); puertas.append(p - u * 26.); w = rot(bear(u))[:, 0]; s = 1. if r.random() < .5 else -1.; O.manchas.append(([M.loc(x) for x in C], "grava")); ds = np.minimum(ds, S.dentro(v["E"])[0]); caminos = np.vstack(F["viales_mundo"])
            for s in (s, -s):                                  # la torre de puntería, a un lado, en su propio pie y lejos del camino
                t = p + w * s * 27.
                if mio("CoastalBattery_USSR_01_tower") and S.at(t, dt)[0] > 8. and abs(S.at(t)[0] - y) < 3.2 and np.linalg.norm(caminos - t, axis=1).min() > 9. and min(float(S.at(t, S.dentro(k_["E"])[0])[0]) for k_ in V) > 7.: O.pon("CoastalBattery_USSR_01_tower", *M.loc(t), g, centro=True, modo="recto", cubre=True, tag="batería"); sitios.append(t + 6. * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])); break
            [O.pon(O.nombre(n), *M.loc(p - u * 18.2 + w * d), g + r.normal(0, 4), centro=True) for n, d in (("cajas munición", -7.), ("palé munición", -4.6), ("cajón grande", 5.2), ("extintor", 7.4)) if piezas(n, b)]; ds = np.minimum(ds, np.hypot(S.X - p[0], S.Z - p[1]) - 23.)
    if mio("LighthouseSmall_01") and r.random() < .55:          # el faro ya estaba: la isla es un peligro para la navegación
        ok = L & (dt > 9.) & (ds > 9.) & (dv > 10.) & (sl < 15.); n_ = np.where(ok, -H / 6. + .03 * dt + .06 * sl - .3 * ex, 99.); i = np.unravel_index(int(n_.argmin()), n_.shape)
        if n_[i] < 98.: p = np.array([S.X[i], S.Z[i]]); O.pon("LighthouseSmall_01", *M.loc(p), bear(uno(via[len(via) // 2] - p)) - M.a, centro=True, modo="recto", cubre=True, tag="faro"); sitios.append(p + 7. * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])); puertas.append(p + uno(via[-1] - p) * 8.); ds = np.minimum(ds, np.hypot(S.X - p[0], S.Z - p[1]) - 6.)
    ok = L & (dt > 6.) & (dt < 19.) & (ds > 14.) & (dv > 16.) & (sl < 16.) & (S.N > 3.4); C = np.c_[S.X[ok], S.Z[ok]]; N = []; lej = np.linalg.norm(C - np.array([S.X[L].mean(), S.Z[L].mean()]), axis=1) if len(C) else np.zeros(0)
    for _ in range(int(np.clip(L.sum() * CELL ** 2 / 2.2e4, 2, 5))):
        if not len(C): break
        d = np.min([np.linalg.norm(C - q, axis=1) for q in N], 0) if N else np.full(len(C), 90.); i = int(np.argmax(np.minimum(d, 90.) + .5 * lej - 99. * (d < 48.)))
        if N and d[i] < 48.: break
        N.append(C[i])
    for p in N:
        d = np.hypot(S.X - p[0], S.Z - p[1]); y = float(np.median(S.N[d < 4.2])); t = .04 * np.minimum(d, 4.4) + .75 * np.maximum(d - 4.4, 0.); S.N = np.where((d < 14.) & (dv > 4.2), np.clip(S.N, y - t, y + t), S.N)          # cada centinela cava su rellano: un nido en cuesta se vence
        i = tuple(np.clip(np.rint(p / CELL - S.lo).astype(int)[::-1], 0, np.array(dt.shape) - 1)); u = uno(np.array([-gx[i], -gz[i]]) + 1e-6); puestos.nido(O, M.loc(p), bear(u) - M.a, float(r.uniform(2.2, 2.9)), 140., "curvo", r.random() < .7, r.random() < .4); sitios.append(p + 5. * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])); puertas.append(p - u * 3.6)
    if N: S.guarda("centinela")
    via = cKDTree(np.vstack([resample(np.asarray(q, float), 1.) for q in F["viales_mundo"]])); pisan = {k for k, q in enumerate(O.Q) if q[5].get("tag") == "erizo" and via.query(M.mun(np.array([q[1], q[2]])))[0] < 3.9}
    if pisan: O.quita(pisan)                                   # el camino gira nada más salir: los dientes de dragón que quedaban en medio se retiran
    F["centinelas"] = len(N); veto = np.min([S.dentro(v["E"])[0] for v in F["murallas"]], 0) < 2.2; hechos = [puertas[0]]; resto = puertas[1:]; caminos = np.vstack(F["viales_mundo"]); hecho = cKDTree(caminos).query(S.C)[0].reshape(ds.shape) < 3.4          # la senda: cada punta se une a la más cercana ya unida, y donde hay camino va por él
    while resto:
        i, j = min(((i, j) for i in range(len(resto)) for j in range(len(hechos))), key=lambda t: np.linalg.norm(resto[t[0]] - hechos[t[1]])); p = resto.pop(i); q = ruta(S, S.N, p, hechos[j], veto, dt + 3., .5, hecho=hecho); hechos.append(p)
        if q is not None:
            t = resample(np.c_[nd.gaussian_filter1d(q[0][:, 0], 1.4, mode="nearest"), nd.gaussian_filter1d(q[0][:, 1], 1.4, mode="nearest")], 2.5); ya = cKDTree(caminos).query(t)[0] < 2.6; u_ = M.loc(t); O.rodadas += [(x, y, 1.1) for x, y, k_ in zip(u_, u_[1:], ya) if not k_]; F["ronda"] = F.get("ronda", 0) + len(q[0]) * 4; caminos = np.vstack([caminos, t]); hecho |= cKDTree(t).query(S.C)[0].reshape(ds.shape) < 2.4
    F["sitios"] = sitios


# ---------------------------------------------------------------- decidir
def decide(W, r):
    if W.cfg.militar <= 0 and not getattr(W, "ensayo_red", False): return False
    q = str(getattr(W.cfg, "isla_fortificada", "auto") or "auto"); agua = float((W.H < -1).mean())
    if q in ("no", "0") or agua < .03: return False
    if q != "auto": return True
    return W.cfg.militar > 0 and agua > .05 and r.random() < .55


def trazar(W):
    """La última de las grandes: necesita saber dónde han quedado el puerto y su bocana."""
    from . import militar
    r = rng(W.cfg, "isla fortificada")
    if not decide(W, r): return
    if getattr(W, "mil", None) is None: militar.reparto(W)
    b = W.mil["bando"] if r.random() < .7 else W.mil["otro"]; V = [np.asarray(q, float) for f in W.reservas for q in (f["todo"], *f.get("anexos", []))]; I = [q for q in naturales(W) if all(fuera(v, q[2])[0] > np.sqrt(q[3] * 1e4 / np.pi) + 90. for v in V)]
    if not I: W.log["isla fortificada"] = "no hay isla donde quepa"; return
    mejor = None; W.log["isla_no"] = []
    for q in I[:3]:                                            # seis planteamientos por isla: vale el que mejor la escalona, y ninguno con un hueco en la muralla
        for k in range(6):
            H0 = W.H.copy(); n0 = len(W.cortes); X = ocupa(W, q, r, b, k > 0); mal = X is not None and ([] if bases.limpia(X[0]) else ["muro o portón mal"]) + [h[0] for h in T_.huecos(W, X[0]["murallas"])] + ["tierra derramada"] * (X[0].get("derrame", 0.) > 40.) + ["terreno cortado"] * (len(W.cortes) > n0) + ["vial quebrado"] * (max(rampa(v, lambda p: bil(W.H, p)) for v in X[0]["viales_mundo"]) > ROTO); del W.cortes[n0:]          # lo que se descarta no deja rastro
            if X is not None and not mal:
                n = len(X[0]["rellanos"]) + ("ciudadela" in X[0])
                if mejor is None or n > mejor[0]: mejor = (n, X, W.H.copy(), q)
            W.log["isla_no"] += mal or []; W.H[:] = H0; W.land = W.H > 0
            if mejor and mejor[0] > 2: break
        if mejor: break
    if mejor is None: W.log["isla fortificada"] = "ninguna isla se deja"; return
    _, X, H1, q = mejor; W.H[:] = H1; W.land = W.H > 0
    F, S, a, g = X; W._mar = None; mv = np.abs(S.N - S.H0)[np.abs(S.N - S.H0) > .05]; aerodromo.registra(W, F, a, g, (float(mv.mean()), float(mv.max())), 0., "isla fortificada")
    W.log["isla fortificada"] = {"ha": round(q[3], 1), "a": round(q[4]), "rellanos": F["rellanos"], "muro": F["estilo"], "bando": b, "batería": F["batería"] is not None, "centinelas": F["centinelas"], "dientes": F["dientes"], "rampa": round(F["rampa_máx"], 3), "desmonte": F["desmonte"]}
