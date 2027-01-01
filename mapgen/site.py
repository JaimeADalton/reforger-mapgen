"""El tablero: qué hay puesto, dónde cabe algo más y cómo se colocan piezas y composiciones."""
import re
import cv2
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from .core import CELL, azar, bil, has, medidas, near, slope_deg, smooth01, trad, pega, talud, vetada
from .estacion import sirve
from . import umbral
from .network import SPEC
from .solid import CERCA, CHOCA, EDIFICIO, LOSA, OBJETO, POSTE, ROCA, SUELO, TRONCO, Solids, borde, box, convex, crown, exento, foot, kind, low, pen, quad, rot, verde
from .surtido import guarda
from .terrain import _stamp_edge

REAL = {"asfalto": 4., "tierra": 2.1, "pista forestal": 2.25, "calle": 2.3, "sendero": .9}          # semiancho de la calzada dibujada
GLACIS = {EDIFICIO: 26., CERCA: 4., OBJETO: 4., LOSA: 4., POSTE: 3.}          # metros libres entre lo civil y un recinto militar
COPA = .5          # parte del radio de copa que debe quedar libre de paredes
bear = lambda v: float(np.degrees(np.arctan2(v[0], v[1])))


def corners(name, x, z, yaw, m=0.): return quad(foot(name, x, z, yaw), m)


MOJADO = re.compile(r"(Boat|Pedal|FishingNet|NetHanger|Lobster|FishingBuoy|FishingRope|Paddle_|LifeBuoy|SeaBollard)")          # enseres de agua


def paralela(f, B, aire=1.85, junto=1.45):
    """¿Acompaña la cerca f a alguna de B a menos de «aire» metros durante más de «junto»?"""
    u, l = (f[2:4], f[4]) if f[4] >= f[5] else (np.array([-f[3], f[2]]), f[5])
    for b in B:
        v, m = (b[2:4], b[4]) if b[4] >= b[5] else (np.array([-b[3], b[2]]), b[5]); c = abs(v @ u)
        if c < .94 or m < .9: continue
        d = b[:2] - f[:2]; s = d @ u; a0, a1 = max(-l, s - m * c), min(l, s + m * c)
        if a1 - a0 > junto and abs((u * (a0 + a1) / 2 - d) @ np.array([-v[1], v[0]])) < aire: return True
    return False


class Site:
    def __init__(self, W):
        from . import militar
        self.W = W; n = W.n; self.agua = 8. if "delta" in W.ent["rasgos"] else 13.; self.occ = np.zeros((n, n), np.uint8); self.r = azar(W.cfg, "edificios"); W.site = self; self.sol = Solids(); self.cam = Solids(); self.paso = Solids(); self.junto = {}; self.units = []; self.casa = {}; self.fail = {}; self.mil = militar.suelo(W); self.pad = self.mil.copy(); self.moved = np.zeros((n, n), bool)
        D = np.full(W.H.shape, 1e9, np.float32); S = np.zeros_like(D)
        for L in W.roads: _stamp_edge(D, S, L.p, max(SPEC[L.kind][1], REAL[L.kind]) + (.55 if L.kind == "sendero" else 0.), 60., CELL)
        if getattr(W, "via", None):                            # la plataforma del tren también es suelo ocupado
            for k in ("p", "p2"): k in W.via and _stamp_edge(D, S, W.via[k], 5.4, 60., CELL)
        W.road_d, W.road_w = D, S; self.edge = D - S; self.slope = nd.gaussian_filter(slope_deg(W.H), 3)

    def dado(self, tag, *sitio):
        """Cambia de dado: lo que se decida desde aquí depende de esta tarea y de este sitio, no de cuánto se haya construido antes en otra parte."""
        self.r = azar(self.W.cfg, tag, *sitio); return self.r

    def road(self, L):
        """Da de alta una vía abierta después de la red principal (callejas, accesos)."""
        W = self.W; W.roads.append(L); L.cut = np.zeros(len(L.p), bool); _stamp_edge(W.road_d, W.road_w, L.p, max(SPEC[L.kind][1], REAL[L.kind]) + (.55 if L.kind == "sendero" else 0.), 60., CELL); self.edge = W.road_d - W.road_w; return L

    def half(self, L): return max(SPEC[L.kind][1], REAL[L.kind])

    # ------------------------------------------------ edificios
    def free(self, name, x, z, yaw, m=2., slope=13., road=1.2):
        W = self.W; f = foot(name, x, z, yaw, 1., m); u, v = np.meshgrid(np.linspace(-f[4], f[4], max(3, int(f[4]) + 1)), np.linspace(-f[5], f[5], max(3, int(f[5]) + 1))); q = f[:2] + u.ravel()[:, None] * f[2:4] + v.ravel()[:, None] * np.array([-f[3], f[2]]); lim = W.cfg.size - 8
        if (q < 8).any() or (q > lim).any(): return False
        if not getattr(self, "tropa", False) and getattr(W, "mil_d", None) is not None and low(W.mil_d, q, CELL) < GLACIS[EDIFICIO]: return False          # ninguna casa a la sombra de una cerca militar
        if near(self.occ, q).any() or (bil(self.edge, q) < road).any() or near(W.H, q).min() < W.alto(1.5) or near(W.river_d, q).min() < self.agua or near(self.slope, q).mean() > slope: return False
        if np.ptp(near(W.H, q)) > 3.8: return False          # una nave larga no se planta atravesada en la ladera
        return not len(self.sol.hits(f, CHOCA[EDIFICIO]))

    def mark(self, C): cv2.fillPoly(self.occ, [np.rint(np.asarray(C) / CELL).astype(np.int32)], 1)

    def put(self, name, x, z, yaw, typ, nuc=-1, pad=True, m=1.):
        W = self.W; f = foot(name, x, z, yaw); self.mark(quad(f, m)); g = -len(W.buildings) - 1; self.sol.add(f, EDIFICIO, g); b = {"g": g, "pf": name, "x": float(x), "z": float(z), "yaw": float(yaw) % 360, "type": typ, "nuc": nuc, "f": f, "tropa": getattr(self, "tropa", False)}; W.buildings.append(b)
        for c in umbral.claros(b): self.paso.add(c, OBJETO, g)          # delante de cada puerta no se pone nada, desde el primer momento
        if pad: self.level(quad(f, 1.5))
        return b

    def pisa(self, name, x, z, yaw, sc=1., dy=0.):
        """¿Cerraría esta pieza una puerta o la senda que lleva a ella?"""
        f = umbral.estorba((name, x, z, yaw, sc, dy)) if self.paso.n else None; return f is not None and len(self.paso.hits(f, None, None, .04)) > 0

    def apiña(self, name, x, z):
        """¿Hay ya otra papelera, buzón o cabina a menos distancia de la que se guardan entre sí?"""
        k = guarda(name)
        if k is None: return False
        V = [(k[0], k[1])] + [(f, 4.) for f in self.junto if f != k[0] and "TrashBin" in f and "TrashBin" in k[0]]          # el cubo de casa y la papelera de la calle tampoco se arriman
        return any(i < 0 or self.sol.k[i] >= 0 for f, m in V for a, b, i in self.junto.get(f, ()) if (a - x) ** 2 + (b - z) ** 2 < m * m)

    def ajeno(self, w, M=None):
        """Cuánto puede moverse el terreno de esa ventana: nada en el suelo de una instalación militar y todo a diez metros de ella. Sus propias obras sí lo mueven."""
        m = self.mil[w]
        if getattr(self, "tropa", False) or not m.any(): return 1.
        k = smooth01(nd.distance_transform_edt(~m) * CELL / 10.); return k if M is None else np.where(M & ~m, 1., k)

    def level(self, C, R=26.):
        """Aplana el solar: casi llano bajo la huella y transición creciente hasta unos 25 m, como en las referencias."""
        W = self.W; lo = np.maximum(((C.min(0) - R) / CELL).astype(int), 0); hi = ((C.max(0) + R) / CELL).astype(int) + 2; w = (slice(lo[1], min(hi[1], W.n)), slice(lo[0], min(hi[0], W.n))); old = W.H[w]; M = np.zeros(old.shape, np.uint8); cv2.fillPoly(M, [np.rint(C / CELL - lo).astype(np.int32)], 1); M = M > 0
        if not M.any(): return
        z = float(np.median(old[M])); e = self.edge[w]; rd = e < 0
        if rd.any():                                           # la casa se asienta a la altura de su calle, no colgada sobre ella
            g = np.argwhere(rd); g = g[np.argmin(((g[:, ::-1] + lo) * CELL - C.mean(0)).__pow__(2).sum(1))]; zr = old[tuple(g)]; dr = max(float(e[M].min()), 0.); z0 = z; z = float(np.clip(z, zr - .06 * dr - .15, zr + .10 * dr + .25)); t_ = 1.9 if dr < 9 else .8; z = float(np.clip(z, z0 - t_, z0 + t_))          # sin levantar un cerro artificial cuando la vía más próxima pasa por otra cota
        self.pad[w] |= M; d = np.where(M, 0, nd.distance_transform_edt(~M) * CELL); room = .035 + d * (.02 + .30 * smooth01(d / 22)); new = np.clip(old, z - room, z + room); f = smooth01((R - d) / 14) * smooth01((e - .3) / 5.); self.moved[w] |= f > .02; f = np.where(M, 1., f) * self.ajeno(w, M); lock = (self.edge[w] < 1) | (W.river_d[w] < 12); pega(W, w, np.where(lock, old, old + (new - old) * f), "solar")

    def quarry(self, p, d, R=33.):
        """Excava el tajo: explanada a la cota del acceso, frentes de 60° y una berma intermedia; lo que falta por abajo se terraplena."""
        W = self.W; r = self.r; c = p + d * (R + 3); f = float(bil(W.H, p)[0]) - .1; lo = np.maximum(((c - 90) / CELL).astype(int), 0); hi = np.minimum(((c + 90) / CELL).astype(int), W.n); w = (slice(lo[1], hi[1]), slice(lo[0], hi[0])); Z, X = np.mgrid[w]; dx, dz = X * CELL - c[0], Z * CELL - c[1]; a = np.arctan2(dz, dx); k = r.uniform(0, 6.3, 3); q = np.hypot(dx, dz) + 2.4 * np.sin(2 * a + k[0]) + 1.6 * np.sin(5 * a + k[1]) + .8 * np.sin(11 * a + k[2]); e = np.maximum(q - R, 0)
        up = f + np.interp(e, [0, 3.4, 7.2, 10.8, 13, 40, 100], [0, 6., 6.3, 12.5, 14, 60, 300]); dn = f - talud(e, .55); H = W.H[w]; lock = (self.edge[w] < 1.2) | (W.river_d[w] < 14) | self.mil[w]; ajena = [np.c_[L.p[m], np.full(m.sum(), SPEC[L.kind][1])] for L in W.roads for m in [np.linalg.norm(L.p - c, axis=1) < 170.] for m in [m & (np.linalg.norm(L.p - p, axis=1) > 45.) if min(np.linalg.norm(L.p[0] - p), np.linalg.norm(L.p[-1] - p)) < 4. else m] if m.any()]
        N = np.minimum(H, up); N = np.where(dn > N, N + np.minimum(dn - N, 3.2 * (1 - smooth01(e / 11.))), N)          # se cava ladera adentro; por abajo solo se rellena lo que da una pala, no un dique
        if ajena: A = np.vstack(ajena); d_, i_ = cKDTree(A[:, :2]).query(np.c_[X.ravel(), Z.ravel()] * CELL); m_ = (np.maximum(d_ - A[i_, 2] - 2.4, 0) * .72).reshape(H.shape); N = H + np.clip(N - H, -m_, m_)          # a la pista que pasa por encima no se le quita el suelo: queda su talud
        pega(W, w, np.where(lock, H, N), "cantera"); self.moved[w] |= (e < 3) & ~lock & (np.abs(N - f) < 1.); self.pit = (c, R, f); W.pits = getattr(W, "pits", []) + [self.pit]; self.slope = nd.gaussian_filter(slope_deg(W.H), 3)

    def soften(self):
        """Suaviza los encuentros entre explanadas, taludes y cunetas; ni calzadas ni explanadas se mueven."""
        H = self.W.H; k = nd.gaussian_filter(self.moved.astype(np.float32), 1.) * smooth01((self.edge - .4) / 2.) * ~self.pad * (self.W.river_d > 12)
        for _ in range(3): H += (nd.gaussian_filter(H, .9) - H) * k
        self.slope = nd.gaussian_filter(slope_deg(H), 3)

    # ------------------------------------------------ objetos
    def seat(self, name, x, z, yaw, sc=1.):
        """Asiento de una pieza plana y larga: plano ajustado al terreno bajo toda su huella. (cabeceo, balanceo, cota sobre el origen)"""
        b = box(name); u, v = np.meshgrid(np.linspace(b[0], b[3], 5) * sc, np.linspace(b[2], b[5], 3) * sc); u, v = u.ravel(), v.ravel(); a = np.radians(yaw); c, s = np.cos(a), np.sin(a); h = bil(self.W.H, np.c_[x + u * c + v * s, z - u * s + v * c]); h0 = float(bil(self.W.H, np.array([[x, z]]))[0]); k = np.linalg.lstsq(np.c_[u, v, np.ones(len(u))], h - h0, rcond=None)[0]; e = h - h0 - np.c_[u, v, np.ones(len(u))] @ k
        return float(np.degrees(np.arctan(k[1]))), float(-np.degrees(np.arctan(k[0]))), float(k[2] + .6 * max(e.max(), 0))

    def tilt(self, x, z, yaw):
        """Cabeceo y balanceo para asentar sobre el terreno: signos comprobados con 56 000 piezas inclinadas de las referencias."""
        h = bil(self.W.H, [(x + 1, z), (x - 1, z), (x, z + 1), (x, z - 1)]); gx, gz = (h[0] - h[1]) / 2, (h[2] - h[3]) / 2; a = np.radians(yaw); c, s = np.cos(a), np.sin(a); return float(np.degrees(np.arctan(gx * s + gz * c))), float(-np.degrees(np.arctan(gx * c - gz * s)))

    def ok(self, name, x, z, yaw, sc=1., P=None, road=.2, m=0., cam=True, skip=None, slope=28.):
        W = self.W; k = kind(name); f = foot(name, x, z, yaw, sc, m); q = np.vstack([f[:2], quad(f)]); q = np.vstack([q, (q[1:] + np.roll(q[1:], -1, 0)) / 2]) if f[4] + f[5] > 1.6 else q; lim = W.cfg.size - 3
        if (q < 3).any() or (q > lim).any(): return None
        if not getattr(self, "tropa", False) and k in GLACIS and getattr(W, "mil_d", None) is not None and low(W.mil_d, q, CELL) < GLACIS[k]: return None          # nada civil dentro de una instalación, ni una casa arrimada a su cerca
        if P is not None and convex(P, q) < .06: return None
        if road is not None and low(self.edge, q, CELL) < road: return None
        if low(W.H, q, CELL) < W.alto(.7) or low(W.river_d, q, CELL) < 6 or low(self.slope, q[:1], CELL) > (min(slope, 9. if f[4] * f[5] > .3 else 15.) if k == OBJETO else slope): return None          # nadie deja un contenedor en un talud
        if cam and k in (OBJETO, POSTE, TRONCO, ROCA) and len(self.cam.hits(f)): return None
        if k == TRONCO and len(self.sol.hits(foot(name, x, z, yaw, sc, COPA * crown(name) * sc), (EDIFICIO,))): return None
        if k not in (LOSA, EDIFICIO) and (self.pisa(name, x, z, yaw, sc) or self.apiña(name, x, z)): return None
        if k == LOSA: return None if len(self.sol.hits(f, tuple(c for c in CHOCA[k] if c != LOSA), skip, .012)) or len(self.sol.hits(f, (LOSA,), skip, .03)) else f
        if len(self.sol.hits(f, CHOCA[k], skip, 1e-6)): return None
        if skip is not None and skip < 0:                      # se ha pisado la caja de una casa a propósito (porche, alero, planta en L): que quede por delante de la pared de verdad
            if skip not in self.casa: self.casa = {b["g"]: b for b in W.buildings if "g" in b}
            b = self.casa.get(skip)
            if b is not None and b["pf"] in medidas()["fachadas"] and pen(f, np.asarray(b["f"], float)[None])[0] > 0 and not exento(b["pf"], b["f"], borde(f), .03): return None
        return f

    def spot(self, layer, name, x, z, yaw, sc=1., tag="", lay=None, tilt=True, tr=True, **kw):
        """Coloca una pieza si cabe. Devuelve el índice del sólido (o −1 si no ocupa) o None."""
        name = sirve(self.W, trad(name, x * 7 + z * 13) if tr else name, x, z)          # lo que esa pieza es en este país y en esta época
        if name is None or vetada(name) or MOJADO.match(name) and self.W.geo.get("seco"): return None
        f = self.ok(name, x, z, yaw, sc, **kw)
        if f is None: return None
        k = kind(name); p = ro = dy = 0.
        if tilt and k in (OBJETO, LOSA, SUELO, ROCA) and (verde(name) or box(name)[4] < 1.65 or "wreck" in name): p, ro = self.tilt(x, z, yaw); p, ro = (0., 0.) if max(abs(p), abs(ro)) < .6 and name[1] != "_" else (p, ro)
        if k == OBJETO and max(abs(p), abs(ro)) > 3. and (b_ := box(name))[4] > .75 * max(b_[3] - b_[0], b_[5] - b_[2]): p, ro = float(np.clip(p, -3., 3.)), float(np.clip(ro, -3., 3.))          # lo que tiene patas o pie se nivela: un buzón no se tumba con la cuesta
        if tilt and k == LOSA: p, ro, dy = self.seat(name, x, z, yaw, sc)
        self.W.add(layer, name, x, z, yaw, sc, dy=dy, pitch=p, roll=ro, tag=tag, tr=False); i = self.sol.add(f, k) if k != SUELO else -1
        if (g_ := guarda(name)) is not None: self.junto.setdefault(g_[0], []).append((float(x), float(z), i))
        return i

    def doble(self, f, skip=None, aire=1.85, junto=1.45):
        """¿Correría esta cerca en paralelo y casi pegada a otra que ya está? Dos vallas a un metro no las pone nadie."""
        u, l = (f[2:4], f[4]) if f[4] >= f[5] else (np.array([-f[3], f[2]]), f[5]); return paralela(f, self.sol.B[self.sol.near(np.array([f[0], f[1], u[0], u[1], l, aire + .5]), (CERCA,), skip)], aire, junto)

    def path(self, a, b, w=1.5):
        """Reserva un paso libre entre dos puntos."""
        a, b = np.asarray(a, float), np.asarray(b, float); v = b - a; L = np.linalg.norm(v)
        if L > .5: v = v / L; self.cam.add(np.array([*(a + b) / 2, v[0], v[1], L / 2, w / 2]), OBJETO)

    def senda(self, Q, w=1.4, limpia=.9):
        """El camino que se pisa a diario, de la puerta a la calle: ni trastos ni matas en medio."""
        for a, b in zip(Q[:-1], Q[1:]):
            a, b = np.asarray(a, float), np.asarray(b, float); self.path(a, b, w); v = b - a; L = np.linalg.norm(v)
            if L > .5: v = v / L; self.paso.add(np.array([*(a + b) / 2, v[0], v[1], L / 2, limpia / 2]), OBJETO)

    # ------------------------------------------------ composiciones
    def comp(self, name, base, beta, P=None, free=False, layer="Detalle", need=.5, road=.2, mirror=None, sc=1., salvo=None, marca=""):
        """Coloca una composición. base: punto de la pared o cerca (o centro, si free); beta: rumbo hacia fuera de la pared."""
        from .decor import COMP
        if self.W.geo.get("seco") and any(MOJADO.match(n) for q in COMP[name][0] for n in ((q[0],) if isinstance(q[0], str) else q[0])): return None          # sin agua no hay barcas ni redes
        from .surtido import Surtido
        r, W = self.r, self.W; items, var = COMP[name]; su = W.__dict__.setdefault("surtido", None) or Surtido(r); W.surtido = su; su.r = r; cl = tuple(np.rint(np.asarray(P).mean(0)).astype(int)) if P is not None else tuple(np.rint(np.asarray(base) / 40).astype(int)); var = {k: str(r.choice(v)) for k, v in var.items()}; mi = (r.random() < .5 if mirror is None else mirror); g = -1 if mi else 1; R = rot(beta); done = []; tot = 0; last = None; n0 = {k: len(v) for k, v in W.items.items()}; n0[""] = len(su.hist)
        for j, (names, u, v, dy, fl) in enumerate(items):
            if "?" in fl and r.random() > fl["?"]: continue
            for rep in range(fl.get("x", 1)):
                n = str(names[r.integers(len(names))])
                for k_, v_ in var.items(): n = n.replace("%" + k_, v_)
                n = sirve(W, trad(n, int(r.integers(97))), *base)
                if n is None:                                  # aquí no se ve esa pieza: sin la principal no hay escena
                    if j == 0 and rep == 0: self._undo(done, n0); return 0
                    continue
                if j == 0 and rep == 0 and not su.manda(n, cl, getattr(self, "tema", "calle")): return 0
                if rep == 0: h_ = len(su.hist)
                if j and rep == 0 and "^" not in fl:           # la pieza principal manda; las demás, según lo visto ya por el pueblo
                    n = su.da(n, cl, getattr(self, "tema", "calle"))
                    if n is None: break
                elif j and rep: n = n_
                n_ = n
                sc_ = fl.get("@", 1.); b = box(n); yl = (r.uniform(0, 360) if dy is None else g * dy + r.normal(0, fl.get("~", 2.2))); a = np.radians(yl); q = np.array([(b[i], b[k]) for i in (0, 3) for k in (2, 5)]) * sc_; lx, lz = q[:, 0] * np.cos(a) + q[:, 1] * np.sin(a), -q[:, 0] * np.sin(a) + q[:, 1] * np.cos(a)
                if "^" in fl:                              # encima de la pieza anterior
                    if last is None: continue
                    pn, px, pz, py, pt, prl, ps, pd = last; o = rot(py) @ np.array([g * u + rep * .3, v]); i_ = self.tilt(px, pz, py); h_0, h_1 = bil(W.H, np.array([[px, pz], [px + o[0], pz + o[1]]])); W.add(layer, n, px + o[0], pz + o[1], py + yl, sc_, dy=float(h_0 - h_1) * (max(abs(i_[0] - pt), abs(i_[1] - prl)) > 1.) + pd + box(pn)[4] * ps - b[1] * sc_ + .005, pitch=pt, roll=prl, tag="sobre", tr=False); continue
                wd = np.ptp(lx) + .06; uu = g * (u + rep * wd) - (lx.min() + lx.max()) / 2 + r.normal(0, .025); vv = v - (lz.min() + lz.max()) / 2 if free else v - lz.min(); x, z = np.asarray(base) + R @ np.array([uu, vv]); yaw = beta + yl; tot += 1; i = self.spot(layer, n, x, z, yaw, sc_, P=P, road=road, tilt="/" not in fl, tr=False, skip=salvo, tag=marca if j == 0 and v <= .5 else "")
                if i is None:
                    if j == 0 and rep == 0: self._undo(done, n0); return 0
                    last = None
                    if j and rep == 0: su.deshaz(h_)          # no cupo: tampoco cuenta como vista
                    continue
                if "/" in fl: L_ = W.items[layer]; L_[-1] = L_[-1][:6] + (float(fl["/"]),) + L_[-1][7:]          # apoyado en la pared
                done.append(i); e = W.items[layer][-1]; last = (n, x, z, yaw, e[6], e[7], sc_, e[5])
        if tot and len(done) < need * tot: self._undo(done, n0); return 0
        # Guardar sólo escenas aceptadas. El repaso de estilo cambia los modelos y
        # el asiento cambia las cotas, pero se conserva la posición de cada pieza.
        if done and layer in ("Calle", "Parque", "Muelle", "Detalle"):
            piezas = W.items[layer][n0.get(layer, 0):]
            if any(q[0].startswith(("Bench", "BinStreet", "TrashBin", "FlowerpotStreet", "GarbageContainer")) for q in piezas):
                W.__dict__.setdefault("escenas_urbanas", []).append(
                    (layer, name, float(beta), tuple(q[1:3] for q in piezas)))
        return len(done)

    def _undo(self, done, n0):
        for i in done:
            if i >= 0: self.sol.drop(i)
        for k, v in self.W.items.items(): del v[n0.get(k, 0):]
        if "" in n0: self.W.surtido.deshaz(n0[""])

    def clear(self, layers):
        """Retira lo natural que haya quedado dentro de algo construido, de un tronco o fuera del mapa, y registra los troncos."""
        W, S = self.W, self.sol; n = 0; hard = (EDIFICIO, CERCA, OBJETO, POSTE, ROCA); lim = W.cfg.size - 2.5
        for lay in (*layers, *[x for x in W.items if x not in layers]):
            out = []; Q = W.items.get(lay, []); E = bil(self.edge, np.array([(q[1], q[2]) for q in Q])) if Q else ()
            for q, ed in zip(Q, E):
                k = kind(q[0])
                if q[8] == "sobre" or lay not in layers and k != SUELO: out.append(q); continue
                bad = lay in layers and ed < .15 or not (2.5 < q[1] < lim and 2.5 < q[2] < lim)
                if not bad:
                    f = foot(q[0], q[1], q[2], q[3], q[4]); near_ = any(c in S.cells for c in S._cells(foot(q[0], q[1], q[2], q[3], q[4], max(3., COPA * crown(q[0]) * q[4] + 1.)) if k == TRONCO else f))
                    if near_: bad = len(S.hits(f, {TRONCO: (*hard, LOSA), ROCA: (EDIFICIO, CERCA, OBJETO, POSTE, TRONCO, LOSA)}.get(k, hard), None, .01)) > 0
                    if near_ and not bad and k == TRONCO: bad = len(S.hits(foot(q[0], q[1], q[2], q[3], q[4], COPA * crown(q[0]) * q[4]), (EDIFICIO,))) > 0
                    if k == ROCA and not bad: bad = low(self.edge, np.vstack([quad(f), f[None, :2]]), CELL) < .15
                    if not bad and lay in layers: bad = self.pisa(*q[:5])
                    if not bad and k == TRONCO: S.add(f, TRONCO)
                if bad: n += 1
                else: out.append(q)
            W.items[lay] = out
        return n
