"""El río y el pueblo. Cada orilla es una sucesión de tramos distintos, elegidos por lo que hay en el sitio.

Qué decide el tramo: lo cerca que está el centro, si la curva es exterior (el agua muerde) o interior (deja playa), la altura
de la orilla y el ancho libre hasta la primera calle. Ningún tipo se repite seguido y los singulares pierden peso al usarse.
El paseo es una única senda continua que cambia de ancho, de trazado y de firme al pasar de un tramo a otro."""
import cv2
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from .core import CELL, azar, bil, has, near, pf, resample, rng, smooth01, tangents, pega
from . import costa
from .lots import follow
from .site import bear
from .solid import CERCA, EDIFICIO, LOSA, OBJETO, POSTE, ROCA, SUELO, TRONCO, box, foot, kind, quad, rot

H_ = lambda s: [n for n in s.split() if has(n)]
CARA = .78          # del eje del muro al canto de su coronación
MUROS = {"piedra": (H_("StoneRetainingWall_01_8m"), H_("StoneRetainingWall_01_4m")), "piedra vieja": (H_("StoneRetainingWall_01_8m_V2"), H_("StoneRetainingWall_01_4m_V2")), "hormigón": (H_("ConcreteRetainingWall_01_8m"), H_("ConcreteRetainingWall_01_4m"))}
BAJOS = {"mampostería": (H_("StoneWall_02_4m_v1 StoneWall_02_4m_v2 StoneWall_02_4m_v3"), 3.84), "tapia": (H_("BrickWallOld_01_4m_A BrickWallOld_01_4m_B"), 4.03), "palos": (H_("PoleFence_01_3m"), 3.02), "forja": (H_("MetalFenceDecorative_E_02_3m_white"), 3.05), "forja azul": (H_("MetalFenceDecorative_E_02_3m_blue"), 3.05)}
BARANDAS = {"tubo": (H_("PipeRailing_01_6m"), 6.03), "tubo rojo": (H_("PipeRailing_01_darkred_6m"), 6.03), "tubo viejo": (H_("PipeRailing_01_6m_Old PipeRailing_01_3m_Old")[:1], 6.03), "tubo corto": (H_("PipeRailing_01_3m"), 3.03), "forja baja": (H_("MetalFenceDecorative_E_01_3m_Turquoise"), 3.04), "forja naranja": (H_("MetalFenceDecorative_E_01_3m_Orange"), 3.04)}
BARANDAS = {k: v for k, v in BARANDAS.items() if v[0]}; BAJOS = {k: v for k, v in BAJOS.items() if v[0]}
FIRME = {"adoquín": "Cobblestone_01_Wave", "zahorra": "Pebbles_02", "tierra": "Dirt_01", "hormigón": "Concrete_01", "tierra clara": "Dirt_03"}
#            largo m    senda a … del agua  ancho senda  firmes
TRAMO = {"muelle": ((17, 44), (3.3, 5.2), (2.6, 4.6), ("adoquín", "adoquín", "hormigón", "zahorra")), "plazuela": ((17, 26), (6., 8.5), (3., 4.5), ("adoquín", "zahorra")), "mirador": ((16, 25), (3.6, 5.), (2.2, 3.4), ("adoquín", "hormigón", "zahorra")), "murete": ((16, 42), (5.2, 8.5), (1.6, 2.9), ("zahorra", "tierra", "adoquín")),
         "escollera": ((13, 34), (5., 8.), (1.4, 2.4), ("tierra", "zahorra")), "varadero": ((13, 24), (9., 12.5), (1.8, 3.), ("tierra", "hormigón")), "lavadero": ((9, 14), (7., 9.5), (1.6, 2.4), ("zahorra", "tierra")), "pradera": ((18, 46), (7., 14.), (1.2, 2.2), ("tierra", "tierra clara")), "natural": ((18, 62), (9., 17.), (.9, 1.4), ("tierra clara", "tierra"))}
CORONA = H_("ConcretePanel_01_A ConcretePanel_01_B ConcretePanel_01_C ConcretePanel_01_D"); LARGA, FONDA, RESALTE, BAJA = 3.87, 1.92, .035, .12          # losas de la hilada que corre detrás del muro, lo que asoman sobre su coronación, y la pendiente del río que el muelle entero acompaña antes de escalonarse
RIBERA = H_("t_alnus_glutinosa_2s t_alnus_glutinosa_2f t_alnus_glutinosa_3s t_salix_fragilis_2s t_salix_fragilis_3s"); JOVEN = H_("t_betula_pendula_1s t_carpinus_betulus_1f t_alnus_glutinosa_2f t_sorbus_aucuparia_1w"); MATA = H_("b_salix_cinerea_1 b_salix_cinerea_1w b_salix_cinerea_0 b_corylus_avellana_1 b_sambucus_nigra_1 b_rubus_idaeus_1s b_rosa_canina_0s"); JUNCO = H_("b_phragmites_australis_1 b_phragmites_australis_1b"); BLOQUE = ["GraniteStone_01", "GraniteStone_02", "GraniteStone_03", "Granite_Boulder_01", "Granite_Boulder_02", "Granite_BeachStone_01", "Granite_BeachStone_03"]
PASEO = H_("t_tilia_cordata_3s t_betula_pendula_2s t_betula_pendula_3s t_sorbus_aucuparia_2s t_carpinus_betulus_2s t_carpinus_betulus_3f t_salix_fragilis_2s t_populus_nigra_3s"); YERBA = H_("c_arrhenatherum_elatius_01 c_achillea_millefolium_01 p_artemisia_vulgaris_0s p_urtica_dioica_0s p_echium_vulgare_0s ")


class Bank:
    """Una orilla en coordenadas propias: s a lo largo (cada metro) y t desde el borde del agua tierra adentro."""
    def __init__(self, q, out, zw, **kw): self.q, self.out, self.zw = q, out, zw; self.L = len(q) - 1.; self.__dict__.update(kw)
    def f(self, A, s): return np.interp(s, np.arange(len(A)), A)
    def dir(self, s): v = np.array([self.f(self.out[:, 0], s), self.f(self.out[:, 1], s)]); return v / np.linalg.norm(v)
    def P(self, s, t): return np.array([self.f(self.q[:, 0], s), self.f(self.q[:, 1], s)]) + self.dir(s) * t
    def line(self, a, b, t): s = np.arange(a, b + .01, 1.); T = t(s) if callable(t) else np.full(len(s), float(t)); return np.array([self.P(x, y) for x, y in zip(s, T)])


DURO = ("muelle", "plazuela", "mirador")


def raudal(B, tope=.11):
    """Dónde cae el río más deprisa de lo que un muelle puede acompañar: ahí la coronación sería una escalera de losas sueltas, y lo que hay en un raudal es orilla de piedra."""
    n = len(B.zw); a = np.arange(n); v = np.abs(np.interp(a + 2., a, B.zw) - np.interp(a - 2., a, B.zw)) / 4.; return nd.maximum_filter1d(v, 5) > tope if n > 5 else np.zeros(n, bool)


def weights(U, bend, h, room, N):
    """Peso de cada tramo según el sitio. U urbanidad 0..1; bend > 0 en curva exterior; h altura de la orilla; room ancho libre."""
    w = {"muelle": 2.6 * smooth01((U - .42) / .3) * (room > 6.5), "plazuela": 2.4 * smooth01((U - .4) / .25) * (room > 14) * (N >= 18), "mirador": 1.1 * smooth01((U - .25) / .3) * (1 + 1.6 * max(bend, 0)) * (h > 1.2), "murete": 1.8 * smooth01((U - .18) / .3) * (room > 9), "escollera": .5 + 2.4 * max(bend, 0) * (h > 1.), "varadero": (.5 + 1.9 * max(-bend, 0)) * (h < 2.6) * (room > 14), "lavadero": .7 * smooth01((U - .15) / .2) * smooth01((.95 - U) / .2) * (room > 11) * (h < 2.4), "pradera": .9 + .8 * (room > 15), "natural": .25 + 2.6 * (1 - U)}
    return w


def compose(B, U, bend, h, room, N, r, rural, lo=0., hi=None):
    """Reparte la orilla (o su parte entre lo y hi) en tramos."""
    raudo = np.nonzero(raudal(B))[0]; hasta = lambda s: float(min((x for x in raudo if x >= s - 1), default=1e9)) - s          # metros de agua mansa por delante
    hi = B.L if hi is None else hi; s = float(lo); out = []; used = {}; prev = None; one = ("plazuela", "varadero", "lavadero", "mirador")
    while s < hi - 4:
        i = int(min(s + 9, B.L)); w = weights(U[i], bend[i], h[i], room[i], N)
        if rural: w = {k: v * {"muelle": 0, "plazuela": 0, "mirador": .25, "murete": .35, "lavadero": .3}.get(k, 1.) for k, v in w.items()}
        if B.seco: w.update(varadero=0., lavadero=0.)
        for k, n in used.items(): w[k] *= (.12 if k in one else .5) ** n
        if prev: w[prev] = 0.
        if len(raudo): w.update({a: 0. for a in DURO if hasta(s) < TRAMO[a][0][0]})
        if s == 0 and U[0] < .6: w = {"natural": 1., "pradera": .8}
        k = list(w); p = np.maximum([w[a] for a in k], 0); k = str(r.choice(k, p=p / p.sum())); l = min(float(r.uniform(*TRAMO[k][0])), hi - s)
        if k in DURO: l = min(l, hasta(s))
        if hi - s - l < 9 and not (k in DURO and hasta(s) < hi - s): l = hi - s
        out.append({"k": k, "a": s, "b": s + l, "o": float(min(r.uniform(*TRAMO[k][1]), room[i] - 2.2)), "w": float(r.uniform(*TRAMO[k][2])), "firme": str(r.choice(TRAMO[k][3])), "h": float(np.clip(np.median(h[int(s): int(s + l) + 1]) + r.normal(0, .22), {"varadero": .9, "lavadero": .9}.get(k, 1.15), 3.1)), "tw": float(r.uniform(.6, 2.3))}); used[k] = used.get(k, 0) + 1; prev = k; s += l
    if out and out[-1]["k"] in ("muelle", "plazuela", "mirador") and U[-1] < .5: out[-1]["k"] = "pradera" if len(out) < 2 or out[-2]["k"] != "pradera" else "natural"
    return out


def enrasa(V):
    """Dos obras de muelle que se tocan comparten coronación: manda el paseo grande o, si no lo hay, la más larga. Si no, quien pasa de una a otra tropieza."""
    duro = ("muelle", "plazuela", "mirador", "paseo"); i = 0
    while i < len(V):
        j = i
        while j < len(V) and V[j]["k"] in duro: j += 1
        if j - i > 1: h = max(V[i:j], key=lambda g: (g["k"] == "paseo", g["b"] - g["a"]))["h"]; [g.update(h=h) for g in V[i:j]]
        i = max(j, i + 1)
    return V


def promenade(B, N, W, L, g, i, u, U, bend, h, room, r):
    """El paseo del pueblo: un solo tramo largo, de obra continua, y a cada lado la orilla vuelve a ser la que era."""
    Q = N.get("paseo")
    if not Q or g != Q["g"] or not (hasattr(L, "q") if Q.get("mar") else L is W.rivers[Q["r"]]): return None
    k = np.interp(np.arange(len(B.q)), np.arange(len(u)), i[0] + u); manso = ~raudal(B); on = (k >= Q["i"][0]) & (k <= Q["i"][1]) & (room > 8.4) & manso; lab, n = nd.label(nd.binary_closing(on, iterations=4) & (room > 7.4) & manso)
    if not n: return None
    c = 1 + int(np.argmax(np.bincount(lab)[1:])); x = np.nonzero(lab == c)[0]; a, b = float(x[0]), float(x[-1])
    if b - a < 42: return None
    if a < 12: a = 0. if a < 5 else a
    dep = float(np.clip(np.percentile(room[int(a): int(b) + 1], 25) - 1.75, 6.6, 12.8)); used = [q["paseo"].get("plan") for q in W.nuclei if q.get("paseo")]; plan = next((str(x) for x in [*r.permutation(["alameda"] * (dep >= 9.6) + ["jardín", "malecón", "arboleda"]), "jardín"] if x not in used), str(r.choice(["jardín", "malecón", "arboleda"]))); tw = .8; w = float(np.clip(dep * {"alameda": .42, "jardín": .42, "malecón": .56, "arboleda": .48}[plan], 3.2, 6.6)); o = tw + 1.75 + w / 2 + {"alameda": 1.65}.get(plan, 0.)
    G = {"k": "paseo", "a": a, "b": b, "o": o, "w": w, "firme": "adoquín", "h": float(np.clip(np.median(h[int(a): int(b) + 1]), 1.25, 3.)), "tw": tw, "dep": dep, "plan": plan}; N["paseo"]["plan"] = plan; N["paseo"]["largo"] = round(b - a)
    return (compose(B, U, bend, h, room, N["size"], r, False, 0., a) if a > 13 else []) + [G] + (compose(B, U, bend, h, room, N["size"], r, False, b, B.L) if B.L - b > 13 else [])


def identity(r):
    """Lo que un pueblo repite de sí mismo: su piedra, su farola, su árbol. Lo demás cambia de tramo a tramo."""
    return {"muro": [str(x) for x in r.permutation([k for k, v in MUROS.items() if v[0]])], "baranda": [str(x) for x in r.permutation(list(BARANDAS))], "bajo": [str(x) for x in r.permutation(list(BAJOS))], "farola": str(r.choice(H_("LampStreet_E_01_4m LampStreet_E_01_6m LampStreet_E_02_single"))), "banco": [str(x) for x in r.permutation(H_("BenchStreet_01_green BenchStreet_01_red BenchStreet_01_yellow_red BenchStreet_02 BenchWooden_02_Worn BenchWooden_02_Painted BenchWooden_03"))], "árbol": [str(x) for x in r.permutation(PASEO)]}


def quays(S):
    """Traza las orillas de cada pueblo ribereño y modela su terreno antes de construir: las casas se asientan después."""
    W = S.W; W.quays = []; W.paved = []; r = rng(W.cfg, "orillas")
    for k in np.argsort([-n["size"] for n in W.nuclei]):
        N = W.nuclei[k]; J = np.array([L.p[e] for L in W.roads for e in (0, -1)]); hub = J[np.argmin(np.linalg.norm(J - N["p"], axis=1))]; me = identity(r)
        if N["size"] < 11: continue
        for L in W.rivers + costa.linea(W, N, r):
            sea = hasattr(L, "q"); d = np.linalg.norm(L.p - N["p"], axis=1); I = np.nonzero(d < N["r"] * 1.35)[0] if not sea else np.arange(len(L.p))
            if len(I) < 9: continue
            t = tangents(L.q if sea else L.p); nn = np.c_[-t[:, 1], t[:, 0]]; kv = nd.gaussian_filter1d(np.gradient(np.unwrap(np.arctan2(t[:, 1], t[:, 0]))) / 5, 2.); town = np.sign(((hub - L.p[I]) * nn[I]).sum(1).mean()) or 1.
            for g in ((town, -town) if not sea else (1.,)):
                q = L.p + nn * g * L.w[:, None]; q = np.c_[nd.gaussian_filter1d(q[:, 0], 1.6), nd.gaussian_filter1d(q[:, 1], 1.6)]; out = nn * g; out = np.c_[nd.gaussian_filter1d(out[:, 0], 2.), nd.gaussian_filter1d(out[:, 1], 2.)]
                if sea: q, out = L.q, L.o
                ok = np.zeros(len(q), bool); ok[I] = True; ok &= (q > 45).all(1) & (q < W.cfg.size - 45).all(1)
                for v in (-1, 2, 5): ok &= bil(S.edge, q + out * v) > 1.4
                if getattr(W, "via", None): ok &= bil(W.rail_d, q) > 12.          # el talud del ferrocarril se rehace al final: un muelle a su pie quedaría enterrado
                if not sea:                                    # en un meandro más cerrado que el río la orilla interior se pliega: ahí queda su playa natural
                    paso = (np.gradient(q, axis=0) * t).sum(1); pl = (paso < .35 * np.linalg.norm(np.gradient(L.p, axis=0), axis=1)) | (cKDTree(L.p).query(q)[0] < .86 * L.w); ok &= ~nd.binary_dilation(pl, iterations=2)
                if not sea:                                    # en una confluencia las dos orillas se estorban: ahí no se obra
                    for O in W.rivers:
                        if O is not L: d_, k_ = cKDTree(O.p).query(q); ok &= d_ > O.w[k_] + 11
                lab, m = nd.label(ok)
                for c in range(1, m + 1):
                    i = np.nonzero(lab == c)[0]
                    if len(i) < 7: continue
                    e = resample(q[i], 1.); u = np.linspace(0, len(i) - 1, len(e)); at = lambda A: np.interp(u, np.arange(len(i)), A[i]); o = np.c_[at(out[:, 0]), at(out[:, 1])]; o /= np.linalg.norm(o, axis=1)[:, None]; B = Bank(e, o, at(L.y), nuc=int(k), size=N["size"], id=me, L_=L, rural=bool(g != town) and not sea, mar=sea, seco=bool(W.geo.get("seco"))); lim = np.full(len(e), 26.)
                    for v in np.arange(26., 2., -1.): lim = np.where((bil(S.edge, e + o * v) < 1.3) | (near(S.occ, e + o * v) > 0), v - .6, lim)
                    room = nd.minimum_filter1d(lim, 9); h = nd.gaussian_filter1d(np.clip(bil(W.H, e + o * 10) - B.zw, .3, 6), 5); U = np.exp(-(np.linalg.norm(e - hub, axis=1) / (N["r"] * .85)) ** 2) * min(1., .55 + N["size"] / 60) * (.55 if g != town and not sea else 1.); bend = np.clip(-at(kv) * g * 70, -1.5, 1.5); B.room = room; B.seg = enrasa(promenade(B, N, W, L, g, i, u, U, bend, h, room, r) or compose(B, U, bend, h, room, N["size"], r, B.rural))
                    if B.seg: model(S, B, r); W.quays.append(B)
    W.log["orillas"] = [[(q["k"], round(q["b"] - q["a"])) for q in B.seg] for B in W.quays]
    suaviza(S)


def suaviza(S):
    """Las orillas de tierra se redondean a la escala de la malla: un talud vivo y oblicuo dibuja dientes de sierra en el agua."""
    W = S.W; rd = getattr(W, "agua_d", W.river_d); no = np.ones(W.H.shape, bool)
    for B in W.quays:
        for g in B.seg:
            if g["k"] not in ("muelle", "plazuela", "mirador", "paseo"): continue
            ij = np.rint(B.q[int(g["a"]): int(min(g["b"] + 1, len(B.q)))] / CELL).astype(int).clip(0, W.n - 1); no[ij[:, 1], ij[:, 0]] = False
    for q in W.bridges: no[int(np.clip(q[2] / CELL, 0, W.n - 1)), int(np.clip(q[1] / CELL, 0, W.n - 1))] = False
    d = nd.distance_transform_edt(no) * CELL if not no.all() else np.full(W.H.shape, 99.); f = smooth01((13 - rd) / 4) * smooth01((rd + 3) / 3) * smooth01((d - 11) / 5) * smooth01((S.edge - 1.5) / 3); f[W.H < -1.5] = 0; W.H = (W.H + (nd.gaussian_filter(W.H, 1.15) - W.H) * f).astype(np.float32)


def profile(g):
    """Perfil transversal del tramo: (t, cota sobre el agua)."""
    h, w, k = g["h"], g["tw"], g["k"]; e = g["o"] + g["w"] / 2 + 1.
    return {"muelle": ([-5, w - 1.15, w - .6, e], [-.8, -.6, h, h + .04]), "plazuela": ([-5, w - 1.15, w - .6, max(e, 13.)], [-.8, -.6, h, h + .1]), "mirador": ([-5, w - 1.15, w - .6, e], [-.9, -.7, h, h + .04]), "paseo": ([-5, w - 1.15, w - .6, g.get("dep", 9.)], [-.9, -.75, h, h + .08]), "murete": ([-4, 0, g["o"] - g["w"] / 2 - 1.6, g["o"] - g["w"] / 2 - .6, e], [-.6, -.1, h * .7, h, h + .1]), "escollera": ([-4, -.6, 2.8, e], [-.9, -.35, h, h + .1]),
            "varadero": ([-6, -2.4, 0, 8.5, max(e, 11.5)], [-1., -.5, -.1, .95, max(h, 1.05)]), "lavadero": ([-4, .2, .9, 5., max(e, 8.5)], [-.7, -.5, .32, .45, h]), "pradera": ([-3, 0, 7., max(e, 8.)], [-.5, -.06, min(h, 1.3) * .8, h])}.get(k)


def model(S, B, r):
    """Terreno, trazado del paseo y suelo reservado."""
    W = S.W; n = len(B.q); lo = np.maximum(((B.q.min(0) - 32) / CELL).astype(int), 0); hi = np.minimum(((B.q.max(0) + 32) / CELL).astype(int) + 1, W.n); w = (slice(lo[1], hi[1]), slice(lo[0], hi[0])); Z, X = np.mgrid[w]; P = np.c_[X.ravel(), Z.ravel()] * CELL; d, j = cKDTree(B.q).query(P); t = ((P - B.q[j]) * B.out[j]).sum(1); H = W.H[w].ravel().copy(); e = S.edge[w].ravel(); m = (d < 30) & (np.abs(d - np.abs(t)) < 2.5); fade = smooth01(np.minimum(j, n - 1 - j) / 4.) * smooth01((e - .4) / 3.)
    # la senda: el desvío de cada tramo, unido con una curva suave y un titubeo propio
    s = np.arange(n); mid, V = zip(*[(x, g) for g in B.seg for x in ((g["a"] + 7, g["b"] - 7) if g["k"] == "paseo" else ((g["a"] + g["b"]) / 2,))]); o = np.interp(s, mid, [g["o"] for g in V]) if len(mid) > 1 else np.full(n, B.seg[0]["o"]); wob = nd.gaussian_filter1d(r.normal(size=n + 80), 7)[40:-40]; wob = wob / max(wob.std(), 1e-6); am = np.interp(s, mid, [{"natural": 1.5, "pradera": 1.3, "escollera": .7, "murete": .5}.get(g["k"], .12) if g["k"] != "paseo" else 0. for g in V]) if len(mid) > 1 else (0. if B.seg[0]["k"] == "paseo" else 1.); B.o = np.minimum(nd.gaussian_filter1d(o, 5.) + wob * am, np.maximum(B.room - 1.6, 3.)); B.w = nd.gaussian_filter1d(np.concatenate([np.full(int(g["b"]) - int(g["a"]), g["w"]) for g in B.seg] + [np.full(n, B.seg[-1]["w"])])[:n], 2.) * (1 + .10 * np.roll(wob, 13) * np.clip(am * 9, 0, 1))
    for g in B.seg:
        if g["k"] == "mirador": x = np.clip((s - g["a"]) / (g["b"] - g["a"]), 0, 1); g["bulge"] = float(r.uniform(1.2, 2.4)); g["tw_"] = g["tw"] - g["bulge"] * np.sin(np.pi * x) ** .7
        else: g["tw_"] = np.full(n, g["tw"])
        p = profile(g)
        if p is None: continue
        i = m & (j >= g["a"]) & (j < g["b"]) & (t > p[0][0]) & (t < p[0][-1] + 12); q = t[i] - (g["tw_"][j[i]] - g["tw"]) * (t[i] < g["o"]); z = B.zw[j[i]] + np.interp(q, *p); f = np.where(q <= p[0][-1], 1., 1 - smooth01((q - p[0][-1]) / 12)) * fade[i] * np.where(q < -2, smooth01((q - p[0][0]) / 1.5), 1.); H[i] += (z - H[i]) * f
    pega(W, w, H, "orilla"); C = B.q + B.out * B.o[:, None]; B.path = C; edge = B.q + B.out * (B.o + B.w / 2 + .8)[:, None]; S.mark(np.vstack([B.q - B.out * 2, edge[::-1]])); B.lim = edge
    for g in B.seg:
        a, b = int(g["a"]), min(int(g["b"]) + 1, n - 1)
        if b - a < 2: continue
        if g["k"] == "paseo": x = np.arange(a, b + 1); f_, k_ = B.q[x] + B.out[x] * (g["tw"] + .3), B.q[x] + B.out[x] * g["dep"]; W.paved.append((np.vstack([f_, k_[::-1]]), {"alameda": "Pebbles_02", "malecón": "Concrete_01"}.get(g["plan"], "Grass_01"))); S.mark(np.vstack([B.q[x] - B.out[x], (B.q[x] + B.out[x] * (g["dep"] + .6))[::-1]]))
        L_, R_ = C - B.out * (B.w / 2)[:, None], C + B.out * (B.w / 2)[:, None]; W.paved.append((np.vstack([L_[a: b + 1], R_[a: b + 1][::-1]]), FIRME[g["firme"]]))
        if g["k"] == "plazuela": x = np.arange(a, b + 1); y = np.maximum(np.sin(np.pi * (x - a) / (b - a)), 0) ** .55; f_ = B.q[x] + B.out[x] * (g["tw"] + 1.2); k_ = B.q[x] + B.out[x] * (g["tw"] + 1.2 + (min(13.5, B.room[(a + b) // 2] - 1.2) - g["tw"]) * y)[:, None]; g["borde"] = k_; W.paved.append((np.vstack([f_, k_[::-1]]), FIRME[g["firme"]])); S.mark(np.vstack([f_, k_[::-1]]))
    B.joints = [(g["a"] + g["b"]) / 2 for g in B.seg if g["k"] in ("plazuela", "mirador", "varadero", "lavadero")] + [g["b"] for g in B.seg[:-1] if g["k"] in ("natural", "muelle", "pradera")] + [6., B.L - 6.]; B.joints = [x for x in B.joints if not any(g["k"] == "paseo" and g["a"] - 1 <= x <= g["b"] + 1 for g in B.seg)]


def masonry(S, B, line, top, mat, up=None):
    """Muro de contención con piezas largas y un remate corto."""
    big, small = MUROS[mat]; ln = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]; k_ = 0. if mat != "hormigón" else .13; at = lambda x: np.c_[np.interp(x, ln, line[:, 0]), np.interp(x, ln, line[:, 1])]
    if small and ln[-1] > 8:                                   # en una curva cerrada la pieza larga se sale de la línea y el terreno la atraviesa
        x = np.arange(4, ln[-1] - 3.9, 1.); fl = np.linalg.norm(at(x) - (at(x - 4) + at(x + 4)) / 2, axis=1).max() if len(x) else 0.
        if fl > .22: follow(S, line, small, "Muelle", pitch=3.9 + k_ * .7, top=top, up=up, road=.1, tiende=BAJA); return
    done = follow(S, line, big, "Muelle", pitch=7.86 + k_, top=top, up=up, road=.1, tiende=BAJA) if ln[-1] > 8 else []; e = max(done) + 3.95 if done else 0.
    if small and ln[-1] - e > 3.95: m = ln >= e; follow(S, line[m], small, "Muelle", pitch=3.9 + k_ * .7, top=lambda s, e=e: top(s + e), up=up, road=.1, tiende=BAJA) if m.sum() > 3 else None


HONDO = 2.8          # lo más que se hunde el fondo al pie de un muro de agua: en agua clara se ve
HONDO_MAS = 3.6, 4.6, 7.          # y lo que se le deja, poco a poco, donde la malla no da para más
ARENA = .25          # en un cauce seco la riada deja arena contra el muro: hasta aquí sube sobre la lámina
TALUD = 2.4          # y a esta distancia del eje ya es lecho llano


def pie(W, L, out, top, zw, frente=CARA + .05, dorso=CARA, lecho=None):
    """Ajusta los nodos del terreno junto a un muro de agua: por delante nada asoma y por detrás no queda hueco.

    La malla es de 2 m y el muro mide metro y medio, así que se busca la cota de cada nodo: los de delante pueden hundirse cuanto haga falta, nadie los ve. En un cauce seco (lecho = su cota) no hay agua que tape nada: un talud de arena baja del muro al lecho llano."""
    L, out = np.asarray(L, float), np.asarray(out, float); top, zw = np.broadcast_to(top, len(L)).astype(float), np.broadcast_to(zw, len(L)).astype(float); I, C, lo, hi = [], [], [], []
    fino = np.arange(0, len(L) - .99, .4); f_ = lambda A: np.stack([np.interp(fino, np.arange(len(L)), A[:, j]) for j in range(2)], 1); L0, out0, top0, zw0 = L, out, top, zw; Lf, of, tf, zf = f_(L), f_(out), np.interp(fino, np.arange(len(L)), top), np.interp(fino, np.arange(len(L)), zw)
    seco = lecho is not None; zl = np.broadcast_to(lecho if seco else 0., len(L)).astype(float); zl0, zlf = zl, np.interp(fino, np.arange(len(L)), zl); borde = TALUD; F = []
    for off, tapa in ((-frente, 1), (-frente - .12, 1), (-frente - .27, 1), (-frente - .5, 1), (-frente - .8, 1), (-frente - 1.2, 1), *([(-borde - x, 2) for x in (.05, .2, .45, .8, 1.3)] if seco else []), (dorso, 0), (dorso + .5, 0), (dorso + 1.2, 0)):
        L, out, top, zw, zl = (Lf, of, tf, zf, zlf) if tapa else (L0, out0, top0, zw0, zl0)          # la cara vista se mira cada 20 cm: un pico de tierra cabe entre dos muestras
        F.append(np.full(len(L), off)); p = L + out * off; x, z = p[:, 0] / CELL, p[:, 1] / CELL; i, j = np.floor(x).astype(int).clip(0, W.n - 2), np.floor(z).astype(int).clip(0, W.n - 2); u, v = x - i, z - j; b = u + v < 1
        I.append(np.stack([np.where(b, j * W.n + i, (j + 1) * W.n + i + 1), j * W.n + i + 1, (j + 1) * W.n + i], 1)); C.append(np.stack([np.where(b, 1 - u - v, u + v - 1), np.where(b, u, 1 - v), np.where(b, v, 1 - u)], 1)); hi.append(zl + .1 if tapa == 2 else zw + ARENA - .05 if tapa and seco else zw - .15 if tapa else np.full(len(L), 1e6)); lo.append(zl - .22 if tapa == 2 else np.full(len(L), -1e6) if tapa else top - .07)
    I, C, lo, hi, F = (np.concatenate(q) for q in (I, C, lo, hi, F)); nod, K = np.unique(I, return_inverse=True); K = K.reshape(I.shape); Q = np.c_[nod % W.n, nod // W.n] * CELL; d, k = cKDTree(L).query(Q); t = ((Q - L[k]) * out[k]).sum(1); h = W.H.ravel()[nod].astype(float); h0 = h.copy()
    hondo = np.full(len(nod), HONDO); det = t > dorso - .1
    for tope in (*HONDO_MAS, None):          # el fondo solo baja más allá de HONDO en los nodos donde, si no, la tierra atravesaría el muro
        a = np.where(t > dorso - .1, np.minimum(top[k] - .02, h0), zw[k] - hondo); b = np.where(t > dorso - .1, np.maximum(top[k] + np.where(t < 2.4, .1, .05), h0), np.where(t < -frente, np.where(t < -1.2, zw[k] - 1.1, zw[k] - .25) if not seco else np.maximum(h0, zw[k] - .25), top[k] - .02))          # con agua, el fondo al pie es parejo: sin él, la malla enseña picos
        if seco: d_ = t < dorso - .1; f_ = t < -borde + .1; a = np.where(f_, zl[k] - .22, np.where(d_, zl[k] - .45, a)); b = np.where(f_, zl[k] + .1, b)
        a = np.minimum(a, b); h = np.clip(h0, a, b); fr = (b - a > 1e-3).astype(float)
        for _ in range(900):
            r = (C * h[K]).sum(1); e = np.maximum(lo - r, 0) - np.maximum(r - hi - .06, 0)
            if np.abs(e).max() < .01: break
            c = C * fr[K]; g = e / np.maximum((c ** 2).sum(1), .02); s = np.zeros(len(h)); w = np.zeros(len(h)); m = np.abs(e) > 0; np.add.at(s, K[m], (c * g[:, None])[m]); np.add.at(w, K[m], (c > .02)[m].astype(float)); h = np.clip(h + 1.3 * s / np.maximum(w, 1), a, b)
        det = t > dorso - .1; a = np.where(det, np.minimum(top[k] - .45, h), a if seco else zw[k] - hondo)          # donde las dos caras no caben en la malla manda la vista: antes un hueco tras el muro que tierra atravesándolo
        for _ in range(400):
            e_ = np.maximum((C * h[K]).sum(1) - hi, 0)
            if e_.max() < .01: break
            c = C * (h[K] > a[K] + 1e-3); c0 = c * ~det[K]; c = np.where((c0.max(1) > .08)[:, None], c0, c); s = np.zeros(len(h)); m = e_ > 0; np.minimum.at(s, K[m], (-c * (e_ / np.maximum((c ** 2).sum(1), .02))[:, None])[m]); h = np.maximum(h + s, np.minimum(a, h))
        r = (C * h[K]).sum(1); mal = (r > hi + .4) | (r < lo - .75) & (F > dorso + .4)          # pegado al muro lo tapa su coronación
        if tope is None or seco or not mal.any(): break
        q = np.unique(K[mal]); hondo[~det & (cKDTree(Q[q]).query(Q)[0] < 2.9)] = tope          # el nodo que estorba puede ser el del triángulo vecino
    H = W.H.ravel(); H[nod] = h; W.H = H.reshape(W.H.shape).astype(np.float32); r = (C * h[K]).sum(1); return float(np.mean((r > hi + .1) | (r < lo - .3)))


def malla(H, P):
    """Cota del terreno tal como la dibuja el motor: dos triángulos por celda, no una superficie curva."""
    x, z = P[:, 0] / CELL, P[:, 1] / CELL; n = len(H); i, j = np.floor(x).astype(int).clip(0, n - 2), np.floor(z).astype(int).clip(0, n - 2); u, v = x - i, z - j
    return np.where(u + v < 1, H[j, i] * (1 - u - v) + H[j, i + 1] * u + H[j + 1, i] * v, H[j + 1, i + 1] * (u + v - 1) + H[j, i + 1] * (1 - v) + H[j + 1, i] * (1 - u))


def repasa_muros(W, pico=.35, foso=.9, cerca=None):
    """Defectos de los muros de agua: tierra que atraviesa la cara vista o un foso entre el muro y el paseo. Un punto por tramo, el peor."""
    out = []
    for B in getattr(W, "quays", []):
        n = len(B.q)
        for g in B.seg:
            if g["k"] not in ("muelle", "plazuela", "mirador", "paseo"): continue
            s = np.arange(int(g["a"]) + 1.6, min(g["b"] - 1.6, n - 1), .25)          # en los cabos manda el muro del tramo vecino
            if len(s) < 16: continue
            if cerca is not None: s = s[np.hypot(*(B.q[s.astype(int)] - cerca[0]).T) < cerca[1] + 14.]
            if not len(s): continue
            L = np.array([B.P(x, g["tw_"][int(min(x, n - 1))]) for x in s]); o = np.array([B.dir(x) for x in s]); z = np.array([B.f(B.zw, x) for x in s]); top = z + g["h"]; p = np.zeros(len(s))
            zl = lecho(W, L, o, z) if B.seco else None
            for off in np.arange(.85, 4.2 if B.seco else 3.2, .15):
                h = malla(W.H, L - o * off)
                if not B.seco: p = np.maximum(p, np.where((off > CARA + .08 * np.maximum(top - h, 0) + .03) & (h > z + .03), h - z, 0))
                elif off < TALUD: p = np.maximum(p, h - z - ARENA)
                else: p = np.maximum(p, np.abs(h - zl) - .15)          # sin agua que lo tape, tampoco vale un socavón
            f = top - malla(W.H, L + o * 1.3)
            for t_ in getattr(W, "trasdos", ()): e = L + o * 1.3 - t_[:2]; f[(np.abs(e @ t_[2:4]) < t_[4]) & (np.abs(e @ np.array([-t_[3], t_[2]])) < t_[5])] = 0.          # ahí no hay foso: hay fábrica
            for nm, v, t in (("tierra a través del muro", p, pico), ("foso tras el muro", f, foso)):
                if v.max() > t: i = int(v.argmax()); out.append((nm, *L[i].round(1).tolist(), round(float(v[i]), 2)))
    return out


def _pesos(H, P):
    """Los tres nodos de la malla que dan la cota de cada punto, y cuánto pesa cada uno."""
    x, z = P[:, 0] / CELL, P[:, 1] / CELL; n = len(H); i, j = np.floor(x).astype(int).clip(0, n - 2), np.floor(z).astype(int).clip(0, n - 2); u, v = x - i, z - j; k = u + v < 1; N = np.where(k[:, None], np.c_[j * n + i, j * n + i + 1, (j + 1) * n + i], np.c_[(j + 1) * n + i + 1, (j + 1) * n + i, j * n + i + 1]); return N, np.where(k[:, None], np.c_[1 - u - v, u, v], np.c_[u + v - 1, 1 - u, 1 - v])


def rellena_fosos(W, vueltas=4, falta=.86, asoma=.33):
    """Junta de dos tramos con el muro a distinta distancia, o muro que cruza la malla en diagonal: al hundir el fondo delante baja también la tierra de
    detrás. Las cotas que cierran el foso sin que la tierra asome por la cara vista se calculan todas a la vez, moviendo lo menos posible. Devuelve cuántos huecos cierra."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix, hstack, vstack
    foso = lambda: [q for q in repasa_muros(W) if q[0] == "foso tras el muro"]; antes = queda = foso()
    for v in range(vueltas):
        if not queda: break
        for _, x, z, _ in queda:
            c = np.array([x, z]); F = []          # (puntos, cota mínima, cota máxima)
            for B in W.quays:
                n = len(B.q)
                for g in B.seg:
                    if g["k"] not in ("muelle", "plazuela", "mirador", "paseo"): continue
                    s = np.arange(int(g["a"]) + 1.6, min(g["b"] - 1.6, n - 1), .25); s = s[np.hypot(*(B.q[s.astype(int)] - c).T) < 20. + 6. * v] if len(s) else s
                    if not len(s): continue
                    L = np.array([B.P(q, g["tw_"][int(min(q, n - 1))]) for q in s]); o = np.array([B.dir(q) for q in s]); zw = np.array([B.f(B.zw, q) for q in s]); top = zw + g["h"]; P = L + o * 1.3; h = malla(W.H, P); F.append((P, np.minimum(top - falta, np.maximum(h, top - falta)), np.maximum(h, top - .02))); zl = lecho(W, L, o, zw) if B.seco else None
                    for off in np.arange(.85, 4.2 if B.seco else 3.2, .15):
                        P = L - o * off; h = malla(W.H, P)
                        if B.seco and off >= TALUD: F.append((P, np.minimum(h, zl - .42), np.maximum(h, zl + .42)))
                        else: k = off > CARA + .08 * np.maximum(top - h, 0) + .03 if not B.seco else np.ones(len(s), bool); F.append((P[k], np.full(k.sum(), -1e4), np.maximum(h, zw + asoma + (ARENA if B.seco else 0.))[k]))
            if not F: continue
            P, lo, hi = (np.concatenate([f[i] for f in F]) for i in range(3)); N, w = _pesos(W.H, P); I, J = np.unique(N, return_inverse=True); J = J.reshape(N.shape); H = W.H.ravel()[I].astype(float); m, n = len(P), len(I); fila = np.repeat(np.arange(m), 3); A = coo_matrix((w.ravel(), (fila, J.ravel())), (m, n)).tocsr(); y = A @ H; E = coo_matrix((np.ones(m), (np.arange(m), np.arange(m))), (m, m)).tocsr()
            sube = float(F[0][2].max()); r = linprog(np.r_[np.ones(2 * n), np.where(lo > -9e3, 60., 900.)], vstack([hstack([A, -A, -E]), hstack([-A, A, -E])]).tocsr(), np.r_[hi - y, y - lo], bounds=[(0, max(0., sube - h)) for h in H] + [(0, 1.6)] * n + [(0, None)] * m, method="highs")
            if r.x is None: continue
            W.H.ravel()[I] = (H + r.x[:n] - r.x[n:2 * n]).astype(W.H.dtype)
        ahora = foso()
        if sorted(ahora) == sorted(queda): break
        queda = ahora
    for _, x, z, _ in queda: trasdosa(W, np.array([x, z]))     # la malla no da para más: detrás del muro, otra hilada de piedra enterrada
    n = len(antes) - len(foso() if queda else []); W.log["fosos_rellenos"] = n; return n


def trasdosa(W, c, umbral=.6):
    """Segunda hilada a la espalda del muro, enterrada bajo las losas del borde: llena de fábrica el hueco que la malla del terreno no puede cerrar."""
    for B in W.quays:
        n = len(B.q)
        for g in B.seg:
            if g["k"] not in ("muelle", "plazuela", "mirador", "paseo"): continue
            s = np.arange(int(g["a"]) + 1.6, min(g["b"] - 1.6, n - 1), .25)
            if len(s) < 16: continue
            L = np.array([B.P(x, g["tw_"][int(min(x, n - 1))]) for x in s]); o = np.array([B.dir(x) for x in s]); top = np.array([B.f(B.zw, x) for x in s]) + g["h"]; f = top - malla(W.H, L + o * 1.3)
            if np.hypot(*(L - c).T).min() > .6: continue
            k = np.nonzero((f > umbral) & (np.hypot(*(L - c).T) < 14.))[0]
            for t in np.split(k, np.nonzero(np.diff(k) > 6)[0] + 1):
                if not len(t): continue
                a, b = L[t[0]] + o[t[0]] * 1.6, L[t[-1]] + o[t[-1]] * 1.6; l = float(np.linalg.norm(b - a)); u = (b - a) / l if l > .5 else np.array([-o[t[0]][1], o[t[0]][0]]); nm = MUROS["piedra"][1][0]; bb = box(nm); P = bb[3] - bb[0] - .1; m = max(int(np.ceil(l / P)), 1); y = float(top[t].min()) - .16
                for i in range(m): q = (a + b) / 2 + u * (i - (m - 1) / 2) * min(P, l / max(m - 1, 1) if m > 1 else P); yaw = float(np.degrees(np.arctan2(-u[1], u[0]))); W.add("Muelle", nm, *(q - u * (bb[0] + bb[3]) / 2), yaw, 1., dy=float(y - bb[4] - bil(W.H, (q - u * (bb[0] + bb[3]) / 2)[None])[0]), tag="sobre"); W.trasdos = [*getattr(W, "trasdos", ()), np.array([*q, *u, P / 2 + .4, 1.])]


def en_paseo(W, P):
    """Qué puntos caen en el suelo de un muelle o un paseo, entre el muro y el borde interior."""
    P = np.asarray(P, float).reshape(-1, 2); out = np.zeros(len(P), bool)
    for B in getattr(W, "quays", []):
        n = len(B.q)
        for g in B.seg:
            if g["k"] not in ("muelle", "plazuela", "mirador", "paseo") or not len(P): continue
            s = np.arange(int(g["a"]), min(g["b"], n - 1), .5); L = np.array([B.P(x, g["tw_"][int(x)]) for x in s]); o = np.array([B.dir(x) for x in s]); d, j = cKDTree(L).query(P, distance_upper_bound=20.); m = np.nonzero(np.isfinite(d))[0]
            if len(m): v = P[m] - L[j[m]]; e = (v * o[j[m]]).sum(1); out[m] |= (e > .3) & (e < g["o"] + g["w"] / 2 - g["tw_"][s[j[m]].astype(int)] + .3) & (np.abs(v[:, 1] * o[j[m], 0] - v[:, 0] * o[j[m], 1]) < .6)
    return out


def despeja(W):
    """En lo pavimentado no crece carrizo ni queda una roca en mitad del paso."""
    n = 0
    for l, f in (("Rocas", lambda q: True), ("Arbustos", lambda q: "phragmites" in q[0]), ("Plantas", lambda q: "phragmites" in q[0])):
        I = W.items.get(l)
        if I: m = en_paseo(W, [q[1:3] for q in I]); Q = [q for q, x in zip(I, m) if not (x and f(q))]; n += len(I) - len(Q); W.items[l] = Q
    W.log["despejado_paseo"] = n


def lecho(W, L, o, zw):
    """Cota del cauce seco al pie del muro: la del propio lecho, sin sus baches."""
    return nd.gaussian_filter1d(np.clip(np.median([malla(W.H, L - o * q) for q in (5., 6.5, 8.)], 0), zw - 1., zw - .55), 6)


def cimiento(S, B):
    """El terreno de todos los muros de agua de una orilla. Los tramos seguidos se resuelven a la vez: comparten nodos en la junta y, uno tras otro, el segundo estropearía el remate del primero."""
    n = len(B.q); T = []
    for g in B.seg:
        if g["k"] not in ("muelle", "plazuela", "mirador", "paseo"): continue
        if T and abs(T[-1][-1]["b"] - g["a"]) < 1.: T[-1].append(g)
        else: T.append([g])
    for G in T:
        F = []
        for m, g in enumerate(G):
            s = np.arange(int(g["a"]) - .2 if m == 0 else g["a"], min(g["b"] + .35, n - 1) if g is G[-1] else g["b"] - .05, .5); s = s[s >= 0]
            F += [(B.P(x, g["tw_"][int(min(x, n - 1))]), B.dir(x), (z := B.f(B.zw, x)), z + g["h"]) for x in s]
        if len(F) < 8: continue
        L, o, z, top = (np.array(q, float) for q in zip(*F)); S.W.log.setdefault("muros_agua", []).append(round(pie(S.W, L, o, top, z, lecho=lecho(S.W, L, o, z) if B.seco else None), 3))


def dress(S):
    W = S.W; r = rng(W.cfg, "paseos")
    for B in W.quays:
        cimiento(S, B); me = B.id; nb = {k: 0 for k in ("muro", "baranda", "bajo", "banco", "árbol")}
        def nxt(k):          # cada tramo usa el material siguiente: nunca el del tramo anterior
            v = me[k][nb[k] % len(me[k])]; nb[k] += 1 if r.random() < .8 else 2; return v
        for s in np.arange(0, B.L - 3, 3.): S.path(B.path[int(s)], B.path[int(s) + 3], max(.8, B.w[int(s)] * .62))
        for g in B.seg: STAGE[g["k"]](S, B, g, r, nxt)
        for g, h in zip(B.seg, B.seg[1:]):                     # una farola donde cambia el paseo, no cada tantos metros
            if {g["k"], h["k"]} & {"muelle", "plazuela", "mirador"} and r.random() < .8: s = g["b"] + r.uniform(-1.5, 1.5); sd = r.choice([-1, 1]); S.spot("Muelle", me["farola"], *(B.path[int(np.clip(s, 0, B.L))] + B.dir(s) * sd * (B.w[int(np.clip(s, 0, B.L))] / 2 + .35)), bear(-B.dir(s) * sd), tilt=False)


# ------------------------------------------------ piezas comunes
def hilada(S, B, g, labio, cabos):
    """Losas seguidas a la espalda del muro, a ras de su coronación. El terreno es una malla de 2 m y el muro mide metro y medio: detrás, el suelo sube y baja a ondas y quien pasea vería una zanja. Las losas la tapan y dan al paseo el borde firme de cualquier muelle. cabos: si en cada extremo vuelve un muro tierra adentro."""
    if not CORONA: return
    W = S.W; r = azar(W.cfg, "hilada", B.P((g["a"] + g["b"]) / 2, 0)); lo, hi = g["a"] + (2.16 if cabos[0] else .05), min(g["b"], B.L) - (2.16 if cabos[1] else .05); s = np.arange(lo, hi + .01, .25)
    if len(s) < 9: return
    q = np.array([B.P(x, g["tw_"][int(min(x, len(g["tw_"]) - 1))] + CARA - .09 + FONDA / 2) for x in s]); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; at = lambda x: np.array([np.interp(x, l, q[:, 0]), np.interp(x, l, q[:, 1])]); n = max(int(np.ceil(l[-1] / LARGA - .03)), 1); X = np.minimum(np.arange(n) * LARGA, max(l[-1] - LARGA, 0.)); k = 0
    if r.random() < .5: X = np.sort(l[-1] - LARGA - X)          # el corte de la última losa cae en un cabo o en el otro
    for i, x in enumerate(X):
        a, e = at(x), at(min(x + LARGA, l[-1])); v = e - a; L_ = np.linalg.norm(v)
        if L_ < 1.: continue
        v /= L_; p = (a + e) / 2; m = float(np.interp(x + LARGA / 2, l, s)); o = B.dir(m); y = bear(o); f = np.array([*p, *v, LARGA / 2, FONDA / 2]); d = np.array([-v[1], v[0]]); d = d if d @ o > 0 else -d; f_ = np.array([*(p + d * .5), *v, LARGA / 2 - .1, .4])          # el pie del muro queda debajo: solo estorba lo que pise la losa de verdad
        if len(S.sol.hits(f_, (EDIFICIO, CERCA, TRONCO))) or (bil(W.road_d, quad(f)) - bil(W.road_w, quad(f))).min() < .1: continue
        vuelta = int(r.random() < .5); y = float(np.degrees(np.arctan2(-v[1], v[0]))) + 180. * vuelta; m0, m1 = np.interp([x, min(x + LARGA, l[-1])], l, s); g_ = float(np.clip((B.f(B.zw, m1) - B.f(B.zw, m0)) / L_, -BAJA, BAJA))          # cada losa baja con el río: a nivel, el paseo sería una escalera de peldaños de un palmo
        W.add("Muelle", str(r.choice(CORONA)), *p, y, 1., dy=float((B.f(B.zw, m0) + B.f(B.zw, m1)) / 2 + g["h"] + labio + RESALTE + .006 * (i % 2) - .1 - bil(W.H, p)[0]), roll=float(-np.degrees(np.arctan(g_ * (1 - 2 * vuelta)))), tag="hilada"); S.sol.add(f, LOSA); k += 1
    W.log["losas_muelle"] = W.log.get("losas_muelle", 0) + k


def peldaños(W, tope=.035):
    """Losas seguidas del muelle que no casan en la junta: quien pasea tropieza. (escalón, x, z)"""
    H = [q for q in W.items.get("Muelle", []) if q[8] == "hilada"]
    if len(H) < 2: return []
    P = np.array([q[1:3] for q in H], float); y = bil(W.H, P) + np.array([q[5] for q in H]); u = np.array([rot(q[3])[:, 0] for q in H]); m = np.tan(np.radians([-q[7] for q in H])); out = []
    for i, j in cKDTree(P).query_pairs(LARGA + .25):
        d = P[j] - P[i]
        if abs(d @ u[i]) < LARGA * .8 or abs(d @ np.array([-u[i][1], u[i][0]])) > .6: continue
        c = (P[i] + P[j]) / 2; e = abs(y[i] + m[i] * ((c - P[i]) @ u[i]) - y[j] - m[j] * ((c - P[j]) @ u[j]))
        if e > tope: out.append((round(float(e), 2), *np.round(c, 1).tolist()))
    return out


def sube(W):
    """Lo que cae sobre la hilada se apoya en ella, no en la tierra que tapa; y entre sus losas no crece mata."""
    H = [q for q in W.items.get("Muelle", []) if q[8] == "hilada"]
    if not H: return
    F = np.array([foot(*q[:5]) for q in H]); y = bil(W.H, F[:, :2]) + np.array([q[5] for q in H]) + .1; cae = np.array([np.tan(np.radians(-q[7])) * rot(q[3])[:, 0] for q in H]); t = cKDTree(F[:, :2]); n = 0
    for l, Q in W.items.items():
        if l in ("Marcas", "Cercados", "Contención", "Aceras", "Árboles", "Calle") or not Q: continue
        P = np.array([q[1:3] for q in Q], float); d, j = t.query(P, k=min(3, len(F)), distance_upper_bound=2.3); d, j = d.reshape(len(P), -1), j.reshape(len(P), -1); fuera = set()
        for i in np.nonzero(np.isfinite(d[:, 0]))[0]:
            q = Q[i]
            if q[8] in ("hilada", "sobre", "escalera", "arrimado", "barca", "puente", "ladera") or q[8].endswith(":encima") or (k := kind(q[0])) in (CERCA, LOSA, EDIFICIO, TRONCO): continue
            for a in j[i][np.isfinite(d[i])]:
                e = P[i] - F[a, :2]
                if abs(e @ F[a, 2:4]) > F[a, 4] or abs(e @ np.array([-F[a, 3], F[a, 2]])) > F[a, 5] - .04: continue
                if k in (SUELO, ROCA): fuera.add(i)
                else: Q[i] = (*q[:5], float(y[a] + cae[a] @ e - bil(W.H, P[i])[0] - (.05 if k == POSTE else .01)), 0., 0., (q[8] or "losa") + ":encima")
                n += 1; break
        if fuera: W.items[l] = [q for i, q in enumerate(Q) if i not in fuera]
    W.log["sobre_losa"] = n


def entre(r, a, b):
    """Un punto al azar entre a y b; en un tramo más corto que sus márgenes, el centro."""
    return r.uniform(a, b) if b >= a else r.uniform((a + b) / 2, (a + b) / 2)


def rail(S, B, a, b, t, kind, gaps=(), broken=.0, r=None, base=None):
    """Baranda por la línea t entre a y b, abierta en los accesos y, si es vieja, con tramos perdidos; de lo que queda entre dos huecos no se deja un cabo suelto de tres metros."""
    a, b = a + .5, b - .5; names, l = BARANDAS[kind] if kind in BARANDAS else BAJOS[kind]; cuts = sorted([(x - w / 2, x + w / 2) for x, w in gaps] + ([(x, x + r.uniform(2, 6)) for x in r.uniform(a, b, int(r.poisson((b - a) / 26)))] if broken and r.random() < broken else [])); s = a
    for c0, c1 in [*cuts, (b, b)]:
        if c0 - s > max(l + .3, 6.4): follow(S, B.line(s, c0, t), names, "Muelle", pitch=l, road=.1, base=None if base is None else (lambda x, s=s: base(s + x)), sigue=base is not None)
        s = max(s, c1)


def tree(S, name, p, r, lo=.6, hi=1.05, layer="Árboles", **kw): return S.spot(layer, name, *p, r.uniform(0, 360), float(np.clip(r.normal((lo + hi) / 2, (hi - lo) / 3), lo * .85, hi * 1.1)), road=.6, slope=45, **kw)


def clump(S, B, a, b, t0, t1, names, n, r, lo=.6, hi=1.05, spread=3.2, layer="Árboles"):
    """Grupos desiguales: un pie viejo con varios jóvenes alrededor, y claros entre grupos."""
    k = 0
    while k < n:
        s, t = r.uniform(a, b), r.uniform(t0, t1); c = B.P(s, t); nm = str(r.choice(names)); m = 1 + int(r.geometric(.45))
        for i in range(m): p = c + (r.normal(0, spread, 2) if i else 0); off_path(S, B, p) and tree(S, nm if r.random() < .7 else str(r.choice(names)), p, r, *( (lo + (hi - lo) * .5, hi) if i == 0 else (lo, lo + (hi - lo) * .7)), layer=layer)
        k += m


def off_path(S, B, p, m=.5): i = int(np.argmin(((B.path - p) ** 2).sum(1))); return abs((p - B.path[i]) @ B.out[i]) > B.w[i] / 2 + m


def scatter(S, B, a, b, t0, t1, names, n, r, lo, hi, layer, path=True):
    for _ in range(n):
        p = B.P(r.uniform(a, b), t0 + (t1 - t0) * r.random())
        if not path or off_path(S, B, p, .25): S.spot(layer, str(r.choice(names)), *p, r.uniform(0, 360), r.uniform(lo, hi), road=.5, slope=60)


def wet(S, B, a, b, names, n, r, lo, hi, layer, t0=-1.2, t1=1.6):
    """Plantas y piedras en el mismo borde del agua, en corros."""
    for _ in range(max(1, n // 6)):
        c = r.uniform(a, b)
        for _ in range(int(r.integers(3, 10))):
            s = float(np.clip(c + r.normal(0, 2.2), a, b)); p = B.P(s, r.uniform(t0, t1)); nm = str(r.choice(names)); y = r.uniform(0, 360); sc = r.uniform(lo, hi); f = foot(nm, *p, y, sc)
            if bil(S.edge, p)[0] > 1.5 and not len(S.sol.hits(f)): S.W.add(layer, nm, *p, y, sc, dy=-.06 * sc, tag="orilla")


def seat(S, B, s, t, name, r, look="agua", jit=7):
    d = B.dir(s); y = bear(-d) if look == "agua" else bear(d); return S.spot("Muelle", name, *B.P(s, t), y + r.normal(0, jit), tilt=False)




def bank(S, B, z):
    """Canto interior de un tablero paralelo a una orilla natural: donde el terreno queda un peldaño por debajo, pero nunca a más de medio metro del agua."""
    def f(x):
        t = np.arange(-2.5, 3.6, .25); h = np.array([bil(S.W.H, B.P(x, u))[0] for u in t]) - float(B.f(B.zw, x)); k = np.nonzero(h > z - .3)[0]; m = np.nonzero(h > -.12)[0]; return min(float(t[k[0]]) if len(k) else 1.2, float(t[m[0]]) + .45 if len(m) else 1.2)
    return f


def mojado(W, f, zw):
    """Parte de la huella que está sobre el agua."""
    u = np.linspace(-1, 1, 15); a, b = (x.ravel() for x in np.meshgrid(u * f[4], u * f[5])); return float((bil(W.H, np.c_[f[0] + a * f[2] - b * f[3], f[1] + a * f[3] + b * f[2]]) < zw - .12).mean())


def alongside(S, B, s, face, m=1):
    """Tablero paralelo y pegado: se apoya en la cuerda de la cara del muro (o de la orilla) sin entrar en ella. (centro, sentido, holgura)."""
    l = 5.2 * m; x = np.linspace(max(s - l, 0), min(s + l, B.L), 4 * m + 3); Q = np.array([B.P(a, face(a)) for a in x]); v = Q[-1] - Q[0]; v /= max(np.linalg.norm(v), 1e-6); n = np.array([-v[1], v[0]]); n = -n if n @ B.dir(s) > 0 else n; o = (Q - Q[0]) @ n; c = Q[0] + v * (((Q[-1] - Q[0]) @ v) / 2) + n * (o.max() + .03 + .785)
    return c, v, float(np.ptp(o))


TABLERO = (.42, .7)                                            # altura del tablero sobre el agua: se sube a la barca de un paso
TABLA = 1.                                                     # medido en el motor: en PierWooden_01 se pisa 1 m por encima del origen de la pieza
BAJADA = [n for n in ("ConcreteStairs_02_Narrow", "ConcreteStairs_03_narrow_v1") if has(n)]


def bajada(S, B, c0, v, L, h, alto, d):
    """Escalera pegada al muelle que baja del paseo al tablero. c0, centro del tablero; v, su sentido; L, su medio largo. Devuelve (pieza, punto, giro, huella, distancia de su rellano) o None."""
    for n in BAJADA:
        b = pf(n)["bb"]; an = (b[3] - b[0]) / 2
        for t in (v, -v):
            y = bear(t); p = c0 - t * (L + h - alto + .04) - d * (an - .785) - rot(y) @ np.array([(b[0] + b[3]) / 2, 0.]); f = foot(n, *p, y); g = f.copy(); g[:2] -= d * .32; g[4 if abs(f[2:4] @ d) > .7 else 5] -= .32          # el tiro acaba justo donde empieza el tablero; el resto se pierde bajo el agua
            if (quad(f) < 4).any() or (quad(f) > S.W.cfg.size - 4).any() or len(S.sol.hits(g)) or bil(S.edge, quad(f)).min() < .6: continue
            q = p + t * (b[2] * .5); m = float(np.argmin(((B.q - q) ** 2).sum(1)))
            if abs((q - B.q[int(m)]) @ d) < 9: return n, p, y, f, m
    return None


def jetty(S, B, s, t, z, r, old=False, only=None, sep=62, face=None):
    """Atracadero. Lo corriente es un tablero paralelo y pegado al muelle o a la orilla; solo algunos se adentran en el agua: recto, sesgado, en L, espigón o caseta."""
    if S.W.geo.get("seco"): return False                       # en una rambla no atraca nadie
    W = S.W; c = B.P(s, 0.); D = getattr(W, "landings", None) or []; W.landings = D; half = float(B.L_.w[np.argmin(((B.L_.p - c) ** 2).sum(1))]); same = [q for q, k, i in D if np.linalg.norm(q - c) < sep]
    if same: return False
    if getattr(B.L_, "y", None) is not None and np.ptp(np.ravel(B.L_.y)[np.linalg.norm(B.L_.p - c, axis=1) < half + 9.] if (np.linalg.norm(B.L_.p - c, axis=1) < half + 9.).any() else [0.]) > .3: return False          # en un arroyo que baja deprisa no se atraca
    used = [k for q, k, i in D if np.linalg.norm(q - c) < 420]; low = t < 1.; d = B.dir(s); y0 = bear(d); zw = float(B.f(B.zw, s)); alto = float(np.clip(.4 * z, *TABLERO)); baja = face is not None and z > alto + .3; sube = None          # desde un muelle alto se baja al tablero por una escalera
    if baja: only = "arrimado"
    w = {"recto": 1.2, "sesgado": .6, "ele": .9 * (half > 8), "arrimado": 4.2 if face else 2.2, "sillería": 1.1 * (not low) + .4, "caseta": 1.3 * low * (B.room[int(np.clip(s, 0, B.L))] > 13)}
    if old: w = {"recto": 1., "sesgado": 1., "arrimado": 1.6}
    w = {k: v * (.62 if k == "arrimado" else .22) ** used.count(k) for k, v in w.items()}
    w = {k: v for k, v in w.items() if v > 0} if only is None else {only: 1.}
    for k in r.choice(list(w), min(4, len(w)), False, np.array(list(w.values())) / sum(w.values())):
        n, y, back, extra = "PierWooden_01_10m", y0, 0., []
        if k == "caseta":                                      # medio cuerpo en tierra y la boca al agua (+z), como en las referencias
            n = str(r.choice(H_("BoatShed_01 BoatShed_01_weathered"))); y = y0 + 180 + r.normal(0, 4); p = B.P(s, 1.7); top = max(z, .75)
        elif k == "sillería": n = str(r.choice(H_("Pier_01 Pier_03"))); p = B.P(s, t - 1.7 if not low else -1.4); top = (z if not low else .8) - 6. + r.uniform(-.25, 0)
        elif k == "arrimado":
            fc = face or bank(S, B, z); m_ = 2 if r.random() < .3 else 1; best = None
            for u in (0, 3, -3, 6, -6, 9, -9):                 # el sitio más recto de los alrededores
                if not 6 < s + u < B.L - 6: continue
                for m in {m_, 1}:
                    C = alongside(S, B, s + u, fc, m)
                    if m == 2:                                 # los dos tableros caben o se hace de uno: la escalera arranca en el extremo
                        ds = B.dir(s + u); fs = [foot(n, *(C[0] + C[1] * x), bear(C[1])) for x in (10.512 - .168, -.168)]
                        for f2 in fs: f2[:2] -= ds * .29; f2[4 if abs(f2[2:4] @ ds) > .7 else 5] -= .29
                        if any(len(S.sol.hits(f2, None)) for f2 in fs): continue
                    q_ = C[2] + abs(u) * .012 - .12 * (m == m_)
                    if C[2] < (.3 if face else .75) and (best is None or q_ < best[0]): best = (q_, C, m, s + u)
            if best is None: continue
            (c0, v, _), m_, s = best[1:]; v = v * r.choice([-1, 1]); y = bear(v); p = c0 + v * (5.256 * m_ - .168); top = alto if baja else z - (.18 if face else 0.); d = B.dir(s)
            if m_ == 2: extra = [p - v * 10.512]
        else:
            y = y0 + (r.uniform(12, 32) * r.choice([-1, 1]) if k == "sesgado" else r.normal(0, 3)); back = float(np.clip(10.2 - half * r.uniform(.62, .95), .2, 5.2)) if low else 0.; e_ = np.tan(np.radians(abs((y - y0 + 180) % 360 - 180))) * .78; p = B.P(s, face(s) - .16 + e_ if face else t + back); top = z
        if n.startswith("PierWooden"): top -= TABLA
        f = foot(n, *p, y); q = quad(f); f_ = f.copy()
        if k == "arrimado": f_[:2] -= d * .29; i_ = 4 if abs(f[2:4] @ d) > .7 else 5; f_[i_] -= .29          # el tablero roza la cara ataludada
        elif face and k in ("recto", "sesgado", "ele"): f_[:2] -= d * .5; i_ = 4 if abs(f[2:4] @ d) > .7 else 5; f_[i_] -= .5
        if n.startswith("PierWooden") and mojado(W, f, zw - .1) < (.55 if k == "arrimado" else .32): continue          # un embarcadero está sobre el agua
        if baja and (sube := bajada(S, B, c0, v, 5.256 * m_, z + .08, alto, d)) is None: continue
        if (q < 4).any() or (q > W.cfg.size - 4).any() or len(S.sol.hits(f_, (CERCA,))) or len(S.sol.hits(f, (EDIFICIO, OBJETO, POSTE, TRONCO, ROCA))) or bil(S.edge, q).min() < 2: continue
        W.add("Muelle", n, *p, y, 1., dy=float(zw + top - bil(W.H, p)[0]), roll=float(np.clip(r.normal(0, 2.6), -3, 3)) if old else 0., pitch=min(r.uniform(1, 3.5), float(np.degrees(np.arcsin(np.clip((z - .12) / 10.4, 0., .1))))) if old else 0., tag="arrimado" if k == "arrimado" or face and k in ("recto", "sesgado", "ele") else f"e{len(D)}"); S.sol.add(f, OBJETO if k != "caseta" else 1)
        if sube: n_, p_, y_, g_, s_ = sube; W.add("Muelle", n_, *p_, y_, 1., dy=float(zw + z + .08 - bil(W.H, p_)[0]), tag="escalera"); S.sol.add(g_, OBJETO); s = s_
        for q in extra:
            f2 = foot(n, *q, y); W.add("Muelle", n, *q, y, 1., dy=float(zw + top - .01 - bil(W.H, q)[0]), tag="arrimado"); S.sol.add(f2, OBJETO)
        if k == "ele":
            R = rot(y); g = r.choice([-1, 1]); q = p + R @ np.array([g * .9, -9.4]); y2 = y - g * 90; f2 = foot(n, *q, y2)
            if not len(S.sol.hits(f2, None)): W.add("Muelle", n, *q, y2, 1., dy=float(zw + top - .02 - bil(W.H, q)[0]), tag="e"); S.sol.add(f2, OBJETO)
        if k == "sillería" and half > 9 and r.random() < .5:     # espigón de dos bloques
            q = p - d * 5.98; f2 = foot(n, *q, y)
            if not len(S.sol.hits(f2, None)): W.add("Muelle", n, *q, y, 1., dy=float(zw + top - .01 - bil(W.H, q)[0]), tag="e"); S.sol.add(f2, OBJETO)
        if r.random() < .45 and has("PedalBoat_01_blue"):        # una barca amarrada al costado
            m = str(r.choice(H_("PedalBoat_01_blue PedalBoat_01_red BoatWreck_01"))); v = rot(y); q = p + v @ np.array([(r.choice([-1, 1]) if k != "arrimado" else -np.sign(v[:, 0] @ d)) * (2.3 if k != "caseta" and k != "sillería" else 4.6), -6.5 if k in ("recto", "sesgado", "ele", "arrimado") else 0.]); yb = y + r.normal(0, 10); f2 = foot(m, *q, yb); zq = bil(W.H, quad(f2)).max()
            if zq < zw - .25 and not len(S.sol.hits(f2, None)): W.add("Muelle", m, *q, yb, 1., dy=float(zw - .22 - bil(W.H, q)[0]), roll=r.normal(0, 2), tag="barca"); S.sol.add(f2, OBJETO)
        if r.random() < .4 and has("LifeBuoy_01_stand"): S.spot("Muelle", "LifeBuoy_01_stand", *B.P(s + r.choice([-1, 1]) * 2.6, max(t, 0) + 2.3), y0, tilt=False)
        D.append((c, str(k), B.nuc)); return max(float(s), .01)          # dónde ha quedado: ahí se abre la baranda
    return False


def steps_down(S, B, s, tw, h, r):
    """Escalera adosada al paramento, que baja al agua."""
    W = S.W; n = str(r.choice(H_("Pier_Stairs02 Pier_Stairs01") if h < 1.75 else H_("ConcreteStairs_02_Narrow ConcreteStairs_03_narrow_v1"))); d = B.dir(s); b = pf(n)["bb"]; cara = tw - CARA          # borde de la coronación: el muro es ataludado y la escalera se apoya en su cara
    if n.startswith("Pier"): y = bear(-d); p = B.P(s, cara + .03 + b[2]); f = foot(n, *p, y); f[:2] -= d * .28; f[5] -= .28          # el peldaño alto (−z) toca el muelle y baja hacia el río
    else:                                                      # tiro largo: paralelo al muelle, con el rellano arrimado
        g = r.choice([-1, 1]); t = np.array([-d[1], d[0]]) * g; y = bear(t); w = b[3] if np.array([np.cos(np.radians(y)), -np.sin(np.radians(y))]) @ d > 0 else -b[0]; p = B.P(s, cara + .03 - w) + t * .5; f = foot(n, *p, y); f[:2] -= d * .28; f[4] -= .28
    if len(S.sol.hits(f)): return False
    W.add("Muelle", n, *p, y, 1., dy=float(B.f(B.zw, s) + h - .02 - bil(W.H, p)[0]), tag="escalera"); S.sol.add(f, OBJETO); return True


def yards(S, B, g, r, names, n):
    """Escenas a este lado de la senda, orientadas al agua o al paseo."""
    for nm in names[:n]:
        for _ in range(5):
            s = r.uniform(g["a"] + 1.5, g["b"] - 1.5); i = int(np.clip(s, 0, B.L)); o = B.o[i] + (B.w[i] / 2 + r.uniform(1.2, 3.4)) * r.choice([1, 1, -1])
            if o > 1.8 and S.comp(nm, B.P(s, o), bear(-B.dir(s)) + r.choice([0, 0, 180, 90]) + r.normal(0, 8), free=True, layer="Muelle"): break


# ------------------------------------------------ los tramos
def quay(S, B, g, r, nxt):
    a, b = g["a"], g["b"]; zt = lambda s: float(B.f(B.zw, s) + g["h"] + g.get("lip", .1)); mat = nxt("muro"); up = lambda p: -B.out[np.argmin(((B.q - p) ** 2).sum(1))]; line = np.array([B.P(s, g["tw_"][int(min(s, len(g["tw_"]) - 1))]) for s in np.arange(a + .3, b - .2, .5)])
    if len(line) > 9: masonry(S, B, line, lambda x: zt(a + x), mat, up)
    I = next(i for i, q in enumerate(B.seg) if q is g); hard = ("muelle", "plazuela", "mirador", "paseo"); cabos = [False, False]
    for e, sg, j in ((a, 1, I - 1), (b, -1, I + 1)):            # el muro vuelve tierra adentro donde acaba la obra
        if 0 <= j < len(B.seg) and B.seg[j]["k"] in hard or r.random() < .2: continue
        cabos[sg < 0] = True
        u = B.dir(e + sg * 1.35); p = B.P(e + sg * 1.35, g["tw"] + 1.5); masonry(S, B, np.array([p, p + u * 4.3]), lambda x, e=e: zt(e), mat)
    gaps = []; L = b - a
    if r.random() < min(.75, L / 34) and not B.seco: s = entre(r, a + 3, b - 3); steps_down(S, B, s, g["tw"], g["h"], r) and gaps.append((s, 4.4 if g["h"] < 1.75 else 2.4))
    if L > 20 and r.random() < .5:
        s = entre(r, a + 4, b - 4)
        if all(abs(s - x) > 9 for x, _ in gaps) and (x := jetty(S, B, s, g["tw"] - 1.5, g["h"] - .1, r, face=lambda x: float(g["tw_"][int(np.clip(x, 0, len(g["tw_"]) - 1))]) - CARA)): gaps.append((x, 2.6))
    if r.random() < .82: rail(S, B, a + .4, b - .4, lambda s: g["tw_"][np.clip(s.astype(int), 0, len(g["tw_"]) - 1)] - .55, nxt("baranda"), gaps, .5, r, base=zt)
    hilada(S, B, g, g.get("lip", .1), cabos); return gaps


def s_muelle(S, B, g, r, nxt):
    gaps = quay(S, B, g, r, nxt); a, b = g["a"], g["b"]; sp = nxt("árbol"); m = lambda s, sd, e=0: B.o[int(s)] + sd * (B.w[int(s)] / 2 + .55 + e); plan = str(r.choice(["arbolado", "desnudo", "bancos", "faena"], p=[.36, .2, .26, .18])); s = a + r.uniform(1.5, 6)
    if plan == "arbolado":                                     # plantación vieja: faltan pies, otros se repusieron más tarde
        while s < b - 1: r.random() < .78 and tree(S, sp if r.random() < .85 else str(r.choice(JOVEN)), B.P(s, m(s, 1, r.uniform(.2, 1.3))), r, .42 if "tilia" in sp or "populus" in sp else .55, .72 if "tilia" in sp or "populus" in sp else 1.05); s += float(np.clip(r.lognormal(2.05, .38), 4.2, 19))
    if plan in ("bancos", "arbolado"):
        for _ in range(int(r.integers(1, 3 + (plan == "bancos")))): x = entre(r, a + 1.5, b - 1.5); bn = nxt("banco"); seat(S, B, x, m(x, 1, .35), bn, r) is not None and r.random() < .5 and S.spot("Muelle", str(r.choice(H_("BinStreet_01 FlowerpotStreet_01_octa_begonia_red FlowerpotStreet_01_octa_Tagetes_orange FlowerpotStreet_01_octa_begonia_white"))), *B.P(x + r.choice([-1.8, 1.8]), m(x, 1, .4)), r.uniform(0, 360), tilt=False)
    if plan == "faena": yards(S, B, g, r, [str(x) for x in r.permutation(["red y nasas", "secadero", "cajas", "bidones", "palés", "barca en dique"])], int(r.integers(2, 4)))
    if r.random() < .3: x = entre(r, a + 2, b - 4); [S.spot("Arbustos", "b_juniperus_communis_2w", *B.P(x + i * 1.25, m(x, 1, 1.7) + r.normal(0, .1)), r.uniform(0, 360), r.uniform(.4, .62), road=.5) for i in range(int(r.integers(3, 8))) if x + i * 1.25 < b]


def s_plazuela(S, B, g, r, nxt):
    quay(S, B, g, r, nxt); a, b = g["a"], g["b"]; c = (a + b) / 2; dp = min(13.5, B.room[int(c)] - 1.2); d = B.dir(c); y = bear(-d); o = B.P(c + r.uniform(-1.5, 1.5), g["tw"] + (dp - g["tw"]) * r.uniform(.5, .66)); th = str(r.choice(["árbol grande", "fuente", "estatua", "terraza", "mercado"], p=[.32, .18, .16, .2, .14]))
    if th == "fuente" and has("Fountain_01") and dp > 11: f = foot("Fountain_01", *o, y); (not len(S.sol.hits(f))) and (S.sol.add(f, 1), S.W.add("Muelle", "Fountain_01", *o, y, .8 if dp < 13 else 1.))
    elif th == "estatua": S.spot("Muelle", str(r.choice(H_("StatueCharacter_01 StatueSoldier_02 Monument_USSR_01"))), *o, y, tilt=False)
    elif th == "terraza": S.comp("terraza", o, y, free=True, layer="Muelle"); S.comp("terraza", o + rot(y)[:, 0] * 4.6, y + 30, free=True, layer="Muelle")
    elif th == "mercado": [S.comp(str(n), o + rot(y)[:, 0] * x, y + r.normal(0, 8), free=True, layer="Muelle") for n, x in zip(r.permutation(["quiosco de prensa", "setas y cestas", "leche y pan", "cajas", "mesa vieja"]), (-4.5, 0, 4.2))]
    else: tree(S, nxt("árbol"), o, r, .85, 1.1); [S.spot("Muelle", nxt("banco"), *(o + rot(q)[:, 1] * r.uniform(1.9, 2.6)), q, tilt=False) for q in y + np.array([0, 120, 240]) + r.uniform(-25, 25)]
    K = g.get("borde")
    if K is not None:
        for i in sorted(r.choice(len(K) - 2, min(len(K) - 2, int(r.integers(3, 7))), False) + 1):
            p = K[i] + B.out[int(a + i)] * r.uniform(.2, .8); v = o - p; q = bear(v); u = r.random(); S.spot("Muelle", nxt("banco"), *p, q, tilt=False) if u < .4 else tree(S, str(r.choice(PASEO)), p + B.out[int(a + i)] * .8, r, .5, .9) if u < .72 else S.spot("Muelle", str(r.choice(H_("FlowerpotStreet_01_octa_begonia_red FlowerpotStreet_01_octa_Tagetes_orange BinStreet_01"))), *p, q, tilt=False)
    [S.spot("Muelle", B.id["farola"], *B.P(x, g["tw"] + r.uniform(2.6, 3.2)), bear(d), tilt=False) for x in r.permutation([a + 1.6, b - 1.6])[: int(r.integers(1, 3))]]


def s_mirador(S, B, g, r, nxt):
    quay(S, B, g, r, nxt); c = (g["a"] + g["b"]) / 2; t = g["tw_"][int(c)] + 2.7; k = r.random()
    if k < .5: seat(S, B, c, t + .5, nxt("banco"), r, jit=4)
    else: [seat(S, B, c + x, t + .4, nxt("banco"), r, jit=16) for x in (-2., 2.)]
    if r.random() < .5: S.spot("Muelle", "SignHeritage_01_HeritageSite", *B.P(c + 3.2, t + .6), bear(B.dir(c)), tilt=False)
    if r.random() < .55: tree(S, nxt("árbol"), B.P(c + r.uniform(-3, 3), B.o[int(c)] + B.w[int(c)] / 2 + 1.6), r, .6, .95)


def s_murete(S, B, g, r, nxt):
    a, b = g["a"], g["b"]; k = nxt("bajo"); t = lambda s: B.o[np.clip(s.astype(int), 0, len(B.o) - 1)] - B.w[np.clip(s.astype(int), 0, len(B.o) - 1)] / 2 - .75; x = entre(r, a + 3, b - 3); rail(S, B, a + .6, b - .6, t, k, [(x, 2.6)], .8, r); L = b - a
    clump(S, B, a, b, .8, max(1.4, g["o"] - g["w"] / 2 - 1.6), RIBERA, int(r.poisson(L / 15)), r, .35, .8, 1.8); wet(S, B, a, b, MATA + JUNCO, int(L * .5), r, .5, 1., "Arbustos", -.6, 1.6); scatter(S, B, a, b, .6, 5, YERBA, int(L * .9), r, .6, 1.1, "Plantas")
    if r.random() < .7: s = entre(r, a + 2, b - 2); seat(S, B, s, B.o[int(s)] + B.w[int(s)] / 2 + .6, nxt("banco"), r)
    clump(S, B, a, b, g["o"] + g["w"] / 2 + 1.2, g["o"] + g["w"] / 2 + 4.5, [nxt("árbol")] + JOVEN[:1], int(r.poisson(L / 14)), r, .45, 1.)


def s_escollera(S, B, g, r, nxt):
    a, b = g["a"], g["b"]; L = b - a
    for _ in range(int(L * 2.6)): p = B.P(r.uniform(a, b), r.uniform(-1.6, 3.)); nm = str(r.choice(BLOQUE)); sc = float(np.clip(r.lognormal(-.35, .38), .3, 1.25)); y = r.uniform(0, 360); f = foot(nm, *p, y, sc); (not len(S.sol.hits(f, (1, 2, 3, 4, 5, 7))) and bil(S.edge, p)[0] > 1.5 and off_path(S, B, p, 1.)) and S.W.add("Rocas", nm, *p, y, sc, dy=-.12 * sc, pitch=r.normal(0, 9), roll=r.normal(0, 9), tag="orilla")
    if r.random() < .45: rail(S, B, a + .5, b - .5, lambda s: B.o[np.clip(s.astype(int), 0, len(B.o) - 1)] - B.w[np.clip(s.astype(int), 0, len(B.o) - 1)] / 2 - .5, nxt("baranda"), (), .8, r)
    clump(S, B, a, b, 3.2, 5., RIBERA + JOVEN, int(r.poisson(L / 17)), r, .35, .75, 2.); scatter(S, B, a, b, 1.5, 5, MATA, int(L * .16), r, .4, .9, "Arbustos")


def s_varadero(S, B, g, r, nxt):
    a, b = g["a"], g["b"]; c = (a + b) / 2; d = B.dir(c)
    if g["firme"] == "hormigón": S.W.paved.append((np.array([B.P(c - 2.2, -2), B.P(c + 2.2, -2), B.P(c + 2.4, 9), B.P(c - 2.4, 9)]), "Concrete_01"))
    boats = [str(x) for x in r.permutation(["barca varada", "barca vieja", "barca en dique"])]; [S.comp(n, B.P(c + x + r.normal(0, .6), t), bear(d) + r.normal(0, 22) + 180 * int(r.random() < .5), free=True, layer="Muelle", road=.3) for n, x, t in zip(boats, (-(b - a) * .28, (b - a) * .27, 0), (r.uniform(3, 5), r.uniform(4, 6.5), r.uniform(3.5, 5)))][: int(r.integers(2, 4))]
    yards(S, B, g, r, [str(x) for x in r.permutation(["red y nasas", "secadero", "remolque", "fuego", "cajas", "tocón y madera"])], int(r.integers(1, 4))); r.random() < .5 and jetty(S, B, r.choice([a + 2., b - 2.]), .4, .55, r, r.random() < .4)
    wet(S, B, a, b, BLOQUE[:3] + BLOQUE[5:], int((b - a) * .5), r, .15, .45, "Rocas", -1.5, 2.5); wet(S, B, a, a + 3, JUNCO, 6, r, .6, 1., "Arbustos")


def s_lavadero(S, B, g, r, nxt):
    c = (g["a"] + g["b"]) / 2; y = bear(-B.dir(c)); x = -2.4
    for n in H_("Trough_01 TroughConcrete_01 Trough_02")[:2]: S.spot("Muelle", n, *B.P(c + x, 1.9), y, tilt=False); x += 4.2
    [S.comp(n, B.P(c + u, t), y + r.normal(0, 14), free=True, layer="Muelle") for n, u, t in (("tender la ropa", r.uniform(-3, 3), 5.4), ("cubos", -3.4, 3.4), ("banco sencillo", 3.3, 3.6))]; clump(S, B, g["a"], g["b"], g["o"] + 2, g["o"] + 4, RIBERA, 2, r, .5, .9)


def s_pradera(S, B, g, r, nxt):
    a, b = g["a"], g["b"]; L = b - a; clump(S, B, a, b, 1.5, max(g["o"] - 2.5, 3), RIBERA + [nxt("árbol")], int(r.poisson(L / 9)), r, .5, 1.1, 2.6); clump(S, B, a, b, g["o"] + 2, g["o"] + 6, [nxt("árbol")] + JOVEN, int(r.poisson(L / 11)), r, .45, 1.05, 2.8)
    scatter(S, B, a, b, .4, g["o"] + 3, YERBA, int(L * 1.5), r, .6, 1.1, "Plantas"); wet(S, B, a, b, JUNCO, int(L * r.uniform(.1, .7)), r, .55, 1.05, "Arbustos"); wet(S, B, a, b, BLOQUE[:3], int(L * .3), r, .2, .7, "Rocas"); yards(S, B, g, r, [str(x) for x in r.permutation(["mesa de merienda", "descanso", "fuego", "bancos simples", "columpio", "barca vieja", "tumbonas"])], int(r.integers(1, 3)))
    r.random() < .22 and jetty(S, B, entre(r, a + 3, b - 3), .5, .6, r, r.random() < .5)


def s_natural(S, B, g, r, nxt):
    a, b = g["a"], g["b"]; L = b - a; clump(S, B, a, b, .8, max(g["o"] - 1.8, 3), RIBERA, int(r.poisson(L / 5)), r, .45, 1.12, 2.8); clump(S, B, a, b, g["o"] + 1.6, g["o"] + 6, RIBERA + JOVEN, int(r.poisson(L / 8)), r, .4, 1.05, 3.); scatter(S, B, a, b, .5, g["o"] + 4, MATA, int(L * .55), r, .5, 1.1, "Arbustos"); scatter(S, B, a, b, .4, g["o"] + 4, YERBA, int(L * 1.4), r, .6, 1.15, "Plantas")
    wet(S, B, a, b, JUNCO, int(L * r.uniform(.6, 1.8)), r, .6, 1.15, "Arbustos", -1.6, 1.4); wet(S, B, a, b, BLOQUE, int(L * r.uniform(.2, 1.)), r, .2, .9, "Rocas", -2, 2.4); r.random() < .16 and jetty(S, B, entre(r, a + 3, b - 3), .4, .5, r, True)
    for n in H_("t_salix_fragilis_fallen_01 t_betula_pendula_trunk_01 t_picea_abies_fallen_trunk_01")[:1]: r.random() < .5 and S.spot("Restos", n, *B.P(r.uniform(a, b), r.uniform(.5, 3)), r.uniform(0, 360), road=1.)


def terrace(S, o, y, r, n):
    """Terraza de bar: mesas de un mismo juego, cada una con sus sillas arrimadas a su aire."""
    R = rot(y); c = str(r.choice(["red", "blue", "green", "white"])); T = next((t for t in (f"TableRecreation_01_{c}", "TableRecreation_01_red", "TableGarden_01") if has(t)), None); C = next((t for t in (f"ChairRecreation_01_{c}", "ChairRecreation_01_red", "ChairGarden_01") if has(t)), None)
    if not T or not C: return 0
    k = 0
    for i in range(n):
        p = o + R @ np.array([(i - (n - 1) / 2) * 3.1 + r.normal(0, .15), (.7 if i % 2 else -.5) + r.normal(0, .12)]); q = y + r.normal(0, 9)
        if S.spot("Muelle", T, *p, q, tilt=False, road=.3) is None: continue
        k += 1
        for a in (0, 90, 180, 270):
            if r.random() < .82: S.spot("Muelle", C, *(p + rot(q + a)[:, 1] * r.uniform(1.0, 1.25)), q + a + 180 + r.normal(0, 14), tilt=False, road=.3)
    return k


def s_paseo(S, B, g, r, nxt):
    """El paseo grande del pueblo. Aquí el orden es a propósito: una obra pública de una vez, con su eje, su plaza y sus remates;
    el tiempo se nota en los árboles repuestos y en lo que cada negocio y cada barca han ido dejando."""
    W = S.W; a, b, h, tw, dep, plan = (g[k] for k in ("a", "b", "h", "tw", "dep", "plan")); N = W.nuclei[B.nuc]; me = N.get("id") or {}; zt = lambda s: float(B.f(B.zw, s) + h + .12); mat = {"malecón": "hormigón"}.get(plan) or ("piedra" if B.id["muro"][0] == "hormigón" else B.id["muro"][0]); up = lambda p: -B.out[np.argmin(((B.q - p) ** 2).sum(1))]; masonry(S, B, B.line(a + .3, b - .2, tw), lambda x: zt(a + x), mat, up)
    I = next(i for i, q in enumerate(B.seg) if q is g)
    for e, sg in ((a, 1), (b, -1)): u = B.dir(e + sg * 1.35); p = B.P(e + sg * 1.35, tw + 1.5); masonry(S, B, np.array([p, p + u * min(dep - 2, 8.2)]), lambda x, e=e: zt(e), mat)
    # el eje: donde baja al río la calle más céntrica
    hub = N.get("hub", N["p"]); J = []
    for L in W.roads:
        if L.kind in ("asfalto", "tierra", "calle"):
            for e in (0, -1):
                s = int(np.argmin(((B.q - L.p[e]) ** 2).sum(1))); d = (L.p[e] - B.q[s]) @ B.out[s]
                if a + 14 < s < b - 14 and dep < d < dep + 9: J.append((float(np.linalg.norm(L.p[e] - hub)), s))
    c = float(min(J)[1]) if J else (a + b) / 2 + r.uniform(-.12, .12) * (b - a); half = min(8.5, (b - a) / 7); gaps = []; n_ = max(1, int(round((b - a) / 58))); cand = [c] + [c + k * r.uniform(44, 60) for k in (-1, 1, -2, 2, -3, 3)]; cand = [s for s in cand if a + 7 < s < b - 7][: n_ + 1]
    for j, s in enumerate(cand):
        if steps_down(S, B, s, tw, h, r): gaps.append((s, 4.4 if h < 1.75 else 2.4))
    half_ = float(B.L_.w[np.argmin(((B.L_.p - B.P(c, 0)) ** 2).sum(1))]); J2 = [(x + y) / 2 for x, y in zip(sorted([a, *cand, b]), sorted([a, *cand, b])[1:]) if y - x > 26]          # embarcaderos entre escaleras
    for i_, s in enumerate(J2[: 1 + int((b - a) > 110) + int((b - a) > 190)]):          # pegados al muelle; de vez en cuando uno se adentra, si el río da para ello
        if x := jetty(S, B, s, tw - 1.5, h - .1, r, only="arrimado" if i_ == 0 or half_ < 7.6 or r.random() < .7 else str(r.choice(["recto", "ele"])), sep=38, face=lambda x: tw - CARA): gaps.append((x, 2.6))
    alta = [k for k in BARANDAS if k.startswith("tubo") and k != "tubo viejo"]; bar = me.get("baranda") or B.id["baranda"][0]; bar = bar if bar in alta else alta[B.nuc % len(alta)]; plan != "malecón" and rail(S, B, a + .4, b - .4, lambda s: np.full(len(s), tw - .55), bar, gaps, 0., r, base=zt); hilada(S, B, g, .12, (True, True))
    # la plaza del paseo
    y = bear(-B.dir(c)); o = B.P(c, tw + (dep - tw) * .6); th = (me.get("plaza") or ["fuente"])[0]; big = dep > 9.5
    if th == "fuente" and big: f = foot("Fountain_01", *o, y); (not len(S.sol.hits(f))) and (S.sol.add(f, 1), W.add("Muelle", "Fountain_01", *o, y, .72))
    elif th in ("estatua", "monolito", "fuente"): S.spot("Muelle", str(r.choice(H_("StatueCharacter_01 StatueSoldier_02"))), *o, y, tilt=False)
    elif th == "mercado": [S.comp(str(n), o + rot(y)[:, 0] * x, y, free=True, layer="Muelle") for n, x in zip(r.permutation(["quiosco de prensa", "setas y cestas", "leche y pan"]), (-4.4, 0, 4.4))]
    elif th == "terraza": terrace(S, o, y, r, 3 if dep < 9.5 else 5)
    else: tree(S, "t_tilia_cordata_3s", o, r, .95, 1.1)
    if th not in ("terraza", "mercado"): [S.spot("Muelle", B.id["banco"][0], *(o + rot(q)[:, 1] * (3.1 if big else 2.4)), q + 180 * 0, tilt=False) for q in (y + 90, y - 90)]
    pots = H_("FlowerpotStreet_01_octa_begonia_red FlowerpotStreet_01_octa_Tagetes_orange FlowerpotStreet_01_octa_begonia_white"); pot = str(r.choice(pots)); [S.spot("Muelle", pot, *B.P(c + x, t), y, tilt=False) for x in (-half + .8, half - .8) for t in (tw + 3.15, dep - .9)]
    # arbolado, bancos y luz a compás, abiertos en el eje, las escaleras y los embarcaderos
    sp = (me.get("árbol") or B.id["árbol"])[0]; sc = (.46, .66) if "tilia" in sp or "populus" in sp else (.6, .9); step = float(r.uniform(7.6, 10.)); rows = {"alameda": (tw + 2.98, dep - .85), "arboleda": (dep - 1.1,), "jardín": (dep - 1.3,), "malecón": (dep - .95,)}[plan]; bn = B.id["banco"][0]; lamp = me.get("farola") or B.id["farola"]; k = 0; clear = lambda s, m: abs(s - c) > half and all(abs(s - x) > w / 2 + m for x, w in gaps); back = B.o[int((a + b) / 2)] + g["w"] / 2; front = B.o[int((a + b) / 2)] - g["w"] / 2
    for s in np.arange(a + 3.2, b - 2.4, step):
        old = r.random()
        for t in rows:
            if plan == "malecón" and k % 2: continue           # en el muelle de trabajo, un árbol sí y otro no: se carga y descarga
            if abs(s - c) > half and (t > dep / 2 or clear(s, 1.4)) and old > .04: tree(S, sp, B.P(s + r.normal(0, .12), t + r.normal(0, .06)), r, *(sc if old > .13 else (sc[0] * .55, sc[0] * .8)))
        m = s + step / 2
        if m < b - 2 and abs(m - c) > half:
            tb = back + .5 if plan != "malecón" else dep - .8
            if k % 2 == 0:
                # La tangente cambia entre el centro de la plaza y cada tramo del paseo.
                # Conservar la petición original hasta comprobar el giro con todos los vecinos.
                t = min(tb, dep - .7)
                inicio = len(W.items.get("Muelle", ()))
                seat(S, B, m, t, bn, r, jit=1.5)
                if r.random() < .5:
                    S.spot("Muelle", "BinStreet_01", *B.P(m + 1.7, t), y, tilt=False)
                piezas = W.items.get("Muelle", ())[inicio:]
                if piezas:
                    W.__dict__.setdefault("escenas_urbanas", []).append(
                        ("Muelle", "paseo", bear(-B.dir(m)), tuple(q[1:3] for q in piezas)))
                    for q in piezas:
                        s_local = m + 1.7 if q[0] == "BinStreet_01" else m
                        W.__dict__.setdefault("ejes_paseo", {})[q[1:3]] = bear(-B.dir(s_local))
            elif k % 4 == 1: S.spot("Muelle", lamp, *B.P(m, min(back + .45, dep - .5) if plan != "alameda" else tw + 2.98), bear(-B.dir(m)) if plan != "alameda" else bear(B.dir(m)), tilt=False)
            elif plan in ("jardín", "malecón"): S.spot("Muelle", pot, *B.P(m, min(tb, dep - .7)), y, tilt=False)
        k += 1
    if plan == "jardín":                                       # parterres: seto bajo hacia la calle y flores entre los árboles
        for s in np.arange(a + 2, b - 2, 1.15): abs(s - c) > half + .6 and S.spot("Arbustos", "b_juniperus_communis_2w", *B.P(s, dep - .35), r.uniform(0, 360), r.uniform(.34, .42), road=.2)
        for s in np.arange(a + 3.2 + step / 2, b - 3, step * 2): abs(s - c) > half + 2 and S.comp("rosales", B.P(s + step * .5, dep - 1.9), bear(-B.dir(s)), free=True, layer="Muelle")
    for s in np.arange(a + 5, b - 4, 11.5 if plan == "malecón" else 23.):      # norays donde se puede amarrar
        clear(s, 1.) and S.spot("Muelle", "SeaBollard_01", *B.P(s, tw + 1.62), y, tilt=False)
    if plan == "malecón":                                      # muelle de trabajo: la pesca a pie de barco
        for s in J2: [S.comp(str(n), B.P(s + x, dep - 2.2), bear(-B.dir(s)) + r.normal(0, 7), free=True, layer="Muelle") for n, x in zip(r.permutation(["red y nasas", "cajas", "secadero", "bidones", "palés"]), (-7.5, 7.5, 13))]
    for e, sg in ((a, 1), (b, -1)):                            # remates: dos maceteros y un banco en rinconada que mira río arriba o río abajo
        [S.spot("Muelle", pot, *B.P(e + sg * .9, t), y, tilt=False) for t in (front + .2, back - .2)]; q = B.P(e + sg * 2.1, back + .9); r.random() < .6 and S.spot("Muelle", "SignHeritage_01_HeritageSite", *B.P(e + sg * 2.4, dep - .9), bear(B.dir(e)), tilt=False)
    yards(S, B, g, r, [str(x) for x in r.permutation(["quiosco de prensa", "terraza", "setas y cestas", "bancos de calle"])], 1 + int(b - a > 130))


STAGE = {"paseo": s_paseo, "muelle": s_muelle, "plazuela": s_plazuela, "mirador": s_mirador, "murete": s_murete, "escollera": s_escollera, "varadero": s_varadero, "lavadero": s_lavadero, "pradera": s_pradera, "natural": s_natural}


def banks(W):
    """Orillas de campo: talud erosionado en la curva exterior, playa de grava en la interior."""
    S = W.site; r = rng(W.cfg, "ribera"); W.bars = np.zeros((W.n, W.n), np.uint8); names = H_("ErodedEmbankment_01_dirt_straight ErodedEmbankment_01_dirt_wave ErodedEmbankment_01_dirt_turnin"); tq = cKDTree(np.vstack([B.q for B in W.quays]) if W.quays else np.full((1, 2), -999.)); n = 0; tb = cKDTree(np.array([(b[1], b[2]) for b in W.bridges]) if W.bridges else np.full((1, 2), -999.))
    for L in W.rivers:
        t = tangents(L.p); nn = np.c_[-t[:, 1], t[:, 0]]; k = nd.gaussian_filter1d(np.gradient(np.unwrap(np.arctan2(t[:, 1], t[:, 0]))) / 5, 2.5)
        for i in range(3, len(L.p) - 3):                       # el centro de la curva queda hacia +nn cuando k > 0
            if abs(k[i]) > 1 / 120 and L.w[i] > 4.6: p = L.p[i] + nn[i] * np.sign(k[i]) * (L.w[i] + 1.5); cv2.circle(W.bars, tuple(int(v) for v in np.rint(p / CELL)), int(np.clip(1 + abs(k[i]) * 90, 1, 3)), 255, -1)
        for g in (-1, 1):
            i = 4
            while i < len(L.p) - 4:
                p = L.p[i] + nn[i] * g * (L.w[i] + 1.1); hi, lo = bil(W.H, np.array([p + nn[i] * g * 3.2, p - nn[i] * g * 2.5])); outer = k[i] * g < -1 / 200
                if 1.35 < hi - lo < 5 and r.random() < (.95 if outer else .28) and tq.query(p)[0] > 9 and tb.query(p)[0] > 26 and near(S.edge, p)[0] > 4.5 and near(W.keep_d, p)[0] > 2.5:
                    nm = str(r.choice(names)); y = bear(nn[i] * g) + r.normal(0, 3); f = foot(nm, *p, y); q = quad(f)
                    if (q > 5).all() and (q < W.cfg.size - 5).all() and bil(S.edge, q).min() > 1. and not len(S.sol.hits(f)): W.add("Orilla", nm, *p, y, 1., dy=float(hi - 1.75 + r.normal(0, .15) - bil(W.H, p)[0]), tag="orilla"); S.sol.add(f, OBJETO); n += 1; i += 3; continue
                i += 1
    W.log["taludes"] = n
