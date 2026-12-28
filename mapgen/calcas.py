"""Las marcas del suelo: lo que el uso deja pintado en el firme.

Once de los dieciocho mapas de referencia las usan y siempre cuentan algo: grietas donde carga la rueda, zanjas de las acometidas
en los pueblos, barro donde un camino de tierra sale al asfalto, aceite ante los talleres, charcos en las vaguadas. Aquí cada
marca nace de su causa; donde no hay causa, el firme queda limpio. El eje largo de una calca es su eje x."""
import re

import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from .core import bil, has, near, rng, tangents
from .site import REAL
from .solid import foot, quad

COCHE = re.compile(r"^(S105|UAZ4|S1203|Ural4320|CompressorTrailer|PlowWreck|CultivatorWreck)\w*(wreck|Wreck)")
MOTOR = re.compile(r"^(BarrelFuel|PalletFuel|FuelTank|GeneratorPortable|GeneratorFlood)")
AGUA = re.compile(r"^(Trough_01|Well_0|WaterPump|HandPump)")
TALLER = re.compile(r"^(Garage_E|Workshop_|FuelStation|ServiceStation)")
DURO = ("Asphalt_01", "Concrete_01", "Concrete_02", "Cobblestone_01_Wave"); RODADA = "Dirt_Tracks_01"; TIERRA = ("Dirt_01", "Dirt_02", "Dirt_03", "Pebbles_01", "Pebbles_02")


def giro(v): return float(np.degrees(np.arctan2(-v[1], v[0])))


class Marcas:
    def __init__(self, W):
        self.W, self.r = W, rng(W.cfg, "calcas"); self.G = {}; self.n = {}; full = 255. if next(iter(W.surf.values())).dtype == np.uint8 else 1.
        suma = lambda f: sum((A.astype(np.float32) for k, A in W.surf.items() if f(k)), np.zeros(W.H.shape, np.float32)) / full; self.hard = suma(lambda k: k in DURO); self.dirt = suma(lambda k: k.startswith(("Dirt_", "Pebbles_")) and k != "Dirt_Nieve")
        self.B = [(np.array([x, z]), foot(n, x, z, y, 1., .8)) for n, x, z, y, h in W.bridges]

    def put(self, name, p, v, s, why, sep=.55, flat=None, group=None):
        """Pinta una calca de lado s con su eje largo según v, si no pisa otra, una casa ni un puente."""
        name = "Decal_" + name; p = np.asarray(p, float); W = self.W
        if not has(name) or not (8 < p[0] < W.cfg.size - 8 and 8 < p[1] < W.cfg.size - 8): return False
        c = (p / 8).astype(int); R = s * 2.2 if "Rectangle_01_long" in name else 6.5 if "Drain" in name else s * 1.7 if "CrossWalk" in name else s
        for i in range(-2, 3):
            for j in range(-2, 3):
                for q, t, g in self.G.get((c[0] + i, c[1] + j), ()):
                    if (g is None or g != group) and np.hypot(*(q - p)) < (R + t) * sep: return False
        a = np.linspace(0, 6.283, 7)[:-1]; e = p + np.c_[np.cos(a), np.sin(a)] * s * .48
        if near(W.built, np.vstack([e, p])).any() or near(W.river_d, p[None])[0] < 6.2 or bil(W.H, p[None])[0] < .7: return False
        for o, f in self.B:
            if np.hypot(*(o - p)) < 40:
                d = p - f[:2]
                if abs(d @ f[2:4]) < f[4] + s / 2 and abs(d @ np.array([-f[3], f[2]])) < f[5] + s / 2: return False
        if flat is not None and np.ptp(bil(W.H, np.vstack([e, p]))) > flat: return False
        W.add("Marcas", name, *p, giro(v), s, 0., -90.); self.G.setdefault((c[0], c[1]), []).append((p, R, group)); self.n[why] = self.n.get(why, 0) + 1; return True


    def tapa(self, p, v):
        """Tapa de fundición encajada en el adoquín."""
        if near(self.W.built, p[None])[0] or any(np.hypot(*(o - p)) < 18 for o, _ in self.B): return
        self.W.site.spot("Calle", str(self.r.choice(["ManholeCover_E_01", "ManholeCover_E_02"])), *p, giro(v), road=None); self.n["registro"] = self.n.get("registro", 0) + 1


def build(W):
    W.items.pop("Marcas", None); M = Marcas(W); r = M.r; S = W.site; Rd = [L for L in W.roads if L.kind != "sendero" and len(L.p) > 4]
    for L in Rd:
        t = tangents(L.p); a = np.unwrap(np.arctan2(t[:, 1], t[:, 0])); L._c = nd.maximum_filter1d(np.abs(np.gradient(nd.gaussian_filter1d(a, 1.5))) / 5, 3); L._t = t; L._n = np.c_[-t[:, 1], t[:, 0]]; L._h = REAL[L.kind]; L._y = bil(W.H, L.p)
        L._u = np.max([np.exp(-np.maximum(np.linalg.norm(L.p - N["p"], axis=1) - N["r"] * .8, 0) / 130) * min(1., N["size"] / 40 + .35) for N in W.nuclei], axis=0) if W.nuclei else np.zeros(len(L.p)); L._ok = ~np.asarray(L.cut, bool)
    J = joints(Rd)
    crosswalks(M, Rd, J); mud(M, J); drains(M, Rd); works(M, Rd)
    for L in Rd:
        if L.firme == "asfalto": wear(M, L)
    stains(M); tracks(M, Rd); water(M, Rd)
    for L in Rd: [delattr(L, k) for k in ("_c", "_t", "_n", "_h", "_y", "_u", "_ok")]
    W.log["marcas"] = M.n


def joints(Rd):
    """Enlaces: dónde muere cada vía sobre otra. (punto, vía que llega, dirección de salida, vía que recibe, índice)"""
    out = []; T = [cKDTree(L.p) for L in Rd]
    for i, L in enumerate(Rd):
        for e, v in ((0, L._t[0]), (-1, -L._t[-1])):
            best = min(((T[j].query(L.p[e]), j) for j in range(len(Rd)) if j != i), key=lambda q: q[0][0], default=None)
            if best and best[0][0] < 6: out.append((L.p[e].copy(), L, v, Rd[best[1]], int(best[0][1])))
    return out


def crosswalks(M, Rd, J):
    """Pasos de peatones: en la travesía, donde la gente cruza de verdad (plaza, iglesia, tienda, parada), en recta y sin cuesta."""
    W, r = M.W, M.r; foco = [q[1:3] for Q in W.items.values() for q in Q if q[0].startswith(("BusStop", "MarketStand", "PhoneBooth"))] + [(b["x"], b["z"]) for b in W.buildings if re.match(r"^(Church|Shop|Pub|School|Municipal|Store|Hotel|Villa_Town_E_Shop)", b["pf"])]; foco += [tuple(N["plaza_en"]) for N in W.nuclei if N.get("plaza_en") is not None]
    F = cKDTree(np.array(foco, float)) if foco else None; j = np.array([q[0] for q in J]) if J else np.full((1, 2), -1e4); tj = cKDTree(j)
    for N in W.nuclei:
        if N["size"] < 16: continue
        C = []
        for L in Rd:
            if L.firme != "asfalto": continue
            d = np.linalg.norm(L.p - N["p"], axis=1); s = np.abs(np.gradient(L._y)) / 5; ac = np.asarray(getattr(L, "acera", np.zeros(len(L.p), bool)))
            for i in np.nonzero((d < N["r"]) & ac & L._ok & (L._c < 1 / 45.) & (s < .055))[0]:
                q = tj.query(L.p[i])[0]
                if 3 < i < len(L.p) - 4 and q > 8.5: C.append(((F.query(L.p[i])[0] if F is not None else 0.) + .5 * abs(q - 11) + r.uniform(0, 9), L, int(i)))
        done = []
        for c, L, i in sorted(C, key=lambda q: q[0]):
            if len(done) > (N["size"] > 30) + (N["size"] > 55): break
            if all(np.linalg.norm(L.p[i] - p) > 62 for p in done) and M.put("CrossWalk_01", L.p[i], L._n[i], min(2 * L._h - .5, 5.4), "paso de peatones"): done.append(L.p[i])


def mud(M, J):
    """El barro que sacan las ruedas de los caminos al asfalto, y los remiendos de los cruces."""
    r = M.r
    for k, (p, L, v, G, i) in enumerate(J):
        g = f"cruce{k}"
        if G.firme not in ("asfalto", "adoquín"): continue
        if L.firme in ("asfalto", "adoquín"):
            if G.firme == "asfalto" and r.random() < .75: M.put(str(r.choice(["Asphalt_Crossroad_01", "Asphalt_Crossroad_02"])), p + v * r.uniform(.5, 2.5), G._t[i] * r.choice([-1, 1]), r.uniform(3., 4.6), "remiendo de cruce", group=g)
            continue
        f = {"pista forestal": 1., "tierra": .85}.get(L.kind, .55); m = L.p[min(3, len(L.p) - 1)] if np.linalg.norm(L.p[0] - p) < 1 else L.p[-min(4, len(L.p))]
        if r.random() < f: M.put(str(r.choice(["Dirt_Crossroad_01", "Dirt_Crossroad_02"])), p + v * (G._h * .55), v, r.uniform(4., 5.4), "barro en el cruce", group=g)
        way = r.choice([-1, 1])                                # se gira más hacia un lado que hacia el otro
        for s, w in ((way, 1.), (-way, .45)):
            a = i
            for n_, q in enumerate((r.uniform(5, 8), r.uniform(12, 17), r.uniform(21, 30))):
                a = int(np.clip(i + s * round(q / 5), 1, len(G.p) - 2)); lat = G._n[a] * r.choice([-1, 1]) * r.uniform(.6, G._h * .5)
                if r.random() > w * f * (.95, .6, .3)[n_] or not G._ok[a]: continue
                M.put("Dirt_Patch_03" if n_ == 0 else RODADA if r.random() < .4 else "Dirt_Patch_04", G.p[a] + lat, G._t[a] * s, min(r.uniform(6.5, 9.5), 2.4 * G._h) if n_ == 0 else r.uniform(5, 8), "barro de rodada", group=g)


def drains(M, Rd):
    """Rejillas en el punto bajo de cada tramo con acera, junto al bordillo; tapas de registro en el eje de las calles."""
    r = M.r
    for k, L in enumerate(Rd):
        if L.firme not in ("asfalto", "adoquín"): continue
        ac = np.asarray(getattr(L, "acera", np.zeros(len(L.p), bool))); y = nd.gaussian_filter1d(L._y, 2.); low = (y <= nd.minimum_filter1d(y, 13) + 1e-4) & ac & L._ok & (L._c < 1 / 60.)
        last = -99; cada = np.zeros(len(L.p), bool); i = int(r.integers(4, 14))
        while i < len(L.p): cada[i] = True; i += int(r.integers(13, 25))          # y en tramos largos, un sumidero cada 65-120 m
        for i in np.nonzero(low | cada & ac & L._ok & (L._c < 1 / 60.))[0]:
            if i - last < 9 or not 1 < i < len(L.p) - 2: continue
            last = i
            for g in (-1, 1):
                if r.random() < (.85 if low[i] else .5): M.put("DrainChannel_01", L.p[i] + L._n[i] * g * (L._h - .42), L._t[i], .4, "rejilla", sep=1.6)
        i = int(r.integers(2, 6)); side = r.choice([-1, 1])     # la tubería va por un lado de la calle, casi siempre el mismo
        while i < len(L.p) - 2:
            if L._u[i] > .62 and L._ok[i] and (ac[i] or L.kind == "calle"): M.put("Asphalt_Manhole_01", L.p[i] + L._n[i] * side * (L._h * .32 + r.normal(0, .15)), L._t[i], r.uniform(1.35, 1.6), "registro", sep=1.2) if L.firme == "asfalto" else M.tapa(L.p[i] + L._n[i] * side * (L._h * .32 + r.normal(0, .15)), L._t[i])
            i += int(r.integers(6, 12))


def works(M, Rd):
    """Zanjas de acometida: del centro de la calle a una casa, tapadas con otro asfalto."""
    W, r = M.W, M.r; C = [(np.array([b["x"], b["z"]]), b) for b in W.buildings if b.get("type") not in ("anexo",)]; T = cKDTree(np.array([c for c, _ in C]))
    A = [L for L in Rd if L.firme == "asfalto"]
    for L in A:
        i = int(r.integers(3, 12))
        while i < len(L.p) - 3:
            d, j = T.query(L.p[i])
            if L._u[i] > .7 and d < 26 and L._ok[i] and L._c[i] < 1 / 30.:
                g = np.sign((C[j][0] - L.p[i]) @ L._n[i]) or 1.; s = r.uniform(1., 1.3); h = L._h; x = r.uniform(-1.2, 1.2)
                full = r.random() < .3                          # unas cruzan la calzada entera; las más, media
                if full and 4 * s < 2 * h: M.put("Asphalt_Patch_Rectangle_01_long", L.p[i] + L._t[i] * x, L._n[i], min(s, h / 2.05), "zanja")
                else: M.put("Asphalt_Patch_Rectangle_01_short" if h < 3.4 else "Asphalt_Patch_Rectangle_01_long", L.p[i] + L._t[i] * x + L._n[i] * g * h * .5, L._n[i], min(s, h / (2.1 if h < 3.4 else 4.1)), "zanja")
            i += int(r.integers(9, 22))


def wear(M, L):
    """Grietas y parches: más cuanto más tráfico, más curva y más viejo el firme. Van en rachas, no salteados."""
    r = M.r; h = L._h; i = int(r.integers(2, 9)); old = float(getattr(L, "wear", .5) or .5); racha = 0
    while i < len(L.p) - 2:
        f = .35 + .55 * L._u[i] + 9. * min(L._c[i], .05) + .7 * old
        if not L._ok[i]: i += 2; continue
        t, n = L._t[i], L._n[i]; g = float(r.choice([-1, 1])); k = r.random(); tag = f"f{id(L)}{i}"
        if L._c[i] > 1 / 45. and k < .4: M.put(str(r.choice(["Asphalt_Smudge_01_medium", "Asphalt_Smudge_01_large"])), L.p[i] + n * g * h * .35, t * r.choice([-1, 1]), r.uniform(4., 5.6), "rozadura")
        elif k < .68:                                          # grieta que corre por la rodera, con sus ramales
            q = L.p[i].copy()
            for m in range(int(r.integers(1, 4))):
                a, s = [("Asphalt_Cracks_01", 5.4), ("Asphalt_Cracks_05", 5.2), ("Asphalt_Cracks_03", 3.4), ("Asphalt_Cracks_02", 4.3), ("Asphalt_Cracks_04", 3.8)][int(r.choice(5, p=[.38, .22, .2, .12, .08]))]; s = min(s * r.uniform(.72, 1.15), 1.55 * h); lat = g * max(h - s * .42, 0) * r.uniform(.45, 1.); e = i + m
                if e >= len(L.p) - 1 or not L._ok[e]: break
                v = L._t[e] * r.choice([-1, 1]) if a.endswith(("05", "02")) else L._t[e] * np.cos(w := r.uniform(-.9, .9)) + L._n[e] * np.sin(w); M.put(a, L.p[e] + L._n[e] * lat, v, s, "grieta", sep=.36, group=tag)
        else:                                                  # bacheo: el parche tapa el hueco y la grieta asoma al lado
            a, s = [("Asphalt_Patch_BlobCluster_03", 2.), ("Asphalt_Patch_Blob_01", 1.9), ("Asphalt_Patch_Blob_02", 2.1), ("Asphalt_Patch_Square_01", 1.9), ("Asphalt_Patch_L_01", 4.2)][int(r.choice(5, p=[.3, .24, .18, .16, .12]))]; s = min(s * r.uniform(.75, 1.2), 1.3 * h); o = n * g * max(h - s * .55, .2) * r.uniform(.3, .95); v = t * r.choice([-1, 1]) if "Square" in a or "_L_" in a else t * np.cos(w := r.uniform(0, 6.28)) + n * np.sin(w)
            if M.put(a, L.p[i] + o, v, s, "parche", group=tag) and r.random() < .5: M.put("Asphalt_Cracks_03", L.p[i] + o + t * r.choice([-1, 1]) * (s * .6 + 1), t, r.uniform(2.4, 3.4), "grieta", group=tag, sep=.3)
        racha = racha - 1 if racha > 0 else (int(r.integers(2, 5)) if r.random() < .28 else 0); i += int(np.ceil(r.uniform(2, 4) if racha else r.exponential(6.2 / f) + 2))


def stains(M):
    """Aceite y gasóleo bajo los vehículos parados, ante talleres y cocheras, y junto a los bidones."""
    W, r = M.W, M.r; A = np.vstack([L.p for L in W.roads if L.kind != "sendero"]); T = cKDTree(A)
    firm = lambda p: near(M.hard, p[None])[0] + near(M.dirt, p[None])[0] > .45
    for b in W.buildings:
        if not TALLER.match(b["pf"]): continue
        f = b["f"]; c = f[:2]; d = A[T.query(c)[1]] - c; u, v = f[2:4], np.array([-f[3], f[2]]); n, e = max(((u, f[4]), (-u, f[4]), (v, f[5]), (-v, f[5])), key=lambda q: q[0] @ d / max(np.linalg.norm(d), 1) + (.25 if q[1] > min(f[4], f[5]) else 0)); w = np.array([-n[1], n[0]])
        for k in range(int(r.integers(1, 4))):
            p = c + n * (e + r.uniform(1.8, 5.5)) + w * r.normal(0, 1.6)
            if firm(p): M.put(str(r.choice(["OilStain_01_large", "OilStain_01_medium", "OilStain_01_extralarge", "PetrolStain_01_V1"])), p, n, r.uniform(1.6, 4.2), "aceite", sep=.35)
    for l, Q in list(W.items.items()):
        if l == "Marcas": continue
        for q in Q:
            p = np.array(q[1:3]); y = np.radians(q[3]); fw = np.array([np.sin(y), np.cos(y)])
            if COCHE.match(q[0]) and r.random() < .8:
                p = p + fw * r.uniform(-1.4, 1.4)
                if firm(p): M.put(str(r.choice(["OilStain_01_medium", "OilStain_01_large", "OilStain_01_small"])), p, fw, r.uniform(1.4, 3.2), "aceite")
            elif MOTOR.match(q[0]) and r.random() < .6:
                a = r.uniform(0, 6.28); p = p + np.array([np.cos(a), np.sin(a)]) * r.uniform(.5, 1.1)
                if firm(p): M.put(str(r.choice(["PetrolStain_01_V1", "PetrolStain_01_V2", "PetrolStain_01_V4", "OilStain_01_small"])), p, fw, r.uniform(1.3, 2.6), "aceite", sep=.7)


def tracks(M, Rd):
    """Rodadas que entran por el portón y mueren ante el cobertizo o la cochera."""
    W, r = M.W, M.r
    for u in W.site.units:
        for a, w, d in u.get("pasos") or ():
            if w < 3.4: continue
            n = np.array([-d[1], d[0]]); n = n if (np.asarray(u["c"]) - a) @ n > 0 else -n; B = [b for b in u["builds"] if b.get("type") in ("agrícola", "anexo", "industrial") or TALLER.match(b["pf"])]
            if not B and r.random() > (.8 if u["nuc"] < 0 else .4): continue
            e = np.array([B[0]["x"], B[0]["z"]]) if B else a + n * r.uniform(9, 16); v = e - a; L = np.linalg.norm(v)
            if L < 5: continue
            c = a + n * L * .45; s = -2.5; k = 0
            while s < min(L - 5, 34):                          # entra recto y luego gira hacia la puerta
                q = np.clip(s / L, 0, 1); p = (1 - q) ** 2 * a + 2 * q * (1 - q) * c + q * q * e if s > 0 else a + n * s; g = 2 * (1 - q) * (c - a) + 2 * q * (e - c); g = g / max(np.linalg.norm(g), 1e-6); z = r.uniform(5.5, 8.)
                h_ = p + np.vstack([np.zeros(2), *(z * .42 * np.array([[1., 0], [-1, 0], [0, 1], [0, -1]]))])          # la rodada marca la tierra, no un empedrado ni el rincón donde se come
                if near(M.hard, h_).max() < .3 and near(M.dirt, h_).mean() > .4 and not any(np.abs((p - f[:2]) @ f[2:4]) < f[4] + 1.5 and np.abs((p - f[:2]) @ np.array([-f[3], f[2]])) < f[5] + 1.5 for f in u.get("cajas", ())): M.put(str(r.choice(["Dirt_Tracks_01", "Dirt_Tracks_02", "Dirt_Tracks_03"])), p + np.array([-g[1], g[0]]) * r.normal(0, .35), g * r.choice([-1, 1]), z, "rodada", sep=.3, group=id(u))
                s += z * .72; k += 1


def water(M, Rd):
    """Charcos: en las vaguadas de los caminos de tierra y al pie de pilones, bombas y pozos, siempre en llano."""
    W, r = M.W, M.r
    for L in Rd:
        if L.firme in ("asfalto", "adoquín"): continue
        y = nd.gaussian_filter1d(L._y, 1.5); low = np.nonzero((y <= nd.minimum_filter1d(y, 9) + 1e-3) & L._ok)[0]; last = -99
        for i in low:
            if i - last < 5 or not 1 < i < len(L.p) - 2 or r.random() > .62: continue
            last = i
            for m in range(int(r.integers(1, 4))): M.put(str(r.choice(["Puddle_01_large", "Puddle_01_medium", "Puddle_01_extralarge"], p=[.45, .4, .15])), L.p[i] + L._t[i] * r.normal(0, 3.2) + L._n[i] * r.choice([-1, 1]) * r.uniform(.5, .9), L._t[i], r.uniform(1.7, 3.6), "charco", flat=.2, sep=.5)
    for l, Q in list(W.items.items()):
        if l == "Marcas": continue
        for q in Q:
            if not AGUA.match(q[0]) or r.random() > .55: continue
            a = r.uniform(0, 6.28); d = np.array([np.cos(a), np.sin(a)]); p = np.array(q[1:3]) + d * r.uniform(1., 1.7)
            if near(M.dirt, p[None])[0] > .45: M.put(str(r.choice(["Puddle_01_medium", "Puddle_01_large"])), p, d, r.uniform(1.3, 2.4), "charco", flat=.16) and r.random() < .6 and M.put(str(r.choice(["Dirt_Footprints_01", "Dirt_Footprints_02"])), p + d * r.uniform(1.4, 2.4), d, r.uniform(1., 1.5), "pisadas", sep=.3)
