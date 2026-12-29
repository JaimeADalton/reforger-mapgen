"""La calle: aceras, mobiliario urbano, servicios, árboles de alineación, desgaste y suciedad."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from . import decor as D, encuentros
from .core import CELL, azar, bil, has, near, smooth01, tangents
from .network import SPEC
from .site import bear
from .solid import box, rot

BALDOSA = [n for n in ("TilePavement_01_Narrow_4m_A", "TilePavement_01_Narrow_4m_B", "TilePavement_01_Narrow_4m_C", "TilePavement_01_Narrow_4m_D") if has(n)]
ASFALTO = [n for n in ("AsphaltPavement_01_Narrow_4m_A", "AsphaltPavement_01_Narrow_4m_B", "AsphaltPavement_01_Narrow_4m_C", "AsphaltPavement_01_Narrow_4m_D", "AsphaltPavement_01_Narrow_4m_E") if has(n)]


def offset(p, o):
    t = tangents(p); return p + np.c_[t[:, 1], -t[:, 0]] * o


def along(L, step, o):
    """Puntos cada «step» metros sobre la paralela a distancia o, con su tangente."""
    q = offset(L.p, o); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; s = np.arange(0, d[-1], step); return np.c_[np.interp(s, d, q[:, 0]), np.interp(s, d, q[:, 1])], np.interp(s, d, np.arange(len(q)))


def surface(W):
    """Firme de cada vía: adoquín en el casco de las villas, zahorra en las callejas, y el de su clase en el resto."""
    for L in W.roads:
        L.firme = {"calle": "tierra", "tierra": "tierra"}.get(L.kind, L.kind)
        if L.tag == "ribera" or getattr(L, "ribera", False):       # la calle del paseo va adoquinada (si no es carretera) y con acera
            if L.kind != "asfalto": L.firme = "adoquín"
            Q = [B for B in W.quays if any(g["k"] == "paseo" for g in B.seg)]
            if Q: P = np.vstack([B.q[int(g["a"]): int(g["b"]) + 1] for B in Q for g in B.seg if g["k"] == "paseo"]); L.acera = getattr(L, "acera", np.zeros(len(L.p), bool)) | (cKDTree(P).query(L.p)[0] < 21)
        if L.kind != "calle": continue
        for N in W.nuclei:
            if N["size"] >= 18 and (np.linalg.norm(L.p - N.get("hub", N["p"]), axis=1) < N["r"] * (.95 if N["size"] >= 30 else .7)).mean() > .5: L.firme = "adoquín"


def alleys(S):
    """Callejas peatonales: atajos entre calles, y bajadas del pueblo al río, por donde nadie ha construido."""
    from scipy.spatial import cKDTree
    from .core import Line
    W, r = S.W, S.r; made = []; n = 0
    def lane(a, b, ends, tag):
        """Traza a→b con una leve curva si el pasillo está libre. ends: vías que toca en cada extremo."""
        v = b - a; L = np.linalg.norm(v); c = np.array([-v[1], v[0]]) / L; best = None
        g_ = r.choice([-1, 1]); K_ = (.13, -.13, .21, -.21, .05, -.05, .3, -.3, 0.) if ends == 1 else (.06, -.06, .13, -.13, 0., .21, -.21)
        rng_ = [M for M in W.roads if np.linalg.norm(M.p - (a + b) / 2, axis=1).min() < L + 30]; roce = lambda R, solo: {(i, j) for i, j, _, _ in encuentros.montadas(R, lambda q: SPEC[q.kind][1], solo)}
        for k in K_:                                           # ninguna senda pisada es recta: comba y titubeo propios
            k = k * g_ * r.uniform(.8, 1.2); w_ = L * r.uniform(.012, .035) * (L > 34); u = np.linspace(0, 1, max(5, int(L / 4) + 1))[:, None]; m = (a + b) / 2 + c * L * k; p = (1 - u) ** 2 * a + 2 * u * (1 - u) * m + u ** 2 * b + c * w_ * np.sin(u * np.pi * 2 * r.uniform(1.1, 2.2)) * np.sin(u * np.pi); q = np.vstack([p + c * o for o in (-1.7, 0, 1.7)]); w = np.tile((u[:, 0] * L > 3.5) & ((1 - u[:, 0]) * L > 3.5), 3); e = bil(S.edge, p)
            if getattr(W, "recinto", None) is not None and near(W.recinto, p).any(): continue          # ni por dentro ni rozando una instalación militar
            if near(S.occ, q[w]).any() or (e[2:-2] < .4).any() or near(W.river_d, p).min() < 6.4 or near(W.H, p).min() < 1.4: continue
            z = bil(W.H, p); g = np.abs(np.diff(z)).max() / (L / (len(p) - 1))
            if g >= .34 or abs(k) <= .1 and len(S.sol.hits(np.array([*(a + b) / 2, *(v / L), L / 2 - 4, 1.2]), None)): continue
            t = cKDTree(encuentros.dense(p)); toca = {i for i, M in enumerate(rng_) if t.query(encuentros.dense(M.p))[0].min() < 16.}; ya = roce([*rng_, Line("sendero", p)], toca | {len(rng_)})          # solo puede haber cambiado lo que tiene al lado
            if ya and ya - roce(rng_, toca): continue          # correría pegada a otra vía, o estropearía la boca de una que ya estaba bien
            best = p; break
        if best is None: return False
        K = Line("sendero", best, bil(W.H, best), tag=tag); K.encima = True; N_ = min(W.nuclei, key=lambda q: np.linalg.norm(q["p"] - a) / q["r"]); K.firme = N_["id"]["calleja"] if r.random() < .7 else str(r.choice(["empedrado", "sendero", "zahorra"])); S.road(K); return True
    ends = []; nq = {}
    for B in W.quays:                                          # del paseo a la calle: cada bajada llega a un sitio distinto o se une a otra senda
        for s in r.permutation(B.joints):
            if nq.get(B.nuc, 0) >= 2 + B.size // 14: break
            R_ = [L for L in W.roads if L.kind in ("asfalto", "calle", "tierra", "sendero")]; A = np.vstack([L.p[2:-2] if L.kind == "sendero" and len(L.p) > 8 else L.p for L in R_]); i = int(np.clip(s, 0, B.L)); q = B.path[i] + B.out[i] * (B.w[i] / 2 + .95); I = cKDTree(A).query_ball_point(q, 120); far = lambda p: min([np.linalg.norm(e - p) for e in ends], default=99.)
            if far(q) < 24: continue
            for j in sorted(I, key=lambda j: np.linalg.norm(A[j] - q) * r.uniform(1, 1.4))[:60]:
                v = A[j] - q; d = max(np.linalg.norm(v), 1)
                if d < 5 or v @ B.out[i] / d < .3 or far(A[j]) < 32: continue
                if lane(q, A[j], 1, "bajada al río"): ends += [A[j], q]; made.append((A[j] + q) / 2); nq[B.nuc] = nq.get(B.nuc, 0) + 1; n += 1; break
    for N in W.nuclei:
        if N["size"] < 13: continue
        R = [L for L in W.roads if L.kind in ("asfalto", "calle", "tierra")]; P = np.vstack([L.p for L in R]); I = np.concatenate([np.full(len(L.p), i) for i, L in enumerate(R)]); T = np.vstack([tangents(L.p) for L in R]); J = np.concatenate([np.arange(len(L.p)) for L in R]); c = np.nonzero(np.linalg.norm(P - N["hub"], axis=1) < N["r"] * 1.15)[0]; k = 0; tr = cKDTree(P)
        for a in r.permutation(c)[:260]:
            if k >= 1 + N["size"] // 7: break
            d = np.array(tr.query_ball_point(P[a], 105), int); v = P[d] - P[a]; ln = np.linalg.norm(v, axis=1); d = d[(ln > 26) & (np.abs((v * T[a]).sum(1)) / np.maximum(ln, 1) < .5) & (np.abs((v * T[d]).sum(1)) / np.maximum(ln, 1) < .6) & ((I[d] != I[a]) | (np.abs(J[d] - J[a]) > 26))]
            for b in d[np.argsort(np.linalg.norm(P[d] - P[a], axis=1))][:4]:
                m = (P[a] + P[b]) / 2
                if made and min(np.linalg.norm(x - m) for x in made) < 34: continue
                if lane(P[a], P[b], 2, "calleja"): made.append(m); k += 1; n += 1; break
    W.log["callejas"] = n


SEPARA = {"marquesina": 120., "servicios públicos": 170., "quiosco de prensa": 150., "contenedor": 70., "cuadro": 60., "avería en la calle": 200.}
AIRE = (("BinStreet", 13.), ("TrashBin_02", 9.), ("PhoneBooth", 160.), ("PosterColumn", 85.), ("PostOfficeBox", 90.), ("HydrantStreet", 48.), ("MessageBoard", 34.), ("AshtrayStreet", 40.), ("SignHeritage", 90.))


def airy(W):
    """Repaso del vecindario: papeleras, buzones, hidrantes o cabinas que han caído juntos por venir de escenas distintas se quedan en uno."""
    from scipy.spatial import cKDTree
    drop = {}; n = 0
    for fam, d in AIRE:
        Q = [(l, k, q) for l in ("Calle", "Parque", "Muelle", "Detalle") for k, q in enumerate(W.items.get(l, ())) if q[0].startswith(fam)]
        if len(Q) < 2: continue
        P = np.array([q[2][1:3] for q in Q]); out = set()
        for a, b in sorted(cKDTree(P).query_pairs(d)):
            if a in out or b in out: continue
            if fam.startswith("TrashBin") and Q[a][0] == Q[b][0] == "Detalle": continue      # los cubos de cada casa son suyos
            out.add(b); drop.setdefault(Q[b][0], set()).add(Q[b][1]); n += 1
    for l, K in drop.items(): W.items[l] = [q for k, q in enumerate(W.items[l]) if k not in K]
    W.log["mobiliario_aclarado"] = n


VIDA = {}                # escenas de calle propias del país, con su peso; vacío donde ya la amuebla el ayuntamiento


def vida(S, N, C):
    """Donde no hay hidrantes, buzones ni jardineras, la calle la llena la gente: el carretón cargado, el té a la puerta, las vasijas en venta, el coche viejo. Cada pueblo se inclina por lo suyo: su dado estira o encoge cada peso."""
    Q = [(k, w) for k, w in VIDA.items() if k in D.COMP]
    if not Q or not C: return 0
    r = azar(S.W.cfg, "vida de calle", N["p"]); w = np.array([w for _, w in Q]) * r.lognormal(0., .85, len(Q)); w /= w.sum(); n = int(r.poisson(.5 * N["size"] + 1.)); ya = []; k = 0
    for i in r.permutation(len(C))[:n * 14]:
        if k >= n: break
        d, L, j, g, t = C[i]; right = np.array([t[1], -t[0]]) * g; nm = Q[int(r.choice(len(Q), p=w))][0]; b = L.p[j] + right * (S.half(L) + (2.7 if getattr(L, "acera", np.zeros(len(L.p), bool))[j] else 1.) + width_(nm) + r.uniform(0., .7))
        if any(np.linalg.norm(b - q) < (34. if m == nm else 7.5) for m, q in ya): continue
        z = bil(S.W.H, b + np.outer((-1, 0, 1, -1, 0, 1), t) * width_(nm) * .9 - np.outer((0, 0, 0, 1, 1, 1), right) * -1.8)
        if max(np.ptp(z[:3]) / max(1.8 * width_(nm), 1.), np.abs(z[3:] - z[:3]).max() / 1.8) > .11: continue          # ni un coche ni una mesa se ponen en la cuesta de un talud
        if S.comp(nm, b, bear(-right) + r.normal(0, 5.), layer="Calle", road=.3): k += 1; ya.append((nm, b))
    return k


def furniture(S):
    W, r = S.W, S.r
    for N in W.nuclei:
        size, hub = N["size"], N["hub"]; R = [L for L in W.roads if L.kind in ("asfalto", "calle", "tierra") and (np.linalg.norm(L.p - hub, axis=1) < N["r"] * 1.1).sum() > 4]; C = []
        for L in R:
            t = tangents(L.p); C += [(np.linalg.norm(L.p[i] - hub), L, i, g, t[i]) for i in range(2, len(L.p) - 2) if np.linalg.norm(L.p[i] - hub) < N["r"] * 1.1 for g in (1, -1)]
        C.sort(key=lambda q: q[0]); put_ = []
        def put(name, n, reach, extra=0., kinds=None):
            """Composición mirando a la calzada, lo más cerca posible del centro, con aire entre una y otra y sin repetir servicio a la vista."""
            k = 0
            for d, L, i, g, t in sorted(C, key=lambda q: q[0] * r.uniform(.7, 1.5)):
                if k >= n or d > reach: break
                if kinds and L.kind not in kinds: continue
                right = np.array([t[1], -t[0]]) * g; w = S.half(L) + (2.7 if getattr(L, "acera", np.zeros(len(L.p), bool))[i] else 1.2) + extra; base = L.p[i] + right * (w + width_(name))
                if any(np.linalg.norm(base - b_) < (SEPARA.get(name, 38.) if n_ == name else 12.) for n_, b_ in put_): continue
                if S.comp(name, base, bear(-right), layer="Calle", road=.35): k += 1; put_.append((name, base))
            return k
        if size >= 18: put("marquesina", 1 + (size > 45), N["r"], kinds=("asfalto",))
        if size >= 24: put("servicios públicos", 1 + (size > 60), N["r"] * .6); put("quiosco de prensa", 1, N["r"] * .6)
        put("bancos de calle", 1 + size // 14, N["r"] * .8); put("bancos simples", 1 + size // 12, N["r"]); put("contenedor", 1 + size // (24 if VIDA else 10), N["r"] * 1.05); put("cuadro", 1 + size // 12, N["r"] * 1.05); put("avería en la calle", int(size > 30 and r.random() < .6), N["r"] * .8)
        for L in R:                                            # piezas sueltas a lo largo de cada calle
            t = tangents(L.p); i = 3; walk = getattr(L, "acera", np.zeros(len(L.p), bool))
            while i < len(L.p) - 3:
                if np.linalg.norm(L.p[i] - hub) > N["r"] * 1.1: i += 2; continue
                g = int(r.choice([-1, 1])); right = np.array([t[i][1], -t[i][0]]) * g; h = S.half(L); u = r.random(); o = h + (1.9 if walk[i] else .75); p = L.p[i] + right * o; y = bear(-right)
                if u < .16: S.spot("Calle", "HydrantStreet_01", *p, y, tilt=False)
                elif u < .34: S.spot("Calle", "BinStreet_01" if walk[i] else "TrashBin_02", *p, y, tilt=False)
                elif u < .44: S.spot("Calle", "PostOfficeBox_01_Stand", *p, y, tilt=False)
                elif u < .56 and L.kind != "tierra": S.spot("Calle", str(r.choice(["ManholeCover_E_01", "ManholeCover_E_02"])), *(L.p[i] + right * r.uniform(.4, h - .9)), r.uniform(0, 360), road=None)
                elif u < .66 and L.kind == "asfalto": S.spot("Calle", str(r.choice(["AsphaltPavement_Decal_01", "AsphaltPavement_Decal_02"])), *(L.p[i] + right * r.uniform(.6, h - 1.2)), y + 90, road=None)
                elif u < .80: S.spot("Calle", str(r.choice(["Litter_01_small", "Litter_01_long", "GarbageGeneric_01_sparse", "Cardboard_05", "PostersGround_01_Eden_Single", "Cardboard_Pile_06"])), *(L.p[i] + right * (h + r.uniform(.3, 1.6))), y + 90 + r.normal(0, 9))
                elif u < .86 and walk[i]: S.spot("Calle", str(r.choice(["FlowerpotStreet_01_octa_begonia_red", "FlowerpotStreet_01_octa_Tagetes_orange", "FlowerpotStreet_01_octa_begonia_white"])), *p, y, tilt=False)
                i += max(1, int(r.exponential(2.2)) + 1)
        if size >= 24:                                         # árboles de alineación donde hay sitio entre acera y casas
            sp = N["id"]["árbol"]
            for L in R:
                if L.kind != "asfalto": continue
                for g in (1, -1):                              # cada acera tiene su historia: hilera vieja con faltas, grupos sueltos o nada
                    plan = r.random(); q, ix = along(L, 1., (S.half(L) + 2.95) * g); k = int(r.integers(3, 20)); a = sp[int(r.random() < .3) % len(sp)]; age = r.uniform(.6, 1.)
                    if plan < .3: continue
                    while k < len(q):
                        run = int(r.integers(2, 7)) if plan < .75 else int(r.integers(1, 3))
                        for _ in range(run):
                            if k >= len(q): break
                            if np.linalg.norm(q[k] - hub) < N["r"] and r.random() < .85: S.spot("Árboles", a if r.random() < .86 else str(r.choice(sp)), *(q[k] + r.normal(0, .3, 2)), r.uniform(0, 360), float(np.clip(r.normal(age, .13), .45, 1.1)), m=.25)
                            k += int(np.clip(r.lognormal(2.2, .33), 5, 20))
                        k += int(r.exponential(26 if plan < .75 else 48))
        W.log["vida_de_calle"] = W.log.get("vida_de_calle", 0) + vida(S, N, C)
    turnarounds(S); fringe(S)


def turnarounds(S):
    """Una calle nunca muere en la hierba: acaba en una explanada pisada donde se aparca y se da la vuelta."""
    from scipy.spatial import cKDTree
    W, r = S.W, S.r; A = [L for L in W.roads if L.kind != "sendero"]; own = {id(q.get("road")) for q in W.pois}; n = 0
    for L in A:
        if L.kind not in ("calle", "tierra", "asfalto") or id(L) in own: continue
        for e, g in ((0, 1), (-1, -1)):
            p = L.p[e]; o = np.vstack([Q.p for Q in A if Q is not L])
            if cKDTree(o).query(p)[0] < 9 or near(W.river_d, p)[0] < 25 or (p < 20).any() or (p > W.cfg.size - 20).any(): continue
            t = tangents(L.p)[e] * -g; a = bear(t); q = p + t * 5.5; W.wear.append((p, q, 11.)); n += 1; R = rot(a)
            town = min(np.linalg.norm(p - N["p"]) / N["r"] for N in W.nuclei) < 1.1 if W.nuclei else False; sitio = [(3.6, 5.6, 0), (-4.4, 5.5, 90), (0, 12.4, 180), (-3.6, 9.5, 180), (5.8, 10.6, 180)]; que = [("contenedor", .8), ("bancos simples", .8), ("poste de avisos", .5), ("coche aparcado", .3), ("mesa vieja", .3)] if town else [("troncos", .6), ("tablones", .4), ("abrevadero", .4), ("bancos simples", .35), ("tocón y madera", .5), ("coche aparcado", .18), ("palés", .3)]
            for (x, z, y), j in zip(sitio, r.permutation(len(que))[:int(r.integers(2, 5))]):
                if r.random() < que[j][1]: S.comp(que[j][0], p + R @ np.array([x, z]), a + y + r.normal(0, 9), free=True, layer="Calle", road=.2)
    W.log["fondos_de_calle"] = n


def width_(name):
    d = 0.
    for nm, u, v, dy, fl in D.COMP[name][0]: b = box(nm[0].replace("%C", next(iter(D.COMP[name][1].values()), [""])[0])); d = max(d, v + (b[5] - b[2] if (dy or 0) % 180 < 45 else b[3] - b[0])) if v < 1.4 else d
    return min(d, 2.6)


def fringe(S):
    """Hierba y restos al pie de tapias por la parte de la calle: hace que el muro nazca del suelo."""
    W, r = S.W, S.r; B = S.sol.B; from .solid import CERCA; nm = [h for h, _ in D.HIERBA]; w = np.array([h for _, h in D.HIERBA]); w = w / w.sum()
    for i in range(S.sol.n):
        if S.sol.k[i] != CERCA or B[i, 4] < 1: continue
        f = B[i]; v = f[2:4]; n = np.array([-v[1], v[0]])
        for s in (1, -1):
            for _ in range(r.poisson(f[4] * .32 * W.cfg.detail)):
                p = f[:2] + v * r.uniform(-f[4], f[4]) + n * s * (f[5] + .22 + abs(r.normal(0, .22)))
                if bil(S.edge, p)[0] > .35 and not near(S.occ, p)[0]: S.spot("Plantas", str(r.choice(nm, p=w)), *p, r.uniform(0, 360), r.uniform(.65, 1.1))
