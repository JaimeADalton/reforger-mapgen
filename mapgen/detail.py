"""Rocas, puentes, señales, farolas, tendidos y quitamiedos, con las posiciones y orientaciones medidas.

Orientación respecto a la marcha con el objeto a la derecha (14 mapas, unas 35 000 piezas a menos de 14 m del eje):
las señales miran de frente al tráfico; farolas, bancos, paradas y quitamiedos miran a la calzada; los postes siguen la vía."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from . import cruces, ladera
from .core import CELL, bil, has, near, noise, par, pf, rng, slope_deg, smooth01, tangents, pega
from .network import SPEC
from .solid import ROCA, box, foot, quad, rot

ang = lambda v: float(np.degrees(np.arctan2(v[0], v[1])))


def _laderas_desnudas(H):
    """Centros de teselas de 24 m sin un solo triángulo tendido en el entorno de 36 m.

    Se examinan las dos diagonales y 6 m de margen por lado. Basta un rellano
    para dejar la zona en paz. Las bandas evitan otra copia del mapa completo.
    """
    from .export import H0, HS, codifica_alturas
    lado, margen = int(24 / CELL), int(6 / CELL)
    n = H.shape[0] - 1
    minimo = (CELL * np.tan(np.deg2rad(24.))) ** 2
    for z in range(0, n - lado + 1, lado):
        banda = H[max(z - margen, 0):z + lado + margen + 1]
        # El motor decide con las cotas guardadas, redondeadas a 1/32 m.
        banda = codifica_alturas(banda) * HS + H0
        dx = np.abs(np.diff(banda, axis=1))
        dz = np.abs(np.diff(banda, axis=0))
        pendiente = np.minimum(dx[:-1], dx[1:]) ** 2 + np.minimum(dz[:, :-1], dz[:, 1:]) ** 2
        fila = pendiente.min(axis=0)
        bajos = nd.minimum_filter1d(fila, lado + 2 * margen, mode="nearest")
        for x in np.flatnonzero(bajos[lado // 2:n // lado * lado:lado] > minimo):
            yield (x * lado + lado // 2) * CELL, (z + lado // 2) * CELL


def pedreras(W):
    """Pequeños afloramientos en laderas continuas donde BTRlike puede quedarse sin geometría para la erosión."""
    centros = np.asarray(list(_laderas_desnudas(W.H)))
    if not len(centros):
        return
    rocas = W.items.get("Rocas", [])
    if rocas:
        cerca = cKDTree([q[1:3] for q in rocas])
        centros = centros[cerca.query(centros)[0] > 18.]
    if not len(centros):
        return
    arboles = W.items.get("Árboles", [])
    troncos = cKDTree([q[1:3] for q in arboles]) if arboles else None
    n = len(rocas)
    for centro in centros:
        # La posición de cada roca no depende de la aceptación de los anteriores.
        r = rng(W.cfg, f"pedrera/{centro[0]:.0f}/{centro[1]:.0f}")
        for p in centro + r.uniform(-6., 6., (10, 2)):
            x, z = np.rint(p / CELL).astype(int)
            if (min(p) < 5 or max(p) > W.cfg.size - 5 or W.fields[z, x] or
                    W.H[z, x] < 4 or W.keep_d[z, x] < 10 or W.road_d[z, x] < 16 or
                    W.agua_d[z, x] < 12 or W.rail_d[z, x] < 12 or
                    (troncos is not None and troncos.query(p)[0] < 3.5)):
                continue
            nombre = "Granite_Boulder_02"
            yaw, escala = r.uniform(0, 360), r.uniform(.65, 1.05)
            f = foot(nombre, *p, yaw, escala, .35)
            if len(W.site.sol.hits(f)) or bil(W.site.edge, quad(f)).min() < .5:
                continue
            previas = len(W.items.get("Rocas", []))
            W.add("Rocas", nombre, *p, yaw, escala, dy=-.48 * escala,
                  pitch=r.uniform(-9, 9), roll=r.uniform(-8, 8))
            if len(W.items.get("Rocas", [])) > previas:
                W.site.sol.add(f, ROCA)
            break
    W.log["pedreras"] = len(W.items.get("Rocas", [])) - n


def rocks(W):
    from .relieve import ROCAS
    cfg = W.cfg; r = rng(cfg, "rocas"); c = 4.; H = W.H; s = slope_deg(nd.gaussian_filter(H, 2)); n = (W.n // 2 + 1,) * 2; import cv2; up = lambda a: cv2.resize(a, (W.n, W.n)); m = np.exp(.8 * up(noise(n, c, 260, r, 2.2, 20)))
    crop = np.isin(W.fields, [k for k, v in W.finfo.items()]); ok = (H > .4) & (W.keep_d > 5) & (W.road_d > W.road_w + 3.4) & ~crop; from .cover import sample, thin
    coast = nd.distance_transform_edt(H > .1) * CELL; gz, gx = np.gradient(nd.gaussian_filter(H, 3), CELL); small, big = ["GraniteStone_01", "GraniteStone_02", "GraniteStone_03", "Granite_ForestStone_01", "Granite_ForestStone_03"], ["Granite_Boulder_01", "Granite_Boulder_02", "Granite_ForestCluster_01", "Granite_ForestCluster_02"]
    T = cKDTree(np.vstack([np.zeros((1, 2)) - 99] + W.trees)); used = []; can = (ok | (W.river_d < 12) & (H > -.5)) & (W.road_d > W.road_w + 3.4)
    def clean(n_, p, y_, sc_):
        f = foot(n_, *p, y_, sc_, .1); return 3 < min(p) and max(p) < W.cfg.size - 3 and not len(W.site.sol.hits(f)) and bil(W.site.edge, quad(f)).min() > .1
    def cluster(p, k, names, spread, lo, hi, layer="Rocas"):
        q = p + r.normal(0, spread, (k, 2)); q[0] = p; g = near(can, q) & (T.query(q)[0] > 1.1); sc = np.clip(r.lognormal(-.12, .33, k), lo, hi); sc[0] *= 1.18
        for a, b in zip(q[g], sc[g]):
            n_, y_ = str(r.choice(names)), r.uniform(0, 360)
            if clean(n_, a, y_, b): W.add(layer, n_, *a, y_, b, dy=-.08 * b, pitch=r.normal(0, 7), roll=r.normal(0, 7))
    for p in sample(np.where(ok, (.55 + 2.1 * smooth01((s - 6) / 30)) * m, 0), r):       # corrillos de 3 a 8; la talla crece con la pendiente
        t = float(near(s, p)[0]); cluster(p, int(r.integers(3, 9)), big + small if r.random() < .15 + smooth01((t - 12) / 25) * .6 else small, 1.7 + t / 22, .3, 1.35)
    for p in sample(np.where((W.river_d < 7) & (H > -.4) & (W.road_d > W.road_w + 3.4), 15. * m, 0), r): cluster(p, int(r.integers(2, 6)), small[:3] + ["Granite_BeachStone_01", "Granite_BeachStone_03"], 1.3, .3, 1.1)
    for p in sample(np.where((coast < 26) & (H > .15) & (W.road_d > W.road_w + 3.4), 9. * m * smooth01(up(noise(n, c, 300, r, 2.4)) + .1), 0), r): cluster(p, int(r.integers(2, 5)), ["Granite_BeachCluster_02", "Granite_BeachStone_01", "Granite_BeachStone_03"], 2.6, .4, 1.2)
    rk = W.surf_rock if hasattr(W, "surf_rock") else smooth01((s - 34) / 8); down = lambda p: ang((-near(gx, p)[0], -near(gz, p)[0]))
    for names, lam, dmin in ((["GraniteSurfaceStone_01", "GraniteSurfaceStone_02", "GraniteSurfaceStone_03", "GraniteSurfaceStone_05"], np.where(ok, .9 * smooth01((s - 20) / 12) * m, 0), 12), (ROCAS["lienzo"], np.where(ok & (H > 3), 5.5 * smooth01((s - 37) / 6) * m, 0), 9), (["GraniteRock_01", "GraniteRock_02", "GraniteRock_03"], np.where(ok & (W.road_d > 14), .5 * smooth01((s - 28) / 10) * m, 0), 14)):
        p = sample(lam, r); p = thin(p[near(W.road_d, p) > 13], np.full(int((near(W.road_d, p) > 13).sum()), float(dmin)), used, r); p = p[T.query(p)[0] > 1.6] if len(p) else p; used.append((p, float(dmin)))
        for q in p:
            n_, y_, s_ = str(r.choice(names)), down(q) + r.normal(0, 16) + (90 * r.integers(4) if "Surface" in names[0] else 0), float(np.clip(r.normal(.92, .16), .5, 1.25))
            if "Surface" in n_: clean(n_, q, y_, s_) and W.add("Rocas", n_, *q, y_, s_, dy=-.9 * s_); continue
            ro = r.normal(0, 6); a = ladera.apoya(W, n_, *q, y_, s_, ro); f = a and ladera.pie(n_, *q, y_, s_, a[1], ro)          # las rocas grandes se tumban contra el monte: de pie dejarían una zanja detrás
            if a and 3 < min(q) and max(q) < W.cfg.size - 3 and not len(W.site.sol.hits(f)) and bil(W.site.edge, quad(f)).min() > .1: W.add("Rocas", n_, *q, y_, s_, dy=a[0], pitch=a[1], roll=ro, tag="ladera"); W.site.sol.add(f, ROCA)


def joins(W):
    """Extremos de vía que acometen a otra: punto, vía secundaria, vía principal."""
    out = []
    for L in W.roads:
        for e in (0, -1):
            b = None
            for M in W.roads:
                if M is L: continue
                d = np.linalg.norm(M.p - L.p[e], axis=1); i = int(np.argmin(d))
                if d[i] < 8 and (b is None or d[i] < b[0]): b = (d[i], M, i)
            if b: out.append((L.p[e], L, e, b[1], b[2]))
    return out


def side_put(W, name, L, i, sgn, off, face, layer="Señales", clear=.3):
    """Coloca junto a la vía: sgn=+1 deja el objeto a la derecha de quien avanza en el sentido de la traza."""
    if not 0 <= i < len(L.p) or not has(name): return False
    h_ = W.site.half(L); off = h_ + .5 if getattr(L, "acera", None) is not None and L.acera[i] and h_ < off < h_ + 2.9 else off          # en la acera, los postes van junto al bordillo y dejan libre el paso
    t = tangents(L.p)[i]; right = np.array([t[1], -t[0]]); p = L.p[i] + right * sgn * off; tt = t * sgn; yaw = {"tráfico": ang(-tt), "calzada": ang(-right * sgn), "vía": ang(t)}[face]
    if near(W.H, p)[0] < 1 or not ((p > 3).all() and (p < W.cfg.size - 3).all()): return False
    return W.site.spot(layer, name, *p, yaw + W.rd.normal(0, 1.4), road=clear, tilt=False) is not None


def signs(W):
    r = W.rd; O = {"asfalto": 4.9, "tierra": 2.8, "calle": 3.0}
    for p, L, e, M, k in joins(W):
        if M.kind != "asfalto" and not (M.kind == "tierra" and L.kind == "tierra" and r.random() < .15): continue
        if L.kind in ("asfalto", "tierra", "calle") and M.kind == "asfalto":
            i = 2 if e == 0 else len(L.p) - 3; side_put(W, str(r.choice(["SignGiveWay_01_pole", "SignStop_01_pole"], p=[.7, .3])), L, i, -1 if e == 0 else 1, O[L.kind], "tráfico")
            if L.kind != "calle" or r.random() < .3: side_put(W, "SignPriorityRoad_01_pole" if r.random() < .55 else "SignJunctionMain_01_pole", M, k - 8, 1, O["asfalto"], "tráfico"); side_put(W, "SignPriorityRoad_01_pole", M, k + 8, -1, O["asfalto"], "tráfico")
    for L in W.roads:
        if L.kind != "asfalto" or len(L.p) < 20: continue
        t = tangents(L.p); a = np.unwrap(np.arctan2(t[:, 1], t[:, 0])); kv = nd.gaussian_filter1d(np.gradient(a) / 5, 2); i = 8; end = [q["p"] for q in W.nuclei]
        while i < len(L.p) - 8:
            if abs(kv[i]) > 1 / 62.:
                j = i
                while j < len(L.p) - 1 and abs(kv[j]) > 1 / 90.: j += 1
                lf = kv[i] > 0; m = (i + j) // 2; side_put(W, "SignBendLeft_01_pole" if lf else "SignBendRight_01_pole", L, i - 12, 1, 5., "tráfico"); side_put(W, "SignBendRight_01_pole" if lf else "SignBendLeft_01_pole", L, j + 12, -1, 5., "tráfico")
                for q in (m - 3, m, m + 3): side_put(W, "SignDangerCurve_01_left" if lf else "SignDangerCurve_01_right", L, q, 1 if lf else -1, 6.4, "calzada")
                i = j + 14
            i += 1
        for q in W.nuclei:                                   # límite de velocidad a la entrada del pueblo, parada en el centro
            d = np.linalg.norm(L.p - q["p"], axis=1); inn = d < q["r"] * 1.15; c = np.nonzero(np.diff(inn.astype(int)))[0]
            for i in c: side_put(W, "SignMaxSpeed50_01_pole", L, i, 1 if inn[i + 1] else -1, 5., "tráfico")
            if inn.any() and d.min() < 60 and q["size"] >= 18:
                i = int(np.argmin(d)); [side_put(W, "SignBusStop_01", L, i + o, g, 5.2, "calzada") and side_put(W, "BenchStreet_02", L, i + o + 1, g, 7.3, "calzada", "Calle") for o, g in ((6, 1), (-6, -1))]; side_put(W, "SignPedCrossing_01_pole", L, i - 5, 1, 4.9, "tráfico"); side_put(W, "SignPedCrossing_01_pole", L, i + 3, -1, 4.9, "tráfico")


def lamps(W):
    r = W.rd; pts = []
    for q in W.nuclei:
        vial = str(r.choice(["LampStreet_E_02_single", "LampStreet_E_03_single"]))
        for L in W.roads:
            if L.kind not in ("asfalto", "calle", "tierra") or (L.kind == "tierra" and q["size"] < 30): continue
            i = np.nonzero(np.linalg.norm(L.p - q["p"], axis=1) < q["r"] * (1.05 if q["size"] > 24 else .7))[0]
            if len(i) < 5: continue
            g = int(r.choice([-1, 1])); k = i[1]; name = vial if L.kind == "asfalto" else q["id"]["farola"]          # luz de carretera en la travesía, la del pueblo en sus calles
            while k < i[-1]:
                t = tangents(L.p)[k]; p = L.p[k] + np.array([t[1], -t[0]]) * g * 5.2
                if not pts or np.min(np.linalg.norm(np.array(pts) - p, axis=1)) > 16:
                    if side_put(W, name, L, int(k), g, 5.5 if L.kind == "asfalto" else W.site.half(L) + .75, "calzada", "Infraestructura"): pts.append(p)
                k += int(np.clip(round(r.normal(25, 6) / 5), 3, 9))


def bridges(W):
    """Levanta los puentes en los sitios elegidos al trazar la red: de hormigón para los caminos, y una pasarela de madera sobre pilotes para el sendero."""
    W.bridges = []; cruces.vigentes(W)
    for L in W.roads: L.cut = np.zeros(len(L.p), bool)
    for i in sorted({i for L in W.roads for i in getattr(L, "x", [])}):
        s = W.sites[i]; name, ln, hw, k = s["pieza"]; v = s["n"]; o = s["c"] - v * ln * k / 2; yaw = float(np.degrees(np.arctan2(-v[1], v[0]))); h0 = s["cota"]; s["puesto"] = True
        if "via" in s:                                         # paso a nivel: la vía la pone el ferrocarril
            for L in W.roads:
                if i in getattr(L, "x", []): L.cut |= np.linalg.norm(L.p - s["c"], axis=1) < 2.4
            continue
        gira, corre = cruces.EJE.get(name, (0., 0.))
        for j in range(k): W.bridges.append((name, *(o + v * (ln * j + corre)), yaw + gira, h0 + .02 - cruces.TABLERO.get(name, 0.)))
        for j in range(1, k) if name != cruces.SENDA[0] else (): n_, du, dy = cruces.PILA; W.bridges.append((n_, *(o + v * (ln * j + du)), yaw, h0 + .02 - dy))          # una pila en cada junta
        for g in (-1, 1): ramp(W, s["c"] + v * g * (ln * k / 2 + 2.5), v, h0, i, *((4.5, 6.) if name != cruces.SENDA[0] else (1.5, 4.)))
        for L in W.roads:
            if i in getattr(L, "x", []): L.cut |= (np.linalg.norm(L.p - s["c"], axis=1) < ln * k / 2 - 1.5)
    W.log["puentes"] = sum(b[0] != cruces.PILA[0] for b in W.bridges); W.log["puentes_mal"] = cruces.check(W)


def ramp(W, q, v, z, i, llano=4.5, cae=6.):
    """Estribo: el terreno sube hasta el tablero y sigue la rasante de la vía, que ya llega a su cota; si la vía no la trae, una rampa de 25 m. Solo toca la vía del puente: otra que pase cerca conserva la suya."""
    c = CELL; R = 30; x0, z0 = np.maximum(((q - R) / c).astype(int), 0); w = (slice(z0, min(W.n, z0 + int(2 * R / c))), slice(x0, min(W.n, x0 + int(2 * R / c)))); Z, X = np.mgrid[w]; d = np.stack([X * c - q[0], Z * c - q[1]], -1); t = np.abs(d @ v); s = np.abs(d @ np.array([-v[1], v[0]])); f = (1 - smooth01((s - llano) / cae)) * (1 - smooth01((t - 3.5) / 20)); H = W.H[w]
    xz = np.c_[X.ravel(), Z.ravel()] * c; cerca = [(i in getattr(L, "x", []), L.p[np.linalg.norm(L.p - q, axis=1) < 60]) for L in W.roads]; dist = lambda m: np.min([cKDTree(p).query(xz)[0] for o, p in cerca if o == m and len(p)] or [np.full(len(xz), 99.)], 0).reshape(H.shape); S = W.sites[i]
    P, Y = [], []
    for L in W.roads:
        if i not in getattr(L, "x", []) or getattr(L, "h", None) is None or len(L.h) != len(L.p): continue
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L.p, axis=0), axis=1))]; x = np.arange(0, l[-1], 1.); p = np.c_[np.interp(x, l, L.p[:, 0]), np.interp(x, l, L.p[:, 1])]; y = np.interp(x, l, np.asarray(L.h, float)); k = np.linalg.norm(p - q, axis=1); m = k < 60.
        if m.any() and abs(y[int(k.argmin())] - z) < .6: P.append(p[m]); Y.append(y[m])
    T = np.full(H.shape, float(z))
    if P: T = np.concatenate(Y)[cKDTree(np.vstack(P)).query(xz)[1]].reshape(H.shape); T = z + (T - z) * smooth01((t - 2.) / 5.)          # pegado al tablero, a ras de él
    f = np.where(dist(True) < dist(False) + 1., f, 0); orilla = 5.7 if S.get("mar") else min(5.7, S["w"] + .7); pega(W, w, np.where(cruces.cauce(W, w) < orilla, H, H + (T - H) * f), "estribo")          # en un arroyo el agua acaba antes, y el estribo empieza donde acaba el agua


def poles(W):
    """Línea de media tensión que une los núcleos siguiendo las vías principales, con vano medido de unos 45 m."""
    r = W.rd; name = "PowerLine_HV_01_pole"; W.cables = []; done = []
    for L in sorted((L for L in W.roads if L.main and L.kind in ("asfalto", "tierra")), key=lambda q: -len(q.p)):
        if len(L.p) < 40: continue
        t = tangents(L.p); g = float(r.choice([-1, 1])); o0 = W.site.half(L); hubs = np.array([q["p"] for q in W.nuclei]); rad = np.array([q["r"] for q in W.nuclei]) * 1.25; prev = None; i = int(r.integers(2, 6))
        while i < len(L.p):
            q = None
            for di in (0, 1, -1, 2, -2, 3):
                k = min(max(i + di, 0), len(L.p) - 1); inn = (np.linalg.norm(hubs - L.p[k], axis=1) < rad).any(); p = L.p[k] + np.array([t[k][1], -t[k][0]]) * g * (o0 + (.62 if inn else 5.2 + r.uniform(0, 1.2)))
                if ((p > 4) & (p < W.cfg.size - 4)).all() and W.site.ok(name, *p, ang(t[k]), road=.35) is not None and near(W.H, p)[0] > 1.2 and near(W.river_d, p)[0] > 5 and (not done or np.min(np.linalg.norm(np.array(done) - p, axis=1)) > 20): q = p; break
            if q is not None:
                done.append(q); y = ang(t[k]); W.site.spot("Tendido", name, *q, y, road=.3, tilt=False)
                if prev is not None and np.linalg.norm(q - prev[0]) < 75: W.cables.append((prev, (q, y)))
                prev = (q, y)
            i += int(np.clip(round(r.normal(45, 4) / 5), 7, 11))
    W.log["postes"] = len(done)


def wayleave(W):
    """Calle despejada bajo la línea eléctrica."""
    H_ = [a + (b - a) * u for a, b, _, m in getattr(W, "hilos", []) if m == "alta" for u in np.arange(0., 1., 4. / max(np.linalg.norm(b - a), 4.))]
    if H_: K = cKDTree(np.array(H_)); Q = W.items["Árboles"]; d = K.query(np.array([(q[1], q[2]) for q in Q]).reshape(-1, 2))[0]; W.items["Árboles"] = [q for q, e in zip(Q, d) if e > 9.5 or e > 3. and q[0][-2:] in ("0s", "_0", "1s", "1f")]          # la calle de una línea de alta es un tajo en el monte
    if not W.cables: return
    S = cKDTree(np.array([a[0] + (b[0] - a[0]) * u for a, b in W.cables for u in np.linspace(0, 1, 12)])); Q = W.items["Árboles"]; d = S.query(np.array([(q[1], q[2]) for q in Q]))[0]; W.items["Árboles"] = [q for q, e in zip(Q, d) if e > 3.4 or q[0][-2:] in ("0s", "_0", "1s", "1f")]


def barriers(W):
    """Quitamiedos y mojones donde la carretera va junto a un desnivel."""
    r = W.rd; name = "CrashBarrier_01_8m_V1"; b = box(name); ln = b[3] - b[0]
    for L in W.roads:
        if L.kind != "asfalto": continue
        t = tangents(L.p); z = bil(W.H, L.p)
        for g in (-1, 1):
            nn = np.c_[t[:, 1], -t[:, 0]] * g; drop = z - bil(W.H, L.p + nn * 14); m = nd.binary_closing(nd.gaussian_filter1d(drop, 2) > 3.4, iterations=2) & (near(W.keep_d, L.p) > 14); lab, k = nd.label(m)
            for s in range(1, k + 1):
                i = np.nonzero(lab == s)[0]
                if len(i) < 6: continue
                q = L.p[i] + nn[i] * 4.75; from .core import resample; q = resample(q, ln + .06); v = np.diff(q, axis=0); 
                for a, u in zip(q, v):
                    u = u / max(np.linalg.norm(u), 1e-6); mid = a + u * ln / 2; to = -nn[i[np.argmin(np.linalg.norm(L.p[i] - mid, axis=1))]]; fwd = np.array([-u[1], u[0]]); st, d = (a, u) if fwd @ to > 0 else (a + u * ln, -u); yaw = np.degrees(np.arctan2(-d[1], d[0])); f = W.site.ok(name, *st, yaw, road=.12, slope=60)
                    if f is None: continue
                    f2 = f.copy(); f2[5] = 2.6          # donde ya hay pretil, muro o cerca al lado, sobra
                    if len(W.site.sol.hits(f2, (2,), -77)): continue
                    e = bil(W.H, np.array([st, st + d * ln])); W.add("Infraestructura", name, *st, yaw, roll=-np.degrees(np.arctan2(e[1] - e[0], ln)), tag="quitamiedos"); W.site.sol.add(f, 2, -77)
    for L in W.roads:
        if L.kind == "asfalto":
            for k in range(6, len(L.p) - 6, 10):
                if near(W.keep_d, L.p[k])[0] > 25 and r.random() < .55: [side_put(W, "StoneVergePost_01", L, k, g, 4.3, "tráfico") for g in (-1, 1)]
