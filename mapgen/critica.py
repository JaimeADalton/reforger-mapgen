"""La vara de medir de lo militar: la misma para las instalaciones de referencia y para las que se generan.

analysis/composicion.py la pasa por los 508 emplazamientos de los mapas de referencia y guarda solo percentiles (data/composicion.json);
aquí se pasa a cada proyecto antes de aceptarlo. Se levantan varios, se descarta lo que rompe una ley y se queda el que mejor cae en los
márgenes de lo hecho a mano sin parecerse a los que ya hay en el mapa.

Una pieza es (nombre, x, z, rumbo, escala, caja)."""
import json
import re
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as nd

MURO = re.compile(r"BigHBarrier|HBarrier|[Hh]esco|fort_rampart|CNCBlock_T|ConcreteWall|NetFence|Sandbag_01_wall|Sandbag_01_long|SandbagWall|Hesco|ConcreteCarrier|MetalFence|Sandbag_01_round|Sandbag_01_corner|Sandbag_01_end|^Barrier\d|militarywall|BrickWall|StoneWall|RetainingWall|CrashBarrier|WoodenWall|WoodenFence|TinWall|PoleFence|PipeRailing|Trench|SilageWall|(Inner|Outer)Wall|^Wall_|ConcretePanel_01_[A-D]|_trench|Wall_ATC", re.I)
CUERPO = re.compile(r"Tent|Barrack|House|Garage|Shelter|CanvasCover|CamoNet|Container|Hangar|Shed|Building|Cabin|Bunker|Tower|nest|Hall|Workshop|Storage", re.I)
FUERA = re.compile(r"^(b_|t_|g_|p_)|Rock|Cliff|Stone_|Boulder|Decal|Bush|Tree|Grass|Terrain|Light_?Point|Probe|Sound|Road|Asphalt", re.I)
R = .25          # m por celda
VERDE = re.compile(r"^(b_|p_|g_|t_|T_)|Bush|Grass|Fern")
CALCA = re.compile(r"[Dd]ecal|Litter|Garbage|Puddle|TirePrint|_dirt|Posters|Leaves|Debris")
ROCA = re.compile(r"Rock|Cliff|Stone_|Boulder|Granite")
FAMILIA = [(k, re.compile(v)) for k, v in (("muro", MURO.pattern), ("tienda", r"^Tent|_Tent|Barrack"), ("cobertizo", r"Shelter|CanvasCover|CamoNet|Shed"), ("puesto", r"[Bb]unker|nest|Tower|Guard|Sandbag"), ("edificio", r"House|Garage|Hangar|Building|Hall|Workshop"), ("cajas", r"Crate|EquipmentBox|AmmoBox|MarsBox|Cardboard|_Box|^Box"), ("palés", r"Pallet"), ("bidones", r"Barrel|Jerrycan|Fuel"), ("contenedor", r"Container|SupplyS"), ("neumáticos", r"Tire"), ("mesa y asiento", r"Table|Chair|Bench|Cot|Desk"), ("máquina", r"Generator|Tank|Trailer|Kitchen|Compressor"), ("radio y luz", r"Antenna|Radio|Lamp|Light|Lantern|Cable"), ("obstáculo", r"Barb|ConeTraffic|Hedgehog|RoadBlock|CNCBlock$|Gate|KnifeRest|Obstacle|Dragon"), ("vehículo", r"wreck|M998|M923|Ural|UAZ|BTR|BMP|BRDM|M151|M113|Mi8|UH1"), ("señal y bandera", r"Sign|Flag|Notice"), ("suelo", r"Duckboard|Matting|Pavement|Helipad|HeliPad|Platform"), ("basura", r"Garbage|Trash|Rubbish|Litter|Bottle|Junk|Ashtray|SodaCan|Canister"), ("aseo", r"Toilet|Latrine|Shower|Sink|Urinal|Faucet"), ("obra", r"Plank|BrickPile|Panel_01_stack|Pipe_01|SandPile|Material|Wheelbarrow|Mixer|Ladder|Debris|DirtPile|DirtCover|Bucket|ToolBox|Welder|Workbench"), ("enseres", r"FileOffice|Shelf|Rack|Cabinet|Bed_|Blanket|Notebook|Suitcase|Bags|Sofa|Cupboard|Guitar|Clothes|Carpet|Heater|Typewriter|Map"), ("arma", r"^Rifle|^Handgun|^MG_|Tripod|Mortar"), ("escalón y bordillo", r"Stairs|Kerb|Doorstep|Entry_"), ("leña y fuego", r"Wood(Pile|Log|Kind|Hold)|Fireplace|Firewood"), ("roca", r"Granite"))]
familia = lambda n: next((k for k, x in FAMILIA if x.search(n)), "otro")


def caja(q):
    n, x, z, y, s, b = q; a = np.radians(y); u, v = np.array([np.cos(a), -np.sin(a)]), np.array([np.sin(a), np.cos(a)]); return np.array([[x, z] + (u * p + v * w) * s for p, w in ((b[0], b[2]), (b[3], b[2]), (b[3], b[5]), (b[0], b[5]))])


def mide(Q, casco, dy=None, cota=None):
    """Q: piezas (nombre, x, z, rumbo, escala, caja). dy: altura de cada una sobre el suelo. cota: función que da la altura del terreno."""
    T0 = Q; C = np.asarray(casco, float); o = {}; cen = C.mean(0); dy = np.zeros(len(Q)) if dy is None else np.asarray(dy); lo = C.min(0) - 8; n = np.ceil((C.max(0) + 8 - lo) / R).astype(int)[::-1]; px = lambda p: np.rint((np.asarray(p) - lo) / R * 16).astype(np.int32); Z = lambda: np.zeros(n, np.uint8)
    if n.max() > 4000: return None
    D = Z(); cv2.fillPoly(D, [px(C)], 1, cv2.LINE_8, 4); D = D > 0; A2 = max(float(D.sum()) * R * R, 20.); at = lambda A, p: float(A[tuple(np.clip(((p - lo) / R).astype(int), 0, n[::-1] - 1)[::-1])]); fuera = nd.distance_transform_edt(~D) * R; V = [(q, d) for q, d in zip(Q, dy) if at(fuera, np.array(q[1:3])) < 3]; o["verde_100m2"] = [sum(bool(VERDE.search(q[0])) for q, _ in V) / A2 * 100]; o["suelo_100m2"] = [sum(bool(CALCA.search(q[0])) for q, _ in V) / A2 * 100]; o["roca_100m2"] = [sum(bool(ROCA.search(q[0])) for q, _ in V) / A2 * 100]
    P = [(q, d) for q, d in V if not FUERA.search(q[0]) and q[5] is not None and q[5][4] - q[5][1] > .15]
    if len(P) < 3: return None
    M, B, T, K_ = Z(), Z(), Z(), Z(); muro, cuerpo, menudo = [], [], []
    for q, d in P:
        p = caja(q); t = muro if MURO.search(q[0]) else cuerpo if CUERPO.search(q[0]) or np.prod(np.ptp(p, 0)) > 14 else menudo; t.append((q, p, d))
        if q[5][4] > .25: cv2.fillPoly(T, [px(p)], 1, cv2.LINE_8, 4)
        if t is not menudo: cv2.fillPoly(M if t is muro else B, [px(p)], 1, cv2.LINE_8, 4)
    F = [familia(q[0]) for q, _ in P]; N = [q[0] for q, _ in P]; ef = lambda L: float(np.exp(-sum(c / len(L) * np.log(c / len(L)) for c in np.unique(L, return_counts=True)[1])))
    # variedad y coherencia
    o["piezas_100m2"] = [len(P) / A2 * 100]; o["modelos"] = [len(set(N))]; o["modelos_efectivos"] = [ef(N)]; o["familias_efectivas"] = [ef(F)]; o["más_repetido"] = [max(np.unique(N, return_counts=True)[1]) / len(N)]; o["modelos_por_familia"] = [ef([a for a, f in zip(N, F) if f == k]) for k in sorted(set(F)) if F.count(k) >= 4]; o["apilado"] = [float(np.mean([d > .35 for _, _, d in menudo]))] if menudo else []
    dm, db, di = (nd.distance_transform_edt(M == 0) * R if muro else np.full(M.shape, 99.)), (nd.distance_transform_edt(B == 0) * R if cuerpo else np.full(M.shape, 99.)), nd.distance_transform_edt(D) * R; ds = np.minimum(dm, db); lib = nd.distance_transform_edt((T == 0) & D) * R; borde = lambda A, p: min(at(A, e) for e in np.vstack([p, (p + np.roll(p, -1, 0)) / 2])); den = lambda p: at(di, p.mean(0)) > 0
    # reparto: apoyo, recintos, lados cerrados
    if cuerpo and muro: o["cuerpo_a_muro"] = [borde(dm, p) for _, p, _ in cuerpo if den(p)]
    o["menudo_a_soporte"] = [borde(ds, p) for _, p, _ in menudo if den(p)]; L = nd.distance_transform_edt((M == 0) & (B == 0) & (nd.distance_transform_edt(~D) * R < 4)) * R > 2.2; lab, k = nd.label(L); a = nd.sum(L, lab, range(1, k + 1)) * R * R if k else np.zeros(0); a = a[a > 8]; o["recintos_1000m2"] = [len(a) / A2 * 1000]; o["recinto_mayor"] = [float(a.max() / a.sum())] if len(a) else []
    o["lados"] = [sum(any(at(dm, (p[i] + p[(i + 1) % 4]) / 2 + d * t) < .4 or t > .8 and at(db, (p[i] + p[(i + 1) % 4]) / 2 + d * t) < .3 for t in np.arange(.2, 6, .4)) for i in range(4) for d in [((p[i] + p[(i + 1) % 4]) / 2 - p.mean(0)) / max(np.linalg.norm((p[i] + p[(i + 1) % 4]) / 2 - p.mean(0)), 1e-6)]) for _, p, _ in cuerpo]
    # lleno y vacío
    o["ocupado"] = [float((T > 0)[D].mean())]; o["patio"] = [float(lib.max() * 2)]; o["patio_rel"] = [float(lib.max() * 2 / np.sqrt(A2))]; q8 = cv2.resize(((T > 0) & D).astype(np.float32), None, fx=R / 8, fy=R / 8, interpolation=cv2.INTER_AREA); w8 = cv2.resize(D.astype(np.float32), None, fx=R / 8, fy=R / 8, interpolation=cv2.INTER_AREA); v = q8[w8 > .6]
    if len(v) > 5: o["contraste"] = [float(np.percentile(v, 90) - np.percentile(v, 20))]; o["teselas_vacías"] = [float((v < .03).mean())]
    for nm, a, b in (("junto_al_muro", 0, 4), ("a_media", 4, 10), ("lejos", 10, 99)):
        z = D & (M == 0) & (dm > a) & (dm <= b)
        if muro and z.sum() > 300: o["ocupa_" + nm] = [float((T > 0)[z].mean())]
    # muros: interior, continuidad, giros, cabos
    if muro:
        o["muro_interior"] = [float(((M > 0) & (di > 7)).sum() / max((M > 0)[D | (di > 0)].sum(), 1))]; e_ = []; c_ = []; m_ = np.array([p.mean(0) for _, p, _ in muro]); r_ = nd.distance_transform_edt(M == 0)
        r = np.array([p for _, p, _ in muro]); s0, s1 = np.linalg.norm(r[:, 1] - r[:, 0], axis=1), np.linalg.norm(r[:, 3] - r[:, 0], axis=1); f0, f1 = (r[:, 1] - r[:, 0]) / np.maximum(s0, 1e-6)[:, None], (r[:, 3] - r[:, 0]) / np.maximum(s1, 1e-6)[:, None]; r = r[:, 0]
        for i, (q, p, _) in enumerate(muro):
            e = np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[2] - p[1]); k = 0 if e[0] >= e[1] else 1; u = (p[k + 1] - p[k]) / max(max(e), 1e-6)
            for x in ((p[k] + p[(k + 3) % 4]) / 2, (p[k + 1] + p[(k + 2) % 4]) / 2):
                j = np.linalg.norm(m_ - x, axis=1) < 14; j[i] = False; v = x - r[j]; m = float(np.linalg.norm(np.clip((v * f0[j]).sum(1), 0, s0[j])[:, None] * f0[j] + np.clip((v * f1[j]).sum(1), 0, s1[j])[:, None] * f1[j] - v, axis=1).min()) if j.any() else np.inf
                e_.append(m); c_.append(float(m > .6 and at(db, x) > 1.2))
            j = np.argsort(np.linalg.norm(m_ - p.mean(0), axis=1))[1:3]
            for h in j:
                if np.linalg.norm(m_[h] - p.mean(0)) < 9: g = abs((muro[h][0][3] - q[3]) % 180); o.setdefault("giro_muros", []).append(min(g, 180 - g))
        o["luz_muro"] = [v for v in e_ if v < 3]; o["cabos_sueltos"] = [float(np.mean(c_))]; o["muros_distintos"] = [ef([q[0] for q, _, _ in muro])]; am = np.array([q[3] for q, _, _ in muro])
        o["giro_con_muro"] = [min(a, 90 - a) for q, p, _ in cuerpo for a in [abs((q[3] - am[np.argmin(np.linalg.norm(m_ - p.mean(0), axis=1))]) % 90)]]
    # menudo: cómo se agrupa y cómo gira
    if len(menudo) > 2:
        x = np.array([p.mean(0) for _, p, _ in menudo]); dd = np.linalg.norm(x[:, None] - x[None], axis=2); from_ = nd; g = np.arange(len(x))
        for i, j in zip(*np.nonzero((dd < 2.4) & (dd > 0))): a, b = g[i], g[j]; g[g == b] = a if a != b else b
        G = [np.nonzero(g == k)[0] for k in np.unique(g)]; o["corro_piezas"] = [len(k) for k in G]; o["corro_modelos"] = [len({menudo[i][0][0] for i in k}) for k in G if len(k) > 1]; o["corros_100m2"] = [sum(len(k) > 1 for k in G) / A2 * 100]; o["sueltos"] = [float(np.mean([len(k) == 1 and at(ds, x[k[0]]) > 2.5 for k in G]))]
        s = [(p.mean(0), q[3]) for q, p, _ in muro + cuerpo]
        if s: sc, sa = np.array([a for a, _ in s]), np.array([a for _, a in s]); o["giro_menudo"] = [min(a, 90 - a) for q, p, _ in menudo for a in [abs((q[3] - sa[np.argmin(np.linalg.norm(sc - p.mean(0), axis=1))]) % 90)]]
    # geometría
    hull = cv2.convexHull(np.concatenate([p for _, p, _ in muro + cuerpo] or [C]).astype(np.float32))[:, 0]; w, h = cv2.minAreaRect(hull)[1]; o["área"] = [A2]; o["alargado"] = [max(w, h) / max(min(w, h), 1.)]; S_ = cv2.morphologyEx(((M > 0) | (B > 0)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((33, 33), np.uint8)); o["macizo"] = [float(nd.binary_fill_holes(S_).sum() * R * R / max(cv2.contourArea(hull), 1.))]
    # relieve
    if cota is not None:
        ij = np.argwhere(D)[:: max(1, int(D.sum() // 900))]; X = ij[:, ::-1] * R + lo; h = cota(X); A = np.c_[X - cen, np.ones(len(X))]; s, *_ = np.linalg.lstsq(A, h, rcond=None); o["pendiente"] = [float(np.hypot(*s[:2]))]; o["ondulado"] = [float(np.abs(h - A @ s).max())]; a = np.linspace(0, 2 * np.pi, 48, False); u = np.c_[np.cos(a), np.sin(a)]; r = [next((t for t in np.arange(1, 200, 1.) if at(D, cen + v * t) == 0), 30) for v in u]; b0 = cota(cen + u * np.array(r)[:, None]); b1 = cota(cen + u * (np.array(r) + 18.)[:, None]); o["caída_fuera"] = [float(np.median(b0 - b1))]; o["caída_máx"] = [float(np.percentile(b0 - b1, 90))]; o["sube_detrás"] = [float(np.percentile(b1 - b0, 90))]
    o["_fam"] = {k: F.count(k) for k in sorted(set(F))}; o["_vec"] = vecinos(P); return o


def vecinos(P):
    """Qué familia tiene cada familia a menos de tres metros: la gramática de lo que va con qué."""
    X = np.array([caja(q).mean(0) for q, _ in P]); F = [familia(q[0]) for q, _ in P]; d = np.linalg.norm(X[:, None] - X[None], axis=2); np.fill_diagonal(d, 99); o = {}
    for i, f in enumerate(F):
        for g in sorted({F[j] for j in np.nonzero(d[i] < 3.2)[0]}): o[(f, g)] = o.get((f, g), 0) + 1
    return o


# ---------------------------------------------------------------- juicio
_B = {}


def bandas():
    if not _B: _B.update(json.load(open(Path(__file__).parent / "data" / "composicion.json", encoding="utf8")))
    return _B


# peso de cada medida en la nota y qué lado preocupa: -1 quedarse corto, 1 pasarse, 0 ambos
PESO = {"piezas_100m2": (1., 0), "modelos_efectivos": (.5, -1), "más_repetido": (.8, 1), "apilado": (.4, -1), "cuerpo_a_muro": (1., 1), "menudo_a_soporte": (1.6, 1), "ocupado": (1.2, 0), "patio_rel": (1.2, -1), "contraste": (.6, -1), "muro_interior": (1., 0), "luz_muro": (2., 1), "cabos_sueltos": (1.2, 1), "giro_con_muro": (1., 1), "sueltos": (1.8, 1), "giro_menudo": (.4, 1), "corros_100m2": (.5, 0), "muros_distintos": (.4, 0)}


def nota(o, tipo):
    """Cuánto se sale de los márgenes de las referencias. 0 es estar en el centro del montón; 1 en una medida es pasarse de su percentil 90 en medio recorrido."""
    D, t = {}, 0.
    for k, (w, lado) in PESO.items():
        q = bandas()["medidas"].get(k, {}).get(tipo)
        if not q or not o.get(k): continue
        v = float(np.median(o[k])); p10, p25, p50, p75, p90 = q[1:]; a = max(p90 - p50, .08 * abs(p50) + .02); b = max(p50 - p10, .08 * abs(p50) + .02); e = max((v - p75) / a, 0.) if v > p50 and lado >= 0 else max((p25 - v) / b, 0.) if v < p50 and lado <= 0 else 0.
        if e > 0: D[k] = round(min(e, 4.) * w, 2); t += min(e, 4.) * w
    return t, D


def de_obra(O, casco):
    """Las medidas de una obra dibujada."""
    from .obra import box
    Q = [(n, x, z, y, s, box(n)) for n, x, z, y, s, o in O.Q]; return mide(Q, casco, [o["dy"] for *_, o in O.Q])


def huella(o):
    """Rasgos que distinguen un sitio de otro a ojo: con ellos se evita repetir la misma base en el mapa."""
    f = lambda k, d=0.: float(np.median(o[k])) if o.get(k) else d; return np.array([np.log(f("área", 100.)) * .8, f("alargado", 1.), f("ocupado") * 3, f("patio_rel") * 3, f("muro_interior") * 3, f("macizo", 1.) * 2])
