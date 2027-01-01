"""Exporta el mundo como addon nativo de Enfusion: terreno en sus formatos binarios, capas de entidades de texto, mundo base,
mundo de Game Master y cabecera de misión. Solo se citan prefabs y materiales del juego base."""
import hashlib
import re
import struct
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as nd

from . import dds, encuentros, militar, rocas, suelos, tactico, tapiz
from .core import CELL, NATURALES, bil, catalog, near, pf, resample, rng, tangents
from .site import REAL
from .solid import baja

HS, H0 = .03125, -204.78125
BASE = "58D0FB3206B6F859"
FIRME = {  # firme → prefab del generador, su guid, id de RoadEntity y anchura real
    "asfalto": ("Prefabs/WEGenerators/Roads/Asphalt/RG_Road_Asphalt_E_02.et", None, 8.), "tierra": ("Prefabs/WEGenerators/Roads/Dirt/RG_Road_Dirt_01.et", None, 4.), "pista forestal": ("Prefabs/WEGenerators/Roads/Dirt/RG_Road_Forest_01.et", None, 4.5), "calle": ("Prefabs/WEGenerators/Roads/Dirt/RG_Road_Dirt_02.et", None, 4.5),
    "adoquín": ("Prefabs/WEGenerators/Roads/Cobblestone/RG_Road_Cobblestone_01.et", None, 4.6), "sendero": ("Prefabs/WEGenerators/Roads/Dirt/RG_TrailDirt_01.et", None, 1.75), "zahorra": ("Prefabs/WEGenerators/Roads/Dirt/RG_TrailGravel_01.et", None, 1.9), "empedrado": ("Prefabs/WEGenerators/Roads/Concrete/RG_Path_Concrete_USSR_01.et", None, 2.25)}
CONF = {"ENT": "ENTResourceClass", "CONF": "CONFResourceClass"}


class Ids:
    """GUID reproducibles: el mismo mapa produce siempre los mismos identificadores."""
    def __init__(self, seed): self.s, self.n = seed, 0
    def of(self, path): return hashlib.sha256(f"{self.s}/{path}".encode()).hexdigest()[:16].upper()
    def new(self): self.n += 1; return self.of(f"#{self.n}")


def fnum(v): s = f"{v:.3f}".rstrip("0").rstrip("."); return "0" if s in ("-0", "") else s


def meta(guid, path, cls):
    return f'MetaFileClass {{\n Name "{{{guid}}}{path}"\n Configurations {{\n  {cls} PC {{\n  }}\n' + "".join(f"  {cls} {p} : PC {{\n  }}\n" for p in ("XBOX_ONE", "XBOX_SERIES", "PS4", "PS5", "HEADLESS")) + " }\n}"


def terr_meta(guid, path, tiles):
    P = {"PC": ("A59F335F96C4442F", "835E083C88C3D9C3", "CBA1266690ABD336"), "XBOX_ONE": ("9843D16A29542D5A", "6C5EFFA712A52100", "F67DC4532F3BBA43"), "XBOX_SERIES": ("2071F9D39E062268", "90ADE65A903F3042", "4E4FECEA9869B571"), "PS4": ("4C431036F57D4D58", "6F6E5A1432381FD2", "227D050FF312DA41"), "PS5": ("BA3AFE83BEFD6794", "5CEA2418C9F889F8", "D404EBBAB892F08D"), "HEADLESS": ("3B38AD285230D19F", "EAB38BDFD096C0A6", "5506B811545F4686")}
    o = f'MetaFileClass {{\n Name "{{{guid}}}{path}"\n Configurations {{\n'; ids = Ids(path)
    for k, g in P.items():
        o += f"  TerrainResourceClass {k}{'' if k == 'PC' else ' : PC'} {{\n" + (f"   BlocksPerTile 4\n   TerrainSurfaceBits 8\n   TilesCount {tiles}\n" if k == "PC" else "")
        for n, t, q in zip(("LayerSource", "NormalSource", "SuperSource"), ("Layer", "Normal", "Super"), g): o += f'   {n} SourceTextureClass "{{{ids.new()}}}" : "{{{q}}}Configs/System/ResourceTypes/{k}/TextureTerrain{t}.conf" {{\n   }}\n'
        o += "  }\n"
    return o + " }\n}"


# ---------------------------------------------------------------- terreno
def form(tag, chunks):
    b = b"".join(t + struct.pack(">I", len(d)) + d for t, d in chunks); return b"FORM" + struct.pack(">I", len(b) + 4) + tag + b


COLOR = {"Crop_Field_01": (100, 89, 71), "Crop_Field_02": (75, 66, 48), "Debris_Rock_01": (72, 71, 59), "Rock_01": (86, 84, 78), "Dirt_01": (52, 50, 36), "Dirt_02": (62, 56, 42), "Dirt_03": (59, 61, 52), "ForestConiferous_01_Base": (36, 28, 20), "ForestConiferous_02": (44, 38, 27), "ForestDeciduous_01_Base": (42, 30, 22), "ForestDeciduous_02": (42, 30, 22), "ForestPine_01_Base": (48, 38, 27), "Grass_01": (64, 70, 46), "Grass_02": (62, 69, 45), "Grass_03": (70, 71, 49), "Pebbles_01": (84, 80, 70), "Pebbles_02": (75, 71, 62), "BeachGrass_01": (80, 78, 56), "SeaBed_01": (58, 62, 54), "Concrete_01": (92, 90, 84), "Cobblestone_01_Wave": (74, 71, 66)}
PROCEDURAL = ("Grass_", "MountainGrass", "BeachGrass", "Crop_Field", "Heather_01"); _G25 = (np.arange(25) * 2.56).astype(int)          # materiales que levantan hierba o cereal en tres dimensiones
VELLO = {"Grass_01": 12., "Grass_02": 36., "Grass_03": 44., "MountainGrass_01": 90., "BeachGrass_01": 63., "Crop_Field_01": 76., "Heather_01": 60.}          # medido en las normales de los mapas de referencia
_LOD = np.array([[-1.305, .013, .036, .065, .12, .131, .653], [-2.267, .09, .244, .13, -.053, -.079, -.255], [-1.387, .013, .177, .18, -.028, -.071, -.228], [-.77, -.002, .085, .132, .037, -.055, -.191], [-.339, .009, .014, .057, .046, -.015, -.115]])


def berr(h):
    """Cotas y errores de detalle de un bloque de 33×33 vértices; los cinco errores siguen un ajuste hecho sobre teselas reales."""
    d = max(np.abs(np.diff(h, axis=0)).max(), np.abs(np.diff(h, axis=1)).max()); f = [max(np.abs(np.diff(h[::s, ::s], 2, axis=a)).max() / 2 for a in (0, 1)) for s in (1, 2, 4, 8, 16)] + [h.std()]; e = np.exp(_LOD @ np.r_[1, np.log(np.array(f) + .5)]); return struct.pack("<9f", h.min(), h.max(), d, *e, h.mean() / 32)


def vegetacion(W, A, w, put, ids):
    """Emite variantes solo para los bloques que dejarían al motor sin margen."""
    names = list(W.surf)
    mascara = sum(W.surf_keep[n].astype(np.int64) << i for i, n in enumerate(names))
    ajustes, antes, despues = tapiz.limita_matas(mascara, names)
    alternos, cambios = {}, []
    for i, nombre in enumerate(names):
        bloques = np.argwhere(tapiz.bits(ajustes, i))
        if not len(bloques):
            continue
        ruta = f"{w}/Suelos/{nombre}_SinMatas.emat"
        if nombre in suelos.PROPIOS:
            material = suelos.emat(nombre)
        else:
            base = suelos.oficiales()["suelos"][nombre]
            material = "TerrainMaterial {\n" + "".join(f" {k} {v}\n" for k,v in base.items() if k != "clase") + "}\n"
        put(A / ruta, re.sub(r"(?m)^[ \t]*ClutterConfig .*\n", "", material))
        put(A / (ruta + ".meta"), meta(ids.of(ruta), ruta, "EMATResourceClass"))
        alternos[i] = f"{{{ids.of(ruta)}}}{ruta}"
        cambios.append({"material": nombre, "bloques_xz": bloques[:, ::-1].tolist()})
    W.log["vegetacion"] = {"maximo_previo": int(antes.max()), "maximo": int(despues.max()),
                           "bloques_al_limite": int((antes >= 32).sum()), "ajustes": cambios}
    return ajustes, alternos


def codifica_alturas(H):
    """Cotas de la malla de terreno tal como se escriben en el bloque HGHT."""
    return np.rint((H.astype(np.float64) - H0) / HS).clip(0, 65535).astype(np.uint16)


def terrain(W, d, name, say, variantes=None):
    """Escribe .terr y, por tesela de 256 m, alturas, materiales, capas, normales y superTextura."""
    bajo = {}
    if W.cfg.limpiar_tableros:
        from . import tableros
        bajo = tableros.hierba(W)
    n = W.n - 1; T = n // 128; mats = ["{E755137CEA663544}system/terrain/default.emat"] + [W.mats[k] if k in W.mats else catalog()["superficies"][k] for k in W.surf]; names = list(W.surf); D = d / ".Data"; E = d / ".EditorData"; D.mkdir(parents=True, exist_ok=True); E.mkdir(exist_ok=True)
    alternos = {}
    if variantes:
        ajustes, materiales = variantes
        for k, ruta in materiales.items():
            alternos[k] = len(mats)
            mats.append(ruta)
    tope = min(max(int(W.cfg.suelos), 1), 7); fino = tope > 5; G = 31 if fino else 255; m = struct.pack("<H", 5 if fino else 8) + b"".join(struct.pack("<I", len(q.encode()) + 1) + q.encode() + b"\0" for q in mats)
    (d / f"{name}.terr").write_bytes(form(b"TERR", [(b"VERS", struct.pack("<I", 9)), (b"HEAD", struct.pack("<4I3fI", n + 1, n + 1, 33, 4, CELL, HS, H0, 9)), (b"TEXS", struct.pack("<3H", 256, 256, 256)), (b"MATS", m), (b"GRAS", struct.pack("<fH", 2.56, 25))]))
    (E / f"{name}.bterr").write_bytes(b"FORM" + struct.pack(">I", 52) + b"EDTR" + b"VERS" + struct.pack(">I", 4) + struct.pack("<I", 8) + b"HEAD" + struct.pack(">I", 28) + struct.pack("<4If2I", n + 1, n + 1, 0, 0, CELL, 0, 0))
    raw = codifica_alturas(W.H); Hq = raw * HS + H0; gz, gx = np.gradient(Hq, CELL); ny = 1 / np.sqrt(1 + gx ** 2 + gz ** 2); NX, NZ = -gx * ny, -gz * ny; A = [W.surf[k] for k in names]; C = np.array([suelos.color(k) or COLOR.get(k.replace("_aut", ""), (66, 68, 48)) for k in names], np.float32); V = np.array([VELLO.get(k.replace("_aut", ""), 0.) for k in names]); PS = np.array([suelos.manda(k) for k in names], np.float32); mott = cv2.resize(nd.gaussian_filter(rng(W.cfg, "tinte").normal(size=(1025, 1025)), 3.), (W.n, W.n)); mott = 1 + .09 * mott / mott.std()
    en = lambda u: (lambda X, Z: lambda a: cv2.remap(np.ascontiguousarray(a, np.float32), X, Z, cv2.INTER_LINEAR))(*np.meshgrid(np.float32(u), np.float32(u))); up, seg, tes = en(tapiz.PUNTOS), en(tapiz.SEGUIDO), en(tapiz.A_SEGUIDO); bad = 0; labra = tapiz.detalle(names, W.cfg); paz = np.clip((W.road_d - W.road_w - .4) / 1.4, 0, 1)          # bajo la calzada el firme sigue entero: lo irregular es la orilla
    for tz in range(T):
        for tx in range(T):
            i = tx + tz * T; s = (slice(tz * 128, tz * 128 + 129), slice(tx * 128, tx * 128 + 129)); h = raw[s]; a = np.stack([up(q[s]) for q in A]); a /= np.maximum(a.sum(0), 1e-6); a = labra(a, tx, tz, up(gx[s]), up(gz[s]), up(paz[s])); lay = np.zeros((256, 256, 6 if fino else 4), np.uint8); L = b""; GR = b""; TM = b""; col = np.zeros((256, 256, 3), np.float32); fz = np.zeros((256, 256), np.float32)
            for b in range(16):
                bz, bx = b // 4, b % 4; w = (slice(bz * 64, bz * 64 + 64), slice(bx * 64, bx * 64 + 64)); gb = tz * 4 + bz, tx * 4 + bx; q = a[:, w[0], w[1]]; keep = np.array([W.surf_keep[k][min(gb[0], T * 4 - 1), min(gb[1], T * 4 - 1)] for k in names]); q = q * keep[:, None, None]; tot = q.sum((1, 2)); use = np.nonzero(tot > .4)[0]
                if not len(use): use = np.array([int(np.argmax(a[:, w[0], w[1]].sum((1, 2))))]); q[use[0]] = 255; bad += 1
                if len(use) > tope: use = np.sort(use[np.argsort(-tot[use])[:tope]])
                q = q[use]; q = q / np.maximum(q.sum(0), 1e-6); q[(q < .055) & (q < q.max(0))] = 0; q = q / np.maximum(q.sum(0), 1e-6);          # un resto del 2 % ya hace brotar hierba en el asfalto
                q[:, q.sum(0) < .5] = 0; v = np.rint(q * G).astype(int); k = q.argmax(0); np.put_along_axis(v, k[None], np.take_along_axis(v, k[None], 0) + G - v.sum(0), 0)          # lo que falta por redondeo, al que más pesa: así los dos bloques de un borde dicen lo mismo aunque no lleven los mismos suelos
                viv = v.any((1, 2)); use, v = use[viv], v[viv]          # el que no llega a asomar en ningún téxel no se apunta: solo costaría dibujarlo
                for c in range(1, len(use)): lay[w[0], w[1], c - 1] = v[c]
                g_ = 0
                for c, k in enumerate(use):                    # rejilla de hierba procedural: un bit por material del bloque en cada celda de 2,56 m
                    if (names[k].startswith(PROCEDURAL) if names[k] not in suelos.PROPIOS else suelos.hierba(names[k])): t = nd.maximum_filter(v[c] * (255 // G), 3); t = np.maximum.reduceat(np.maximum.reduceat(t, _G25, 0), _G25, 1); g_ = g_ | ((t > 13).astype(np.uint8) << c)
                if gb in bajo and np.any(g_):
                    g_[bajo[gb]] = 0
                if np.any(g_): GR += struct.pack("<2HB", gb[1], gb[0], int(np.bitwise_or.reduce(g_.ravel()))) + g_.astype(np.uint8).tobytes()
                ids = (use + 1).astype("<u2")
                if alternos and ajustes[gb]:
                    for j, k in enumerate(use):
                        if (ajustes[gb] >> k) & 1: ids[j] = alternos[k]
                L += struct.pack("<IH", gb[1] + gb[0] * T * 4, len(use)) + ids.tobytes(); dom = v.argmax(0); vp = np.stack([nd.maximum_filter(x_, 3) if PS[k_] > 1 else x_ for x_, k_ in zip(v, use)]) * PS[use][:, None, None]; col[w] = np.einsum("czx,ck->zxk", vp / np.maximum(vp.sum(0), 1e-6), C[use]); fz[w] = np.einsum("czx,c->zx", v / G, V[use]); hd = struct.pack("<3H", gb[1], gb[0], len(use)) + ids.tobytes()
                if len(use) > 1: nb = max(1, int(np.ceil(np.log2(len(use))))); bits = ((dom.ravel()[:, None] >> np.arange(nb)) & 1).astype(np.uint8).ravel(); hd += struct.pack("<3HI", 0, 0x4000, 1, 4096) + np.packbits(bits, bitorder="little").tobytes()
                TM += b"BMAT" + struct.pack(">I", len(hd)) + hd
            B = b"".join(berr(h[(b // 4) * 32:(b // 4) * 32 + 33, (b % 4) * 32:(b % 4) * 32 + 33].astype(np.float64)) for b in range(16)); (D / f"{name}_{i}.ttile").write_bytes(form(b"TERR", [(b"VERS", struct.pack("<I", 9)), (b"HGHT", h.astype("<u2").tobytes()), (b"BERR", B), *([(b"GCTD", struct.pack("<H", 626) + GR)] if GR else []), (b"LRS2", L), (b"TMAT", TM)]))
            (D / f"{name}_{i}_layer.edds").write_bytes((dds.capas if fino else dds.rgba)(lay)); nr = np.dstack([seg(NX[s]) * 127.5 + 127.5, seg(NZ[s]) * 127.5 + 127.5, tes(fz)]); (D / f"{name}_{i}_normal.edds").write_bytes(dds.chain(nr, dds.normal, 98)); (D / f"{name}_{i}_supertexture.edds").write_bytes(dds.chain((tes(col) * seg(mott[s])[..., None]).clip(0, 255), dds.bc7, 99))
            f = Hq[s].astype("<f4").tobytes(); (E / f"{name}_{i}.bterr").write_bytes(b"FORM" + struct.pack(">I", len(f) + 24) + b"EDTR" + b"VERS" + struct.pack(">I", 4) + struct.pack("<I", 8) + b"DATA" + struct.pack(">I", len(f)) + f)
    say(f"terreno: {T * T} teselas, {len(names)} materiales, {bad} bloques sin material"); return T * T


# ---------------------------------------------------------------- entidades
def head(n, propias={}):
    e = pf(n)
    if n in propias: return f'{e["cls"]} : "{propias[n]}"', bool(e.get("rel"))
    return f'{e["cls"]} : "{{{e["guid"]}}}{e["path"]}"', bool(e.get("rel"))


def apaga(zona, i="  "):
    """Desactiva el cilindro de servicio, esté en el propio prefab o dentro de una pieza que lleva: cada nivel se abre por su identificador."""
    c, _, k = zona[0].rpartition(":")
    if len(zona) > 3: return f'{i}{{\n{i} {c or "GenericEntity"} {{\n{i}  ID "{k}"\n{apaga(zona[1:], i + "  ")}\n{i} }}\n{i}}}'
    return f'{i}{{\n{i} {c or "GenericEntity"} {{\n{i}  ID "{k}"\n{i}  components {{\n{i}   {zona[2]} "{{{zona[1]}}}" {{\n{i}    Enabled 0\n{i}   }}\n{i}  }}\n{i} }}\n{i}}}'


def group(cls, rows, fija=False, fija_escala=False, zona=None):
    """Bloque $grp: todas las copias de un prefab, con su cota, giro y escala."""
    o = [f"$grp {cls} {{"]
    for x, y, z, p, yaw, r, s in rows:
        o.append(f" {{\n  coords {fnum(x)} {fnum(y)} {fnum(z)}")
        o.append(f"  angles {fnum(p)} {fnum((yaw + 180) % 360 - 180)} {fnum(r)}")          # siempre: si falta, el motor aplica el giro propio del prefab
        if abs(s - 1) > 1e-3 or fija_escala or "Decal" in cls: o.append(f"  scale {fnum(s)}")
        if fija: o.append("  placement none")          # sin esto el motor la recoloca por su cuenta y tira la altura y el giro calculados
        if zona: o.append(apaga(zona))          # la tienda médica cura igual, pero sin el cilindro blanco que tapa la vista en el editor
        o.append(" }")
    o.append("}"); return "\n".join(o)


def layer(W, Q, tilt=None):
    """Texto de una capa a partir de (prefab, x, z, giro, escala, dy, cabeceo, alabeo)."""
    G = {}; F = {}; E = {}; Zo = {}; P = np.array([(q[1], q[2]) for q in Q]); H = bil(W.H, P)
    for q, h in zip(Q, H):
        c, rel = head(q[0], getattr(W, "rocas_", {})); p, r = q[6], q[7]; F[c] = (e_ := pf(q[0])).get("pl", "none") != "none"; k = e_.get("propia"); E[c] = k is not None; Zo[c] = e_.get("zona"); k = 1. if k is None or e_["cat"] in NATURALES or q[0] in getattr(W, "rocas_", {}) else k          # la escala escrita sustituye a la del prefab
        if tilt is not None and not p and not r: p, r = tilt.normal(0, .9, 2)
        G.setdefault(c, []).append((q[1], q[5] if rel else h + q[5], q[2], p, q[3], r, q[4] * k))
    return "\n".join(group(c, v, F[c], E[c], Zo[c]) for c, v in sorted(G.items())) + "\n"


def spline(ids, P, y, body, ind=" "):
    """Entidad de trazado con sus puntos relativos al primero y lo que genera dentro."""
    o = [f"{ind}{{", f"{ind} coords {fnum(P[0][0])} {fnum(y[0])} {fnum(P[0][1])}", f"{ind} Points {{"]; R = [(a[0] - P[0][0], b - y[0], a[1] - P[0][1]) for a, b in zip(P, y)]; pts = lambda i, own=(): "\n".join(f'{i}ShapePoint "{{{own[k] if k < len(own) else ids.new()}}}" {{\n{i} Position {fnum(a)} {fnum(b)} {fnum(c)}\n{i}}}' for k, (a, b, c) in enumerate(R)); o += [pts(ind + "  "), f"{ind} }}", f"{ind} {{", body(pts), f"{ind} }}", f"{ind}}}"]; return "\n".join(o)


def thin(p, tol=.12, far=6):
    """Menos puntos donde el trazado es recto: los generadores interpolan una curva suave."""
    keep = [0]; i = 0
    while i < len(p) - 1:
        j = min(i + far, len(p) - 1)
        while j > i + 1:
            v = p[j] - p[i]; L = np.linalg.norm(v[:2]); d = p[i + 1:j] - p[i]; e = np.abs(d[:, 0] * v[1] - d[:, 1] * v[0]) / max(L, 1e-6); u = (d[:, :2] @ v[:2]) / max(L * L, 1e-9); ez = np.abs(d[:, 2] - u * v[2])
            if e.max() < tol * 2 and ez.max() < tol: break
            j -= 1
        keep.append(j); i = j
    while True:                                                # vanos vecinos parecidos: uno de 30 m junto a otro de 5 riza la curva
        l = np.diff(keep).astype(float); far_ = np.minimum(np.r_[l[1:], np.inf], np.r_[np.inf, l[:-1]]) if len(l) > 1 else l; k = np.nonzero((l > 2.05 * far_) & (l > 1))[0]
        if not len(k): return np.array(keep)
        for i in k[::-1]: keep.insert(i + 1, (keep[i] + keep[i + 1]) // 2)


def curve(X, k=12):
    """Curva que traza el motor por los puntos de control (Catmull-Rom), con k muestras por vano."""
    X = np.vstack([2 * X[0] - X[1], X, 2 * X[-1] - X[-2]]); t = np.linspace(0, 1, k, endpoint=False)[:, None]
    return np.vstack([.5 * (2 * X[i] + (X[i + 1] - X[i - 1]) * t + (2 * X[i - 1] - 5 * X[i] + 4 * X[i + 1] - X[i + 2]) * t ** 2 + (3 * X[i] - X[i - 1] - 3 * X[i + 1] + X[i + 2]) * t ** 3) for i in range(1, len(X) - 2)])


def cabos(P, corto=3.6):
    """Quita el punto pegado a un extremo: tras un paso de 8 m, uno de 2 m hace que la curva del motor se pliegue."""
    while len(P) > 2 and np.linalg.norm(P[1, :2] - P[0, :2]) < corto: P = np.delete(P, 1, 0)
    while len(P) > 2 and np.linalg.norm(P[-2, :2] - P[-1, :2]) < corto: P = np.delete(P, -2, 0)
    return P


def ease(q, half, k=12):
    """Abre las curvas cuyo borde interior se plegaría sobre sí mismo (radio menor que 1,6 semianchos). Mueve decímetros."""
    q = q.copy()
    for _ in range(60):
        if len(q) < 4: return q
        C = curve(q, k); a = np.gradient(C, axis=0); b = np.gradient(a, axis=0); kv = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / np.maximum(np.linalg.norm(a, axis=1) ** 3, 1e-9); kv[:3] = kv[-3:] = 0; bad = np.nonzero(kv * half * 1.6 > 1)[0]
        if not len(bad): return q
        for i in {int(np.clip(np.rint(j / k), 1, len(q) - 2)) for j in bad}: q[i] += ((q[i - 1] + q[i + 1]) / 2 - q[i]) * .2
    return q


def trazos(W, L):
    """Los trozos de la vía tal como se escriben: sus puntos de control."""
    for q in encuentros.visible(L): P = np.c_[q, bil(W.H, q)]; P = cabos(P[thin(P)]); yield ease(P[:, :2], REAL[L.kind])


def ancho(L):
    f = getattr(L, "firme", L.kind); return FIRME.get(f if L.kind != "sendero" or f in ("sendero", "zahorra", "empedrado") else "sendero", FIRME[L.kind])[2]


def pliegues(W, L, avance=.15, k=12):
    """Dónde se pliega sobre sí mismo el borde de la calzada: el de dentro de una curva más cerrada que medio ancho retrocede en vez de avanzar, y el motor dibuja ahí un abanico de triángulos vueltos.
    [(cuánto avanza el borde por cada metro de eje, dónde)], primero lo peor."""
    o = []; w = ancho(L) / 2
    for q in trazos(W, L):
        if len(q) < 3: continue
        C = curve(q, k); t = np.gradient(C, axis=0); t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9; n = np.c_[-t[:, 1], t[:, 0]]; d = np.diff(C, axis=0); l = np.maximum((d ** 2).sum(1), 1e-12); m = np.minimum(*[(np.diff(C + n * w * g, axis=0) * d).sum(1) / l for g in (-1, 1)]); j = int(m.argmin())
        if m[j] < avance: o.append((float(m[j]), C[j]))
    return sorted(o, key=lambda x: x[0])


def roads(W, ids):
    R = catalog()["caminos"]; full = lambda tail: next((p for p in sorted(R, key=lambda p: not p.startswith("Prefabs/")) if p.endswith("/" + tail)), None); o = []; miss = set()
    for L in W.roads:
        f = getattr(L, "firme", L.kind); f = f if L.kind != "sendero" or f in ("sendero", "zahorra", "empedrado") else "sendero"; path, _, w = FIRME.get(f, FIRME[L.kind]); p_ = full(path.rsplit("/", 1)[-1])
        if p_ is None: miss.add(path); path = FIRME[L.kind][0]; p_ = full(path.rsplit("/", 1)[-1])
        e = R[p_]
        for q_ in trazos(W, L):
            P = np.c_[q_, bil(W.H, q_)]; g, rid = e["guid"], e["road_id"]
            body = lambda pts: f'   RoadGeneratorEntity : "{{{g}}}{p_}" {{\n    coords 0 0 0\n    AdjustHeightMap 0\n    {{\n     RoadEntity {{\n      ID "{rid}"\n      SplinePoints {{\n{pts("       ", e.get("pts", ()))}\n      }}\n      IsClosedSpline 0\n      Width {fnum(w)}\n     }}\n    }}\n   }}'
            o.append(spline(ids, P[:, :2], P[:, 2], body))
    for n, q, w in getattr(W, "pavimento", []):                # pistas, rodajes y su pintura: el mismo generador, por donde diga el proyecto y a ras de la explanada
        p_ = full(n + ".et")
        if p_ is None: miss.add(n); continue
        q = np.asarray(q, float); e = R[p_]; g, rid = e["guid"], e["road_id"]; q = np.vstack([np.linspace(a, b, max(2, int(np.ceil(np.linalg.norm(b - a) / 24)) + 1))[:-1] for a, b in zip(q, q[1:])] + [q[-1:]]); an = f"\n      Width {fnum(w)}" if w else ""
        body = lambda pts: f'   RoadGeneratorEntity : "{{{g}}}{p_}" {{\n    coords 0 0 0\n    AdjustHeightMap 0\n    {{\n     RoadEntity {{\n      ID "{rid}"\n      SplinePoints {{\n{pts("       ", e.get("pts", ()))}\n      }}\n      IsClosedSpline 0{an}\n     }}\n    }}\n   }}'
        o.append(spline(ids, q, bil(W.H, q), body))
    return "$grp SplineShapeEntity {\n" + "\n".join(o) + "\n}\n", len(o), miss


def rivers(W, ids):
    o = []; mar = .03 if W.H.min() < -.3 else -9.          # al nivel del mar el agua es la del mar: dos láminas a la misma cota se mezclan a parches
    if W.geo.get("seco"): return "", 0                         # la rambla solo lleva agua cuando llueve
    lago = np.zeros((W.n, W.n), bool)
    for q in W.lakes: z, x = np.nonzero(q["m"]); lago[z + q["o"][1], x + q["o"][0]] = True
    lago = nd.binary_erosion(lago, iterations=3)
    for L in W.rivers:
        ok = (L.p >= 0).all(1) & (L.p <= W.cfg.size).all(1) & ~near(lago, np.clip(L.p, 0, W.cfg.size)) & (L.y > max(-.2, mar)); lab, nt = nd.label(ok)
        for t in range(1, nt + 1): _river(L, np.nonzero(lab == t)[0], ids, o)
    return "$grp SplineShapeEntity {\n" + "\n".join(o) + "\n}\n" if o else "", len(o)


def _river(L, i, ids, o):
    """El cauce cambia de ancho: se parte en tramos de anchura casi constante que se pisan unos metros."""
    k = 0
    while len(i) > 3 and k < len(i) - 3:
        j = min(k + 60, len(i) - 1); lam = getattr(L, "lam", L.w)          # en la boca de un afluente la lámina se abre
        while j - k > 6 and np.ptp(lam[i[k]:i[j] + 1]) > 1.2: j -= 3
        w = 2 * float(np.mean(lam[i[k]:i[j] + 1])) + 1.6; q = i[np.unique(np.rint(np.linspace(k, j, max(2, (j - k) // 3 + 1))).astype(int))]; y = L.y[q] - 1.4; P = L.p[q]
        if q[0] == 0 and getattr(L, "nace", False): v = P[0] - P[1]; P = np.vstack([P[0] + v * 4.6 / max(float(np.linalg.norm(v)), 1e-6), P]); y = np.r_[y[0], y]          # en el nacimiento la lámina sale de debajo del terreno: no se le ve el corte
        body = lambda pts, w=w: f'   RiverEntity : "{{DBFC6B2C12D5ED5A}}PrefabLibrary/DefaultLibrary/Generators/Water/River/R_RiverMedium_01.et" {{\n    coords 0 0 0\n    Width {fnum(w)}\n    SplineOffsetUp 1.4\n    GUID "{ids.new()}"\n    MinDepth 3\n   }}'
        o.append(spline(ids, P, y, body)); k = j - 1 if j < len(i) - 1 else len(i)


LAGO = {"arrozal": "{4E28608BE618F2D7}Prefabs/WEGenerators/Water/Lake/LG_LakeDirty_01.et", "montaña": "{D54725073DA8ED79}PrefabLibrary/DefaultLibrary/Generators/Water/Lake/LG_LakeMountain_01.et"}


def cruce(P):
    """Primer par de lados no vecinos de un contorno cerrado que se cortan o se tocan, con el punto; None si es simple."""
    n = len(P); A, B = P, np.roll(P, -1, 0); i, j = np.triu_indices(n, 2); k = ~((i == 0) & (j == n - 1)); i, j = i[k], j[k]
    lado = lambda a, b, p: (b[:, 0] - a[:, 0]) * (p[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (p[:, 0] - a[:, 0])
    c, d, e, f = lado(A[i], B[i], A[j]), lado(A[i], B[i], B[j]), lado(A[j], B[j], A[i]), lado(A[j], B[j], B[i])
    caja = (np.maximum(np.minimum(A[i], B[i]), np.minimum(A[j], B[j])) <= np.minimum(np.maximum(A[i], B[i]), np.maximum(A[j], B[j])) + 1e-9).all(1)
    m = np.nonzero((c * d <= 1e-9) & (e * f <= 1e-9) & caja)[0]
    if not len(m): return None
    m = m[0]; i, j = int(i[m]), int(j[m]); t = c[m] / (c[m] - d[m]) if abs(c[m] - d[m]) > 1e-9 else 0.
    return i, j, A[j] + (B[j] - A[j]) * t


def simples(P, minimo):
    """Parte un contorno que se pisa a sí mismo en contornos simples: el motor deja sin agua los que se cruzan."""
    P = np.asarray(P, float)
    if cruce(P) is None: return [P]
    pila = [P]; out = []
    while pila and len(out) + len(pila) < 200:
        P = pila.pop(); P = P[np.linalg.norm(P - np.roll(P, 1, 0), axis=1) > .3]; c = cruce(P) if len(P) > 3 else None
        if c is None:
            if len(P) > 2 and cv2.contourArea(P.astype(np.float32)) >= minimo: out.append(P)
            continue
        i, j, X = c; pila += [q for q in (np.vstack([X, P[i + 1:j + 1]]), np.vstack([X, P[j + 1:], P[:i + 1]])) if len(q) > 2]
    return out


PUNTOS_LAGO = 90          # con 96 se llena y con 131 el motor lo deja seco, sin avisar


def ligeros(P, tope=PUNTOS_LAGO, afina=6.):
    """El mismo contorno con los puntos que admite el motor: primero se simplifica y, si para eso hay que apartarse más de `afina` metros, se parte en dos por lo más estrecho."""
    P = np.asarray(P, float); e = 1.
    if len(P) <= tope: return [P]
    while e <= afina:
        Q = cv2.approxPolyDP(P.astype(np.float32).reshape(-1, 1, 2), e, True)[:, 0].astype(float)
        if len(Q) <= tope and cruce(Q) is None: return [Q]
        e *= 1.12
    n = len(P); D = np.linalg.norm(P[:, None] - P[None], axis=2); A = cv2.contourArea(P.astype(np.float32)); C = sorted((D[i, j], i, j) for i in range(0, n, 2) for j in range(i + n // 4, min(n, i + 3 * n // 4), 2) if D[i, j] > 6.)
    for _, i, j in C[:1500]:
        a, b = P[i:j + 1], np.vstack([P[j:], P[:i + 1]])
        if abs(cv2.contourArea(a.astype(np.float32)) + cv2.contourArea(b.astype(np.float32)) - A) < .002 * A and cruce(a) is None and cruce(b) is None: return ligeros(a, tope, afina) + ligeros(b, tope, afina)
    return [cv2.approxPolyDP(P.astype(np.float32).reshape(-1, 1, 2), 12., True)[:, 0].astype(float)]


def lakes(W, ids):
    """Lagos, balsas y tablas inundadas: contorno cerrado a la cota de la lámina. Entra un poco en la orilla y el propio terreno la recorta."""
    o = []; clase = "arrozal" if W.ent["clave"] in ("tropical", "arido", "urbano", "sabana") else "montaña"
    for q in W.lakes:
        m = np.pad(q["m"], 3).astype(np.uint8); arroz = q.get("clase") == "arrozal"; m = m if arroz else cv2.dilate(m, np.ones((3, 3), np.uint8))
        for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            if cv2.contourArea(c) < (12 if arroz else 30): continue
            p = cv2.approxPolyDP(c, .8 if arroz else 1.2, True)[:, 0].astype(float); p = (p - 3 + np.array(q["o"])) * CELL
            if len(p) < 4: continue
            if (p < 2).any() or (p > W.cfg.size - 2).any(): p = np.clip(p, 2, W.cfg.size - 2)
            g = LAGO[q.get("clase") if q.get("clase") in LAGO else clase]; body = lambda pts, g=g: f'   LakeGeneratorEntity : "{g}" {{\n    coords 0 0 0\n    m_bGeometryAsOBB 0\n   }}'
            for p in [q for p in simples(p, (12 if arroz else 30) * CELL * CELL) for q in ligeros(p)]: s = spline(ids, p, np.full(len(p), q["y"]), body); o.append(s.replace("\n  Points {", "\n  IsClosed 1\n  Points {", 1))
    return "$grp PolylineShapeEntity {\n" + "\n".join(o) + "\n}\n" if o else "", len(o)


def cables(W, ids):
    """Hilos entre postes consecutivos: tres conductores a la altura de los aisladores."""
    o = []
    for a, b in getattr(W, "cables", []):
        (p, ya), (q, yb) = a[:2], b[:2]; h = bil(W.H, np.array([p, q])); C = []
        for s in (-1.35, .06, 1.45):
            f = lambda y: np.array([np.cos(np.radians(y)), -np.sin(np.radians(y))]) * s
            u, v = p + f(ya), q + (f(yb) if f(ya) @ f(yb) > 0 else -f(yb)); C.append(f'   Cable "{{{ids.new()}}}" {{\n    StartPoint {fnum(u[0] - p[0])} 9.15 {fnum(u[1] - p[1])}\n    EndPoint {fnum(v[0] - p[0])} {fnum(h[1] - h[0] + 9.15)} {fnum(v[1] - p[1])}\n   }}')
        o.append(f' {{\n  coords {fnum(p[0])} {fnum(h[0])} {fnum(p[1])}\n  Material "{{AFC481E5CDFB2DF2}}Assets/Structures/Infrastructure/Power/Powerlines/data/HV_01_powerline_wire.emat"\n  Cables {{\n' + "\n".join(C) + "\n  }\n }")
    for a, b, Q, _ in getattr(W, "hilos", []):                 # alta y media tensión, y las acometidas: cada hilo entre sus dos aisladores
        h = bil(W.H, np.array([a, b])); C = [f'   Cable "{{{ids.new()}}}" {{\n    StartPoint {fnum(u[0])} {fnum(yu)} {fnum(u[1])}\n    EndPoint {fnum(b[0] - a[0] + v[0])} {fnum(h[1] - h[0] + yv)} {fnum(b[1] - a[1] + v[1])}\n   }}' for u, yu, v, yv in Q]
        o.append(f' {{\n  coords {fnum(a[0])} {fnum(h[0])} {fnum(a[1])}\n  Material "{{AFC481E5CDFB2DF2}}Assets/Structures/Infrastructure/Power/Powerlines/data/HV_01_powerline_wire.emat"\n  Cables {{\n' + "\n".join(C) + "\n  }\n }")
    return '$grp PowerlineEntity : "{613763D114E7CD1C}Prefabs/WEGenerators/Powerline/Powerline.et" {\n' + "\n".join(o) + "\n}\n" if o else ""


CIELO = {"templado": (48, 6, 9.6, ".5 .5 .5"), "arido": (33, 8, 9.2, ".56 .51 .43"), "montana": (35, 5, 9.4, ".5 .51 .53"), "tropical": (12, 7, 8.8, ".5 .53 .52"), "sabana": (-17, 8, 8.3, ".56 .52 .44"), "mediterraneo": (40, 7, 9.4, ".53 .52 .5"), "artico": (66, 4, 11.2, ".52 .55 .6"), "costero": (51, 5, 10.2, ".48 .52 .56"), "urbano": (50, 10, 9.8, ".5 .5 .49")}


def cielo(W):
    """Latitud, mes y hora del lugar: la luz también distingue un clima de otro. La hora es la del sol: el gestor del juego trae una longitud de 71° y, si no se le dice otra cosa, anochece a las tres y media de la tarde."""
    la, mes, hora, tono = CIELO.get(W.cfg.entorno, CIELO["templado"])
    if W.cfg.hora != "auto":                                   # el sol sale y se pone según la latitud y el mes: el ocaso de un trópico no es el del Ártico
        d = np.radians(23.44) * np.sin(2 * np.pi * (mes * 30.4 - 96) / 365); m = float(np.degrees(np.arccos(np.clip(-np.tan(np.radians(la)) * np.tan(d), -1, 1)))) / 15; hora = round({"amanecer": 12 - m + .5, "mañana": 9.5, "mediodía": 12.5, "tarde": 12 + m * .62, "ocaso": 12 + m - .5, "noche": .5}[W.cfg.hora], 1)
    return {"lat": la, "mes": mes, "hora": hora, "tono": tono, "bruma": round(.362 * float(W.ent["cielo"].get("bruma", 1.)), 3)}


AGUA = ''' WaterSimulation "{5933CA5B6F551150}Terrains/Common/Water/Ocean/Simulation/bumpSim.emat"'''
OCEANO = ''' OceanMaterial "{5BD82BC098CB7A2C}Terrains/Common/Water/Ocean/ocean.emat"
 OceanSimulation "{824449EC2DE478DD}Terrains/Common/Water/Ocean/Simulation/oceanSimIsland.emat"
 ShoreSimulation "{FF44213235FE9E4C}Terrains/Common/Water/Ocean/Simulation/ShoreSim_base.emat"
'''
SISTEMAS = """GenericWorldEntity world {
 boundMins -100 -150 -100
 boundMaxs %(m)s 900 %(m)s
 blockSize 100 1500 100
 SkyPreset "{621C7F2EC2763297}Terrains/Common/Sky/Atmosphere/Atmosphere.emat"
 PlanetPreset {
  "{7037BF6589EEFD5D}Terrains/Common/Sky/Planets/Sun_01.emat"
  "{63C716F4064F5D43}Terrains/Common/Sky/Planets/Moon_01.emat"
  "{C8DD10DC67D45E10}Terrains/Common/Sky/Planets/Stars_01.emat"
 }
 CloudsRenderer SkyVolCloudsRenderer
 CloudsPreset "{D3683C927920C51D}Terrains/Common/Sky/Clouds/Clouds_Volumetric.emat"
%(oceano)s
 LensFlaresConfig "{92489E4CCCB3D82F}Configs/LensFlares/LensFlares.conf"
 BSP %(bsp)s
}
GenericTerrainEntity %(t)s : "{221ABC927C672E4E}Prefabs/World/DefaultWorld/GenericTerrain_Default.et" {
 coords 0 0 0
}
GenericWorldPPEffect : "{3AFFB0B0EC055284}Prefabs/World/DefaultWorld/GenericWorldPP_Default.et" {
}
GenericWorldLightEntity : "{5B2B348D9520F7C7}Prefabs/World/DefaultWorld/Lighting_Default.et" {
 angles 0 32 0
}
GenericWorldFogEntity : "{78D9BBF0F423FEB4}Prefabs/World/DefaultWorld/FogHaze_Default.et" {
 DistanceDensity %(bruma)s
 Color %(tono)s 0
}
SCR_CameraManager CameraManager1 : "{33F9FD881E3700CC}Prefabs/World/Game/SCR_CameraManager.et" {
}
TimeAndWeatherManagerEntity : "{A3BAF78F6F03315B}Prefabs/World/Game/TimeAndWeatherManager.et" {
 "UTC TimeZone" 0
 "Enable DST" 0
 "Initial Day Time" %(hora)s
 "Month of the Year" %(mes)s
 Latitude %(lat)s
 Longitude 0
}
BasePreloadManager PreloadManager1 : "{104F8505FD1871EF}Prefabs/World/Game/PreloadManager.et" {
}
GenericEntity : "{434AFBBE90F2B078}Prefabs/Sounds/Environment/AmbientSounds_Everon.et" {
}
GenericEntity : "{7699E66077068406}Prefabs/World/Game/ForestSyncManager.et" {
}
SCR_DestructionManager : "{E5B570B5F32A7BAE}Prefabs/Systems/Destruction/DestructionManager.et" {
}
SCR_MPDestructionManager : "{9BB369F2803C6F71}Prefabs/MP/MPDestructionManager.et" {
}
"""


def bsp(size, P, top=900, m=100, block=100., many=370):
    """Árbol espacial del mundo: planos (eje, cota, lado mayor, lado menor) en preorden. Sin él, el motor amontona todas las
    entidades en cuatro hojas. Fuera del mapa se parte a grandes trazos; dentro, por la mediana de piezas hasta manzanas de unos 100 m."""
    T = []
    def add(a, c, up, dn):
        i = len(T); T.append([a, int(c), -1, -1]); T[i][2] = up(); T[i][3] = dn(); return i
    def far(lo, hi, d):                                       # caja exterior (x0, z0)-(x1, z1)
        if d == 0: return lambda: -1
        a = 0 if hi[0] - lo[0] >= hi[1] - lo[1] else 1; c = int((lo[a] + hi[a]) / 2); l, h = list(lo), list(hi); l[a] = c; h[a] = c; return lambda: add(2 * a, c, far(l, hi, d - 1), far(lo, h, d - 1))
    def near_(lo, hi, I):
        w = hi - lo; a = int(np.argmax(w))
        if (w[a] < block * 1.35 and len(I) < many) or w[a] < block * .55 and (len(I) < many or w[a] < 20.): return lambda: -1
        c = np.median(P[I, a]) if len(I) else lo[a] + w[a] / 2; c = int(np.clip(c, lo[a] + .36 * w[a], hi[a] - .36 * w[a])); up = P[I, a] >= c; l, h = lo.copy(), hi.copy(); l[a] = c; h[a] = c; return lambda: add(2 * a, c, near_(l, hi, I[up]), near_(lo, h, I[~up]))
    G = 34000; a, b = -m, size + m; body = near_(np.array([a, a], float), np.array([b, b], float), np.arange(len(P)))
    inner = lambda: add(2, b, far((-G, b), (G, G), 5), lambda: add(0, b, far((b, -G), (G, b), 5), lambda: add(2, a, lambda: add(0, a, body, far((-G, a), (a, b), 5)), far((-G, -G), (b, a), 5))))
    add(1, top, far((-G, -G), (G, G), 6), inner); return f"{len(T)} " + " ".join(str(v) for q in T for v in q), len(T) + 1


def export(W, out, name=None, say=print):
    """También las llamadas directas al exportador publican un proyecto nuevo."""
    from .entrega import proyecto
    with proyecto(out, W.cfg.name if name is None else name) as (carpeta, destino):
        escribe(W, carpeta, say)
    return destino


def escribe(W, A, say=print):
    from .entrega import comprueba
    name = A.name
    A.mkdir()
    # Conserva las identidades históricas de nombres automáticos. Desambigua los personalizados.
    base = f"{name}{W.cfg.seed}" if name.endswith("_" + str(W.cfg.seed)) else f"{name}/{W.cfg.seed}"
    ids = Ids(base)
    w = f"Worlds/{name}"; B = A / w; Lz = B / f"{name}_Layers"; Lz.mkdir(parents=True); T = "Terreno"; t = rng(W.cfg, "exportar")
    put = lambda p, s: (p.parent.mkdir(parents=True, exist_ok=True), p.write_text(s, "utf8", newline="\n"))
    pk = sorted({pf(q[0])["paquete"] for Q in (*W.items.values(), [(b["pf"],) for b in W.buildings]) for q in Q if "paquete" in pf(q[0])}); deps = "".join(f'  "{catalog()["paquetes"][k]["guid"]}"\n' for k in pk); W.log["paquetes"] = pk          # solo se declara lo que de verdad se usa
    put(A / "addon.gproj", f'GameProject {{\n ID "{name}"\n GUID "{ids.of("proyecto")}"\n TITLE "{name}"\n Dependencies {{\n  "{BASE}"\n{deps} }}\n Configurations {{\n' + "".join(f"  GameProjectConfig {c} {{\n  }}\n" for c in ("PC", "XBOX_ONE", "XBOX_SERIES", "PS4", "PS5", "HEADLESS")) + " }\n}\n")
    W.mats = {}
    for k in W.surf:                                           # materiales propios: texturas del juego base con otro tinte
        if k in suelos.PROPIOS: f_ = f"{w}/Suelos/{k}.emat"; W.mats[k] = f"{{{ids.of(f_)}}}{f_}"; put(A / f_, suelos.emat(k)); put(A / f"{f_}.meta", meta(ids.of(f_), f_, "EMATResourceClass"))
    W.rocas_ = rocas.escribe(W, {q[0] for Q in W.items.values() for q in Q if "ranite" in q[0]}, w, put, A, ids, meta)
    n = terrain(W, B / T, T, say, vegetacion(W, A, w, put, ids)); g = ids.of(f"{w}/{T}.terr"); put(B / T / f"{T}.terr.meta", terr_meta(g, f"{w}/{T}/{T}.terr", n))
    gw = ids.of(f"{w}.ent"); put(B / f"{name}.ent", ""); put(B / f"{name}.ent.meta", meta(gw, f"{w}/{name}.ent", "ENTResourceClass")); put(B / f"{name}_SMD.conf", "ShoreMapConfig {\n}\n"); sm = f"{w}/{name}_SMD.conf"; put(B / f"{name}_SMD.conf.meta", meta(ids.of(sm), sm, "CONFResourceClass"))
    L = {"Edificios": [(b["pf"], b["x"], b["z"], b["yaw"], 1., baja(W, b), 0., 0.) for b in W.buildings]}; tot = 0
    if W.bridges: L["Puentes"] = [(a, x, z, y, 1., h - float(bil(W.H, np.array([[x, z]]))[0]), 0., 0.) for a, x, z, y, h in W.bridges]
    L.update(militar.capas(W))
    for k, Q in L.items():
        if not Q: continue
        veg = k in ("Árboles", "Arbustos", "Plantas"); f = strip(k); tot += len(Q)
        for i in range(0, len(Q), 60000): put(Lz / f"{f}{'' if len(Q) <= 60000 else '_' + str(i // 60000 + 1)}.layer", layer(W, Q[i:i + 60000], t if veg else None))
    tree, leaves = bsp(W.cfg.size, np.array([(q[1], q[2]) for Q in L.values() for q in Q])); put(Lz / "default.layer", SISTEMAS % {**cielo(W), "oceano": (OCEANO if float(W.H.min()) < -.3 else "") + AGUA, "m": W.cfg.size + 100, "t": T, "bsp": tree})
    r, nr, miss = roads(W, ids); put(Lz / "Vias.layer", r); v, nv = rivers(W, ids); v and put(Lz / "Rios.layer", v); k, nk = lakes(W, ids); k and put(Lz / "Lagos.layer", k); c = cables(W, ids); c and put(Lz / "Hilos.layer", c)
    tactico.escribe(W, A, w, Lz, put, ids, meta, say)
    gm = f"Worlds/GameMaster/GM_{name}"; gg = ids.of(gm); put(A / f"{gm}.ent", f'SubScene {{\n Parent "{{{gw}}}{w}/{name}.ent"\n}}\n'); put(A / f"{gm}.ent.meta", meta(gg, f"{gm}.ent", "ENTResourceClass")); put(A / f"{gm}_Layers/default.layer", 'PerceptionManager PerceptionManager : "{028DAEAD63E056BE}Prefabs/World/Game/PerceptionManager.et" {\n}\nSCR_AIWorld : "{E0A05C76552E7F58}Prefabs/AI/SCR_AIWorld.et" {\n}\nSCR_GameModeEditor GameMode_Editor_Full : "{DA3986AF1B5032B7}Prefabs/MP/Modes/Editor/GameMode_Editor_Full.et" {\n}\n')
    mp = f"Missions/GM_{name}.conf"; put(A / mp, f'SCR_MissionHeader {{\n World "{{{gg}}}{gm}.ent"\n SystemsConfig "{{8DDC2A311929D52F}}Configs/Systems/GameMasterSystems.conf"\n m_sName "Game Master - {name}"\n m_sAuthor "reforger-mapgen"\n m_sDescription "Mapa original generado por procedimientos."\n m_sGameMode "#AR-Scenario_GameMode_GameMaster"\n m_iPlayerCount 64\n}}\n'); put(A / f"{mp}.meta", meta(ids.of(mp), mp, "CONFResourceClass"))
    comprueba(A)
    say(f"entidades: {tot}; hojas del árbol {leaves}; tramos de vía {nr}; de río {nv}; láminas {nk}; prefabs de vía sin catalogar {sorted(miss)}"); return A


def strip(k): return k.translate(str.maketrans("áéíóúñÁÉÍÓÚÑ ", "aeiounAEIOUN_"))
