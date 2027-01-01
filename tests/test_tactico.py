"""El mapa táctico del juego (tecla M) sale con cada terreno, completo y sin parpadeos.

Uso:  python tests/test_tactico.py
Lee los ficheros ya escritos, como haría el juego. Comprueba: que el .topo se lee entero, byte a byte; que cada vía y cada edificio están, en
su sitio y con el norte arriba, en las seis capas de zoom; que nada adelgaza hasta perderse ni da un salto al cambiar de capa; que el fondo es de
alta resolución, trae toda su cadena de niveles y a lo lejos conserva carreteras y caseríos; que hay un mapa, y solo uno, en el mundo
base, del que cuelga el de Game Master; y que dos exportaciones dan los mismos bytes."""
import hashlib
import io
import re
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapgen import generate, tactico
from mapgen.core import Config
from mapgen.export import export


class Lector:
    def __init__(s, b): s.b = b; s.o = 0
    def u(s, n=1): r = struct.unpack_from(f"<{n}I", s.b, s.o); s.o += 4 * n; return r[0] if n == 1 else r
    def xz(s, n): a = np.frombuffer(s.b, "<f4", 2 * n, s.o).reshape(-1, 2); s.o += 8 * n; return a


def lee(b):
    """Todo lo que hay en un .topo; falla si sobra o falta un byte."""
    t = Lector(b); assert b[:4] == b"TOPO" and b[-4:] == b"_EOF"; t.o = 4; assert t.u() == 1; todo, fin, cero = t.u(3); assert (todo, fin, cero) == (len(b) - 24, len(b) - 4, 0); D = {}
    for k in ("ROAD", "PWLN", "BULD", "AREA", "WATR", "HILL"):
        assert b[t.o:t.o + 4].decode() == k; t.o += 4; _, n, sig, _ = t.u(4); assert sig == t.o + n
        if k == "ROAD":
            c = t.u(8); L = []
            for _ in range(t.u()):
                R = []
                for _ in range(t.u()): c_ = b[t.o]; t.o += 1; a = t.xz(t.u()); assert len(a) % 4 == 0 and not t.u(); R.append((c_, a.reshape(-1, 4, 2)))
                L.append(R)
            assert sum(c) == len(L[0]); D[k] = L
        elif k == "PWLN": D[k] = [[(t.u(), t.xz(t.u())) for _ in range(t.u())] for _ in range(t.u())]
        elif k == "BULD":
            D[k] = []
            for _ in range(t.u()): P = [t.xz(t.u()) for _ in range(t.u())]; D[k].append((P, [(t.u(), struct.unpack_from("<4f", b, t.o), setattr(t, "o", t.o + 16))[1] for _ in range(t.u())]))
        elif k == "AREA": assert t.u(7) == (6, *(0,) * 6) == t.u(7); D[k] = t.xz(t.u())
        elif k == "WATR":
            D[k] = []
            for _ in range(t.u()):
                A = []
                for _ in range(t.u()): c_ = t.u(); t.o += 1; a = t.xz(t.u()); m = t.u(); assert m == len(a) and m % 3 == 0; t.o += 4 * m; A.append((c_, a.reshape(-1, 3, 2)))
                D[k].append(A)
        else: D[k] = [struct.unpack_from("<I5f", b, t.o + 24 * i) for i in range(t.u())]; t.o += 24 * len(D[k])
        assert t.o == sig, (k, t.o, sig)
    return D


def fondo(b):
    """Los niveles del fondo, de mayor a menor, ya descomprimidos."""
    n, m = struct.unpack_from("<I", b, 12)[0], struct.unpack_from("<I", b, 28)[0]; o = 148 + 8 * m; O = []; assert 2 ** (m - 1) == n
    for i in range(m):
        s = 2 ** i; e = max(s, 4); k, l = struct.unpack_from("<4sI", b, 148 + 8 * i); assert k == b"COPY" and l == e * e; h = bytearray(148); h[:4] = b"DDS "; struct.pack_into("<7I", h, 4, 124, 0x1007, e, e, 0, 0, 1); struct.pack_into("<2I4s", h, 76, 32, 4, b"DX10"); struct.pack_into("<I", h, 108, 0x1000); struct.pack_into("<5I", h, 128, 99, 3, 0, 1, 0)
        O.append(np.array(Image.open(io.BytesIO(bytes(h) + b[o:o + l])).convert("RGB"))[:s, :s]); o += l
    assert o == len(b); return O[::-1]


def huella(d): return {str(f.relative_to(d)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(d.rglob("*")) if f.is_file()}


W = generate(Config(seed=7102, size=2048, entorno="templado", variante="bocage costero", name="Prueba"), lambda *a: None); S = W.cfg.size
with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
    A = export(W, a, "Prueba", lambda *x: None); H = huella(A); B = export(W, b, "Prueba", lambda *x: None); assert H == huella(B), "dos exportaciones del mismo mundo no son iguales"
    M = A / "Worlds/Prueba"; D = lee((M / "Mapa/Mapa.topo").read_bytes()); N = fondo((M / "Mapa/Mapa_Fondo.edds").read_bytes()); capa = (M / "Prueba_Layers/Mapa.layer").read_text("utf8")
    metas = {re.search(r'Name "(\{[^"]+)"', f.read_text("utf8"))[1] for f in A.rglob("*.meta")}; T = {f.stem: f.read_text("utf8") for f in (A / "Configs/Map").glob("*.conf")}; gm = "".join(f.read_text("utf8") for f in (A / "Worlds/GameMaster").rglob("*") if f.suffix in (".layer", ".ent"))
    todas = "".join(f.read_text("utf8") for f in (M / "Prueba_Layers").glob("*.layer"))

# el mapa, en el mundo base y con sus dos ficheros registrados; Game Master cuelga de ese mundo
assert todas.count("SCR_MapEntity") == 1 and "SCR_MapEntity" not in gm and "Worlds/Prueba/Prueba.ent" in gm
for k in ("Map Geometry Data", "Satellite background image"): assert re.search(rf'"{k}" "(.+?)"', capa)[1] in metas, k
assert len(re.findall("^GenericEntity", capa, re.M)) >= 6 and all(len(set(re.findall(rf'{k} "([^"]+)"', capa))) == len(re.findall(rf'{k} "([^"]+)"', capa)) for k in ("DisplayName",))

# geometría: todo está en todas las capas, en su sitio y con el norte arriba
R = tactico.vias(W); assert len(D["ROAD"]) == 6 and all([c for c, _ in L] == [r[0] for r in R] for L in D["ROAD"])
for l, L in enumerate(D["ROAD"]):
    for (c, q), (_, p, w) in zip(L, R):
        e = (q[0, 0] + q[0, 1]) / 2; assert np.hypot(*(e - (p[0][0], S - p[0][1]))) < .1; v = float(np.linalg.norm(q[0, 0] - q[0, 1])); assert abs(v - max(w, tactico.ANCHO[c][l])) < .05
        assert np.allclose(q[:-1, 2], q[1:, 1]) and np.allclose(q[:-1, 3], q[1:, 0]), "la calzada tiene rendijas"
P, I = D["BULD"][0]; assert len(P) == len(I) == len(W.buildings) and len(D["BULD"][3][0]) > 100
for q, i, b in zip(P, I, W.buildings): c = q.mean(0); assert np.hypot(c[0] - b["f"][0], S - c[1] - b["f"][1]) < .1 and np.hypot(i[0] - c[0], S - i[1] - c[1]) < .1
assert len(D["AREA"]) == len(W.items["Árboles"]) and D["HILL"] and all(abs(h[1] - W.H.max()) < W.H.max() for h in D["HILL"]); assert all(D["WATR"][l] for l in range(6))

# ni se pierde ni salta: en píxeles, cada clase de vía al final y al principio de cada capa
for c, m in ((tactico.PRINCIPAL, .9), (tactico.SECUNDARIA, .7)):
    A_ = [max(8. if c == tactico.PRINCIPAL else 4., v) for v in tactico.ANCHO[c]]; assert all(a / t >= m for a, t in zip(A_, tactico.TOPE)); assert all(b / a <= 1.6 for a, b in zip(A_, A_[1:]))
assert all(a <= b for a, b in zip(tactico.CURVAS, tactico.CURVAS[1:])) and all(g % f == 0 for f, g in tactico.CURVAS)
assert set(T) == {"MapLayersDefault", "MapPropsDefault", "MapFullscreen", "MapDescriptorVisibilityDefault"} and all(t.count("{") == t.count("}") for t in T.values())
for t in T.values():
    for x in re.findall(r"m_fContourDensity (\d+)", t): assert int(x) in {f for f, _ in tactico.CURVAS}
assert re.findall(r"m_fContourDensity (\d+)", T["MapLayersDefault"]) == re.findall(r"m_fContourDensity (\d+)", T["MapFullscreen"]), "jugadores y Game Master no ven las mismas curvas"

# fondo: nítido de cerca y, de lejos, con carreteras y casas todavía a la vista
assert N[0].shape[0] / S >= 1 and N[0].shape[0] >= 4096 and N[-1].shape[0] == 1; L = tactico.relieve(W, 512); k = next(i for i, x in enumerate(N) if x.shape[0] == 512); dif = np.abs(N[k].astype(int) - L).max(2)
p = np.vstack([p for c, p, _ in R if c == tactico.PRINCIPAL]); p = p[((p > 8) & (p < S - 8)).all(1)]; i = (p / S * 512).astype(int); assert (dif[511 - i[:, 1], i[:, 0]] > 25).mean() > .9, "de lejos se pierden las carreteras"
p = np.array([b["f"][:2] for b in W.buildings if b["type"] == "vivienda"]); i = np.clip((p / S * 512).astype(int), 1, 510); assert np.mean([dif[510 - z:513 - z, x - 1:x + 2].max() > 40 for x, z in i]) > .95, "de lejos se pierden las casas"
B = tactico.niveles(W); assert max(np.abs(a.astype(int) - b).mean() for a, b in zip(N, B) if len(a) >= 128) < 3, "la compresión estropea el dibujo"
print(f"mapa táctico correcto: fondo de {N[0].shape[0]} píxeles, {len(R)} vías y {len(P)} edificios en seis capas, {capa.count('GenericEntity')} rótulos")
