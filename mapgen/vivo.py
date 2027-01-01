"""La obra en directo: mientras se hace un mapa, deja apuntado lo que va apareciendo para que la página lo dibuje a la vez.

Solo mira. No tira ningún dado, no escribe nada en el mundo y, si algo se le resiste, lo deja para la siguiente vuelta: con obra y sin ella sale el mismo mapa,
byte por byte (tests/test_vivo.py). Se enciende con la variable MAPGEN_VIVO, que dice en qué fichero apuntar; sin ella, cada llamada de aquí no hace nada.

El fichero lleva un apunte JSON por línea, con «t» en segundos desde el principio y «k» que dice de qué habla: mapa, erosion, relieve, aguas, vias, pueblos, casas,
campos, arboles, bases, tren, cuenta, reparo, fase y fin."""
import base64
import gzip
import json
import os
import re
import threading
import time
import weakref
import zlib

import numpy as np

FICHERO = os.environ.get("MAPGEN_VIVO", "")
LADO = 512          # celdas del relieve que se enseña
CONIFERA = re.compile(r"_(pinus|picea|abies|larix|juniperus)_"); PALMA = re.compile(r"palm|coco|banana|mang", re.I)
CLASE = {"asfalto": 0, "calle": 1, "tierra": 2, "pista forestal": 3, "sendero": 4}
CASA = {"vivienda": 0, "anexo": 1, "ruina": 2, "militar": 3}
_O = None


class Basta(Exception):
    """Quien miraba ya no quiere este terreno: ha pedido otro."""


def b64(a): return base64.b64encode(a).decode()


def alturas(H, n=LADO):
    """Relieve reducido a n+1 puntos por lado, en 16 bits entre su mínimo y su máximo."""
    import cv2
    h = cv2.resize(np.asarray(H, np.float32), (n + 1, n + 1), interpolation=cv2.INTER_AREA if H.shape[0] > n + 1 else cv2.INTER_LINEAR); a, b = float(h.min()), float(h.max()); return {"n": n + 1, "min": round(a, 2), "max": round(b, 2), "h": b64(np.rint((h - a) / max(b - a, 1e-6) * 65535).astype("<u2").tobytes())}


def png(I):
    import cv2
    return b64(cv2.imencode(".png", I)[1].tobytes())


def decima(p, paso=2):
    """Uno de cada tantos puntos, sin perder nunca el último."""
    p = np.asarray(p, float); i = np.arange(0, len(p), paso); i = i if len(p) and i[-1] == len(p) - 1 else np.append(i, len(p) - 1); return np.round(p[i]).astype(int).ravel().tolist()


class Obra:
    def __init__(s, fichero):
        s.f = open(fichero, "a", encoding="utf8"); s.t0 = time.time(); s.c = threading.RLock(); s.W = None; s.lado = 0; s.basta = None; s.ult = 0.; s.fallos = 0; s.limpia(); threading.Thread(target=s.gira, daemon=True).start()

    def limpia(s): s.W = s.E = None; s.vias = {}; s.casas = {}; s.firma = {}; s.arb = (None, 0, None); s.rep = 0; s.H = None; s.tH = 0.

    def di(s, k, **d):
        with s.c: s.f.write(json.dumps({"k": k, "t": round(time.time() - s.t0, 2), **d}, ensure_ascii=False, separators=(",", ":"), default=float) + "\n"); s.f.flush()

    def gira(s):
        while True:
            time.sleep(.4); s.vuelta()

    def vuelta(s, todo=False):
        with s.c:
            for f in (s.relieve, s.aguas, s.pueblos, s.caminos, s.tren, s.edificios, s.campos, s.arboles, s.bases, s.cuenta, s.reparos):
                E = s.E and s.E(); W = E if E is not None else s.W and s.W()
                if W is None: return
                try: f(W, todo)
                except Exception as x:                         # el mundo cambia mientras se mira: a la próxima
                    s.fallos += 1
                    if s.fallos < 40: s.di("tropiezo", que=f"{f.__name__}: {type(x).__name__} {x}"[:200])

    def nuevo(s, k, v):
        """¿Ha cambiado esto desde la última vez?"""
        if s.firma.get(k) == v: return False
        s.firma[k] = v; return True

    def relieve(s, W, todo):
        if W.H is None or s.E and s.E() is not None: return
        q = W.H[::32, ::32].copy(); d = 9. if s.H is None or s.H.shape != q.shape else float(np.abs(q - s.H).max())
        if d > (.05 if todo else .6) and (todo or time.time() - s.tH > 6.): s.H = q; s.tH = time.time(); s.di("relieve", **alturas(W.H))

    def aguas(s, W, todo):
        R = [(L, getattr(L, "w", None)) for L in list(W.rivers)]
        if s.nuevo("aguas", (len(R), sum(len(L.p) for L, _ in R), round(sum(float(L.p.sum()) for L, _ in R)), len(W.lakes))):
            import cv2
            G = []
            for q in list(W.lakes):
                C = cv2.findContours(np.asarray(q["m"], np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                G += [((cv2.approxPolyDP(c, 2., True)[:, 0] + np.array(q["o"])) * 2).ravel().tolist() for c in C if len(c) > 4]
            s.di("aguas", rios=[{"p": decima(L.p, 3), "a": round(float(np.median(w)) * 2, 1) if w is not None else 8.} for L, w in R], lagos=G)
        P = getattr(W, "presa", None)
        if P and s.nuevo("presa", round(float(P["p"][0]))): a, b = (np.asarray(P["p"]) + np.asarray(P["n"]) * v for v in P["u"]); s.di("presa", p=[round(float(v)) for v in (*a, *b)])

    def pueblos(s, W, todo):
        N = [[round(float(n["p"][0])), round(float(n["p"][1])), round(float(n.get("r", 60))), int(n["size"])] for n in list(W.nuclei)]
        if N and s.nuevo("pueblos", str(N)): s.di("pueblos", l=N)

    def caminos(s, W, todo):
        ya = {}; mas = []; lapiz = bool(s.E and s.E() is not None)
        for L in list(W.roads):
            k = zlib.crc32(np.round(L.p[::4]).astype(np.int32).tobytes()) ^ CLASE.get(L.kind, 2); k = -1 - k if lapiz else k; ya[k] = 1          # lo mismo a lápiz y a tinta son dos trazos
            if k not in s.vias: mas.append({"i": k, "c": CLASE.get(L.kind, 2), "p": decima(L.p, 3)})
        menos = [k for k in s.vias if k not in ya]
        if mas or menos: s.vias = ya; s.di("vias", mas=mas, menos=menos, tanteo=lapiz)

    def tren(s, W, todo):
        V = getattr(W, "via", None)
        if V and s.nuevo("tren", len(V["J"])): s.di("tren", p=decima(V["J"], 1))

    def edificios(s, W, todo):
        from .core import catalog
        P = catalog()["por_nombre"]; ya = {}; mas = []
        for b in list(W.buildings):
            f = b["f"]; k = f"{f[0]:.0f},{f[1]:.0f},{b['pf']}"; ya[k] = 1
            if k not in s.casas: q = P.get(b["pf"], {}).get("bb", (0, 0, 0, 0, 6, 0)); mas.append([round(float(f[0]), 1), round(float(f[1]), 1), round(float(np.arctan2(f[3], f[2])), 2), round(float(f[4]), 1), round(float(f[5]), 1), round(min(max(q[4], 2.), 40.), 1), 3 if b.get("tropa") else CASA.get(b["type"], 4)])
        menos = [[float(v) for v in k.split(",")[:2]] for k in s.casas if k not in ya]
        if mas or menos: s.casas = ya; s.di("casas", mas=mas, menos=menos)

    def campos(s, W, todo):
        import cv2
        F = W.fields
        if F is not None and getattr(W, "finfo", None) and s.nuevo("campos", id(F)):
            T = np.zeros(int(F.max()) + 1, np.uint8)
            for i, q in list(W.finfo.items()): T[i] = (1 + zlib.crc32(str(q.get("tipo", "")).encode()) % 5 if q.get("use") == "cultivo" else 6) if i < len(T) else 0
            s.di("campos", png=png(T[cv2.resize(F.astype(np.float32), (768, 768), interpolation=cv2.INTER_NEAREST).astype(np.int32)]))
        n = getattr(W, "nieve", None)
        if n is not None and getattr(W, "nieva", False) and s.nuevo("nieve", id(n)): s.di("nieve", png=png(np.clip(cv2.resize(np.asarray(n, np.float32), (384, 384), interpolation=cv2.INTER_AREA) * 255, 0, 255).astype(np.uint8)))

    def arboles(s, W, todo):
        """Una celda por cada pocos metros con cuántas coníferas, frondosas y palmeras lleva."""
        A = W.items.get("Árboles"); V, n0, G = s.arb
        if A is None or len(A) == n0 and A is V or not todo and len(A) - n0 < 400 and A is V: return
        m = 512; k = m / W.cfg.size
        if A is not V or len(A) < n0 or G is None: G = np.zeros((m, m, 3), np.uint16); n0 = 0
        n = len(A); Q = A[n0:n]
        if Q:
            c = s.especie; i = np.clip((np.array([(q[2], q[1]) for q in Q]) * k).astype(int), 0, m - 1); np.add.at(G, (i[:, 0], i[:, 1], np.array([c.get(q[0]) if q[0] in c else c.setdefault(q[0], 0 if CONIFERA.search(q[0]) else 2 if PALMA.search(q[0]) else 1) for q in Q])), 1)
        s.arb = (A, n, G); s.di("arboles", png=png(np.minimum(G, 255).astype(np.uint8)[..., ::-1]), n=n)          # OpenCV guarda los canales al revés
    especie = {}

    def bases(s, W, todo):
        from . import militar
        if not getattr(W, "pois", None): return
        B = militar.inventario(W); P = [[[round(float(v)) for v in p] for p in np.asarray(q["F"]["mundo"])] for q in W.pois if q["kind"] in militar.PROPIOS and "F" in q]
        if B and s.nuevo("bases", str(P)): s.di("bases", l=B, p=P)

    def cuenta(s, W, todo):
        if s.E and s.E() is not None: return
        I = {k: len(v) for k, v in list(W.items.items())}; q = {"piezas": sum(I.values()) + len(W.buildings), "arboles": I.get("Árboles", 0), "casas": len(W.buildings), "km": round(sum(len(L.p) for L in list(W.roads)) * .005, 1)}
        if s.nuevo("cuenta", str(q)): s.di("cuenta", **q)

    def reparos(s, W, todo):
        R = W.log.get("reparado") or []
        for q in R[s.rep:]: s.di("reparo", vez=s.rep + 1, fallos=q["fallos"], n=q["retiradas"], p=[[round(x[3]), round(x[4])] for x in q["piezas"] if len(x) > 4 and (x[3] or x[4])]); s.rep += 1


def _obra():
    global _O
    if _O is None and FICHERO: _O = Obra(FICHERO)
    return _O


def abre(fichero):
    """Una obra nueva en otro fichero, para el proceso que hace bocetos uno tras otro."""
    global _O, FICHERO
    FICHERO = fichero
    if _O is None: return _obra()
    with _O.c: _O.f.close(); _O.f = open(fichero, "a", encoding="utf8"); _O.t0 = time.time(); _O.limpia()
    return _O


def empieza(cfg, ent, traza=0):
    """Un mapa nuevo, u otra variación del mismo: la mesa se despeja."""
    O = _obra()
    if O:
        with O.c: O.vuelta(True); O.limpia(); O.lado = cfg.size; O.talla = O.desde = O.cima = 0.; O.pide = float(cfg.relief); O.di("mapa", lado=cfg.size, entorno=cfg.entorno, variante=ent["variante"], caracter=ent["carácter"]["nombre"], estacion=ent["estación"]["nombre"], semilla=cfg.seed, traza=traza, relief=round(float(cfg.relief), 1))


def sostenido(h, dx, grados=40.):
    """Lo que de esas laderas se tendría en pie. A media talla el cálculo lleva paredes de 80° que el reposo derrumba al acabar: enseñarlas sería prometer picos que el mapa no va a tener."""
    from .terrain import _derrumbe
    h = np.array(h, np.float32); return _derrumbe(h, np.full(h.shape, np.tan(np.radians(grados)) * dx, np.float32))


def crece(O, h, dx, v):
    """De la mesa llana al relieve acabado, siempre hacia arriba. La primera pasada sale del llano y la segunda parte de donde quedó la primera: la cumbre enseñada nunca baja ni pasa de lo pedido."""
    import cv2
    h = cv2.resize(h, (257, 257), interpolation=cv2.INTER_AREA if h.shape[0] > 257 else cv2.INTER_LINEAR); a = max(float(h.max()), .1)          # con los puntos que se van a ver
    if O.talla != dx: O.talla = dx; O.desde = O.cima
    z = a * v ** .5 if not O.desde else O.desde + (.92 * a - O.desde) * v; O.cima = max(O.cima, min(z, .92 * O.pide)); return h * (O.cima / a)


def erosion(h, dx, paso, de):
    """El relieve mientras la lluvia lo talla: solo el trozo que será mapa."""
    O = _O
    if O is None or not O.lado: return
    if O.basta and O.basta(): raise Basta
    m = int(1024 / dx); n = int(O.lado / dx) + 1
    if h.shape[0] != int((O.lado + 2048) / dx) + 1 or paso < de - 1 and time.time() - O.ult < .16: return
    O.ult = time.time(); O.di("erosion", paso=paso + 1, de=de, **alturas(crece(O, sostenido(h[m:m + n, m:m + n], dx), dx, (paso + 1) / de), 256))


def mira(W, tanteo=False):
    """Este es el mundo que se está construyendo. Con tanteo, el gemelo en el que la red se ensaya antes de hacerla de verdad."""
    O = _O
    if O:
        with O.c:
            if tanteo: O.E = weakref.ref(W)
            else: O.W = weakref.ref(W); O.E = None


def vuelve(W):
    """De todas las variaciones se escribe esta: si la mesa enseña otra, se pone en su sitio."""
    O = _O
    if O and (O.W is None or O.W() is not W): empieza(W.cfg, W.ent, W.cfg.traza); mira(W)


def paso():
    """Entre pueblo y pueblo, por si el hilo que mira no ha tenido hueco."""
    if _O: _O.vuelta()


def fase(t):
    O = _O
    if O: O.vuelta(); O.di("fase", n=t)


def acaba(d=None, idioma="es"):
    """Último repaso. La obra entera se guarda con el mapa, para volver a verla."""
    O = _O
    if not O: return
    O.vuelta(True); O.di("fin")
    if d:
        with O.c: O.f.flush(); t = guardada(open(O.f.name, "rb").read())
        from .i18n import filename
        with gzip.open(os.path.join(d, filename("obra.json.gz", idioma)), "wb", 6) as f: f.write(t)


def guardada(t):
    """De todo lo contado, la obra del mapa que se escribe. Si se probaron otras variaciones y se volvió a una de antes, vale el relato de cuando se levantó, no el de cuando se repuso ya hecha."""
    P = [b'{"k":"mapa"' + q for q in t.split(b'{"k":"mapa"')[1:]]
    if not P: return t
    s = lambda q: (lambda m: (m["semilla"], m.get("traza", 0)))(json.loads(q[:q.index(b"\n")])); u = P[-1]; a = max((q for q in P if s(q) == s(u)), key=len)          # el más largo: un trazado que se dejó a medias porque no cabía lo pedido también cuenta el mismo mapa
    if a is u: return u
    fin = json.loads(a[a.rstrip().rfind(b"\n") + 1:])["t"]; return a + b"".join(json.dumps(q, ensure_ascii=False, separators=(",", ":")).encode() + b"\n" for q in ({"k": "fase", "t": fin, "n": "escribe"}, {"k": "fin", "t": fin}))


def alza(carpeta, n=LADO):
    """El relieve de un mapa ya escrito, leído de sus teselas."""
    import struct
    from pathlib import Path
    c = next(Path(carpeta).glob("Worlds/*/Terreno/.EditorData/Terreno.bterr"), None)
    if c is None: raise FileNotFoundError(carpeta)
    b = c.read_bytes(); N = struct.unpack("<I", b[b.index(b"HEAD") + 8:][:4])[0] - 1; T = N // 128; H = np.zeros((N + 1, N + 1), np.float32)
    for i in range(T * T): q = (c.parent / f"Terreno_{i}.bterr").read_bytes(); a = np.frombuffer(q[q.index(b"DATA") + 8:], "<f4"); m = int(round(len(a) ** .5)); y, x = divmod(i, T); H[y * 128:y * 128 + m, x * 128:x * 128 + m] = a.reshape(m, m)
    return {"lado": N * 2, **alturas(H, n)}
