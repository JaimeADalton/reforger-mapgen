"""La misma semilla da el mismo mapa en cualquier proceso.

Uso:  python tests/test_semilla.py [semilla]
Python baraja el orden de los conjuntos en cada arranque. Se genera cada mapa en dos procesos con barajas distintas y se comparan el relieve,
los suelos y todas las capas, pieza a pieza: basta con que una regla recorra un conjunto sin ordenarlo para que salten."""
import json
import os
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(RAIZ)); CASOS = [("templado", "bocage costero"), ("montana", "alpino"), ("tropical", "selva de valles")]
HIJO = """
import sys, json, hashlib, numpy as np
from mapgen import generate
from mapgen.core import Config
from mapgen.repara import repara
W = generate(Config(seed=int(sys.argv[1]), entorno=sys.argv[2], variante=sys.argv[3], size=2048), lambda *a: None); repara(W)
h = lambda b: hashlib.sha1(b).hexdigest()[:12]; o = {"relieve": h(np.ascontiguousarray(W.H).tobytes()), "edificios": h(repr([(b["pf"], round(float(b["x"]), 3), round(float(b["z"]), 3)) for b in W.buildings]).encode())}
o.update({"suelo " + k: h(np.ascontiguousarray(A).tobytes()) for k, A in W.surf.items()}); o.update({"capa " + l: h(repr([(str(q[0]), *(round(float(x), 3) for x in q[1:8]), str(q[8])) for q in Q]).encode()) for l, Q in W.items.items()}); print("@" + json.dumps(o))
"""


def lanza(semilla, caso, baraja):
    e = {**os.environ, "PYTHONHASHSEED": str(baraja), "PYTHONIOENCODING": "utf8", "NUMBA_NUM_THREADS": "3"}; return subprocess.Popen([sys.executable, "-c", HIJO, str(semilla), *caso], cwd=RAIZ, env=e, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf8")


def main(semilla=3):
    P = [(c, b, lanza(semilla, c, b)) for c in CASOS for b in (0, 4242)]; R = {}; mal = []
    for c, b, p in P:
        s, err = p.communicate(); assert p.returncode == 0, err[-600:]
        R[c, b] = json.loads(next(l for l in s.splitlines() if l.startswith("@"))[1:])
    for c in CASOS: a, b = R[c, 0], R[c, 4242]; d = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k)); mal += [f"{c}: {d}"] * bool(d); print(f"{' · '.join(c)}: {len(a)} capas comparadas, {len(d)} distintas")
    assert not mal, mal; otra_traza(semilla)


def otra_traza(semilla):
    """Cuando un trazado sale con un defecto se prueba otro sobre el mismo relieve: lo que se anunció antes de generar sigue valiendo."""
    import numpy as np
    from mapgen import generate, network
    from mapgen.core import Config
    class Basta(Exception): pass
    R = []; real = network.build
    def mira(W): R.append((W.H.copy(), {k: getattr(W.cfg, k) for k in ("relief", "sea_side", "forest", "biggest", "nuclei_km2")})); real(W); R[-1] += ([tuple(n["p"]) for n in W.nuclei],); raise Basta
    network.build = mira
    try:
        for t in (0, 1, 0):
            try: generate(Config(seed=semilla, size=2048, entorno="templado", variante="bocage costero"), traza=t)
            except Basta: pass
    finally: network.build = real
    a, b, c = R; assert (a[0] == b[0]).all() and a[1] == b[1], "otra traza no puede cambiar el relieve"; assert a[2] != b[2], "otra traza tiene que mover los pueblos"; assert (a[0] == c[0]).all() and a[2] == c[2]; print("otra traza: mismo relieve, otros pueblos")


if __name__ == "__main__": main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
