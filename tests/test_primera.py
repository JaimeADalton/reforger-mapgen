"""A la primera: un solo trazado por mapa, sin fallos, sin vías que crucen el agua sin puente y sin calzadas plegadas.

Uso:  python tests/test_primera.py [cuántos a la vez]
Son las semillas que antes obligaban a tirar el mapa y volver a empezar. Cada una guarda un caso distinto: la acera que no llegaba al cruce, el paseo escalonado en
un río con caída, el estrecho con un risco enfrente, la zona industrial por debajo de su carretera, la calle que no se podía subir, la ronda que acaba donde empieza."""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DURO = "silueta=colinas relief=1200 montanas=8 rios=3 lagos=2"; HONDO = "relief=900 rios=3 valles=3"
CASOS = [("templado", "valle fluvial", 11957, DURO + " sea_side=n"), ("mediterraneo", "calas", 906, "encuentro=juntos rios=4"), ("montana", "gran valle", 3001, HONDO), ("tropical", "selva de valles", 3012, DURO), ("urbano", "ciudad del río", 903, "montanas=6 valles=3"), ("mediterraneo", "isla", 524, ""), ("costero", "archipiélago", 528, ""), ("mediterraneo", "calas", 3006, DURO)]


def main(m=4):
    env = {**os.environ, "PYTHONIOENCODING": "utf8", "NUMBA_NUM_THREADS": str(max(2, (os.cpu_count() or 8) // (m + 1)))}; q = list(CASOS); V = []; mal = []; t0 = time.time()
    with tempfile.TemporaryDirectory() as d:
        while q or V:
            while q and len(V) < m: e, v, s, f = c = q.pop(0); n = f"m{s}"; V.append((c, n, subprocess.Popen([sys.executable, "-m", "mapgen", "nuevo", "--entorno", e, "--variante", v, "--semilla", str(s), "--tamano", "2048", "--sin-malla", "--salida", str(Path(d) / n), "--nombre", n, *(["--fijar", *f.split()] if f else [])], cwd=RAIZ, env=env, stdout=open(Path(d) / f"{n}.log", "w", encoding="utf8"), stderr=subprocess.STDOUT)))
            time.sleep(.5)
            for x in [x for x in V if x[2].poll() is not None]:
                V.remove(x); c, n, p = x; t = (Path(d) / f"{n}.log").read_text("utf8", "replace"); I = json.loads((Path(d) / n / n / "informe.json").read_text("utf8")) if not p.returncode else None; k = len(re.findall(r"\] terreno$", t, re.M)); A = I["auditoria"] if I else {"fallos": -1, "detalle": t[-500:]}
                print(f"[{time.time() - t0:4.0f} s] {c[1]} {c[2]}: {k} trazado, {A['fallos']} fallos {A['detalle'] or ''}", flush=True); mal += [f"{c[:3]}: {k} trazados"] * (k != 1) + [f"{c[:3]}: {A['detalle']} {A.get('ejemplos', '')}"] * bool(A["fallos"])
    assert not mal, "\n".join(mal); print("todos a la primera")


if __name__ == "__main__": main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
