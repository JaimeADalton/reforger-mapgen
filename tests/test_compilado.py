"""Varios mapas a la vez en un equipo recién instalado: ninguno estropea el código compilado de los demás.

Uso:  python tests/test_compilado.py [carpeta del programa]
Copia el programa a una carpeta vacía, sin nada compilado, y lanza seis procesos a la vez; luego otra tanda con lo que ha quedado guardado.
Si una función se compila en dos versiones sin orden fijo, un proceso acaba cargando la de otro y el mapa se cae."""
import ast
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
PRUEBA = """
import sys, numpy as np
from mapgen import core, terrain
n = int(sys.argv[1]); r = np.random.default_rng(n); q = r.uniform(4, 400, (50, 2)); T = [np.float32, np.float64]; T = T if n % 2 else T[::-1]
for t in T:
    A = r.random((256, 256)).astype(t); core.bil(A, q); core.bil(A[::2, ::2], q); core.bil(A.T, q)
    b = np.zeros((96, 96), bool); b[0] = b[-1] = b[:, 0] = b[:, -1] = True; k = np.full(b.shape, .04, np.float32)
    h = terrain.evolve(np.where(b, 0, r.random(b.shape)), np.ones(b.shape, t), k, b, 16., 6, 12., k * 9, .11); assert np.isfinite(h).all()
print({f"{m.__name__}.{k}": len(f.signatures) for m in (core, terrain) for k, f in vars(m).items() if hasattr(f, "py_func") and hasattr(f, "signatures")})
"""


def tanda(d, n=6):
    e = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "NUMBA_CACHE_DIR")}; e.update(NUMBA_NUM_THREADS="2", PYTHONIOENCODING="utf8")
    P = [subprocess.Popen([sys.executable, "-c", PRUEBA, str(i)], cwd=d, env=e, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf8") for i in range(n)]
    return [(p.returncode, *s) for p in P for s in [p.communicate()]]


CAIDA = """
import ctypes, os, signal, sys, pathlib
p = pathlib.Path(sys.argv[1]); n = int(p.read_text()) if p.exists() else 0; p.write_text(str(n + 1))
if n < int(sys.argv[2]): ctypes.windll.kernel32.ExitProcess(ctypes.c_uint(0xC0000005)) if os.name == "nt" else os.kill(os.getpid(), signal.SIGSEGV)
sys.exit(int(sys.argv[3]))
"""


def relanza():
    """Un proceso que muere de golpe se repite; uno que termina, bien o mal, no."""
    sys.path.insert(0, str(RAIZ)); from mapgen.__main__ import insiste, muerto
    with tempfile.TemporaryDirectory(prefix="mapgen_") as d:
        for caen, sale, veces, fin in ((1, 0, 2, 0), (2, 0, 3, 0), (9, 0, 6, None), (0, 1, 1, 1)):
            p = Path(d) / f"{caen}_{sale}"; r = insiste([sys.executable, "-c", CAIDA, str(p), str(caen), str(sale)]); n = int(p.read_text())
            assert n == veces and (muerto(r) if fin is None else r == fin), f"{caen} caídas y salida {sale}: {n} intentos, código {r}"
    print("un proceso que muere de golpe se repite solo: correcto")


def main(origen=RAIZ):
    relanza()
    with tempfile.TemporaryDirectory(prefix="mapgen_") as d:
        shutil.copytree(Path(origen) / "mapgen", Path(d) / "mapgen", ignore=shutil.ignore_patterns("__pycache__"))
        for vez in ("sin nada compilado", "con lo compilado antes"):
            R = tanda(d); mal = [x for x in R if x[0]]
            assert not mal, f"{vez}: {len(mal)} de {len(R)} procesos se caen: {mal[0][2].strip().splitlines()[-1]}"
            suelto = {k: v for k, v in ast.literal_eval(R[0][1]).items() if v > 1 and k != "mapgen.core._tri"}; assert not suelto, f"funciones con varias versiones sin orden fijo: {suelto}"
            print(f"{vez}: {len(R)} procesos a la vez, todos correctos")


if __name__ == "__main__": main(*sys.argv[1:2])
