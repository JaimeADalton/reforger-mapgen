"""Ejecuta cada prueba en su proceso y una copia de trabajo aislada."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    raiz = Path(__file__).resolve().parents[1]
    fallos = []
    with tempfile.TemporaryDirectory() as carpeta:
        base = Path(carpeta)
        for nombre in ("tests", "mapgen"):
            shutil.copytree(
                raiz / nombre,
                base / nombre,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
        env = {**os.environ, "PYTHONPATH": str(base), "PYTHONIOENCODING": "utf8"}
        env.pop("PYTHONOPTIMIZE", None)
        for k in (
            "MAPGEN_HIJO",
            "MAPGEN_LOTE",
            "MAPGEN_VIVO",
            "MAPGEN_TRABAJO",
            "MAPGEN_MALLA",
        ):
            env.pop(k, None)
        pruebas = sorted((base / "tests").glob("test_*.py"))
        if not pruebas:
            raise SystemExit("No se encontraron las pruebas")
        for prueba in pruebas:
            print(f"\n{prueba.name}", flush=True)
            r = subprocess.run(
                [sys.executable, "-u", str(prueba)], cwd=base, env=env, check=False
            )
            if r.returncode:
                fallos.append(prueba.name)
    print(f"{len(pruebas) - len(fallos)} de {len(pruebas)} archivos superados", *fallos)
    return int(bool(fallos))


if __name__ == "__main__":
    sys.exit(main())
