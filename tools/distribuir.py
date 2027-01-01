"""Crea y comprueba un ZIP desde los archivos de la entrega. Uso: python tools/distribuir.py destino.zip"""

import argparse
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def entregar(destino):
    carpetas = ("mapgen", "tests", "tools", "fotos")
    archivos = (
        "README.md",
        "README.es.md",
        "Install.bat",
        "Map Generator.bat",
        "docs/GUIDE.md",
        "docs/DESIGN.md",
        "docs/FACILITIES.md",
        "docs/GALLERY.md",
        "docs/GALERIA.md",
        "LICENSE",
        "requirements.txt",
        "Generador de mapas.bat",
        "Instalar.bat",
        "docs/GUIA.md",
        "docs/REGLAS.md",
        "docs/INSTALACIONES.md",
    )
    listado = subprocess.check_output(
        ["git", "ls-files", "-z", "--", *carpetas, *archivos], cwd=RAIZ
    )
    rutas = set(listado.decode("utf8").strip("\0").split("\0"))
    necesarios = set(archivos) | {
        "mapgen/cli.py",
        "mapgen/i18n.py",
        "mapgen/data/interfaz/en.json",
        "mapgen/data/interfaz/i18n.js",
        "tests/test_i18n.py",
        "tests/languages.cjs",
        "tests/language_exports.py",
        "mapgen/tactico.py",
        "tests/test_tactico.py",
        "tests/test_transito.py",
        "tests/test_mobiliario.py",
        "mapgen/mobiliario.py",
        "mapgen/alineacion.py",
        "mapgen/banco.py",
        "mapgen/navegacion.py",
        "mapgen/transito.py",
        "mapgen/tableros.py",
        "mapgen/data/banco/mundos.json",
        "mapgen/data/interfaz/transito.html",
        "mapgen/data/interfaz/transito.js",
        "tools/distribuir.py",
    }
    for sub in ("mapgen", "tests"):
        necesarios.update(
            f.relative_to(RAIZ).as_posix()
            for f in (RAIZ / sub).rglob("*")
            if f.is_file()
            and "__pycache__" not in f.parts
            and f.suffix in (".py", ".js", ".cjs", ".css", ".json", ".html", ".jpg")
        )
    if faltan := necesarios - rutas:
        raise SystemExit("Faltan archivos en Git: " + ", ".join(sorted(faltan)))
    with tempfile.TemporaryDirectory() as carpeta:
        base = Path(carpeta)
        archivo = base / "prueba.zip"
        with zipfile.ZipFile(archivo, "x", compression=zipfile.ZIP_DEFLATED) as z:
            for ruta in sorted(rutas):
                z.write(RAIZ / ruta, ruta)
        prueba = base / "Proyecto de prueba"
        with zipfile.ZipFile(archivo) as z:
            z.extractall(prueba)
        entorno = {**os.environ, "PYTHONPATH": str(prueba), "PYTHONIOENCODING": "utf8"}
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import mapgen.export, mapgen.interfaz, mapgen.tactico",
            ],
            cwd=prueba,
            env=entorno,
            check=True,
        )
        entorno.pop("PYTHONOPTIMIZE", None)
        for prueba_py in (
            "test_entrega.py", "test_tactico.py", "test_transito.py",
            "test_mobiliario.py", "test_i18n.py",
        ):
            subprocess.run(
                [sys.executable, "tests/" + prueba_py],
                cwd=prueba,
                env=entorno,
                check=True,
            )
        with destino.open("xb") as salida:
            salida.write(archivo.read_bytes())
        print(f"Entrega verificada, {len(rutas)} archivos en {destino}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destino", type=Path)
    entregar(parser.parse_args().destino)
