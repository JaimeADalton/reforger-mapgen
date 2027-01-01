"""Nombres, reservas y publicación local de mapas. Los lectores solo ven proyectos terminados."""

import hashlib
import json
import os
import re
import tempfile
import unicodedata
from contextlib import contextmanager
from itertools import count
from pathlib import Path


def limpio(texto):
    base = unicodedata.normalize("NFKD", str(texto or ""))
    base = "".join(c for c in base if not unicodedata.combining(c))
    return re.sub(r"[^A-Za-z0-9]+", "_", base).strip("_")[:60].rstrip("_")


def nombre(texto):
    n = limpio(texto)
    if not n or re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", n, re.I):
        raise ValueError(
            "Elige otro nombre para el mapa. Debe contener letras o cifras y no estar reservado por Windows."
        )
    return n


def candidatos(texto):
    base = nombre(texto)
    yield base
    for i in count(2):
        sufijo = f"_{i}"
        yield base[: 60 - len(sufijo)].rstrip("_") + sufijo


def ocupado(raiz, n):
    return (raiz / n).exists() or (raiz / (".reserva-" + n.casefold())).exists()


@contextmanager
def proyecto(salida, texto, *, exacto=False):
    """Reserva entre procesos. La zona de preparación se encuentra en el mismo volumen."""
    raiz = Path(salida)
    raiz.mkdir(parents=True, exist_ok=True)
    usados = {p.name.casefold() for p in raiz.iterdir()}
    for n in candidatos(texto):
        destino = raiz / n
        reserva = raiz / (".reserva-" + n.casefold())
        if n.casefold() not in usados:
            try:
                reserva.mkdir()
            except FileExistsError:
                pass
            else:
                if not destino.exists():
                    break
                reserva.rmdir()
        if exacto:
            raise FileExistsError(
                f"Se ha ocupado el nombre «{n}». Vuelve a poner el mapa en cola."
            )
    try:
        if exacto:
            (reserva / "ejecucion").write_text(os.environ["MAPGEN_TRABAJO"], "ascii")
        with tempfile.TemporaryDirectory(dir=reserva, prefix="obra-") as base:
            carpeta = Path(base) / n
            yield carpeta, destino
            if destino.exists():
                raise FileExistsError(f"Ya existe {destino}. No se ha sustituido.")
            carpeta.rename(destino)
    finally:
        if exacto:
            (reserva / "ejecucion").unlink(missing_ok=True)
        reserva.rmdir()


def recoge(raiz, nombre, id_trabajo):
    """Un hijo terminado por Windows no ejecuta finally. Solo se recoge la reserva propia."""
    import shutil

    reserva = raiz / (".reserva-" + nombre.casefold())
    try:
        if reserva.resolve().parent != raiz.resolve() or reserva.is_symlink():
            return
        if (reserva / "ejecucion").read_text("ascii") != id_trabajo:
            return
        shutil.rmtree(reserva)
    except OSError:
        return


@contextmanager
def atomico(ruta):
    """Guarda en un archivo contiguo. El lector conserva la versión previa hasta el cierre."""
    ruta = Path(ruta)
    fd, f = tempfile.mkstemp(dir=ruta.parent, suffix=ruta.suffix)
    os.close(fd)
    temporal = Path(f)
    try:
        yield temporal
        temporal.replace(ruta)
    finally:
        temporal.unlink(missing_ok=True)


def guarda_json(ruta, datos):
    with atomico(ruta) as f:
        f.write_text(
            json.dumps(
                datos, ensure_ascii=False, indent=1, default=str, allow_nan=False
            ),
            "utf8",
        )


def huella(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def bloqueo(ruta, *, segundos=0):
    """El núcleo libera la reserva aunque el proceso muera. El archivo queda para evitar carreras al borrarlo."""
    import time
    fin = time.monotonic() + segundos
    with Path(ruta).open("a+b") as archivo:
        if os.name == "nt":
            import msvcrt
            def toma():
                archivo.seek(0)
                msvcrt.locking(archivo.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            def toma():
                fcntl.flock(archivo.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                toma()
                break
            except OSError as exc:
                import errno
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                if time.monotonic() >= fin:
                    raise BlockingIOError("Operación en curso") from exc
                time.sleep(.05)
        yield


def inventario(mapa):
    """Incluye el padre de la misión incluso si el mundo base se llama GameMaster."""
    mundo = mapa / "Worlds"
    gm = mundo / "GameMaster"
    capa = gm / f"GM_{mapa.name}_Layers/default.layer"
    nav = gm / "Navmeshes"
    return {
        f.relative_to(mapa).as_posix(): huella(f)
        for f in [mapa / "addon.gproj", *mundo.rglob("*")]
        if f.is_file() and f != capa and nav not in f.parents
    }


def manifiesto(mapa):
    """Archivos publicados. La capa de IA es mutable y se comprueba junto con su malla."""
    from . import i18n
    ficha = i18n.find(mapa, "informe.json").name
    capa = f"Worlds/GameMaster/GM_{mapa.name}_Layers/default.layer"
    return {
        f.relative_to(mapa).as_posix(): huella(f)
        for f in mapa.rglob("*")
        if f.is_file()
        and f.relative_to(mapa).as_posix() not in (ficha, capa)
        and mapa / "Worlds/GameMaster/Navmeshes" not in f.parents
    }


def confirma(mapa, informe, identificador):
    if not identificador or informe.get("ejecucion") != identificador or informe.get("nombre") != mapa.name:
        return False
    publicacion = informe.get("publicacion")
    if not isinstance(publicacion, dict) or publicacion.get("version") != 1:
        return False
    comprueba(mapa)
    return publicacion.get("archivos") == manifiesto(mapa)


def comprueba(mapa):
    n = mapa.name
    # La escena raíz de Enfusion se exporta vacía. Sus entidades están en las capas.
    if not (mapa / f"Worlds/{n}/{n}.ent").is_file():
        raise OSError("Falta la entidad del mundo base")
    necesarios = [
        "addon.gproj",
        f"Worlds/{n}/{n}.ent.meta",
        f"Worlds/{n}/Terreno/Terreno.terr",
        f"Worlds/{n}/{n}_Layers/default.layer",
        f"Worlds/GameMaster/GM_{n}.ent",
        f"Worlds/GameMaster/GM_{n}_Layers/default.layer",
        f"Missions/GM_{n}.conf",
    ]
    for nombre in necesarios:
        if not (mapa / nombre).stat().st_size:
            raise OSError(f"Archivo vacío en la exportación: {nombre}")


def lee_informe(ruta):
    """Valida la ficha mínima compartida por el registro y el navegador. Admite informes antiguos."""

    def invalido(x):
        raise ValueError(f"Número no finito en el informe: {x}")

    def flotante(x):
        import math

        v = float(x)
        return v if math.isfinite(v) else invalido(x)

    datos = json.loads(
        ruta.read_text("utf-8-sig"), parse_constant=invalido, parse_float=flotante
    )
    if not isinstance(datos, dict) or not all(
        isinstance(datos.get(k), str) for k in ("entorno", "variante")
    ):
        raise ValueError("Falta el entorno o la variante")
    if (
        type(datos.get("semilla")) is not int
        or type(datos.get("lado_m")) is not int
        or datos["lado_m"] <= 0
    ):
        raise ValueError("Falta el tamaño o la semilla")
    for campo in (
        "parametros",
        "fijado",
        "orografia",
        "auditoria",
        "balance",
        "receta",
    ):
        if not isinstance(datos.get(campo, {}), dict):
            raise ValueError(f"Campo inválido: {campo}")
    for campo in ("segundos", "edificios", "puentes", "km_de_via"):
        if campo in datos and not isinstance(datos[campo], (int, float)):
            raise ValueError(f"Número inválido: {campo}")
    if not isinstance(datos.get("instalaciones", []), list) or not isinstance(
        datos.get("paquetes", []), list
    ):
        raise ValueError("Inventario no válido")
    if any(
        not isinstance(i, dict) or not isinstance(i.get("tipo"), str)
        for i in datos.get("instalaciones", [])
    ):
        raise ValueError("Instalación sin tipo")
    return datos
