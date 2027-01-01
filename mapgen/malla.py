"""La malla de navegación: por dónde pueden andar los soldados y rodar los vehículos de la IA.

No la calcula este programa, sino el Workbench del juego, con su propia orden (`-wbModule=NavmeshGeneratorMain -autogenerate`).
Aquí se prepara el mapa para recibirla, se abre el Workbench, se espera a que acabe y se comprueba que la malla ha quedado escrita.
Sirve para cualquier mapa ya hecho, sin volver a generarlo, y del mapa solo toca la entidad de la IA de su mundo de Game Master."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

EXE, BASE = "ArmaReforgerWorkbenchSteamDiag.exe", "58D0FB3206B6F859"
IA = 'SCR_AIWorld : "{E0A05C76552E7F58}Prefabs/AI/SCR_AIWorld.et" {'
# proyecto de malla del juego → cómo se llama aquí y qué componente de la entidad la guarda
CAPAS = {"Soldiers": ("soldados", "5584F30E67F617AD", "NavmeshWorld", "50FC63BEBE3973C5"), "BTRlike": ("vehículos", "5584F30EEFEE1223", "ChimeraNavmeshWorld", "50FC63BEBE3973C5"), "LowRes": ("trayectos largos", "5C8C9B750D124A63", "NavmeshWorld", "5C8C9B750B60C6E2")}
ESPERA = 6 * 3600.


class SinMalla(Exception):
    """No se ha podido, y por qué, dicho para quien usa el programa."""


def steam():
    """Las bibliotecas de Steam de este equipo."""
    import winreg
    o = []
    for h, k, v in ((winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath"), (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath")):
        try: r = Path(winreg.QueryValueEx(winreg.OpenKey(h, k), v)[0])
        except OSError: continue
        o.append(r)
        try: o += [Path(q.replace("\\\\", "\\")) for q in re.findall(r'"path"\s+"([^"]+)"', (r / "steamapps/libraryfolders.vdf").read_text("utf8", "replace"))]
        except OSError: pass
    return list(dict.fromkeys(o))


def documentos():
    import winreg
    try: return Path(os.path.expandvars(winreg.QueryValueEx(winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders"), "Personal")[0]))
    except OSError: return Path.home() / "Documents"


def workbench():
    """El programa del Workbench y la carpeta de datos del juego, o ninguno."""
    if os.name != "nt": return None, None
    B = steam(); w = [Path(os.environ["MAPGEN_WORKBENCH"])] if os.environ.get("MAPGEN_WORKBENCH") else [b / "steamapps/common/Arma Reforger Tools/Workbench" / EXE for b in B]
    return next((x for x in w if x.is_file()), None), next((x for x in (b / "steamapps/common/Arma Reforger/addons" for b in B) if (x / "data").is_dir()), None)


def abiertos():
    """¿Están el Workbench o el juego abiertos? Son de quien usa el equipo: no se tocan ni se les hace competencia."""
    r = subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, text=True, errors="replace", creationflags=0x08000000).stdout.lower(); return any(x in r for x in ("armareforger", "enfusion"))


def paquetes(gproj):
    """Dónde está cada paquete que usa el mapa, con los que esos usan a su vez."""
    D = [d for q in ("ArmaReforger", "ArmaReforgerWorkbench") for d in [documentos() / "My Games" / q / "addons"] if d.is_dir()]; hay = {}
    for d in D:
        for f in d.iterdir():
            if (m := re.search(r"_([0-9A-F]{16})$", f.name)) and f.is_dir(): hay.setdefault(m[1], f)
    dep = lambda t: re.findall(r'"([0-9A-F]{16})"', (re.search(r"Dependencies\s*\{(.*?)\}", t, re.S) or [0, ""])[1]); cola = dep(gproj.read_text("utf8")); o = {}; falta = []
    while cola:
        g = cola.pop()
        if g == BASE or g in o: continue
        if g not in hay: falta.append(g); continue
        o[g] = hay[g]
        try: cola += dep((hay[g] / "addon.gproj").read_text("utf8", "replace"))
        except OSError: pass
    if falta: raise SinMalla(f"Faltan por descargar {len(falta)} paquetes del Workshop que usa este mapa ({', '.join(falta)}). Ábrelo una vez en el Workbench o descárgalos en el juego.")
    return o


def rutas(M): n = M.name; return {k: f"Worlds/GameMaster/Navmeshes/{n}_{k}.nmn" for k in CAPAS}


def falta():
    """Qué impide calcular mallas en este equipo; vacío si nada."""
    exe, juego = workbench(); return "Hace falta Arma Reforger Tools, que se instala gratis desde Steam." if exe is None else "No encuentro la carpeta de Arma Reforger en Steam." if juego is None else ""


NAV = Path("Worlds/GameMaster/Navmeshes")
FICHA = "mapgen-malla.json"


def _capa(M):
    mundo = next(M.glob("Worlds/GameMaster/GM_*.ent"), None)
    if mundo is None or not (M / "addon.gproj").is_file():
        raise SinMalla("Esa carpeta no es un mapa del generador.")
    return mundo.with_name(mundo.stem + "_Layers") / "default.layer"


def _comprueba_indice(indice, tiles):
    """Contrasta las referencias TFHE del índice EV2 con los contenedores NAVD de Workbench."""
    import struct
    b = indice.read_bytes()
    if (len(b) < 76 or b[:4] != b"EV\x02\x00" or b[40:44] != b"FORM" or
            b[48:56] != b"NAVMTFHE" or int.from_bytes(b[44:48], "big") != len(b)-48 or
            int.from_bytes(b[56:60], "big") != len(b)-60 or
            int.from_bytes(b[28:32], "little") * 16 != len(b)-60):
        raise SinMalla(f"Índice de navegación desconocido o truncado: {indice.name}")
    ficheros = set()
    for i, (_, _, archivo, posicion) in enumerate(struct.iter_unpack("<4I", memoryview(b)[60:])):
        if (archivo, posicion) != divmod(i, 100):
            raise SinMalla(f"Referencia de navegación inválida en {indice.name}")
        ficheros.add(archivo)
    if {t.name for t in tiles} != {f"navData_{i}.ntile" for i in ficheros}:
        raise SinMalla(f"Las teselas no coinciden con el índice de {indice.name}.")
    for t in tiles:
        with t.open("rb") as stream:
            h = stream.read(20)
        if (h[:4] != b"FORM" or h[8:16] != b"NAVDTIHE" or
                int.from_bytes(h[4:8], "big")+8 != t.stat().st_size or
                not 0 < int.from_bytes(h[16:20], "big") <= t.stat().st_size-20):
            raise SinMalla(f"Tesela truncada o desconocida: {t.name}")


def _contenido(M, *, calcular=True, validar=False):
    from .entrega import huella
    datos = {}
    cantidades = {}
    for tipo, ruta in rutas(M).items():
        indice = M / ruta
        tiles = list((indice.parent / ".NavData" / indice.stem).glob("*.ntile"))
        if not tiles:
            raise SinMalla(f"Faltan las teselas de {tipo}.")
        if validar:
            _comprueba_indice(indice, tiles)
        cantidades[tipo] = len(tiles)
        for f in [indice, M / (ruta + ".meta"), *tiles]:
            if not f.is_file() or not f.stat().st_size:
                raise SinMalla(f"Archivo de malla incompleto: {f.name}")
            datos[f.relative_to(M).as_posix()] = huella(f) if calcular else None
    return datos, cantidades


def estado(mapa):
    """Los proyectos anteriores se pueden consultar sin modificarlos ni certificar teselas desconocidas."""
    from .entrega import inventario
    M = Path(mapa)
    try:
        if _diario(M).exists():
            return "instalación pendiente"
        if not (M / NAV).is_dir():
            return "ausente"
        capa = _capa(M).read_text("utf8")
        if not all(p in capa for p in rutas(M).values()):
            return "sin enlazar"
        ficha = M / NAV / FICHA
        ref = json.loads(ficha.read_text("utf8")) if ficha.is_file() else {}
        if not isinstance(ref, dict): return "incompleta"
        moderna = ref.get("version") == 2
        datos, cantidades = _contenido(M, calcular=moderna, validar=moderna)
        for p in rutas(M).values():
            m = re.search(r'NavmeshFile\s+"(\{[0-9A-Fa-f]{16}\})' + re.escape(p) + '"', capa)
            if not m or m[1]+p not in (M / (p + ".meta")).read_text("utf8"):
                return "sin enlazar"
        if not moderna:
            return "anterior sin verificar"
        if ref["archivos"] != datos or ref["teselas"] != cantidades:
            return "incompleta"
        if ref["geometria"] != inventario(M) or ref["capa"] != capa:
            return "obsoleta"
        return "verificada"
    except (SinMalla, OSError, ValueError, KeyError, TypeError):
        return "incompleta"


def tiene(M):
    return estado(M) == "verificada"


def avisos(M):
    try:
        datos = json.loads((Path(M) / NAV / FICHA).read_text("utf8"))["motor"]["avisos"]
        return [aviso for aviso in datos if isinstance(aviso, dict)] if isinstance(datos, list) else []
    except (OSError, ValueError, KeyError, TypeError):
        return []


def diagnostico(registro, duracion):
    """Guarda solo los diagnósticos del mapa, sin rutas del perfil de Steam."""
    version = re.search(r"Creating game instance.*?version ([\d.]+)", registro)
    fase = 0
    tiempos, aperturas = {}, {}
    alertas = []
    centro = ""
    for linea in registro.splitlines():
        # Init enumera las tres capas al abrir, antes de calcular la primera.
        capa = tuple(CAPAS)[min(fase, len(CAPAS) - 1)]
        if "Generation finished!" in linea:
            if t := re.search(r"Total time: (\d+) hours (\d+) minutes and (\d+) seconds", linea):
                tiempos[capa] = int(t[1]) * 3600 + int(t[2]) * 60 + int(t[3])
            fase += 1
            continue
        if "Unable to open navmesh file" in linea:
            recurso = next((k for k in CAPAS if f"_{k}.nmn" in linea), "otra")
            aperturas[recurso] = aperturas.get(recurso, 0) + 1
            continue
        if "Failed to load Navmesh from file! Will initialize empty navmesh world" in linea:
            continue
        if "Center terrain block" in linea:
            centro = linea.split("Center", 1)[-1][:120]
        if "Could not prepare erode" in linea:
            alertas.append({"tipo": "erosión de navegación", "capa": capa, "pasada": fase + 1})
        elif "PATHFINDING" in linea and "(E):" in linea:
            alertas.append({"tipo": "error de navegación", "capa": capa, "pasada": fase + 1})
        if "Discarded collection" in linea:
            alertas.append({"tipo": "vegetación descartada", "bloque": centro, "coleccion": linea.split("Discarded collection")[-1].strip()[:160]})
        if m := re.search(r"Leaf (\d+) Ents (\d+) (.+)", linea):
            alertas.append({"tipo": "densidad", "hoja": int(m[1]), "entidades": int(m[2]), "limites": m[3][:140]})
    return {"version": version[1] if version else None, "segundos": round(duracion, 2),
            "segundos_por_capa": tiempos, "indices_al_iniciar": aperturas, "avisos": alertas}


def _firma_nav(nav):
    from .entrega import huella
    if not nav.exists():
        return None
    if not nav.is_dir():
        raise SinMalla("La ruta de navegación no es una carpeta.")
    return {f.relative_to(nav).as_posix(): huella(f) for f in nav.rglob("*") if f.is_file()}


def _conserva(M, copia, firmas):
    """Solo las teselas, índices y metadatos de estas tres mallas pertenecen al generador."""
    for rel in firmas or ():
        parte = Path(rel)
        if rel == FICHA:
            continue
        propio = False
        for ruta in rutas(M).values():
            indice = Path(ruta)
            if rel in (indice.name, indice.name + ".meta") or (
                parte.parent == Path(".NavData") / indice.stem and
                re.fullmatch(r"navData_\d+\.ntile", parte.name)
            ):
                propio = True
                break
        if not propio:
            destino = copia / NAV / parte
            destino.parent.mkdir(parents=True, exist_ok=True)
            if destino.exists():
                raise SinMalla(f"Conflicto con un recurso de navegación anterior: {rel}")
            shutil.copy2(M / NAV / parte, destino)


def _diario(M):
    return M.parent / (".malla-" + M.name.casefold() + ".pendiente.json")


def _reserva(M):
    from .entrega import bloqueo
    return bloqueo(M.parent / (".malla-" + M.name.casefold() + ".lock"))


def _recupera(M, log):
    """Reanudable. No sobrescribe cambios manuales ni acepta rutas ajenas al respaldo."""
    from .entrega import huella, atomico
    diario = _diario(M)
    if not diario.is_file():
        return False
    try:
        datos = json.loads(diario.read_text("utf8"))
        nombre = datos["respaldo"]
        if not re.fullmatch(r"\.respaldo-" + re.escape(M.name) + r"-[a-z0-9_]+", nombre):
            raise ValueError
        carpeta = M.parent / nombre
        original = carpeta / "Navmeshes"
        anterior = carpeta / "default.layer"
        if carpeta.resolve() != carpeta or not carpeta.is_dir() or huella(anterior) != datos["antes"]:
            raise ValueError
        capa = _capa(M)
        actual = huella(capa)
        destino = M / NAV
        firma = _firma_nav(destino)
        previa = datos["previa"]
        if actual not in (datos["antes"], datos["despues"]):
            raise SinMalla(f"Se editó la capa tras la interrupción. Revisa {carpeta}.")
        if previa is not None and not original.exists():
            if firma != previa:
                raise SinMalla(f"No se reconoce la malla anterior. Revisa {carpeta}.")
        else:
            if _firma_nav(original) != previa:
                raise SinMalla(f"Se editó el respaldo. Revisa {carpeta}.")
            if firma is not None:
                if firma != datos["nueva"]:
                    raise SinMalla(f"Se editó la malla durante la instalación. Revisa {carpeta}.")
                destino.rename(carpeta / "interrumpida")
            if previa is not None:
                original.rename(destino)
        if actual != datos["antes"]:
            with atomico(capa) as temporal:
                shutil.copyfile(anterior, temporal)
        diario.unlink()
        log(f"malla: recuperado el estado anterior. Copia en {carpeta}")
        return True
    except (ValueError, KeyError, TypeError) as exc:
        raise SinMalla(f"No se puede identificar el respaldo de {diario.name}.") from exc


def recupera(mapa, log=print):
    M = Path(mapa).resolve()
    try:
        with _reserva(M):
            return _recupera(M, log)
    except BlockingIOError as exc:
        raise SinMalla("Este mapa tiene otra operación de malla en curso.") from exc


_SIN_CAPTURA = object()


def _instala(M, copia, capa, antes, log, *, previa=_SIN_CAPTURA):
    """La desaparición del diario confirma el intercambio de ambos recursos."""
    from .entrega import guarda_json, huella
    destino, nueva = M / NAV, copia / NAV
    temporal = _capa(copia)
    if previa is _SIN_CAPTURA:
        previa = _firma_nav(destino)
    carpeta = Path(tempfile.mkdtemp(prefix=f".respaldo-{M.name}-", dir=M.parent))
    anterior = carpeta / "default.layer"
    anterior.write_bytes(antes)
    diario = _diario(M)
    if diario.exists():
        raise SinMalla("Hay una instalación pendiente de recuperación.")
    datos = dict(respaldo=carpeta.name, previa=previa, nueva=_firma_nav(nueva),
                 antes=huella(anterior), despues=huella(temporal))
    if capa.read_bytes() != antes or _firma_nav(destino) != previa:
        raise SinMalla("Cambió la navegación. No se ha instalado la nueva malla.")
    guarda_json(diario, datos)
    try:
        if previa is not None:
            destino.rename(carpeta / "Navmeshes")
            if _firma_nav(carpeta / "Navmeshes") != previa:
                (carpeta / "Navmeshes").rename(destino)
                diario.unlink()
                raise SinMalla("La malla cambió durante la publicación. Se conserva la edición.")
        nueva.rename(destino)
        if capa.read_bytes() != antes:
            raise SinMalla("Se ha editado la capa durante la publicación.")
        temporal.replace(capa)
        diario.unlink()
    except BaseException:
        _recupera(M, log)
        raise
    if previa is not None:
        log(f"malla: respaldo anterior en {carpeta}")
    else:
        try:
            anterior.unlink()
            carpeta.rmdir()
        except OSError:
            pass


def genera(mapa, log=print, sigue=lambda: True, espera=ESPERA):
    M = Path(mapa).resolve()
    capa = _capa(M)
    try:
        with _reserva(M):
            _recupera(M, log)
            return _genera(M, capa, log, sigue, espera)
    except BlockingIOError as exc:
        raise SinMalla("Este mapa tiene otra operación de malla en curso.") from exc
    except OSError as exc:
        raise SinMalla(f"No se pudo completar la malla: {exc}") from exc


def _genera(M, capa, log, sigue, espera):
    from .entrega import guarda_json, inventario
    if tiene(M):
        log("malla: este mapa ya la tiene")
        return False
    if q := falta():
        raise SinMalla(q)
    if abiertos():
        raise SinMalla("El juego o el Workbench están abiertos. Ciérralos y vuelve a pedirla.")
    antes = capa.read_bytes()
    enlaza(antes.decode("utf8").replace("\r\n", "\n"), M)
    geometria = inventario(M)
    previa = _firma_nav(M / NAV)
    with tempfile.TemporaryDirectory(dir=M.parent, prefix=".nav-") as temporal:
        copia = Path(temporal) / M.name
        shutil.copytree(M, copia, ignore=shutil.ignore_patterns("Navmeshes", "*.rdb"))
        motor = _calcula(copia, log, sigue, espera)
        archivos, teselas = _contenido(copia, validar=True)
        _conserva(M, copia, previa)
        guarda_json(copia / NAV / FICHA, {"version": 2, "geometria": geometria, "capa": _capa(copia).read_text("utf8"),
                                         "archivos": archivos, "teselas": teselas, "motor": motor})
        if not tiene(copia):
            raise SinMalla("La malla calculada no coincide con los recursos del mapa.")
        if antes != capa.read_bytes() or geometria != inventario(M) or previa != _firma_nav(M / NAV):
            raise SinMalla("El mapa cambió durante el cálculo. Se conserva la versión actual.")
        if not sigue():
            raise SinMalla("Cancelada.")
        _instala(M, copia, capa, antes, log, previa=previa)
        n = len(motor["avisos"])
        log(f"malla: índices y archivos verificados, {sum(teselas.values())} teselas, {n} {'aviso' if n == 1 else 'avisos'} del motor")
        return True


def enlaza(t, M):
    """La capa del mundo con la malla declarada en su entidad de la IA. Si ya la declara otra, se respeta."""
    from .export import meta
    g = lambda p: hashlib.sha256(f"malla/{M.name}/{p}".encode()).hexdigest()[:16].upper(); R = rutas(M); metas = {p + ".meta": meta(g(p), p, "NavMeshResourceClass") for p in R.values()}
    if "NavmeshFile " in t:
        if all(p in t for p in R.values()): return t, metas
        raise SinMalla("Este mapa ya tiene enlazada otra malla, hecha a mano: no la toco.")
    if t.count(IA) != 1 or not re.search(re.escape(IA) + r"\s*\}", t): raise SinMalla("La entidad de la IA de este mapa se ha cambiado a mano: no la toco.")
    c = "".join(f'  NavmeshWorldComponent "{{{a}}}" {{\n   NavmeshSettings {b} "{{{w}}}" {{\n    NavmeshFilesConfig BaseNavmeshFilesConfig "{{{g(k)}}}" {{\n     NavmeshFile "{{{g(R[k])}}}{R[k]}"\n    }}\n   }}\n  }}\n' for k, (_, a, b, w) in CAPAS.items())
    return re.sub(re.escape(IA) + r"\s*\}", lambda _: f"{IA}\n components {{\n{c} }}\n}}", t), metas


def _calcula(mapa, log, sigue, espera):
    """Calcula la malla de un mapa ya escrito. Si algo falla, o deja de interesar, el mapa queda como estaba."""
    M = Path(mapa).resolve(); gp = M / "addon.gproj"; mundo = next(M.glob("Worlds/GameMaster/GM_*.ent"), None)
    if not gp.is_file() or mundo is None: raise SinMalla("Esa carpeta no es un mapa del generador.")
    exe, juego = workbench()
    P = paquetes(gp); capa = mundo.with_name(mundo.stem + "_Layers") / "default.layer"; antes = capa.read_bytes(); t, metas = enlaza(antes.decode("utf8").replace("\r\n", "\n"), M); N = M / "Worlds/GameMaster/Navmeshes"; T = Path(tempfile.mkdtemp(prefix="mapgen_malla_")); enlaces = []; p = None; t0 = time.time()
    try:
        import _winapi
        (T / "paquetes").mkdir()
        for g, d in P.items(): _winapi.CreateJunction(str(d), str(T / "paquetes" / d.name)); enlaces.append(T / "paquetes" / d.name)          # solo los que usa: el Workbench lee todos los que ve, y con mil tarda medio minuto más
        N.mkdir(exist_ok=True); capa.write_bytes(t.encode("utf8")); [(M / k).write_text(v, encoding="utf8", newline="\n") for k, v in metas.items()]
        (T / "ajustes.ini").write_text("[Workbench]\nlegacyOptionsLoaded=true\n\n[World%20Editor]\nlegacyOptionsLoaded=true\n", encoding="utf8"); si = subprocess.STARTUPINFO(); si.dwFlags = 1; si.wShowWindow = 7
        log("malla: abriendo el mapa en el Workbench")
        p = subprocess.Popen([str(exe), "-gproj", str(gp), "-addonsDir", f"{juego},{T / 'paquetes'}", "-profile", str(T / "perfil"), "-forceSettings", str(T / "ajustes.ini"), "-noBackend", "-noSound", "-noThrow", "-noFocus", "-wbModule=NavmeshGeneratorMain", "-run", "-autogenerate", mundo.relative_to(M).as_posix(), "ALL"], cwd=exe.parent, startupinfo=si, creationflags=0x4000)
        hechas = 0; fin = False
        while p.poll() is None:
            r = _registro(T); n = r.count("Generation finished!")
            if "Navmesh Init 'LowRes'" in r and n >= hechas and n < 3: log(f"malla: calculando la de {[q[0] for q in CAPAS.values()][n]}"); hechas = n + 1
            if "Navmesh autogeneration is finished" in r and not fin: fin = time.time()
            if fin and time.time() - fin > 60: p.terminate()
            if time.time() - t0 > espera: raise SinMalla("El Workbench no ha terminado a tiempo.")
            if not sigue(): raise SinMalla("Cancelada.")
            time.sleep(1.)
        r = _registro(T)
        if p.returncode or r.count("Generation finished!") < len(CAPAS) or "Navmesh autogeneration is finished" not in r: raise SinMalla("El Workbench se cerró sin terminar la malla. " + next((l.split("(E):")[-1].strip()[:160] for l in reversed(r.splitlines()) if "(E):" in l and "PATHFINDING" in l), f"Salió con el código {p.returncode}."))
        return diagnostico(r, time.time() - t0)
    finally:
        if p and p.poll() is None: p.terminate(); p.wait(30)
        for e in enlaces:                                      # se quita el enlace, nunca lo que hay detrás
            try: os.rmdir(e)
            except OSError: pass
        if not any(os.path.lexists(e) for e in enlaces): shutil.rmtree(T, ignore_errors=True)


def _registro(T):
    f = max((T / "perfil/logs").glob("*/console.log"), key=lambda q: q.stat().st_mtime, default=None)
    try: return f.read_text("utf8", "replace") if f else ""
    except OSError: return ""


def automatico(mapa, salida, log=print, idioma="es"):
    """El diagnóstico posterior a la publicación no cambia el estado de la malla."""
    import os
    import subprocess
    import sys
    try:
        # El coste y la memoria del análisis quedan aislados del generador y de la interfaz.
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]),
                   PYTHONIOENCODING="utf8", OPENBLAS_NUM_THREADS="1")
        proc = subprocess.run([sys.executable, "-B", "-m", "mapgen", "transitabilidad",
                               str(Path(mapa).resolve()), "--salida", str(Path(salida).resolve()), "--lang", idioma, "--file-language", idioma],
                              env=env, capture_output=True, encoding="utf8", errors="replace", timeout=900)
        if proc.returncode:
            log("No se pudo completar la inspección. "+(proc.stderr or proc.stdout)[-500:].strip())
            return False
        log(proc.stdout.strip())
        return True
    except (OSError, subprocess.SubprocessError) as exc:
        log(f"Inspección pendiente. {exc}")
        return False
