"""La malla de navegación: por dónde pueden andar los soldados y rodar los vehículos de la IA.

No la calcula este programa, sino el Workbench del juego, con su propia orden (`-wbModule=NavmeshGeneratorMain -autogenerate`).
Aquí se prepara el mapa para recibirla, se abre el Workbench, se espera a que acabe y se comprueba que la malla ha quedado escrita.
Sirve para cualquier mapa ya hecho, sin volver a generarlo, y del mapa solo toca la entidad de la IA de su mundo de Game Master."""
import hashlib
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


def tiene(M):
    """¿Está la malla entera? Cada capa es un índice y una carpeta de teselas."""
    M = Path(M); return all((M / p).is_file() and any((M / p).parent.joinpath(".NavData", Path(p).stem).glob("*.ntile")) for p in rutas(M).values())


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


def genera(mapa, log=print, sigue=lambda: True, espera=ESPERA):
    """Calcula la malla de un mapa ya escrito. Si algo falla, o deja de interesar, el mapa queda como estaba."""
    M = Path(mapa).resolve(); gp = M / "addon.gproj"; mundo = next(M.glob("Worlds/GameMaster/GM_*.ent"), None)
    if not gp.is_file() or mundo is None: raise SinMalla("Esa carpeta no es un mapa del generador.")
    if tiene(M): log("malla: este mapa ya la tiene"); return False
    if q := falta(): raise SinMalla(q)
    exe, juego = workbench()
    if abiertos(): raise SinMalla("El juego o el Workbench están abiertos. Ciérralos y vuelve a pedirla.")
    P = paquetes(gp); capa = mundo.with_name(mundo.stem + "_Layers") / "default.layer"; antes = capa.read_bytes(); t, metas = enlaza(antes.decode("utf8").replace("\r\n", "\n"), M); rdb = M / "resourceDatabase.rdb"; habia = rdb.exists(); N = M / "Worlds/GameMaster/Navmeshes"; T = Path(tempfile.mkdtemp(prefix="mapgen_malla_")); enlaces = []; p = None; hecho = False; t0 = time.time()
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
        if not tiene(M) or "Navmesh autogeneration is finished" not in r: raise SinMalla("El Workbench se cerró sin terminar la malla. " + next((l.split("(E):")[-1].strip()[:160] for l in reversed(r.splitlines()) if "(E):" in l and "PATHFINDING" in l), f"Salió con el código {p.returncode}."))
        hecho = True; log(f"malla: lista en {(time.time() - t0) / 60:.1f} min, {sum(f.stat().st_size for f in N.rglob('*') if f.is_file()) / 1e6:.0f} MB"); return True
    finally:
        if p and p.poll() is None: p.terminate(); p.wait(30)
        if not hecho:                                          # como si no se hubiera pedido
            capa.write_bytes(antes)
            for q in rutas(M).values(): (M / q).unlink(missing_ok=True); (M / (q + ".meta")).unlink(missing_ok=True); shutil.rmtree((M / q).parent / ".NavData" / Path(q).stem, ignore_errors=True)
            for d in (N / ".NavData", N):
                try: d.rmdir()
                except OSError: pass
        if not habia: rdb.unlink(missing_ok=True)
        for e in enlaces:                                      # se quita el enlace, nunca lo que hay detrás
            try: os.rmdir(e)
            except OSError: pass
        if not any(os.path.lexists(e) for e in enlaces): shutil.rmtree(T, ignore_errors=True)


def _registro(T):
    f = max((T / "perfil/logs").glob("*/console.log"), key=lambda q: q.stat().st_mtime, default=None)
    try: return f.read_text("utf8", "replace") if f else ""
    except OSError: return ""
