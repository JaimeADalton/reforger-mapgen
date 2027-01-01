"""La malla de la IA: el mapa se prepara bien para recibirla, lo hecho a mano se respeta y, si algo falla, todo queda como estaba.

Con --de-verdad y la carpeta de un mapa, la calcula entera con el Workbench sobre una copia y comprueba que las tres capas quedan escritas."""
import hashlib
import os
import re
import shutil
import sys
import tempfile
import time
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapgen import malla

CAPA = 'PerceptionManager PerceptionManager : "{028DAEAD63E056BE}Prefabs/World/Game/PerceptionManager.et" {\n}\n' + malla.IA + '\n}\nSCR_GameModeEditor GameMode_Editor_Full : "{DA3986AF1B5032B7}Prefabs/MP/Modes/Editor/GameMode_Editor_Full.et" {\n}\n'


def mapa(T, capa=CAPA, dep=""):
    M = T / "Prueba_1"; L = M / "Worlds/GameMaster/GM_Prueba_1_Layers"; L.mkdir(parents=True); (M / "Worlds/GameMaster/GM_Prueba_1.ent").write_text("SubScene {\n}\n"); (L / "default.layer").write_text(capa, newline="\n")
    (M / "addon.gproj").write_text(f'GameProject {{\n ID "Prueba_1"\n GUID "56E03290BC684FE7"\n Dependencies {{\n  "{malla.BASE}"\n{dep} }}\n}}\n'); return M


def huella(M): return {f.relative_to(M).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in M.rglob("*") if f.is_file()}


def falla(f, *a):
    try: f(*a)
    except malla.SinMalla as x: return str(x)
    raise AssertionError("tenía que negarse")


def enlace():
    M = Path("X/Prueba_1"); t, metas = malla.enlaza(CAPA, M); assert t.count("{") == t.count("}") and t.count("NavmeshFile ") == 3 and len(metas) == 3 and t.startswith(CAPA[:80]) and t.endswith(CAPA[-110:])
    for p in malla.rutas(M).values(): g = re.search(r'"\{([0-9A-F]{16})\}' + re.escape(p) + '"', t)[1]; assert f"{{{g}}}{p}" in metas[p + ".meta"], "el enlace y la ficha del archivo llevan el mismo identificador"
    assert malla.enlaza(t, M)[0] == t, "enlazar dos veces no cambia nada"
    assert "a mano" in falla(malla.enlaza, t.replace("Navmeshes/Prueba_1_", "Navmeshes/Otra_"), M); assert "a mano" in falla(malla.enlaza, CAPA.replace(malla.IA + "\n}", malla.IA + "\n coords 1 2 3\n}"), M)


def deshace():
    """Un Workbench que se cierra sin hacer nada, un paquete que falta y una cancelación: el mapa no se entera."""
    if os.name != "nt": return
    with tempfile.TemporaryDirectory() as T:
        T = Path(T); M = mapa(T); a = huella(M); W, A = malla.workbench, malla.abiertos; juego = T / "juego"; (juego / "data").mkdir(parents=True); S = Path(os.environ["SystemRoot"]) / "System32"; restos = lambda: set(Path(tempfile.gettempdir()).glob("mapgen_malla_*")); r = restos()
        try:
            malla.abiertos = lambda: False
            malla.workbench = lambda: (Path(sys.executable), juego)
            with patch.object(malla.subprocess, "Popen") as iniciar:
                proceso = iniciar.return_value
                proceso.poll.return_value = proceso.returncode = 1
                assert "sin terminar" in falla(malla.genera, M, lambda s: None)
                iniciar.assert_called_once()
            assert huella(M) == a and not malla.tiene(M)
            malla.workbench = lambda: (S / "cmd.exe", juego); P = malla.subprocess.Popen; malla.subprocess.Popen = lambda c, **k: P([str(S / "ping.exe"), "-n", "30", "127.0.0.1"], **{**k, "cwd": S, "stdout": malla.subprocess.DEVNULL}); t0 = time.time()
            try: assert "Cancelada" in falla(malla.genera, M, lambda s: None, lambda: False) and time.time() - t0 < 20
            finally: malla.subprocess.Popen = P
            assert huella(M) == a; malla.abiertos = lambda: True; assert "abiertos" in falla(malla.genera, M, lambda s: None); malla.abiertos = lambda: False
            g = M / "addon.gproj"; g.write_text(g.read_text().replace(malla.BASE + '"', malla.BASE + '"\n  "0123456789ABCDEF"')); a = huella(M); assert "0123456789ABCDEF" in falla(malla.genera, M, lambda s: None) and huella(M) == a
            malla.workbench = lambda: (None, None); assert "Tools" in falla(malla.genera, M, lambda s: None) and huella(M) == a; assert "no es un mapa" in falla(malla.genera, juego, lambda s: None)
        finally: malla.workbench, malla.abiertos = W, A
        assert restos() <= r, "quedan carpetas de trabajo"


def de_serie():
    """Sale sola tras cada mapa; si no puede, el mapa vale igual, salvo que se pidiera expresamente. Con la aplicación o un lote delante, la hacen ellos."""
    from mapgen import __main__ as P
    g, e = malla.genera, {k: os.environ.pop(k, None) for k in ("MAPGEN_VIVO", "MAPGEN_LOTE")}; O = lambda *a: P.opciones().parse_args([*a]); H = []; D = []
    try:
        malla.genera = lambda d, *a: H.append(d); assert [P.con_malla(O(q, *a), ["m"], D.append) for q in ("nuevo", "lote") for a in ((), ("--malla",), ("--sin-malla",))] == [0] * 6 and H == ["m"] * 4 and not D
        for k in e: os.environ[k] = "1"; P.con_malla(O("nuevo"), ["m"], D.append); del os.environ[k]
        assert len(H) == 4

        def no(*a): raise malla.SinMalla("El Workbench está abierto.")
        malla.genera = no; assert P.con_malla(O("nuevo"), ["m"], D.append) == 0 and "python -m mapgen malla" in D[-1]; assert P.con_malla(O("nuevo", "--malla"), ["m"], D.append) == 1
    finally: malla.genera = g; os.environ.update({k: v for k, v in e.items() if v is not None})


def de_verdad(d):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as T:
        M = Path(T) / Path(d).name; shutil.copytree(d, M, ignore=shutil.ignore_patterns("Navmeshes", "*.rdb")); a = huella(M); malla.genera(M); b = huella(M); assert malla.tiene(M)
        assert [k for k in a if b.get(k) != a[k]] in ([], [next(k for k in a if k.startswith("Worlds/GameMaster/") and k.endswith("default.layer"))]), "solo puede cambiar la capa de la IA"; assert all("/Navmeshes/" in k for k in b if k not in a)


if __name__ == "__main__":
    enlace(); deshace(); de_serie()
    if "--de-verdad" in sys.argv: de_verdad(sys.argv[-1])
    print("malla: correcta")
