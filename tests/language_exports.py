"""Compare a real pair of exports. Run separately from the fast language tests.

python tests/language_exports.py [Sonda]
"""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mapgen import banco, cli, entrega, i18n, transito


def export(reference, root, lang):
    recipe = reference["receta"]
    command = banco.orden(recipe)
    if lang == "en":
        command = cli.display_args(command)
    out = root / lang
    env = dict(os.environ, NUMBA_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
               PYTHONPATH=str(ROOT), PYTHONIOENCODING="utf8")
    for key in ("MAPGEN_LOTE", "MAPGEN_TRABAJO", "MAPGEN_MALLA", "MAPGEN_VIVO", "MAPGEN_HIJO"):
        env.pop(key, None)
    with (root / (lang + ".log")).open("w", encoding="utf8") as log:
        proc = subprocess.run([sys.executable, "-B", "-m", "mapgen", *command,
                               "--output" if lang == "en" else "--salida", str(out)],
                              cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
    if proc.returncode:
        raise RuntimeError((root / (lang + ".log")).read_text("utf8", errors="replace")[-2000:])
    folder = out / recipe["nombre"]
    report = entrega.lee_informe(folder / i18n.filename("informe.json", lang))
    assert entrega.confirma(folder, report, report["ejecucion"])
    assert report["auditoria"]["fallos"] == 0
    assert (folder / i18n.filename("plano.jpg", lang)).is_file()
    assert (out / i18n.filename("registro.csv", lang)).is_file()
    assert banco.mide(folder, recipe) == reference["mundo"], lang
    if lang == "en":
        # A change in the delivered file must still fail before normalisation.
        plan = folder / "map.jpg"
        original = plan.read_bytes()
        plan.write_bytes(original + b"changed")
        try:
            assert not entrega.confirma(folder, report, report["ejecucion"])
        finally:
            plan.write_bytes(original)
    fields = ("parametros", "receta", "balance", "auditoria", "riqueza", "fijado", "orografia")
    metrics = {key: report[key] for key in fields}
    metrics["mobiliario"] = report.get("mobiliario")
    return entrega.inventario(folder), metrics, transito.audita(folder)


def check(name):
    if not __debug__:
        raise RuntimeError("Run without -O / Ejecuta sin -O")
    cases = {case["receta"]["nombre"]: case for case in banco.casos()}
    if name not in cases:
        raise ValueError(", ".join(cases))
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=2) as pool:
        es, en = pool.map(lambda lang: export(cases[name], Path(tmp), lang), ("es", "en"))
        assert es[0] == en[0], "Resource difference / Diferencia de recursos"
        assert es[1] == en[1], "Report difference / Diferencia de informes"
        assert es[2] == en[2], "Inspection difference / Diferencia de inspección"
        print(f"{name} · {len(en[0])} identical files / archivos idénticos · EN = ES")


if __name__ == "__main__":
    check(sys.argv[1] if len(sys.argv) > 1 else "Sonda")
