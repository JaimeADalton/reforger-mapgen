"""Uso:  python -m mapgen nuevo --entorno arido --variante oasis --semilla 3
      python -m mapgen lote --entornos todos --semillas 1-3
      python -m mapgen entornos
      python -m mapgen interfaz
      python -m mapgen malla salida/Montana_GranValle_12

Un mapa queda definido por su entorno, su variante, su semilla y los parámetros que se fijen: con los mismos datos sale el
mismo mapa. El programa genera, audita, corrige lo que falle y escribe el proyecto listo para Workbench."""
import argparse
import dataclasses
import faulthandler
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import traceback
import zlib
from pathlib import Path

NO_FIJAR = {"seed", "size", "name", "entorno", "variante", "solo_base", "fijos", "forma", "factores", "traza"}


def programa():
    """Huella del código y de sus tablas: dos mapas con la misma huella y la misma orden son el mismo mapa."""
    h = hashlib.sha256(); r = Path(__file__).parent
    for f in sorted([*(f for f in r.glob("*.py") if f.name not in ("interfaz.py", "vivo.py", "malla.py")), *(r / "data").glob("*.json")], key=lambda f: f.name): h.update(f.name.encode()); h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def balance(W):
    """Qué se pidió, qué se puso y qué se quedó fuera, para que ninguna renuncia pase en silencio."""
    L = W.log; N = [tuple(int(x) for x in str(q).split("/")) for q in L.get("núcleos", [])]; s = L.get("surtido") or {}; m = L.get("militar") or {}; suma = lambda v: sum(v.values()) if isinstance(v, dict) else v or 0
    return {"casas_por_pueblo": [{"pedidas": b, "puestas": a} for a, b in N], "solares": (L.get("solares") or [0, 0])[0], "escenas_sin_sitio": L.get("no_caben") or {}, "objetos_cambiados_por_repetidos": s.get("cambios", 0), "objetos_quitados_por_repetidos": s.get("quitados", 0), "piezas_retiradas_al_reparar": int(sum(q.get("retiradas", 0) for q in L.get("reparado") or [])), "instalaciones_militares": {k: suma(v) for k, v in m.items() if isinstance(v, (int, dict))}, "sin_camino": L.get("sin_camino") or 0, "isla_descartada_por": L.get("isla_no") or []}


def fijar(textos):
    """«forest=.5 sea_side=n» → valores con el tipo de cada parámetro."""
    from .entornos import MARGEN
    from .core import Config
    F = {f.name: f for f in dataclasses.fields(Config)}; out = {}
    for t in textos:
        k, _, v = t.partition("=")
        if k not in F or k in NO_FIJAR or not _: raise SystemExit(f"No existe el parámetro «{k}». Se pueden fijar: {', '.join(sorted(set(F) - NO_FIJAR))}")
        d = F[k].default
        if v[:1] == "x" and k in MARGEN:                       # «x1.5»: sobre lo que traiga el paisaje, no un número suelto que valga igual para una isla que para una sierra
            try: x = float(v[1:])
            except ValueError: raise SystemExit(f"«{v}» no vale para «{k}»: después de la x va un número") from None
            if not .2 <= x <= 3: raise SystemExit(f"«{v}» no vale para «{k}»: el factor va de 0.2 a 3")
            out[k] = f"x{x:g}"; continue
        try: out[k] = v.lower() in ("1", "si", "sí", "true") if isinstance(d, bool) else type(d)(v)
        except ValueError: raise SystemExit(f"«{v}» no vale para «{k}»: se esperaba algo como {d!r}")
    return out


def ajuste(fijo):
    """Lo pedido, en los campos de Config: los factores van aparte de lo que se fija a un valor."""
    from .entornos import MARGEN
    x = {k: float(v[1:]) for k, v in fijo.items() if k in MARGEN and isinstance(v, str)}; y = {k: v for k, v in fijo.items() if k not in x}; return {**y, "fijos": tuple(y), "factores": x or None}


def opciones():
    a = argparse.ArgumentParser(prog="mapgen", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = a.add_subparsers(dest="orden", required=True)
    s.add_parser("entornos", help="lista los entornos y sus variantes"); i = s.add_parser("interfaz", help="abre el generador en el navegador"); i.add_argument("--puerto", type=int, default=8471); i.add_argument("--sin-navegador", action="store_true")
    n = s.add_parser("nuevo", help="genera un mapa"); n.add_argument("--entorno", default="templado"); n.add_argument("--variante", default="", help="vacío: la elige la semilla"); n.add_argument("--semilla", type=int, default=1); n.add_argument("--nombre", default="")
    q = s.add_parser("malla", help="calcula la malla de navegación de la IA de un mapa ya hecho, con el Workbench del juego"); q.add_argument("mapa", nargs="+", help="carpeta del mapa")
    l = s.add_parser("lote", help="genera varios mapas en paralelo"); l.add_argument("--entornos", default="todos", help="lista separada por comas, o «todos»"); l.add_argument("--semillas", default="1", help="por ejemplo 1-4 o 2,5,9"); l.add_argument("--a-la-vez", type=int, default=3); l.add_argument("--variantes", default="", help="lista separada por comas, o «todas»; vacío: la elige la semilla")
    for p in (n, l):
        p.add_argument("--tamano", type=int, default=4096, help="lado en metros, múltiplo de 256"); p.add_argument("--salida", default="salida"); p.add_argument("--solo-base", action="store_true", help="sin paquetes de piezas de Workshop"); p.add_argument("--fijar", nargs="*", default=[], metavar="PARAMETRO=VALOR"); p.add_argument("--malla", action="store_true", help="al terminar, calcula también la malla de navegación de la IA"); p.add_argument("--intentos", type=int, default=0, help="trazados que se prueban si queda un fallo que no se puede corregir; si no se dice, 5 hasta 4 km de lado, 3 hasta 6 y 2 en los mayores")
    return a


def nombre(o): return o.nombre or "_".join(x for x in (o.entorno.capitalize(), "".join(p.capitalize() for p in o.variante.split()), str(o.semilla)) if x)


def intentos(o): return max(o.intentos or (5 if o.tamano <= 4096 else 3 if o.tamano <= 6144 else 2), 1)          # un mapa de 10 km cuesta casi una hora: antes que cinco, mejor dos y decir dónde quedó el defecto


def nuevo(o, say=print):
    """Genera, audita, repara y exporta un mapa. Devuelve (carpeta, informe)."""
    from . import castillo, generate, militar, orografia, plano, vivo
    from .audit import richness
    from .core import Config, NoCabe
    from .entornos import ENTORNOS
    from .export import export, strip
    from .repara import repara
    if o.entorno not in ENTORNOS: raise SystemExit(f"No existe el entorno «{o.entorno}». Hay: {', '.join(ENTORNOS)}")
    V = [v["nombre"] for v in ENTORNOS[o.entorno]["variantes"]]
    if o.variante and o.variante not in V: raise SystemExit(f"«{o.entorno}» no tiene la variante «{o.variante}». Hay: {', '.join(V)}")
    if o.tamano % 256 or o.tamano < 2048: raise SystemExit("El tamaño debe ser múltiplo de 256 y de 2048 m o más")
    fijo = fijar(o.fijar); clase = {}; t0 = time.time(); log = lambda s: say(f"[{time.time() - t0:5.0f} s] {s}"); mejor = None; n = strip(nombre(o))
    otra = False          # el relieve anunciado se respeta mientras se pueda: solo cambia si el fallo está en él o si tres trazados no han bastado
    peor, hechas, exige = {}, set(), bool(fijo) and o.tamano <= 4096          # en un mapa mayor siempre queda dónde ponerlo, y repetir el relieve cuesta minutos

    def elige():
        """El trazado que toca: uno sin probar o, si en ninguno cupo todo lo pedido, aquel en que faltó menos."""
        q = [t for t in range(4) if t not in peor and t not in hechas]
        return (q[0], exige) if q else next(((t, False) for t in sorted(peor, key=lambda t: (peor[t], t)) if t not in hechas), None)
    for k in range(intentos(o)):                       # un fallo de estructura no se tapa: se vuelve a trazar con otra variación de la semilla
        q = None if otra else elige(); otra = q is None; t, x = q or (0, False); hechas.add(t); cfg = lambda: Config(seed=o.semilla if not otra else zlib.crc32(f"{o.semilla}/{k}".encode()) % 2 ** 31, size=o.tamano, name=n, entorno=o.entorno, variante=o.variante, solo_base=o.solo_base, **{**clase, **ajuste(fijo)})          # otra variación es otro trazado, no otra comarca: la ciudad densísima no se vuelve un puñado de villas
        try:
            while True:
                try: W = generate(cfg(), log, t, x); break
                except NoCabe as e: hechas.discard(t); peor[t] = len(e.args[0]); log(f"con estos pueblos no cabe lo pedido ({', '.join(e.args[0])}): se prueba otro reparto en el mismo relieve"); t, x = elige(); hechas.add(t)
            clase = clase or {"caracter": W.cfg.caracter}; A = repara(W, log)
        except Exception:                                      # un tropiezo del programa queda anotado, pero no deja sin mapa a quien lo pidió
            log("intento interrumpido por un error del programa:\n" + traceback.format_exc())
            if k + 1 >= intentos(o) and mejor is None: raise
            continue
        log(f"auditoría: {A['piezas']} piezas, {A['parejas']} parejas comprobadas, {A['fallos']} fallos {A['detalle'] or ''}")
        if mejor is None or A["fallos"] < mejor[1]["fallos"]: mejor = (W, A, k if otra else t)
        if not A["fallos"]: break
        otra = otra or any("río" in q for q in A["detalle"]); log("queda un fallo de trazado: se prueba otra variación de la misma semilla")
    W, A, k = mejor; vivo.vuelve(W); vivo.fase("escribe"); d = export(W, o.salida, n, log); plano.guarda(W, Path(d) / "plano.jpg"); vivo.acaba(d)
    I = {"nombre": n, "programa": programa(), "entorno": W.ent["nombre"], "variante": W.ent["variante"], "semilla": o.semilla, "variacion": k, "lado_m": o.tamano, "fijado": fijo, "orden": " ".join(["python -m mapgen nuevo", f"--entorno {o.entorno}", f"--variante \"{W.ent['variante']}\"", f"--semilla {o.semilla}", f"--tamano {o.tamano}"] + [f"--intentos {o.intentos}"] * bool(o.intentos) + ["--solo-base"] * o.solo_base + ["--fijar " + " ".join(f"{a}={b}" for a, b in fijo.items())] * bool(fijo)), "parametros": {f.name: getattr(W.cfg, f.name) for f in dataclasses.fields(W.cfg) if f.name not in ("name", "fijos", "forma")}, "paquetes": W.log.get("paquetes", []), "auditoria": {q: A[q] for q in ("piezas", "parejas", "fallos", "detalle", "ejemplos")}, "balance": balance(W), "reparado": W.log.get("reparado", []), "estacion": W.log["estación"]["nombre"], "orografia": orografia.recuento(W), "castillo": {"x": c[0], "z": c[1], "uso": next((t for t in c if t in castillo.USO), None)} if (c := W.log.get("castillo")) else None, "presa": W.log.get("presa") if isinstance(W.log.get("presa"), dict) else None, "instalaciones": militar.inventario(W), "edificios": len(W.buildings), "puentes": len(W.bridges), "km_de_via": round(sum(float(((L.p[1:] - L.p[:-1]) ** 2).sum(1).__pow__(.5).sum()) for L in W.roads) / 1000, 1), "riqueza": richness(W), "segundos": round(time.time() - t0)}
    (Path(d) / "informe.json").write_text(json.dumps(I, ensure_ascii=False, indent=1, default=str), "utf8"); plano.registro(o.salida) if not os.environ.get("MAPGEN_LOTE") else None; log(f"listo: {d}"); return d, I


def mallas(L, say=print):
    """La malla de la IA de cada mapa, una detrás de otra: el Workbench no admite dos a la vez. Devuelve cuántas no salieron."""
    from . import malla
    malas = 0
    for d in L:
        t0 = time.time()
        try: malla.genera(d, lambda s: say(f"[{time.time() - t0:5.0f} s] {s}"))
        except malla.SinMalla as x: malas += 1; say(f"{Path(d).name}: sin malla de la IA. {x}")
    return malas


def lista(t, todos=()):
    if t == "todos": return list(todos)
    return [x.strip() for x in t.split(",") if x.strip()]


def semillas(t):
    out = []
    for x in lista(t): a, _, b = x.partition("-"); out += range(int(a), int(b or a) + 1)
    return out


def cortado(registro):
    """¿El proceso se cortó a medias? Ni llegó al final ni dejó un error de Python que se repetiría igual."""
    m = [x.end() for x in re.finditer(r"(?m)^\[ *\d+ s\] ", registro)]          # un error ya superado por otro intento queda antes de la última línea del registro
    return "] listo: " not in registro and "Traceback (most recent call last)" not in registro[m[-1] if m else 0:] and "No existe" not in registro



def lote(o):
    """Cada mapa en su proceso, con los hilos repartidos para no ahogar el equipo."""
    from .entornos import ENTORNOS
    E = lista(o.entornos, ENTORNOS); mal = [e for e in E if e not in ENTORNOS]
    if mal: raise SystemExit(f"No existen: {', '.join(mal)}. Hay: {', '.join(ENTORNOS)}")
    V = lambda e: [v["nombre"] for v in ENTORNOS[e]["variantes"] if o.variantes == "todas" or v["nombre"] in lista(o.variantes)] if o.variantes else [""]
    q = [(e, v, s) for s in semillas(o.semillas) for e in E for v in V(e)]
    if not q: raise SystemExit(f"Ninguno de esos entornos tiene la variante «{o.variantes}»")
    m = max(1, min(o.a_la_vez, 4)); viva = []; malos = 0; Path(o.salida).mkdir(parents=True, exist_ok=True); env = {**os.environ, "NUMBA_NUM_THREADS": str(max(2, (os.cpu_count() or 8) // (m + 1))), "PYTHONIOENCODING": "utf8", "PYTHONFAULTHANDLER": "1", "MAPGEN_LOTE": "1"}

    def lanza(e, v, s, vez):
        t = "_".join([e, *v.split(), str(s)]); r = Path(o.salida) / f"{t}.log"; f = open(r, "a" if vez else "w", encoding="utf8"); c = [sys.executable, "-m", "mapgen", "nuevo", "--entorno", e, "--variante", v, "--semilla", str(s), "--tamano", str(o.tamano), "--salida", o.salida, "--intentos", str(o.intentos), *(["--solo-base"] if o.solo_base else []), *(["--fijar", *o.fijar] if o.fijar else [])]
        viva.append((t, (e, v, s, vez), subprocess.Popen(c, stdout=f, stderr=subprocess.STDOUT, env=env), f, r)); print(f"{'repite' if vez else 'empieza'} {t}", flush=True)
    hechos = list(q); q = [(*x, 0) for x in q]
    while q or viva:
        while q and len(viva) < m: lanza(*q.pop(0))
        time.sleep(1.)
        for x in [x for x in viva if x[2].poll() is not None]:
            viva.remove(x); x[3].close(); c = x[2].returncode; vez = x[1][3]
            if c and vez < 5 and cortado(x[4].read_text("utf8", "replace")):        # el proceso murió sin acabar ni explicar un error: no es culpa del mapa
                print(f"interrumpido {x[0]} (código {c})", flush=True); q.insert(0, (*x[1][:3], vez + 1)); continue
            malos += c != 0; print(f"{'terminado' if not c else 'CON FALLOS'} {x[0]}", flush=True)
    from .plano import registro
    registro(o.salida)
    if o.malla: malos += mallas([m[1].strip() for e, v, s in dict.fromkeys(x[:3] for x in hechos) if (m := re.search(r"\] listo: (.*)", (Path(o.salida) / f"{'_'.join([e, *v.split(), str(s)])}.log").read_text("utf8", "replace")))], lambda s: print(s, flush=True))
    return malos


def muerto(c): return c < 0 or c >= 0xC0000000 and c != 0xC000013A          # lo mató el sistema a media faena; Ctrl+C no cuenta


def insiste(c, env=None, veces=5):
    """Lanza una orden y, si el proceso muere de golpe, la repite: la semilla no tiene la culpa y nadie ha de estar mirando."""
    for k in range(veces + 1):
        r = subprocess.run(c, env=env).returncode
        if not muerto(r) or k == veces: return r
        print(f"el proceso murió de golpe (código {r}): se repite el mismo mapa", flush=True)


def main(argv=None):
    faulthandler.enable()          # si el proceso muere de golpe, que el registro diga dónde
    o = opciones().parse_args(argv)
    if o.orden == "entornos":
        from .entornos import ENTORNOS
        for k, e in ENTORNOS.items(): print(f"{k:13s} {e['nombre']}: {', '.join(v['nombre'] for v in e['variantes'])}")
        return 0
    if o.orden == "interfaz":
        from .interfaz import abre
        return abre(o.puerto, not o.sin_navegador)
    if o.orden == "malla": return 1 if mallas(o.mapa, lambda s: print(s, flush=True)) else 0
    if o.orden == "lote": return 1 if lote(o) else 0
    if not {"MAPGEN_LOTE", "MAPGEN_HIJO"} & set(os.environ):
        env = {**os.environ, "MAPGEN_HIJO": "1", "PYTHONPATH": os.pathsep.join(x for x in (str(Path(__file__).resolve().parents[1]), os.environ.get("PYTHONPATH", "")) if x)}; return insiste([sys.executable, "-m", "mapgen", *(sys.argv[1:] if argv is None else argv)], env)
    say = lambda s: print(s, flush=True); d, I = nuevo(o, say); malas = mallas([d], say) if o.malla else 0; return 1 if I["auditoria"]["fallos"] or malas else 0


if __name__ == "__main__": sys.exit(main())
