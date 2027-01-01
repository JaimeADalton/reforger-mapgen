"""Uso:  python -m mapgen nuevo --entorno arido --variante oasis --semilla 3
      python -m mapgen lote --entornos todos --semillas 1-3
      python -m mapgen entornos
      python -m mapgen interfaz
      python -m mapgen malla salida/Montana_GranValle_12

Un mapa queda definido por su entorno, su variante, su semilla y los parámetros que se fijen: con los mismos datos sale el
mismo mapa. El programa genera, audita, corrige lo que falle y escribe el proyecto listo para Workbench."""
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
import uuid
from pathlib import Path

from . import entrega, i18n, cli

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
    from .core import Config
    from .parametros import Mal, normaliza
    admitidos = {f.name for f in dataclasses.fields(Config)} - NO_FIJAR
    pares = []
    for t in textos:
        k, sep, v = t.partition("=")
        if not sep or k not in admitidos:
            raise SystemExit(f"No existe el parámetro «{k}»")
        pares.append((k, v))
    try:
        return normaliza(pares)
    except Mal as exc:
        raise SystemExit(str(exc)) from exc


def ajuste(fijo):
    """Lo pedido, en los campos de Config: los factores van aparte de lo que se fija a un valor."""
    from .entornos import MARGEN
    x = {k: float(v[1:]) for k, v in fijo.items() if k in MARGEN and isinstance(v, str)}; y = {k: v for k, v in fijo.items() if k not in x}; return {**y, "fijos": tuple(y), "factores": x or None}


def opciones():
    return cli.options()


def nombre(o):
    return o.nombre or i18n.project_name(o.entorno, o.variante, o.semilla, getattr(o, "idioma", "es"))


def compatible(entorno, variante, semilla, fijo, lang="es"):
    if fijo.get("silueta", "auto") == "auto": return
    from .core import Config
    from .entornos import elige_variante, propia
    v = elige_variante(Config(entorno=entorno, variante=variante, seed=semilla))
    if propia(v):
        raise SystemExit(f"«{i18n.tr(v['nombre'], lang)}» trae su propia forma del relieve y no admite otra silueta")


def valida(o):
    from .entornos import ENTORNOS
    if o.tamano < 2048 or o.tamano % 256:
        raise SystemExit("El tamaño debe ser múltiplo de 256 y tener al menos 2048 m")
    if o.intentos < 1 or getattr(o, "traza", 0) < 0:
        raise SystemExit("Indica al menos un intento y un trazado no negativo")
    fijo = fijar(o.fijar)
    if o.orden == "nuevo":
        if o.entorno not in ENTORNOS or o.variante and o.variante not in [v["nombre"] for v in ENTORNOS[o.entorno]["variantes"]]:
            raise SystemExit("Entorno o variante desconocidos")
        if not 0 <= o.semilla < 2**31:
            raise SystemExit("La semilla va de 0 a 2147483647")
        try: entrega.nombre(nombre(o))
        except ValueError as exc: raise SystemExit(str(exc)) from exc
        compatible(o.entorno, o.variante, o.semilla, fijo, getattr(o, "lang", "es"))
    return fijo


def receta(o, n, fijo, traza, variante):
    modo = os.environ.get("MAPGEN_MALLA", "auto" if o.malla is None else "si" if o.malla else "no")
    args = ["nuevo", "--entorno", o.entorno, "--variante", variante, "--semilla", str(o.semilla),
            "--tamano", str(o.tamano), "--nombre", n, "--traza", str(traza)]
    if o.solo_base: args.append("--solo-base")
    if modo != "auto": args.append("--malla" if modo == "si" else "--sin-malla")
    if fijo: args += ["--fijar", *(f"{k}={v}" for k, v in fijo.items())]
    # Los valores ya están acotados por el esquema. Las comillas simples son literales en PowerShell.
    def cita(v):
        return v if re.fullmatch(r"[\w.=+-]+", v) else "'" + v.replace("'", "''") + "'"
    display = cli.display_args(args) if getattr(o, "idioma", "es") == "en" else args
    return {"version": 1, "argv": args, "semilla": o.semilla, "traza": traza, "malla": modo}, "python -m mapgen " + " ".join(map(cita, display))


def nuevo(o, say=print):
    from . import plano, entornos
    fijo = valida(o)
    lang = getattr(o, "idioma", "es")
    inicio = time.monotonic()
    trabajo = os.environ.get("MAPGEN_TRABAJO")
    with entrega.proyecto(o.salida, nombre(o), exacto=bool(trabajo)) as (d, destino):
        try:
            I = _genera(o, d, fijo, say)
            I["ejecucion"] = trabajo or uuid.uuid4().hex
            I["publicacion"] = {"version": 1, "archivos": entrega.manifiesto(d)}
            entrega.guarda_json(d / i18n.filename("informe.json", lang), I)
        finally:
            entornos.restaura()
    if not os.environ.get("MAPGEN_LOTE"):
        try: plano.registro(o.salida, lamina=not trabajo, idioma=lang)
        except OSError as exc: say(f"El mapa se publicó. No se pudo actualizar el registro: {exc}")
    say(f"[{time.monotonic() - inicio:5.0f} s] listo: {destino}")
    return destino, I


def _genera(o, d, fijo, say):
    from . import castillo, generate, militar, orografia, plano, vivo
    from .audit import richness
    from .core import Config
    from .export import escribe
    from .repara import repara
    t0 = time.time()
    log = lambda mensaje: say(f"[{time.time() - t0:5.0f} s] {mensaje}")
    n, mejor, historial = d.name, None, []
    n_ = o.intentos
    k = getattr(o, "traza", 0) - 1
    while n_ > 0:                                              # un solo trazado: lo que la auditoría encuentra mal se arregla en su sitio, no se vuelve a tirar el dado
        k += 1
        cfg = Config(seed=o.semilla, size=o.tamano, name=n, entorno=o.entorno, variante=o.variante,
                     solo_base=o.solo_base, **ajuste(fijo))
        try:
            W = generate(cfg, log, k, bool(fijo))
            A = repara(W, log)
        except Exception:
            if mejor is None: raise
            historial.append({"traza": k, "error": "fallo interno"})
            log("error del programa:\n" + traceback.format_exc())
            break
        historial.append({"traza_inicial": k, "traza": W.cfg.traza,
                          "fallos": A["fallos"], "detalle": A["detalle"]})
        n_ -= 1; log(f"auditoría: {A['piezas']} piezas, {A['parejas']} parejas comprobadas, {A['fallos']} fallos {A['detalle'] or ''}")
        if mejor is None or A["fallos"] < mejor[1]["fallos"]:
            mejor = (W, A, W.cfg.traza, len(historial) - 1)
        if not A["fallos"]: break
        if n_: log("queda un fallo de trazado: se prueba otra variación de la misma semilla, como se ha pedido")
    W, A, k, elegido = mejor
    for indice, intento in enumerate(historial):
        intento["elegido"] = indice == elegido
    lang = getattr(o, "idioma", "es")
    vivo.vuelve(W); vivo.fase("escribe"); escribe(W, d, log)
    referencia = plano.guarda(W, Path(d) / i18n.filename("plano.jpg", lang), idioma=lang)
    vivo.acaba(d, idioma=lang)
    especificacion, comando = receta(o, n, fijo, k, W.ent["variante"])
    I = {"nombre": n, "programa": programa(), "entorno": W.ent["nombre"], "variante": W.ent["variante"], "semilla": o.semilla, "variacion": k, "lado_m": o.tamano, "fijado": fijo, "orden": comando, "receta": especificacion, "intentos": historial, "vegetacion": W.log.get("vegetacion"), "parametros": {f.name: getattr(W.cfg, f.name) for f in dataclasses.fields(W.cfg) if f.name not in ("name", "fijos", "forma")}, "paquetes": W.log.get("paquetes", []), "auditoria": {q: A[q] for q in ("piezas", "parejas", "fallos", "detalle", "ejemplos")}, "balance": balance(W), "reparado": W.log.get("reparado", []), "estacion": W.log["estación"]["nombre"], "orografia": orografia.recuento(W), "castillo": {"x": c[0], "z": c[1], "uso": next((t for t in c if t in castillo.USO), None)} if (c := W.log.get("castillo")) else None, "presa": W.log.get("presa") if isinstance(W.log.get("presa"), dict) else None, "instalaciones": militar.inventario(W), "edificios": len(W.buildings), "puentes": len(W.bridges), "km_de_via": round(sum(float(((L.p[1:] - L.p[:-1]) ** 2).sum(1).__pow__(.5).sum()) for L in W.roads) / 1000, 1), "riqueza": richness(W), "segundos": round(time.time() - t0)}
    if referencia:
        I["plano_referencia_sha256"] = referencia
    if "mobiliario" in W.log:
        I["mobiliario"] = W.log["mobiliario"]
    return I


def mallas(L, say=print, idioma="es"):
    """La malla de la IA de cada mapa, una detrás de otra: el Workbench no admite dos a la vez. Devuelve cuántas no salieron."""
    from . import malla
    malas = 0
    for d in L:
        t0 = time.time()
        try:
            if malla.genera(d, lambda s: say(f"[{time.time() - t0:5.0f} s] {s}")):
                malla.automatico(d, Path(i18n.filename("diagnosticos", idioma)), say, idioma=idioma)
        except malla.SinMalla as x: malas += 1; say(f"{Path(d).name}: sin malla de la IA. {x}")
    return malas


def con_malla(o, L, say):
    """La malla va de serie tras el mapa. Si no se pidió expresamente y no puede salir, se dice cómo hacerla luego y el mapa se da por bueno. Con la aplicación o un lote delante no se calcula aquí: la hacen ellos, por turno."""
    if o.malla is False or o.malla is None and {"MAPGEN_VIVO", "MAPGEN_LOTE"} & set(os.environ): return 0
    malas = mallas(L, say, getattr(o, "idioma", "es"))
    if malas and o.malla is None: say("El mapa está completo. Para calcular la malla más tarde: python -m mapgen malla " + " ".join(f'"{d}"' for d in L))
    return malas if o.malla else 0


def lista(t, todos=()):
    if t == "todos": return list(todos)
    return [x.strip() for x in t.split(",") if x.strip()]


def intervalos(t):
    """Rangos sin duplicados en orden de petición. Espacio proporcional al número de intervalos."""
    vistos = []
    orden = []
    for x in lista(t):
        if not re.fullmatch(r"[0-9]{1,10}(-[0-9]{1,10})?", x):
            raise SystemExit(f"Semillas no válidas: {x}")
        a, _, b = x.partition("-")
        ini, fin = int(a), int(b or a)
        if not ini <= fin < 2**31:
            raise SystemExit(f"Intervalo de semillas no válido: {x}")
        tope = fin + 1
        cursor = ini
        for a, b in vistos:
            if a >= tope: break
            if a > cursor: orden.append(range(cursor, a))
            cursor = max(cursor, b)
            if cursor >= tope: break
        if cursor < tope: orden.append(range(cursor, tope))
        unidos = []
        for a, b in sorted([*vistos, (ini, tope)]):
            if unidos and a <= unidos[-1][1]:
                unidos[-1] = (unidos[-1][0], max(unidos[-1][1], b))
            else:
                unidos.append((a, b))
        vistos = unidos
    return orden


def semillas(t):
    return (s for r in intervalos(t) for s in r)


def registro_libre(raiz, base):
    for n in entrega.candidatos(base):
        ruta = Path(raiz) / f"{n}.log"
        try: return ruta, ruta.open("x", encoding="utf8")
        except FileExistsError: continue


def lote(o):
    """Cada mapa en su proceso, con los hilos repartidos para no ahogar el equipo."""
    from .entornos import ENTORNOS
    fijo = valida(o)
    E = list(dict.fromkeys(lista(o.entornos, ENTORNOS))); mal = [e for e in E if e not in ENTORNOS]
    if mal:
        supported = i18n.REGIONS.values() if o.lang == "en" else ENTORNOS
        raise SystemExit(f"No existen: {', '.join(mal)}. Hay: {', '.join(supported)}")
    V = lambda e: [v["nombre"] for v in ENTORNOS[e]["variantes"] if o.variantes == "todas" or v["nombre"] in lista(o.variantes)] if o.variantes else [""]
    if o.variantes and o.variantes != "todas":
        desconocidas = set(lista(o.variantes)) - {v for e in E for v in V(e)}
        if desconocidas:
            raise SystemExit("Variantes desconocidas: " + ", ".join(sorted(desconocidas)))
    if not 1 <= o.a_la_vez <= 4:
        raise SystemExit("El número de mapas simultáneos debe estar entre 1 y 4")
    import tempfile
    rangos = intervalos(o.semillas)
    pares = [(e, v) for e in E for v in V(e)]
    total = sum(map(len, rangos)) * len(pares)
    if not total: raise SystemExit(f"Ninguno de esos entornos tiene la variante «{o.variantes}»")
    for e, v in pares:
        if v: compatible(e, v, rangos[0].start, fijo, o.lang)
    en = o.lang == "en"
    print(f"Batch of {total} maps" if en else f"Lote de {total} mapas", flush=True)
    q = ((e, v, s) for r in rangos for s in r for e, v in pares)
    m = max(1, min(o.a_la_vez, 4)); viva = []; malos = 0; Path(o.salida).mkdir(parents=True, exist_ok=True); env = {**os.environ, "NUMBA_NUM_THREADS": str(max(2, (os.cpu_count() or 8) // (m + 1))), "PYTHONIOENCODING": "utf8", "PYTHONFAULTHANDLER": "1", "MAPGEN_LOTE": "1", "MAPGEN_MALLA": "auto" if o.malla is None else "si" if o.malla else "no"}

    def lanza(e, v, s, vez, r=None):
        t = i18n.project_name(e, v, s, o.idioma) if o.idioma == "en" else "_".join([e, *v.split(), str(s)])
        if vez:
            f = r.open("a", encoding="utf8")
        else:
            r, f = registro_libre(o.salida, t)
            print(json.dumps(str(r)), file=registros)
        c = [sys.executable, "-m", "mapgen", "nuevo", "--entorno", e, "--variante", v, "--semilla", str(s), "--tamano", str(o.tamano), "--salida", o.salida, "--intentos", str(o.intentos), "--file-language", o.idioma, "--lang", o.lang, *(["--solo-base"] if o.solo_base else []), *(["--fijar", *o.fijar] if o.fijar else [])]
        viva.append((t, (e, v, s, vez), subprocess.Popen(c, stdout=f, stderr=subprocess.STDOUT, env=env), f, r)); print(("retry" if vez else "start") if en else ("repite" if vez else "empieza"), t, flush=True)
    with tempfile.TemporaryFile(mode="w+t", encoding="utf8") as registros:
        while True:
            while len(viva) < m:
                item = next(q, None)
                if item is None: break
                try:
                    compatible(*item, fijo, o.lang)
                except SystemExit as exc:
                    malos += 1
                    print(f"Skipping {item}. {i18n.message(str(exc), o.lang)}" if en else f"Se omite {item}: {exc}", flush=True)
                    continue
                lanza(*item, 0)
            if not viva: break
            time.sleep(1.)
            for x in [x for x in viva if x[2].poll() is not None]:
                viva.remove(x)
                x[3].close()
                c, vez = x[2].returncode, x[1][3]
                if muerto(c) and vez < 5 and ("] ready: " if en else "] listo: ") not in x[4].read_text("utf8", "replace"):
                    print(f"Interrupted {x[0]} (code {c})" if en else f"interrumpido {x[0]} (código {c})", flush=True)
                    lanza(*x[1][:3], vez + 1, x[4])
                    continue
                malos += c != 0
                print(("done" if not c else "FAILED") if en else ("terminado" if not c else "CON FALLOS"), x[0], flush=True)
        from .plano import registro
        registro(o.salida, idioma=o.idioma)

        def terminados():
            registros.seek(0)
            for linea in registros:
                contenido = Path(json.loads(linea)).read_text("utf8", "replace")
                if fin := re.search(r"\] (?:listo|ready): (.*)", contenido):
                    yield fin[1].strip()
        if o.malla is not False:
            for d in terminados():
                malos += con_malla(o, [d], lambda s: console(s, o.lang))
    return malos


def muerto(c): return c < 0 or c >= 0xC0000000 and c != 0xC000013A          # lo mató el sistema a media faena; Ctrl+C no cuenta


def insiste(c, env=None, veces=5, lang="es"):
    """Lanza una orden y, si el proceso muere de golpe, la repite: la semilla no tiene la culpa y nadie ha de estar mirando."""
    for k in range(veces + 1):
        r = subprocess.run(c, env=env).returncode
        if not muerto(r) or k == veces: return r
        console(f"el proceso murió de golpe (código {r}): se repite el mismo mapa", lang)


def console(text, lang):
    print(i18n.log_line(text, lang), flush=True)


def main(argv=None):
    faulthandler.enable()          # si el proceso muere de golpe, que el registro diga dónde
    o = opciones().parse_args(argv)
    if o.orden == "entornos":
        from .entornos import ENTORNOS
        for k, e in ENTORNOS.items():
            if o.lang == "en":
                print(f"{i18n.REGIONS[k]:14s} {i18n.tr(e['nombre'], o.lang)} · " +
                      ", ".join(i18n.tr(v["nombre"], o.lang) for v in e["variantes"]))
            else: print(f"{k:13s} {e['nombre']}: {', '.join(v['nombre'] for v in e['variantes'])}")
        return 0
    if o.orden == "interfaz":
        from .interfaz import abre
        explicit = any(a.split("=")[0] in ("--lang", "--idioma") for a in (sys.argv[1:] if argv is None else argv))
        files = any(a.split("=")[0] in ("--file-language", "--idioma-archivos") for a in (sys.argv[1:] if argv is None else argv))
        return abre(o.puerto, not o.sin_navegador, o.lang, explicit, o.idioma if files else "")
    if o.orden == "registro":
        from .plano import registro
        registro(o.salida, idioma=o.idioma)
        return 0
    if o.orden == "malla": return 1 if mallas(o.mapa, lambda s: console(s, o.lang), o.idioma) else 0
    if o.orden == "lote": return 1 if lote(o) else 0
    if o.orden in ("transitabilidad", "banco"):
        try:
            if o.orden == "banco":
                from .banco import ejecuta
            else:
                from .transito import ejecuta
            return ejecuta(o)
        except (ValueError, OSError, KeyError) as exc:
            print(f"Diagnostics failed. {i18n.message(str(exc), o.lang)}" if o.lang == "en" else f"No se completó el diagnóstico. {exc}", file=sys.stderr)
            return 2
    valida(o)
    if not {"MAPGEN_LOTE", "MAPGEN_HIJO"} & set(os.environ):
        env = {**os.environ, "MAPGEN_HIJO": "1", "PYTHONPATH": os.pathsep.join(x for x in (str(Path(__file__).resolve().parents[1]), os.environ.get("PYTHONPATH", "")) if x)}; return insiste([sys.executable, "-m", "mapgen", *(sys.argv[1:] if argv is None else argv)], env, lang=o.lang)
    say = lambda s: console(s, o.lang)
    try: d, I = nuevo(o, say)
    except OSError as exc:
        say(f"No se pudo publicar el mapa: {exc}")
        return 4
    malas = con_malla(o, [d], say)
    return 5 if malas else 3 if I["auditoria"]["fallos"] else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit as exc:
        if isinstance(exc.code, str):
            print(i18n.message(exc.code, cli.languages(sys.argv[1:])[0]), file=sys.stderr)
            sys.exit(2)
        raise
