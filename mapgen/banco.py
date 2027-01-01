"""Banco reproducible. Las órdenes públicas nunca escriben en las referencias."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time

from . import entrega, i18n, malla

REFERENCIA = Path(__file__).parent / "data" / "banco" / "mundos.json"
RAIZ = Path(__file__).resolve().parents[1]


def orden(c):
    return ["nuevo", "--entorno", c["entorno"], "--variante", c["variante"],
            "--semilla", str(c["semilla"]), "--tamano", str(c["tamano"]),
            "--nombre", c["nombre"], "--traza", str(c["traza"]), "--solo-base",
            "--sin-malla", *(["--fijar", *c["fijar"]] if c["fijar"] else [])]


def memoria():
    """Máximo residente del hijo que genera el mundo, en MiB."""
    if sys.platform == "win32":
        import ctypes as ct
        from ctypes import wintypes as w

        class Contadores(ct.Structure):
            _fields_ = [("cb", w.DWORD), ("fallos", w.DWORD), ("maximo", ct.c_size_t),
                        ("resto", ct.c_size_t*7)]
        c = Contadores()
        c.cb = ct.sizeof(c)
        if ct.windll.psapi.GetProcessMemoryInfo(w.HANDLE(-1), ct.byref(c), c.cb):
            return round(c.maximo/1048576, 1)
    else:
        import resource
        b = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(b/(1048576 if sys.platform == "darwin" else 1024), 1)


def genera(c, raiz):
    """Un proceso limpio por semilla. Workbench se ejecuta aparte y en serie."""
    log = raiz / (c["nombre"]+".log")
    entorno = dict(os.environ, PYTHONPATH=str(RAIZ), PYTHONIOENCODING="utf8",
                   MAPGEN_LOTE="1", OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="2")
    inicio = time.monotonic()
    with log.open("wb") as archivo:
        p = subprocess.run([sys.executable, "-B", "-m", "mapgen.banco", *orden(c),
                            "--salida", str(raiz)], cwd=RAIZ, env=entorno, timeout=1800,
                           stdout=archivo, stderr=subprocess.STDOUT)
    tiempo = round(time.monotonic()-inicio, 2)
    if p.returncode:
        raise ValueError(f"El generador terminó con código {p.returncode}. "
                         + log.read_text("utf8", errors="replace")[-500:])
    return {"segundos": tiempo, "pico_mib": json.loads(log.read_text("utf8").splitlines()[-1])}


if __name__ == "__main__":
    from .__main__ import main
    codigo = main()
    print(json.dumps(memoria()))
    sys.exit(codigo)


def firma(objeto):
    b = json.dumps(objeto, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(b.encode("utf8")).hexdigest()


def distribucion(capas, lado):
    """Cuadrículas de 128 m. Incluye vacíos y conserva la posición de cada celda."""
    import re
    import numpy as np
    patron = re.compile(rb"^  coords ([-\d.]+) [-\d.]+ ([-\d.]+)", re.M)
    grupos = {
        "vegetacion": "Arboles Arbustos Monte Plantas Cultivos Lindes",
        "detalle": "Detalle Restos Calle Parque Senales Labranza Cercados",
        "construccion": "Edificios Militar Industria Infraestructura",
    }
    res = {}
    for grupo, capas_grupo in grupos.items():
        n = lado//128
        celdas = np.zeros((n, n), dtype=int)
        for nombre in capas_grupo.split():
            f = capas / (nombre+".layer")
            if not f.exists():
                continue
            puntos = np.array(patron.findall(f.read_bytes()), float).reshape(-1, 2)
            x, z = np.clip(np.floor(puntos.T/128).astype(int), 0, n-1)
            np.add.at(celdas, (z, x), 1)
        res[grupo] = dict(total=int(celdas.sum()), ocupadas=int(np.count_nonzero(celdas)),
                          p10_50_90=np.percentile(celdas, [10, 50, 90]).round(2).tolist(),
                          firma=firma(celdas.tolist()))
    return res


def mide(mapa, c):
    datos = entrega.lee_informe(i18n.find(mapa, "informe.json"))
    if mapa.name != c["nombre"] or datos["receta"]["argv"] != orden(c):
        raise ValueError("La receta exportada no coincide con el caso.")
    if not entrega.confirma(mapa, datos, datos.get("ejecucion")):
        raise ValueError("Faltan recursos o se ha alterado el mapa publicado.")
    if datos["auditoria"]["fallos"]:
        raise ValueError("La geometría no supera la auditoría del generador.")
    # confirma() above always verifies the real, localised JPEG. Only the
    # historical aggregate uses its equivalent with the original legend.
    archivos = datos["publicacion"]["archivos"]
    traducido = i18n.filename("plano.jpg", "en")
    if traducido in archivos and "plano.jpg" not in archivos and datos.get("plano_referencia_sha256"):
        archivos = archivos.copy()
        del archivos[traducido]
        archivos["plano.jpg"] = datos["plano_referencia_sha256"]
    grupos = {}
    for k, valor in archivos.items():
        if k.endswith(".layer"):
            grupo = "capa/"+Path(k).stem
        else:
            grupo = next((p for p in ("Terreno", "Mapa", "Suelos") if f"/{p}/" in k), "resto")
        grupos.setdefault(grupo, {})[k] = valor
    # El manifiesto de entrega excluye la capa mutable del gestor de IA.
    # Se compara con y sin los enlaces esperados para detectar cambios en ambas.
    gm = mapa / f"Worlds/GameMaster/GM_{mapa.name}_Layers/default.layer"
    capa = gm.read_text("utf8")
    estado = malla.estado(mapa)
    if estado not in ("ausente", "verificada") or (estado == "ausente" and "NavmeshFile " in capa):
        raise ValueError(f"No se puede comprobar la capa del gestor de IA. Malla {estado}.")
    grupos["gestor"] = malla.enlaza(capa, mapa)[0]
    medidas = {k: datos[k] for k in ("auditoria", "riqueza", "km_de_via", "puentes", "edificios")}
    medidas["materiales_max"] = datos["vegetacion"]["maximo"]
    medidas["balance"] = firma({k: datos.get(k) for k in (
        "instalaciones", "balance", "reparado", "vegetacion", "estacion", "orografia", "castillo", "presa")})
    medidas["distribucion"] = distribucion(mapa/f"Worlds/{mapa.name}/{mapa.name}_Layers", c["tamano"])
    return dict(archivos=len(archivos)+1, firmas={k: firma(v) for k, v in sorted(grupos.items())}, medidas=medidas)


def navegacion(diagnostico, controles):
    from .transito import PERFILES
    if diagnostico["malla"] != "verificada" or set(diagnostico["perfiles"]) != set(PERFILES):
        raise ValueError("No se pudieron evaluar los dos perfiles de navegación.")
    resumen = {"motor": diagnostico["motor"]["version"],
               "avisos": len(diagnostico["motor"]["avisos"])}
    for perfil, p in diagnostico["perfiles"].items():
        tramos = {}
        for ctrl in controles:
            r = next(v for v in p["rutas"] if v["id"] == ctrl["via"])
            a, b = ctrl["inicio"], ctrl["fin"]
            if not 0 <= a < b <= r["muestras"]:
                raise ValueError("Tramo de control fuera de la vía")
            sin = sum(max(0, min(b, fin)-max(a, ini)) for ini, fin in r["sin_eje"])
            tramos[ctrl["nombre"]] = b-a-sin
        resumen[perfil] = {
            "m2": p["m2"], "principal_m2": p["principal_m2"],
            "vias": {str(r["id"]): [r["muestras"], r["eje"], r["cubiertas"], r["principal"]]
                     for r in p["rutas"]},
            "pasos": [x["id"] for x in p["cruces"] if x["paso"]],
            "desvios": [x["id"] for x in p["cruces"] if x["desvio"]],
            "accesos": [i for i, d in enumerate(p["destinos"]) if d["principal"]],
            "exteriores": [i for i, d in enumerate(p["edificios"]) if d["estado"] == "principal"],
            "huecos": [[x["via"], x["x"], x["z"], x["metros"]] for x in p["avisos"]
                       if x["tipo"] == "hueco"],
            "controles": tramos,
        }
    return resumen


def compara_nav(antes, ahora):
    # La triangulación puede variar entre pasadas de Workbench. Conservamos
    # ubicaciones, cobertura por vía, accesos, pasos y testigos de tolerancia cero.
    from .transito import PERFILES
    fallos, notas = [], []
    if ahora["motor"] != antes["motor"]:
        fallos.append("La versión de Workbench no coincide con la referencia.")
    if ahora["avisos"] > antes["avisos"]:
        fallos.append("Han aumentado los avisos del motor.")
    for perfil in PERFILES:
        a, b = antes[perfil], ahora[perfil]
        for k in ("m2", "principal_m2"):
            if b[k] < a[k]*.99:
                fallos.append(f"{perfil} · {k} ha perdido más del 1 %")
        for k in ("pasos", "desvios", "accesos", "exteriores"):
            perdidos = sorted(set(a[k])-set(b[k]))
            if perdidos:
                fallos.append(f"{perfil} · {k} perdidos {perdidos}")
        for nombre, n in a["controles"].items():
            if b["controles"].get(nombre, 0) < n:
                fallos.append(f"{perfil} · {nombre} perdió cobertura en el eje")
        if a["vias"].keys() != b["vias"].keys():
            fallos.append(f"{perfil} · inventario de vías distinto")
        for i in a["vias"].keys() & b["vias"].keys():
            v, w = a["vias"][i], b["vias"][i]
            if v[0] != w[0] or max(x-y for x, y in zip(v[1:], w[1:])) >= 16:
                fallos.append(f"{perfil} · menor cobertura o muestreo distinto en vía {i}")
        for i, x, z, m in b["huecos"]:
            if not any(j == i and (u-x)**2+(v-z)**2 <= 4 and m <= l+.5 for j, u, v, l in a["huecos"]):
                fallos.append(f"{perfil} · hueco nuevo o mayor en vía {i} ({x}, {z})")
        if a != b:
            notas.append(f"{perfil} · variación de la malla, consultar el detalle")
    return fallos, notas


def casos():
    from .entornos import ENTORNOS
    d = json.loads(REFERENCIA.read_text("utf8"))
    if d["version"] != 1:
        raise ValueError("No se reconoce la versión de las referencias.")
    lista = d["casos"]
    nombres = [r["receta"]["nombre"] for r in lista]
    variantes = {(k, v["nombre"]) for k, e in ENTORNOS.items() for v in e["variantes"]}
    muestra = {(r["receta"]["entorno"], r["receta"]["variante"]) for r in lista}
    if (len(nombres) != len(set(nombres)) or muestra != variantes or len(lista) < 30
            or any(not n.isalnum() for n in nombres)
            or {r["receta"]["entorno"] for r in lista if "nav" in r} != set(ENTORNOS)):
        raise ValueError("Repertorio de referencias incompleto o repetido.")
    return lista


def compara(a, b):
    errores = []
    for grupo in ("firmas", "medidas"):
        for k in sorted(a[grupo].keys() | b[grupo].keys()):
            if a[grupo].get(k) != b[grupo].get(k):
                errores.append(f"Variación en {grupo} · {k}")
    if a["archivos"] != b["archivos"]:
        errores.append("Cambia el número de archivos.")
    return errores


def prueba(ref, o, salida):
    from . import transito
    c = ref["receta"]
    nombre = c["nombre"]
    fallos, notas = [], []
    resultado = dict(nombre=nombre, fallos=fallos, notas=notas, navegacion="no solicitada")
    try:
        with tempfile.TemporaryDirectory(prefix="mapgen-banco-") as temporal:
            raiz = o.desde.resolve() if o.desde else Path(temporal)
            if not o.desde:
                coste = genera(c, raiz)
                resultado["coste"] = coste
                for campo, limite in [("segundos", ref["segundos_base"]*2),
                                      ("pico_mib", ref["pico_mib"]*1.25)]:
                    if coste[campo] and coste[campo] > limite:
                        notas.append(f"Revisar el rendimiento · {campo} supera {limite:.1f}")
            mapa = raiz / nombre
            resultado["mundo"] = mide(mapa, c)
            fallos.extend(compara(ref["mundo"], resultado["mundo"]))
            if o.con_malla and "nav" in ref:
                resultado["navegacion"] = "pendiente"
                if not o.desde:
                    malla.genera(mapa)
                d = transito.audita(mapa)
                carpeta = salida/nombre
                carpeta.mkdir()
                transito.guarda(d, carpeta, getattr(o, "idioma", "es"))
                nav = navegacion(d, ref.get("controles", []))
                resultado["nav"] = nav
                problemas, avisos = compara_nav(ref["nav"], nav)
                fallos.extend(problemas)
                notas.extend(avisos)
                resultado["navegacion"] = "con diferencias" if problemas else "evaluada"
            elif "nav" not in ref:
                resultado["navegacion"] = "sin referencia"
    except Exception as exc:
        # Un mapa fallido no debe impedir el diagnóstico del resto de variantes.
        fallos.append(f"{type(exc).__name__} · {exc}")
    return resultado


def ejecuta(o):
    from .transito import carpeta_salida
    lang = getattr(o, "lang", "es")
    idioma = getattr(o, "idioma", "es")
    def describe(issue):
        error, sep, detail = issue.partition(" · ")
        if sep and error.endswith("Error"):
            return error + sep + i18n.message(detail, lang)
        return i18n.message(issue, lang)

    lista = casos()
    if o.caso:
        elegidos = {x.casefold() for x in o.caso}
        lista = [r for r in lista if r["receta"]["nombre"].casefold() in elegidos]
        if len(lista) != len(elegidos):
            raise ValueError("Caso desconocido. Consulta banco --listar.")
        if o.con_malla and any("nav" not in r for r in lista):
            raise ValueError("Un caso seleccionado no tiene referencia de navegación.")
    if o.listar:
        for r in lista:
            c = r["receta"]
            if lang == "en":
                print(f"{c['nombre']:15s} {i18n.REGIONS[c['entorno']]:14s} {i18n.tr(c['variante'], lang)}"
                      + (" · with navmesh" if "nav" in r else ""))
                continue
            print(f"{c['nombre']:15s} {c['entorno']:13s} {c['variante']}"
                  + (" · con malla" if "nav" in r else ""))
        return 0
    if o.con_malla and not o.desde:
        if o.a_la_vez != 1:
            raise ValueError("Workbench requiere una única ejecución a la vez.")
        if malla.falta() or malla.abiertos():
            raise ValueError(malla.falta() or "Cierra el juego y Workbench antes de esta prueba.")
    if o.desde and not o.desde.is_dir():
        raise ValueError("La carpeta de proyectos no existe.")
    salida = carpeta_salida(o.salida, i18n.filename("banco", idioma))
    archivo = salida/i18n.filename("resultado.json", idioma)
    print(archivo, flush=True)
    total = {"version": 1, "referencia": entrega.huella(REFERENCIA), "previstos": len(lista),
             "con_malla": o.con_malla, "completo": False, "resultados": []}
    entrega.guarda_json(archivo, total)
    with ThreadPoolExecutor(max_workers=o.a_la_vez) as pool:
        for r in pool.map(lambda x: prueba(x, o, salida), lista):
            total["resultados"].append(r)
            print(r["nombre"], "·", " | ".join(map(describe, r["fallos"])) or i18n.tr("coincide", lang),
                  "· AI" if lang == "en" else "· IA", i18n.tr(r["navegacion"], lang), flush=True)
            for nota in r["notas"]:
                print("  "+i18n.message(nota, lang), flush=True)
            entrega.guarda_json(archivo, total)
    total["completo"] = True
    total["con_fallos"] = sum(bool(x["fallos"]) for x in total["resultados"])
    entrega.guarda_json(archivo, total)
    print(f"{len(lista)} cases · {total['con_fallos']} failed" if lang == "en" else f"{len(lista)} casos · {total['con_fallos']} con fallos")
    return int(bool(total["con_fallos"]))
