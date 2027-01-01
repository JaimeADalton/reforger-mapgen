"""La interfaz: una página en el navegador, servida por este mismo equipo y solo para él.

    python -m mapgen interfaz

No sabe nada del paisaje: traduce lo que se elige a la misma orden que se escribiría a mano (`mapgen nuevo …`), la pone en cola y enseña lo que sale.
Los mapas se hacen de uno en uno y nunca se escribe encima de otro."""
import ctypes
import importlib
import json
import math
import os
import re
import secrets
import statistics
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import webbrowser
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import entrega, i18n
from .entrega import limpio
from .parametros import AJUSTES, EXACTO, FINOS, Mal, exacto, valor, normaliza

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = "mis_mapas"
PUERTO = 8471
TAMANOS = (2048, 3072, 4096, 6144, 8192, 10240)
PAGINA = {"/": ("index.html", "text/html"), "/estilo.css": ("estilo.css", "text/css"), "/app.js": ("app.js", "text/javascript"), "/maqueta.js": ("maqueta.js", "text/javascript")}
MEMORIA = {2048: 4., 3072: 5., 4096: 6., 6144: 10., 8192: 15., 10240: 19.}          # GB libres que se piden antes de empezar; medido: 4 en 4 km, 12 en 8 y 15,6 en 10
# qué instalación del informe demuestra que lo pedido se hizo
PRUEBA = {"aeropuerto": ("aeropuerto",), "puertos": ("puerto industrial", "puerto deportivo"), "puerto_naval": ("puerto",), "isla_fortificada": ("isla",), "industria": ("industria",), "mercancias": ("mercancías",), "electricidad": ("subestación",)}
CUENTA = {"fob": "FOB", "cop": "COP", "op": "OP", "atalayas": "OP", "controles": "control", "campamentos": "campamento"}
MALLA = (("abriendo", "Abriendo el mapa en el Workbench", .03), ("soldados", "Por dónde andan los soldados", .25), ("vehículos", "Por dónde ruedan los vehículos", .75), ("trayectos", "Trayectos largos", .95))
FASES = (("terreno", "Trazando la red de caminos", .12), ("red", "Levantando los pueblos", .28), ("pueblos", "Plantando el campo", .42), ("campo", "Repasando pieza por pieza", .55))
OCULTA = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)


def sello():
    """Qué versión del programa hay en el disco: cambia en cuanto se toca cualquiera de sus ficheros."""
    D = Path(__file__).parent; return format(zlib.crc32(repr(sorted((f.name, f.stat().st_mtime_ns, f.stat().st_size) for g in ("*.py", "data/*.json", "data/interfaz/*") for f in D.glob(g))).encode()), "08x")


def carga():
    """Todas las piezas de una vez. Si se fueran leyendo según hacen falta, tras una actualización se mezclarían unas viejas con otras nuevas."""
    for f in Path(__file__).parent.glob("*.py"):
        if not f.stem.startswith("__"): importlib.import_module(f"{__package__}.{f.stem}")


def donde(A):
    """Los defectos que quedaron sin arreglo y su sitio en el mapa: [(qué, x, z)]. Cada clase los apunta a su modo; el sitio son siempre los dos primeros números."""
    o = [[k, *[v for v in q if isinstance(v, (int, float))][:2]] for k, L in (A.get("ejemplos") or {}).items() for q in L[:3]]; return [q for q in o if len(q) == 3][:6]


def minutos_malla(lado): return .4 + .17 * (lado / 1024) ** 2          # medido: abrir el Workbench y recorrer el mapa


def memoria_malla(lado): return 6. + .06 * (lado / 1024) ** 2


def libre():
    """GB de memoria que quedan de verdad: el menor de lo físico y lo comprometible."""
    if os.name != "nt": return 1e9
    class M(ctypes.Structure): _fields_ = [("l", ctypes.c_ulong), ("c", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ("tf", "lf", "tc", "lc", "tv", "lv", "x")]
    m = M(); m.l = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return min(m.lf, m.lc) / 2 ** 30


def ocupa(lado, malla=False): return .018 * (lado / 1000) ** 2 * (2 if malla else 1)          # GB, con holgura; la malla pesa tanto como el mapa


def file_language(d):
    lang = d.get("idioma", "es")
    if lang not in i18n.LANGUAGES:
        raise Mal("Idioma de archivos desconocido")
    return lang


def pide(d):
    """Lo que llega de la página, revisado contra lo que el programa admite. Devuelve la ficha limpia."""
    from .entornos import ENTORNOS
    if not isinstance(d, dict): raise Mal("Petición mal formada")
    e, v = d.get("entorno"), d.get("variante") or ""
    if not isinstance(e, str) or e not in ENTORNOS: raise Mal("Elige un entorno")
    if v and v not in [x["nombre"] for x in ENTORNOS[e]["variantes"]]: raise Mal(f"El paisaje «{v}» no pertenece al entorno elegido")
    if any(not re.fullmatch(r"[0-9]{1,10}", str(d.get(k))) for k in ("semilla","tamano")):
        raise Mal("La semilla y el tamaño deben ser números enteros")
    s, t = int(d["semilla"]), int(d["tamano"])
    if not 0 <= s < 2 ** 31: raise Mal("La semilla va de 0 a 2147483647")
    if t not in TAMANOS: raise Mal(f"El tamaño puede ser {', '.join(map(str, TAMANOS))}")
    for k in ("solo_base", "malla"):
        if k in d and type(d[k]) is not bool:
            raise Mal(f"«{k}» requiere un booleano JSON")
    f = d.get("fijar", {})
    if not isinstance(f, dict): raise Mal("Petición mal formada")
    F = normaliza(f.items())
    try: n = entrega.nombre(d["nombre"]) if d.get("nombre") else ""
    except ValueError as exc: raise Mal(str(exc)) from exc
    traza = d.get("traza", 0)
    if type(traza) is not int or not 0 <= traza < 2**31: raise Mal("Trazado incorrecto")
    p = {"idioma": file_language(d), "traza": traza, "entorno": e, "variante": v, "semilla": s, "tamano": t, "malla": d.get("malla", True), "solo_base": d.get("solo_base", False), "fijar": F, "nombre": n}
    for k in vetos(e, v or resuelve(p, solo=())[1]["variante"], t): F.pop(k, None)          # lo que en ese paisaje no tiene sentido no llega a la orden
    return p


def orden(p):
    c = ["--entorno", p["entorno"], "--variante", p["variante"], "--semilla", str(p["semilla"]), "--tamano", str(p["tamano"])] + ["--solo-base"] * p["solo_base"]
    if p.get("traza"): c.extend(["--traza",str(p["traza"])])
    return c + (["--fijar", *(f"{k}={v}" for k, v in p["fijar"].items())] if p["fijar"] else [])


def carpetas():
    """Las carpetas del proyecto que guardan mapas terminados."""
    return sorted((d for d in RAIZ.iterdir() if d.is_dir() and (d.name == SALIDA or d.name.startswith("mapas") or d.name in ("salida", "output", "my_maps"))), key=lambda d: (d.name != SALIDA, d.name))


def evaluacion(I, k, v):
    instalaciones = I.get("instalaciones", [])
    tipos = {q["tipo"] for q in instalaciones}
    O = I.get("orografia") or {}
    van = None
    hecho = None
    if k in O and str(v).isdigit() and isinstance(O[k], int):
        van = O[k]
        hecho = van == int(v)
    elif k in O and k == "encuentro":
        juntos, total = O[k]
        hecho = total > 1 and (juntos == total if v == "juntos" else juntos == 1)
    elif k == "acantilados" and k in O and v == "muchos":
        hecho = O[k][0] >= 8 or O[k][1] > 0
    elif k == "lagos" and k in O and v in ("si", "no"):
        van = O[k]
        hecho = bool(van) == (v == "si")
    elif k in ("castillo", "presa") and k in I and v in ("si", "no"):
        hecho = bool(I[k]) == (v == "si")
    elif "instalaciones" in I:
        if (k in CUENTA or k == "industria") and str(v).isdigit():
            tipo = CUENTA.get(k, "industria")
            van = sum(q["tipo"] == tipo and (k not in ("op", "atalayas") or
                      (q.get("planta") == "atalaya") == (k == "atalayas")) for q in instalaciones)
            hecho = van == int(v)
        elif k in PRUEBA:
            presentes = tipos.intersection(PRUEBA[k])
            seleccion = [q for q in instalaciones if q["tipo"] in presentes]
            if v in ("si", "no"):
                hecho = bool(presentes) == (v == "si")
            elif k == "puertos":
                if v == "ambos":
                    hecho = len(presentes) == 2
                    van = len(presentes)
                elif v == "escalonado":
                    hecho = any(q.get("planta") == "escalonado" for q in seleccion)
                else: hecho = f"puerto {v}" in presentes
            elif k == "puerto_naval":
                hecho = any(q.get("planta") == ("base naval" if v == "base" else v) for q in seleccion)
            elif k in ("aeropuerto", "electricidad"):
                if not seleccion or all(q.get("modalidad") for q in seleccion):
                    hecho = any(q["modalidad"] == v for q in seleccion)
    esperado = 2 if v == "ambos" else int(v) if str(v).isdigit() else 0
    parcial = hecho is False and van is not None and 0 < van < esperado
    estado = "sin verificar" if hecho is None else "hecho" if hecho else "parcial" if parcial else "incumplido"
    return {"que": k, "valor": v, "hecho": hecho, "estado": estado, **({"van": van} if van is not None else {})}


def resumen(I):
    """La falta de datos históricos no se interpreta como éxito."""
    L = [evaluacion(I, k, v) for k, v in (I.get("fijado") or {}).items()]
    B = I.get("balance") or {}; N = B.get("casas_por_pueblo") or []; C = {}
    for q in I.get("instalaciones") or []: C[q["tipo"]] = C.get(q["tipo"], 0) + 1
    P = I.get("presa"); return {"pedido": L, "mobiliario": I.get("mobiliario"), "pueblos": len(N), "casas_pedidas": sum(n["pedidas"] for n in N), "casas_puestas": sum(n["puestas"] for n in N), "instalaciones": C, "sitios": [{k: q.get(k) for k in ("tipo", "bando", "x", "z")} for q in I.get("instalaciones") or [] if q.get("x") is not None], "castillo": bool(I.get("castillo")), "embalse": P.get("ha") if isinstance(P, dict) else None,
                               "retiradas": B.get("piezas_retiradas_al_reparar", 0), "sin_sitio": sorted((B.get("escenas_sin_sitio") or {}).items(), key=lambda q: -q[1])[:6]}


class Archivo:
    """Los mapas que hay en disco. Se relee solo lo que ha cambiado."""
    def __init__(s):
        s.I, s.V, s.firmas, s.avisos = {}, {}, {}, {}
        s.c = threading.RLock()
        s.lector = threading.Lock()
        s.revisiones = {}

    def lee(s):
        with s.c:
            vistos = set()
            avisos = {}
            for d in carpetas():
                for f in i18n.reports(d):
                    if f.parent.name.startswith("."): continue
                    k = f"{d.name}/{f.parent.name}"
                    try:
                        st = f.stat()
                        firma = (st.st_mtime_ns, st.st_size, st.st_ino)
                        if s.firmas.get(k) != firma:
                            I = entrega.lee_informe(f)
                            resumen(I)
                            donde(I.get("auditoria", {}))
                            s.I[k] = (st.st_mtime, I)
                            s.firmas[k] = firma
                            s.V.pop(k, None)
                            s.revisiones.pop(k, None)
                        vistos.add(k)
                    except (OSError, ValueError, RecursionError, KeyError, TypeError, IndexError, AttributeError) as exc:
                        avisos[k] = str(exc)[:160]
            for k in set(s.I) - vistos:
                s.I.pop(k)
                s.firmas.pop(k, None)
                s.revisiones.pop(k, None)
                s.V.pop(k, None)
            s.avisos = avisos
            return dict(s.I)

    def ficha(s):
        from .entornos import ENTORNOS
        from . import malla
        E = {e["nombre"]: k for k, e in ENTORNOS.items()}; o = []
        for k, (m, I) in s.lee().items():
            P = I.get("parametros") or {}; c, n = k.split("/")
            ruta = RAIZ / c / n
            nav = ruta / malla.NAV
            if malla._diario(ruta).is_file():
                estado = "instalación pendiente"
            elif not nav.is_dir():
                estado = "ausente"
            else:
                estado = "por comprobar" if (nav / malla.FICHA).is_file() else "anterior sin verificar"
            semilla = P.get("seed")
            if type(semilla) is not int or not 0 <= semilla < 2**31:
                semilla = I["semilla"]
            publicacion = "sin manifiesto"
            if I.get("publicacion"):
                try:
                    entrega.comprueba(ruta)
                    if not i18n.find(ruta, "plano.jpg").stat().st_size: raise OSError
                    publicacion = "pendiente de comprobación"
                except OSError:
                    publicacion = "faltan recursos"
            o.append({"id": k, "estado_malla": estado, "avisos_motor": malla.avisos(RAIZ / c / n),
                      "estado_archivos": publicacion, "ultima_revision": s.revisiones.get(k),
                      "programa": I.get("programa"), "semilla_efectiva": semilla,
                      "cartografia": (ruta / f"Worlds/{n}/Mapa/Mapa.topo").is_file(),
                      "modo_malla": I.get("receta", {}).get("malla", "auto"),
                      "version_receta": I.get("receta", {}).get("version", 0), "traza": I.get("receta", {}).get("traza", 0),
                      "archivos": False, "carpeta": c, "nombre": n, "fecha": m, "entorno": E.get(I.get("entorno"), ""), "entorno_nombre": I.get("entorno", ""), "variante": I.get("variante", ""), "semilla": I.get("semilla"), "variacion": I.get("variacion", 0), "tamano": I.get("lado_m"), "caracter": P.get("caracter", ""), "estacion": I.get("estacion", ""),
                      "malla": estado == "verificada", "solo_base": bool(P.get("solo_base")), "fijado": I.get("fijado") or {}, "paquetes": I.get("paquetes") or [], "fallos": (I.get("auditoria") or {}).get("fallos"), "defectos": donde(I.get("auditoria") or {}), "edificios": I.get("edificios"), "km": I.get("km_de_via"), "puentes": I.get("puentes"), "piezas": (I.get("auditoria") or {}).get("piezas"), "segundos": I.get("segundos"), "obra": i18n.find(ruta, "obra.json.gz").exists(), "resumen": resumen(I)})
        return sorted(o, key=lambda q: -q["fecha"])

    def verifica(s, k):
        """Una sola lectura intensiva del disco cada vez, sin bloquear el listado."""
        from . import malla
        with s.lector:
            ruta = s.ruta(k)
            I = entrega.lee_informe(i18n.find(ruta, "informe.json"))
            archivos = "sin manifiesto"
            if I.get("publicacion"):
                try:
                    correcto = entrega.confirma(ruta, I, I.get("ejecucion"))
                    archivos = "íntegros" if correcto else "modificados o incompletos"
                except OSError:
                    archivos = "faltan recursos o no se pueden leer"
            estado = malla.estado(ruta)
            revision = time.time()
            with s.c:
                s.revisiones[k] = revision
            return dict(estado_archivos=archivos, archivos=archivos == "íntegros",
                        estado_malla=estado, malla=estado == "verificada", avisos_motor=malla.avisos(ruta),
                        ultima_revision=revision)

    def diferencias(s, k):
        """Compara la receta histórica sin regenerar el terreno."""
        from .entornos import ENTORNOS
        I = s.lee()[k][1]
        P = I.get("parametros", {})
        e = next((clave for clave, v in ENTORNOS.items() if v["nombre"] == I["entorno"]), "")
        p = pide(dict(entorno=e, variante=I["variante"], semilla=P.get("seed", I["semilla"]),
                      tamano=I["lado_m"], fijar=I.get("fijado", {}), solo_base=bool(P.get("solo_base"))))
        cfg, _ = resuelve(p)
        campos = [n for n in (*FINOS, "sea_side", "militar", "caracter") if n in P and hasattr(cfg, n)]
        return dict(comparados=len(campos), cambios=[
            [n, P[n], getattr(cfg, n)] for n in campos if P[n] != getattr(cfg, n)
        ])

    def tarda(s, lado, tiempos=None):
        """Minutos que suele llevar un mapa de ese lado en este equipo; si no se ha hecho ninguno, a ojo por la superficie."""
        v = tiempos if tiempos is not None else [I["segundos"] for _, I in s.lee().values() if I.get("segundos") and I.get("lado_m") == lado]
        return statistics.median(v) / 60 if v else 1.4 + .42 * (lado / 1024) ** 2

    def ruta(s, k):
        """Solo se sirve lo que está en la lista: de la petición nunca sale una ruta."""
        with s.c:
            if k not in s.I and k not in s.lee(): raise KeyError(k)
            c, n = k.split("/")
            ruta = RAIZ / c / n
            if not i18n.find(ruta, "informe.json").is_file(): raise KeyError(k)
            return ruta

    def plano(s, k, lado=0):
        f = i18n.find(s.ruta(k), "plano.jpg")
        if not lado: return f.read_bytes()
        m = f.stat().st_mtime
        if s.V.get(k, (0,))[0] != m:
            import cv2
            import numpy as np
            I = cv2.imdecode(np.frombuffer(f.read_bytes(), np.uint8), cv2.IMREAD_REDUCED_COLOR_4); I = cv2.resize(I, (lado, lado), interpolation=cv2.INTER_AREA); s.V[k] = (m, cv2.imencode(".jpg", I, [cv2.IMWRITE_JPEG_QUALITY, 86])[1].tobytes())
        return s.V[k][1]


class Cola:
    """Un mapa detrás de otro. Cada uno va en su proceso: si uno se cae, la interfaz sigue."""
    def __init__(s, archivo): s.A = archivo; s.J = []; s.c = threading.RLock(); s.n = 0; s.hay = threading.Event(); s.fin = False; threading.Thread(target=s.gira, daemon=True).start()

    def malla(s, mapa, lado, tras=None, idioma="es"):
        """La malla de la IA de un mapa ya hecho, como un trabajo más. Si viene de generarlo, va justo detrás."""
        with s.c:
            if any(j["mapa"] == mapa and j["que"] == "malla" and j["estado"] in ("espera", "en curso") for j in s.J): raise Mal("La malla de ese mapa ya está en marcha")
            s.n += 1; j = {"id": s.n, "que": "malla", "p": {"entorno": "", "variante": "", "tamano": lado, "idioma": idioma}, "mapa": mapa, "estado": "espera", "fase": "En cola", "parte": 0., "variacion": 1, "t0": None, "fin": None, "error": "", "proc": None, "obra": ""}; s.J.insert(s.J.index(tras) + 1 if tras else len(s.J), j); s.hay.set(); return j["id"]

    def nombre(s, p):
        b = p["nombre"] or i18n.project_name(p["entorno"], p["variante"], p["semilla"], file_language(p), random=True)
        usados = {j["mapa"].casefold() for j in s.J if j["estado"] in ("espera", "en curso")}
        return next(n for n in entrega.candidatos(b) if n.casefold() not in usados and not entrega.ocupado(RAIZ / i18n.filename(SALIDA, file_language(p)), n))

    def pon(s, p):
        with s.c:
            if sum(j["estado"] in ("espera", "en curso") for j in s.J) >= 50: raise Mal("Ya hay 50 mapas en cola")
            hay = shutil.disk_usage(RAIZ).free / 1e9 - 2.; pide = sum(ocupa(j["p"]["tamano"], j["p"].get("malla")) for j in s.J if j["estado"] in ("espera", "en curso")) + ocupa(p["tamano"], p.get("malla"))
            if pide > hay: raise Mal(f"No hay sitio en el disco: con lo que ya está en cola harían falta {pide:.1f} GB y quedan {max(hay, 0):.1f} utilizables".replace(".", ",") + (". Sin la malla de la IA sí cabe: quita su casilla y calcúlala cuando haya sitio." if p.get("malla") and pide - ocupa(p["tamano"], True) + ocupa(p["tamano"]) <= hay else ""))
            s.n += 1; j = {"id": s.n, "que": "mapa", "salida": i18n.filename(SALIDA, file_language(p)), "p": p, "mapa": s.nombre(p), "estado": "espera", "fase": "En cola", "parte": 0., "variacion": 1, "t0": None, "fin": None, "error": "", "proc": None, "obra": ""}; s.J.append(j); s.hay.set(); return j["id"]

    def quita(s, i):
        with s.c:
            j = next((j for j in s.J if j["id"] == i), None)
            if not j or j["estado"] not in ("espera", "en curso"): raise Mal("Ese mapa ya no está en marcha")
            j["estado"] = "cancelado"; j["fin"] = time.time(); j["fase"] = "Cancelado"
            if j["proc"]: j["proc"].terminate()          # solo el proceso que lanzó esta cola

    def obra(s, i): return next(j["obra"] for j in s.J if j["id"] == i and j["obra"])

    def ve(s):
        with s.c: return [{**{k: v for k, v in j.items() if k not in ("proc", "p", "obra", "estimacion")}, "entorno": j["p"]["entorno"], "variante": j["p"]["variante"], "tamano": j["p"]["tamano"], "lleva": round((j["fin"] or time.time()) - j["t0"]) if j["t0"] else 0, "parte": s.avance(j)} for i, j in enumerate(s.J) if i >= len(s.J)-60 or j["estado"] in ("espera", "en curso")]

    def avance(s, j):
        """Entre un paso y el siguiente pasan minutos sin noticias: la barra se va acercando al próximo, más deprisa cuanto más corto suela ser, y nunca lo da por hecho."""
        a = j["parte"]
        if j["estado"] != "en curso": return a
        if j.get("ta", (None,))[0] != (a, j["variacion"]): j["ta"] = ((a, j["variacion"]), time.time())
        M = j["que"] == "malla"
        if "estimacion" not in j:
            j["estimacion"] = (minutos_malla if M else s.A.tarda)(j["p"]["tamano"])
        b = min([q for _, _, q in (MALLA if M else FASES) if q > a] + [q for q in (.92, 1.) if q > a], default=1.)
        t = max(5., (b - a) * 60. * j["estimacion"])
        return round(a + (b - a) * .92 * (1. - math.exp(-1.6 * (time.time() - j["ta"][1]) / t)), 3)

    def cierra(s):
        s.fin = True; s.hay.set()
        for j in s.J:
            q = j["proc"]
            if q and q.poll() is None: q.terminate(); q.wait(5)
            if j["obra"]: borra(j["obra"])
        for _ in range(80):                                    # a la malla se le da tiempo a recoger: cierra su Workbench y deja el mapa como estaba
            if not any(j["que"] == "malla" and j["estado"] == "en curso" for j in s.J): break
            time.sleep(.5)

    def oye(s, j, t):
        """Una línea del registro → en qué anda."""
        m = re.match(r"\[ *\d+ s\] (.*)", t)
        if not m: return
        t = m[1]
        for f, x, a in FASES:
            if t == f: j["fase"], j["parte"] = x, a; return
        if m := re.match(r"reparación (\d+)", t): j["fase"], j["parte"] = f"Corrigiendo, pasada {m[1]}", min(.55 + .05 * int(m[1]), .88)
        elif t.startswith("auditoría:"): j["fase"], j["parte"] = "Escribiendo el proyecto", .92
        elif t.startswith("queda un fallo") or t.startswith("intento interrumpido"): j["variacion"] += 1; j["fase"], j["parte"] = "Volviendo a trazar el terreno", .02
        elif t.startswith("con estos pueblos no cabe"): j["fase"], j["parte"] = "Buscando un reparto de pueblos donde quepa lo pedido", .02
        elif t.startswith("listo:"): j["fase"], j["parte"] = "Terminado", 1.

    def traba(s, j):
        """¿Hay algo que impida empezarlo ahora mismo? Queda dicho en su fase."""
        from . import malla
        q = "Esperando a que quede memoria libre" if libre() < (MEMORIA[j["p"]["tamano"]] if j["que"] == "mapa" else memoria_malla(j["p"]["tamano"])) else "Esperando a que cierres el juego y el Workbench" if j["que"] == "malla" and malla.abiertos() else ""
        if q and j["estado"] == "espera": j["fase"] = q
        return q

    def teje(s, j):
        """Se hace aquí y no en otro proceso: así, al cancelar, el Workbench se cierra y el mapa queda como estaba."""
        from . import malla
        with s.c:
            if j["estado"] != "espera": return
            j["estado"] = "en curso"; j["t0"] = time.time(); j["fase"] = MALLA[0][1]

        def oye(t):
            for f, x, a in MALLA:
                if f in t: j["fase"], j["parte"] = x, a
        try:
            ruta = s.A.ruta(j["mapa"])
            nueva = malla.genera(ruta, oye, lambda: j["estado"] == "en curso" and not s.fin)
            pendiente = False
            if nueva and j["estado"] == "en curso" and not s.fin:
                j["fase"] = "Analizando la transitabilidad"
                with s.A.lector:
                    lang = file_language(j["p"])
                    pendiente = not malla.automatico(ruta, RAIZ / i18n.filename("diagnosticos", lang), idioma=lang)
            avisos = malla.avisos(ruta)
            e = ""
        except malla.SinMalla as x: e = str(x)
        except Exception as x: e = f"{type(x).__name__}: {x}"[:300]
        with s.c:
            if j["estado"] != "en curso": return
            j["fin"] = time.time()
            if e:
                j.update(estado="fallo", fase="No se pudo calcular la malla", error=e)
            else:
                fase = f"Malla con {len(avisos)} avisos del motor" if avisos else "Índices y archivos verificados"
                if len(avisos) == 1:
                    fase = "Malla con 1 aviso del motor"
                if pendiente:
                    fase += " · inspección pendiente"
                j.update(estado="hecho", fase=fase, error="", parte=1.)

    def activa(s):
        with s.c:
            return any(j["estado"] in ("espera", "en curso") for j in s.J)

    def gira(s):
        while not s.fin:
            with s.c:
                pendientes = [j for j in s.J if j["estado"] == "espera"]
                s.hay.clear()
            if not pendientes:
                s.hay.wait(2.)
                continue
            for j in pendientes:
                try:
                    if s.traba(j): continue
                    if j["que"] == "malla": s.teje(j)
                    else: s.ejecuta(j)
                except Exception as exc:
                    with s.c:
                        if j["estado"] != "cancelado":
                            j.update(estado="fallo", fase="No se pudo completar", fin=time.time(),
                                     error=f"{type(exc).__name__}: {exc}"[:300], proc=None)
                break
            else:
                s.hay.wait(2.)

    def ejecuta(s, j):
        from .__main__ import muerto, registro_libre
        with s.c:
            if j["estado"] != "espera" or s.fin: return
            j.update(estado="en curso", t0=time.time(), fase="Modelando el relieve")
        lang = file_language(j["p"])
        folder = i18n.filename(SALIDA, lang)
        base = RAIZ / folder
        base.mkdir(exist_ok=True)
        identificador = secrets.token_hex(16)
        archivo = base / j["mapa"] / i18n.filename("informe.json", lang)
        c = [sys.executable, "-u", "-m", "mapgen", "nuevo", *orden(j["p"]), "--sin-malla", "--nombre", j["mapa"], "--salida", str(base), "--file-language", lang]
        fd, j["obra"] = tempfile.mkstemp(".jsonl", "mapgen_obra_")
        os.close(fd)
        for v in [v for v in s.J if v["obra"] and v["fin"]][:-2]:
            borra(v["obra"])
            v["obra"] = ""
        env = {**os.environ, "MAPGEN_VIVO": j["obra"], "MAPGEN_HIJO": "1", "MAPGEN_TRABAJO": identificador,
               "MAPGEN_MALLA": "si" if j["p"].get("malla") else "no", "PYTHONIOENCODING": "utf8",
               "PYTHONPATH": str(RAIZ), "NUMBA_NUM_THREADS": str(max(2, (os.cpu_count() or 8) * 2 // 3))}
        ultimas = []
        _, registro = registro_libre(base, j["mapa"])
        with registro:
            for _ in range(6):
                with s.c:
                    if s.fin or j["estado"] != "en curso": return
                    proc = j["proc"] = subprocess.Popen(c, cwd=RAIZ, env=env, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, encoding="utf8", errors="replace", creationflags=OCULTA)
                try:
                    for t in proc.stdout:
                        registro.write(i18n.log_line(t.rstrip("\r\n"), lang) + "\n")
                        registro.flush()
                        ultimas = [*ultimas[-30:], t.rstrip()]
                        s.oye(j, t.rstrip())
                    cod = proc.wait()
                finally:
                    if proc.poll() is None: proc.terminate(); proc.wait(10)
                    proc.stdout.close()
                    j["proc"] = None
                    entrega.recoge(base, j["mapa"], identificador)
                if not muerto(cod) or archivo.exists(): break
        hecho = False
        if cod in (0, 3) and archivo.is_file():
            informe = entrega.lee_informe(archivo)
            hecho = entrega.confirma(archivo.parent, informe, identificador)
        with s.c:
            if j["estado"] == "cancelado": return
            j["fin"] = time.time()
            j["estado"] = ("hecho" if cod == 0 else "con defectos") if hecho else "fallo"
            j["fase"] = ("Terminado" if cod == 0 else "Terminado con defectos pendientes") if hecho else "No se pudo terminar"
            if hecho and j["p"].get("malla"):
                s.malla(f"{folder}/{j['mapa']}", j["p"]["tamano"], j, lang)
            if not hecho:
                j["error"] = next((x for x in reversed(ultimas) if x.strip()), "Falta el informe de esta ejecución")[:300]


class Boceto:
    """El relieve y el agua de lo que se está pidiendo, tallándose a la vista. Un solo proceso, siempre el mismo, para no esperar a que arranque; si se pide otro terreno, deja el que tenía a medias."""
    def __init__(s): s.q = None; s.n = 0; s.F = {}; s.c = threading.Lock(); s.uso = 0.; s.fin = False; threading.Thread(target=s.vela, daemon=True).start()

    def pide(s, p):
        if libre() < 3: raise Mal("Queda poca memoria libre para dibujar el relieve; prueba cuando termine el mapa en marcha")
        with s.c:
            if s.q is None or s.q.poll() is not None: s.q = subprocess.Popen([sys.executable, "-m", "mapgen.interfaz", "boceto"], cwd=RAIZ, env={**os.environ, "PYTHONIOENCODING": "utf8", "PYTHONUTF8": "1", "PYTHONPATH": str(RAIZ), "NUMBA_NUM_THREADS": "6"}, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, encoding="utf8", creationflags=OCULTA)
            f, ruta = tempfile.mkstemp(".jsonl", "mapgen_boceto_"); os.close(f); s.n += 1; s.F[s.n] = ruta; s.uso = time.time(); s.q.stdin.write(json.dumps({"orden": orden(p), "fichero": ruta}, ensure_ascii=False) + "\n"); s.q.stdin.flush()
            for k in [k for k in s.F if k < s.n - 6]: borra(s.F.pop(k))
            return s.n

    def vela(s):
        """Diez minutos sin que nadie pida nada: se suelta la memoria."""
        while not s.fin:
            time.sleep(20.)
            with s.c:
                if s.q and s.q.poll() is None and time.time() - s.uso > 600: s.q.terminate(); s.q = None

    def cierra(s):
        s.fin = True
        if s.q and s.q.poll() is None: s.q.terminate(); s.q.wait(5)
        for f in s.F.values(): borra(f)


def borra(f):
    """Un fichero de paso, de los que ha creado este programa. Si aún lo tiene abierto quien lo escribe, se queda para la limpieza del sistema."""
    try: Path(f).unlink(missing_ok=True)
    except OSError: pass


def trozo(ruta, desde, tope=6 << 20):
    """Lo que se ha apuntado desde ahí, sin partir ninguna línea."""
    with open(ruta, "rb") as f: f.seek(max(0, desde)); t = f.read(tope)
    i = t.rfind(b"\n") + 1; return t[:i], max(0, desde) + i


def dibujante():
    """Proceso aparte: python -m mapgen.interfaz boceto. Lee órdenes, una por línea, y va contando el relieve en el fichero que diga cada una."""
    import queue

    from . import costa, entornos, terrain, vivo
    from .__main__ import ajuste, fijar, opciones
    from .core import Config
    Q = queue.Queue()
    def lee():
        for t in sys.stdin: Q.put(t)
        os._exit(0)                                            # se cerró la página: aquí no queda nada que hacer
    threading.Thread(target=lee, daemon=True).start()
    while True:
        t = Q.get()
        while not Q.empty(): t = Q.get()                       # solo interesa lo último que se pidió
        d = json.loads(t); O = vivo.abre(d["fichero"]); O.basta = lambda: not Q.empty()
        try:
            o = opciones().parse_args(["nuevo", *d["orden"]]); c = Config(seed=o.semilla, size=o.tamano, entorno=o.entorno, variante=o.variante, solo_base=o.solo_base, **ajuste(fijar(o.fijar))); E = entornos.aplica(c); vivo.empieza(c, E); W = terrain.build(c); W.ent = E
            if O.basta(): raise vivo.Basta
            vivo.mira(W); O.vuelta(); terrain.hydrology(W); costa.esteros(W); O.vuelta(True); P = W.log.get("presa")
            O.di("fin", alto=round(float(W.H.max())), mar=round(float((W.H < -1).mean()) * 100), rios=0 if W.geo.get("seco") else sum(not getattr(L, "brazo", False) for L in W.rivers), lagos=len(W.lakes), embalse=P.get("ha") if isinstance(P, dict) else None)
        except vivo.Basta: O.di("basta")
        except (Exception, SystemExit) as x: O.di("fallo", que=f"No se pudo dibujar ese terreno: {x}"[:300])
        with O.c: O.limpia()


ENTORNOS_C = threading.Lock()
NUMEROS = ("relief", "forest", "crops", "river", "crags", "ways", "scattered", "nuclei_km2", "biggest", "plots", "rank_exp", "militar")
BANDAS = {}


def resuelve(p, semilla=None, solo=None):
    """Los ajustes tal como quedarían al empezar el mapa, sin hacerlo. Tarda milésimas."""
    from . import entornos
    from .__main__ import ajuste
    from .core import Config
    F = p["fijar"] if solo is None else {k: v for k, v in p["fijar"].items() if k in solo}
    with ENTORNOS_C:
        c = Config(seed=p["semilla"] if semilla is None else semilla, size=p["tamano"], entorno=p["entorno"], variante=p["variante"], solo_base=p["solo_base"], **ajuste(F))
        try: return c, entornos.aplica(c)
        finally: entornos.restaura()


def vetos(e, variante, tamano):
    """Lo que en este paisaje no tiene sentido pedir, y por qué."""
    from .entornos import ENTORNOS, propia
    v = next((x for x in ENTORNOS[e]["variantes"] if x["nombre"] == variante), {}); N = {}
    if propia(v): N["silueta"] = N["sea_side"] = "En este paisaje el relieve y el mar van juntos: cambiarlos sería otro paisaje"
    if e not in ("artico", "montana"): N["nieve"] = "Solo nieva en los paisajes árticos y de montaña"
    f = v.get("forma", {}); seco = "seco" in v.get("rasgos", ())
    if f.get("tipo") == "delta": N.update(dict.fromkeys(("valles", "montanas", "acantilados", "rios", "lagos", "encuentro"), "Un delta es llano y se lo reparten los brazos de su río: pide brazos"))
    if "islas" in f: N.update(dict.fromkeys(("valles", "brazos", "encuentro"), "Las islas son pequeñas: no dan para un valle mayor ni para ríos que se junten o se partan"))
    if f.get("tipo") == "fiordo": N["valles"] = "Aquí los valles son los fiordos: los llena el mar"
    if "cerros" in v["nombre"]: N["valles"] = "Es una llanura con cerros sueltos: no hay laderas entre las que abrir un valle"
    if seco: N.update(dict.fromkeys(("brazos", "lagos"), "Aquí los cauces van secos: solo llevan agua cuando llueve"))
    if tamano < 3072: N["presa"] = "Un embalse no cabe en un mapa de 2 km"
    return N


def prevision(p):
    """Qué va a salir con esto: los valores que pondrá la semilla, entre cuáles se mueve este paisaje y lo que se contradice."""
    c, E = resuelve(p); k = (p["entorno"], E["variante"], p["fijar"].get("caracter", ""), p["tamano"])
    if k not in BANDAS:
        q = {**p, "variante": E["variante"]}; M = [resuelve(q, s, ("caracter",))[0] for s in range(1, 41)]; BANDAS[k] = {n: [min(getattr(m, n) for m in M), max(getattr(m, n) for m in M)] for n in NUMEROS}
        if len(BANDAS) > 400: BANDAS.pop(next(iter(BANDAS)))
    F = p["fijar"]; km2 = (p["tamano"] / 1000) ** 2; sinmar = not c.sea_side and not c.forma.get("islas"); A = []; casa = lambda n: n not in ("", "auto", "no", None)
    if sinmar and any(casa(F.get(k_)) for k_ in ("puertos", "puerto_naval", "isla_fortificada")): A.append({"de": "agua", "t": "Has pedido puertos o isla, pero este mapa no tiene mar. Ponle costa en «Agua»."})
    if c.biggest > 30 * km2: A.append({"de": "pueblos", "t": f"Un pueblo de {c.biggest} casas no cabe entero en un mapa de {p['tamano'] / 1024:g} km: se quedará en las que quepan."})
    if c.forest + c.crops > .88: A.append({"de": "campo", "t": f"Bosque y cultivos suman el {round((c.forest + c.crops) * 100)} % del terreno: no quedará casi campo abierto y los cultivos saldrán recortados."})
    if float(c.militar) <= 0 and any(casa(F.get(k_)) and F[k_] != "0" for k_ in ("fob", "cop", "op", "controles", "campamentos", "atalayas")): A.append({"de": "militar", "t": "Has pedido bases, pero la presencia militar está en ninguna."})
    if F.get("mercancias") == "si" and (c.relief >= 175 or c.sea_side == "isla"): A.append({"de": "obras", "t": "Con este relieve el tren puede no encontrar por dónde pasar."})
    if casa(F.get("aeropuerto")) and (c.relief > 420 or p["tamano"] < 3072): A.append({"de": "militar", "t": "El aeropuerto necesita un llano largo: en un mapa tan " + ("pequeño" if p["tamano"] < 3072 else "quebrado") + " puede no caber."})
    if F.get("silueta") in ("valle", "dos valles", "colinas", "mesas", "piedemonte") and c.relief < 70: A.append({"de": "relieve", "t": f"Con {round(c.relief)} m de desnivel esa forma apenas se notará."})
    if casa(F.get("montanas")) and "relief" in F and c.relief < 110: A.append({"de": "relieve", "t": f"Con {round(c.relief)} m de desnivel, las montañas serán lomas. Sube el desnivel o déjalo sin tocar."})
    if casa(F.get("valles")) and F.get("silueta") in ("valle", "dos valles"): A.append({"de": "relieve", "t": "Los valles pedidos mandan sobre la forma del relieve."})
    if F.get("rios") == "0" and F.get("brazos", "auto") not in ("auto", "0"): A.append({"de": "agua", "t": "Sin ríos no puede haber bifurcaciones."})
    if F.get("rios") in ("0", "1") and F.get("encuentro") == "juntos": A.append({"de": "agua", "t": "Para que los ríos converjan hacen falta por lo menos dos."})
    if F.get("encuentro") == "juntos" and F.get("rios") not in ("0", "1") and not casa(F.get("valles")): A.append({"de": "relieve", "t": "Para que las aguas se junten, el relieve abrirá dos o tres valles que bajan a uno mayor."})
    n_ = sum(int(F[k_]) for k_ in ("montanas", "valles", "lagos") if str(F.get(k_, "")).isdigit())
    if n_ > 1.6 * km2 + 4: A.append({"de": "relieve", "t": f"En un mapa de {p['tamano'] / 1024:g} km no caben holgados tantos valles, montañas y lagos: saldrán más pequeños o alguno se quedará fuera."})
    f = {k_: v for k_, v in c.forma.items() if isinstance(v, (int, float, str))}; T = json.dumps([p["semilla"], p["tamano"], p["entorno"], E["variante"], c.sea_side, f, c.playas, c.lagos, c.valles, c.montanas, c.acantilados, c.rios, c.encuentro, c.brazos, c.presa, str(c.puertos), str(c.puerto_naval), str(c.isla_fortificada), round(float(c.relief), 3), round(float(c.river), 3), round(float(c.forest), 3)], ensure_ascii=False, default=str)
    return {"variante": E["variante"], "caracter": E["carácter"]["nombre"], "guerra": round(E["carácter"]["guerra"], 2), "estacion": E["estación"]["nombre"], "forma": c.forma.get("tipo", "colinas"), "mar": "isla" if c.forma.get("islas") else c.sea_side, "valores": {n: round(float(getattr(c, n)), 3) for n in NUMEROS}, "banda": BANDAS[k], "industria": str(c.industria), "no": vetos(p["entorno"], E["variante"], p["tamano"]), "avisos": A, "terreno": T}


def datos(archivo):
    from .caracter import CARACTER, ENTORNO
    from .entornos import ENTORNOS
    from . import malla
    T = {}
    for _, I in archivo.lee().values():
        if I.get("segundos") and I.get("lado_m") in TAMANOS: T.setdefault(I["lado_m"], []).append(I["segundos"])
    return {"entornos": [{"clave": k, "nombre": e["nombre"], "variantes": [{"nombre": v["nombre"], "foto": limpio(f"{k} {v['nombre']}").lower()} for v in e["variantes"]], "sin": [c for c, w in ENTORNO.get(k, {}).items() if not w]} for k, e in ENTORNOS.items()], "caracteres": list(CARACTER), "exactos": EXACTO, "opciones": AJUSTES, "receta": 1, "factores": [*FINOS, "detail"], "tamanos": TAMANOS, "memoria": MEMORIA, "salida": SALIDA, "output": i18n.filename(SALIDA, "en"), "minutos": {k: max(1, round(archivo.tarda(k, T.get(k, [])))) for k in TAMANOS}, "medido": sorted(T), "sin_malla": malla.falta(), "minutos_malla": {k: max(1, round(minutos_malla(k))) for k in TAMANOS}}


def servidor(puerto=PUERTO):
    SELLO = sello(); A = Archivo(); Q = Cola(A); B = Boceto(); LLAVE = secrets.token_urlsafe(24); D = Path(__file__).parent / "data"; pagina = lambda k: ((D / "interfaz" / PAGINA[k][0]).read_text("utf8").replace("%LLAVE%", LLAVE).encode(), PAGINA[k][1] + "; charset=utf-8"); FOTOS = {f.stem: f for f in (D / "paisajes").glob("*.jpg")}

    class Atiende(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def handle(s):
            # Al cerrar la pestaña se puede cortar la espera entre dos peticiones HTTP.
            try:
                super().handle()
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                s.close_connection = True

        def log_message(s, *a): pass

        def da(s, x, tipo="application/json; charset=utf-8", cod=200, mas=()):
            x = x if isinstance(x, bytes) else json.dumps(x, ensure_ascii=False, default=str).encode(); s.send_response(cod)
            for k, v in (("Content-Type", tipo), ("Content-Length", str(len(x))), ("Cache-Control", "no-store"), *mas, ("X-Content-Type-Options", "nosniff"), ("X-Frame-Options", "DENY"), ("Content-Security-Policy", "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; script-src 'self'; frame-ancestors 'none'")): s.send_header(k, v)
            s.end_headers(); s.wfile.write(x)

        def propio(s):
            """Otra web abierta en el navegador no puede hablar con el programa: ni con otro nombre de equipo ni desde otro origen."""
            h = {f"127.0.0.1:{s.server.server_port}", f"localhost:{s.server.server_port}"}; o = s.headers.get("Origin"); return s.headers.get("Host") in h and (o is None or o in {"http://" + x for x in h})

        def do_GET(s): s.haz(s.mira)

        def do_POST(s): s.haz(s.manda)

        def haz(s, f):
            try:
                if not s.propio(): return s.da({"error": "Petición de fuera"}, cod=403)
                f()
            except Mal as x: s.da({"error": str(x)}, cod=400)
            except (KeyError, FileNotFoundError): s.da({"error": "Eso ya no está"}, cod=404)
            except (ConnectionError, TimeoutError): s.close_connection = True
            except Exception as x: s.da({"error": f"Error del programa: {x}"}, cod=500)

        def mira(s):
            u = urlparse(s.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path in PAGINA: return s.da(*pagina(u.path))
            if u.path == "/foto": return s.da(FOTOS[q.get("n", "")].read_bytes(), "image/jpeg")
            if u.path == "/obra": return s.obra(q)
            if u.path == "/relieve": from .vivo import alza; return s.da(alza(A.ruta(q.get("id", ""))))
            if u.path == "/i18n.js":
                return s.da(i18n.script().encode(), "text/javascript; charset=utf-8")
            if u.path == "/transito.js":
                return s.da((D / "interfaz/transito.js").read_bytes(), "text/javascript; charset=utf-8")
            if u.path == "/transitabilidad":
                from . import transito
                with A.lector:
                    ruta = A.ruta(q.get("id", ""))
                    try:
                        html = transito.pagina(transito.audita(ruta), en_linea=True)
                    except (ValueError, OSError) as exc:
                        lang = q.get("lang", "es")
                        error = i18n.tr("No se pudo evaluar el mapa. ", lang) + i18n.message(str(exc), lang)
                        return s.da(error.encode(), "text/plain; charset=utf-8", 422)
                return s.da(html.encode(), "text/html; charset=utf-8")
            if u.path == "/datos": return s.da(datos(A))
            if u.path == "/mapas": return s.da(A.ficha())
            if u.path == "/estado": return s.da({"cola": Q.ve(), "avisos_archivo": A.avisos, "memoria": round(libre(), 1), "version": SELLO})
            if u.path == "/plano": return s.da(A.plano(q.get("id", "")), "image/jpeg")
            if u.path == "/mini": return s.da(A.plano(q.get("id", ""), 280), "image/jpeg")
            raise KeyError(u.path)

        def obra(s, q):
            """Los apuntes de un mapa en marcha, de un boceto o de un mapa ya hecho, desde donde se quedó quien los lee."""
            if "mapa" in q: return s.da(i18n.find(A.ruta(q["mapa"]), "obra.json.gz").read_bytes(), "text/plain; charset=utf-8", mas=(("Content-Encoding", "gzip"),))
            n = {k: int(q[k]) for k in ("cola", "boceto", "desde") if q.get(k, "").isdigit()}
            try: t, i = trozo(Q.obra(n["cola"]) if "cola" in n else B.F[n["boceto"]], n.get("desde", 0))
            except StopIteration: raise KeyError from None
            s.da(t, "text/plain; charset=utf-8", mas=(("X-Sigue", str(i)),))

        def manda(s):
            if not secrets.compare_digest(s.headers.get("X-Llave", ""), LLAVE): return s.da({"error": "Recarga la página: el programa se ha reiniciado"}, cod=403)
            n = int(s.headers.get("Content-Length") or 0)
            if n > 20000: raise Mal("Petición demasiado larga")
            try: d = json.loads(s.rfile.read(n) or b"{}")
            except ValueError: raise Mal("Petición mal formada") from None
            if s.path == "/verificar": return s.da(A.verifica(d["id"]))
            if s.path == "/diferencias": return s.da(A.diferencias(d["id"]))
            if s.path == "/recuperar":
                from . import malla
                try: malla.recupera(A.ruta(d["id"]))
                except malla.SinMalla as exc: raise Mal(str(exc)) from exc
                return s.da(A.verifica(d["id"]))
            if s.path == "/generar": return s.da({"id": Q.pon(pide(d))})
            if s.path == "/malla":
                from . import malla
                k = d.get("id", ""); r = A.ruta(k); I = A.lee()[k][1]; q = malla.falta()
                if q: raise Mal(q)
                if malla.tiene(r): raise Mal("Ese mapa ya tiene la malla")
                return s.da({"id": Q.malla(k, int(I["lado_m"]), idioma=file_language(d))})
            if s.path == "/cancelar": Q.quita(int(d.get("id") or 0)); return s.da({})
            if s.path == "/prevision": return s.da(prevision(pide(d)))
            if s.path == "/boceto": return s.da({"n": B.pide(pide(d))})
            if s.path == "/abrir": os.startfile(A.ruta(d.get("id", ""))); return s.da({})
            raise KeyError(s.path)
    class Oyente(ThreadingHTTPServer): allow_reuse_address = os.name != "nt"; daemon_threads = True          # en Windows, reutilizar la dirección dejaría abrir dos a la vez
    V = Oyente(("127.0.0.1", puerto), Atiende); V.cola = Q; V.boceto = B; V.llave = LLAVE; V.sello = SELLO; return V


OTRA_VEZ = 75          # con este código, el programa pide que lo arranquen de nuevo porque se ha actualizado


def vigila(V, cada=4.):
    """Si el programa se actualiza con la aplicación abierta, se cierra para volver a arrancar con lo nuevo. Espera a que no quede ningún mapa en marcha ni en cola y a que los ficheros dejen de cambiar."""
    antes = V.sello
    while not V.cola.fin:
        time.sleep(cada)
        try: x = sello()
        except OSError: continue          # a medio copiar
        if x != V.sello and x == antes and not V.cola.activa(): V.renueva = True; V.shutdown(); return
        antes = x


def abierta(url):
    """La versión de la aplicación que ya está escuchando ahí; vacío si es de antes de que se dijera."""
    try: return json.loads(urllib.request.urlopen(url + "estado", timeout=5).read()).get("version", "")
    except (OSError, ValueError, AttributeError): return ""


def abre(puerto=PUERTO, navegador=True, lang="es", explicit=False, files=""):
    """Un proceso que solo espera y otro que hace el trabajo: así, al actualizarse, arranca de nuevo en la misma ventana."""
    c = [sys.executable, "-m", "mapgen", "ui" if lang == "en" else "interfaz", *(["--lang", lang] if explicit else []), "--puerto", str(puerto)]; env = {**os.environ, "MAPGEN_APP": "1", "PYTHONPATH": os.pathsep.join(x for x in (str(RAIZ), os.environ.get("PYTHONPATH", "")) if x)}
    if os.environ.get("MAPGEN_APP"): return atiende(puerto, navegador, lang, explicit, files)
    if files: c.extend(["--file-language", files])
    while True:
        p = subprocess.Popen([*c, *([] if navegador else ["--sin-navegador"])], env=env)
        while True:
            try: r = p.wait(); break
            except KeyboardInterrupt: pass          # Ctrl+C les llega a los dos: se espera a que el otro recoja
        if r != OTRA_VEZ: return r
        navegador = False; print("Update installed. Restarting." if lang == "en" else "El programa se ha actualizado: vuelve a arrancar.", flush=True)


def atiende(puerto, navegador, lang="es", explicit=False, files=""):
    url = f"http://127.0.0.1:{puerto}/"
    base = url
    if explicit:
        url += "?lang=" + lang
    if files:
        url += ("&" if explicit else "?") + "files=" + files
    try: V = servidor(puerto)
    except OSError:                                            # ya estaba abierta: se enseña la que hay, si es la de ahora
        if (v := abierta(base)) == sello(): print(f"The app is already running at {url}" if lang == "en" else f"La interfaz ya está abierta en {url}"); navegador and webbrowser.open(url); return 0
        print("An earlier version is running. It will update after the current job. Otherwise close its window and relaunch." if lang == "en" else "Está abierta con una versión anterior. " + ("Se actualizará sola en cuanto acabe lo que tiene en marcha." if v else "Cierra su ventana negra, la que se llama «Generador de mapas», y vuelve a abrir el programa.")); return 1
    print(f"Map Generator at {url}\nKeep this window open. Press Ctrl+C or close the window to quit." if lang == "en" else f"Generador de mapas en {url}\nDeja esta ventana abierta mientras lo uses. Para cerrarlo, pulsa Ctrl+C o cierra la ventana.", flush=True); navegador and webbrowser.open(url)
    V.renueva = False; threading.Thread(target=carga, daemon=True).start(); threading.Thread(target=vigila, args=(V,), daemon=True).start()
    try: V.serve_forever()
    except KeyboardInterrupt: pass
    finally: V.cola.cierra(); V.boceto.cierra(); V.server_close()
    return OTRA_VEZ if V.renueva else 0


if __name__ == "__main__" and sys.argv[1:2] == ["boceto"]: dibujante()
