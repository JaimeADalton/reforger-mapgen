"""La interfaz: lo que ofrece existe en el programa, lo que no vale se rechaza, nadie de fuera puede usarla y una orden suya es la misma que se escribiría a mano."""
import http.client
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapgen import interfaz as F
from mapgen.__main__ import ajuste, fijar, opciones
from mapgen.caracter import CARACTER
from mapgen.core import Config
from mapgen.entornos import ENTORNOS, aplica

DATOS = Path(F.__file__).parent / "data"
PAG = (DATOS / "interfaz" / "app.js").read_text("utf8")
# Remove only the string lookup around labels. Validate keys, ranges and recipes
# in both languages against the same schema as before.
PAG = re.sub(r'\btr\(("[^"\\]*")\)', r"\1", PAG)
BASE = {"entorno": "montana", "variante": "gran valle", "semilla": 5, "tamano": 4096, "solo_base": True, "nombre": "Mi mapa ñ/..\\x", "fijar": {"caracter": "frente", "presa": "si", "militar": 1.5, "castillo": "auto", "bando": ""}}


def mal(d):
    try: F.pide(d)
    except F.Mal: return True
    return False


def orden():
    p = F.pide(BASE); assert p["nombre"] == "Mi_mapa_n_x" and p["fijar"] == {"caracter": "frente", "presa": "si", "militar": 1.5}, p
    o = opciones().parse_args(["nuevo", *F.orden(p)]); assert (o.entorno, o.variante, o.semilla, o.tamano, o.solo_base) == ("montana", "gran valle", 5, 4096, True); assert fijar(o.fijar) == p["fijar"]
    for k, x in (("entorno", "luna"), ("variante", "oasis"), ("semilla", "--salida"), ("semilla", -1), ("tamano", 100000), ("fijar", {"seed": "3"}), ("fijar", {"presa": "tal vez"}), ("fijar", {"militar": "nan"}), ("fijar", {"militar": 9}), ("fijar", {"caracter": "x"}), ("fijar", [1])): assert mal({**BASE, k: x}), (k, x)
    assert mal([]) and mal({}); assert p["malla"] and not F.pide({**BASE, "malla": False})["malla"], "la malla de la IA va de serie y se puede quitar"
    assert "con_malla: true" in PAG and '"--sin-malla", "--nombre"' in Path(F.__file__).read_text("utf8"), "la malla la pone la cola, no el proceso que dibuja el mapa"


def objeto(s):
    """Un objeto escrito en JavaScript, leído como diccionario."""
    return json.loads(re.sub(r"(?<=[{,])\s*([\w]+):", r' "\1":', re.sub(r":\s*\.(\d)", r": 0.\1", s)))


def mandos():
    """Lo que ofrece la página: {opción: valores} y {número: (de, a)}."""
    O, X = {}, {}; lista = lambda a, b: ", ".join(f'{i}: "{i}"' for i in range(int(a), int(b) + 1)); P = re.sub(r"\.\.\.contados\((\d), (\d)\)", lambda m: lista(*m.groups()), PAG); P = re.sub(r'contados\((\d), (\d), "([^"]+)"\)', lambda m: f'{{ auto: "{m[3]}", {lista(m[1], m[2])} }}', P)
    for k, v, n in re.findall(r'\bop\("(\w+)", "[^"]+", (\{.*?\}|SI|cuantas\((\d)\))', P): O[k] = {"auto", "si", "no"} if v == "SI" else {"auto", *map(str, range(int(n) + 1))} if n else set(objeto(v))
    for k, a, b in re.findall(r'\bnum\("(\w+)", "[^"]+", ([\d.]+), ([\d.]+)', PAG): X[k] = (float(a), float(b))
    for k, b in re.findall(r'\bvez\("(\w+)", "[^"]+"(?:, (\d))?', PAG): X[k] = (0., float(b or 3))
    return O, X


def opciones_reales():
    """Lo que ofrece la página es, ni más ni menos, lo que entiende el programa: las mismas opciones y los mismos límites. Cada carácter tiene su explicación y cada paisaje su foto."""
    c = Config(); O, X = mandos(); R = {k: set(V) for k, V in F.AJUSTES.items() if k != "caracter"}
    for k in {*R, *O}: assert hasattr(c, k), k; assert {v or "" for v in O.get(k, set())} == R.get(k), ("no es lo mismo en la página y en el programa", k, O.get(k), R.get(k))
    E = {**{k: tuple(map(float, v)) for k, v in F.EXACTO.items() if k != "detail"}, "militar": X["militar"]}; assert X == E, {k: (X.get(k), E.get(k)) for k in {*X, *E} if X.get(k) != E.get(k)}
    for k, (a, b) in X.items():
        assert hasattr(c, k), k
        for v in (a, b): p = F.pide({**BASE, "variante": "", "fijar": {k: v}}); assert fijar(opciones().parse_args(["nuevo", *F.orden(p)]).fijar) == p["fijar"], (k, v)
        assert mal({**BASE, "fijar": {k: b * 1.2 + 1}}), k
    a, b = (Config(seed=5, entorno="montana", variante="alpino", factores=x) for x in (None, {"forest": .4})); aplica(a); aplica(b); assert a.relief == b.relief and b.forest < a.forest * .45, "un factor solo mueve lo suyo"
    for k in CARACTER: assert re.search(rf'[{{,] ?"?{k}"?: \["', PAG), ("carácter sin explicar", k)
    D = F.datos(F.Archivo()); V = [v for e in D["entornos"] for v in e["variantes"]]; assert len(V) == sum(len(e["variantes"]) for e in ENTORNOS.values()) >= 33; assert all((DATOS / "paisajes" / f"{v['foto']}.jpg").exists() for v in V), "paisaje sin foto"


def ideas():
    """Cada idea de la página se puede pedir tal cual: nada de lo que propone está vedado en su paisaje."""
    L = re.findall(r'^ +\["([^"]+)", "[^"]+", (\{.*?\}), (\{.*?\})\],?$', PAG, re.M); assert len(L) >= 8, len(L)
    for n, q, f in L: f = objeto(f); p = F.pide({**BASE, **objeto(q), "fijar": f}); assert p["fijar"] == f, (n, f, p["fijar"])


def prevision():
    """Antes de generar se sabe qué saldrá, con los mismos números que usará el mapa, y qué no se puede pedir ahí."""
    p = F.pide({**BASE, "fijar": {"forest": .5, "caracter": "frente"}}); v = F.prevision(p); c = Config(seed=5, size=4096, entorno="montana", variante="gran valle", solo_base=True, **ajuste(p["fijar"])); aplica(c)
    for k in F.NUMEROS: assert abs(v["valores"][k] - getattr(c, k)) < 1e-3, (k, v["valores"][k], getattr(c, k)); a, b = v["banda"][k]; assert a <= b, k
    assert v["variante"] == "gran valle" and v["caracter"] == "frente" and v["valores"]["forest"] == .5 and "nieve" not in v["no"]
    w = F.prevision(F.pide({**BASE, "entorno": "arido", "variante": "oasis", "fijar": {}})); assert "nieve" in w["no"] and "nieve" not in F.pide({**BASE, "entorno": "arido", "variante": "oasis", "fijar": {"nieve": "mucha"}})["fijar"]
    x, y, z = (F.prevision(F.pide({**BASE, "fijar": f}))["terreno"] for f in ({}, {"ruinas": 3, "bando": "FIA"}, {"silueta": "llanura"})); assert x == y != z, "el boceto solo se rehace si cambia el terreno"


def repetir():
    """«Usar sus ajustes» no pierde nada por el camino: los números exactos de un mapa hecho con órdenes y el «sin mar» llegan iguales."""
    f = {"biggest": 1200, "nuclei_km2": .25, "rank_exp": .75, "sea_side": "interior", "forest": "x1.5", "castillo": "auto"}; p = F.pide({**BASE, "fijar": f}); g = fijar(opciones().parse_args(["nuevo", *F.orden(p)]).fijar)
    assert g == {"biggest": 1200, "nuclei_km2": .25, "rank_exp": .75, "sea_side": "", "forest": "x1.5"}, g; a = ajuste(g); assert "sea_side" in a["fijos"] and a["factores"] == {"forest": 1.5}
    c = Config(seed=3, entorno="costero", variante="rías y acantilados", **ajuste({"sea_side": ""})); aplica(c); assert c.sea_side == ""



def reloj():
    """La hora del mapa es la del sol. Medido en el motor: con longitud 0 y sin horario de verano, a 40° en julio sale a las 5,0 y se pone a las 19,4; con la longitud que trae el juego, a la 1,3 y a las 15,6."""
    from types import SimpleNamespace as N
    from mapgen.export import CIELO, SISTEMAS, cielo
    assert ' "UTC TimeZone" 0\n "Enable DST" 0\n "Initial Day Time" ' in SISTEMAS and " Longitude 0\n" in SISTEMAS
    h = lambda e, x: cielo(N(cfg=N(entorno=e, hora=x), ent={"cielo": {}}))["hora"]
    assert 5. < h("mediterraneo", "amanecer") < 6. and 18.4 < h("mediterraneo", "ocaso") < 19.4
    for e in CIELO: H = [h(e, x) for x in ("noche", "amanecer", "mañana", "mediodía", "tarde", "ocaso")]; assert H == sorted(H) and 8 <= h(e, "auto") <= 12, (e, H)

def resumen():
    assert F.resumen({})["mobiliario"] is None
    m = {"reubicadas": 4, "ajustadas": 7, "revisar": [{"motivo": "alineación", "desvio": 4.2}]}
    assert F.resumen({"mobiliario": m})["mobiliario"] == m
    r = F.resumen({"fijado": {"castillo": "si", "presa": "si", "industria": "si", "puertos": "no"}, "castillo": None, "presa": {"ha": 5.}, "instalaciones": [{"tipo": "industria"}]}); assert [q["hecho"] for q in r["pedido"]] == [False, True, True, True], r
    r = F.resumen({"fijado": {"fob": "2", "op": "1", "atalayas": "1", "cop": "0"}, "instalaciones": [{"tipo": "FOB"}, {"tipo": "OP", "planta": "atalaya"}]}); assert [(q["hecho"], q.get("van")) for q in r["pedido"]] == [(False, 1), (False, 0), (True, 1), (True, 0)], r
    r = F.resumen({"fijado": {"rios": "5", "lagos": "3", "encuentro": "juntos", "acantilados": "muchos", "valles": "2"}, "orografia": {"rios": 4, "lagos": 3, "encuentro": [4, 4], "acantilados": [2, 0], "valles": 2}}); assert {q["que"]: (q["hecho"], q.get("van")) for q in r["pedido"]} == {"rios": (False, 4), "lagos": (True, 3), "encuentro": (True, None), "acantilados": (False, None), "valles": (True, 2)}, r


def orografia():
    """Lo que un paisaje no puede dar se dice antes de pedirlo, y el boceto se rehace con cada mando del relieve y del agua."""
    v = lambda e, x, f={}: F.prevision(F.pide({**BASE, "entorno": e, "variante": x, "fijar": f}))
    assert {"valles", "rios", "lagos", "encuentro"} <= set(v("tropical", "delta")["no"]) and "brazos" not in v("tropical", "delta")["no"]; assert "valles" in v("artico", "fiordo")["no"]; assert not {"valles", "rios", "lagos", "encuentro", "brazos", "montanas", "acantilados"} & set(v("templado", "media montaña")["no"])
    base = v("templado", "media montaña")["terreno"]
    for k, x in dict(valles="3", rios="5", lagos="4", encuentro="juntos", brazos="2", montanas="4", acantilados="muchos").items(): assert v("templado", "media montaña", {k: x})["terreno"] != base, k
    assert any("bifurcaciones" in a["t"] for a in v("templado", "media montaña", {"rios": "0", "brazos": "2"})["avisos"])


def web():
    V = F.servidor(0); n = V.server_port; threading.Thread(target=V.serve_forever, daemon=True).start()
    def pide(m, u, d=None, **c):
        h = http.client.HTTPConnection("127.0.0.1", n, timeout=20); h.request(m, u, None if d is None else json.dumps(d), {k.replace("_", "-"): v for k, v in c.items()}); r = h.getresponse(); return r.status, r.read()
    assert V.server_address[0] == "127.0.0.1"
    assert all(pide("GET", u)[0] == 200 for u in ("/", "/estilo.css", "/app.js", "/maqueta.js", "/datos", "/estado", "/mapas", "/foto?n=montana_gran_valle"))
    r = pide("GET", "/")[1].decode(); assert V.llave in r and "<script>" not in r and not re.search(r"(src|href)=\"https?:", r), "la página no carga nada de fuera ni lleva guiones sueltos"
    assert pide("GET", "/datos", Host="malo.example")[0] == 403, "otro nombre de equipo"
    assert pide("POST", "/generar", BASE, X_Llave=V.llave, Origin="http://malo.example")[0] == 403, "otra web"
    assert pide("POST", "/generar", BASE)[0] == 403, "sin llave"
    for u in ("/plano?id=../mapgen", "/plano?id=mapas_v2/../../x", "/mini?id=", "/mapgen/core.py", "/plano?id=C:%5CWindows", "/foto?n=../interfaz/app", "/relieve?id=mapas_v2/..", "/obra?mapa=../x", "/obra?cola=99", "/obra?boceto=99"): assert pide("GET", u)[0] == 404, u
    assert pide("POST", "/generar", {**BASE, "entorno": "luna"}, X_Llave=V.llave)[0] == 400
    s, r = pide("POST", "/prevision", BASE, X_Llave=V.llave); assert s == 200 and json.loads(r)["variante"] == "gran valle"; assert pide("POST", "/boceto", BASE)[0] == 403
    a, b = (json.loads(pide("POST", "/boceto", {**BASE, "tamano": 2048, "semilla": q}, X_Llave=V.llave)[1])["n"] for q in (5, 6)); L, i, t0 = [], 0, time.time()
    while time.time() - t0 < 90 and not (L and L[-1]["k"] in ("fin", "fallo")):
        h = http.client.HTTPConnection("127.0.0.1", n, timeout=20); h.request("GET", f"/obra?boceto={b}&desde={i}"); q = h.getresponse(); x = q.read().decode(); i = int(q.getheader("X-Sigue")); L += [json.loads(y) for y in x.splitlines()]; time.sleep(.1)
    assert b > a and L[0]["k"] == "mapa" and L[0]["semilla"] == 6 and L[-1]["k"] == "fin" and sum(q["k"] == "erosion" for q in L) > 5, [q["k"] for q in L][-5:]
    V.boceto.cierra(); V.cola.cierra(); V.shutdown(); V.server_close()


def cola():
    """Dos mapas con el mismo nombre no se pisan, y lo que se cancela no llega a empezar."""
    F.libre, antes = (lambda: 0.), F.libre; Q = F.Cola(F.Archivo()); p = F.pide({**BASE, "nombre": "Prueba_de_cola"}); a, b = Q.pon(p), Q.pon(p); J = Q.ve(); assert [j["mapa"] for j in J] == ["Prueba_de_cola", "Prueba_de_cola_2"], J
    Q.quita(b); time.sleep(.2); J = Q.ve(); assert [j["estado"] for j in J] == ["espera", "cancelado"], J; Q.cierra(); F.libre = antes
    assert F.TAMANOS == (2048, 3072, 4096, 6144, 8192, 10240) and set(F.TAMANOS) == set(F.MEMORIA); antes = F.shutil.disk_usage; F.shutil.disk_usage = lambda _: type("D", (), {"free": 4.2e9})(); Q = F.Cola(F.Archivo()); F.libre, L = (lambda: 0.), F.libre; g = F.pide({**BASE, "tamano": 10240, "malla": False})
    try: Q.pon({**g, "malla": True}); raise AssertionError("la malla no cabe en el disco")
    except F.Mal as e: assert "quita su casilla" in str(e), "si lo que no cabe es la malla, se dice"
    Q.pon(g)
    try: Q.pon(g); raise AssertionError("un mapa que no cabe en el disco entró en la cola")
    except F.Mal as e: assert "disco" in str(e)
    Q.cierra(); F.shutil.disk_usage = antes; F.libre = L
    j = {"variacion": 1, "fase": "", "parte": 0.}
    for t, v in (("[   22 s] terreno", .12), ("[  316 s] reparación 1: {}", .6), ("[  626 s] queda un fallo de trazado: se prueba otra variación", .02), ("[ 884 s] listo: x", 1.)): Q.oye(j, t); assert abs(j["parte"] - v) < 1e-9, (t, j)
    assert j["variacion"] == 2

def actualiza():
    """Al cambiar el programa con la aplicación abierta, arranca de nuevo con lo nuevo, en el mismo sitio, y quien la abre otra vez no se queda con la vieja."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as T:
        R = Path(F.__file__).parents[1]; shutil.copytree(R / "mapgen", Path(T) / "mapgen", ignore=shutil.ignore_patterns("__pycache__")); s = socket.socket(); s.bind(("127.0.0.1", 0)); n = s.getsockname()[1]; s.close(); u = f"http://127.0.0.1:{n}/"
        env = {**os.environ, "PYTHONPATH": T, "PYTHONIOENCODING": "utf8"}; c = [sys.executable, "-W", "ignore", "-m", "mapgen", "interfaz", "--puerto", str(n), "--sin-navegador"]; p = subprocess.Popen(c, cwd=T, env=env, stdout=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))

        def hasta(f):
            t0 = time.time()
            while time.time() - t0 < 60:
                if v := f(): return v
                time.sleep(.3)
            raise AssertionError("la aplicación no contesta")
        try:
            a = hasta(lambda: F.abierta(u)); f = Path(T) / "mapgen/surtido.py"; f.write_text(f.read_text("utf8") + "\n# cambio\n", "utf8")
            r = subprocess.run(c, cwd=T, env=env, capture_output=True, text=True, encoding="utf8"); assert r.returncode == 1 and "versión anterior" in r.stdout, r
            b = hasta(lambda: (v := F.abierta(u)) != a and v); assert p.poll() is None; r = subprocess.run(c, cwd=T, env=env, capture_output=True, text=True, encoding="utf8"); assert r.returncode == 0 and "ya está abierta" in r.stdout, r; assert F.abierta(u) == b
        finally: subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True) if os.name == "nt" else p.terminate(); p.wait(20)


if __name__ == "__main__":
    for f in (orden, opciones_reales, ideas, prevision, repetir, reloj, resumen, orografia, web, cola, actualiza): f(); print(f.__name__, "correcto")
    print("interfaz: correcta")
