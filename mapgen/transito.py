"""Auditoría de solo lectura de rutas y accesos sobre el proyecto exportado."""
import base64
import json
from pathlib import Path
import re

import numpy as np
from scipy.ndimage import map_coordinates

from . import entrega, malla
from .navegacion import Red

PASO = .25
PERFILES = ("Soldiers", "BTRlike")
NUM = r"[-+0-9.eE]+"
XYZ = rf"({NUM}) ({NUM}) ({NUM})"
PIEZA = re.compile(r'/([^/\n"]+)\.et" \{|^ +coords '+XYZ+rf'(?:\n +angles {NUM} ({NUM}) {NUM})?(?:\n +scale ({NUM}))?', re.M)


def piezas(texto):
    modelo = None
    for m in PIEZA.finditer(texto):
        if m[1]:
            modelo = m[1]
        elif modelo:
            yield modelo, np.array(m.group(2, 3, 4), float), float(m[5] or 0), float(m[6] or 1)


def ejes(texto):
    for i, bloque in enumerate(texto.split("\n  coords ")[1:], 1):
        puntos, sep, resto = bloque.partition("RoadGeneratorEntity")
        modelo = re.search(r'/(RG_[^/\n"]+)\.et"', resto)
        if not sep or not modelo:
            raise ValueError(f"No se reconoce la vía {i}")
        rel = re.findall("Position "+XYZ, puntos)
        if len(rel) < 2:
            raise ValueError(f"Vía {i} sin trazado")
        eje = np.array(puntos.splitlines()[0].split(), float) + np.array(rel, float)
        senda = modelo[1].startswith(("RG_Trail", "RG_Path"))
        yield dict(id=i, tipo="senda" if senda else "vía", modelo=modelo[1],
                   eje=eje, ancho=.9 if senda else 2.)


def direccion(angulo):
    a = np.radians(angulo)
    return np.array([np.cos(a), 0., -np.sin(a)])


def puentes(texto, h, cat):
    """Deshace las transformaciones de detail.bridges. Junta vanos, descarta pilas."""
    from . import cruces as c
    tablas = {d[0]: d[1:] for d in (*c.VANO, c.LARGO, c.CORTO, c.SENDA)}
    tramos = []
    for modelo, xyz, giro, escala in piezas(texto):
        if modelo == c.PILA[0]:
            continue
        if modelo not in tablas:
            raise ValueError(f"Tablero no reconocido ({modelo})")
        largo, ancho = tablas[modelo]
        if cat[modelo].get("rel"):
            xyz[1] += map_coordinates(h, xyz[[2, 0], None]/2, order=1, mode="nearest")[0]
        ang, corr = c.EJE.get(modelo, (0., 0.))
        v = direccion(giro-ang)
        a = xyz - v*corr + [0., c.TABLERO.get(modelo, 0.), 0.]
        tramos.append([modelo, a, a+v*largo*escala, ancho])
    while tramos:
        modelo, a, b, ancho = tramos.pop(0)
        while True:
            for j, (n, p, q, _) in enumerate(tramos):
                if n != modelo:
                    continue
                if np.linalg.norm(q-a) < .05:
                    a = p
                elif np.linalg.norm(p-b) < .05:
                    b = q
                else:
                    continue
                tramos.pop(j)
                break
            else:
                break
        yield dict(tipo="pasarela" if modelo == c.SENDA[0] else "puente",
                   modelo=modelo, eje=np.array([a, b]), ancho=ancho)


def destinos(texto, informe):
    for m in re.finditer(r'/LocationUrban(?:Town|Village|Settlement)\.et" \{(.*?)\n\}', texto, re.S):
        nom = re.search(r'DisplayName "([^"]+)"', m[1])
        pos = re.search(r'coords '+XYZ, m[1])
        if not pos:
            raise ValueError("Población sin posición")
        yield "pueblo", nom[1] if nom else "Población", np.array(pos.groups(), float)
    for d in informe.get("instalaciones", []):
        grupo = "civil" if d["bando"] == "civil" else "militar"
        yield grupo, d["tipo"], np.array([d["x"], 0., d["z"]])


def suelo(mapa, lado):
    from .vivo import alza
    r = alza(mapa, lado//2)
    if r["lado"] != lado:
        raise ValueError("El tamaño del terreno no coincide con la ficha")
    h = np.frombuffer(base64.b64decode(r["h"]), "<u2").reshape(r["n"], r["n"])
    return r["min"]+h.astype(float)*((r["max"]-r["min"])/65535.)


def exterior(edificios, cat):
    for nombre, p, giro, escala in edificios:
        ficha = cat.get(nombre, {})
        if ficha.get("cat") != "edificio":
            continue
        bb = ficha.get("bb")
        if not bb:
            yield nombre, p, None
            continue
        x, _, z, X, _, Z = np.asarray(bb)*escala
        def borde(u, v):
            return np.linspace(u, v, int(np.ceil((v-u)/1.5))+1)
        puntos = []
        for d in (1., 3.):
            for a in borde(x-d, X+d):
                puntos.extend([(a, z-d), (a, Z+d)])
            for b in borde(z-d, Z+d):
                puntos.extend([(x-d, b), (X+d, b)])
        yield nombre, p, p + np.array(puntos) @ np.array([direccion(giro), direccion(giro-90)])


def muestreo(tramo):
    e = tramo["eje"]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(e[:, ::2], axis=0), axis=1))]
    total = s[-1]
    if not .001 < total < 200000:
        raise ValueError("Longitud de vía no válida")
    dist = np.linspace(0, total, 1+int(np.ceil(total/PASO)))
    eje = np.column_stack([np.interp(dist, s, q) for q in e.T])
    normal = np.gradient(eje, axis=0)[:, [2, 1, 0]] * [1, 0, -1]
    normal /= np.maximum(1e-8, np.linalg.norm(normal, axis=1, keepdims=True))
    ancho = min(2., tramo["ancho"])
    puntos = eje[:, None, :] + np.linspace(-ancho, ancho, 9)[None, :, None]*normal[:, None, :]
    return dist, puntos


class Muestras:
    def __init__(self, rutas, sitios, edificios, h, cat):
        self.h = h
        self.limite = ((len(h)-1)*2//24)*24
        self.bloques = []
        self.n = 0

        def suma(p, tol, terreno=False):
            a = self.n
            v = np.reshape(p, (-1, 3))
            if terreno:
                v[:, 1] = map_coordinates(h, v[:, [2, 0]].T/2, order=1, mode="nearest")
            self.bloques.append(np.column_stack([v, np.full(len(v), tol)]))
            self.n += len(v)
            return slice(a, self.n)

        self.rutas, self.lugares, self.casas = [], [], []
        for r in rutas:
            d, p = muestreo(r)
            self.rutas.append((r, d, p[:, 4].copy(), suma(p, 1.25)))
        for tipo, nombre, centro in sitios:
            radios = [0, 3, 6, 10, 15, 20] if tipo == "pueblo" else [0, 5, 10, 15, 20, 25, 30]
            nube = [centro+direccion(g)*d for d in radios for g in range(0, 360, 10)]
            self.lugares.append((tipo, nombre, centro, suma(nube, 1.5, True)))
        for nombre, punto, borde in exterior(edificios, cat):
            self.casas.append((nombre, punto, None if borde is None else suma(borde, 1.5, True)))
        self.puntos = np.concatenate(self.bloques) if self.n else np.empty((0, 4))
        self.bloques.clear()


def posicion(p):
    return {"x": round(float(p[0]), 2), "z": round(float(p[2]), 2)}


def intervalos(mask, d, minimo):
    cambios = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    for a, b in cambios.reshape(-1, 2):
        largo = min(d[-1], (b-a)*d[1])
        if largo >= minimo:
            yield int(a), int(b), float(largo)


def _contexto(ruta, eje, h):
    """Medidas del tramo observado. No deducen la causa ni cambian la clasificación."""
    p = eje[:, ::2]
    distancia = np.minimum(p, (len(h)-1)*2-p).min(axis=1)
    medidas = dict(borde_m=round(float(distancia.min()), 2))
    if ruta["tipo"] in ("puente", "pasarela"):
        medidas["tablero_m"] = round(float(ruta["ancho"])*2, 2)
    elif len(p) > 1:
        tangente = np.gradient(p, axis=0)
        normal = tangente[:, ::-1]*[-1., 1.]
        norma = np.linalg.norm(normal, axis=1)
        validas = (distancia >= 6.) & (norma > 1e-8)
        if validas.any():
            paso = normal[validas]*(6./norma[validas, None])
            lados = np.stack((p[validas]+paso, p[validas]-paso))
            alturas = map_coordinates(h, lados[:, :, ::-1].transpose(2, 0, 1)/2, order=1)
            centro = map_coordinates(h, p[validas, ::-1].T/2, order=1)
            medidas["desnivel_12m"] = round(float(np.median(np.abs(alturas[0]-alturas[1]))), 2)
            # Al avanzar hacia +Z, la normal apunta a -X (margen izquierdo).
            medidas["margenes_m"] = np.median(alturas-centro, axis=1).round(2).tolist()
    return medidas


def perfil(carpeta, nombre, muestras):
    pie = nombre == "Soldiers"
    red = Red(carpeta, muestras.puntos)
    principal = red.principal
    avisos, resumen, lugares, cruces, casas, sectores = [], [], [], [], [], []
    for i in np.argsort(-red.m2):
        if red.m2[i] < 10000:
            break
        indices = np.flatnonzero(red.etiqueta == i)
        p = red.centros[indices]
        c = p[np.argmin(np.linalg.norm(p-p.mean(axis=0), axis=1))]
        sectores.append(dict(zona=int(i), m2=round(red.m2[i]), **posicion(c)))
    for r, d, eje, sl in muestras.rutas:
        if not pie and r["tipo"] in ("senda", "pasarela"):
            continue
        zonas = red.zona[sl].reshape(-1, 9)
        bandas = (zonas >= 0).sum(axis=1)
        es_puente = r["tipo"] in ("puente", "pasarela")
        dato = dict(id=r["id"], tipo=r["tipo"], metros=round(d[-1], 2), muestras=len(d),
                    eje=int((zonas[:, 4] >= 0).sum()), cubiertas=int((bandas > 0).sum()),
                    principal=int(np.any(zonas == principal, axis=1).sum()))
        dato["sin_eje"] = [[a, b] for a, b, _ in intervalos(zonas[:, 4] < 0, d, 0.)]
        dato["sin_franja"] = [[a, b] for a, b, _ in intervalos(bandas == 0, d, 0.)]
        resumen.append(dato)
        borde = np.any((eje[:, ::2] < 0) | (eje[:, ::2] >= muestras.limite), axis=1)
        dato["margen"] = int(borde.sum())
        estados = [("hueco", (bandas == 0) & ~borde, 1. if es_puente else 4.),
                   ("estrechamiento", (bandas > 0) & (bandas <= 2) & ~borde, 6.)]
        for clase, mask, minimo in estados:
            for a, b, largo in intervalos(mask, d, minimo):
                celdas = {tuple(q) for q in (eje[a:b, ::2]//24).astype(int).tolist()}
                avisos.append(dict(tipo=clase, via=r["id"], metros=round(largo, 2),
                                   sin_tesela=sorted(celdas-red.teselas), muestras=[a, b],
                                   **_contexto(r, eje[a:b], muestras.h),
                                   inicio=posicion(eje[a]), fin=posicion(eje[b-1]),
                                   **posicion(eje[(a+b-1)//2])))
        # Cambios de componente aun cuando el centro de la vía parece cubierto.
        activos = np.where(zonas >= 0, np.abs(np.arange(9)-4), 20).argmin(axis=1)
        sec = zonas[np.arange(len(eje)), activos]
        for i in np.flatnonzero((sec[1:] != sec[:-1]) & (sec[1:] >= 0) & (sec[:-1] >= 0)):
            if np.any((zonas[i, :, None] == zonas[i+1]) & (zonas[i, :, None] >= 0)):
                continue
            avisos.append(dict(tipo="cambio de sector", via=r["id"], **posicion(eje[i])))
        if es_puente:
            pol = red.pol[sl].reshape(-1, 9)[np.arange(len(eje)), activos]
            n = min(len(d)//3, 5)
            a, b = pol[:n][pol[:n] >= 0], pol[-n:][pol[-n:] >= 0]
            hay, desvio = False, None
            if len(a) and len(b) and not list(intervalos(bandas == 0, d, 1.)):
                hay, desvio = red.paso(a[0], b[-1], eje.mean(axis=0), (eje[-1]-eje[0])/d[-1],
                                       d[-1], r["ancho"])
            centro = posicion(eje.mean(axis=0))
            cruces.append(dict(id=r["id"], paso=hay, desvio=desvio, **centro))
            if not hay or desvio is False:
                avisos.append(dict(tipo="cruce sin confirmar" if not hay else "sin desvío detectado",
                                   via=r["id"], **centro))
    for tipo, nom, p, sl in muestras.lugares:
        z = red.zona[sl]
        validos = np.flatnonzero(z >= 0)
        principal_cerca = np.flatnonzero(z == principal)
        q = principal_cerca if len(principal_cerca) else validos
        acceso = muestras.puntos[sl][q[0]] if len(q) else None
        sitio = dict(tipo=tipo, nombre=nom, **posicion(p), principal=bool(len(principal_cerca)),
                     zona=int(z[q[0]]) if len(q) else None,
                     acceso=posicion(acceso) if acceso is not None else None)
        lugares.append(sitio)
        if not sitio["principal"]:
            avisos.append(dict(tipo="otro sector" if len(q) else "sin acceso cercano",
                               nombre=nom, **posicion(p)))
    if pie:
        for nombre_casa, p, sl in muestras.casas:
            z = red.zona[sl] if sl is not None else np.array([])
            estado = ("sin caja" if sl is None else "principal" if principal in z
                      else "otro sector" if (z >= 0).any() else "sin acceso exterior")
            casas.append(dict(modelo=nombre_casa, estado=estado, **posicion(p)))
            if estado == "sin acceso exterior":
                avisos.append(dict(tipo=estado, nombre=nombre_casa, **posicion(p)))
    avisos.sort(key=lambda a: (-a.get("metros", 0), a["tipo"], a["x"], a["z"]))
    return dict(m2=round(red.m2.sum()), principal_m2=round(red.m2[principal]), sectores=sectores,
                rutas=resumen, destinos=lugares, cruces=cruces, edificios=casas, avisos=avisos)


def _encuadre(q, capas, capa, h):
    """Busca un grupo visible. Si no hay un encuadre defendible, omite esa parada."""
    from scipy.spatial import cKDTree

    cultivo = capa == "Cultivos"

    def centros(nombre):
        return np.asarray([p[::2] for modelo, p, _, _ in piezas(capas(nombre))
                           if nombre != "Cultivos" or "Crop" in modelo], float).reshape(-1, 2)

    def distancia(nube, puntos):
        if not len(nube):
            return np.full(puntos.shape[:-1], np.inf)
        return cKDTree(nube).query(puntos)[0]

    def cota(p):
        return map_coordinates(h, np.moveaxis(p[..., ::-1], -1, 0)/2, order=1, mode="nearest")

    vegetacion = centros(capa)
    if len(vegetacion) < 3:
        return
    arbol = cKDTree(vegetacion)
    # Muestreo acotado y determinista incluso en los bosques grandes.
    meta = vegetacion[np.linspace(0, len(vegetacion)-1, min(len(vegetacion), 1200), dtype=int)]
    densidad = arbol.query_ball_point(meta, 5 if cultivo else 14, return_length=True)
    grupos = np.flatnonzero(densidad >= 3)
    if not len(grupos):
        return
    if cultivo:
        # Los huertos suelen quedar detrás de un portón. Mirar desde el propio
        # borde permite ver los surcos sin meter la cámara entre las plantas.
        indices = np.repeat(grupos, 8)
        angulo = np.arange(len(indices)) * (np.pi/4)
        b = meta[indices]
        a = b + 7*np.stack((np.cos(angulo), np.sin(angulo)), axis=1)
    else:
        # El borde del bosque se lee desde el camino, no dentro de la masa.
        d, j = cKDTree(q[:, ::2]).query(meta[grupos])
        seleccion = (d >= 9) & (d <= 25)
        indices = grupos[seleccion]
        a, b = q[j[seleccion], ::2], meta[indices]
    if not len(a):
        return
    t = np.linspace(0., 1., 19)[None, :]
    rayo = a[:, None]+(b-a)[:, None]*t[..., None]
    suelo = cota(rayo)
    inicio, fin = suelo[:, 0], suelo[:, -1]
    altura = (inicio[:, None]+1.67)*(1-t) + (fin[:, None]+(.35 if cultivo else 2.))*t
    valida = ((a >= 2) & (a <= 2*(len(h)-2))).all(axis=1) & (inicio > .15)
    valida &= (suelo < altura-.1).all(axis=1) & (np.abs(fin-inicio) < (2 if cultivo else 5))
    for nombre, radio in (("Edificios", 8.), ("Contencion", 3.), ("Cercados", 2.4),
                          ("Rocas", 2.), ("Lindes", 1.6), ("Arbustos", 1.2),
                          ("Senales", 1.2), ("Tendido", 1.5), ("Infraestructura", 1.5)):
        if not valida.any():
            return
        valida[valida] = (distancia(centros(nombre), rayo[valida]) > radio).all(axis=1)
    if cultivo:
        valida &= (distancia(centros("Arboles"), rayo) > 2.).all(axis=1)
        valida &= arbol.query(a)[0] > .8
        valida &= distancia(centros("Labranza"), a) > 1.2
    else:
        valida &= (arbol.query(rayo[:, :9])[0] > 1.8).all(axis=1)
    if valida.any():
        merito = densidad[indices] / (1 + .25*np.abs(fin-inicio))
        i = np.argmax(np.where(valida, merito, -1.))
        return np.insert(a[i], 1, inicio[i]), np.insert(b[i], 1, fin[i])


def paradas(rutas, sitios, capas, h):
    """Puntos de observación reproducibles. Acimut desde +Z hacia +X."""
    lista = []

    def anota(motivo, a, b):
        v = b-a
        lista.append(dict(motivo=motivo, **posicion(a),
                          rumbo=round(float(np.degrees(np.arctan2(v[0], v[2])))) % 360))

    for tipo, titulo in [("vía", "Lectura de la carretera"), ("senda", "Escala del sendero"),
                         ("puente", "Encuentro entre rampa y tablero")]:
        ejes_tipo = [r["eje"] for r in rutas if r["tipo"] == tipo]
        if ejes_tipo:
            e = max(ejes_tipo, key=lambda a: np.linalg.norm(np.diff(a, axis=0), axis=1).sum())
            i = len(e)//3
            anota(titulo, e[i], e[min(i+3, len(e)-1)])
    red = [r["eje"] for r in rutas if r["tipo"] == "vía"]
    if red:
        q = np.concatenate(red)
        def cerca(titulo, p):
            dist = np.linalg.norm(q[:, ::2]-p[::2], axis=1)
            i = np.argmin(abs(dist-32.))
            if 5 < dist[i] < 120:
                anota(titulo, q[i], p)
        for t, titulo in [("pueblo", "Llegada al pueblo"), ("militar", "Acceso al recinto")]:
            p = next((p for tipo, _, p in sitios if tipo == t), None)
            if p is not None:
                cerca(titulo, p)
        for capa, titulo in [("Arboles", "Borde de vegetación"), ("Cultivos", "Transición de cultivos")]:
            par = _encuadre(q, capas, capa, h)
            if par is not None:
                anota(titulo, *par)
        alto = q[q[:, 1].argmax()]
        cerca("Perspectiva hacia la cota alta", alto)
    return lista



def relieve(h):
    """Sombreado diagnóstico, independiente de las texturas y el mapa táctico."""
    import cv2
    lado = min(len(h), 960)
    r = cv2.resize(h[::-1], (lado, lado), interpolation=cv2.INTER_AREA)
    y, x = np.gradient(r, 2*len(h)/lado)
    luz = np.clip((x+y)*.75, -.34, .44)
    tono = .26*np.sin(r*.04)+.24*np.clip(r/200, 0, 1)
    rgb = np.array([43, 62, 59]) + (luz+tono*.3)[:, :, None]*85
    rgb[np.abs(r/20-np.rint(r/20)) < .018] += 6
    ok, b = cv2.imencode(".jpg", np.clip(rgb[:, :, ::-1], 0, 255).astype("uint8"),
                         [cv2.IMWRITE_JPEG_QUALITY, 87])
    if not ok:
        raise ValueError("No se pudo representar el relieve")
    return "data:image/jpeg;base64,"+base64.b64encode(b).decode("ascii")


from . import i18n


def audita(mapa):
    mapa = Path(mapa).resolve()
    ficha = i18n.find(mapa, "informe.json")
    info = entrega.lee_informe(ficha)
    if not entrega.confirma(mapa, info, info.get("ejecucion")):
        raise ValueError("El proyecto no coincide con su publicación o carece de manifiesto.")
    def capa(n):
        p = mapa / f"Worlds/{mapa.name}/{mapa.name}_Layers/{n}.layer"
        return p.read_text("utf8") if p.is_file() else ""

    estado = malla.estado(mapa)
    rutas = list(ejes(capa("Vias")))
    from .core import catalog
    cat = catalog()["por_nombre"]
    h = suelo(mapa, info["lado_m"])
    for r in puentes(capa("Puentes"), h, cat):
        r["id"] = len(rutas)+1
        rutas.append(r)
    sitios = list(destinos(capa("Mapa"), info))
    trazas = [dict(id=r["id"], tipo=r["tipo"], modelo=r["modelo"],
                   puntos=r["eje"][:, ::2].round(2).tolist()) for r in rutas]
    salida = dict(version=1, mapa=mapa.name, lado=info["lado_m"], semilla=info["semilla"],
                  variante=info["variante"], malla=estado, perfiles={}, trazas=trazas,
                  paradas=paradas(rutas, sitios, capa, h), relieve=relieve(h))
    if estado != "verificada":
        return salida
    nav = mapa / malla.NAV
    meta = entrega.huella(nav / malla.FICHA)
    salida["motor"] = json.loads((nav / malla.FICHA).read_text("utf8"))["motor"]
    muestras = Muestras(rutas, sitios, piezas(capa("Edificios")), h, cat)
    for n in PERFILES:
        salida["perfiles"][n] = perfil(nav / ".NavData" / f"{mapa.name}_{n}", n, muestras)
    if (malla.estado(mapa) != estado or meta != entrega.huella(nav / malla.FICHA)
            or info != entrega.lee_informe(ficha)):
        raise ValueError("El proyecto cambió durante el análisis. Repite la prueba.")
    return salida


def carpeta_salida(base, nombre):
    import tempfile
    base = Path(base).resolve()
    for padre in [base, *base.parents]:
        if (padre/"addon.gproj").exists() or i18n.find(padre, "informe.json").is_file():
            raise ValueError("Elige una carpeta de diagnóstico fuera de los mapas.")
    base.mkdir(exist_ok=True, parents=True)
    return Path(tempfile.mkdtemp(prefix=nombre+"-", dir=base))


def pagina(datos, en_linea=False, idioma="es"):
    raiz = Path(__file__).parent / "data" / "interfaz"
    html = (raiz / "transito.html").read_text("utf8")
    js = ('<script src="/transito.js"></script>' if en_linea else
          '<script>'+(raiz / "transito.js").read_text("utf8")+'</script>')
    html = html.replace("%LANG%", idioma if not en_linea and idioma in i18n.LANGUAGES else "")
    js = ('<script src="/i18n.js"></script>' if en_linea else '<script>'+i18n.script()+'</script>') + js
    carga = json.dumps(datos, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return html.replace("%CODIGO%", js).replace("%DATOS%", carga.replace("<", "\\u003c"))


def guarda(datos, carpeta, idioma="es"):
    entrega.guarda_json(carpeta / i18n.filename("transitabilidad.json", idioma), datos)
    (carpeta / i18n.filename("transitabilidad.html", idioma)).write_text(pagina(datos, idioma=idioma), "utf8")


def ejecuta(o):
    datos = audita(o.mapa)
    base = carpeta_salida(o.salida, datos["mapa"])
    lang = getattr(o, "idioma", "es")
    guarda(datos, base, lang)
    print(base / i18n.filename("transitabilidad.html", lang))
    if not datos["perfiles"]:
        print(f"Not assessed. Navmesh {i18n.tr(datos['malla'], 'en')}. Inspection route retained." if getattr(o, "lang", "es") == "en" else f"No evaluada. Malla {datos['malla']}. Se conserva el recorrido de inspección.")
        return 2
    for n, p in datos["perfiles"].items():
        print(f"{n} · routes and crossings {len(p['rutas'])} · review points {len(p['avisos'])}" if getattr(o, "lang", "es") == "en" else f"{n} · vías y cruces {len(p['rutas'])} · puntos de revisión {len(p['avisos'])}")
    return 0
