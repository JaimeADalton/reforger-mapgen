"""La auditoría encuentra los defectos que se le siembran y la reparación los elimina.

Uso:  python tests/test_auditoria.py [semilla]
Genera un mapa pequeño, lo ensucia con errores conocidos —los mismos que se fueron señalando durante el desarrollo: vallas
cruzadas o dobles, rocas y muebles en el aire, embarcaderos altos, en seco o separados del muelle, muebles dentro de un muro— y mide
cuántos detecta, mirando que la pieza señalada sea la sembrada y no otra. Falla si se le escapa más de uno de cada diez o si, tras reparar, queda alguno."""
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapgen import aceras, entornos, generate, lots, militar, relieve, umbral
from mapgen.audit import audit
from mapgen.core import CELL, Config, bil, catalog
from mapgen.repara import _indice, repara
from mapgen.solid import NOMBRE, box, foot, kind, rot


def movida(q, dx, dz, giro=0., marca="x"):
    o = rot(q[3]) @ np.array([dx, dz]); return (q[0], q[1] + o[0], q[2] + o[1], q[3] + giro, *q[4:8], marca)


def en_planta(W, p):
    """¿Está dentro del rectángulo de una casa? Será un porche o un entrante: al apartarlo de su pared puede quedar contra otra, y entonces no hay defecto que ver."""
    return any(abs((p[0] - f[0]) * f[2] + (p[1] - f[1]) * f[3]) < f[4] and abs((p[1] - f[1]) * f[2] - (p[0] - f[0]) * f[3]) < f[5] for f in (b["f"] for b in W.buildings))


def siembras(W, r):
    I = W.items; C = [q for q in I["Cercados"] if box(q[0])[3] - box(q[0])[0] > 2]; una = lambda Q: Q[r.integers(len(Q))]
    M = [q for q in I.get("Muelle", []) if q[0].startswith("PierWooden") and q[8] == "arrimado"]; R = [q for q in I.get("Rocas", []) if q[8] != "sobre" and box(q[0])[3] - box(q[0])[0] > .8]

    casas = np.array([foot(b["pf"], b["x"], b["z"], b["yaw"]) for b in W.buildings])
    def claro(p, m=3.5):                                       # lejos de toda fachada: una maceta dentro de una casa no se ve y un portón pegado a ella no está suelto
        d = np.asarray(p, float) - casas[:, :2]; u = casas[:, 2:4]; return bool((np.maximum(np.abs((d * u).sum(1)) - casas[:, 4], np.abs(d[:, 1] * u[:, 0] - d[:, 0] * u[:, 1]) - casas[:, 5]) > m).all())
    def en_claro(f, veces=60):
        for _ in range(veces):
            q = f()
            if claro(q[1:3]): return q
        raise AssertionError("no hay dónde sembrar en claro")
    Cl = [q for q in C if box(q[0])[3] - box(q[0])[0] > 3.8]
    def cruzada():                                             # un aspa por el medio del paño; en el cabo sería una esquina, que es correcta
        q = una(Cl); b = box(q[0]); m = (b[0] + b[3]) / 2; c = np.array(q[1:3]) + rot(q[3]) @ np.array([m + .3, 0.]); p = c - rot(q[3] + 40) @ np.array([m, 0.]); I["Cercados"].append((q[0], *p, q[3] + 40, *q[4:8], "x"))
    def doble(): I["Cercados"].append(movida(una(C), .4, .6, 3))
    def montada(): q = una(C); I["Cercados"].append((*movida(q, .5 * box(q[0])[3], 0)[:8], q[8]))
    def arbol(): b = una(W.buildings); I["Árboles"].append(("t_betula_pendula_2s", *(b["f"][:2] + r.uniform(-2, 2, 2)), 0., 1., 0., 0., 0., ""))
    def calzada(): L = una(W.roads); I["Cercados"].append(("WoodenFence_01_4m", *L.p[len(L.p) // 2], r.uniform(0, 360), 1., 0., 0., 0., "z"))
    def banco(): q = una(C); I["Detalle"].append(("BenchWooden_03", *movida(q, 1., .1)[1:3], q[3], 1., 0., 0., 0., ""))
    def roca(): q = una(R); I["Rocas"].append((q[0], q[1], q[2], q[3], q[4], q[5] + 1.6, 0., 0., "x"))
    def alto(): i = una([i for i, q in enumerate(I["Muelle"]) if q[8] == "arrimado" and q in M]); q = I["Muelle"][i]; I["Muelle"][i] = (*q[:5], q[5] + 1.4, *q[6:])
    def seco(): b = una([b for b in W.buildings if bil(W.river_d, np.array([[b["x"] + 60., b["z"]]]))[0] > 30]); p = np.array(b["f"][:2]) + [60., 0]; I["Muelle"].append(("PierWooden_01_10m", *p, 0., 1., -.6, 0., 0., "arrimado"))
    def aire(): q = una([q for q in I["Detalle"] if q[8] != "sobre" and box(q[0])[4] > .3]); I["Detalle"].append((q[0], q[1], q[2], q[3], q[4], q[5] + 6., 0., 0., ""))
    D = [i for i, q in enumerate(I.get("Rocas", [])) if q[8] == "ladera" and "Cliff" in q[0]]; Pa = [i for i, q in enumerate(I["Detalle"]) if q[8] == "pared" and not en_planta(W, q[1:3])]; E = [i for i, q in enumerate(I.get("Aceras", [])) if "_End_" in q[0]]; cad = {}
    for i, q in enumerate(I["Cercados"]):
        if q[8].startswith("c") and not re.search("Gate|Door|Pole|pole", q[0]): cad.setdefault(q[8], []).append(i)
    cad = [v for v in cad.values() if len(v) > 3]
    vistos = set()
    def otra(l, Q):                                            # cada defecto, en una pieza distinta
        Q = [i for i in Q if (l, i) not in vistos]; i = una(Q); vistos.add((l, i)); return i
    al_reves = {i for i, _ in aceras.vueltos(W)}; E = [i for i in E if i not in al_reves]
    def cambia(l, i, **k): q = list(I[l][i]); [q.__setitem__({"n": 0, "x": 1, "z": 2, "yaw": 3, "sc": 4, "dy": 5, "pi": 6}[a], v) for a, v in k.items()]; I[l][i] = tuple(q)
    def zanja(): i = otra("Rocas", D); cambia("Rocas", i, dy=I["Rocas"][i][5] + 5.)          # laja levantada: deja ver el hueco que tiene detrás
    def despega(): i = otra("Detalle", Pa); q = I["Detalle"][i]; o = rot(q[3])[:, 1] * 3.; cambia("Detalle", i, x=q[1] + o[0], z=q[2] + o[1])
    def reves(): i = otra("Aceras", E); q = I["Aceras"][i]; R_ = rot(q[3]); c = np.array(q[1:3]) + R_[:, 0] * 2; n = c + R_[:, 0] * 2; cambia("Aceras", i, x=n[0], z=n[1], yaw=q[3] + 180)
    def mezcla(): i = otra("Cercados", [v[1] for v in cad]); cambia("Cercados", i, n="TinWall_01_3m_rusty" if "TinWall" not in I["Cercados"][i][0] else "WoodenFence_01_4m")
    Po = [i for i, q in enumerate(I["Cercados"]) if "Gate" in q[0] and q[8][:1] == "c"]
    Pf = [i for i in Po if any(I["Cercados"][j][0] in v for j in {j for w in cad for j in w if I["Cercados"][w[0]][8] == I["Cercados"][i][8]} for k, v in lots.STYLE.items() if k in lots.PUERTAS and "chapa" not in k)]
    def hechura(): i = otra("Cercados", Pf); cambia("Cercados", i, n="DoorSet_TinWall_01_Gate_Small_rusty")          # un portón de chapa oxidada en un muro que no es de chapa
    def solo(): q = en_claro(lambda: next((g for _ in range(60) for g in [movida(una([I["Cercados"][i] for i in Po]), r.uniform(-9, 9), r.uniform(6, 14) * r.choice([-1, 1]))] if min(np.hypot(c[1] - g[1], c[2] - g[2]) for c in I["Cercados"]) > 9.), None) or una(C)); I["Cercados"].append((*q[:8], f"c{90000 + len(I['Cercados'])}"))          # un portón plantado sin muro
    Pu = [(np.asarray(p, float), np.asarray(d, float)) for u in W.site.units for p, w, d in u.get("pasos") or () if w < 6]
    def tapada(): p, d = Pu.pop(int(r.integers(len(Pu)))); I["Detalle"].append(("WoodPile_02_A", *p, float(np.degrees(np.arctan2(-d[1], d[0]))), 1., 0., 0., 0., ""))          # una leñera cruzada en la entrada
    Va = [(p, d, y, e) for b in W.buildings for c, p, d, w, y, e in umbral.salidas(b) if y < .4 and b["type"] in ("vivienda", "comercio", "servicios")]
    def puerta(): p, d, y, e = Va.pop(int(r.integers(len(Va)))); q = p + d * (.9 + e); I["Detalle"].append(("WoodPile_02_A", float(q[0]), float(q[1]), float(np.degrees(np.arctan2(d[0], d[1]))), 1., 0., 0., 0., ""))          # la leña, contra la puerta de casa
    S = {"mueble en el aire": aire, "valla cruzada": cruzada, "valla doble": doble, "pieza montada en su cadena": montada, "árbol en una casa": arbol, "valla en la calzada": calzada, "banco dentro de un muro": banco}
    Ap = [i for i, q in enumerate(I["Detalle"]) if q[8] == "sobre" and q[0].startswith(("Crate_", "Bucket_", "ToolBox_", "Flowerpot")) and q[5] > .3]
    def sin_mesa(): q = I["Detalle"][otra("Detalle", Ap)]; f = lambda: (q[0], *(una(una(W.roads).p) + r.uniform(7, 12, 2) * r.choice([-1, 1], 2)), *q[3:9]); I["Detalle"].append(en_claro(f))          # una caja a la altura de una mesa que no está
    if len(Ap) >= 12: S["apilado sin apoyo"] = sin_mesa
    if len(Pu) >= 12: S["entrada tapada"] = tapada
    if len(Va) >= 12: S["puerta tapada"] = puerta
    if R: S["roca en el aire"] = roca
    if len(Po) >= 12: S["portón suelto"] = solo
    if len(Pf) >= 12: S["portón de otra hechura"] = hechura
    if D: S["hueco tras la roca"] = zanja
    if Pa: S["objeto lejos de la pared"] = despega
    if cad: S["muro de dos materiales"] = mezcla
    Lo = [i for i, q in enumerate(I.get("Aceras", [])) if "Narrow_4m" in q[0]]; Mu = [i for i, q in enumerate(I.get("Contención", [])) if "Wall" in q[0] and q[8] != "sobre"]
    def vuela(): i = otra("Aceras", Lo); cambia("Aceras", i, dy=I["Aceras"][i][5] + .6)          # losa levantada: se ve el hueco por debajo
    def hunde_(): i = otra("Contención", Mu); q = I["Contención"][i]; cambia("Contención", i, dy=q[5] - float(relieve.asoma(W, [q])[0]) + .2)          # muro del que solo asoma un palmo
    if len(Lo) >= 12: S["losa de acera levantada"] = vuela
    if len(Mu) >= 12: S["muro hundido"] = hunde_
    if len(E) >= 12: S["remate de acera del revés"] = reves
    if M: S["embarcadero alto"] = alto; S["embarcadero en seco"] = seco
    return S


def huellas():
    """Lo que ocupa cada construcción del catálogo es lo que mide su malla. Una mezquita (A_Mosque…) y un bloque de pisos (5_Floor…) pasaron meses por matas de un palmo, y con eso ni los muros las respetaban ni la auditoría lo veía."""
    mal = []; n = 0
    for k, e in catalog()["por_nombre"].items():
        if e.get("cat") not in ("edificio", "muro", "ruina") or "bb" not in e: continue
        b = box(k); a = (b[3] - b[0]) * (b[5] - b[2]); f = foot(k, 0., 0., 0.); n += 1
        if a > .6 and 4 * f[4] * f[5] < .5 * a: mal.append((k, NOMBRE.get(kind(k)), round(a, 1), round(4 * f[4] * f[5], 2)))
    print(f"huella de {n} construcciones: {len(mal)} mal medidas"); return [("huella menor que la malla", *q) for q in mal]


def suelos(W):
    """Defectos de lo pintado: un pavimento sin coordenadas, nieve donde no nieva, fondo del mar tierra adentro y un suelo cortado en el borde de un bloque."""
    mal = []; V = W.surf; forma = next(iter(V.values())); uno = 255 if forma.dtype == np.uint8 else 1.; r = np.nonzero((W.H > 4.) & (W.nieve < .05)) if getattr(W, "nieve", None) is not None else np.nonzero(W.H > 4.); j = len(r[0]) // 2; z, x = np.clip(r[0][j], 12, W.n - 12), np.clip(r[1][j], 12, W.n - 12); w = np.s_[z - 6:z + 6, x - 6:x + 6]; H = W.H[w].copy(); W.H[w] = np.maximum(H, 4.)
    def capa(nombre):
        copia = {k: v[w].copy() for k, v in V.items()}; nueva = nombre not in V; V.setdefault(nombre, np.zeros_like(forma)); [v[w].fill(0) for v in V.values()]; V[nombre][w] = uno; hay = audit(W)["detalle"]
        if nueva: del V[nombre]
        for k, v in copia.items(): V[k][w] = v
        return hay
    casos = {"fondo del mar en seco": lambda: capa("SeaBed_01")}
    if getattr(W, "nieve", None) is not None: casos["nieve fuera de su sitio"] = lambda: capa("Dirt_Nieve")
    def pavimento(): W.paved.append((np.array([[np.nan, 5.], [9., 5.], [9., 9.]]), "Asphalt_01")); hay = audit(W)["detalle"]; W.paved.pop(); return hay
    casos["pavimento imposible"] = pavimento
    def corte():          # un bloque se queda sin el suelo que comparte con el de al lado, y el vecino no se entera
        k, z, x = max(((k, z, x) for k, K in W.surf_keep.items() for z, x in np.argwhere(K[1:] & K[:-1])[::7]), key=lambda q: int(V[q[0]][(q[1] + 1) * 32, q[2] * 32:q[2] * 32 + 33].astype(int).sum())); W.surf_keep[k][z, x] = False; hay = audit(W)["detalle"]; W.surf_keep[k][z, x] = True; return hay
    casos["suelo cortado en línea recta"] = corte
    for k, f in casos.items(): hay = k in f(); print(f"{k:28} detectado {hay}"); hay or mal.append((k, "se escapa"))
    W.H[w] = H; return mal


def cabo(W, tope=4):
    """Una acera que pierde sus últimas losas antes de la esquina: tiene que verse, y el hueco se pavimenta sin volver a trazar el mapa."""
    hechas = 0
    for T in W.aceras:
        K = [k for k in range(len(T.i)) if (T.id, k) in W.losas]
        if len(K) < 7 or hechas == tope: continue
        Q, L0, P0 = list(W.items["Aceras"]), set(W.losas), list(W.paved); fuera = set()
        for k in K[-3:]: c = T.q[min(T.i[k] + T.p // 2, len(T.q) - 1)]; W.losas.discard((T.id, k)); fuera |= {i for i, q in enumerate(Q) if q[8].startswith(f"a{T.id}:") and np.hypot(q[1] - c[0], q[2] - c[1]) < 3.}
        W.items["Aceras"] = [q for i, q in enumerate(Q) if i not in fuera]; antes = aceras.cortas(W)
        if antes: hechas += 1; assert audit(W)["detalle"].get("acera que no llega al cruce") == len(antes); assert aceras.continua(W) == len(antes) and not aceras.cortas(W), "el cabo sigue corto"; x, z = np.mean(W.paved[-1][0], 0); j = int(z / CELL), int(x / CELL); assert sum(int(v[j]) for v in W.surf.values()) in range(250, 261), "el suelo pintado ya no suma"
        W.items["Aceras"], W.losas, W.paved = Q, L0, P0
    print(f"cabos de acera cortados: {hechas}, todos vistos y pavimentados"); return [] if hechas else [("acera que no llega al cruce", "no se pudo probar")]


def vencida(W, tope=3):
    """Una hilada de sacos en una cuesta que no aguanta: tiene que verse, y se arregla haciéndole la cama, no quitándola."""
    T = militar._piezas_de_muro(); hechas = 0; mal = []; K = "muro militar vencido"
    for i, q in enumerate(list(W.items.get("Militar", []))):
        if hechas == tope: break
        if not q[0].startswith("Sandbag") or q[0] not in T or ":cota:" in q[8] or q[8].split(":")[-1] in ("cubre", "alambre", "erizo", "respaldo") or max(abs(q[6]), abs(q[7])) > 4.: continue
        copia, H, casas = {k: list(v) for k, v in W.items.items()}, W.H, list(W.buildings); f = foot(*q[:5]); c, u = np.asarray(f[:2], float), np.asarray(f[2:4], float); z, x = np.mgrid[:W.n, :W.n]; X, Z = x * CELL - c[0], z * CELL - c[1]; hechas += 1
        W.H = H + (np.tan(np.radians((15., 22., 26.)[hechas - 1])) * np.clip(X * u[0] + Z * u[1], -4, 4) * np.clip(2. - np.hypot(X, Z) / 4., 0, 1)).astype(H.dtype); g = bil(W.H, np.array([c - u * f[4], c + u * f[4]])); W.items["Militar"][i] = (*q[:7], -float(np.degrees(np.arctan2(g[1] - g[0], 2 * f[4]))), q[8])
        a = audit(W)["detalle"].get(K, 0); n = len(W.items["Militar"]); d = repara(W)["detalle"]; bien = [k for k in ("muro militar en el aire", "muro militar enterrado", K, "muro militar incompleto", "muro militar con rendija") if k in d]
        if not a or bien or len(W.items["Militar"]) < n: mal.append((K, a, d, n - len(W.items["Militar"])))
        W.items.clear(); W.items.update(copia); W.H, W.buildings = H, casas; W.items["Militar"][i] = q
    print(f"sacos en una cuesta de 15 a 26 grados: {hechas}"); return mal if hechas else [(K, "no se pudo probar")]


def main(semilla=1, n=12):
    cfg = Config(seed=semilla, size=2048, entorno="templado", variante="valle fluvial"); W = generate(cfg, lambda *a: None); entornos.aplica(W.cfg)
    A = repara(W); assert A["fallos"] == 0, ("el mapa de partida no está limpio", A["detalle"])
    assert isinstance(A["parejas"], int), ("el recuento de parejas se ha pisado", A["parejas"])
    I = W.items; r = np.random.default_rng(semilla); mal = huellas() + suelos(W)
    for nombre, f in siembras(W, r).items():
        copia = {k: list(v) for k, v in I.items()}; casas = list(W.buildings); m = n if not nombre.startswith("embarcadero") else 1
        for _ in range(m): f()
        puestas = {(l, i) for l, Q in I.items() for i, q in enumerate(Q) if i >= len(copia.get(l, ())) or q is not copia[l][i]}; X = _indice(W); a = audit(W); vistas = {X[x] for f_ in a["faltas"] for x in f_[1:] if x is not None}; halladas = len(puestas & vistas)          # las sembradas, una a una: un fallo de otra pieza no cuenta
        fin = repara(W); print(f"{nombre:28} sembrados {len(puestas):3}  hallados {halladas:3}  fallos {a['fallos']:3}  tras reparar {fin['fallos']}", {k: v for k, v in a["detalle"].items()})
        if halladas < .9 * len(puestas) or len(puestas) < min(m, 1): mal.append((nombre, "se escapan", halladas, len(puestas)))
        if fin["fallos"]: mal.append((nombre, "no repara", fin["detalle"]))
        I.clear(); I.update(copia); W.buildings = casas
    mal += cabo(W) + vencida(W)
    for nombre, f in (("río que no desemboca", lambda L: L.p[:-12]), ("escalón de agua en la confluencia", None)):          # los ríos se corrigen al trazarlos: aquí basta con que el fallo no pase inadvertido
        U = [L for L in W.rivers if hasattr(L, "une")]
        if not U: continue
        L = U[0]; p, y = L.p, L.y
        if f: L.p, L.y = L.p[:-12], L.y[:-12]; w = L.w; L.w = w[:-12]
        else: L.y = L.y + .6
        d = audit(W)["detalle"]; L.p, L.y = p, y
        if f: L.w = w
        print(f"{nombre:28} detectado {nombre in d}"); nombre in d or mal.append((nombre, "se escapa", d))
    assert not mal, mal
    print("auditoría y reparación: correctas")


if __name__ == "__main__": main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
