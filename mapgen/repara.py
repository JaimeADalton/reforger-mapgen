"""Última garantía: si la auditoría encuentra un fallo, el propio programa lo corrige y vuelve a auditar.

Ninguna semilla depende de que alguien mire el resultado. En un choque cede la pieza de menos peso (antes una mata que un
muro, antes un muro que una casa); una cerca desnivelada se vuelve a apoyar en el suelo; una vía secundaria montada sobre
otra se retira si nadie se queda sin salida."""
import re

import numpy as np

from .audit import audit
from . import aceras, castillo, electrica, ferro, ladera, militar, network, relieve, ribera
from .core import bil
from .lots import asienta, cose, reasienta, recimenta, restos
from .solid import CERCA, EDIFICIO, LOSA, OBJETO, POSTE, ROCA, SUELO, TRONCO, foot

PESO = {EDIFICIO: 9, LOSA: 7, CERCA: 6, POSTE: 5, OBJETO: 4, ROCA: 3, TRONCO: 2, SUELO: 1}
ESTRUCTURA = {"vía suelta", "calzada plegada", "asfalto suelto", "camino suelto entre pistas", "pista suelta entre senderos", "quiebro en la calzada", "calzada ladeada", "orilla doblada", "zanja o dique", "rampa impracticable", "río que no desemboca", "escalón de agua en la confluencia", "río pegado a otro sin unirse", "calzada montada", "edificio cruza su linde", "terreno cortado a escuadra", "vía dentro de la cantera", "pavimento imposible", "nieve fuera de su sitio", "fondo del mar en seco"}          # no se arreglan quitando una pieza

ASIENTO = {"escalón en cercado", "muro en el aire", "muro que no sostiene nada", "roca en el aire", "hueco tras la roca", "pieza en el aire", "andén en vilo"}          # primero se vuelve a asentar; si no basta, se quita


def _indice(W):
    """De cada fila de la auditoría a la pieza de la que salió, en el mismo orden que audit.table."""
    I = [("casa", i) for i in range(len(W.buildings))] + [("puente", i) for i in range(len(W.bridges))]
    for l, Q in W.items.items():
        if l != "Marcas": I += [(l, i) for i in range(len(Q))]
    return I


def _ficha(W, q, k):
    """Qué se retiró, dónde y por qué: sin esto, un total no dice si se perdió una mata o la cancela de una casa."""
    l, i = q; b = W.buildings[i] if l == "casa" else None; t = W.items[l][i] if b is None and l != "puente" else None
    return [k, l, *((b["pf"], *(round(float(v), 1) for v in b["f"][:2])) if b is not None else (t[0], round(float(t[1]), 1), round(float(t[2]), 1)) if t is not None else ("", 0, 0))]


def _quitar(W, fuera):
    """Retira las piezas y lo que hubiera encima de ellas."""
    H = []
    for l, i in fuera:
        if l == "casa": H.append(W.buildings[i]["f"])
        elif l != "puente": q = W.items[l][i]; H.append(foot(q[0], q[1], q[2], q[3], q[4]))
        if l == "Aceras" and (m := re.match(r"a(\d+):", str(q[8]))) and getattr(W, "losas", None):          # la losa que ya no está no pide muro
            T = next((T for T in getattr(W, "aceras", ()) if T.id == int(m[1])), None)
            if T is not None: W.losas.discard((T.id, int(np.argmin(np.linalg.norm(T.q[np.minimum(np.asarray(T.i) + T.p // 2, len(T.q) - 1)] - H[-1][:2], axis=1)))))
    for l in list(W.items):
        if l == "Marcas": continue
        no = {i for k, i in fuera if k == l}; Q = W.items[l]
        if H:
            for i, q in enumerate(Q):
                if q[8] != "sobre": continue
                for f in H:
                    dx, dz = q[1] - f[0], q[2] - f[1]
                    if abs(dx * f[2] + dz * f[3]) < f[4] + .05 and abs(-dx * f[3] + dz * f[2]) < f[5] + .05: no.add(i); break
        if no: W.items[l] = [q for i, q in enumerate(Q) if i not in no]
    c = {i for k, i in fuera if k == "casa"}
    if c: W.buildings = [b for i, b in enumerate(W.buildings) if i not in c]


def _reubica(W, originales, fuera, porque):
    """Traduce las filas de la auditoría después de asentar y filtrar las capas.

    Al desaparecer una roca o un muro cambian los índices de sus vecinos. El
    asiento puede ajustar la cota y los ángulos. Si la identidad en planta es
    ambigua se vuelve a auditar la pieza en la siguiente vuelta.
    """
    faltan = {}
    motivos = {}
    for capa, i in fuera:
        j = i
        if capa not in ("casa", "puente") and len(W.items[capa]) != len(originales[capa]):
            if capa not in faltan:
                from collections import Counter

                def clave(q):
                    return q[0], q[1], q[2], q[8]

                antes = [clave(q) for q in originales[capa]]
                ahora = [clave(q) for q in W.items[capa]]
                a, b = Counter(antes), Counter(ahora)
                posiciones = {k: v for v, k in enumerate(ahora) if a[k] == b[k] == 1}
                faltan[capa] = {u: posiciones[k] for u, k in enumerate(antes) if k in posiciones}
            j = faltan[capa].get(i)
            if j is None:
                continue
        motivos[capa, j] = porque.get((capa, i), "")
    return set(motivos), motivos


def repara(W, say=lambda *a: None, vueltas=8):
    """Audita y corrige hasta que no quede ningún fallo. Devuelve la última auditoría; lo retirado queda en W.log."""
    from . import paquetes
    W.log["reparado"] = []; paquetes.aligera(W); W.log["zócalos_al_final"] = aceras.sin_moverse(W, lambda: relieve._al_zocalo(W.site)) if getattr(W, "site", None) is not None else 0; W.log["losas_destapadas"] = aceras.destapa(W); militar.endereza(W); aceras.sin_moverse(W, lambda: (network.nivela_quiebros(W), network.nivela_ladeos(W), relieve.remata_taludes(W), relieve.sujeta(W))); aceras.sin_moverse(W, lambda: ribera.rellena_fosos(W)); W.log["losas_apoyadas"] = aceras.apoya(W)
    if not hasattr(W, "aceras_ok"): W.aceras_ok = list(W.items.get("Aceras", []))
    cache = {"guardar_urbanismo": not getattr(W, "_mobiliario_terminado", False)}
    for v in range(vueltas):
        A = audit(W, cache=cache); F = A.pop("faltas")
        if not A["fallos"]: break
        I = _indice(W); fuera = set(); porque = {}; base = "muro con rendija" in A["detalle"] and v < 3
        for k, i, j in F:
            if k in ASIENTO or k == "muro con rendija" and v < 3: base = True
            elif k in ESTRUCTURA or i is None: continue
            else:
                C = [x for x in (i, j) if x is not None and I[x][0] != "puente"]
                if not C or any(I[x] in fuera for x in C): continue          # con quitar una de las dos basta
                cede = I[min(C, key=lambda x: (PESO.get(A["clase"][x], 4) + 4 * (I[x][0] == "Militar" and A["clase"][x] in (CERCA, OBJETO)), A["área"][x]))]; fuera.add(cede); porque[cede] = k          # el parapeto de una base no se abre por una cerca de labor
        Q = W.items.get("Aceras", []); suya = len(Q) == len(W.aceras_ok); vuelve = [q for q in fuera if q[0] == "Aceras" and suya and Q[q[1]][:5] != W.aceras_ok[q[1]][:5] or q[0] == "Aceras" and suya and abs(Q[q[1]][5] - W.aceras_ok[q[1]][5]) > .3]
        if suya and any(k == "acera en vilo" and i is not None and I[i][0] == "Aceras" for k, i, j in F): vuelve += [I[i] for k, i, j in F if k == "acera en vilo" and i is not None and I[i][0] == "Aceras" and abs(Q[I[i][1]][5] - W.aceras_ok[I[i][1]][5]) > .3]
        for l, i in vuelve: Q[i] = W.aceras_ok[i]; fuera.discard((l, i))          # la losa movida vuelve a su sitio de proyecto
        if any(q[0] == "Aceras" and porque.get(q) == "acera en vilo" for q in fuera) and aceras.apoya(W): V_ = {i for i, _ in aceras.en_vilo(W)}; fuera = {q for q in fuera if not (q[0] == "Aceras" and porque.get(q) == "acera en vilo" and q[1] not in V_)}; base = True          # se le devuelve el suelo antes que quitarla
        if vuelve: fuera = {q for q in fuera if q[0] != "Aceras"}; base = True          # su vecina se juzga cuando la movida ya está en su sitio
        if base and v < vueltas - 1:
            if v:
                s_ = {I[i]: k for k, i, j in F if k in ASIENTO and i is not None}
                porque.update(s_)
                fuera.update(s_)
            originales = {l: list(W.items[l]) for l in {q[0] for q in fuera} - {"casa", "puente"}}
            reasienta(W, .16 if v else .22); recimenta(W); ladera.repasa(W); ferro.calza(W); militar.posa(W); castillo.posa(W); asienta(W)
            fuera, porque = _reubica(W, originales, fuera, porque)
        fuera = sorted(fuera); n = len(fuera); W.log["reparado"].append({"fallos": dict(A["detalle"]), "retiradas": n, "piezas": [_ficha(W, q, porque.get(q, "")) for q in fuera[:60]]}); say(f"reparación {v + 1}: {A['detalle']}, {n} piezas retiradas")
        if "acera que no llega al cruce" in A["detalle"] and aceras.continua(W): base = True
        if "hilo sin apoyo" in A["detalle"] and electrica.recoge(W): base = True
        if "muro militar con rendija" in A["detalle"] and militar.cose(W): base = True
        if (s_ := [e for k in ("muro militar en el aire", "muro militar enterrado", "muro militar vencido", "muro militar volcado") for e in (A.get("ejemplos") or {}).get(k, ())]) and militar.allana(W, solo=s_): militar.posa(W); base = True          # la hilada que quedó sobre un hoyo o en una cuesta que no aguanta: se le hace la cama y se vuelve a posar
        if not n and not base: break
        for l, i in fuera:                                     # donde se quita un paño no se vuelve a coser: ni en su centro ni en sus cabos
            if l != "Cercados": continue
            q = W.items[l][i]; f = foot(q[0], *q[1:5]); V = getattr(W, "vetos", [])
            if q[8][:1] == "c" and not re.search("[Gg]ate|Door", q[0]) and not (V and np.linalg.norm(np.array(V) - f[:2], axis=1).min() < 1.5): W.huecos = [*getattr(W, "huecos", ()), (f[:2].copy(), f[2:4].copy(), float(f[4]), q[8])]          # la primera vez, los vecinos se prolongan hasta el obstáculo
            W.vetos = [*V, *(f[:2] + f[2:4] * f[4] * k for k in (-1, 0, 1))]
        if n: _quitar(W, fuera)
        cose(W); restos(W)
    else: A = audit(W, cache=cache); A.pop("faltas")
    if not A["fallos"] and "tabla_urbana" in cache:
        from .mobiliario import finaliza
        A = finaliza(W, A, cache, audit)
        W._mobiliario_terminado = True
    A.pop("clase", None); A.pop("área", None); return A
