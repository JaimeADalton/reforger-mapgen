"""El acento de cada lugar. Dos pueblos vecinos cierran sus patios con tapia, pero uno la hace parda y el otro la deja
descascarillada; uno planta tagetes en todos los maceteros y el de al lado, begonias blancas. Aquí se decide esa manera propia:
una variante manda en cada municipio y unas pocas casas se salen de ella, como pasa en cualquier calle."""
import re

import numpy as np
from scipy.spatial import cKDTree

from .core import TRAD, azar, has

HABLA = {"tapia": {"tapia": 1., "tapia parda": 1., "tapia vieja": .9}, "tabla": {"tabla": 1.2, "tabla lisa": .9, "tabla gris": 1., "tabla roja": .45, "rústica": .8}, "estacas": {"estacas": 1.2, "estacas viejas": 1.1, "pilares": .55},
         "palos": {"palos": 1., "travesaños": 1.}, "piedra": {"piedra": 1.4, "piedra alta": .6}, "ladrillo": {"ladrillo": 1.2, "ladrillo visto": .9, "ladrillo calado": .7}, "malla": {"malla": 1., "malla azul": .6, "malla parda": .7, "malla verde": .6},
         "chapa": {"chapa": 1.2, "chapa clara": .8}, "forja": {"forja": 1., "forja blanca": .9}}
LINDE = {"piedra": {"piedra": 1., "piedra caída": 1.}, "palos": {"palos": 1., "travesaños": 1.}, "madera": {"madera": 1., "estacas viejas": .35}}          # en el campo la cerca es de la comarca, no del dueño
FLORES = ("begonia_red", "begonia_white", "begonia_pink", "Tagetes_orange", "Tagetes_yellow")
MACETÓN = re.compile(r"^(FlowerpotStreet_01_(?:octa|rect_long|rect_short))_(?:begonia|Tagetes)\w*$"); BANCO = re.compile(r"^BenchStreet_01_(green|red|yellow_red)$"); QUIOSCO = re.compile(r"^NewspaperBooth_E_01_\w+$"); PAPELERA = re.compile(r"^(TrashBin_01|BinStreet_01)$"); PARADA = re.compile(r"^BusShed_E_01_(blue|green)$"); ESCAÑO = re.compile(r"^BenchWooden_0(1|2_Worn|2_Painted)$")


def _elige(T, base, r, quita=None):
    from .lots import STYLE
    Q = [(k, w) for k, w in T.get(base, {}).items() if k in STYLE and k != quita]
    if not Q: return base
    v = np.array([w for _, w in Q]); return Q[int(r.choice(len(Q), p=v / v.sum()))][0]


def pueblo(W, p):
    """El municipio al que pertenece un punto, o la comarca de novecientos metros en la que cae."""
    p = np.asarray(p, float)
    if W.nuclei:
        i = min(range(len(W.nuclei)), key=lambda i: np.linalg.norm(W.nuclei[i]["p"] - p) / max(W.nuclei[i]["r"], 40.))
        if np.linalg.norm(W.nuclei[i]["p"] - p) < 1.7 * W.nuclei[i]["r"] + 90.: return np.asarray(W.nuclei[i]["p"], float)
    return (np.floor(p / 900.) + .5) * 900.


def cerca(S, u, st):
    """Cómo se hace aquí una cerca de esta clase: a la manera del pueblo o, una de cada cuatro casas, a la suya."""
    if st not in HABLA: return st
    M = u.setdefault("acento", {})
    if st not in M: cfg = S.W.cfg; q = pueblo(S.W, u["c"]); a = _elige(HABLA, st, azar(cfg, "acento " + st, q)); r = azar(cfg, "a su aire " + st, u["c"]); M[st] = _elige(HABLA, st, r, a) if r.random() < .26 else a
    return M[st]


def linde(S, p, st):
    """Las cercas del campo se parecen en toda la comarca y cambian de una a otra."""
    if st not in LINDE: return st
    return _elige(LINDE, st, azar(S.W.cfg, "linde " + st, (np.floor(np.asarray(p, float) / 700.) + .5) * 700.))


def _caben(W, C, tol=.012):
    """Los cambios de modelo que caben donde estaba el anterior. Un banco con respaldo mide un metro más que la banqueta a la que sustituye: si se metiera en la pared, en el cesto o en la leña de al lado, se queda la banqueta."""
    from .solid import CHOCA, EDIFICIO, OBJETO, SUELO, borde, box, exento, foot, kind, pen
    grande = lambda a, b: any(y < x - .015 for x, y in zip(box(b)[:3:2], box(a)[:3:2])) or any(y > x + .015 for x, y in zip(box(b)[3::2], box(a)[3::2]))          # ¿se sale el nuevo del sitio del viejo por algún lado?
    J = [k for k, (l, i, n) in enumerate(C) if grande(n, W.items[l][i][0])]
    if not J: return C, []
    F = np.array([foot(C[k][2], *W.items[C[k][0]][C[k][1]][1:5])[:6] for k in J]); t = cKDTree(F[:, :2]); r = float(np.hypot(F[:, 4], F[:, 5]).max()); mio = {(C[k][0], C[k][1]): a for a, k in enumerate(J)}; no = set(); duro = {}
    def choca(f, l, i, n=None):
        m = r + float(np.hypot(f[4], f[5]))
        for a in t.query_ball_point(f[:2], m):
            if a in no or mio.get((l, i)) == a or pen(F[a], f[None])[0] <= tol: continue
            if n is not None and exento(n, f, borde(F[a])): continue          # bajo un alero o en el hueco de una planta en L sí cabe
            no.add(a)
    for b in W.buildings: choca(np.asarray(b["f"][:6], float), "casa", -1, b["pf"])
    for l, Q in W.items.items():
        if l in ("Marcas", "Aceras") or not Q: continue
        for q in Q:
            if q[0] not in duro: k = kind(q[0]); duro[q[0]] = (k != SUELO and k in CHOCA[OBJETO], float(np.hypot(*foot(q[0], 0., 0., 0., 1.)[4:6])))
        I = [i for i, q in enumerate(Q) if q[8] != "sobre" and duro[q[0]][0]]
        if not I: continue
        d = t.query(np.array([Q[i][1:3] for i in I], float))[0]
        for i in (i for i, e in zip(I, d) if e < r + 1.6 * duro[Q[i][0]][1] * max(Q[i][4], 1.) + .1): z = mio.get((l, i)); choca(F[z] if z is not None and z not in no else foot(*Q[i][:5])[:6], l, i)
    fuera = {J[a] for a in no}; W.log["ajuar_que_no_cabe"] = [len(no), len(J)]; return [c for k, c in enumerate(C) if k not in fuera], F[[a for a in range(len(J)) if a not in no]]


def viste(W):
    """El ayuntamiento compra de una vez: mismo banco, misma papelera y las mismas flores en todo el pueblo, con algún verso suelto."""
    from . import lots
    if not W.nuclei: return
    cen = np.array([n["p"] for n in W.nuclei], float); rad = np.array([max(n["r"], 40.) for n in W.nuclei]); A = []; C = []
    for N in W.nuclei:
        r = azar(W.cfg, "ajuar", N["p"]); f = [str(x) for x in r.permutation(FLORES)]; pal = lambda *q: str(r.choice([x for x in q if has(x)] or q))
        A.append({"flor": f, "banco": pal("BenchStreet_01_green", "BenchStreet_01_red", "BenchStreet_01_yellow_red"), "quiosco": pal("NewspaperBooth_E_01_redyellow", "NewspaperBooth_E_01_grey", "NewspaperBooth_E_01_redwhite", "NewspaperBooth_USSR_01_grey"), "papelera": pal("TrashBin_01", "BinStreet_01"), "parada": pal("BusShed_E_01_blue", "BusShed_E_01_green")})
        if TRAD.get("BenchStreet_02"): A[-1]["escaño"] = [str(x) for x in r.permutation(["BenchWooden_02_Worn", "BenchWooden_02_Painted", "BenchWooden_01"])]          # donde el banco lo hace el carpintero del pueblo, también se nota su mano
    for l in ("Calle", "Parque", "Muelle", "Detalle", "Infraestructura", "Señales"):
        Q = W.items.get(l)
        for i, q in enumerate(Q or ()):
            m = MACETÓN.match(q[0]); k = "flor" if m else "banco" if BANCO.match(q[0]) else "quiosco" if QUIOSCO.match(q[0]) else "papelera" if PAPELERA.match(q[0]) else "parada" if PARADA.match(q[0]) else "escaño" if "escaño" in A[0] and ESCAÑO.match(q[0]) else None
            if k is None: continue
            d = np.linalg.norm(cen - np.array(q[1:3], float), axis=1) / rad; j = int(np.argmin(d))
            if d[j] > 2.2: continue
            if k == "flor": u = azar(W.cfg, "flor", 4 * np.array(q[1:3], float)).random(); F = A[j]["flor"]; nn = f"{m[1]}_{F[0] if u < .62 else F[1] if u < .92 else F[2]}"
            elif k == "escaño": u = azar(W.cfg, "escaño", 4 * np.array(q[1:3], float)).random(); nn = A[j][k][0 if u < .74 else 1 if u < .93 else 2]
            else: nn = A[j][k]
            if nn != q[0] and has(nn): C.append((l, i, nn))
    C, F = _caben(W, C)
    for l, i, nn in C: q = W.items[l][i]; W.items[l][i] = (nn, *q[1:])
    lots.siega(W, F); W.log["ajuar"] = len(C)
