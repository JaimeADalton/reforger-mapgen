"""El acento de cada lugar. Dos pueblos vecinos cierran sus patios con tapia, pero uno la hace parda y el otro la deja
descascarillada; uno planta tagetes en todos los maceteros y el de al lado, begonias blancas. Aquí se decide esa manera propia:
una variante manda en cada municipio y unas pocas casas se salen de ella, como pasa en cualquier calle."""
import re

import numpy as np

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


def viste(W):
    """El ayuntamiento compra de una vez: mismo banco, misma papelera y las mismas flores en todo el pueblo, con algún verso suelto."""
    if not W.nuclei: return
    cen = np.array([n["p"] for n in W.nuclei], float); rad = np.array([max(n["r"], 40.) for n in W.nuclei]); A = []; n = 0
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
            if nn != q[0] and has(nn): Q[i] = (nn, *q[1:]); n += 1
    W.log["ajuar"] = n
