"""Las instalaciones militares, sobre el papel: salen todas, cierran, se pasa por ellas, se repiten con la misma semilla y no se parecen entre sí.

Uso:  python tests/test_militar.py [semilla]
Comprueba, planta por planta: ningún muro con rendija; portón de cinco metros y medio o más; nada pisa una calle de dentro; los caminos se
empalman de frente; misma semilla, misma obra; y formas distintas entre las plantas de una misma clase. Con y sin paquetes de Workshop."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapgen import aerodromo, bases, isla, islotes, niveles, puerto, puestos, relieve, vuelo
from mapgen.core import Config, World, bil, resample
from mapgen.encuentros import montadas
from mapgen.network import SPEC
from mapgen.solid import CERCA, EDIFICIO, OBJETO, POSTE, foot, kind, rot

BANDOS = ("URSS", "US", "FIA")


class Via:
    def __init__(s, v): s.p, s.kind, s.tag = resample(np.asarray(v["Q"], float), 5.), v["kind"], ""


def firma(F): return [(q[0], round(q[1], 3), round(q[2], 3), round(q[3], 2)) for q in F["obra"].Q]


def cerrada(F, quien, mal, puerta=5.5):
    z = F["obra"].rendijas()
    if z: mal.append((quien, "rendijas", [(F["obra"].Q[q[0]][0], *np.round(q[1:4], 2).tolist()) for q in z[:3]]))
    if puerta and bases.boca(F) < puerta: mal.append((quien, "portón estrecho", round(bases.boca(F), 2)))
    if (z := F["obra"].sueltos()): mal.append((quien, "murete suelto en un claro", [np.round(F["obra"].Q[i][1:3], 1).tolist() for i in z[:3]]))
    mal += [(quien, "recinto sin entrada", Z["z"], n) for Z, n in bases.cegados(F)]          # a todo recinto se entra andando


def calles(F, quien, mal):
    aerodromo._libra(F); K = [resample(np.asarray(v["Q"], float), 1.) for v in F["viales"]]
    if aerodromo._libra(F): mal.append((quien, "algo pisa una calle"))
    for q in F.get("fila", ()):                                # un avión sale del hangar sin esquivar nada
        if q["z"] == "hangar" and (z := [o[0] for o in F["obra"].Q if kind(o[0]) in (EDIFICIO, CERCA, OBJETO, POSTE) and not o[5].get("cubre") for p in [q["M"].a(foot(*o[:5])[:2]) - q["M"].a(q["c"]) * [1, 0]] if abs(p[0]) < q["w"] * .36 and 0. < p[1] < 24.]): mal.append((quien, "hangar tapado", z[:3]))
        elif q["z"] == "tinglado" and any(o[5]["tag"] == "farola" and abs(p[0]) < q["w"] * .3 and 0. < p[1] < q["d"] / 2 + 14. for o in F["obra"].Q for p in [foot(*o[:5])[:2] - np.asarray(q["c"])]): mal.append((quien, "farola ante un tinglado"))
    for p in F.get("pistas", ()):                               # por encima de una pista no pasa ningún camino: se rodea su cabecera
        E = np.array([np.asarray(v["Q"], float)[e] for v in F["viales"] if v.get("ronda") or v.get("ramal") for e in (0, -1)] or np.zeros((0, 2))).reshape(-1, 2) - p["a"]; q = np.vstack(K) - p["a"]; x, z = q @ p["u"], np.abs(q @ p["n"])
        if ((x > 2) & (x < p["L"] - 2) & (z < p["w"] / 2 - 2.)).any() or ((E @ p["u"] > 5) & (E @ p["u"] < p["L"] - 5) & (np.abs(E @ p["n"]) < p["w"] / 2 + 1.5)).any(): mal.append((quien, "camino a través de la pista"))
    for o in F["obra"].Q:                                      # la cerca no corta una calle
        if o[5]["tag"] == "muro" and o[2] > 6.:
            f = foot(*o[:5]); P = np.vstack(K); d = P - f[:2]; u = np.array(f[2:4]); a, b = np.abs(d @ u) - f[4], np.abs(d @ np.array([-u[1], u[0]])) - f[5]
            if np.hypot(np.maximum(a, 0), np.maximum(b, 0)).min() < 2.: mal.append((quien, "cerca en la calle", o[0], np.round(o[1:3]).tolist())); break
    P = [resample(np.asarray(q, float), 1.) for _, q, _ in F["pav"]]; an = [v["w"] for v in F["viales"]] + [w for *_, w in F["pav"]]
    for i, q in enumerate(K):
        if len(q) < 8 or (len(q) < 60 and np.linalg.norm(q[0] - q[-1]) < 3.): mal.append((quien, "calle encogida", len(q))); continue
        if len(K) > 1 and min(np.linalg.norm(q[:, None] - o[None], axis=2).min() - (an[i] + an[j]) / 2 for j, o in enumerate(K + P) if j != i) > 1.: mal.append((quien, "calle suelta", F["viales"][i]["kind"], np.round(q[[0, -1]]).tolist()))
    V = [Via(v) for v in F["viales"]]; V = [v for v in V if len(v.p) > 2]; m = [q for q in montadas(V, lambda v: SPEC[v.kind][1]) if q[2] > 12]
    if m: mal.append((quien, "caminos pegados", [(V[q[0]].kind, V[q[1]].kind, int(q[2])) for q in m]))


def distintas(H, quien, mal):
    """Entre las plantas de una clase, las dos más parecidas aún se distinguen."""
    H = np.array([np.r_[np.ptp(F["contorno"], 0) / 300., len(F["contorno"]) / 12., len(F["viales"]) / 3.] for F in H]); d = np.linalg.norm(H[:, None] - H[None], axis=2) + np.eye(len(H)) * 9
    if d.min() < .06: mal.append((quien, "dos plantas casi iguales", np.unravel_index(d.argmin(), d.shape)))


def aeropuertos(s, clase):
    mal, H = [], []
    for i, k in enumerate(vuelo.COMPOSICIONES[clase]):
        def una():
            r = np.random.default_rng(1000 * s + i)
            for _ in range(14):
                F = aerodromo.traza(r, clase, BANDOS[i % 3 if clase != "base" else i % 2], {"base": 1050., "aeródromo": 780., "pista": 520.}[clase] * r.uniform(.85, 1.15), k)
                if F is not None and aerodromo.viste(r, F): return F
        F = una(); q = f"{clase} {k}"
        if F is None: mal.append((q, "no sale")); continue
        if i == 0 and firma(F) != firma(una()): mal.append((q, "no se repite"))
        cerrada(F, q, mal); calles(F, q, mal); H.append(F)
    distintas(H, clase, mal); return len(H), mal


def guarnece(s, b):
    """Una isla de las que hace el terreno, frente a una costa, y la guarnición que la ocupa. Prueba islotes hasta que uno se deja."""
    for k in range(8):
        r = np.random.default_rng(100 * s + k); W = World(Config(size=1200), H=np.full((601, 601), -24., np.float32)); W.H[:, :70] = 9.; W.nuclei = []; W.reservas = []; W.log["isla_no"] = []; h = str(r.choice([*islotes.HECHURAS])); islotes.pon(W, np.array([720., 600.]), float(r.uniform(150, 205)), float(r.uniform(16, 32)), h, r); W.land = W.H > 0; I = isla.naturales(W); X = isla.ocupa(W, I[0], r, b) if I else None
        if X is not None and bases.limpia(X[0]) and not niveles.huecos(W, X[0]["murallas"]): X[0]["mapa"] = W; return X[0]


def puertos(s, _):
    mal, n = [], 0
    for i, (c, b, l) in enumerate([("base naval", "URSS", 280), ("base naval", "US", 240), ("base naval", "FIA", 200), ("apostadero", "URSS", 160), ("apostadero", "US", 140), ("apostadero", "FIA", 120), ("isla", "URSS", 0), ("isla", "US", 0)]):
        r = np.random.default_rng(1000 * s + i); F = None
        for _ in range(10):
            F = guarnece(1000 * s + i, b) if c == "isla" else puerto.proyecta(r, c, b, l)
            if F is not None and bases.limpia(F): break
        q = f"{c} {b} {l}"
        if F is None: mal.append((q, "no sale")); continue
        n += 1; cerrada(F, q, mal); F.get("viales") and calles(F, q, mal); mal += [(q, *h) for h in niveles.huecos(F["mapa"], F["murallas"])] + [(q, "vial de la isla quebrado", round(g, 2)) for g in [max(isla.rampa(v, lambda p: bil(F["mapa"].H, p)) for v in F["viales_mundo"])] if g > isla.ROTO] if c == "isla" else []; losa = [np.array(foot(*k[:5]), float) for k in F["obra"].Q if k[0].startswith("PierConcrete")]
        for v in F.get("viales") or []:                       # ni media calzada bajo la losa de un muelle
            p = resample(np.asarray(v["Q"], float), 1.); d = min((np.hypot(np.maximum(np.abs((p - f[:2]) @ f[2:4]) - f[4], 0), np.maximum(np.abs((p - f[:2]) @ np.array([-f[3], f[2]])) - f[5], 0)).min() for f in losa), default=99.)
            if d < v["w"] / 2: mal.append((q, "calle bajo el muelle", round(float(d), 1)))
    return n, mal


def recintos(s, atc):
    mal, n = [], 0; bases.MIL["atc"] = atc
    for i, (c, prg) in enumerate([("cop", None), ("fob", None), ("fob", "cuartel")] * 2):
        for b in BANDOS:
            r = np.random.default_rng(1000 * s + 10 * i + BANDOS.index(b)); E = [e for e in ({"US": ("hesco", "sacos"), "URSS": ("hormigón", "sacos"), "FIA": ("sacos",)}[b] if prg is None else ("hormigón",)) if bases.MURO[e]["p"] and (atc or e != "hesco")]
            F = bases.elige(r, c, b, str(r.choice(E)), {"cop": 3800., "fob": 11000.}[c] if prg is None else 14000., n=3, programa=prg); q = f"{prg or c} {b} {'con' if atc else 'sin'} paquetes"
            if F is None: mal.append((q, "no sale")); continue
            if F.get("viales") and aerodromo._libra(F): mal.append((q, "algo pisa una calle"))          # y lo que se mira después es la base tal como llega al mapa, ya despejada
            n += 1; cerrada(F, q, mal)
    return n, mal


def chicos(s, atc):
    mal, n = [], 0; bases.MIL["atc"] = atc; vistas = {t: [] for t in ("OP", "control", "campamento")}
    for i in range(6):
        for t in vistas:
            r = np.random.default_rng(1000 * s + 10 * i + len(t)); F = puestos.puesto(r, t, BANDOS[i % 3], ("cumbre", "cresta", "ladera", "bosque", "camino")[i % 5] if t == "OP" else "recta", 3.6, tandas=4, vistas=vistas[t]); q = f"{t} {i}"
            if F is None: mal.append((q, "no sale")); continue
            n += 1; vistas[t].append((F["huella"], F["partido"])); cerrada(F, q, mal, 0)
    for t in vistas:
        if len(set(p for _, p in vistas[t])) < 3: mal.append((t, "siempre el mismo planteamiento", [p for _, p in vistas[t]]))
    return n, mal


def rampas():
    """El camino que sube a la ciudadela muerde el monte sin dejar un diente: un corte bajo se tiende en dos casillas y uno alto no pasa de su talud."""
    from types import SimpleNamespace
    n = 80; z, x = np.mgrid[:n, :n]
    for corte in (1.5, 2., 2.4, 2.8, 3.2, 4., 6.):
        H = 10. + corte * np.clip((x * 2. - 70.) / 3., 0., 1.); W = SimpleNamespace(H=H.astype(np.float32), n=n); S = niveles.Sitio(W, (0, 0), (n, n)); q = np.c_[np.full(60, 70.), np.linspace(20., 138., 60)]
        niveles.vial(S, q, np.full(60, 10.)); f = S.N[20:60]; assert not relieve.escalones(f).any() and relieve.cuesta(f).max() < 1.45, (corte, f[10, 33:46])


def main(s=5):
    T = [(aeropuertos, s, c) for c in vuelo.COMPOSICIONES] + [(puertos, s, None), (recintos, s, True), (recintos, s, False), (chicos, s, True), (chicos, s, False)]; mal = []
    with ProcessPoolExecutor(5) as X:
        for (f, _, a), z in zip(T, [X.submit(*t) for t in T]): n, m = z.result(); mal += m; print(f"{f.__name__:12} {str(a):10} {n:3} obras, {len(m)} fallos")
    assert not mal, mal; rampas()
    print("instalaciones militares: correctas")


if __name__ == "__main__": main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
