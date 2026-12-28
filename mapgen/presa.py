"""El embalse. Una presa no se pone donde cabe, sino donde el valle la pide: una cerrada estrecha con un vaso ancho detrás.

Se decide con el relieve y los ríos ya hechos y antes que nada más: los pueblos, las carreteras y los campos nacen sabiendo que ahí hay agua. El dique es de
tierra y escollera, así que no necesita ningún paquete: talud tendido, camino por la coronación, torre de tomas, aliviadero y el río que vuelve a salir al pie."""
import copy

import numpy as np
from scipy import ndimage as nd

from .core import CELL, azar, bil, has, near, rng, tangents
from .site import bear

SUELE = .3          # en cuántas comarcas con cerrada hay embalse
CORONA, TALUD_AGUA, TALUD_SECO, RESGUARDO = 4.6, .40, .47, 1.7          # semiancho de la coronación, pendientes de los dos paramentos y lo que asoma sobre el agua


def _corta(L, i, j):
    """El tramo [i, j) de un río, con todo lo que lleva por punto."""
    M = copy.copy(L); n = len(L.p)
    for k, v in vars(L).items():
        if isinstance(v, np.ndarray) and v.ndim and len(v) == n: setattr(M, k, v[i:j].copy())
    return M


def candidatas(W, r):
    """Cerradas de cada río: (nota, río, punto, altura, extremos de la coronación)."""
    H, m = W.H, W.cfg.size; o = []; x = np.arange(-120., 121., 3.); c = len(x) // 2
    for k, L in enumerate(W.rivers):
        if len(L.p) < 110: continue
        t = tangents(np.c_[nd.gaussian_filter1d(L.p[:, 0], 6., mode="nearest"), nd.gaussian_filter1d(L.p[:, 1], 6., mode="nearest")])
        for i in range(50, len(L.p) - 30, 6):
            p = L.p[i]
            if (p < 220).any() or (p > m - 220).any() or L.y[i] < 3.: continue
            n = np.array([-t[i][1], t[i][0]]); h = bil(H, p + n * x[:, None])
            for alto in (8., 10., 12.5, 15.):
                z = L.y[i] + alto; a, b = np.nonzero(h[:c] > z + .8)[0], np.nonzero(h[c:] > z + .8)[0]
                if not len(a) or not len(b): continue
                u0, u1 = x[a[-1]], x[c + b[0]]
                if not 34. < u1 - u0 < 190.: continue
                q = p + n * np.arange(u0, u1, 5.)[:, None]
                if any(j != k and len(R.p) and np.linalg.norm(R.p[:, None] - q[None, ::3], axis=2).min() < 34. for j, R in enumerate(W.rivers) if np.linalg.norm(R.p - p, axis=1).min() < 260.): continue
                largo = 5. * (i - next((g for g in range(i) if L.y[g] < z - 2.), i))
                if largo < 220: continue
                o.append((min(largo, 1100.) / (u1 - u0 + 30.) * alto ** .5 * r.lognormal(0, .22), k, i, alto, u0, u1, p, t[i], n))
    return sorted(o, key=lambda q: -q[0])


def vaso(W, L, i, z, p, t, n, u0, u1):
    """Lo que inunda el agua detrás del dique, o None si se escapa por otro lado, llega al borde del mapa o es un charco."""
    H, m = W.H, W.cfg.size; y = z - RESGUARDO; Z, X = np.mgrid[: W.n, : W.n]; q = np.stack([X * CELL - p[0], Z * CELL - p[1]], -1); s, u = q @ t, q @ n; muro = (np.abs(s) < 5.) & (u > u0 - 40) & (u < u1 + 40); lb, _ = nd.label((H < y) & ~muro); a = L.p[i - 5]; l = int(lb[tuple(np.rint(a[::-1] / CELL).astype(int))])
    if not l: return None
    M = lb == l; ha = M.sum() * CELL ** 2 / 1e4
    if not 2.2 < ha < .07 * m * m / 1e4: return None
    zz, xx = np.nonzero(M); b = int(70 / CELL)
    if min(zz.min(), xx.min()) < b or max(zz.max(), xx.max()) > W.n - b: return None
    d = L.p[i + 6:]
    if near(M.astype(np.uint8), d).any() or H[M].min() < .4: return None
    return M, y, s, u, ha


def traza(W):
    """Elige la cerrada, levanta el dique y llena el vaso."""
    W.presa = None; cfg = W.cfg; q = str(getattr(cfg, "presa", "auto") or "auto"); r = rng(cfg, "presa")
    if q == "no" or W.geo.get("seco") or W.geo.get("trazas") or not W.rivers or q == "auto" and (cfg.size < 3000 or r.random() > SUELE): return
    for nota, k, i, alto, u0, u1, p, t, n in candidatas(W, r)[:9]:
        L = W.rivers[k]; z = float(L.y[i] + alto); v = vaso(W, L, i, z, p, t, n, u0, u1)
        if v is None: continue
        M, y, s, u, ha = v; H0 = W.H; torre = float(np.clip(r.uniform(.3, .7) * (u1 - u0) + u0, u0 + 14, u1 - 14)); D = np.where(s < 0, (-s - CORONA) * TALUD_AGUA, (s - CORONA) * TALUD_SECO); cuerpo = z - np.maximum(D, 0.); cuerpo = np.where((np.abs(u - torre) < 5.5) & (s < 0) & (s > -14.), z, cuerpo); cuerpo = np.where((u > u0 - 6) & (u < u1 + 6), cuerpo, -99.); dentro = cuerpo > H0
        lb, _ = nd.label(dentro); l = lb[tuple(np.rint(p[::-1] / CELL).astype(int))]; dentro = lb == l; H = np.where(dentro, cuerpo, H0).astype(H0.dtype); M = M & (H < y); W.H = H; W.land = H > 0; pie = CORONA + alto / TALUD_SECO
        if getattr(W, "lake", None) is None: W.lake = np.zeros(H.shape, bool)
        W.lake = W.lake | M; zz, xx = np.nonzero(M); w = (slice(zz.min(), zz.max() + 1), slice(xx.min(), xx.max() + 1)); W.lakes.append({"y": y, "m": M[w].copy(), "o": (int(xx.min()), int(zz.min())), "clase": "lago"})
        rd = np.minimum(W.river_d, 5. + (nd.distance_transform_edt(~M) - nd.distance_transform_edt(M)) * CELL); seco = dentro & (H > y + .25) & (s < pie - 3.); rd = np.where(seco, np.maximum(rd, 45.), rd); W.river_d = rd.astype(np.float32)
        agua = lambda q: near(M.astype(np.uint8), q) > 0          # los ríos que entran en el vaso acaban al entrar; el que sale, sale al pie
        n0 = len(W.rivers); R0 = W.rivers; nuevos = []; baja = None
        for j, T in enumerate(R0):
            a = agua(T.p)
            if not a.any(): nuevos.append(T); continue
            f = int(np.argmax(a)); A = _corta(T, 0, min(f + 5, len(T.p))); A.y = np.maximum(A.y, y); hasattr(A, "une") and delattr(A, "une"); A.vaso = True; nuevos.append(A)
            if j == k: e = int(np.argmax(((T.p - p) @ t > pie - 6.) & (np.arange(len(T.p)) > i))); baja = (e, _corta(T, e, len(T.p)))
        if baja: baja[1].sale = True; nuevos.append(baja[1])
        for T in nuevos:
            if getattr(T, "une", None) and T.une[0] == k and baja: T.une = (n0, max(T.une[1] - baja[0], 0)) if T.une[1] >= baja[0] else (k, min(T.une[1], len(nuevos[k].p) - 1))
        W.rivers = [T for T in nuevos]; W.presa = {"p": p, "t": t, "n": n, "u": (float(u0), float(u1)), "z": z, "y": float(y), "alto": alto, "torre": torre, "pie": pie, "ha": round(float(M.sum()) * CELL ** 2 / 1e4, 1)}; W.log["presa"] = {"ha": W.presa["ha"], "alto": alto, "coronación": round(u1 - u0), "en": [round(float(c)) for c in p]}; return
    W.log["presa"] = "sin cerrada"


def camino(W, net):
    """El camino de coronación y el que llega hasta él por el estribo más accesible."""
    from .network import dry
    P = W.presa
    if not P: return
    A = dry(W, civil=True); e = [P["p"] + P["n"] * (P["u"][0] - 5.), P["p"] + P["n"] * (P["u"][1] + 5.)]; e.sort(key=lambda q: np.linalg.norm(A - q, axis=1).min()); k = np.linalg.norm(e[1] - e[0]); K = net.finish(e[0] + (e[1] - e[0]) * np.linspace(0, 1, max(6, int(k / 8)))[:, None], "tierra", tag="presa")
    if K is None or not net.add([K]): W.log["presa"]["camino"] = "sin coronación"; return
    for q in e:
        for a in A[np.argsort(np.linalg.norm(A - q, axis=1))[::25][:6]]:
            L = net.route(a, q, "tierra", tag="presa", minlen=10)
            if L and net.add(L): W.log["presa"]["camino"] = "abierto"; return
    W.log["presa"]["camino"] = "sin acceso"


def viste(S):
    """Barandillas, escollera, torre de tomas y aliviadero."""
    W = S.W; P = W.presa
    if not P: return
    r = S.dado("presa", P["p"]); p, t, n = P["p"], P["t"], P["n"]; u0, u1 = P["u"]; q = lambda u, s: p + n * u + t * s; yx = float(np.degrees(np.arctan2(-n[1], n[0]))); c = 0
    if has("TransformerSubstation_01_white"): S.put("TransformerSubstation_01_white", *q(P["torre"], -10.4), bear(t), "anexo", pad=False, m=.3)
    for lado in (-1, 1):
        for u in np.arange(u0 + 3., u1 - 2., 6.02):
            s = lado * (CORONA - .7)
            if lado < 0 and abs(u - P["torre"]) < 5.: continue
            h = bil(W.H, np.array([q(u, s), q(u, 0.), q(u - 3., s), q(u + 3., s)]))          # el camino puede haber alzado la coronación al empalmar con la ladera
            if h[0] > P["y"] + 1. and abs(h[0] - h[1]) < .55 and abs(h[2] - h[3]) < .6: W.add("Infraestructura", "PipeRailing_01_6m", *q(u, s), yx, tr=False); c += 1
    alv = u0 + 13. if abs(P["torre"] - u0) > abs(P["torre"] - u1) else u1 - 13.; W.paved = [*getattr(W, "paved", []), (np.array([q(alv - 4, CORONA - .5), q(alv + 4, CORONA - .5), q(alv + 3, P["pie"]), q(alv - 3, P["pie"])]), "Concrete_01")]
    for u in np.arange(u0 + 2, u1 - 2, 2.1):                   # la escollera, donde bate el agua
        for s in (-CORONA - 2.6, -CORONA - 5.2):
            g = q(u + r.uniform(-1, 1), s + r.uniform(-1.2, 1.2))
            if abs(u - P["torre"]) > 6.5 and near(W.H, g[None])[0] < P["z"] - .5 and r.random() < .75: W.add("Rocas", str(r.choice(["GraniteStone_01", "GraniteStone_02", "GraniteStone_03"])), *g, r.uniform(0, 360), r.uniform(.8, 1.5))
    S.mark(np.array([q(u0 - 4, -26.), q(u1 + 4, -26.), q(u1 + 4, P["pie"] + 3.), q(u0 - 4, P["pie"] + 3.)])); W.log["presa"]["barandilla"] = c
