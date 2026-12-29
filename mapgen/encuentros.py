"""Encuentros entre vías: dos calzadas nunca comparten trazado. Una vía o cruza a otra de frente o muere en su costado.

`montadas` mide el defecto y `separa` lo evita al dar de alta cada vía: quita el tramo que iría encima de otra y une los extremos por el lateral."""
from itertools import chain

import cv2
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from .core import Line, bil, calca, near, resample, tangents


def _field(roads, hw):
    """Todos los ejes, a un metro, con su semiancho, su dirección y su dueño."""
    P, T, O, K = [], [], [], []
    for i, L in enumerate(roads):
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L.p, axis=0), axis=1))]; x = np.arange(0, s[-1] + .5, 1.); q = np.c_[np.interp(x, s, L.p[:, 0]), np.interp(x, s, L.p[:, 1])]; P.append(q); T.append(tangents(q) if len(q) > 2 else np.ones_like(q)); O.append(np.full(len(q), i)); K.append(np.full(len(q), hw(L)))
    return np.vstack(P), np.vstack(T), np.concatenate(O), np.concatenate(K)


def contact(p, h, F, tree, skip=None, air=1.5):
    """Para cada punto del eje p (a un metro): ¿va su calzada sobre otra, o pegada y paralela? Devuelve máscara, dueño y seno del ángulo."""
    P, T, O, K = F; t = tangents(p); R = K.max() + h + air + 1; m = np.zeros(len(p), bool); w = np.full(len(p), -1); si = np.ones(len(p))
    V = tree.query_ball_point(p, R); n = np.fromiter(map(len, V), int, len(V))
    if not n.sum(): return m, w, si
    a = np.repeat(np.arange(len(p)), n); J = np.fromiter(chain.from_iterable(V), int, int(n.sum()))          # todas las parejas a la vez: en un mapa de 10 km son millones
    if skip is not None: k = O[J] != skip; a, J = a[k], J[k]
    d = np.linalg.norm(P[J] - p[a], axis=1); s = np.abs(T[J, 0] * t[a, 1] - T[J, 1] * t[a, 0]); over = d < np.where(s < .55, K[J] + h + air, K[J] + .35 * h); a, J, s, d = a[over], J[over], s[over], (d - K[J])[over]
    if len(a): o = np.lexsort((np.arange(len(a)), d, a)); _, i = np.unique(a[o], return_index=True); i = o[i]; m[a[i]] = True; w[a[i]] = O[J[i]]; si[a[i]] = s[i]          # de cada punto, la calzada que más pisa
    return m, w, si


def runs(m):
    d = np.diff(np.r_[0, m.astype(int), 0]); return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def fair(a, b, n, h, H, si, g=0.):
    """Longitud de contacto normal en un encuentro bien hecho: la media calzada ajena en un extremo, la entera si se cruza."""
    end = a == 0 or b == n; return (b - a - g) <= (((H + h) * 1.55 + 3 if si > .55 else (H + h) * 1.3 + 3) if end else (2 * H + h) * 1.5 + 4) and (end or si > .5)


def _boca(M, q, h, hw, si):
    """¿El roce q es la boca de una vía que muere ahí? Entonces se mide como un extremo suyo, aunque quien pasa siga de largo."""
    return min(np.linalg.norm(q - M.p[e], axis=1).min() for e in (0, -1)) < h + 1.5 and fair(0, len(q), len(q) + 1, h, hw(M), si, 2.)


def montadas(roads, hw, solo=None):
    """Tramos en los que una calzada va encima o pegada a otra más de lo que pide el encuentro. solo: índices de las vías que se miran, contra todas."""
    if len(roads) < 2: return []
    F = _field(roads, hw); t = cKDTree(F[0]); out = []; de = np.r_[0, np.cumsum(np.bincount(F[2], minlength=len(roads)))]
    for i, L in enumerate(roads):
        if solo is not None and i not in solo: continue
        p = F[0][de[i]:de[i + 1]]; h = hw(L); m, w, si = contact(p, h, F, t, i)
        ok = lambda a, b: fair(a, b, len(p), h, hw(roads[int(np.bincount(w[a:b]).argmax())]), float(np.median(si[a:b])), 2.)          # dos metros de más en una boca no son una calzada montada
        for a, b in runs(m):
            if b - a <= 3 or ok(a, b): continue          # un roce de tres metros es la boca en V de un cruce
            c = np.nonzero(np.diff(w[a:b]))[0] + a + 1          # dos bocas seguidas no son una calzada montada: si cada una es correcta por separado, vale
            if len(c) and all(ok(x, y) or _boca(roads[int(w[x])], p[x:y], h, hw, float(np.median(si[x:y]))) for x, y in zip([a, *c], [*c, b])): continue
            out.append((i, int(np.bincount(w[a:b]).argmax()), b - a, p[(a + b) // 2]))
    return out


RANGO = {"asfalto": 4, "tierra": 3, "calle": 3, "pista forestal": 2, "sendero": 1}


def dense(p):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; x = np.linspace(0, s[-1], max(int(s[-1]) + 1, 2)); return np.c_[np.interp(x, s, p[:, 0]), np.interp(x, s, p[:, 1])]


def tee(p, q0, M, H, h, ok, hold=0):
    """Cabo final de p (a un metro) que acaba de frente en el eje de M. q0: punto de M donde se tocaban. hold: metros iniciales intocables."""
    ax = dense(M); T = tangents(ax); t = cKDTree(ax)
    d, j = t.query(p); g0 = max(3.2 * h + H, 9.5); best = None
    for G in (g0, g0 * .75, g0 * 1.5, g0 * .5, g0 * 2.2):
        far = np.nonzero(d >= G)[0]; far = far[far >= hold]
        if not len(far): continue
        k = far[-1]; I = p[k]; v = p[min(k + 1, len(p) - 1)] - p[max(k - 3, 0)]; v = v / max(np.linalg.norm(v), 1e-6); g = d[k]; f = ax[j[k]]
        for ade in (.45, .15, .9, 0., -.3, 1.5):               # avanza algo en el sentido de la marcha antes de girar
            m = int(np.clip(j[k] + np.sign(v @ T[j[k]] or 1) * ade * g, 1, len(ax) - 2)); q = ax[m]; n = np.array([-T[m][1], T[m][0]]); n = n if (I - q) @ n > 0 else -n
            if min(m, len(ax) - 1 - m) < 7: q, n = (ax[0], -T[0]) if m < 7 else (ax[-1], T[-1])          # en la punta de otra vía se empalma siguiendo su dirección
            if (I - q) @ n < 0: continue
            u = np.linspace(0, 1, max(8, int(1.3 * np.linalg.norm(q - I))))[:, None]; D = np.linalg.norm(q - I); c = (1 - u) ** 3 * I + 3 * u * (1 - u) ** 2 * (I + v * D * .42) + 3 * u ** 2 * (1 - u) * (q + n * D * .42) + u ** 3 * q
            if not ok(c): continue
            a = np.diff(c, axis=0); a = np.arctan2(a[:, 1], a[:, 0]); w = np.abs(np.angle(np.exp(1j * np.diff(a)))); l = D / len(c); turn = float(w.max() / max(l, .1)); s = turn * 6 + abs(ade - .3) * .6 + abs(G - g0) / g0 * .5
            if best is None or s < best[0]: best = (s, np.vstack([p[:k], c]))
        if best is not None and best[0] < 2.2: break
    return None if best is None else best[1]


def separa(L, roads, hw, ok, keep=(), new=None, log=None):
    """Trocea L para que no comparta trazado con ninguna vía de su categoría o superior. Devuelve los ejes que quedan.

    ok(curva): si el giro propuesto es viable; keep: centros de puente que ningún recorte puede tocar."""
    h = hw(L); A = [M for M in roads if M is not L and RANGO[M.kind] >= RANGO[L.kind]]
    if not A or len(L.p) < 3: return [L.p]
    lo, hi = L.p.min(0) - 120., L.p.max(0) + 120.; todas = A; A = [M for M in A if (M.p.max(0) > lo).all() and (M.p.min(0) < hi).all()]          # las que no pasan cerca no tienen nada que decir
    if not A: return [calca(resample(dense(L.p), 5), [L.p], 4)] if len(dense(L.p)) >= 18 else []
    F = _field(A, hw); t = cKDTree(F[0]); todo = [(dense(L.p), 0)]; done = []; far = lambda p: min([np.linalg.norm(p - c, axis=1).min() for c in keep], default=99.) > 8
    while todo:
        p, it = todo.pop(); m, w, si = contact(p, h, F, t); n = len(p); bad = None
        for a, b in runs(m):
            j = int(np.bincount(w[a:b]).argmax())
            if not fair(a, b, n, h, hw(A[j]), float(np.median(si[a:b]))): bad = (a, b); break
        if bad is None or it > 5: done.append(p); continue
        a, b = bad; L_ = p[:a]; R_ = p[b:][::-1]
        if log is not None: log.append((b - a, p[(a + b) // 2]))
        for q, i, k in ((L_, a - 1, w[a]), (R_, b, w[b - 1])):
            brg = not far(q) if len(q) > 1 else False
            if len(q) < 26 and not brg: continue
            M = A[k]; hold = 0
            if brg: e = np.array([np.linalg.norm(q - c, axis=1).min() < 16 for c in keep]); hold = max([int(np.nonzero(np.linalg.norm(q - c, axis=1) < 14)[0].max(initial=-1)) + 1 for c in keep] + [0])
            c = tee(q, None, M.p, hw(M), h, ok, hold)
            if c is None: c = np.vstack([q, dense(M.p)[cKDTree(dense(M.p)).query(q[-1])[1]][None]]) if brg or len(q) > 90 else None
            if c is None: continue
            todo.append((dense(c if q is L_ else c[::-1]), it + 1))
    return [calca(resample(p, 5), [L.p], 4) for p in done if len(p) >= 18 and not (len(p) < .97 * len(dense(L.p)) and asa(p, todas) and far(p))]


def relevo(W, hw, tries=4):
    """Repaso final: donde una vía nace pegada a la punta de otra y corre a su lado, la releva por la punta. Lo que quede, se separa otra vez."""
    n = 0
    for _ in range(tries):
        B = montadas(W.roads, hw)
        if not B: break
        i, j, l, c = min(B, key=lambda t: (RANGO[W.roads[t[0]].kind], len(W.roads[t[0]].p))); L, M = W.roads[i], W.roads[j]; p = dense(L.p); done = False
        if np.linalg.norm(p[0] - c) > np.linalg.norm(p[-1] - c): p = p[::-1]
        e = min((M.p[0], M.p[-1]), key=lambda q: np.linalg.norm(q - c)); t = M.p[1] - M.p[0] if e is M.p[0] else M.p[-2] - M.p[-1]; t = -t / max(np.linalg.norm(t), 1e-6)
        if np.linalg.norm(p[0] - c) < 26 and np.linalg.norm(e - c) < 26:
            for cut in (12, 18, 26, 36):
                k = np.nonzero((np.linalg.norm(p - e, axis=1) > cut) & ((p - e) @ t > cut * .5))[0]
                if not len(k) or len(p) - k[0] < 20: continue
                a, b = e, p[k[0]]; d = np.linalg.norm(b - a)
                if d > 1.5 * cut + 12 or abs(bil(W.H, b[None])[0] - bil(W.H, a[None])[0]) > .3 * d + 1: continue          # el relevo es un empalme corto, no un atajo por la ladera
                v = p[min(k[0] + 6, len(p) - 1)] - b; v = v / max(np.linalg.norm(v), 1e-6); u = np.linspace(0, 1, max(int(d), 4))[:, None]; q = (2 * u ** 3 - 3 * u ** 2 + 1) * a + (u ** 3 - 2 * u ** 2 + u) * t * d + (-2 * u ** 3 + 3 * u ** 2) * b + (u ** 3 - u ** 2) * v * d
                K = Line(L.kind, calca(resample(np.vstack([q[:-1], p[k[0]:]]), 5), [p], 4), None, L.main, L.tag); old = W.roads[i]; W.roads[i] = K
                if not [x for x in montadas(W.roads, hw) if i in x[:2]]: done = True; K.h = bil(W.H, K.p); [setattr(K, a_, getattr(L, a_)) for a_ in vars(L) if a_ not in ("kind", "p", "h", "main", "tag")]; [q_.__setitem__("road", K) for q_ in getattr(W, "pois", ()) if q_.get("road") is L]; n += 1; break
                W.roads[i] = old
        if not done:
            P = separa(L, W.roads, hw, lambda c_: True); W.roads = [x for x in W.roads if x is not L] + [Line(L.kind, q, bil(W.H, q), L.main, L.tag) for q in P]; n += 1
    W.log["relevos"] = n; return n


def rabos(W, R=16.):
    """Lo que una vía asoma unos metros tras cruzar a otra no lleva a nada: muere en el cruce. Devuelve cuántos ha recortado."""
    n = 0; libre = [np.asarray(q["p"]) for q in getattr(W, "pois", ())]
    for L in W.roads:
        if getattr(L, "interior", False) or len(L.p) < 8: continue
        for e in (0, 1):
            p = L.p[::-1] if e else L.p; k = min(int(R / 5) + 1, len(p) - 5); x = None
            if k < 1 or any(np.linalg.norm(p[0] - q) < 9 for q in libre) or (p[0] < 45).any() or (p[0] > W.cfg.size - 45).any(): continue
            for M in W.roads:
                if M is L or np.linalg.norm(M.p - p[0], axis=1).min() > R + 6: continue
                A, B = M.p[:-1], M.p[1:]; near_ = np.nonzero(np.linalg.norm(A - p[0], axis=1) < R + 12)[0]
                for i in range(k):
                    u = p[i + 1] - p[i]
                    for j in near_:
                        v = B[j] - A[j]; D = u[0] * v[1] - u[1] * v[0]
                        if abs(D) < 1e-6: continue
                        w = A[j] - p[i]; s, c = (w[0] * v[1] - w[1] * v[0]) / D, (w[0] * u[1] - w[1] * u[0]) / D
                        if 0 <= s <= 1 and 0 <= c <= 1 and (x is None or i + s > x[0]) and np.linalg.norm(p[i] + u * s - p[0]) > 1.5: x = (i + s, p[i] + u * s)
            if x is None: continue
            i = int(x[0]) + 1; i += np.linalg.norm(p[i] - x[1]) < 1.5; n += 1          # el vértice pegado al cruce se funde con él
            for a in ("p", "h", "bridge"):
                q = getattr(L, a, None)
                if q is None or len(q) != len(p): continue
                q = q[::-1] if e else q; f = x[0] - int(x[0]); c = x[1] if a == "p" else q[int(x[0])] if a == "bridge" else q[int(x[0])] * (1 - f) + q[int(x[0]) + 1] * f; q = np.concatenate([np.asarray(c, q.dtype)[None], q[i:]]); setattr(L, a, q[::-1].copy() if e else q)
    W.log["rabos"] = W.log.get("rabos", 0) + n; return n


def puntas(W, hw, R=16.):
    """Remate de los extremos: ninguna vía sobresale un poco tras su último empalme, ni dobla sobre la punta de otra, ni hace de horquilla donde nacen tres ramales."""
    n = 0; libre = [np.asarray(q["p"]) for q in getattr(W, "pois", ())]

    def pon(L, q): L.p = calca(resample(q, 5), [L.p], 4); L.h = bil(W.H, L.p)

    def mal(*Ls): return sum(any(W.roads[k] is L for L in Ls) for i, j, *_ in montadas(W.roads, hw) for k in (i, j))
    for i, j, l, c in montadas(W.roads, hw):
        A, B = W.roads[i], W.roads[j]; hecho = False
        for L, M in ((A, B), (B, A)):
            for e in (0, 1):
                p = dense(L.p); p = p[::-1] if e else p; a = p[0]; old = L.p, L.h, M.p, M.h
                if hecho or np.linalg.norm(a - c) > R + 6 or any(np.linalg.norm(a - q) < 9 for q in libre): continue
                pm = dense(M.p); C = []
                for q in (M.p[0], M.p[-1]):                    # 1) rabo que asoma tras el empalme; 2) punta que dobla sobre la punta de la otra
                    g = np.linalg.norm(p[:int(R) + 8] - q, axis=1); k = int(g.argmin())
                    if g[k] < 2.5 and 1 < k < len(p) - 25: C.append(p[k:])
                    if np.linalg.norm(q - a) < R + 4:
                        for m in (14, 20, 28):
                            if len(p) > m + 25: w = np.linspace(0, 1, m)[:, None]; C.append(np.vstack([q + (p[m] - q) * w[:-1], p[m:]]))
                m0 = mal(L, M)
                for q in C:
                    pon(L, q[::-1] if e else q)
                    if mal(L, M) < m0: hecho = True; n += 1; break
                    L.p, L.h, M.p, M.h = old
            if hecho: break
            for q in (M.p[0], M.p[-1]):                        # 3) horquilla: la que se dobla se parte en el vértice
                k = int(np.argmin(np.linalg.norm(L.p - q, axis=1)))
                if hecho or np.linalg.norm(q - c) > 14 or not 5 <= k <= len(L.p) - 6 or np.linalg.norm(L.p[k] - q) > 5: continue
                old = L.p, L.h, W.roads; K = Line(L.kind, L.p[k:].copy(), None, L.main, L.tag); m0 = mal(L, M); pon(L, np.vstack([L.p[:k], q[None]])); pon(K, np.vstack([q[None], K.p[1:]])); [setattr(K, a_, getattr(L, a_)) for a_ in vars(L) if a_ not in ("kind", "p", "h", "main", "tag")]; W.roads = W.roads + [K]
                if mal(L, M, K) < m0:
                    hecho = True; n += 1
                    for x in getattr(W, "pois", ()):
                        if x.get("road") is L and np.linalg.norm(K.p - x["p"], axis=1).min() < np.linalg.norm(L.p - x["p"], axis=1).min(): x["road"] = K
                else: L.p, L.h, W.roads = old
            if hecho: break
    W.log["puntas"] = n; return n


def asa(p, A):
    """Tramo corto que sale de una vía y vuelve a la misma sin alejarse: no lleva a ningún sitio."""
    if len(p) > 170: return False
    for M in A:
        d = cKDTree(dense(M.p)).query(p)[0]
        if d[0] < 4 and d[-1] < 4 and d.max() < 26: return True
    return False


def aplica(L, roads, hw, ok, puentes=(), log=None):
    """(ejes que quedan de L, vías menores que L pisa y hay que rehacer)."""
    P = separa(L, roads, hw, ok, puentes, log=log); low = []
    if P:
        F = [Line(L.kind, p) for p in P]; box = lambda p, m: (p.min(0) - m, p.max(0) + m)
        for M in roads:
            if M is L or RANGO[M.kind] >= RANGO[L.kind]: continue
            a, b = box(M.p, 9.)
            if not any(((q.p > a) & (q.p < b)).all(1).any() for q in F): continue
            Q = separa(M, F, hw, ok, puentes, log=log)
            if len(Q) != 1 or len(Q[0]) != len(M.p) or np.abs(Q[0] - M.p).max() > .5: low.append((M, Q))
    return P, low


def _eje(p, h=.25):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.asarray(p)[:, :2], axis=0), axis=1))]; x = np.arange(0, s[-1] + h / 2, h); return s, x, np.c_[np.interp(x, s, p[:, 0]), np.interp(x, s, p[:, 1])]


def firme(L): return getattr(L, "firme", L.kind)


def manda(L): return RANGO[L.kind] + .5 * (firme(L) in ("asfalto", "adoquín"))          # a igual rango, la pavimentada no se interrumpe


def codo(L, e, M):
    """¿Acaba L de lado contra el cabo de otra vía de más rango y otro firme? Entonces muere en su borde, como en un costado; si la continúa de frente, no."""
    if firme(M) == firme(L) or manda(M) <= manda(L): return False
    c = L.p[e]; k = 0 if np.linalg.norm(M.p[0] - c) < np.linalg.norm(M.p[-1] - c) else -1; return abs(float(tangents(L.p)[e] @ tangents(M.p)[k])) < .64


def recorta(W, hw=None):
    """Ninguna vía se dibuja sobre la calzada de otra. La que acaba en un costado muere en el borde; la menor que cruza se interrumpe de borde a borde."""
    from .site import REAL
    R = W.roads; P, T, O, K = _field(R, lambda L: REAL[L.kind]); n = np.bincount(O, minlength=len(R)); i0 = np.r_[0, np.cumsum(n)]; k = np.arange(len(O)) - i0[O]; punta = (k < 2) | (k >= n[O] - 2); vale = np.ones(len(O), bool); G = np.array([manda(L) for L in R])[O]
    for i, L in enumerate(R):                                  # lo que va por un puente no pisa lo de abajo
        if np.any(L.cut): J = np.arange(i0[i], i0[i + 1]); vale[J] = ~np.asarray(L.cut, bool)[cKDTree(L.p).query(P[J])[1]]
    for i, L in enumerate(R):
        s, x, q = _eje(L.p); t = tangents(q); l = REAL[L.kind]; L.fin = [0., 0.]; L.oculto = []; a, b = q.min(0) - 9, q.max(0) + 9; C = np.nonzero(vale & (O != i) & ((P > a) & (P < b)).all(1))[0]
        if not len(C): continue
        borde = lambda j, m, f=1.: f * K[j] + .5 * l * np.abs((T[j] * t[m]).sum(-1)) * (f == 1.)          # distancia entre ejes a la que las dos calzadas se tocan
        for e in (0, -1):
            c = L.p[e]; J = C[np.linalg.norm(P[C] - c, axis=1) < 6]; J = J[[min(np.linalg.norm(R[o].p[0] - c), np.linalg.norm(R[o].p[-1] - c)) >= 5 or codo(L, e, R[o]) for o in O[J]]] if len(J) else J
            if not len(J): continue
            o = O[J[np.argmin(np.linalg.norm(P[J] - c, axis=1))]]; J = C[O[C] == o]; m = np.arange(min(len(x), 72)); m = len(x) - 1 - m if e else m; d, j = cKDTree(P[J]).query(q[m]); dura = firme(L) in ("asfalto", "adoquín"); f = d >= borde(J[j], m, (.2 if dura else .62) if firme(R[o]) == firme(L) else 1.) - (.95 if dura and firme(R[o]) != firme(L) else 0.)          # la malla de una calle se deshace en su último metro: si muere justo en el borde, entre las dos queda una franja de tierra
            L.fin[e] = float(.25 * np.argmax(f)) if f.any() else 0.
        for g in set(G[C]):                                    # cruces de frente con una vía de más rango, o de igual rango y otro firme
            if g < manda(L): continue
            J = C[G[C] == g]
            if g == manda(L): J = J[[o < i and firme(R[o]) != firme(L) for o in O[J]]] if len(J) else J          # entre iguales de distinto firme pasa entera la primera
            if not len(J): continue
            d, j = cKDTree(P[J]).query(q); m = (d < borde(J[j], np.arange(len(q)))) & ~punta[J[j]]; mete = .95 if firme(L) in DURO else 0.; L.oculto += [(float(x[a_]) + mete, float(x[b_ - 1]) - mete) for a_, b_ in runs(m) if (b_ - a_) * .25 > max(.75, 2 * mete) and not (mete and (a_ < 3 and L.fin[0] > 0 or b_ > len(q) - 3 and L.fin[1] > 0))]

    _aparta(W)


DURO = {"adoquín": "=Cobblestone_01_Wave", "asfalto": "=Asphalt_01"}


def esquinas(W, radio=3.4):
    """Suelo que falta donde una calle pavimentada muere contra el costado de otra: la boca entera y las dos esquinas redondeadas, por donde giran las ruedas.
    Sin él, entre los dos adoquines asoman la tierra y el borde mellado de cada malla. [(polígono, firme)]"""
    from .site import REAL
    o = []
    for L in W.roads:
        if firme(L) not in DURO or L.kind == "sendero" or len(L.p) < 3: continue
        for e in (0, -1):
            c = np.asarray(L.p[e], float)[:2]; M = min((M for M in W.roads if M is not L and firme(M) in DURO and M.kind != "sendero" and len(M.p) > 2), key=lambda M: np.linalg.norm(M.p - c, axis=1).min(), default=None)
            if M is None: continue
            q = _eje(M.p)[2]; k = int(np.argmin(np.linalg.norm(q - c, axis=1))); r = .25 * k; fondo = .25 * (len(q) - 1 - k)
            if np.linalg.norm(q[k] - c) > REAL[M.kind] + 1.5 or min(r, fondo) < 6.: continue          # no llega, o es la prolongación de la otra
            i = np.asarray(L.cut, bool); s, x, a = _eje(L.p); a = a if e == 0 else a[::-1]
            if len(a) < 24 or i[:3].any() and e == 0 or i[-3:].any() and e: continue
            hl, hm = REAL[L.kind], REAL[M.kind]; t = tangents(a); tm = tangents(q); d = np.linalg.norm(a[:80] - q[cKDTree(q).query(a[:80])[1]], axis=1); b = int(np.argmax(d >= hm)) if (d >= hm).any() else 0
            u = t[min(b + 4, len(a) - 1)]; m = tm[k]; n = np.array([-u[1], u[0]]); seno = abs(float(u @ np.array([-m[1], m[0]])))
            if seno < .42: continue                             # se juntan de refilón: ya se tocan a lo largo
            g = q[k]; w = np.array([-m[1], m[0]]); w = w if w @ u > 0 else -w; P = []
            for z in (1, -1):                                   # esquina: cruce del borde de L con el borde de M, y el arco que las une
                A = np.c_[u, -m]; v = np.linalg.solve(A, g + w * hm - (c + n * z * hl)); y = c + n * z * hl + u * v[0]; h = m if m @ n * z > 0 else -m; f = np.linspace(0, 1, 7)[:, None]
                p0, p1 = y + u * radio, y + h * radio; arco = (1 - f) ** 2 * p0 + 2 * f * (1 - f) * (y + (u + h) * radio * .16) + f ** 2 * p1; P.append((arco, y))
            (a0, y0), (a1, y1) = P; o.append((np.vstack([a0, [g + (y0 - g) @ m * m], [g + (y1 - g) @ m * m], a1[::-1]]), DURO[firme(L) if firme(L) == firme(M) else "asfalto"]))
    return o


def retira(L, emp, tope=9.):
    """Los extremos vistos de un camino retroceden hasta donde deja de haber adoquín pintado."""
    from .site import REAL
    s, x, q = _eje(L.p); v = bil(emp, q) > .45; fin = L.fin = list(getattr(L, "fin", (0., 0.))); L.oculto = list(getattr(L, "oculto", ())); n = len(x) - 1; paso = int(tope / .25)
    def libre(i, d):                                           # metros de adoquín desde i en el sentido d
        k = 0
        while k < paso and 0 <= i + d * k <= n and v[i + d * k]: k += 1
        return .25 * k
    a, b = int(fin[0] / .25), n - int(fin[1] / .25)
    if v.all() or a >= b: return
    for i, (c, d) in enumerate(L.oculto): L.oculto[i] = (c - libre(int(c / .25), -1), d + libre(min(int(d / .25) + 1, n), 1))
    fin[0] += libre(a, 1); fin[1] += libre(b, -1)


def visible(L, minimo=2.5):
    """Tramos de la vía que se dibujan: sin puentes, sin lo que tapa una plaza y sin lo que caería sobre otra calzada."""
    p = np.asarray(L.p)[:, :2]; s = _eje(p)[0]; fin = getattr(L, "fin", (0., 0.)); quita = list(getattr(L, "oculto", ())); m = np.asarray(L.cut, bool).copy() if getattr(L, "cut", None) is not None else np.zeros(len(p), bool); tp = getattr(L, "tapada", None)
    if tp is not None and len(tp) == len(m): m |= tp
    quita += [(s[max(a - 1, 0)], s[min(b, len(s) - 1)]) for a, b in runs(m)]; T = [(fin[0], s[-1] - fin[1])]
    for a, b in quita: T = [(u, v) for c, d in T for u, v in ((c, min(d, a)), (max(c, b), d)) if v - u > .01]
    corta = lambda a, b: np.vstack([[np.interp(a, s, p[:, 0]), np.interp(a, s, p[:, 1])], p[(s > a + 1.2) & (s < b - 1.2)], [np.interp(b, s, p[:, 0]), np.interp(b, s, p[:, 1])]])
    return [corta(a, b) for a, b in T if b - a > minimo]


def _aparta(W, vueltas=24):
    """Repaso de lo dibujado: en una horquilla, el cabo de la que sigue de frente aún puede rozar la calzada que se abre a su lado. Retrocede medio metro cada vez, lo justo para no pisarla."""
    for i, j in {(i, j) for i, j, _ in pisadas(W, donde=True)}:
        for _ in range(vueltas):
            B = pisadas(W, donde=True, solo=(i, j))
            if not B: break
            L = W.roads[i]; s, x, q = _eje(L.p); u = float(x[int(np.argmin(np.linalg.norm(q - B[0][2], axis=1)))]); a, b = L.fin[0], float(s[-1]) - L.fin[1]
            if min(u - a, b - u) > 9.: break
            L.fin[0 if u - a <= b - u else 1] += .5


def pisadas(W, tope=1., donde=False, solo=None):
    """Metros de una vía dibujados sobre la calzada de otra de distinto firme: [(vía, sobre, metros, x, z)]. Con donde=True, [(índice de la vía, índice de la otra, punto)]; solo, una pareja."""
    from .site import REAL
    ve = [visible(L) if solo is None or i in solo else [] for i, L in enumerate(W.roads)]; V = [np.vstack([_eje(q, .5)[2] for q in v]) if v else np.zeros((0, 2)) for v in ve]; X = [[_eje(q, .5)[2][[0, -1]] for q in v] for v in ve]; X = [np.vstack(x) if x else np.zeros((0, 2)) for x in X]; bad = []
    for i, L in enumerate(W.roads) if solo is None else [(solo[0], W.roads[solo[0]])]:
        for j, M in enumerate(W.roads) if solo is None else [(solo[1], W.roads[solo[1]])]:
            if j == i or firme(M) == firme(L) or manda(M) < manda(L) or manda(M) == manda(L) and j < i or not len(V[i]) or not len(V[j]) or (V[i].min(0) > V[j].max(0) + 5).any() or (V[j].min(0) > V[i].max(0) + 5).any(): continue
            d, k = cKDTree(V[j]).query(V[i]); m = (d < .8 * REAL[M.kind]) & (np.linalg.norm(V[j][k][:, None] - X[j][None], axis=2).min(1) > 1.6)
            if .5 * m.sum() > tope: bad.append((i, j, V[i][np.nonzero(m)[0][-1]]) if donde else (L.kind, M.kind, round(.5 * float(m.sum()), 1), *V[i][np.nonzero(m)[0][0]].round(1)))
    return bad


def muros_en_calzada(W, aire=.2):
    """Muros, vallas y cancelas que pisan una calzada, o que quedan plantados en mitad del adoquín, con pavimento a los dos lados: [(capa, índice, cuánto)]."""
    from .site import REAL
    from .solid import foot, quad
    from .lots import PORTÓN
    P, T, O, K = _field(W.roads, lambda L: REAL[L.kind]); ok = np.ones(len(O), bool); R = W.roads; D = [(l, i) for l in ("Cercados", "Lindes") for i, e in enumerate(W.items.get(l, [])) if e[8] != "sobre" and e[0][:2] not in ("b_", "t_", "p_")]; Q = [W.items[l][i] for l, i in D]; bad = []
    if not Q: return bad
    for i, L in enumerate(R):                                  # sobre un puente o en un tramo que no se dibuja no hay calzada
        J = np.nonzero(O == i)[0]; v = visible(L); ok[J] = cKDTree(np.vstack([_eje(q, .5)[2] for q in v])).query(P[J])[0] < 1. if v else False
    t = cKDTree(P[ok]); F = [foot(e[0], *e[1:4], e[4]) for e in Q]; C = np.array([quad(f) for f in F]); U = np.concatenate([C, (C + np.roll(C, -1, 1)) / 2], 1); d, j = t.query(U.reshape(-1, 2)); d = (d - K[ok][j]).reshape(len(Q), -1).min(1); [bad.append((*D[i], float(aire - d[i]))) for i in np.nonzero(d < aire)[0]]
    a = (getattr(W, "surf", None) or {}).get("Cobblestone_01_Wave")
    if a is not None:
        f = np.array([q[:6] for q in F]); u = np.where((f[:, 4] > f[:, 5])[:, None], f[:, 2:4], np.c_[-f[:, 3], f[:, 2]]); n = np.c_[-u[:, 1], u[:, 0]] * 2.; v = np.minimum(bil(a.astype(np.float32) / 255, f[:, :2] + n), bil(a.astype(np.float32) / 255, f[:, :2] - n)); V = [(np.asarray(p, np.float32), np.min(p, 0) - 6., np.max(p, 0) + 6.) for p, k in getattr(W, "paved", ()) if k.lstrip("=") == "Cobblestone_01_Wave" and len(p) > 2 and np.isfinite(p).all()]
        def cruza(i):                                          # el patio adoquinado de una casa llega hasta su tapia y la acera de fuera también: eso no es un muro en mitad de la calle. Lo es si un mismo pavimento pasa de un lado al otro
            c, m, l = f[i, :2], n[i] / 2, max(f[i, 4], f[i, 5]); g = min(f[i, 4], f[i, 5]) + .45
            for p, a, b in V:
                if (c > a).all() and (c < b).all() and any(all(cv2.pointPolygonTest(p, tuple(float(x) for x in c + u[i] * l * k + m * g * s), False) >= 0 for s in (-1, 1)) for k in (0., .7, -.7)): return True
            return False
        [bad.append((*D[i], float(v[i]))) for i in np.nonzero(v > .6)[0] if not PORTÓN.search(Q[i][0]) and cruza(i)]          # el portón de un parque sí va sobre su paseo
    return bad


JUEGO = ("swing", "slide", "seesaw", "playground", "sandbox", "carousel")


def roces(W, aire=1.4, fuego=5.):
    """Lo que nadie pondría tan junto: una farola contra un tronco y un columpio al lado de la lumbre. Lista de (falta, capa, índice de lo que cede, x, z, metros)."""
    from .solid import POSTE, TRONCO, box, girth, kind
    A = [(l, i, q, kind(q[0])) for l, Q in W.items.items() for i, q in enumerate(Q)]; out = []
    t = [a for a in A if a[3] == TRONCO]; p = [a for a in A if a[3] == POSTE and box(a[2][0])[4] > 2.2]
    if t and p:
        g = np.array([girth(a[2][0]) * a[2][4] for a in t]); d, k = cKDTree(np.array([a[2][1:3] for a in p], float)).query(np.array([a[2][1:3] for a in t], float))
        out += [("farola contra un tronco", t[i][0], t[i][1], round(t[i][2][1], 1), round(t[i][2][2], 1), round(float(d[i] - g[i]), 2)) for i in np.nonzero(d - g < aire)[0]]
    f = [a for a in A if "fireplace" in a[2][0].lower() or "campfire" in a[2][0].lower()]; j = [a for a in A if any(n in a[2][0].lower() for n in JUEGO)]
    if f and j: d, _ = cKDTree(np.array([a[2][1:3] for a in f], float)).query(np.array([a[2][1:3] for a in j], float)); out += [("juego junto a la lumbre", j[i][0], j[i][1], round(j[i][2][1], 1), round(j[i][2][2], 1), round(float(d[i]), 1)) for i in np.nonzero(d < fuego)[0]]
    return out


def ventila(W):
    """Cede el árbol o el columpio: la farola alumbra su calle y la lumbre tiene ya a su gente alrededor."""
    F = {}
    for k, l, i, *_ in roces(W): F.setdefault(l, set()).add(i)
    for l, I in F.items(): W.items[l] = [q for i, q in enumerate(W.items[l]) if i not in I]
    W.log["roces"] = sum(map(len, F.values()))
