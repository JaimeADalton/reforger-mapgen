"""Aceras: cada tramo, de cruce a cruce, elige su solución según el relieve, los accesos y el tipo de calle.

  acompaña   la losa sigue la rasante de la calzada (paseos, barrios residenciales, pendientes suaves y todo vado de garaje)
  peldaños   losas a nivel con escalones de 10 a 19 cm (casco antiguo y pueblo de montaña, de 2,2° en adelante)
  mixta      losa algo inclinada y peldaño, cuando a nivel saldría un escalón de más de 19 cm
  elevada    andén por encima de la calzada, sobre muro de piedra y con rampa en los dos cabos, solo donde la tierra de las casas llega de verdad a su altura
  rebaje     el cabo que da a un cruce baja casi a ras de calzada, para que el recorrido a pie no se corte

La tierra se amolda a la acera, no al revés: `bench` deja la franja a la cota que ha pedido el plan. Donde dos aceras se acercan a distinta altura, cada una
labra solo la tierra que le cae más cerca; y la losa que aun así quedaría con aire debajo no se pone: la acera se remata antes.

Una acera llega siempre hasta la calle que cruza. Entre dos cruces caben pocas veces losas enteras de cuatro metros: el tramo se ajusta apretando o estirando
un poco todas sus losas a la vez, en vez de dejar el resto sin pavimentar en la esquina, que es donde se ve.

Donde la calle rodea una esquina cerrada, las losas rectas quedarían abiertas en abanico: entre ellas entra la pieza curva de 30°, cuyos extremos casan con los
de sus vecinas."""
import re

import cv2
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from . import tapiz
from .core import CELL, bil, has, near, pf, resample, rng, smooth01, tangents, pega
from .site import bear
from .solid import CERCA, CONTIENE, CURVA, EDIFICIO, LOSA, OBJETO, TRONCO, box, foot, pen, quad, rot

H_ = lambda s: [n for n in s.split() if has(n)]
FAM = {"baldosa": (H_("TilePavement_01_Narrow_4m_A TilePavement_01_Narrow_4m_B TilePavement_01_Narrow_4m_C TilePavement_01_Narrow_4m_D"), "TilePavement_01_Narrow_End_Left", "TilePavement_01_Narrow_End_Right"),
       "asfalto": (H_("AsphaltPavement_01_Narrow_4m_A AsphaltPavement_01_Narrow_4m_B AsphaltPavement_01_Narrow_4m_C AsphaltPavement_01_Narrow_4m_D AsphaltPavement_01_Narrow_4m_E"), "AsphaltPavement_01_Narrow_End_Left", "AsphaltPavement_01_Narrow_End_Right")}
CARA = {"baldosa": .15, "asfalto": .13}          # cota de la cara pisable sobre el origen de la losa, medida con rayos en el motor
CURVO = {"baldosa": "TilePavement_01_Narrow_4m_30", "asfalto": "AsphaltPavement_01_Narrow_4m_30"}; GIRO = 16.
BORDE = {"TilePavement_01_Narrow_4m_30": ((0., -1.18), (1.2, -1.07), (2.4, -.82), (3.5, -.41), (4.44, .11), (3.3, 2.05), (0., 1.16)), "AsphaltPavement_01_Narrow_4m_30": ((0., -1.09), (1., -1.02), (2., -.81), (2.9, -.45), (3.6, -.02), (2.65, 1.7), (0., 1.07))}          # contorno, medido con rayos en el motor
VADO = "TilePavement_01_Narrow_4m_Entry"; LARGO = 4.02; FIRME = {"adoquín": "=Cobblestone_01_Wave", "calle": "=Cobblestone_01_Wave", "asfalto": "=Asphalt_01", "carretera": "=Asphalt_01"}; FINO = .05; PASO = 80; PELDAÑO = (.10, .19); ROMO = .9; ESCALERA = "ConcreteStairs_02_Narrow"
MURO = (H_("StoneRetainingWall_01_8m StoneRetainingWall_01_8m_V2"), H_("StoneRetainingWall_01_4m StoneRetainingWall_01_4m_V2"))
BARRA = H_("PipeRailing_01_3m_Old PipeRailing_01_3m")[:1]
# probabilidad de escalonar y de levantar un andén según el tipo de calle
TIPO = {"paseo": (0., 0.), "casco": (.62, .75), "montaña": (.8, .9), "residencial": (.1, .45)}


class Tramo:
    """Un lado de una calle entre dos interrupciones."""
    __slots__ = ("L", "g", "q", "ix", "i", "ys", "ye", "modo", "nombre", "tipo", "fam", "id", "cabo", "vuelta", "alta", "o", "w", "esc", "p", "s", "P", "cur")


def tipo(W, L, m, g):
    if L.tag == "ribera" or getattr(L, "ribera", False): return "paseo"
    N = min(W.nuclei, key=lambda N: np.linalg.norm(N.get("hub", N["p"]) - m) / N["r"]); d = np.linalg.norm(N.get("hub", N["p"]) - m) / N["r"]
    if N["id"]["papel"] == "serrano" or g > 4.2: return "montaña"
    return "casco" if d < .5 and N["size"] >= 24 or getattr(L, "firme", "") == "adoquín" else "residencial"


def along(L, o):
    t = tangents(L.p); q = L.p + np.c_[t[:, 1], -t[:, 0]] * o; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; s = np.arange(0, d[-1], FINO); return np.c_[np.interp(s, d, q[:, 0]), np.interp(s, d, q[:, 1])], np.interp(s, d, np.arange(len(q)))


def bear_x(v): return float(np.degrees(np.arctan2(-v[1], v[0])))          # giro que lleva el eje x de la pieza a la dirección v


def runs(m):
    d = np.diff(np.r_[0, m.astype(int), 0]); return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def frame(q, i, g, vuelta=False, paso=PASO):
    """Pieza que cubre q[i..i+paso]: origen, rumbo y si su eje x va con la marcha. El bordillo (−z) da siempre a la calzada, salvo en un remate vuelto, que le da su canto recto."""
    fw = (g < 0) != vuelta; p, e = q[i], q[min(i + paso, len(q) - 1)]; v = (e - p) / max(np.linalg.norm(e - p), 1e-6); d = v if fw else -v; return (p if fw else e), bear(np.array([-d[1], d[0]])), fw


def bocacalles(S, L, p, radio=9.):
    """Distancia del punto al borde de la calle pavimentada que cruza (99 si no hay ninguna cerca)."""
    d = [float(np.linalg.norm(M.p - p, axis=1).min()) - S.half(M) for M in S.W.roads if M is not L and M.kind in ("calle", "asfalto", "carretera")]; m = min(d, default=99.); return m if m < radio else 99.


def _fina(S, M):
    """El eje de una calle cada medio metro, buscable, y la caja que lo encierra. Se guarda mientras la calle no cambie: cada acera pregunta por todas las de alrededor."""
    C = S.__dict__.setdefault("_finas", {}); v = C.get(id(M))
    if v is None or v[0] is not M or v[1] is not M.p:
        m = np.linspace(0, 1, max(int(np.linalg.norm(np.diff(M.p, axis=0), axis=1).sum() / .5), 2)); s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(M.p, axis=0), axis=1))]; x = m * s_[-1]; v = C[id(M)] = (M, M.p, M.p.min(0), M.p.max(0), cKDTree(np.c_[np.interp(x, s_, M.p[:, 0]), np.interp(x, s_, M.p[:, 1])]))
    return v


def _ajena(S, L, q, n, w):
    """Distancia de la losa, a lo ancho, al borde de cualquier otra calzada, y qué puntos de la línea quedan delante de una calle en la que un peatón se bajaría."""
    d = np.full(len(q), 99.); k = np.arange(0, len(q), 5); P = [q[k] + n[k] * s for s in (.08 - w / 2, 0., w / 2 - .08)]; cruza = np.zeros(len(q), bool); d5 = np.full(len(k), 99.); c5 = np.zeros(len(k), bool)
    for M in S.W.roads:
        if M is L or M.kind == "sendero" or len(M.p) < 2 or (np.maximum(M.p.min(0) - q[::200], q[::200] - M.p.max(0)).max(1) > 60.).all() or np.abs(M.p[:, None] - q[None, ::200]).max(2).min() > 60.: continue          # una calleja de a pie muere contra la acera: la acera no se corta por ella
        _, _, lo, hi, t = _fina(S, M); h = S.half(M); i = np.nonzero(np.maximum(lo - P[1], P[1] - hi).max(1) - w / 2 - h < d5)[0]          # donde ya hay otra calzada más cerca, esta no cuenta
        if len(i): e = np.min([t.query(p[i])[0] for p in P], 0) - h; d5[i] = np.minimum(d5[i], e); c5[i] |= e < .32
    d = np.interp(np.arange(len(q)), k, d5); cruza[k] = c5; return d, nd.binary_dilation(cruza, iterations=5)


def _hasta_el_cruce(on, cruza, tope=45.):
    """Alarga cada trecho de acera hasta la primera calle que se encuentre a menos de `tope` metros; si no hay ninguna, acaba donde acaba el pueblo."""
    n = int(tope / FINO); o = on.copy()
    for a, b in runs(on):
        c = np.nonzero(cruza[b:b + n])[0]
        if len(c): o[b:b + c[0]] = True
        c = np.nonzero(cruza[max(a - n, 0):a])[0]
        if len(c): o[max(a - n, 0) + c[-1] + 1:a] = True
    return o


def _libre_de(q, n, w, ya_):
    """¿Qué puntos de la línea no pisan una losa ya puesta en otra acera?"""
    o = np.ones(len(q), bool)
    if not len(ya_): return o
    F = np.asarray(ya_); k = np.arange(0, len(q), 4); v = np.ones(len(k), bool); t = cKDTree(F[:, :2])
    for s in (.1 - w / 2, 0., w / 2 - .1):
        p = q[k] + n[k] * s; d, j = t.query(p, k=min(4, len(F))); d, j = d.reshape(len(k), -1), j.reshape(len(k), -1)
        for c in range(j.shape[1]): f = F[j[:, c]]; r = p - f[:, :2]; v &= ~((np.abs((r * f[:, 2:4]).sum(1)) < f[:, 4] + .04) & (np.abs(r[:, 1] * f[:, 2] - r[:, 0] * f[:, 3]) < f[:, 5] + .04))
    return np.repeat(v, 4)[:len(q)]


def _hacia(d, g, grados):
    """La dirección d girada hacia las casas."""
    a = np.radians(grados); return d * np.cos(a) + np.array([d[1], -d[0]]) * g * np.sin(a)


def _doblez(a, b, g):
    """Grados que gira b respecto de a; positivo hacia las casas."""
    return float(np.degrees(np.arctan2((b[0] * a[1] - b[1] * a[0]) * g, a @ b)))


def _sin_picos(q, g, tope=24., radio=1.5):
    """Por dentro de una curva la línea del bordillo se pliega y deja un vértice vivo que ninguna losa rodea. Se redondea hacia las casas; lo que se aparta de la calzada lo cubre la cuña pavimentada."""
    m = int(1.6 / FINO)
    if len(q) < 4 * m: return q
    d = q[m:] - q[:-m]; d /= np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]; a, b = d[:-m], d[m:]; giro = np.degrees(np.arctan2((b[:, 0] * a[:, 1] - b[:, 1] * a[:, 0]) * g, (a * b).sum(1))); pico = np.zeros(len(q)); pico[m:m + len(giro)] = giro > tope
    if not pico.any(): return q
    k = np.clip(nd.gaussian_filter1d(nd.maximum_filter1d(pico, int(4. / FINO)), .8 / FINO), 0, 1)[:, None]; k[:m] = k[-m:] = 0; return q + (nd.gaussian_filter1d(q, radio / FINO, axis=0, mode="nearest") - q) * k


def _pon(q, g, i0, i1, name, curvo, ya_, paso, esc, x, s):
    """Losas en fila desde x, hacia delante (s = 1) o hacia atrás (s = −1), sin salir de [i0, i1]. Devuelve (arranques, largos, curvas, huellas) en el orden de la marcha."""
    I, P, K, F = [], [], [], []; x = float(x); pc, beta = (int(round(CURVA[curvo][0] * esc / FINO)), CURVA[curvo][1]) if curvo else (0, 0.); pr = int(round(paso)); psi = None; cabo = 0.; medio = box(name)[5] * esc
    def rumbo(i, p): a, b = min(max(i, 0), len(q) - 1), min(max(i + p, 0), len(q) - 1); v = q[b] - q[a]; return v / max(np.linalg.norm(v), 1e-9)
    while (x + paso <= i1 + 1) if s > 0 else (x - paso >= i0):
        i = int(round(x)) - (0 if s > 0 else pr); p = pr; c = False
        if curvo and len(I) and ((x + pc + paso <= i1 + 1) if s > 0 else (x - pc - paso >= i0)):
            c = (_doblez(psi, rumbo(int(round(x)) + pc, pr), g) if s > 0 else _doblez(rumbo(int(round(x)) - pc - pr, pr), psi, g)) > GIRO
            if c: p = pc; i = int(round(x)) - (0 if s > 0 else pc)
        d = rumbo(i, p); a, b = (_hacia(d, g, -beta), _hacia(d, g, 30. - beta)) if c else (d, d)          # con qué rumbo empieza y con cuál acaba
        org, yaw, _ = frame(q, i, g, paso=p); f = foot(curvo if c else name, *org, yaw + (beta if c else 0.), esc)
        if len(I) and (c or K[-1]):                            # junta con una pieza curva: sus cantos casan; solo se abre lo que falte de giro
            hueco = max(medio * np.tan(np.radians(abs(_doblez(psi, a, g) if s > 0 else _doblez(b, psi, g)))) - .04, 0.)
            if abs(x - cabo) * FINO < hueco: x += s; continue
        elif len(I) and pen(f, F[-1][None])[0] > .024: x += s; continue          # en curva cada losa se abre lo justo para no montarse en la anterior
        if len(ya_) and (pen(f, np.array(ya_)) > .024).any(): x += s; continue          # y la acera de otra calle puede ocupar ya la esquina
        I.append(i); P.append(p); K.append(c); F.append(f); psi = b if s > 0 else a; x += s * (paso if not c else pc); cabo = x
    return (I, P, K, F) if s > 0 else (I[::-1], P[::-1], K[::-1], F[::-1])


def _reparte(q, g, i0, i1, name, ya_, fijo0, fijo1, curvo=None):
    """Losas de i0 a i1. Devuelve (arranques, largos, curvas, huellas, paso, escala). Si los dos cabos dan a una calle, todas se ajustan a la vez para llegar a ambas; si solo uno, se cuenta desde él."""
    L = i1 - i0; pon = lambda paso, esc, x, s=1: _pon(q, g, i0, i1, name, curvo, ya_, paso, esc, x, s)
    if fijo0 and fijo1 and L > 2 * PASO:
        n = max(int(round(L / PASO)), 2); mejor = None
        for m in (n, n - 1, n + 1):
            if m < 2: continue
            paso = L / m
            for _ in range(7):
                if not .82 * PASO <= paso <= 1.2 * PASO: break
                R = pon(paso, paso / PASO, i0); I = R[0]
                if len(I) >= m:
                    r = i1 - (I[-1] + paso); k = (r, abs(paso / PASO - 1), R, paso)
                    if mejor is None or (max(k[0], 8), k[1]) < (max(mejor[0], 8), mejor[1]): mejor = k
                    if r < 8: break
                    paso += r / m * .9
                else: paso -= max((paso - (i1 - (I[-1] + paso if I else i0))) / m, .4)
            if mejor is not None and mejor[0] < 8: break
        if mejor is not None: return *mejor[2], int(round(mejor[3])), mejor[3] / PASO
    if fijo1 and not fijo0: return *pon(PASO, 1., i1, -1), PASO, 1.                      # se cuenta desde el cruce hacia atrás; lo que sobre queda en el cabo que no da a ninguna calle
    return *pon(PASO, 1., i0 + (0 if fijo0 else max(L - 1, 0) % PASO // 2)), PASO, 1.


def _abiertas(q, g, I, P, K, curvo, tope=20., luz=1.2):
    """Juntas en que dos losas seguidas quedan abiertas por el lado de la calle: posición en la línea."""
    b = CURVA[curvo][1] if curvo in CURVA else 0.; o = []; antes = None
    for i, p, c in zip(I, P, K):
        d = q[min(i + p, len(q) - 1)] - q[i]; d = d / max(np.linalg.norm(d), 1e-9); a, z = (_hacia(d, g, -b), _hacia(d, g, 30. - b)) if c else (d, d)
        if antes is not None and i - antes[0] < luz / FINO and _doblez(antes[1], a, g) > tope: o.append(int(i))
        antes = i + p, z
    return o


def _acompasa(q, g, J, eje, o):
    """Donde el eje de la calle da un quiebro corto, la línea de la acera no lo copia: lo salva con una curva suave por el lado de las casas, y ninguna junta se abre. J: dónde."""
    k = np.zeros(len(q)); s = np.arange(len(q)) * FINO
    for j in J: k = np.maximum(k, 1 - smooth01((np.abs(s - s[j]) - 4.) / 4.))
    k *= smooth01(s / 1.5) * smooth01((s[-1] - s) / 1.5)
    for _ in range(12):
        q = q + (nd.gaussian_filter1d(q, 1.6 / FINO, axis=0, mode="nearest") - q) * k[:, None]; t = tangents(q); n = np.c_[t[:, 1], -t[:, 0]] * g; falta = np.maximum(o - eje.query(q)[0], 0.) * (k > 0); q = q + n * nd.gaussian_filter1d(nd.maximum_filter1d(falta, int(1.5 / FINO)), .5 / FINO)[:, None]
    return q


def _entrega(W, y, q, n, i0, i1, c0, c1, w):
    """La calle que cruza suele ir algo más alta o más baja que la propia: los últimos metros de acera suben o bajan hasta ella, o la calzada taparía la última losa."""
    y = y.copy()
    for i, c, s in ((i0, c0, 1), (i1, c1, -1)):
        if not c: continue
        d = float(np.median(bil(W.H, q[i] + n[i] * (np.array([-.4, 0., .4]) * w)[:, None]))) - y[i]
        if .06 < abs(d) < 1.2: k = np.arange(i0, i1 + 1); y[k] += d * (1 - smooth01(np.abs(k - i) * FINO / min(max(8., 14. * abs(d)), .5 * (i1 - i0) * FINO + 1.)))
    return y


def plan(S):
    W = S.W; r = rng(W.cfg, "aceras"); W.aceras = []; ya_ = []; G = [q for u in S.units for q in u.get("puertas", ())]; gp = np.array([q[0] for q in G]).reshape(-1, 2); gw = np.array([q[1] for q in G]); gb = np.array([q[2] for q in G], bool); log = {}
    for L in W.roads:
        a = getattr(L, "acera", None)
        if a is None or not a.any(): continue
        fam = "baldosa" if r.random() < .5 else "asfalto"; b = box(FAM[fam][0][0]); w = b[5] - b[2]; h = S.half(L); ax = bil(W.H, L.p); k5 = np.arange(len(L.p))
        for g in (1, -1):
            o = h + .06 + w / 2; q, ix = along(L, o * g); q = _sin_picos(q, g); t = tangents(q); out = np.c_[t[:, 1], -t[:, 0]] * g; otra, cruza = _ajena(S, L, q, out, w); eje = cKDTree(resample(L.p, .5)); on = a[np.clip(np.rint(ix).astype(int), 0, len(a) - 1)]; on = _hasta_el_cruce(on & (otra > .32), cruza) & (otra > .32) & (eje.query(q)[0] > o - .3) & (near(W.river_d, q) > 7) & (libre := _libre_de(q, out, w, ya_))
            y = nd.gaussian_filter1d(np.interp(ix, k5, ax), 3.5 / FINO, mode="nearest"); back = nd.gaussian_filter1d(bil(W.H, q + out * (w / 2 + 3.2)) - y, 5. / FINO, mode="nearest"); y0 = y
            todo = list(runs(on))[::-1]
            while todo:
                i0, i1 = todo.pop()
                if i1 - i0 < 2 * PASO + 1: continue
                c0, c1 = cruza[max(i0 - 12, 0):i0 + 2].any() or not libre[max(i0 - 12, 0):i0 + 1].all(), cruza[i1 - 2:i1 + 12].any() or not libre[i1 - 1:i1 + 12].all(); c0, c1 = c0 or not c1 and bocacalles(S, L, q[i0]) < 9, c1 or not c0 and bocacalles(S, L, q[i1 - 1]) < 9; I, P_, cur, Fs, paso, esc = _reparte(q, g, i0, i1, FAM[fam][0][0], ya_, c0, c1, CURVO[fam] if CURVO[fam] in CURVA else None)
                for _ in range(3):
                    if len(I) < 3 or not (J := _abiertas(q, g, I, P_, cur, CURVO[fam])): break
                    q_ = _acompasa(q, g, J, eje, o); R_ = _reparte(q_, g, i0, i1, FAM[fam][0][0], ya_, c0, c1, CURVO[fam] if CURVO[fam] in CURVA else None)
                    if len(R_[0]) < len(I) - 1 or len(_abiertas(q_, g, *R_[:3], CURVO[fam])) > len(J): break
                    q = q_; t = tangents(q); out = np.c_[t[:, 1], -t[:, 0]] * g; I, P_, cur, Fs, paso, esc = R_; log["acompasadas"] = log.get("acompasadas", 0) + 1
                if len(I) >= 3 and (J := _abiertas(q, g, I, P_, cur, CURVO[fam], 22., 4.8)):          # por dentro de una curva muy cerrada no hay losa que doble: la acera acaba antes de la esquina, con su remate, y sigue pasada
                    todo += [(a_, b_) for a_, b_ in ((J[0] + int(2.2 / FINO), i1), (i0, J[0] - int(2.2 / FINO))) if b_ - a_ > 3 * PASO]; log["partidas"] = log.get("partidas", 0) + 1; continue
                if len(I) < 3: continue
                ya_ += Fs; W.losas_plan = np.array([tuple(x)[:6] for x in ya_], float); I = np.array(I); P_ = np.array(P_); cur = np.array(cur, bool); y = _entrega(W, y0, q, out, I[0], min(I[-1] + paso, len(q) - 1), c0, c1, w); T = Tramo(); T.L, T.g, T.q, T.ix, T.fam, T.o, T.w, T.id, T.esc, T.p, T.s = L, g, q, ix, fam, o, w, len(W.aceras), None, paso, esc; T.i = I; T.P = P_; T.cur = cur; F_ = np.minimum(I + P_, len(q) - 1); ya, yb = y[I], y[F_]; n = len(I); sl = (yb - ya) / (P_ * FINO); gr = np.degrees(np.arctan(np.abs(nd.uniform_filter1d(sl, 3, mode="nearest")))); mid = q[I + P_ // 2]
                T.cabo = [bocacalles(S, L, q[k_]) for k_ in (I[0], F_[-1])]; T.vuelta = [W.cfg.remate_recto] * 2          # en todo remate el arco del bordillo sale de la calzada y se va hacia atrás
                T.tipo = tipo(W, L, mid[n // 2], float(np.median(gr))); pe, pa = TIPO[T.tipo]
                vado = np.zeros(n, bool); obra = np.zeros(n, bool)
                if len(gp):
                    D = np.linalg.norm(mid[:, None] - gp[None], axis=2); D = np.where(D < 5.2, D, 99.)
                    for j in np.nonzero(D.min(0) < 90)[0]: 
                        m_ = int(np.argmin(D[:, j]))
                        if gw[j] > 2.6 and not cur[m_]: vado[m_] = True; obra[m_] |= gb[j]          # un portón de obra es grueso: ahí la losa se rebaja entera, sin adoquinar
                fijo = nd.binary_dilation(vado, iterations=1); modo = np.array(["acompaña"] * n, object); ys, ye = ya.copy(), yb.copy()
                # andén elevado: las casas quedan altas y nadie mete el coche
                tras = np.min([[bil(W.H, q[I + k_] + out[I + k_] * (w / 2 + m_)) - y[I + k_] for k_ in (8, paso // 2, paso - 8)] for m_ in (.7, 1.8, 3.2)], (0, 1)); alto = (back[I + paso // 2] > .5) & (tras > .4) & ~fijo & ~nd.binary_dilation(cur); alto[[0, -1]] = False; T.alta = np.zeros(n)
                for s, e in runs(alto):
                    if e - s < 4 or r.random() > pa * (1. if np.median(back[I[s:e]]) > .8 else .6): continue
                    up = float(np.clip(min(.72 * np.median(back[I[s:e] + paso // 2]), np.percentile(tras[s:e], 15) + .1), .42, 1.1)); nr = int(np.ceil(up / .42))
                    if e - s < 2 * nr + 1: continue
                    u = np.minimum(np.minimum(np.arange(e - s + 1), np.arange(e - s + 1)[::-1]) * up / nr, up)          # sube y baja andando: ningún cabo acaba en un escalón
                    ys[s:e] += u[:-1]; ye[s:e] += u[1:]; modo[s:e] = "elevada"; T.alta[s:e] = (u[:-1] + u[1:]) / 2; modo[s:s + nr] = modo[e - nr:e] = "rampa"
                # peldaños: a nivel por grupos, con huella y contrahuella humanas
                if r.random() < pe:
                    for s, e in runs((gr > 2.2) & ~fijo & (modo == "acompaña")):
                        if e - s < 2: continue
                        k = s
                        while k < e:
                            rise = abs(sl[k]) * P_[k] * FINO; m_ = 1 if rise >= PELDAÑO[0] else int(np.clip(np.ceil(PELDAÑO[0] / max(rise, 1e-3)), 1, 4)); m_ = min(m_, e - k); a_, b_ = ys[k], ye[k + m_ - 1]; dy = b_ - a_; keep = np.sign(dy) * min(abs(dy), PELDAÑO[1] - .02); rest = dy - keep; lo = a_ + (keep if dy > 0 else 0.)          # la losa queda a la cota alta del grupo: el bordillo nunca se hunde
                            yy = lo + rest * np.arange(m_ + 1) / m_; ys[k:k + m_], ye[k:k + m_] = yy[:-1], yy[1:]; modo[k:k + m_] = "peldaños" if abs(rest) < .02 else "mixta"; k += m_
                for k in np.nonzero(vado & obra)[0]:           # vado rebajado: la losa baja y las vecinas hacen de rampa
                    ys[k] -= .105; ye[k] -= .105; modo[k] = "vado"
                    if k and T.alta[k - 1] == 0 and modo[k - 1] in ("acompaña", "vado", "rampa"): ye[k - 1] = ys[k]; modo[k - 1] = "vado" if vado[k - 1] else "rampa"
                    if k < n - 1 and T.alta[k + 1] == 0 and modo[k + 1] in ("acompaña", "vado", "rampa"): ys[k + 1] = ye[k]; modo[k + 1] = "vado" if vado[k + 1] else "rampa"
                # rebaje en los cabos que dan a un cruce
                for e_, arr, sg in ((0, ys, 1), (n - 1, ye, -1)):
                    if modo[e_] == "acompaña" and r.random() < {"paseo": .95, "casco": .6, "montaña": .4, "residencial": .85}[T.tipo]: arr[e_] -= .105; modo[e_] = "rebaje"
                for k in range(n - 1):                         # ninguna junta queda con un resalte que no sea un peldaño o el canto de un andén
                    if not justa(ys[k + 1] - ye[k], modo[k], modo[k + 1], .03): ye[k] = ys[k + 1] = (ye[k] + ys[k + 1]) / 2
                T.ys, T.ye, T.modo = ys, ye, modo; fam_ = FAM[fam]; T.nombre = []
                for k in range(n):
                    fw = g < 0; nm = str(fam_[0][int(r.integers(len(fam_[0])))])
                    if vado[k] and not obra[k] and has(VADO): nm = VADO; modo[k] = "vado"
                    elif k in (0, n - 1): nm = fam_[1] if ((k == 0) == fw) != T.vuelta[int(k > 0)] else fam_[2]; nm = nm if has(nm) else str(fam_[0][0])          # remate redondeado
                    if cur[k]: nm = CURVO[fam]
                    T.nombre.append(nm)
                W.aceras.append(T)
                for x in modo: log[x] = log.get(x, 0) + 1
    W.log["aceras"] = {"tramos": len(W.aceras), **log, "tipos": {k: sum(T.tipo == k for T in W.aceras) for k in TIPO}}


def bajo_casa(W, P, m=.4):
    """¿Qué puntos caen bajo un edificio o a menos de m de él?"""
    o = np.zeros(len(P), bool); c = P.mean(0); r = float(np.linalg.norm(P - c, axis=1).max(initial=0.))
    for b in W.buildings:
        f = b["f"]; v = P - f[:2]
        if np.hypot(*(np.asarray(f[:2]) - c)) < r + np.hypot(f[4], f[5]) + m: o |= (np.abs(v @ f[2:4]) < f[4] + m) & (np.abs(v @ np.array([-f[3], f[2]])) < f[5] + m)
    return o


def bench(S):
    """La franja de cada acera se lleva a su cota; por detrás el terreno entrega con suavidad. Bajo un andén, la calzada no se toca."""
    W = S.W; todo = [np.c_[T.q[T.i[0]:T.i[-1] + T.p + 1:PASO // 4], np.full(len(range(T.i[0], min(T.i[-1] + T.p + 1, len(T.q)), PASO // 4)), k)] for k, T in enumerate(W.aceras)]; todo = np.vstack(todo) if todo else np.zeros((0, 3)); arbol = cKDTree(todo[:, :2]) if len(todo) else None; via = _calzadas(W)
    for k_, T in enumerate(W.aceras):
        n = len(T.i); jq = np.concatenate([T.q[np.minimum(np.rint(T.i[k] + np.linspace(0, T.P[k], 5)).astype(int), len(T.q) - 1)] for k in range(n)]); jy = np.concatenate([np.linspace(T.ys[k], T.ye[k], 5) for k in range(n)]); lin = np.concatenate([np.full(5, T.alta[k] > .3) for k in range(n)]); h = S.half(T.L); R = T.w / 2 + 5.6
        jy = nd.minimum_filter1d(jy, 3)          # la rejilla es de 2 m: junto a un peldaño la tierra va a la cota del bajo o taparía la losa
        lo = np.maximum(((jq.min(0) - R) / CELL).astype(int), 0); hi = np.minimum(((jq.max(0) + R) / CELL).astype(int) + 2, W.n); w = (slice(lo[1], hi[1]), slice(lo[0], hi[0])); Z, X = np.mgrid[w]; P = np.c_[X.ravel(), Z.ravel()] * CELL
        d, j = cKDTree(jq).query(P, k=3, distance_upper_bound=R); ok = np.isfinite(d[:, 0]); d, j = np.where(np.isfinite(d), d, 1e6), np.where(np.isfinite(d), j, 0); g = 1 / (d + .3) ** 2; ref = np.minimum((jy[j] * g).sum(1) / g.sum(1), jy[j].min(1)) + .02; e = np.full(len(P), 99.); e[ok] = via(P[ok])          # distancia al borde de cualquier calzada; una calleja de a pie sube hasta la acera
        dv, jv = arbol.query(P, k=1); vecina = (todo[jv, 2] != k_) & (dv < d[:, 0] - .05) & (d[:, 0] > T.w / 2 + .9); f_ = np.where(vecina, 0., 1.)          # aquí manda la acera de al lado
        old = W.H[w].ravel(); alt = lin[j[:, 0]]; f = (1 - smooth01((d[:, 0] - T.w / 2 - .7) / 3.6)) * ok * f_; f[(e < -.4) | alt & (e < 1.9) & (ref > old)] = 0;          # junto a un andén no se rellena, pero la tierra del lado de las casas sí se rebaja: si no, taparía la losa
        expl = S.pad[w].ravel(); f[(expl & (d[:, 0] > T.w / 2 + .5)) | (W.river_d[w].ravel() < 8) | (near(W.keep_d, P) < .5)] = 0          # la explanada de la casa manda hasta la acera, no debajo de ella
        borde_ = ((d[:, 0] < T.w / 2 + 1.7) & (ref > old) | (d[:, 0] < T.w / 2 + 1.) & (ref < old)) & (e > (1.9 if alt.any() else .2)) & (f_ > 0) & (W.river_d[w].ravel() > 4); borde_[borde_] = ~bajo_casa(W, P[borde_]) if borde_.any() else False; f[borde_] = 1.          # el canto de la losa siempre descansa en tierra, también junto a una explanada más baja
        ref = np.where(expl & ~borde_, np.minimum(ref, old), ref); pega(W, w, old + (np.clip(ref, old - 2.2, old + 2.2) - old) * f, "acera")


def aire(W, T):
    """Hueco más hondo que quedaría bajo el canto de cada losa por el lado de las casas y, si no es andén, también por el de la calle."""
    t = tangents(T.q); out = np.c_[t[:, 1], -t[:, 0]] * T.g; k = np.linspace(.05, .95, 5); I = np.minimum(T.i[:, None] + np.rint(k * T.P[:, None]).astype(int), len(T.q) - 1); y = T.ys[:, None] + (T.ye - T.ys)[:, None] * k - .15; h = lambda s: (y - bil(W.H, (T.q[I] + out[I] * s).reshape(-1, 2)).reshape(I.shape)).max(1)
    return np.maximum(h(T.w / 2 - .06), np.where(T.alta > .05, -9., h(.06 - T.w / 2)))


def calza(S, T, via=None, tope=.6):
    """Cierra con tierra la rendija que quede bajo el canto de las casas (junto a un peldaño, o donde otra obra rebajó el suelo después), sin asomar sobre la losa."""
    W = S.W; k = np.linspace(.05, .95, 7); t = tangents(T.q); out = np.c_[t[:, 1], -t[:, 0]] * T.g; I = np.minimum(T.i[:, None] + np.rint(k * T.P[:, None]).astype(int), len(T.q) - 1).ravel(); y = (T.ys[:, None] + (T.ye - T.ys)[:, None] * k).ravel() - .15; P = T.q[I] + out[I] * (T.w / 2 - .06); g = y - bil(W.H, P); m = (g > .05) & (g < tope)
    if not m.any(): return 0
    P, y = P[m], y[m]; a = np.maximum((P.min(0) / CELL).astype(int) - 2, 0); b = np.minimum((P.max(0) / CELL).astype(int) + 4, W.n); w = (slice(a[1], b[1]), slice(a[0], b[0])); Z, X = np.mgrid[w]; C = np.c_[X.ravel(), Z.ravel()] * CELL; d, j = cKDTree(P).query(C); H = W.H[w].ravel().copy(); e = (via or _calzadas(W))(C); z = (d < CELL * 1.42) & (e > .2) & (H < y[j] + .05); z[z] = ~bajo_casa(W, C[z]) if z.any() else False
    H[z] = (y[j] + .05)[z]; pega(W, w, H, "calce"); return int(m.sum())


def _calzadas(W):
    """Distancia exacta de cada punto al borde de la calzada más cercana. La malla de 2 m se equivoca en decímetros justo en las esquinas, que es donde acaba una acera."""
    A = {}
    for L in W.roads:
        if L.kind != "sendero" and len(L.p) > 1: A.setdefault(round(W.site.half(L), 3), []).append(resample(L.p, .25))
    A = {h: cKDTree(np.vstack(v)) for h, v in A.items()}; return lambda P: np.min([t.query(P)[0] - h for h, t in A.items()], 0) if A else np.full(len(P), 99.)


def _asoma(via, f, fw, punta=0):
    """Lo que la losa deja libre hasta la calzada; negativo si la pisa. En un remate, la esquina del bordillo es redonda: ahí no hay losa."""
    u, v = f[2:4], np.array([-f[3], f[2]]); a, b = f[4], f[5]; P = [(i * a, j * b) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    if punta: s = punta * (1 if fw else -1); P.remove((s * a, -b)); P += [(s * (a - ROMO), -b), (s * (a - ROMO * .3), -b + ROMO * .3), (s * a, -b + ROMO)]
    P = np.array(P); return float(via(f[:2] + P[:, :1] * u + P[:, 1:] * v).min())


def _libra(via, T, k, name, org, yaw, fw):
    """Lo que deja libre la losa k del tramo, recta o curva, puesta en org con el rumbo de su cuerda."""
    if name in CURVA: return float(via(org + np.array(BORDE[name]) * T.s @ rot(yaw + CURVA[name][1]).T).min())
    return _asoma(via, foot(name, *org, yaw, T.s), fw, (k == len(T.i) - 1) - (k == 0))


def _corre(via, T, k, name, org, yaw, fw):
    """En una curva cerrada la losa recta muerde la calzada por el centro o por una esquina: se aparta esos centímetros, no se quita."""
    d = _libra(via, T, k, name, org, yaw, fw); a = np.radians(yaw); return np.array([np.sin(a), np.cos(a)]) * (min(-.03 - d, .34) if d < -.1 else 0.)


def lay(S):
    """Coloca las losas del plan a su cota exacta, y con ellas muros, escaleras y barandas de los andenes."""
    from .lots import follow
    W, r = S.W, S.r; W.walks = []; W.juntas = []; W.losas = set(); miss = 0; via = _calzadas(W)
    for T in W.aceras:
        last = None; lisa = FAM[T.fam][0][0]; cabe = []; vuelta = {}
        if T.fam != "paseo": W.log["aceras"]["árboles_fuera"] = W.log["aceras"].get("árboles_fuera", 0) + _tala(S, [foot(lisa, *o_, y_, T.s) for i, P_ in zip(T.i, T.P) for o_, y_, _ in [frame(T.q, i, T.g, paso=P_)]])
        for k, i in enumerate(T.i): org, yaw, fw = frame(T.q, i, T.g, paso=T.P[k]); nm = CURVO[T.fam] if T.cur[k] else lisa; org = org + _corre(via, T, k, nm, org, yaw, fw); f = S.ok(nm, *org, yaw + (CURVA[nm][1] if T.cur[k] else 0.), T.s, road=None); f = f if f is not None and _libra(via, T, k, nm, org, yaw, fw) >= -.13 else None; cabe.append(f is not None and not len(S.sol.hits(f, (LOSA,), None, .03)))
        cabe = np.array(cabe); calza(S, T, via); hondo = aire(W, T) > .25
        for s, e in runs(T.alta > .1):                         # un andén se pone entero o no se pone
            if not cabe[s:e].all() or hondo[s:e].any(): T.ys[s:e] = bil(W.H, T.q[T.i[s:e]]); T.ye[s:e] = bil(W.H, T.q[np.minimum(T.i[s:e] + T.P[s:e], len(T.q) - 1)]); cabe[s:e] = False; T.alta[s:e] = 0.; W.log["aceras"]["andenes_fuera"] = W.log["aceras"].get("andenes_fuera", 0) + 1
        cabe &= ~hondo; W.log["aceras"]["al_aire"] = W.log["aceras"].get("al_aire", 0) + int(hondo.sum())
        for s, e in runs(cabe):                                # donde un poste o un muro corta la acera, cada trozo se remata; un trozo de una o dos losas no es una acera
            while s < e and T.cur[s]: cabe[s] = False; s += 1          # ninguna acera empieza ni acaba en una pieza curva: no tiene remate
            while s < e and T.cur[e - 1]: cabe[e - 1] = False; e -= 1
            if e - s < 3 and not (T.alta[s:e] > .1).any(): cabe[s:e] = False; continue
            for k in (s, e - 1):
                if T.nombre[k] == VADO or e - s < 2: continue
                vuelta[k] = W.cfg.remate_recto; nm = FAM[T.fam][1 if ((k == s) == (T.g < 0)) != vuelta[k] else 2]; T.nombre[k] = nm if has(nm) else str(lisa)
        for k, i in enumerate(T.i):
            if not cabe[k]: miss += 1; last = None; continue
            n = T.nombre[k]; org, yaw, fw = frame(T.q, i, T.g, "_End_" in n and vuelta.get(k, False), T.P[k]); org = org + _corre(via, T, k, n if T.cur[k] else lisa, *frame(T.q, i, T.g, paso=T.P[k])); beta = CURVA[n][1] if T.cur[k] else 0.; yaw += beta; ini = k == 0 or not cabe[k - 1]
            if "_End_" in n: b = box(n); org = org + rot(yaw)[:, 0] * ((LARGO - b[3] - .035) if ini == fw else .035 - b[0]) * T.s          # el remate se arrima a su losa: su malla empieza un palmo más adentro
            f = S.ok(FAM["baldosa"][0][0] if n == VADO else n, *org, yaw, T.s, road=None)
            if f is None and n == VADO: n = T.nombre[k] = str(lisa); f = S.ok(n, *org, yaw, T.s, road=None)          # donde no cabe el vado, una losa corriente
            if f is not None and n == VADO:                    # la losa del vado sobresale por detrás: ese fondo también es suyo
                b = box(n); c_ = np.radians(yaw); f2 = foot(FAM["baldosa"][0][0], *org, yaw, T.s); f2[:2] += np.array([np.sin(c_), np.cos(c_)]) * (b[5] * T.s - f2[5] - (f2[:2] - org) @ np.array([np.sin(c_), np.cos(c_)])) ; f2[5] += .02
                if len(S.sol.hits(f2, (CERCA, EDIFICIO, OBJETO), None, .02)) or len(S.sol.hits(f2, (LOSA,), None, .03)): n = T.nombre[k] = str(lisa); f = foot(n, *org, yaw, T.s)
                else: f = f2
            if f is None or len(S.sol.hits(f, (LOSA,), None, .03)): miss += 1; last = None; continue
            y0, y1 = (T.ys[k], T.ye[k]) if fw else (T.ye[k], T.ys[k]); m_ = (y1 - y0) / (T.P[k] * FINO if beta else LARGO * T.s); W.add("Aceras", n, *org, yaw, float(T.s), dy=float(y0 - bil(W.H, org)[0]), pitch=float(np.degrees(np.arctan(m_ * np.sin(np.radians(beta))))), roll=float(-np.degrees(np.arctan(m_ * np.cos(np.radians(beta))))), tag=f"a{T.id}:{T.modo[k]}"); S.sol.add(f, LOSA); W.walks.append((*T.q[i + T.p // 2], yaw)); W.losas.add((T.id, k))
            if last is not None: W.juntas.append((T.id, k, float(T.ys[k] - last[0]), last[1], T.modo[k], *T.q[i]))
            last = (T.ye[k], T.modo[k])
        for s, e in runs(T.alta > .1):                         # el andén: muro bajo la losa, a ras de calzada, y baranda si pasa de 70 cm
            t = tangents(T.q); inn = -np.c_[t[:, 1], -t[:, 0]] * T.g; a, b = T.i[s], min(T.i[e - 1] + T.p, len(T.q) - 1); ln = T.q[a:b + 1] + inn[a:b + 1] * (T.w / 2 - .86); sy = np.concatenate([np.linspace(T.ys[k], T.ye[k], PASO + 1)[:PASO] for k in range(s, e)] + [[T.ye[e - 1]]]); u = np.linspace(0, 1, len(ln)) * np.linalg.norm(np.diff(ln, axis=0), axis=1).sum(); U = np.linspace(0, u[-1], len(sy)); top = lambda x: float(np.interp(x, U, sy)) - .165
            hb = box(MURO[1][0])[4]; hechos = follow(S, ln, MURO[1], "Contención", pitch=3.9, base=lambda x: top(x) - hb - .005, road=None, sigue=True, up=lambda p: inn[np.argmin(((T.q - p) ** 2).sum(1))])
            hasta = u[-1]; pm = box(MURO[1][0])                # el resto que no llega a una pieza: el último paño se retranquea y tapa el hueco
            if MURO[1] and hasta > 3.9 and hasta - (max(hechos) + 1.95 if hechos else 0.) > .5:
                P2 = lambda x: np.array([np.interp(x, u, ln[:, 0]), np.interp(x, u, ln[:, 1])]); a_, b_ = P2(hasta - 3.95), P2(hasta); v = (b_ - a_) / max(np.linalg.norm(b_ - a_), 1e-6); z = np.array([-v[1], v[0]]); fu = inn[b]
                if z @ fu < 0: v, a_ = -v, b_
                p_ = a_ - v * pm[0] - fu * .02; g_ = (top(hasta) - top(hasta - 3.95)) / 3.95; sg_ = np.sign(v @ (P2(hasta) - P2(hasta - 3.95)))
                if not len(S.sol.hits(foot(MURO[1][0], *p_, bear_x(v)), (EDIFICIO,))): W.add("Contención", MURO[1][0], *p_, bear_x(v), 1., dy=float((top(hasta - 3.95) if sg_ > 0 else top(hasta)) - hb - .005 - bil(W.H, p_)[0]), roll=float(-np.degrees(np.arctan(g_ * sg_))), tag="sobre")
            if T.alta[s:e].max() > .7 and BARRA: edge = T.q[a:b + 1] + inn[a:b + 1] * (T.w / 2 - .34); follow(S, edge, BARRA, "Contención", base=lambda x: top(x) + .165 + CARA[T.fam] - .02, road=None, sigue=True)
        for k, up, sg in T.esc or ():
            i = T.i[k - 1] + T.p if sg > 0 else T.i[k]; i = min(i, len(T.q) - 2); v = (T.q[min(i + PASO // 4, len(T.q) - 1)] - T.q[max(i - PASO // 4, 0)]); v = v / max(np.linalg.norm(v), 1e-6) * sg; b = box(ESCALERA); y = bear(v)          # baja hacia +z
            c = T.q[i] - v * .3; top = (T.ye[k - 1] if sg > 0 else T.ys[k]) + CARA[T.fam] - .008; W.add("Contención", ESCALERA, *c, y, 1., dy=float(top - bil(W.H, c)[0]), tag="sobre")
    W.log["aceras"]["huecos"] = miss
    ends = [(T.id, T.L, T.q[j]) for T in W.aceras for j in (T.i[0], min(T.i[-1] + T.p, len(T.q) - 1))]          # la esquina entre dos aceras se pisa: queda el paso marcado en el suelo
    for a in range(len(ends)):
        for b in range(a):
            p, q = ends[a][2], ends[b][2]; d = np.linalg.norm(p - q)
            if ends[a][0] != ends[b][0] and .5 < d < 9 and bil(S.edge, p + (q - p) * np.linspace(.1, .9, 7)[:, None]).min() > .3: W.wear.append((p, q, 1.7)); W.log["aceras"]["esquinas"] = W.log["aceras"].get("esquinas", 0) + 1


def justa(d, m0, m1, tol=.045):
    """¿Tiene explicación constructiva el resalte d entre dos losas de estos tipos?"""
    a = abs(d); return a <= tol or bool({"peldaños", "mixta"} & {m0, m1}) and a <= PELDAÑO[1] + .022


def _recta(q):
    """La losa recta equivalente a una pieza curva."""
    if q[0] not in CURVA: return q
    b = CURVA[q[0]][1]; n = next(FAM[k][0][0] for k, v in CURVO.items() if v == q[0]); return (n, q[1], q[2], q[3] - b, q[4], q[5], 0., float(np.degrees(np.arctan(np.tan(np.radians(q[7])) / np.cos(np.radians(b))))), *q[8:])


def _tala(S, F):
    """Los árboles que ya estaban donde va una losa: se quitan, que la acera es de todos."""
    W, sol = S.W, S.sol; A = W.items.get("Árboles")
    if not F or not A: return 0
    K = {int(i) for f in F for i in sol.hits(f, (TRONCO,), None, .012)}
    if not K: return 0
    P = np.array([sol.B[i][:2] for i in K]); d, _ = cKDTree(P).query(np.array([q[1:3] for q in A], float), distance_upper_bound=.3); n = len(A); A[:] = [q for q, x in zip(A, d) if x > .3]
    for i in K: sol.drop(i)
    return n - len(A)


def sin_moverse(W, obra):
    """Hace una obra en el suelo sin que las losas de una acera, ni la obra de un muelle, suban ni bajen con él."""
    A = [(Q, P, bil(W.H, P)) for l in ("Aceras", "Muelle") for Q in [W.items.get(l, [])] if len(Q) for P in [np.array([q[1:3] for q in Q], float)]]; o = obra()
    for Q, P, a in A:
        d = a - bil(W.H, P)
        for i in np.nonzero(np.abs(d) > 1e-3)[0]: Q[i] = (*Q[i][:5], Q[i][5] + float(d[i]), *Q[i][6:])
    return o


def destapa(W):
    """Rebaja la tierra que ha quedado por encima de una losa, sin tocar el pie de las casas."""
    n = 0
    for i, _ in enterradas(W):
        q = _recta(W.items["Aceras"][i]); f = foot(q[0], *q[1:5]); c = f[:2]; y = float(bil(W.H, np.array([q[1:3]]))[0]) + q[5]; a = np.maximum(((c - 14.) / CELL).astype(int), 0); w = (slice(a[1], min(a[1] + 15, W.n)), slice(a[0], min(a[0] + 15, W.n))); z, x = np.mgrid[w]; X = np.stack([x * CELL - c[0], z * CELL - c[1]], -1); u = np.asarray(f[2:4]); s = X @ u; t = X @ np.array([-u[1], u[0]])
        D = np.hypot(np.maximum(np.abs(s) - f[4], 0.), np.maximum(np.abs(t) - f[5], 0.)); e = np.array([np.cos(np.radians(q[3])), -np.sin(np.radians(q[3]))]); T = y - np.tan(np.radians(q[7])) * np.clip(X @ e, -f[4], 2 * f[4]) + .02 + np.maximum(D - 1.6, 0.) * .75; M = (W.H[w] > T) & (D < 9.)
        for b in W.buildings:
            if np.hypot(b["x"] - c[0], b["z"] - c[1]) >= 45.: continue
            huella = cv2.fillPoly(np.zeros(M.shape, np.uint8), [np.rint(quad(b["f"]) / CELL - a).astype(np.int32)], 1)
            if huella.any():
                M &= cv2.distanceTransform(1 - huella, cv2.DIST_L2, 5) > 1.5 / CELL
        if M.any(): H = W.H[w].copy(); H[M] = T[M]; sin_moverse(W, lambda: pega(W, w, H, "remate de acera")); n += 1
    for i, g in en_vilo(W):
        q = W.items["Aceras"][i]
        if g < .3 and "_End_" in q[0]: W.items["Aceras"][i] = (*q[:5], q[5] - (g - .17), *q[6:]); n += 1
    return n


def enterradas(W, tope=.3):
    """Losas de acera con más de `tope` de su cara tapada por la tierra: índice en la capa y parte tapada."""
    I = [i for i, q in enumerate(W.items.get("Aceras", [])) if "Pavement" in q[0]]
    if not I: return []
    Q = [_recta(W.items["Aceras"][i]) for i in I]; B = np.array([pf(q[0])["bb"] for q in Q]); R = np.array([q[1:8] for q in Q], float); a, p, r = (np.radians(R[:, j]) for j in (2, 5, 6)); y = bil(W.H, R[:, :2]) + R[:, 4]; T = []
    for u in np.linspace(.08, .92, 6):
        for w in np.linspace(.15, .85, 4):
            X, Y, Z = B[:, 0] + (B[:, 3] - B[:, 0]) * u, B[:, 4], B[:, 2] + (B[:, 5] - B[:, 2]) * w; x, h = X * np.cos(r) + Y * np.sin(r), Y * np.cos(r) - X * np.sin(r); h, z = h * np.cos(p) + Z * np.sin(p), Z * np.cos(p) - h * np.sin(p)
            T.append(bil(W.H, R[:, :2] + np.c_[x * np.cos(a) + z * np.sin(a), z * np.cos(a) - x * np.sin(a)]) - y - h > .03)
    f = np.mean(T, 0); return [(I[k], float(f[k])) for k in np.nonzero(f > tope)[0]]


def en_vilo(W, tope=.2):
    """Losas con aire debajo del canto: (índice en la capa, hueco). El canto de un andén que da a la calle lo cierra su muro."""
    Q = [_recta(q) for q in W.items.get("Aceras", [])]; I = [i for i, q in enumerate(Q) if "Pavement" in q[0]]
    if not I: return []
    M = np.array([q[1:3] for q in W.items.get("Contención", ()) if CONTIENE.search(q[0])], float).reshape(-1, 2); t = cKDTree(M) if len(M) else None; B = np.array([box(Q[i][0]) for i in I]); R = np.array([Q[i][1:8] for i in I], float); a = np.radians(R[:, 2]); u = np.c_[np.cos(a), -np.sin(a)]; v = np.c_[-u[:, 1], u[:, 0]]; v = np.where(((v * np.c_[np.sin(a), np.cos(a)]).sum(1) < 0)[:, None], -v, v); m = np.tan(np.radians(-R[:, 6])); y = bil(W.H, R[:, :2]) + R[:, 4] + B[:, 1]; o = {}
    zocalo = {}
    for q in W.items.get("Contención", ()):
        if "Pavement" in q[0]: k = (q[0], round(float(q[1]), 2), round(float(q[2]), 2)); zocalo[k] = min(zocalo.get(k, 9.), float(q[5]))
    bajo = np.array([max(0., float(q[5]) - zocalo.get((q[0], round(float(q[1]), 2), round(float(q[2]), 2)), 9.)) for q in (W.items["Aceras"][i] for i in I)])
    for z, calle in ((B[:, 5] - .08, False), (B[:, 2] + .08, True)):
        g = np.max([y + m * x - bil(W.H, R[:, :2] + u * x[:, None] + v * z[:, None]) for f in np.linspace(.06, .94, 6) for x in (B[:, 0] + (B[:, 3] - B[:, 0]) * f,)], 0) - bajo
        for k in np.nonzero(g > tope)[0]:
            if calle and re.search("elevada|rampa", Q[I[k]][8]) and t is not None and t.query(R[k, :2] + u[k] * 2)[0] < 4.5: continue
            o[I[k]] = max(o.get(I[k], 0.), float(g[k]))
    return sorted(o.items())


def apoya(W, vueltas=2):
    """Vuelve a dar suelo a la losa que otra obra dejó con el canto al aire: se rellena bajo ella hasta su cara de abajo y, hacia fuera, cae en talud. Ni la calzada, ni la acera de al lado, ni el pie de una casa suben. Devuelve cuántas quedan apoyadas."""
    n0 = None; via = None
    for _ in range(vueltas):
        V = en_vilo(W); n0 = len(V) if n0 is None else n0
        if not V: break
        via = via or _calzadas(W); Q = [_recta(q) for q in W.items["Aceras"]]; C = np.array([q[1:3] for q in Q], float)
        for i, _ in V:
            c = C[i]; a = np.maximum(((c - 12.) / CELL).astype(int), 0); w = (slice(a[1], min(a[1] + 13, W.n)), slice(a[0], min(a[0] + 13, W.n))); z, x = np.mgrid[w]; P = np.stack([x, z], -1) * CELL; T = np.full(x.shape, -1e9); techo = np.full(x.shape, 1e9)
            for j in np.nonzero(np.abs(C - c).max(1) < 15.)[0]:
                q = Q[j]; f = foot(q[0], *q[1:5]); X = P - f[:2]; u = np.asarray(f[2:4]); D = np.hypot(np.maximum(np.abs(X @ u) - f[4], 0.), np.maximum(np.abs(X @ np.array([-u[1], u[0]])) - f[5], 0.)); r = P - np.array(q[1:3]); e = np.array([np.cos(np.radians(q[3])), -np.sin(np.radians(q[3]))]); y = float(bil(W.H, C[None, j])[0]) + q[5] - np.tan(np.radians(q[7])) * np.clip(r @ e, -f[4], 2 * f[4])
                if j == i: T = np.where(D < 5., y - .06 - np.maximum(D - 1.5, 0.) * .7, T)
                techo = np.where(D < 1.5, np.minimum(techo, y - .02), techo)
            T = np.minimum(T, techo); e = via(P.reshape(-1, 2)).reshape(x.shape); H = W.H[w]; M = (T > H) & (T > -1e8) & (T - H < 2.5) & (e > .2) & (W.river_d[w] > 4.)
            if M.any(): M[M] = ~bajo_casa(W, P[M])
            if M.any(): H = H.copy(); H[M] = T[M]; sin_moverse(W, lambda: pega(W, w, H, "calce"))
    for i, g in en_vilo(W) if n0 else ():                      # entre dos aceras a distinta altura no hay sitio para un talud: la de arriba se levanta sobre un zócalo de sus mismas losas, como un bordillo doble
        q = W.items["Aceras"][i]; h = -float(box(q[0])[1]) - .01
        if g < .9 and h > .05: W.items.setdefault("Contención", []).extend((*q[:5], q[5] - h * k, *q[6:8], "sobre") for k in range(1, int(np.ceil((g - .05) / h)) + 1))
    return n0 - len(en_vilo(W)) if n0 else 0


def sueltas(W):
    """Remates sin ninguna losa que rematar."""
    Q = W.items.get("Aceras", []); E = [i for i, q in enumerate(Q) if "_End_" in q[0]]
    if not E: return []
    C = np.array([np.array(q[1:3]) + rot(q[3])[:, 0] * 2 * q[4] for q in map(_recta, Q)]); t = cKDTree(C); return [i for i in E if t.query(C[i], 2)[0][1] > 4.9]


def vueltos(W):
    """Remates con el arco del lado contrario al que toca: índice en la capa y distancia de la losa al eje de la calle."""
    o = []; suya = {T.id: T.L for T in getattr(W, "aceras", ())}
    for i, q in enumerate(W.items.get("Aceras", [])):
        if "_End_" not in q[0]: continue
        L = suya.get(int(q[8][1:].split(":")[0]))
        if L is None: continue
        R = rot(q[3]); m = np.array(q[1:3]) + 2 * R[:, 0]; d = np.linalg.norm(L.p - m, axis=1); j = int(d.argmin())
        if ((L.p[j] - m) @ R[:, 1] > 0) != W.cfg.remate_recto: o.append((i, float(d[j])))          # hacia dónde mira el canto recto (+z)
    return o


def cuñas(W):
    """Lo que queda entre el arco de cada remate y la calzada se pavimenta como la calle: [(polígono, material)]. Sin esto, la acera parece suelta."""
    o = []; suya = {T.id: T.L for T in getattr(W, "aceras", ())}
    if W.cfg.remate_recto: return o
    for q in W.items.get("Aceras", []):
        L = suya.get(int(q[8][1:].split(":")[0])) if "_End_" in q[0] else None; m_ = FIRME.get(getattr(L, "firme", "") or getattr(L, "kind", "")) if L is not None else None
        if m_ is None: continue
        b = box(q[0]); R = rot(q[3]); p = np.array(q[1:3]); e = b[3] if "Right" in q[0] else b[0]; s = 1. if "Right" in q[0] else -1.          # el cabo libre: x alto en la pieza derecha, x bajo en la izquierda
        o.append((np.array([p + R @ np.array(c) * q[4] for c in ((e - s * 3.2, b[2] - .5), (e + s * .7, b[2] - .5), (e + s * .7, b[5] - .9), (e - s * .6, b[5] - .9))]), m_))
    via = _calzadas(W) if suya else None
    for q in W.items.get("Aceras", []) if suya else ():        # donde la acera se aparta de la calzada para rodear una curva asomaba una franja de tierra
        L = suya.get(int(q[8][1:].split(":")[0])) if re.match(r"a\d+:", str(q[8])) and "_End_" not in q[0] and "_Entry" not in q[0] else None; m_ = FIRME.get(getattr(L, "firme", "") or getattr(L, "kind", "")) if L is not None else None
        if m_ is None: continue
        b = box(q[0]); B = np.array(BORDE[q[0]][:5] if q[0] in CURVA else [(x, b[2]) for x in np.linspace(b[0], b[3], 5)]) * q[4]; R = rot(q[3]).T; p = np.array(q[1:3]); g = via(p + B @ R)
        if g.max() > .15: o.append((np.vstack([p + (B + [0., .15]) @ R, (p + (B - np.c_[np.zeros(5), np.maximum(g, 0.) + .25]) @ R)[::-1]]), m_))
    return o


def check(W):
    """Juntas con un salto que ninguna solución constructiva justifica."""
    bad = []
    for t, k, d, m0, m1, x, z in getattr(W, "juntas", ()):
        if justa(d, m0, m1): continue
        bad.append((m0, m1, round(d, 3), round(float(x), 1), round(float(z), 1)))
    M = np.array([q[1:3] for q in W.items.get("Contención", ()) if CONTIENE.search(q[0])], float).reshape(-1, 2); t = cKDTree(M) if len(M) else None
    for T in getattr(W, "aceras", ()):                         # todo andén descansa en un muro
        for k in np.nonzero(T.alta > .35)[0]:
            c = T.q[T.i[k] + T.P[k] // 2]
            if (T.id, k) in W.losas and (t is None or t.query(c)[0] > 3.2): bad.append(("andén", "sin muro", round(float(T.alta[k]), 2), round(float(c[0]), 1), round(float(c[1]), 1)))
    return bad


def remata(W):
    """Lo que queda entre el cabo de una acera y la calle que cruza, donde no cupo otra losa, sigue pavimentado hasta la esquina: [(polígono, material)]."""
    o = []; T_ = {T.id: T for T in getattr(W, "aceras", None) or ()}
    for *_, x, z, d in cortas(W):
        c = np.array([x, z], float); E = [(float(np.linalg.norm(T.q[e] - c)), T.id, g, e) for T in T_.values() for K in [[k for k in range(len(T.i)) if (T.id, k) in W.losas]] if K for g, e in ((-1, int(T.i[K[0]])), (1, int(min(T.i[K[-1]] + T.p, len(T.q) - 1))))]; _, t_, g, i = min(E); T = T_[t_]; m_ = FIRME.get(getattr(T.L, "firme", "") or T.L.kind)          # varias aceras comparten línea: manda el cabo
        if m_ is None: continue
        j = np.clip(i + g * np.linspace(-.3, d + .5, max(6, int(d / 1.2) + 2)) / FINO, 0, len(T.q) - 1).astype(int); q = T.q[j]; tg = tangents(T.q)[j]; n = np.c_[tg[:, 1], -tg[:, 0]] * T.g
        o.append((np.vstack([q - n * (T.w / 2 + .3), (q + n * (T.w / 2 - .1))[::-1]]), m_))
    W.log["cabos_pavimentados"] = len(o); return o


def continua(W):
    """La misma solución cuando el hueco aparece al repasar, con el suelo ya pintado: se pinta encima. Devuelve cuántos cabos."""
    P = []; N = W.n; nuevos = {}; ult = (N - 1) // tapiz.B - 1
    for q, m in remata(W):
        k = m.lstrip("="); k = k if m[0] == "=" else (W.ent["suelos"].get(k) or k).lstrip("="); c = q.mean(0); a = np.clip(((q.min(0) - 3.) / CELL).astype(int), 0, N - 1); b = np.clip(((q.max(0) + 3.) / CELL).astype(int) + 2, 0, N); e = 4; h = b - a
        if k not in W.surf: continue
        A = np.zeros((h[1] * e, h[0] * e), np.uint8); cv2.fillPoly(A, [np.rint(((q / CELL - a) * e + 1.5) * 16).astype(np.int32)], 255, cv2.LINE_8, 4); p = np.clip(cv2.resize(A.astype(np.float32) / 255, (int(h[0]), int(h[1])), interpolation=cv2.INTER_AREA) * 1.8, 0, .97)
        w = (slice(a[1], b[1]), slice(a[0], b[0])); R = {n: V[w].astype(np.float32) * (1 - p) for n, V in W.surf.items() if V[w].any() or n == k}; R[k] += 255 * p
        for n, V in R.items(): W.surf[n][w] = np.rint(V).astype(np.uint8)
        for i, j in {(i, j) for z, x in (np.argwhere(p > 0) + a[::-1]).tolist() for i in (min(z // tapiz.B, ult), max(z - 1, 0) // tapiz.B) for j in (min(x // tapiz.B, ult), max(x - 1, 0) // tapiz.B)}:          # el nodo de la línea es de los dos bloques
            if not W.surf_keep[k][i, j]: nuevos.setdefault((i, j), set()).add(k)
        P.append((q, m))
    if nuevos: tapiz.recose(W, nuevos)
    W.paved = [*W.paved, *P]; W.log["cabos_pavimentados_al_repasar"] = W.log.get("cabos_pavimentados_al_repasar", 0) + len(P); return len(P)


def cortas(W, tope=1.7, mira=16.):
    """Cabos que se quedan a medio camino: por delante, en línea recta, hay una calle a menos de `mira` metros y ni otra acera ni una pared lo explican. (falta, calle, "", x, z, hueco)"""
    S = getattr(W, "site", None); out = []
    if S is None or not getattr(W, "aceras", None): return out
    C = [foot(q[0], *q[1:4], q[4]) for q in W.items.get("Aceras", [])]; t = cKDTree(np.array([f[:2] for f in C])) if C else None
    for T in W.aceras:
        K = [k for k in range(len(T.i)) if (T.id, k) in W.losas]
        if not K: continue
        tg = tangents(T.q); out_ = np.c_[tg[:, 1], -tg[:, 0]] * T.g; otra, cruza = _ajena(S, T.L, T.q, out_, T.w)
        for e, i in ((-1, T.i[K[0]]), (1, min(T.i[K[-1]] + T.p, len(T.q) - 1))):
            z = np.arange(i, min(i + int(mira / FINO), len(T.q))) if e > 0 else np.arange(i, max(i - int(mira / FINO), -1), -1); c = np.nonzero(cruza[z])[0]
            if not len(c) or c[0] * FINO < tope: continue
            p = T.q[z[:c[0]:10]]; ya = t.query_ball_point(p[len(p) // 2], len(p) * .25 + 4.) if t is not None else []
            if all(any(cv2.pointPolygonTest(np.asarray(P_, np.float32), (float(x[0]), float(x[1])), True) > -.35 for P_, *_ in getattr(W, 'paved', ()) if len(P_) > 2 and np.abs(np.mean(P_, 0) - x).max() < 12.) for x in p): continue          # la esquina ya está pavimentada
            if any((pen(np.array([*x, 1., 0., .4, .4]), np.array([C[j]]))[0] > 0) for j in ya if not W.items["Aceras"][j][8].startswith(f"a{T.id}:") for x in p): continue          # la esquina ya es de la otra acera
            f = [foot(FAM[T.fam][0][0], *o_, y_, T.s) for a in z[:c[0]:20] - (PASO if e < 0 else 0) if 0 <= a < len(T.q) - PASO for o_, y_, _ in [frame(T.q, int(a), T.g)]]
            if any(len(S.sol.hits(x, (EDIFICIO, CERCA), None, .02)) for x in f[:3]): continue          # no cabe: una casa o una tapia llega hasta la calle
            out.append(("acera que no llega al cruce", T.L.tag or T.L.kind, "", *np.round(T.q[i], 1).tolist(), round(c[0] * FINO, 1)))
    return out


def abanico(W, tope=22.):
    """Juntas en que la acera rodea una esquina y las dos losas quedan abiertas por el lado de la calle. (falta, calle, "", x, z, grados)"""
    D = {}; out = []
    for q in W.items.get("Aceras", []):
        if "_Narrow_" in q[0] and re.match(r"a\d+:", str(q[8])): D.setdefault(int(q[8][1:].split(":")[0]), []).append(q)
    for T in getattr(W, "aceras", None) or ():
        t = cKDTree(T.q); V = []
        for q in D.get(T.id, ()):
            r = _recta(q); u = rot(r[3])[:, 0]; c = np.array(r[1:3]) + u * 2 * r[4]; j = int(t.query(c)[1]); d = u if u @ (T.q[min(j + 5, len(T.q) - 1)] - T.q[max(j - 5, 0)]) > 0 else -u; b = CURVA[q[0]][1] if q[0] in CURVA else None; V.append((j, c, d if b is None else _hacia(d, T.g, -b), d if b is None else _hacia(d, T.g, 30. - b)))
        V.sort(key=lambda v: v[0])
        for a, b in zip(V, V[1:]):
            if np.linalg.norm(a[1] - b[1]) < 5.2 and (x := _doblez(a[3], b[2], T.g)) > tope: out.append(("acera abierta en la curva", T.L.tag or T.L.kind, "", *np.round((a[1] + b[1]) / 2, 1).tolist(), round(x, 1)))
    return out
