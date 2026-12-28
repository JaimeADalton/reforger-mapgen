"""Lo que se ve en una tierra que pasa medio año nevada y no se ve en ninguna otra.

  paravientos  bastidores de tabla en fila, a barlovento de la carretera y a unos quince metros, donde el campo está abierto y la nieve cruza;
               al terminar una fila, los que sobran quedan apilados en el cabo
  balizas      varas altas en los dos arcenes de las vías de fuera de los pueblos, para que la máquina sepa dónde acaba el firme
  abedules     sin hoja la mitad de los que pisan nieve, por corros: los demás conservan la hoja seca

El viento es uno por comarca, así que todas las filas de un mapa miran al mismo lado."""
import numpy as np

from .core import azar, bil, has, near, noise, resample, rng, tangents
from .site import bear
from .solid import CERCA, EDIFICIO, LOSA, OBJETO, POSTE, ROCA, TRONCO

PANO = [n for n in ("SnowBreaker_E_01_A", "SnowBreaker_E_01_B", "SnowBreaker_E_01_C", "SnowBreaker_E_01_D") if has(n)]; PILA = [n for n in ("SnowBreaker_E_01_Stack", "SnowBreaker_E_01_Stack_D") if has(n)]; VARA = "WoodenSnowPole_01"; PELADO = "t_betula_pendula_2sd"


def blanco(W): return bool(getattr(W, "nieva", False))


def _via(W, L): return L.kind in ("carretera", "asfalto", "tierra") and len(L.p) > 12 and getattr(L, "tag", "") != "militar"


def _fuera(W, P, m=1.05): return np.min([np.linalg.norm(P - np.asarray(N["p"]), axis=1) / N["r"] for N in W.nuclei], 0) > m if W.nuclei else np.ones(len(P), bool)


def paravientos(W):
    """Antes del arbolado: el campo que protege una fila se queda sin plantar entre ella y la carretera."""
    if not blanco(W) or not PANO: return
    S = W.site; g = rng(W.cfg, "viento").uniform(0, 2 * np.pi); v = np.array([np.cos(g), np.sin(g)]); n = filas = 0; hechas = []
    for L in W.roads:
        if not _via(W, L): continue
        p = resample(L.p, 2.); t = tangents(p); nn = np.c_[-t[:, 1], t[:, 0]]; nn = nn * np.where((nn @ v) > 0, -1, 1)[:, None]; cruza = np.abs(nn @ v); r = azar(W.cfg, "paravientos", *L.p[len(L.p) // 2]); d = S.half(L) + r.uniform(11., 16.); q = p + nn * d          # la fila va del lado de donde viene el viento
        ok = (cruza > .4) & _fuera(W, p) & (near(W.nieve, p) + near(W.nieve, q) > .5) & (q > 16).all(1) & (q < W.cfg.size - 16).all(1)
        ok &= np.where(ok, (near(S.slope, np.clip(q, 2, W.cfg.size - 4)) < 11) & (near(W.H, np.clip(q, 2, W.cfg.size - 4)) > 1.5) & (near(W.river_d, np.clip(q, 2, W.cfg.size - 4)) > 14), False); i = 0
        while i < len(p) - 12:
            if not ok[i] or r.random() > .3: i += 6; continue
            k = i; largo = int(r.integers(9, 34))
            while k < len(p) - 1 and k - i < largo and ok[k + 1]: k += 1
            if k - i < 7 or hechas and np.linalg.norm(np.array(hechas) - q[i], axis=1).min() < 110: i = k + 3; continue
            fila = resample(q[i:k + 1], 1.92); u = tangents(fila); puestos = 0
            for j, (c, w_) in enumerate(zip(fila, u)):
                if r.random() < .05: continue                  # el que tiró el temporal
                y = bear(-nn[(i + k) // 2]) + r.normal(0, 2.); m = PANO[int(r.integers(len(PANO)))]
                if S.spot("Detalle", m, *c, y, road=2., m=0., cam=False) is not None: puestos += 1
            if puestos > 4:
                filas += 1; n += puestos; hechas.append(q[(i + k) // 2]); S.mark(np.array([q[i], q[k], p[k] + nn[k] * (S.half(L) + 1), p[i] + nn[i] * (S.half(L) + 1)]))
                if PILA and r.random() < .5: S.spot("Detalle", PILA[int(r.integers(len(PILA)))], *(fila[-1] + u[-1] * 3.4), bear(nn[k]) + r.normal(0, 9), road=2.)
            i = k + 60
    W.log["paravientos"] = [filas, n]


def balizas(W):
    """Varas de tres metros cada treinta, a tresbolillo; alguna falta y casi todas están algo vencidas."""
    if not blanco(W) or not has(VARA): return
    S = W.site; n = 0
    for L in W.roads:
        if not _via(W, L) or len(L.p) < 24: continue
        r = azar(W.cfg, "balizas", *L.p[len(L.p) // 2])
        if r.random() > (.85 if L.kind != "tierra" else .5): continue
        p = resample(L.p, 1.); t = tangents(p); nn = np.c_[-t[:, 1], t[:, 0]]; paso = r.uniform(24, 34); fuera = _fuera(W, p, .95); s = r.uniform(4, 14); lado = 1
        while s < len(p) - 4:
            i = int(s); c = p[i] + nn[i] * lado * (S.half(L) + r.uniform(.7, 1.1)); s += paso / 2 * r.uniform(.88, 1.12); lado = -lado
            if not fuera[i] or near(W.nieve, c[None])[0] + near(W.nieve, (c + nn[i] * -lado * 6)[None])[0] < .4 or r.random() < .07 or bil(S.edge, c[None])[0] < .45 or bil(W.river_d, c[None])[0] < 5 or getattr(W, "mil_d", None) is not None and near(W.mil_d, c)[0] < 4: continue
            if S.sol.hits(np.array([*c, 1., 0., .1, .1]), (EDIFICIO, CERCA, OBJETO, POSTE, ROCA, LOSA, TRONCO)).__len__(): continue
            W.add("Señales", VARA, *c, r.uniform(0, 360), 1., dy=-.15, pitch=float(r.normal(0, 2.4)), roll=float(r.normal(0, 2.4)), tag="", tr=False); S.sol.add(np.array([*c, 1., 0., .08, .08]), POSTE); n += 1
    W.log["balizas"] = n


def pelados(W):
    """El abedul que ya ha tirado la hoja: por corros, y más cuanto más nieve hay."""
    if not blanco(W) or not has(PELADO): return
    F = noise((W.n // 4 + 2,) * 2, 8., 90, rng(W.cfg, "abedules"), 2., 5); n = 0
    for l, Q in W.items.items():
        I = [i for i, q in enumerate(Q) if q[0] in ("t_betula_pendula_2s", "t_betula_pendula_2s_aut", "t_betula_pendula_2sw", "t_betula_pendula_2sw_aut", "t_betula_pendula_3sw", "t_betula_pendula_3sw_aut")]
        if not I: continue
        X = np.array([Q[i][1:3] for i in I], float); p = np.clip(.45 + .55 * near(F, X, 8.), .06, .92) * np.where(near(W.nieve, X) > .3, 1., .5)
        for i, a in zip(I, p):
            if azar(W.cfg, "pelado", *Q[i][1:3]).random() < a: q = Q[i]; k = .62 if "sw" in q[0] and "2" in q[0] else 1.; Q[i] = (PELADO, *q[1:4], q[4] * k, *q[5:]); n += 1
    W.log["abedules_sin_hoja"] = n
