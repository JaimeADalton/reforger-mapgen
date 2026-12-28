"""El castillo arruinado: como mucho uno por comarca y no en todas. Donde lo hay, se ve desde medio mapa.

Las piezas llevan siete metros y medio de cimiento, así que no se allana el cerro: el patio de armas queda a la cota de la puerta y la ladera cae por fuera
con el muro a la vista, como en un castillo de verdad. Cada uno sale de su sitio: el recinto toma el tamaño que da el alto, la puerta mira al camino, un
lienzo está vencido, los paños suben hacia las esquinas y dentro queda lo que quede: torre, sala sin techo, escalera al adarve, un árbol que ha crecido solo."""
import numpy as np

from .core import CELL, azar, bil, has, near, pega
from .site import bear
from .solid import EDIFICIO, box, foot, quad

_ = "Castle_01_"; LIENZO, PUERTA, VENCIDO = _ + "OuterWall_01", (_ + "OuterWall_03", _ + "OuterWall_01_Hole"), _ + "OuterWall_03_d"; SUBE = (_ + "OuterWall_04", _ + "OuterWall_01_Skewed_02"); BAJA = (_ + "OuterWall_05", _ + "OuterWall_01_Skewed_01")          # suben hacia el final o hacia el principio; las segundas traen un postigo
TORRE, SALA, RESTO = _ + "Tower", (_ + "InnerWall_01", _ + "InnerWall_02"), (_ + "InnerWall_Small_01", _ + "InnerWall_Small_02"); ESTRIBO = _ + "Pillar"; LARGO, CORTO = 21.1, 15.45; ARCO = {PUERTA[0]: 14.6, PUERTA[1]: 14.9, BAJA[0]: 10.1, BAJA[1]: 10.5}          # dónde cae el arco, medido desde el principio de la pieza
SENAL = "SignDirection_Castle_01_forward_pole"; MARCA = "castillo:"; SUELE = .5          # en cuántas comarcas hay uno, si algún alto lo admite


def yaw_x(u): return float(np.degrees(np.arctan2(-u[1], u[0])))


def _lado(r, L, puerta, vencido):
    """Piezas de un lienzo de largo L, con lo que se montan unas sobre otras: [(pieza, desde)]."""
    a, b = min(((a, b) for a in range(5) for b in range(3) if a + b and a * LARGO + b * CORTO > L - .4), key=lambda t: (round((t[0] * LARGO + t[1] * CORTO - L) / 2.), t[1] if not puerta else r.random()))          # la suma que menos sobra
    P = [str(r.choice(BAJA))] * (b == 2) + [LIENZO] * a + [str(r.choice(SUBE))] * (b > 0)
    if puerta and b < 2: P[int(r.integers(a))] = str(r.choice(PUERTA))
    elif vencido and LIENZO in P: P[P.index(LIENZO)] = VENCIDO
    w = np.array([CORTO if "Skewed" in p or p[-2:] in ("04", "05") else LARGO for p in P]); sobra = (w.sum() - L) / max(len(P) - 1, 1); return [(p, float(s)) for p, s in zip(P, np.r_[0, np.cumsum(w[:-1] - sobra)])]


def cabe(S, p0, d, A, B, D):
    """¿Entra un recinto de A×B a D metros del final del camino? Devuelve esquinas en sentido antihorario, cota y nota, o None."""
    W = S.W; t = np.array([-d[1], d[0]]); c = p0 + d * D; Q = np.array([c - t * A / 2 * s0 + d * B * s1 for s0, s1 in ((-1, 0), (1, 0), (1, 1), (-1, 1))]); m, k = Q[1] - Q[0], Q[2] - Q[1]; Q = Q if m[0] * k[1] - m[1] * k[0] > 0 else Q[[1, 0, 3, 2]]
    u, v = np.meshgrid(np.linspace(0, 1, int(A / 3)), np.linspace(-.08, 1.08, int(B / 3))); P = Q[0] + (Q[1] - Q[0]) * u.ravel()[:, None] + (Q[3] - Q[0]) * v.ravel()[:, None]
    if (P < 40).any() or (P > W.cfg.size - 40).any() or bil(S.edge, P).min() < 3. or near(W.river_d, P).min() < 24 or near(S.occ, P).any() or near(S.pad.astype(np.uint8), P).any(): return None
    borde = np.vstack([Q[i] + (Q[(i + 1) % 4] - Q[i]) * s for i in range(4) for s in np.linspace(0, 1, 9)]); h = bil(W.H, borde); z = float(bil(W.H, (Q[0] + (Q[1] - Q[0]) * np.linspace(.3, .8, 5)[:, None])).mean())
    if z < 6 or z - h.min() > 6.8 or h.max() - z > 5. or bil(W.H, P).max() - z > 6.5: return None          # el cimiento baja siete metros y medio y el muro sube casi nueve
    lejos = [bil(W.H, np.clip(c + np.array([np.cos(g), np.sin(g)]) * 150., 4, W.cfg.size - 6)[None])[0] for g in np.linspace(0, 2 * np.pi, 12, False)]; return Q, z, z - float(np.mean(lejos)) + .012 * A * B ** .5 - .5 * float(h.max() - h.min())


def busca(S, P):
    """El mejor recinto que admite el final de este camino."""
    d = P["dir"] / np.linalg.norm(P["dir"]); o = []
    for A, B in ((52., 57.6), (52., 42.1), (36.5, 57.6), (42.1, 42.1), (42.1, 36.5), (36.5, 36.5), (30.9, 36.5), (30.9, 30.9)):
        for D in (8., 12., 17., 23.):
            for g in (0., -.35, .35, -.7, .7):
                e = np.array([d[0] * np.cos(g) - d[1] * np.sin(g), d[0] * np.sin(g) + d[1] * np.cos(g)]); r = cabe(S, P["p"], e, A, B, D)
                if r: o.append((r[2], A, B, e, r[0], r[1]))
    return max(o, key=lambda t: t[0]) if o else None


def pieza(S, n, p, yaw, z, layer="Ruinas"):
    """A cota absoluta: la guarda en su etiqueta y `posa` la recupera si después se mueve el suelo."""
    if not has(n): return None
    S.W.add(layer, n, float(p[0]), float(p[1]), yaw, 1., dy=float(z - bil(S.W.H, np.asarray(p, float)[None])[0]), tag=f"{MARCA}{z:.3f}", tr=False); f = foot(n, *p, yaw); S.sol.add(f, EDIFICIO); return f


def toca(S, k):
    """¿Este sitio puede llevar el castillo de la comarca?"""
    from .places import cristiana
    return k in ("ruina", "mirador", "ermita") and getattr(S.W, "castillo", None) is None and cristiana() and (q := str(getattr(S.W.cfg, "castillo", "auto") or "auto")) != "no" and (q == "si" or azar(S.W.cfg, "castillo").random() < SUELE)


def levanta(S, P):
    W = S.W; r = S.dado("castillo", P["p"]); m = busca(S, P)
    if m is None: return False
    __, A, B, d, Q, z = m; lo = np.maximum((Q.min(0) / CELL).astype(int) - 9, 0); hi = np.minimum((Q.max(0) / CELL).astype(int) + 10, W.n); w = (slice(lo[1], hi[1]), slice(lo[0], hi[0])); Z, X = np.mgrid[w]; C = np.c_[X.ravel(), Z.ravel()] * CELL
    e = [(Q[(i + 1) % 4] - Q[i]) / np.linalg.norm(Q[(i + 1) % 4] - Q[i]) for i in range(4)]; dentro = np.min([(C - Q[i]) @ np.array([-e[i][1], e[i][0]]) for i in range(4)], 0)          # metros hacia dentro de la cara exterior
    F = _lado(r, A, True, False); arco = next((s + ARCO[n], n) for n, s in F if n in ARCO); g = Q[0] + e[0] * arco[0]; H = W.H[w].ravel().copy(); a = np.clip(1 - (np.linalg.norm(C - (g + d * -2.), axis=1) - 3.5) / 8., 0, 1); a = a * a * (3 - 2 * a) * (bil(S.edge, C) > 1.); H = np.where(dentro > 1.4, z + .12 * np.sin(C[:, 0] * .21) * np.sin(C[:, 1] * .17), H + (z - H) * a); pega(W, w, H, "castillo"); S.moved[w] |= (dentro > 1.4).reshape(X.shape); S.pad[w] |= (dentro > 0).reshape(X.shape)
    vence = int(r.integers(1, 4)); fallo = r.random() < .85
    for i in range(4):
        for n, s in F if i == 0 else _lado(r, [A, B, A, B][i], False, fallo and i == vence):
            j = F.index((n, s)) if i == 0 else 0; nn = np.array([-e[i][1], e[i][0]]); k = .05 * ((s > 0) + j); pieza(S, n, Q[i] + e[i] * s + nn * (.2 + k), yaw_x(e[i]), z - .04 * (s > 0) - (1.2 * r.random() if n == VENCIDO else 0.))
        for s in np.arange(10., [A, B, A, B][i] - 8, r.uniform(15, 22)):          # estribos por fuera, donde el muro queda más alto
            q = Q[i] + e[i] * s; q2 = q - np.array([-e[i][1], e[i][0]]) * 2.5
            if (i or abs(s - arco[0]) > 5) and z - bil(W.H, q2[None])[0] > 1.2: pieza(S, ESTRIBO, q + np.array([-e[i][1], e[i][0]]) * .25, yaw_x(e[i]), z - 2.2)
    n_ = np.array([-e[0][1], e[0][0]]); loc = lambda x, y: Q[0] + e[0] * x + n_ * y; hueco = [A - 6., B - 6.]; lado = 1 if arco[0] < A / 2 else 0; tiene = []
    if min(hueco) > 34 or min(hueco) > 28 and r.random() < .6:           # la torre, en el rincón del fondo que queda lejos de la puerta
        b = box(TORRE); y_ = float(r.choice([0, 90, 180, 270])); W_, D_ = (b[3] - b[0], b[5] - b[2]) if y_ % 180 == 0 else (b[5] - b[2], b[3] - b[0]); c = loc(A - 4.2 - W_ / 2 if lado else 4.2 + W_ / 2, B - 4.2 - D_ / 2); yaw = yaw_x(e[0]) + y_; f = foot(TORRE, 0., 0., yaw); pieza(S, TORRE, c - f[:2], yaw, z - .62); tiene.append("torre")
    x = 4. if lado else A - 4. - 16.; yw = yaw_x(e[0])                    # la sala: dos muros con ventanas que ya no sostienen nada
    if B > 40 or not tiene:
        y0 = B - r.uniform(13, 16); pieza(S, SALA[0], loc(x, y0), yw, z); pieza(S, SALA[1], loc(x + (16.4 if lado else -.6), y0 + (0. if B - y0 < 16 else 0.)), yw - 90. + r.normal(0, 1.5), z - .5) if B - y0 > 14.5 and r.random() < .7 else pieza(S, RESTO[1], loc(x + (17.5 if lado else -7.5), y0 + r.uniform(1, 4)), yw + r.uniform(-14, 14), z - r.uniform(0, .5)); tiene.append("sala")
    for _k in range(int(r.integers(1, 4))):
        q = loc(r.uniform(9, A - 9), r.uniform(9, B - 9)); f = foot(RESTO[0], *q, yw)
        if not len(S.sol.hits(f, (EDIFICIO,))) and np.linalg.norm(q - g) > 9: pieza(S, RESTO[int(r.integers(2))], q, yw + float(r.choice([0, 90])) + r.normal(0, 8), z - r.uniform(.2, 1.4))
    S.mark(Q + (Q - Q.mean(0)) / np.linalg.norm(Q - Q.mean(0), axis=1)[:, None] * 4.); W.castillo = {"Q": Q, "z": z, "g": g, "p0": P["p"], "tiene": tiene, "lados": (A, B)}
    centro = loc(A / 2, B * .42); W.wear += [(P["p"], g - n_ * 2.2, 2.4), (g - n_ * 2.2, g + n_ * 5., 1.9), (g + n_ * 5., centro, 1.6)]; S.path(P["p"], g - n_ * 2, 3.); S.path(g - n_ * 2, g + n_ * 6, 2.6); W.log["castillo"] = [*np.round(Q.mean(0)).tolist(), round(z), int(A), int(B), *tiene]; return True


USO = {          # en qué ha quedado: escenas del patio, árboles que han crecido solos y cuánta maleza trepa por los muros
    "excursión": (("mesa de merienda", "mesa de merienda", "descanso", "bancos simples"), (1, 4), .34),
    "restauración": (("obra", "tablones", "montón de arena", "palés", "escalera", "serrar troncos"), (0, 2), .2),
    "rebaño": (("abrevadero", "balas", "heno en caballetes", "cercado de carga"), (1, 3), .3),
    "acampada": (("acampada", "fuego", "descanso", "tocón y madera"), (2, 5), .42),
    "olvidado": (("tocón y madera",), (5, 10), .8)}


def viste(S):
    """Lo que ha hecho el tiempo y lo que hace hoy la gente: cada castillo tiene su uso, su piedra caída bajo el lienzo vencido y su indicador en el desvío."""
    W = S.W; c = getattr(W, "castillo", None)
    if not c: return
    r = S.dado("patio de armas", c["g"]); Q, g = c["Q"], c["g"]; e = (Q[1] - Q[0]) / np.linalg.norm(Q[1] - Q[0]); n = np.array([-e[1], e[0]]); A, B = c["lados"]; loc = lambda x, y: Q[0] + e * x + n * y; uso = str(r.choice(list(USO), p=[.3, .2, .16, .14, .2])); escenas, (t0, t1), brota = USO[uso]; puestas = []
    for q in W.items.get("Ruinas", []):                          # la piedra que falta arriba está abajo, a los dos lados
        if q[0] != VENCIDO or not str(q[8]).startswith(MARCA): continue
        a = np.radians(q[3]); u = np.array([np.cos(a), -np.sin(a)]); v = np.array([-u[1], u[0]]); o = np.array(q[1:3])
        for _k in range(int(r.integers(22, 40))): S.spot("Rocas", ("GraniteStone_02", "GraniteStone_03")[int(r.integers(2))], *(o + u * r.uniform(1, LARGO - 1) + v * r.choice([-1, 1]) * (1.7 + abs(r.normal(0, 1.7)))), r.uniform(0, 360), float(np.clip(r.lognormal(-.95, .4), .18, .8)), slope=45., cam=False)
    for nm in escenas:
        for _k in range(9):
            q = loc(r.uniform(6, A - 6), r.uniform(6, B - 6))
            if np.linalg.norm(q - g) > 6 and all(np.linalg.norm(q - o) > 7 for o in puestas) and S.comp(nm, q, r.uniform(0, 360), free=True): puestas.append(q); break
    if uso == "restauración":                                    # los sillares recogidos, en hileras y por tamaños, esperando sitio
        for _k in range(12):
            q = loc(r.uniform(8, A - 14), r.uniform(8, B - 10)); K = [q + e * i * 1.25 + n * j * 1.6 for j in range(3) for i in range(6)]
            if min(np.linalg.norm(k - o) for k in K for o in [g, *puestas]) > 3.5 and sum(S.spot("Rocas", "GraniteStone_02", *k, bear(e) + r.normal(0, 8), .34 + .08 * (i // 6) + r.normal(0, .02), cam=False) is not None for i, k in enumerate(K)) > 8: break
    T = [t for t in ("t_tilia_cordata_3s", "t_carpinus_betulus_3s", "t_betula_pendula_2s", "t_sorbus_aucuparia_2s") if has(t)]
    for _k in range(int(r.integers(t0, t1 + 1)) * 2):
        q = loc(r.uniform(6, A - 6), r.uniform(8, B - 6))
        if T and np.linalg.norm(q - g) > 8 and all(np.linalg.norm(q - o) > 3.5 for o in puestas): S.spot("Árboles", str(r.choice(T)), *q, r.uniform(0, 360), r.uniform(.7, 1.05), slope=30.)
    M = [m for m in ("b_sambucus_nigra_1", "b_rosa_canina_1s", "b_rosa_canina_0s", "b_rubus_idaeus_1s", "p_urtica_dioica_0s", "p_artemisia_vulgaris_0s") if has(m)]
    for i in range(4):
        a, b = Q[i], Q[(i + 1) % 4]; L = np.linalg.norm(b - a); u = (b - a) / L; v = np.array([-u[1], u[0]])
        for s in np.arange(2., L - 2., 1.7):
            for off in (-r.uniform(.5, 2.4), 3.4 + r.uniform(0, 1.6)):
                q = a + u * (s + r.uniform(-.8, .8)) + v * off
                if M and r.random() < brota and np.linalg.norm(q - g) > 3.2: S.spot("Plantas" if (m := str(r.choice(M)))[0] == "p" else "Arbustos", m, *q, r.uniform(0, 360), r.uniform(.7, 1.15), slope=40.)
    if uso != "olvidado":
        for nm, x, y in ((f"MessageBoard_01_filled_V{int(r.integers(1, 7))}", -4.6, -3.4), ("BenchWooden_03", 4.6, -3.), ("TrashBin_02", 6.1, -3.)):
            if has(nm) and (r.random() < .85 or x < 0): S.spot("Detalle", nm, *(g + e * x + n * y), bear(-n), cam=False)
    if has(SENAL):                                               # el indicador, donde el camino del castillo deja la carretera
        for L in W.roads:
            for p in (L.p, L.p[::-1]):
                if len(p) < 6 or np.linalg.norm(p[-1] - c["p0"]) > 6: continue
                k = int(np.searchsorted(np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))], 7.)); k = min(k, len(p) - 2); d = (p[k + 1] - p[k]) / np.linalg.norm(p[k + 1] - p[k])
                for lado in r.permutation([-1, 1]):
                    if S.spot("Señales", SENAL, *(p[k] + np.array([-d[1], d[0]]) * lado * (S.half(L) + .9)), bear(d), tilt=False, cam=False) is not None: break
                break
    c["uso"] = uso; W.log["castillo"] += [uso, len(puestas)]


def posa(W):
    """Repaso final: cada piedra del castillo vuelve a su cota aunque el terreno se haya movido debajo."""
    for l in ("Ruinas",):
        Q = W.items.get(l, [])
        for i, q in enumerate(Q):
            if str(q[8]).startswith(MARCA): Q[i] = (*q[:5], float(float(q[8][len(MARCA):]) - bil(W.H, np.array([q[1:3]]))[0]), *q[6:])
