"""El puerto escalonado: tres niveles de hormigón entre la ladera y el agua, como el de roca de Worthy.

La puerta está arriba. El nivel alto baja al medio por una rampa pegada al muro, y el medio al muelle por otra en sentido contrario; a pie se ataja por escaleras.
Cada salto es un muro de carga continuo de lado a lado, que se mete diez metros en el monte por las dos puntas: ni luz entre piezas ni tierra a la vista.
Solo donde la costa ya sube; en una costa llana el puerto es llano (darsena.py). Ejes propios: la puerta en el origen, +z hacia el mar; el cantil es z = Df."""
import numpy as np
from scipy import ndimage as nd

from . import industria as ind, niveles, puerto
from .core import smooth01
from .industria import OFICIOS
from .obra import MURO, mio
from .puerto import COTA

FRANJA, CARRIL = 13., 4.4                    # de la cara de un muro a la del siguiente cuando entre los dos baja una rampa; eje de la calzada desde la cara de arriba
RAMPA = .118                                 # pendiente
MONTE = 11.                                  # lo que cada muro se mete en la ladera por sus puntas
CIMA = np.array([0., -1.])                   # todos los muros miran al mar
OFICIOS["alto de puerto"] = {"naves": 1.5, "talleres": 1.2, "aparcamiento": .9, "fonda": 1.3, "jardines": 1., "varadero": .5, "lonja": .4, **{k: 1e-7 for k in ("contenedores", "remolques", "chatarrería")}}
OFICIOS["medio de puerto"] = {"naves": 1.7, "talleres": 1.3, "lonja": 1.3, "varadero": 1., "fonda": .8, "jardines": .5, "aparcamiento": .5, **{k: 1e-7 for k in ("contenedores", "remolques", "chatarrería")}}
OFICIOS["pie de muelle"] = {"naves": 1.5, "lonja": 1.6, "varadero": 1.2, "talleres": .7, **{k: 1e-7 for k in ("contenedores", "remolques", "chatarrería", "aparcamiento")}}


def perfil(F, u, v):
    """Cota del suelo en cada punto del proyecto. A plomo dentro del recinto y cada vez más tendida fuera de él, para que el escalón se pierda en el monte."""
    N = F["niveles"]; y2, y1, y0 = N["y"]; xa, xb = F["P"][0, 0], F["P"][1, 0]; m = niveles.MEDIO; x = np.clip(u, xa, xb)
    def corte(q, w):                                           # de 0 a 1 al bajar por la línea q; w: media anchura del tránsito
        return np.where(v > q - m, 1., 0.) if w is None else smooth01((v - q + m + w) / (2 * w))
    r2 = y2 + (y1 - y2) * np.clip((x - N["s1"]) / (N["e1"] - N["s1"]), 0., 1.); r1 = y1 + (y0 - y1) * np.clip((x - N["s2"]) / (N["e2"] - N["s2"]), 0., 1.); A, B, C, D = N["A"], N["B"], N["C"], N["D"]
    f = lambda w: y2 + (r2 - y2) * corte(A, w) + (y1 - r2) * corte(B, w) + (r1 - y1) * corte(C, w) + (y0 - r1) * corte(D, w)
    fuera_ = np.maximum(np.maximum(xa - u, u - xb), 0.); k = smooth01((fuera_ - MONTE + 2.) / 13.); return f(None) * (1 - k) + f(np.maximum(1.2 * (fuera_ - 8.), 1.)) * k


def cotas(F, p): p = np.asarray(p, float); return perfil(F, p[:, 0], p[:, 1]) if "niveles" in F else np.full(len(p), COTA)


def muro(O, r, F, z, x0, x1, alto):
    """Un muro de carga de x0 a x1 con la cara en z. alto(x): la cota que sujeta. En una rampa corona a escalones, siempre por encima del suelo, y hace de pretil."""
    a, b = min(x0, x1), max(x0, x1); n = int(np.ceil((b - a - .06) / 8.)); X = np.linspace(a + 4., b - 4., n); M = niveles.Marco(0., (0., 0.)); nm = [q for q in niveles.MUROS if mio(q)]; N = F["niveles"]
    if not nm: return
    for i, x in enumerate(X):
        h = [alto(x + d) for d in (-4., 0., 4.)]; top = max(h) + (.34 if np.ptp(h) > .05 else 0.); dy = top - niveles.ALTO - .012 * (i % 3); O.pon(str(r.choice(nm)), x, z - niveles.CORONA / 2 - .05, 180. * (r.random() < .5), centro=False, modo="cota", dy=dy, cubre=True, tag="contención"); N["muros"].append((x, z, top))
        hu = [(c, w) for c, w, q in N["huecos"] if q == z]; niveles.baranda(O, M, (x - 4., z), (x + 4., z), CIMA, top, hu)


def escalera(O, r, F, z, x, top, base):
    """Un tramo de costado, pegado a la cara del muro."""
    n = "ConcreteStairs_04_SideWays"
    if not mio(n): return
    O.pon(n, x, z + .02, 0., centro=False, modo="cota", dy=top + .02, cubre=True, tag="escalera"); F["niveles"]["escaleras"].append((x, z))


def proyecta(r, largo):
    from . import darsena
    Lq = 20. * round(largo / 20.); f = r.uniform(.36, .64); xa = -round(f * Lq / 2) * 2.; xb = xa + Lq; b = 5.3; h1, h2 = (float(r.uniform(4.3, 5.3)) for _ in "ab"); y0 = COTA - .02; y1 = y0 + h2; y2 = y1 + h1; s = 1. if r.random() < .5 else -1.; fin, otro = (xb, xa) if s > 0 else (xa, xb)
    d2, d1, d0, ap = float(r.uniform(23., 29.)), float(r.uniform(23., 29.)), float(r.uniform(21., 25.)), float(r.uniform(30., 34.)); z2 = d2 + b; A = z2 + b + 4.7; B = A + FRANJA; z1 = B + 7.; f1 = z1 + b; C = f1 + d1 + 4.8; D = C + FRANJA; zq = D + 3.2 + d0; Df = zq + ap; P = np.array([[xa, 0.], [xb, 0.], [xb, Df], [xa, Df]])
    F = darsena.ficha(r, "puerto industrial", P, Df, b, "dársena", "factoría", 8.6); O = F["obra"]; F["partido"] = "escalonado"; q = [n for n in ("paneles", "malla alta", "malla") if O.piezas_muro(n)]; F["estilo"] = str(r.choice(q)); F["ap"], F["zq"] = ap, zq; F["relevo"] = ["naves", "talleres", "varadero"]
    e1 = fin - s * r.uniform(15., 22.); s1 = e1 - s * h1 / RAMPA; e2 = otro + s * r.uniform(15., 22.); s2 = e2 + s * h2 / RAMPA; k1, k0 = e1 + s * 6.4, e2 - s * 6.4; m1, m2 = s1 - s * 6.4, s2 + s * 6.4
    if s * (m1 - otro) < 14. or s * (fin - m2) < 14.: return None
    N = F["niveles"] = {"y": (y2, y1, y0), "A": A, "B": B, "C": C, "D": D, "s1": s1, "e1": e1, "s2": s2, "e2": e2, "muros": [], "escaleras": [], "huecos": [(np.array([m1, A]), 9.6, A), (np.array([m2, C]), 9.6, C)]}
    # viales: de la puerta al muelle, en zigzag
    ca, cc = A + CARRIL, C + CARRIL; V = [((0., 0.), (0., z2)), ((otro + s * 4.5, z2), (fin - s * 4.5, z2)), ((m1, z2), (m1, ca)), ((m1, ca), (k1, ca)), ((k1, ca), (k1, z1)), ((k1, z1), (otro + s * 4.5, z1)), ((m2, z1), (m2, cc)), ((m2, cc), (k0, cc)), ((k0, cc), (k0, zq + 3.))]; F["viales"] = [{"Q": np.array(v, float), "kind": "asfalto", "w": 8., "rampa": i in (2, 3, 4, 6, 7, 8)} for i, v in enumerate(V)]; F["accesos"] = [k0]
    F["cabos"].append(((-b, 0.), (b, 0.), F["U"])); F["sin_cerca"] = (("x", round(xa, 2)), ("x", round(xb, 2)), ("z", round(zq, 2)))
    if Lq >= 180 and r.random() < .6: F["espigones"] = [(float(r.uniform(xa + 60., xb - 60.)), 20. * int(r.integers(2, 5)))]
    ind.puerta(F); H = [(np.array([x1, d2]), 180., x1 - x0, d2) for x0, x1 in ((xa, -b), (b, xb)) if x1 - x0 > 9.]; M_ = sorted((otro, m2 - s * b)); K = sorted((m2 + s * b, fin)); H1 = [(np.array([u, f1]), 0., v - u, d1) for u, v in (M_, K) if v - u > 9.]; u, v = sorted((k0 + s * b, fin)); H0 = [(np.array([v, zq]), 180., v - u, d0)] if v - u > 20. else []
    O.manchas.append(([[xa, D - 2.], [xb, D - 2.], [xb, Df], [xa, Df]], "hormigón")); O.manchas += [([[xa, a], [xb, a], [xb, c], [xa, c]], "hormigón") for a, c in ((A - 4.6, B + 2.4), (C - 5.2, D + 2.4))]; m = Df - ap / 2; F["pav"] = [("RG_Runway_40m", np.array([[xa + .6, m - 2.], [xb - .6, m - 2.]]), ap - 4.2)]
    # los cuatro muros, que las rampas cosen de dos en dos
    p2 = lambda x: float(np.interp(s * x, [s * s1, s * e1], [y2, y1])); p1 = lambda x: float(np.interp(-s * x, [-s * s2, -s * e2], [y1, y0])); ex = lambda x: x + MONTE * np.sign(x - (xa + xb) / 2); esc = []
    for z, u, v, top, base in ((B, otro + s * 14., m1 - s * 6., y2, y1), (D, s2 + s * 12., fin - s * 6., y1, y0)):          # escaleras donde el muro va entero
        a, c = sorted((u, v))
        if c - a > 13.: x = float(r.uniform(a + 10.4, c - 1.6)); esc.append((z, x, top, base)); N["huecos"].append((np.array([x, z]), 2.6, z))
    muro(O, r, F, A, s1, ex(fin), lambda x: y2); muro(O, r, F, B, ex(otro), e1 + s * 2., p2); muro(O, r, F, C, s2, ex(otro), lambda x: y1); muro(O, r, F, D, ex(fin), e2 - s * 2., p1); [escalera(O, r, F, *q) for q in esc]
    ind.puebla(r, F, H, "alto de puerto"); ind.puebla(r, F, H1, "medio de puerto"); ind.puebla(r, F, H0, "pie de muelle"); puerto._escollera(r, F, r.random() < .6); puerto._cantil(r, F); darsena.explanada(r, F); ind.cercas(F); costados(r, F, xa, xb, s); miradores(r, F, xa, xb, s)
    ind.finales(F); ind.farolas(F); ind.acera(F); ind.remata(F); return F


def costados(r, F, xa, xb, s):
    """La cerca de los flancos, nivel a nivel: cada paño a su cota, y donde el suelo salta muere una y empieza la otra sobre la misma línea."""
    O, N, Df = F["obra"], F["niveles"], F["Df"]; y2, y1, y0 = N["y"]
    for x, cortes in ((xb if s > 0 else xa, (N["A"], N["D"])), (xa if s > 0 else xb, (N["B"], N["C"]))):
        z = 0.
        for z9, y in zip((*cortes, Df - .3), (y2, y1, y0)):
            O.pulso = .3; [O.Q[i][5].update(modo="cota", dy=y - .01) for i in O.muro(np.array([x, z]), np.array([x, z9]), F["estilo"], "cerca", 0., False, 0., [i for i, q in enumerate(O.Q) if q[5]["tag"] in ("cerca", "poste", "tabique", "muelle", "carril")])]; O.pulso = 1.; F["cercas"].append((np.array([x, z]), np.array([x, z9]), F["estilo"])); z = z9


def miradores(r, F, xa, xb, s):
    """Sobre las coronaciones, que son un paseo de cuatro metros y medio: farolas, bancos mirando al puerto y algo de carga."""
    O, N = F["obra"], F["niveles"]; y2, y1, _ = N["y"]
    for z, a, c, y in ((N["A"], N["s1"], xb if s > 0 else xa, y2), (N["C"], N["s2"], xa if s > 0 else xb, y1)):
        a, c = sorted((a + (6. if a < c else -6.), c)); x = a + r.uniform(3., 7.); i = 0
        while x < c - 3.:
            t = "LampStreet_E_01_4m" if i % 2 else str(r.choice(["banco de paseo", "banco de paseo", "jardinera", "papelera de paseo", "red de pesca", "nasa"])); n = O.nombre(t) if t != "LampStreet_E_01_4m" else t if mio(t) else None
            if n and all(abs(x - q[0][0]) > q[1] / 2 + 1. for q in N["huecos"] if q[2] == z): O.pon(n, x, z - (1.1 if i % 2 else 1.7), 0., centro=True, modo="cota", dy=y + .02, tag="farola" if i % 2 else "menudo")
            x += r.uniform(5., 9.); i += 1


def huecos(W, F):
    """¿Se ve luz o tierra por algún muro? Al pie tiene que haber suelo por encima de su canto; arriba, suelo a ras de la coronación."""
    from .core import bil
    from .obra import rot
    if "niveles" not in F: return []
    R = rot(F["a"]); g = F["g"]; out = []; h = lambda x, z: float(bil(W.H, (g + R @ np.array([x, z]))[None])[0])
    for x, z, top in F["niveles"]["muros"]:
        for d in (-3., 0., 3.):
            pie, alto = h(x + d, z + .9), h(x + d, z - 5.)
            if pie < top - 6.35: out.append(("pie al aire", *(g + R @ np.array([x + d, z])), round(top - 6.35 - pie, 2)))
            if pie > top + .06: out.append(("tierra sobre el muro", *(g + R @ np.array([x + d, z])), round(pie - top, 2)))
    return out
