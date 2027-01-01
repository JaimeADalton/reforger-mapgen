"""Puertos navales: del apostadero de lanchas a la base naval con espigones y escollera.

Medido en los puertos de Zimnitrita, Worthy, Novka, Mogadishu y Bergamo (docs/INSTALACIONES.md):

· el cantil es una sola línea recta de cajones de hormigón de 20 m, con la coronación a 2,2 m sobre el agua, y todo lo demás se ordena respecto a él;
· los espigones salen en perpendicular, de 60 a 100 m, separados unos 40 m para que atraque un barco a cada lado;
· detrás del cantil, por franjas paralelas: bolardos cada 10–20 m, los carriles y las grúas cada 45–100 m, la explanada de carga, los tinglados y el vial;
· el fondo de la dársena está a unos 5 m; la escollera la cierra por donde rompe la mar y deja una boca de unos 50 m, balizada en rojo y verde;
· los contenedores forman manzanas compactas con calles entre ellas, nunca piezas sueltas.

Como el aeródromo, se proyecta entero antes que las carreteras y el terreno se hace para él. Ejes propios: la puerta en el origen, +z hacia el mar;
el cantil es la recta z = Df."""
import cv2
import numpy as np
from scipy import ndimage as nd
from skimage.measure import find_contours

from . import aerodromo, bases, critica
from .core import bil, CELL, fuera, has, pega, resample, rng, smooth01
from .obra import MURO, Lienzo, Obra, area_, bear, box, mio, piezas, rot

CLASES = ("apostadero", "base naval")
COMPOSICIONES = {"base naval": {"espigones": .34, "mole": .36, "dársena": .3}, "apostadero": {"espigones": .46, "dársena": .36, "mole": .18}}          # cantil con dedos; muelle ancho con grúas a las dos bandas; dársena abierta en la explanada
LARGOS = {"base naval": (280, 240, 200, 180), "apostadero": (160, 140, 120)}
COTA, FONDO = 2.3, -5.1          # coronación del muelle y fondo de la dársena
bases.PROGRAMA["base naval"] = [("electricidad", (1, 1), 0.85), ("guardia", (1, 1), 1.), ("jefatura", (1, 1), .9), ("dormir", (0, 1), .6), ("garaje", (1, 1), .8), ("vehículos", (1, 2), 1.), ("taller", (1, 2), 1.), ("suministros", (2, 3), 1.), ("munición", (1, 1), .7), ("combustible", (1, 1), 1.), ("cobertizo", (1, 2), .8), ("generador", (1, 1), 1.), ("cocina", (1, 1), .8), ("letrinas", (1, 2), 1.), ("radio", (1, 1), 1.), ("agua", (1, 1), .7), ("sanidad", (1, 1), .6), ("descanso", (1, 2), .9)]
bases.PROGRAMA["apostadero"] = [("electricidad", (1, 1), 0.4), ("guardia", (1, 1), 1.), ("dormir", (1, 1), 1.), ("mando", (1, 1), .7), ("taller", (1, 1), 1.), ("suministros", (1, 2), 1.), ("combustible", (1, 1), 1.), ("vehículos", (1, 1), .8), ("generador", (1, 1), 1.), ("radio", (1, 1), .9), ("letrinas", (1, 1), .9), ("descanso", (1, 1), .7), ("munición", (1, 1), .5)]
TINGLADO = {"base naval": ("Warehouse_01", "Warehouse_01_Office", "FactoryHall_E_01", "Hangar_01", "GarageMilitary_E_01_V1", "GarageMilitary_E_01_V2"), "apostadero": ("ShedMetal_02_long_walls", "Warehouse_01", "Garage_USSR_02")}
GRUAS = ("HarborCrane_01_green", "HarborCrane_01", "HarborCrane_01_multicolour")
CAJAS = {"US": ("SupplyShippingContainers_01_20ft", "CargoContainer_01_20ft_US_supplies", "CargoContainer_01_20ft_US_ammo", "CargoContainer_01_20ft_olive"), "URSS": ("CargoContainer_01_20ft_USSR_supplies", "CargoContainer_01_20ft_USSR_ammo", "CargoContainer_01_20ft_olive", "CargoContainer_01_20ft_grey"), "FIA": ("CargoContainer_01_20ft_olive_rusty", "CargoContainer_01_20ft_grey_rusty", "CargoContainer_01_20ft_green_rusty", "CargoContainer_01_20ft_USSR_supplies")}


# ---------------------------------------------------------------- el proyecto
def proyecta(r, clase, bando, largo):
    """Dibuja el puerto. La puerta mira a tierra; de ahí al agua, el vial, los tinglados, la explanada, las grúas y el cantil."""
    grande = clase == "base naval"; N = [e for e in aerodromo.CERCAS["base" if grande else "aeródromo"][bando] if bases.MURO[e]["p"]]; est = str(r.choice(N)); Lq = 20. * round(largo / 20.); Df = r.uniform(110., 124.) if grande else r.uniform(78., 88.); q = float(np.clip(r.normal(.5, .16), .27, .73)); xa = -round(q * Lq / 2) * 2.; xb = xa + Lq
    ap = r.uniform(36.5, 41.) if grande else r.uniform(23., 27.); T = [n for n in TINGLADO[clase] if mio(n)]
    if not T: return None
    n = str(r.choice(T)); w, d = box(n)[3] - box(n)[0], box(n)[5] - box(n)[2]; Df = max(Df, ap + d + (51. if grande else 37.))          # detrás del tinglado más hondo sigue cabiendo la calle con sus parcelas
    F = {"clase": "fob", "tipo_puerto": clase, "programa": clase, "bando": bando, "estilo": est, "U": bases.MODULO[est], "r": r, "partido": clase, "oficio": "marina", "largo": Lq}; P = np.array([[xa, 0.], [xb, 0.], [xb, Df], [xa, Df]]); O = Obra(r, bando); t = MURO[est]["t"]
    comp = bases.sorteo(r, COMPOSICIONES[clase]); mole = foso = None; lim = {1: xb, -1: -xa}; sb = 1 if xb > -xa else -1
    if comp == "dársena":                                      # un rectángulo de agua metido en tierra, con cantil por tres lados y una lengua de muelle entre él y la cerca
        wf, hf = (float(r.choice([40, 60])), float(r.choice([40, 60]))) if grande else (40., 40. if r.random() < .5 else 20.); e = lim[sb] - 20.; wf = min(wf, 20. * int((e - 14.) // 20.))          # entre el agua y la calle de entrada caben el muelle y el arcén
        if wf >= 20.: foso = (min(sb * e, sb * (e - wf)), max(sb * e, sb * (e - wf)), Df - hf); lim[sb] = e - wf
        else: comp = "espigones"
    zt = Df - ap; fila = []; hueco = r.uniform(8., 13.)
    for sg in r.permutation([-1, 1]):                          # tinglados en fila, de cara al muelle, dejando libre el eje de entrada
        x = 8.; k = 0
        while k < (2 if grande else 1) and x + w < lim[int(sg)] - 13.: fila.append({"z": "tinglado", "n": n, "c": np.array([sg * (x + w / 2), zt - d / 2]), "w": w, "d": d, "g": 0. if n != "Hangar" else 180.}); x += w + hueco; k += 1
        if len(fila) >= (3 if grande else 1): break
    if not fila: return None
    # espigones: perpendiculares, con sitio para un barco a cada lado
    k = int(r.integers(2, 4)) if grande else int(r.integers(1, 3)); paso = r.uniform(38., 48.) if grande else r.uniform(30., 38.); lf = 20. * int(r.integers(3, 6) if grande else r.integers(2, 4)); s0 = r.uniform(24., max(25., Lq - 24. - (k - 1) * paso - (74. if grande else 34.))); xs = [xa + s0 + i * paso for i in range(k)]
    if r.random() < .5: xs = [xb - (x - xa) for x in xs][::-1]
    if comp == "mole":                                         # sobre el eje de la puerta o hacia la banda larga; de los dedos solo quedan los que dejan sitio a un barco
        wm = float(60 if grande and Lq >= 200 and r.random() < .6 else 40) if grande else 20.; xm = 0. if r.random() < .5 else float(sb * r.uniform(.25, .6) * lim[sb]); xm = float(np.clip(xm, xa + wm / 2 + 26., xb - wm / 2 - 26.)); mole = (xm, wm, 20. * int(r.integers(4, 7) if grande else r.integers(2, 4)) + 8.1); xs = [x for x in xs if abs(x - xm) > wm / 2 + 34.][:1]
    if foso: xs = [x for x in xs if not foso[0] - 26. < x < foso[1] + 26.]
    xs = [x for x in xs if xa + 14 < x < xb - 14]; esp = [(float(x), lf if r.random() < .7 else max(lf - 20., 40.)) for x in xs]; libre = [(a, b) for a, b in zip([xa, *[x + 5. for x in xs]], [*[x - 5. for x in xs], xb])]; rampa = None
    if r.random() < (.6 if grande else .85): sg = 1 if r.random() < .5 else -1; rampa = (xb - 16. if sg > 0 else xa + 16., sg) if all(abs(x - (xb - 16. if sg > 0 else xa + 16.)) > 22. for x in xs) and not (foso and sg == sb) and not (mole and abs(mole[0] - (xb - 16. if sg > 0 else xa + 16.)) < mole[1] / 2 + 22.) else None
    F.update(P=P, abiertos=(2,), pretil="sacos medios", tabique="sacos medios", area=area_(P), obra=O, tabiques=[], tabiques_planta=[], interiores=[], torres=[], torre=O.nombre("torre"), hileras=[], plaza=None, traviesa=None, helis=[], apoyos=[], fila=fila, espigones=esp, rampa=rampa, mole=mole, foso=foso, comp=comp, sb=sb, líneas=[], números=[], guia=[], zona=P, contorno=P, nombre_barrio=[]); L = Lienzo(P, t); F["L"] = L; F["barrios"] = np.zeros(L.d.shape, np.int32)
    zv = float(np.clip(zt - d - r.uniform(8.5, 11.), 26. if not grande else 40., zt - 8.)); zv = min(zv, foso[2] - 13.) if foso else zv; F["zv"] = zv; F["vial"] = (np.array([xa + 8., zv]), np.array([xb - 8., zv])); F["eje"] = (np.array([0., 9.]), np.array([0., zt + 2.])); L.paso |= L.rect((0., Df / 2), 0., 8.6, Df + 1.) | L.linea(*F["vial"], 9.6); e_ = [s * (max([abs(f["c"][0]) + f["w"] / 2 for f in fila if f["c"][0] * s > 0] + [14.]) + 6.4) for s in (-1, 1)]; zf = min(foso[2] - 12.8, zt + 2.) if foso else 0.; bases.calles(F, L, *[np.array([[x, zv], [x, zt + 2.]]) for x in e_ if xa + 7. < x < xb - 7. and not (foso and x * sb > lim[sb] - 14.)], *([np.array([[(foso[0] + foso[1]) / 2, zv], [(foso[0] + foso[1]) / 2, zf]])] if foso and zf - zv > 9. else [])); F["pies"] = [(0., 14., 1.7), (0., zt, 1.7), (xa + 12., zv, 1.7), (xb - 12., zv, 1.7)]; L.paso |= L.rect(((xa + xb) / 2, Df - ap / 2), 0., Lq, ap)
    if foso: M = L.rect(((foso[0] + foso[1]) / 2, (foso[2] + Df) / 2 - 7.), 0., foso[1] - foso[0] + 24., Df - foso[2] + 14.); L.libre &= ~M; L.paso |= M
    for f in fila:
        c = f["c"]; L.libre &= ~L.rect(c, 0., f["w"], f["d"], .5)
        if c[1] - f["d"] / 2 - zv > 9.: F["apoyos"].append({"a": c + [f["w"] / 2, -f["d"] / 2 - .5], "v": np.array([-1., 0.]), "n": np.array([0., -1.]), "L": f["w"], "i": -1})
    aerodromo._canton(r, F, L, (1, 4) if grande else (0, 1)); bases.espinas(r, F, L, 3 if grande else 2); F["firme"] = bases.sorteo(r, {"grava": .7, "hierba": .3}); Z = bases.reparte(r, F, L)
    if len(Z) < (8 if grande else 5): return None
    F["alveolos"] = F["hileras"] + Z; F["ap"], F["Df"] = ap, Df; m = Df - ap / 2; F["pav"] = [("RG_Runway_40m" if grande else "RG_Runway_20m", np.array([[xa + .6 if not foso or sb > 0 else foso[1] + 7., m - 2.], [xb - .6 if not foso or sb < 0 else foso[0] - 7., m - 2.]]), ap - 4.2)]
    if mole: F["pav"].append(("RG_Runway_40m" if grande else "RG_Runway_20m", np.array([[mole[0], Df - 7.], [mole[0], Df + mole[2] - 7.4]]), mole[1] - 14.2 if grande else 7.))
    _escollera(r, F, grande); _levanta(r, F, L); return F


def _escollera(r, F, grande):
    """Por dónde va la escollera: arranca de un costado, sale más allá de los espigones y se tuerce para cerrar la dársena, sin tapar la boca."""
    xa, xb, Df = F["P"][0, 0], F["P"][1, 0], F["Df"]; lf = max([l for _, l in F["espigones"]] + [F["mole"][2] if F["mole"] else F.get("pantalán", 40.)]); s = 1 if r.random() < .5 else -1; e = xb if s > 0 else xa; o = xa if s > 0 else xb; D = lf + r.uniform(34., 48.); B = []; at = lambda x, z: np.array([x, z])
    Q = [at(e + s * 13., Df - 6.), at(e + s * 21., Df + D * .45), at(e + s * 10., Df + D * .92), at(e - s * (xb - xa) * r.uniform(.3, .42), Df + D + 12.)]; B.append(aerodromo._arco(Q, 60., 8.)); fin = B[0][-1]
    if grande or r.random() < .35: a = o - s * 13.; b = fin - np.array([s * r.uniform(50., 62.), r.uniform(4., 14.)]); Q = [at(a, Df - 6.), at(a - s * 7., Df + D * .5), at(a + s * 6., Df + D * .9), b]; B.append(aerodromo._arco(Q, 50., 8.)) if s * (b[0] - a) > 12. else None
    F["escollera"] = B; F["boca_mar"] = (fin, B[1][-1] if len(B) > 1 else fin - np.array([s * 56., 6.]), s); F["mar"] = np.vstack([B[0], B[1][::-1] if len(B) > 1 else np.array([at(o - s * 20., Df + D), at(o - s * 20., Df)])]); F["fuera_mar"] = D


# ---------------------------------------------------------------- la obra
def _levanta(r, F, L):
    from .alveolos import amuebla
    O, P, est, Df, b = F["obra"], F["P"], F["estilo"], F["Df"], F["bando"]; xa, xb = P[0, 0], P[1, 0]; Q = np.array([[xa, Df - .3], [xa, 0.], [xb, 0.], [xb, Df - .3]]); O.cadena(Q, est, False, [(1, -xa, F["U"])]); bases.entrada(r, F, L); [O.muro(a, b, k, "tabique", remate=True) for a, b, k in F["interiores"]]; O.sella()
    for q in O.Q:                                              # los últimos paños de cada costado se levantan sobre el cajón del muelle, no en el agua que hay debajo
        if q[2] > Df - 16.: q[5].update(modo="cota", dy=COTA - .03)
    _cantil(r, F)
    for q in F["fila"]: O.pon(q["n"], *q["c"], q["g"], centro=True, modo="casa", tag="casa")
    aerodromo._vigias(r, F); [amuebla(O, F, Z) for Z in F["alveolos"]]; _muelle(r, F); aerodromo._deposito(r, F); aerodromo._luminarias(r, F); bases.suelo(r, F, L)
    for nom, q, w in F["pav"]: O.manchas += aerodromo._banda(q, w + 3., "hormigón")
    O.sella(True); bases.rastro(r, F, L)


def _cantil(r, F):
    """El borde: cajones de 20 m en línea, espigones, rampa de botadura, y a lo largo de todo el borde lo que necesita un barco para atracar."""
    O, P, Df = F["obra"], F["P"], F["Df"]; xa, xb = P[0, 0], P[1, 0]; alto = COTA - 4.02; pon = lambda n, x, z, y=0., dy=alto, tag="muelle", **k: O.pon(n, x, z, y, centro=False, modo="cota", dy=dy, tag=tag, cubre=True, **k); ra = F["rampa"]; n = "PierConcrete_01_20m"
    if not mio(n): return
    x = xa + 10.; fo, mo = F["foso"], F["mole"]
    while x < xb - 5.:
        if fo and fo[0] < x < fo[1]: x += 20.; continue
        if ra and abs(x - ra[0]) < 9.9: [pon("PierConcrete_01_slipway", x + o, Df - 4.05) for o in (-5., 5.)]
        else: pon(n, x, Df - 4.05)
        x += 20.
    borde = [((xa + .5, Df), (xb - .5, Df), 0.)] if not fo else [((xa + .5, Df), (fo[0] - .5, Df), 0.), ((fo[1] + .5, Df), (xb - .5, Df), 0.)]          # cada tramo atracable: (de, a, hacia dónde mira)
    if fo:
        x0, x1, z0 = fo; [pon(n, x_, z0 - 4.05) for x_ in np.arange(x0 + 10., x1, 20.)]; [pon(n, x_, z_, y_) for x_, y_ in ((x0 - 4.05, 90.), (x1 + 4.05, -90.)) for z_ in np.arange(z0 + 1.9, Df - 8., 20.)]
        borde += [((x0, z0 + 1.), (x0, Df - 1.), 90.), ((x1, z0 + 1.), (x1, Df - 1.), -90.), ((x0 + 1., z0), (x1 - 1., z0), 0.)]
    if mo:
        xm, wm, lm = mo; z9 = Df + lm; [pon(n, x_, z9 - 4.05) for x_ in np.arange(xm - wm / 2 + 10., xm + wm / 2, 20.)]
        [pon(n, x_, z_, y_) for x_, y_ in ((xm - wm / 2 + 4.05, -90.), (xm + wm / 2 - 4.05, 90.)) for z_ in np.arange(Df + 10., z9 - 9., 20.)]
        borde += [((xm + wm / 2, Df + 3.), (xm + wm / 2, z9 - 1.), 90.), ((xm - wm / 2, Df + 3.), (xm - wm / 2, z9 - 1.), -90.), ((xm - wm / 2 + 1., z9), (xm + wm / 2 - 1., z9), 0.)]
    for x, l in F["espigones"]:
        z = Df + 10.
        while z < Df + l - 1.: pon(n, x, z, 90.); z += 20.
        borde += [((x + 4.05, Df + 5.), (x + 4.05, Df + l - 1.), 90.), ((x - 4.05, Df + 5.), (x - 4.05, Df + l - 1.), -90.)]
        F["pav"].append(("RG_Runway_10m", np.array([[x, Df - 6.], [x, Df + l - 1.2]]), 6.8)) if False else None
        if piezas("foco", F["bando"]): O.pon("LampStreet_E_01_6m", x, Df + l - 1.4, 0., centro=True, modo="cota", dy=COTA, tag="farola")
    F["atraque"] = borde; tapado = lambda x: any(abs(x - e) < 6. for e, _ in F["espigones"]) or bool(ra and abs(x - ra[0]) < 11.) or bool(mo and abs(x - mo[0]) < mo[1] / 2 + 1.)
    for i, (a, c, g) in enumerate(borde):
        a, c = np.array(a), np.array(c); l = np.linalg.norm(c - a); v = (c - a) / l; m = rot(g)[:, 1]
        # los bolardos y las defensas ya vienen con cada cajón
        for t in np.arange(l * .5 if l < 60 else 22., l - 6., 52.):
            p = a + v * t
            if abs(p[1] - Df) > .1 or not tapado(p[0]): O.pon("Ladder_Pier_520_B", *(p + m * .02), g, modo="cota", dy=COTA, cubre=True, tag="muelle"); O.pon("LifeBuoy_01_stand", *(p - m * 1.1 + v * 1.4), g, centro=True, modo="cota", dy=COTA, tag="muelle")


def _mole(r, F, C, G, raíl):
    """El muelle ancho: carril y grúa a cada banda (a una sola si es estrecho) y las manzanas de contenedores por el centro, con paso para el camión a los dos lados."""
    O, Df = F["obra"], F["Df"]; xm, wm, lm = F["mole"]; z0, z9 = Df + 7., Df + lm - 9.; g = str(r.choice(G)) if G else None; lados = (-1, 1) if wm > 50 else (1 if r.random() < .5 else -1,)
    for sg in lados:
        e1, e2 = xm + sg * (wm / 2 - 9.6), xm + sg * (wm / 2 - 18.4); k = int((z9 - z0) // 8.)
        if raíl: [O.pon("HarborRail_01_8m", x, z0 + 4. + 8. * i, 90., modo="recto", cubre=True, dy=.012, tag="carril") for x in (e1, e2) for i in range(k)]
        z = z0 + r.uniform(9., 20.)
        while g and z < z9 - 8.: O.pon(g, (e1 + e2) / 2, z, 90. * sg, centro=True, modo="recto", tag="grúa"); z += r.uniform(48., 70.)
    if not C: return
    xc = xm if wm > 50 else xm - lados[0] * (wm / 2 - 13.4); X = (xc - 3.25, xc + 3.25) if wm > 50 else (xc,); z = z0 + r.uniform(5., 10.)
    while z < z9 - 9.:
        k = int(r.integers(3, 8)); k = min(k, int((z9 - 2. - z) // 2.72)); lote = str(r.choice(C)); pico = r.uniform(0, max(k - 1, 1))
        for x in X:
            for i in range(k):
                if i in (0, k - 1) and r.random() < .18: continue
                Z = z + 1.36 + i * 2.72 + r.normal(0, .04); n = lote if r.random() < .72 else str(r.choice(C)); y = 90. if r.random() < .5 else 270.
                if O.pon(n, x + r.normal(0, .06), Z, y, centro=True, modo="recto", tag="contenedor") is None: continue
                for h in (1, 2):
                    if r.random() > .74 - .16 * abs(i - pico) - .42 * (h - 1): break
                    O.pon(lote if r.random() < .72 else str(r.choice(C)), x, Z, y, centro=True, modo="recto", cubre=True, dy=2.61 * h, tag="encima")
        z += k * 2.72 + r.uniform(6., 16.)


def _muelle(r, F):
    """La explanada: grúas sobre su carril, manzanas de contenedores militares, palés junto a las puertas de los tinglados y la rampa con sus lanchas."""
    O, P, Df, b, ap = F["obra"], F["P"], F["Df"], F["bando"], F["ap"]; xa, xb = P[0, 0], P[1, 0]; grande = F["tipo_puerto"] == "base naval"; ra = F["rampa"]; z1, z2 = Df - 9.6, Df - 18.4; a, c = xa + 9., xb - 9.
    if ra: a, c = (a, ra[0] - 15.) if ra[1] > 0 else (ra[0] + 15., c)
    fo, mo = F["foso"], F["mole"]
    if fo: a, c = (a, min(c, fo[0] - 12.)) if F["sb"] > 0 else (max(a, fo[1] + 12.), c)
    xa, xb = (xa, xb) if not fo else (xa, fo[0] - 6.) if F["sb"] > 0 else (fo[1] + 6., xb)
    G = [n for n in GRUAS if mio(n)]; raíl = mio("HarborRail_01_8m") and (grande or r.random() < .5) and G
    if raíl:
        k = int((c - a) // 8.); x0 = (a + c) / 2 - k * 4. + 4.; [O.pon("HarborRail_01_8m", x0 + 8. * i, z, 0., modo="recto", cubre=True, dy=.012, tag="carril") for z in (z1, z2) for i in range(k)]; [O.pon("HarborRail_01_4m_end", x0 + e, z, 0. if e > 0 else 180., modo="recto", tag="carril") for z in (z1, z2) for e in (-6., 8. * k - 2.)]
        g = str(r.choice(G)); x = a + r.uniform(16, 28); j = 0
        while x < c - 12. and j < (3 if grande else 1): j += O.pon(g, x, (z1 + z2) / 2, 180. if r.random() < .5 else 0., centro=True, modo="recto", tag="grúa") is not None; x += r.uniform(56, 84)
    # manzanas de contenedores: por lotes, a lo largo de la explanada, sin tocar el eje ni las puertas de los tinglados
    C = [n for n in CAJAS[b] if mio(n)]; zc = Df - ap + 5.6; puertas = [(q["c"][0], q["w"] / 2 * .55) for q in F["fila"]]; ramales = [float(v["Q"][-1][0]) for v in F["viales"][2:]]; ocupado = lambda x, m: abs(x) < 7. + m or any(abs(x - p) < h + m for p, h in puertas) and grande is False
    if C:
        x = xa + r.uniform(7., 12.); hondo = zc + 6.5 + 3.1 < z2 - 1.4; lote = str(r.choice(C))
        while x < xb - 8.:                                     # manzanas de dos en fondo y de tres a siete de frente; entre ellas, una calle o un claro para maniobrar
            k = int(r.integers(3, 8 if grande else 6)); m = k * 2.72 / 2
            while k >= 3 and (ocupado(x + m, m) or any(abs(x + m - p) < 5.4 + m for p in ramales) or any(abs(x + m - p) < h * .7 + m * .6 for p, h in puertas) or x + 2 * m > xb - 6.): k -= 1; m = k * 2.72 / 2
            if k < 3: x += 3.; continue
            lote = lote if r.random() < .35 else str(r.choice(C)); pico = r.uniform(0, k - 1)
            for z in (zc, zc + 6.5)[:2 if hondo and r.random() < .8 else 1]:
                for i in range(k):
                    if i in (0, k - 1) and r.random() < .16: continue
                    X = x + 1.36 + i * 2.72 + r.normal(0, .04); n = lote if r.random() < .72 else str(r.choice(C)); y = 0. if r.random() < .5 else 180.; Z = z + r.normal(0, .08)
                    if O.pon(n, X, Z, y, centro=True, modo="recto", tag="contenedor") is None: continue
                    for h in range(1, 3 if grande else 2):      # se apila más en el corazón de la manzana que en los bordes
                        if r.random() > .78 - .16 * abs(i - pico) - .42 * (h - 1): break
                        O.pon(lote if r.random() < .72 else str(r.choice(C)), X + r.normal(0, .03), Z, y, centro=True, modo="recto", cubre=True, dy=2.61 * h, tag="encima")
            x += 2 * m + (r.uniform(5.5, 8.) if r.random() < .6 else r.uniform(14., 30.))
    if mo and grande: _mole(r, F, C, G, bool(raíl))
    for q in F["fila"]:                                        # lo que espera a entrar o a embarcar, contra los costados de cada portón
        for sg in (-1, 1):
            x = q["c"][0] + sg * (q["w"] / 2 - 2.6); z = Df - ap + 1.6
            for t in [("palé munición", "palé", "cajón grande", "bidón lleno", "ración", "carrete", "palé combustible")[i] for i in r.permutation(7)[:int(r.integers(2, 5))]]:
                if piezas(t, b): n = O.nombre(t); B = box(n); O.pon(n, x - sg * (B[3] - B[0]) / 2, z + (B[5] - B[2]) / 2, r.normal(0, 3), centro=True) is not None and (x := x - sg * (B[3] - B[0] + r.uniform(.2, .8)))
    for x0_, l in F["espigones"]:                              # sobre cada espigón, a un lado y dejando paso, lo de la maniobra
        z = Df + r.uniform(8, 14); sg = 1. if r.random() < .5 else -1.
        while z < Df + l - 8.:
            t = str(r.choice(["cajón", "palé", "bidón lleno", "carrete", "palé munición"]))
            if piezas(t, b): O.pon(O.nombre(t), x0_ + sg * 2.1, z, 90. + r.normal(0, 4), centro=True, modo="cota", dy=COTA - .05, tag="muelle")
            z += r.uniform(9, 24)
        if mio("HarborWinch_01") and r.random() < .7: O.pon("HarborWinch_01", x0_ - sg * 1.9, Df + l - 6., 90. * sg, centro=True, modo="cota", dy=COTA - .05, tag="muelle")
    if ra:                                                     # la rampa: varadero, remolques y una caseta
        x, s = ra; z = Df - 13.; [O.pon("BoatTrailer_01", x + o, z - 2. - abs(o) * .2, r.normal(0, 6), centro=True) for o in (-6.5, -2.6, 2.4) if mio("BoatTrailer_01") and r.random() < .8]; O.pon("BoatWreck_01", x + s * 7.6, z - 4., r.uniform(-20, 20), centro=True); [O.pon(O.nombre(t), x + s * 9.4, z + v, 90. * s, centro=True) for t, v in (("bidón", 1.), ("cajón", 3.), ("neumático", -8.)) if piezas(t, b)]


# ---------------------------------------------------------------- el sitio
def _costa(W):
    """La línea de costa de la tierra principal, en puntos cada 12 m con su dirección media: (punto, rumbo hacia el mar)."""
    from .costa import mar
    M = mar(W)
    if not M.any(): return np.zeros((0, 2)), np.zeros((0, 2))
    k = 4; A = nd.gaussian_filter(np.where(M, np.minimum(W.H, -.01), np.maximum(W.H, .01)), 2.)[::k, ::k]; l = nd.label(~M[::k, ::k])[0]; n = np.bincount(l.ravel()); n[0] = 0; tierra = l == n.argmax(); P, D = [], []; dt = nd.distance_transform_edt(~tierra)
    for q in find_contours(A, 0.):
        p = q[:, ::-1] * k * CELL
        if len(p) < 20: continue
        p = resample(p, 4.)
        if len(p) < 40: continue
        s = np.c_[nd.gaussian_filter1d(p[:, 0], 14., mode="nearest"), nd.gaussian_filter1d(p[:, 1], 14., mode="nearest")]; t = np.gradient(s, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1), 1e-6)[:, None]; m = np.c_[-t[:, 1], t[:, 0]]; h = bil(W.H, np.clip(s + m * 40, 0, W.cfg.size - 2)) - bil(W.H, np.clip(s - m * 40, 0, W.cfg.size - 2)); m = np.where((h > 0)[:, None], -m, m); e = s[::3]; ij = np.clip((e / (k * CELL)).astype(int), 0, tierra.shape[0] - 1); ok = dt[ij[:, 1], ij[:, 0]] < 6; P.append(e[ok]); D.append(m[::3][ok])
    return (np.vstack(P), np.vstack(D)) if P else (np.zeros((0, 2)), np.zeros((0, 2)))


def busca(W, F, r, C, veto=(), cerca=700., peso=500.):
    """Prueba el proyecto en toda la costa: gana el frente donde el terreno está ya a la altura del muelle, el agua empieza donde debe y hay un pueblo a mano sin caerle encima."""
    P, D = C; xa, xb, Df = F["P"][0, 0], F["P"][1, 0], F["Df"]; cx = (xa + xb) / 2; Dm = F["fuera_mar"]; out = []
    if not len(P): return out
    from .escalones import cotas
    alza = float(cotas(F, np.zeros((1, 2)))[0])                # la cota de la puerta: la del muelle, salvo si el puerto va escalonado
    u, z = np.meshgrid(np.linspace(xa - 4, xb + 4, 13), np.linspace(-14, Df - 8, 9)); T = np.c_[u.ravel(), z.ravel()]; u, z = np.meshgrid(np.linspace(xa - 10, xb + 10, 13), np.linspace(Df + 14, Df + Dm + 14, 8)); A = np.c_[u.ravel(), z.ravel()]; u, z = np.meshgrid(np.linspace(xa * .6, xb * .6, 7), np.linspace(-60, -16, 3)); E = np.c_[u.ravel(), z.ravel()]; S = W.cfg.size; Y = cotas(F, T)
    for i in range(0, len(P)):
        for da in (-8., 8.) if i % 2 else (0.,):
            d = D[i]; a = -np.degrees(np.arctan2(-d[0], d[1])) + da; R = rot(a); g0 = P[i] - R @ np.array([cx, Df])
            for of in (-14., 0., 12.):
                g = g0 + R[:, 1] * of; t = g + T @ R.T; m = g + A @ R.T
                if (t < 46).any() or (t > S - 46).any() or (m < 24).any() or (m > S - 24).any(): continue
                h = bil(W.H, t); s = bil(W.H, m)
                if (h < .3).mean() > .3 or (s > -.2).mean() > .22 or min(np.linalg.norm(t - N["p"], axis=1).min() - N["r"] for N in W.nuclei or [{"p": np.array([1e5, 1e5]), "r": 0.}]) < 34: continue
                if any(fuera(v, t).min() < 70 for v in veto): continue          # a los lados del recinto, no solo a sus esquinas: la puerta del puerto no puede dar al costado de una pista
                if W.river_d[tuple(np.clip((t[:, ::-1] / CELL).astype(int), 0, W.n - 1).T)].min() < 34: continue
                q = np.abs(h - Y); pu = min([np.linalg.norm(g - N["p"]) - N["r"] for N in W.nuclei] or [500.]); e = float(q.mean() * 1. + np.percentile(q, 92) * .5 + (s > -.5).mean() * 7. + np.maximum(-s - 14., 0).mean() * .3 + np.maximum(bil(W.H, g + E @ R.T) - alza - 9., 0).mean() * .35 + max(pu - cerca, 0) / peso + r.random() * .4); out.append((e, float(a), g))
    from .militar import abierta
    C = []
    for q in sorted(out, key=lambda t: t[0])[:240]:            # la mejor costa no sirve si la puerta da a una playa sin salida o a otro brazo de mar
        if abierta(W, q[2], -rot(q[1])[:, 1], 34.): C.append(q)
        if len(C) == 6: break
    return C


def nivela(W, F, a, g):
    """Explanada a cota de muelle, cantil a plomo bajo los cajones, dársena dragada y el caballón de la escollera."""
    from .escalones import perfil
    R = rot(a); xa, xb, Df = F["P"][0, 0], F["P"][1, 0], F["Df"]; Q = np.vstack([F["P"], F["mar"], *F["escollera"]]); M = g + Q @ R.T; lo = np.maximum(((M.min(0) - 90) / CELL).astype(int), 0); hi = np.minimum(((M.max(0) + 90) / CELL).astype(int) + 1, W.n); w = (slice(lo[1], hi[1]), slice(lo[0], hi[0])); Z, X = np.mgrid[w]; p = np.stack([X * CELL - g[0], Z * CELL - g[1]], -1); u, v = p @ R[:, 0], p @ R[:, 1]; H = W.H[w].astype(float); H0 = H.copy()
    # tierra: dentro, cota; fuera, talud hasta el terreno
    dx = np.maximum(np.maximum(xa - 5. - u, u - xb - 5.), 0.); dz = np.maximum(np.maximum(-5. - v, v - Df + 5.6), 0.); D = np.hypot(dx, dz); s = v - Df; caja = lambda x0, x1, y0, y1: (lambda a, b: np.hypot(np.maximum(a, 0.), np.maximum(b, 0.)) + np.minimum(np.maximum(a, b), 0.))(np.abs(u - (x0 + x1) / 2) - (x1 - x0) / 2, np.abs(v - (y0 + y1) / 2) - (y1 - y0) / 2)
    if F["mole"]: xm, wm, lm = F["mole"]; s = np.minimum(s, caja(xm - wm / 2, xm + wm / 2, Df - 30., Df + lm))
    if F["foso"]: s = np.maximum(s, -caja(F["foso"][0], F["foso"][1], F["foso"][2], Df + 40.))
    ab = np.interp(D, [0, 3, 12, 70], [0, .1, 4.3, 32.]); Y = perfil(F, u, v) if "niveles" in F else COTA; T = np.clip(H, Y - ab, Y + ab); f = np.where(v < Df - 5.6, smooth01((66. - D) / 14.), smooth01((26. - dx) / 12.) * (dz < .01)); L = H + (T - H) * f; L = np.where((dx < .01) & (v > -5.) & (s < -5.6), Y - .02 if "niveles" not in F else Y, L)
    # el agua: fondo de dársena delante del cantil y alrededor de los espigones
    lf = F["fuera_mar"]; dentro = smooth01((s + 5.4) / 3.4) * (1 - smooth01((np.maximum(xa - u, u - xb) - 4.) / 24.)) * (1 - smooth01((v - Df - lf - 10.) / 40.)); fondo = FONDO + .18 * np.sin(u / 17.) * np.sin(v / 13.); sube = 1 - smooth01((v - Df - lf + 24.) / 46.); L = np.where(s > -5.6, L * (1 - dentro) + np.where(L > fondo, fondo, L + (fondo - L) * sube) * dentro, L); c = np.stack([u, v], -1)          # donde el mar ya es más hondo, el fondo se une con una rampa, no con un escalón
    for B in F["escollera"]:
        q = resample(B, 2.); d = np.sqrt(((c[..., None, :] - q[::2]) ** 2).sum(-1)).min(-1); base = np.where(d < 12.5, -4.7, -4.7 - (d - 12.5) * .55); L = np.where(L < base, base, L); tapa = -4.4 + np.maximum(d - 12., 0) * .5; L = np.where((d < 30.) & (L > tapa) & (v > Df + 14.), L + (tapa - L) * smooth01((v - Df - 14.) / 20.) * smooth01((30. - d) / 12.), L)
    if F["rampa"]: x = F["rampa"][0]; m = (np.abs(u - x) < 9.2) & (v > Df - 9.) & (v < Df + 3.); L = np.where(m, np.minimum(L, np.interp(v, [Df - 9., Df + 3.], [COTA - .3, -3.])), L)
    pega(W, w, L, "puerto"); m = (dx < .01) & (v > 0) & (v < Df - 6); q = np.abs(L - H0)[m]; return float(q.mean()), float(np.percentile(q, 97))


def _baja(F, R, g):
    """Escollera, balizas y faro, ya en coordenadas del proyecto: piezas a cota absoluta."""
    O, r = F["obra"], F["r"]; n = "BreakwaterStone_01_stack_wall"
    if not mio(n): return
    for B in F["escollera"]:
        q = resample(B, 1.); l = len(q); k = max(2, int(np.ceil((l - 12.) / 31.))); s = np.linspace(18., l - 19., k)
        for j, t in enumerate(s): i = int(np.clip(t, 1, l - 2)); v = q[min(i + 6, l - 1)] - q[max(i - 6, 0)]; O.pon(n, *q[i], bear(v) - 90. + (180. if r.random() < .5 else 0.) + r.normal(0, 2.), centro=True, modo="cota", dy=COTA - 7.6 + r.normal(0, .25), cubre=True, tag="escollera")
        e = q[-1]; v = q[-1] - q[-14]; v /= np.linalg.norm(v)
        if B is F["escollera"][0] and mio("LighthouseSmall_01") and F["tipo_puerto"] != "apostadero": O.pon("LighthouseSmall_01", *(e - v * 13.), bear(-v), centro=True, modo="cota", dy=COTA - .4, cubre=True, tag="faro")
    a, b, s = F["boca_mar"]
    for p, q_, nom in ((a, b, "Buoy_01_green" if s > 0 else "Buoy_01_red"), (b, a, "Buoy_01_red" if s > 0 else "Buoy_01_green")): u = (q_ - p) / max(np.linalg.norm(q_ - p), 1e-6); O.pon(nom, *(p + u * 13. + [0, 6.]), r.uniform(0, 360), centro=True, modo="cota", dy=-.1, cubre=True, tag="baliza")
    if mio("MooringDolphin_01"):                               # duques de alba en la punta de los espigones, para el barco que no cabe entero
        for x, l in F["espigones"]: [O.pon("MooringDolphin_01", x + r.normal(0, .3), F["Df"] + l + o, 0., centro=True, modo="cota", dy=.6, cubre=True, tag="muelle") for o in ((9., 19.) if r.random() < .5 else (10.,))]


def decide(W, r):
    """Hay puerto si se pide, o si el mapa tiene costa de verdad y guarnición que la guarde."""
    if W.cfg.militar <= 0 and not getattr(W, "ensayo_red", False): return []
    q = str(getattr(W.cfg, "puerto_naval", "auto") or "auto"); agua = float((W.H < -1).mean()); km2 = float((W.H > 1).mean()) * (W.cfg.size / 1000) ** 2
    if q in ("no", "0") or agua < .01: return []
    if q != "auto": return ["base naval", "apostadero"] if q in ("base", "base naval", "si", "sí") else ["apostadero"]
    if W.cfg.militar <= 0 or agua < .06 or km2 < 6 or r.random() > .62: return []
    return ["base naval", "apostadero"] if r.random() < (.35 if km2 < 12 else .6) else ["apostadero"]


def trazar(W):
    """Decide, proyecta, busca sitio y hace el terreno. Va justo detrás del aeródromo."""
    from . import militar
    r = rng(W.cfg, "puerto naval"); C = decide(W, r)
    if not C: return
    if getattr(W, "mil", None) is None: militar.reparto(W)
    b = W.mil["bando"]; costa = _costa(W); mejor = None; V = [f["todo"] for f in W.reservas]; pedido = str(getattr(W.cfg, "puerto_naval", "auto")) != "auto"
    for cl in C:
        for i, l in enumerate(LARGOS[cl]):
            F = next((f for f in (proyecta(r, cl, b, l) for _ in range(8)) if f and bases.limpia(f)), None)
            if F is None: continue
            for e, a, g in busca(W, F, r, costa, V)[:1]:
                t = e + .5 * i + (0. if cl == C[0] else 3.)
                if mejor is None or t < mejor[0]: mejor = (t, F, a, g, e)
            if mejor and mejor[4] < 3.2: break
        if mejor and mejor[4] < 6.: break
    if mejor is None or mejor[4] > (22. if pedido else 11.): W.log["puerto naval"] = "la costa no lo admite"; return
    _, F, a, g, e = mejor; R = rot(a); mv = nivela(W, F, a, g); _baja(F, R, g); W._mar = None; aerodromo.registra(W, F, a, g, mv, 46., "puerto naval"); F["anexos"] = [F["g"] + F["mar"] @ R.T]
    W.log["puerto naval"] = {"clase": F["tipo_puerto"], "muelle": F["largo"], "espigones": len(F["espigones"]), "desmonte": F["desmonte"], "máx": round(mv[1], 1), "bando": b}
