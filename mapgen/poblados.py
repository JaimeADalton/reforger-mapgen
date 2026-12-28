"""Forma de cada poblado: cómo crecen sus calles, a qué distancia de ellas se levanta la casa, cuánto se separan los vecinos y con qué se cierra cada uno.

El entorno da los pesos y el sitio decide: en ladera el pueblo se escalona, junto al agua mira al canal, en el llano se abre en damero. Dos pueblos
del mismo mapa pueden tener formas distintas."""
from dataclasses import dataclass

import numpy as np

from .caracter import aprieta
from .core import near, rng, slope_deg
from scipy import ndimage as nd


@dataclass(frozen=True)
class Forma:
    ret: tuple = (3.4, 9.)             # retranqueo de la fachada al borde de la calzada, m
    hueco: tuple = (11., .75, 1.8)     # separación entre casas: mediana, dispersión y mínimo
    suelto: float = .12                # parte de casas giradas respecto a la calle
    fino: bool = False                 # posición continua: fachadas casi en línea
    m: float = 2.                      # margen libre entre huellas
    cuesta: float = 13.                # pendiente máxima bajo la casa
    frente: float = 34.                # metros de vía por casa
    largo: tuple = (70., 190.)         # largo de cada calle nueva
    quiebro: float = .09               # desvío del arranque y del trazado, rad
    boca: float = 40.                  # distancia entre bocacalles
    holgura: float = 24.               # separación con otras calles
    nivel: float = 6.                  # peso de seguir la curva de nivel
    rampa: float = .2
    recto: bool = False                # damero
    radio: float = 1.
    anexo: float = .56
    solar: tuple = ((4., 13.), (12., 28.))          # fondo libre a los lados y detrás
    cerca: str = "propia"


FORMA = {
    "calle": Forma(),
    "aldea": Forma(ret=(4., 11.), hueco=(15., .6, 3.), suelto=.34, quiebro=.17, boca=34., largo=(50., 140.)),
    "recintos": Forma(ret=(4.5, 9.), hueco=(17., .3, 11.), suelto=.05, frente=44., quiebro=.12, boca=36., largo=(60., 170.), radio=1.12, anexo=.7, solar=((5.5, 11.), (12., 25.)), cerca="alta"),
    "apiñado": Forma(ret=(1.1, 2.3), hueco=(2.3, .22, 1.5), suelto=.02, fino=True, m=.62, cuesta=16., frente=19., largo=(34., 105.), quiebro=.2, boca=25., holgura=17., rampa=.24, radio=.78, anexo=.16, solar=((.6, 2.2), (5., 13.)), cerca="trasera"),
    "escalonado": Forma(ret=(1.5, 3.6), hueco=(4.2, .5, 1.7), suelto=.04, fino=True, m=.8, cuesta=19., frente=24., largo=(60., 170.), quiebro=.13, boca=27., holgura=19., nivel=15., rampa=.26, radio=.88, anexo=.3, solar=((1.2, 4.), (6., 15.)), cerca="trasera"),
    "canal": Forma(ret=(2.6, 6.), hueco=(7., .55, 2.4), suelto=.07, frente=26., largo=(60., 170.), boca=32., anexo=.6, solar=((3., 8.), (14., 34.))),
    "disperso": Forma(ret=(9., 27.), hueco=(34., .45, 16.), suelto=.42, frente=62., largo=(80., 220.), quiebro=.15, boca=52., radio=1.25, anexo=.8, solar=((9., 22.), (18., 40.)), cerca="abierta"),
    "malla": Forma(ret=(2.4, 5.6), hueco=(6.5, .5, 2.2), suelto=.02, fino=True, m=1.2, frente=30., largo=(170., 400.), quiebro=.012, boca=62., holgura=46., recto=True, radio=1.15, anexo=.44, solar=((2.5, 7.), (12., 24.))),
}


def assign(W):
    """Una forma por pueblo; el sitio corrige los pesos del entorno."""
    r = rng(W.cfg, "formas de poblado"); base = W.ent.get("morfología") or {"calle": 1.}; car = (W.ent.get("carácter") or {}).get("formas", {}); sl = nd.gaussian_filter(slope_deg(nd.gaussian_filter(W.H, 2)), 6); usadas = {}
    if str(W.cfg.trazado) not in ("auto", *FORMA): raise ValueError(f"trazado desconocido: {W.cfg.trazado}. Hay {', '.join(FORMA)}")
    for N in sorted(W.nuclei, key=lambda q: -q["size"]):
        p, s = N["p"], N["size"]; z = p + np.random.default_rng(1).normal(0, N["r"] * .55, (160, 2)); g = float(near(sl, z).mean()); agua = float(near(W.river_d, z).min()); w = {**base}; w.setdefault("calle", .06)
        if "escalonado" not in w and g > 7.5: w["escalonado"] = .5 * sum(base.values())
        [w.setdefault(k, .16 * sum(base.values())) for k, x in car.items() if x > 1.5]          # el carácter de la comarca puede traer una forma que el entorno no traía
        for k in w:
            w[k] *= car.get(k, 1.)
            w[k] *= {"escalonado": np.clip((g - 4) / 4, .02, 2.2), "canal": 2.2 if agua < 60 else .08, "malla": (1.3 if g < 4.5 else .15) * (1. if s >= 26 else .12), "apiñado": 1. if s >= 11 else .25, "disperso": 1.5 if s < 22 else .35}.get(k, 1.) * .62 ** usadas.get(k, 0)
        T = str(W.cfg.trazado)
        if T != "auto": w[T] = max(sum(w.values()) * {"canal": 9. if agua < 160 else .3, "escalonado": 9. if g > 2.5 else .8, "malla": 9. if g < 9. else .8}.get(T, 9.), 1e-6)          # manda el trazado pedido, salvo donde el sitio no lo admite
        k = list(w); v = np.array([w[a] for a in k], float); k = str(r.choice(k, p=v / v.sum())); usadas[k] = usadas.get(k, 0) + 1; N["forma"] = k; aprieta(W, N, r); N["r"] *= FORMA[k].radio * float(np.clip(N["prieto"] ** .55, .58, 1.22))
    W.log["formas"] = usadas


CASA = {"forja": ("tapia", "tapia blanca", "ladrillo", "hormigón", "piedra", "seto"), "seto": None, "madera": ("palos", "seto", "piedra", "estacas"), "palos": ("madera", "seto", "estacas"), "estacas": ("madera", "palos", "seto"), "piedra": ("seto", "palos", "madera")}          # qué cercas laterales admite cada frente; lo demás se hace todo del mismo material


def coherencia(units, dado, sigue=.74):
    """Un solar se cierra con un solo material (o con un frente que case con él), y los vecinos se copian: el material cambia por grupos de casas, no a cada linde."""
    hecho = set()
    for i, u in enumerate(units):
        if u.get("abierto") or u.get("mal") or len(u.get("P", ())) < 3: continue
        r = dado("vecindad", u["c"])
        V = [units[e[1]] for e in u["E"] if e[0] == "vecino" and e[1] in hecho and units[e[1]].get("lado")]
        if V and u.get("lado") and u["oficio"] not in ("industria", "oficina", "militar") and r.random() < sigue: w = V[int(r.integers(len(V)))]; u["lado"] = w["lado"]
        if u.get("lado"): u["fondo"] = u["lado"] if u.get("fondo") else u.get("fondo")
        elif u.get("fondo"): u["lado"] = u["fondo"]
        a, b = u.get("frente"), u.get("lado")
        if a and b and a != b and CASA.get(a, ()) is not None and b not in CASA.get(a, ()): u["frente"] = b
        hecho.add(i)


def cerca(F, u, N, r, fe, STYLE):
    """Con qué se cierra el solar según la forma del poblado."""
    if F.cerca == "alta":                                      # recinto: muro ciego por los cuatro lados y un portón
        alto = [k for k in ("adobe alto", "tapial", "adobe") if k in STYLE]; st = str(r.choice(alto[:2])) if alto and r.random() < .62 else fe(); u["frente"] = u["lado"] = u["fondo"] = st
    elif F.cerca == "trasera": u["frente"] = fe() if r.random() < .1 else None; u["lado"] = u["fondo"] = fe() if r.random() < .8 else None
    elif F.cerca == "abierta": u["lado"] = u["fondo"] = fe() if r.random() < .6 else None; u["frente"] = fe() if u["lado"] and r.random() < .75 else None
    else: u["frente"] = fe() if r.random() < .9 else None; u["lado"] = fe(); u["fondo"] = u["lado"]
