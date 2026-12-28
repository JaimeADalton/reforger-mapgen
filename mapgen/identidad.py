"""Carácter de cada pueblo. No se sortea adorno a adorno: el papel sale del sitio (mar, río, monte, vega, cabecera) y de él,
los oficios, los cercados que se ven, el caserío, el árbol de la calle, el firme de las callejas y el motivo de la plaza."""
import numpy as np

from .core import azar, has, near, rng

H_ = lambda s: [n for n in s.split() if has(n)]
CASAS = {"claras": H_("House_Village_E_1I01_beige House_Village_E_1I02_white House_Village_E_1I03_yellow House_Village_E_1I08t_white House_Village_E_1L03t_yellow House_Village_E_1I01_beige_V2 House_Village_E_1I06_white House_Village_E_1L02t"), "teja y ladrillo": H_("House_Village_E_1I01 House_Village_E_1I03 House_Village_E_1I05s House_Village_E_1I05t House_Village_E_1I06_brown House_Village_E_1L03t House_Village_E_1I08t House_Village_E_1I01_V2"),
         "madera": H_("House_Wooden_E_1I01 House_Wooden_E_1I02 House_Wooden_E_1I01_panels House_Wooden_USSR_1I01 House_Wooden_USSR_1I01_panels House_Village_E_1I04sr House_Village_E_1I04sf Cottage_E_01"), "colores": H_("House_Village_E_1I04sr_green House_Village_E_1I04sf_red House_Village_E_1I04t_green House_Village_E_1I04sf_green House_Village_E_1I04sr_red House_Village_E_1I03_yellow House_Village_E_1I04t_red House_Village_E_1L03t_yellow"), "sierra": H_("House_Mountain_E_1I01_short House_Mountain_E_1I01 House_Wooden_E_1I02 House_Village_E_1L02t House_Village_E_1I06 House_Village_E_1I02")}
PAPEL = {  # oficios que pesan más, cercados propios, caseríos, árboles, callejas, plaza
    "marinero": ({"pescador": 5., "jubilados": 1.4, "criador": .4}, "estacas tabla malla madera", ("claras", "colores"), "t_populus_nigra_3s t_sorbus_aucuparia_2s t_betula_pendula_2s", ("empedrado", "zahorra"), ("estatua", "mercado", "fuente")),
    "ribereño": ({"pescador": 1.6, "hortelano": 1.8, "familia": 1.2}, "piedra tapia forja madera", ("teja y ladrillo", "claras"), "t_tilia_cordata_3s t_alnus_glutinosa_3s t_salix_fragilis_2s", ("empedrado", "zahorra"), ("fuente", "árbol", "terraza")),
    "serrano": ({"leñador": 3., "criador": 1.6, "jubilados": .6, "mecánico": .7}, "piedra palos madera", ("sierra", "madera"), "t_carpinus_betulus_3s t_sorbus_aucuparia_2s t_betula_pendula_3s", ("sendero", "empedrado"), ("árbol", "fuente", "monolito")),
    "labrador": ({"criador": 2.2, "hortelano": 2., "mecánico": 1.2}, "piedra palos estacas malla", ("teja y ladrillo", "madera", "sierra"), "t_carpinus_betulus_2s t_malus_domestica_2s t_prunus_domestica_2s", ("sendero", "zahorra"), ("árbol", "mercado", "monolito")),
    "cabecera": ({"familia": 1.6, "mecánico": 1.4, "de obras": 1.8, "criador": .4}, "ladrillo tapia forja hormigón seto", ("claras", "teja y ladrillo", "colores"), "t_tilia_cordata_3s t_betula_pendula_3s t_carpinus_betulus_3s", ("empedrado", "empedrado"), ("monolito", "fuente", "terraza")),
}

# qué pide cada papel al sitio: (junto al mar, junto al río, en ladera, en todas partes, ser el mayor)
SITIO = {"marinero": (3.2, 0, 0, 0, 0), "ribereño": (.4, 2.4, 0, 0, 0), "serrano": (0, 0, 1.6, .1, 0), "labrador": (0, 0, 0, 1.1, 0), "cabecera": (0, 0, 0, 0, 4.), "caravanero": (0, 0, 0, 1.1, .5), "del oasis": (0, 2.2, 0, .7, 0), "pastor": (0, 0, 1.5, .5, 0), "amurallado": (0, 0, .6, .8, 0),
         "arrocero": (.2, 1.4, 0, 1., 0), "de plantación": (0, 0, .4, 1., 0), "de paso": (0, 0, 0, .9, .3), "en alto": (0, 0, 2., .4, 0), "olivarero": (0, 0, .5, 1., 0), "viñador": (0, .6, 0, .9, 0), "ballenero": (3.4, .5, 0, 0, 0), "maderero": (0, .3, .5, .9, 0), "minero": (0, 0, .6, .6, 0), "obrero": (0, .3, 0, 1.4, 0)}


def assign(S):
    W = S.W; r = rng(W.cfg, "identidad"); used = {}; big = max(n["size"] for n in W.nuclei); G = W.site if hasattr(W, "site") else S
    for N in sorted(W.nuclei, key=lambda q: -q["size"]):
        p = N["p"]; R = N["r"]; q = p + np.random.default_rng(0).normal(0, R * .6, (200, 2)); z = (float(near(W.sea_d, p)[0] < 330 and W.cfg.sea_side != ""), float(near(W.river_d, q).min() < 12), float(np.mean(near(S.slope, q)) > 9), 1., float(N["size"] == big)); w = {k: sum(a * b for a, b in zip(SITIO.get(k, (0, 0, 0, 1, 0)), z)) for k in PAPEL}
        w = {k: v * .45 ** used.get(k, 0) for k, v in w.items()}; k = list(w); v = np.array(list(w.values())); k = str(r.choice(k, p=v / v.sum())); used[k] = used.get(k, 0) + 1; of, ce, ca, ar, cj, pz = PAPEL[k]; ce = [str(x).replace("_", " ") for x in r.permutation(list(dict.fromkeys(ce.split())))]
        # dos vecinos del mismo papel tampoco son iguales: cada uno toma su caserío, su cerca y su árbol dominantes
        N["id"] = {"papel": k, "oficios": of, "cercas": ce[:3], "casas": [str(x) for x in r.permutation(list(ca))][:2], "árbol": [str(x) for x in r.permutation(H_(ar))], "calleja": str(r.choice(cj)), "plaza": [str(x) for x in r.permutation(list(pz))], "farola": str(r.choice(H_("LampStreet_E_01_4m LampStreet_E_01_6m LampStreet_E_02_single")))}; f_ = azar(W.cfg, "luminaria", p); L_ = H_("LampStreet_E_02_doubleStraight LampStreet_E_02_doubleAngled LampStreet_E_01_6m LampStreet_E_01_4m"); N["id"]["luminaria"] = str(f_.choice(L_)) if L_ and f_.random() < .6 else N["id"]["farola"]          # la plaza grande puede llevar otra luz que la calle
    from .espacios import NUEVAS
    for N in W.nuclei: N["id"]["plaza"] = [str(x) for x in r.permutation(list(dict.fromkeys([*N["id"]["plaza"], *NUEVAS.get(N["id"]["papel"], ())])))]
    vis = {}
    for N in sorted(W.nuclei, key=lambda q: -q["size"]): P = N["id"]["plaza"]; P.sort(key=lambda m: vis.get(m, 0)); vis[P[0]] = vis.get(P[0], 0) + 1          # el motivo menos visto en la comarca
    W.log["identidad"] = [f"{N['id']['papel']}: {'/'.join(N['id']['casas'])}; {'/'.join(N['id']['cercas'])}" for N in W.nuclei]


def houses(N, r, base, n):
    """Paleta del pueblo: el caserío dominante manda y el resto pone el contrapunto."""
    a, b = (CASAS[k] for k in (N["id"]["casas"] + N["id"]["casas"])[:2]); m = max(2, int(round(n * .55))); out = [str(x) for x in r.choice(a, min(m, len(a)), False)]; out += [str(x) for x in r.choice(b, min(max(1, n - m), len(b)), False)]; return list(dict.fromkeys(out + [str(r.choice(base))]))


def fence(N, u, own, r, hub, R):
    """Cerca de una casa: la de su oficio o la del pueblo; más obra cerca del centro y más palo y seto en las afueras."""
    out = min(np.linalg.norm(u["c"] - hub) / max(R, 1), 1.6); pool = {k: 1. for k in own}
    for i, k in enumerate(N["id"]["cercas"]): pool[k] = pool.get(k, 0) + 2.2 - .5 * i
    for k in pool: pool[k] *= {"ladrillo": 1.7 - out, "tapia": 1.6 - .8 * out, "tapia blanca": 1.6 - .8 * out, "forja": 1.6 - out, "hormigón": 1.2 - .6 * out, "palos": .35 + out, "madera": .5 + .7 * out, "piedra": 1., "seto": 1.1, "chapa": .4 + .5 * out}.get(k, 1.)
    k = list(pool); v = np.maximum(np.array(list(pool.values())), .05); return str(r.choice(k, p=v / v.sum()))
