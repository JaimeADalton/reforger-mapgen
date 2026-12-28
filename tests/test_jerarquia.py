"""Jerarquía y firme de las vías: python -m unittest tests.test_jerarquia"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapgen import jerarquia as J
from mapgen.core import Line, bil, resample
from mapgen.network import baches, tiende

Q = np.array


def via(kind, *p, main=False, tag="camino"):
    L = Line(kind, resample(Q(p, float), 5), None, main, tag); L.h = np.zeros(len(L.p)); L.bridge = np.zeros(len(L.p), bool); L.x = []; return L


def mundo(roads, pois=(), nuclei=()):
    """Un campo llano de 1 km con unas pocas vías; los casos son los que se señalaron sobre el plano."""
    W = SimpleNamespace(roads=list(roads), pois=[{"kind": k, "p": Q(p, float), "road": L} for k, p, L in pois], nuclei=list(nuclei), sites=[], log={}, H=np.zeros((501, 501), np.float32), cfg=SimpleNamespace(size=1000)); net = SimpleNamespace(tablero=lambda L: setattr(L, "x", []), grade=lambda L: None, profile=lambda L: setattr(L, "h", np.zeros(len(L.p)))); return W, net


def ordena(W, net):
    E = J.grafo(W); J._destinos(W, E); s = set(J.lazos(W, E)); J.niveles(W, [e for i, e in enumerate(E) if i not in s]); J.aplica(W, net, E, s); return W


def clase(W, x, z): return min(W.roads, key=lambda L: np.linalg.norm(L.p - Q([x, z], float), axis=1).min()).kind


C = lambda: via("asfalto", (0, 500), (1000, 500), main=True, tag="")


class Jerarquia(unittest.TestCase):
    def bien(self, W): self.assertEqual([], J.faltas(W))

    def test_camino_bueno_entre_dos_sendas_baja_de_clase(self):
        W, n = mundo([C(), via("sendero", (200, 500), (200, 900)), via("sendero", (500, 500), (500, 900)), via("tierra", (200, 800), (500, 800))]); self.assertTrue(J.faltas(W)); ordena(W, n); self.bien(W); self.assertEqual("sendero", clase(W, 350, 800))

    def test_un_cruce_en_aspa_tambien_une(self):
        t = via("tierra", (300, 500), (300, 900)); u = via("tierra", (150, 700), (450, 702)); W, n = mundo([C(), t, u], [("granja", (300, 900), t), ("granja", (150, 700), u), ("granja", (450, 702), u)]); self.bien(W); ordena(W, n); self.assertEqual({"asfalto", "tierra"}, {L.kind for L in W.roads})

    def test_poligono_se_une_por_asfalto(self):
        c = via("tierra", (300, 500), (300, 700)); p = via("asfalto", (300, 700), (500, 800), tag="polígono"); W, n = mundo([C(), c, p], [("polígono", (500, 800), p)]); self.assertTrue(J.faltas(W)); ordena(W, n); self.bien(W); self.assertEqual("asfalto", clase(W, 300, 600))

    def test_solo_sube_el_trecho_que_hace_falta(self):
        c = via("tierra", (300, 500), (300, 950)); p = via("asfalto", (300, 650), (500, 650), tag="polígono"); g = via("tierra", (300, 950), (400, 950)); W, n = mundo([C(), c, p, g], [("polígono", (500, 650), p), ("granja", (400, 950), g)]); ordena(W, n); self.bien(W); self.assertEqual("asfalto", clase(W, 300, 580)); self.assertEqual("tierra", clase(W, 300, 800))

    def test_granja_no_cuelga_de_una_senda(self):
        s = via("sendero", (300, 500), (300, 800)); g = via("tierra", (300, 650), (420, 650), tag="granja"); W, n = mundo([C(), s, g], [("granja", (420, 650), g)]); ordena(W, n); self.bien(W); self.assertEqual("tierra", clase(W, 300, 580)); self.assertEqual("sendero", clase(W, 300, 740))

    def test_una_senda_que_cruza_el_tren_a_pie_no_se_hace_pista(self):
        s = via("sendero", (300, 500), (300, 800)); g = via("tierra", (300, 750), (420, 750), tag="granja"); W, n = mundo([C(), s, g], [("granja", (420, 750), g)]); W.river_d = np.full((501, 501), 1e3, np.float32); W.rail_d = np.abs(np.arange(501) * 2. - 640.).astype(np.float32)[:, None] * np.ones((1, 501), np.float32); ordena(W, n); self.assertEqual("sendero", clase(W, 300, 640))

    def test_al_mirador_no_se_va_por_carretera(self):
        p = via("pista forestal", (300, 500), (300, 700)); m = via("tierra", (300, 700), (420, 800), tag="mirador"); W, n = mundo([C(), p, m], [("mirador", (420, 800), m)]); ordena(W, n); self.bien(W); self.assertEqual("pista forestal", clase(W, 400, 780))

    def test_lazo_que_vuelve_a_la_misma_via_se_quita(self):
        p = via("pista forestal", (300, 500), (300, 900)); v = via("tierra", (300, 650), (380, 680), (300, 720)); W, n = mundo([C(), p, v]); ordena(W, n); self.bien(W); self.assertEqual(2, len(W.roads)); g = via("tierra", (300, 650), (380, 680), (300, 720)); t = via("tierra", (300, 500), (300, 900)); W, n = mundo([C(), t, g], [("granja", (378, 680), g), ("granja", (300, 900), t)]); ordena(W, n); self.assertEqual(3, len(W.roads))          # con una granja dentro, se queda

    def test_tramo_imposible_de_subir_se_quita_si_no_aisla(self):
        def red(z, extra):
            a = via("tierra", (300, 500), (300, 900)); b = via("tierra", (340, 500), (340, 900)); b.h += z; c = via("calle", (300, 700), (340, 700), tag="calle"); W, n = mundo([C(), a, b, c] + extra, [("granja", (300, 900), a), ("granja", (340, 900), b)]); E = J.grafo(W); J._destinos(W, E); return [W.roads[E[i]["r"]].kind for i in J.empinados(W, E)]
        self.assertEqual(["calle"], red(12., [])); self.assertEqual([], red(3., []))

    def test_red_bien_puesta_no_cambia(self):
        t = via("tierra", (300, 500), (300, 900)); p = via("pista forestal", (300, 700), (700, 700)); s = via("sendero", (500, 700), (500, 950)); W, n = mundo([C(), t, p, s], [("granja", (300, 900), t), ("cabaña", (700, 700), p)]); self.bien(W); ordena(W, n); self.assertEqual(["asfalto", "tierra", "pista forestal", "sendero"], [L.kind for L in W.roads])

    def test_al_partir_una_via_no_se_pierde_nada(self):
        c = via("tierra", (300, 500), (300, 950)); p = via("asfalto", (300, 650), (500, 650), tag="polígono"); W, n = mundo([C(), c, p], [("polígono", (500, 650), p)]); a = sum(np.linalg.norm(np.diff(L.p, axis=0), axis=1).sum() for L in W.roads); ordena(W, n); self.assertAlmostEqual(a, sum(np.linalg.norm(np.diff(L.p, axis=0), axis=1).sum() for L in W.roads), 3); self.assertTrue(all(len(L.p) == len(L.h) == len(L.bridge) for L in W.roads)); self.assertTrue(any(q["road"] is L for q in W.pois for L in W.roads))


class Firme(unittest.TestCase):
    def test_una_cuesta_seguida_no_se_toca(self): z = np.linspace(10, 40, 80); self.assertLess(np.abs(tiende(z, np.ones(80), 80.) - z).max(), .02)

    def test_un_bache_se_alisa_y_un_punto_fijo_manda(self):
        z = np.zeros(80); z[40] = 1.; w = np.ones(80); self.assertLess(tiende(z, w, 80.).max(), .3); w[40] = 1e8; h = tiende(z, w, 80.); self.assertAlmostEqual(1., h[40], 3); self.assertLess(np.abs(np.diff(h, 2)).max(), .2)

    def test_la_auditoria_ve_un_escalon_y_una_calzada_ladeada(self):
        W, _ = mundo([via("tierra", (100, 500), (900, 500))]); self.assertEqual([], baches(W)); X = np.arange(501) * 2.; W.H = np.tile(np.where(X > 500, np.minimum((X - 500) * .6, 6.), 0.).astype(np.float32), (501, 1)); self.assertEqual({"quiebro en la calzada"}, {f[0] for f in baches(W)}); W.H = np.tile((X * .3).astype(np.float32)[:, None], (1, 501)); self.assertEqual({"calzada ladeada"}, {f[0] for f in baches(W)})


if __name__ == "__main__": unittest.main()
