"""Encuentros entre vías: python -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapgen.core import Line, resample
from mapgen.encuentros import RANGO, aplica, montadas, pisadas, rabos, recorta, visible
from mapgen.network import SPEC

hw = lambda L: SPEC[L.kind][1]
ok = lambda c: True


def via(kind, *p): return Line(kind, resample(np.array(p, float), 5))


def une(L, roads):
    P, low = aplica(L, roads, hw, ok); out = [Line(L.kind, p) for p in P]; keep = [M for M in roads if not any(M is m for m, _ in low)]
    return out, keep + [Line(m.kind, q) for m, Q in low for q in Q] + out


class Encuentros(unittest.TestCase):
    def limpio(self, R): self.assertEqual([], [(i, j, l) for i, j, l, _ in montadas(R, hw)])

    def toca(self, p, M): self.assertLess(np.linalg.norm(M.p - p, axis=1).min(), 4.)

    def test_camino_montado_sobre_calle_hacia_el_puente(self):
        """El caso real: el camino recorre 40 m por encima de la calle antes de girar hacia el puente."""
        calle = via("calle", (0, 60), (60, 10), (75, 4), (90, 10), (110, 70)); camino = via("tierra", (40, -90), (58, 6), (70, 5), (84, 6), (100, 4), (160, -6)); self.assertTrue(montadas([calle, camino], hw))
        new, R = une(camino, [calle]); self.limpio(R); self.assertEqual(2, len(new)); self.assertLess(np.linalg.norm(new[0].p - [160, -6], axis=1).min() * np.linalg.norm(new[1].p - [160, -6], axis=1).min(), 60.)
        for L in new: self.assertLess(min(np.linalg.norm(calle.p - L.p[e], axis=1).min() for e in (0, -1)), 4.)

    def test_paralela_pegada_se_descarta_o_se_une(self):
        a = via("asfalto", (0, 0), (400, 0)); b = via("tierra", (0, 0), (60, 4), (300, 5), (330, 80)); new, R = une(b, [a]); self.limpio(R); self.assertEqual(1, len(new)); self.toca(new[0].p[0], a)

    def test_cruce_de_frente_se_respeta(self):
        a = via("asfalto", (0, 0), (300, 0)); b = via("tierra", (150, -120), (150, 120)); new, R = une(b, [a]); self.assertEqual(1, len(new)); self.assertLess(np.abs(new[0].p - b.p).max(), .1)

    def test_te_normal_se_respeta(self):
        a = via("calle", (0, 0), (300, 0)); b = via("calle", (150, 0), (150, 120)); new, R = une(b, [a]); self.assertEqual(1, len(new)); self.limpio(R)

    def test_la_carretera_no_se_parte_por_un_sendero(self):
        s = via("sendero", (0, 30), (60, 0), (160, 1), (220, 40)); a = via("asfalto", (-60, 0), (300, 0)); new, R = une(a, [s]); self.assertEqual(1, len(new)); self.limpio(R); self.assertTrue(any(L.kind == "sendero" for L in R))

    def test_rabo_tras_el_cruce_se_recorta(self):
        """Una vía que asoma 7 m tras cruzar a otra muere en el cruce; la que la cruza de verdad sigue entera."""
        a = via("asfalto", (200, 100), (200, 500)); b = via("tierra", (193, 300), (320, 306)); c = via("tierra", (120, 400), (300, 400)); n = len(c.p)
        for L in (a, b, c): L.h = np.arange(len(L.p), dtype=float); L.bridge = np.zeros(len(L.p), bool)
        W = SimpleNamespace(roads=[a, b, c], pois=[], log={}, cfg=SimpleNamespace(size=1000)); self.assertEqual(1, rabos(W)); self.assertLess(abs(b.p[0][0] - 200), .1); self.assertEqual(len(b.p), len(b.h)); self.assertEqual(len(b.p), len(b.bridge)); self.assertEqual(n, len(c.p)); self.assertEqual(0, rabos(W))

    def test_bocas_enfrentadas_no_son_calzada_montada(self):
        """El caso real, en la isla: dos calles y dos callejas mueren a 5 m unas de otras en los dos costados de otra calle."""
        R = [Line(k, np.array(q)) for k, q in (("calle", [[-26.5, 27.1], [-23.2, 23.3], [-19.9, 19.5], [-16.5, 15.8], [-13.1, 12.1], [-9.5, 8.6], [-5.8, 5.1], [-2.1, 1.8], [1.8, -1.5], [5.6, -4.7], [9.5, -7.9], [13.4, -11.1], [17.2, -14.4], [21.0, -17.7], [24.8, -21.0], [28.5, -24.4]]),
                                                            ("calle", [[-2.1, 1.8], [-6.3, -1.1], [-10.5, -3.9], [-15.5, -5.0], [-20.6, -5.3], [-25.7, -5.9], [-30.6, -7.1], [-35.6, -8.4], [-40.6, -9.5]]),
                                                            ("calle", [[31.1, 24.8], [27.0, 22.0], [23.0, 19.1], [19.2, 15.9], [15.5, 12.7], [11.9, 9.3], [8.4, 5.8], [5.1, 2.2], [1.8, -1.5]]),
                                                            ("sendero", [[18.7, -35.5], [16.8, -31.7], [14.3, -28.2], [11.3, -25.1], [8.4, -21.9], [6.2, -18.3], [4.4, -14.4], [2.2, -10.8], [-0.6, -7.5], [-3.5, -4.3], [-6.3, -1.1]]),
                                                            ("sendero", [[-2.1, 1.8], [-3.4, 5.9], [-4.7, 10.0], [-5.9, 14.1], [-6.5, 18.3], [-6.5, 22.6], [-7.1, 26.8], [-8.4, 30.9], [-9.9, 34.9], [-10.8, 39.2], [-10.9, 43.4]]))]; self.limpio(R)

    def test_al_azar(self):
        r = np.random.default_rng(3); antes = mal = 0
        for _ in range(60):
            R = [via("asfalto", (0, 0), r.uniform(-60, 60, 2) + [200, 0], (420, 0))]; Q = list(R)
            for k in ("tierra", "calle", "sendero", "tierra"): p = np.cumsum(r.normal([28, 0], 16, (12, 2)), 0) + r.uniform([0, -40], [60, 40]); _, R = une(via(k, *p), R); Q.append(via(k, *p))
            mal += sum(max(l - 12, 0) for _, _, l, _ in montadas(R, hw)); antes += sum(max(l - 12, 0) for _, _, l, _ in montadas(Q, hw))
        self.assertGreater(antes, 1500); self.assertLess(mal, .05 * antes, (mal, antes))          # 240 trazados a mala idea: metros montados que sobran

    def dibuja(self, *R):
        """Remata las vías y comprueba que ninguna se dibuja sobre la calzada de otra."""
        for L in R: L.cut = np.zeros(len(L.p), bool)
        W = SimpleNamespace(roads=list(R)); recorta(W); self.assertEqual([], pisadas(W)); return [visible(L) for L in R]

    def test_sendero_muere_en_el_borde(self):
        """El caso real: el sendero llegaba hasta el eje de la calle y su firme tapaba media calzada."""
        calle = via("calle", (0, 0), (200, 0)); senda = via("sendero", (100, 60), (100, 0)); calle.firme = "adoquín"; a, b = self.dibuja(calle, senda); self.assertEqual((1, 1), (len(a), len(b))); self.assertAlmostEqual(2.3, b[0][-1][1], delta=.4)

    def test_sendero_que_cruza_se_interrumpe(self):
        calle = via("asfalto", (0, 0), (200, 0)); senda = via("sendero", (100, 60), (100, -60)); a, b = self.dibuja(calle, senda); self.assertEqual((1, 2), (len(a), len(b))); self.assertGreater(b[0][-1][1] - b[1][0][1], 7.)

    def test_dos_senderos_de_distinto_firme(self):
        a = via("sendero", (0, 0), (120, 0)); b = via("sendero", (60, 50), (60, -50)); a.firme = "adoquín"; self.dibuja(a, b)

    def test_oblicuo_muere_en_el_borde(self):
        calle = via("asfalto", (0, 0), (200, 0)); senda = via("tierra", (20, 50), (110, 0)); self.dibuja(calle, senda)

    def test_calle_que_sigue_como_camino_no_deja_hueco(self):
        calle = via("calle", (0, 0), (100, 0)); camino = via("tierra", (100, 0), (200, 10)); calle.firme = "adoquín"; a, b = self.dibuja(calle, camino); self.assertLess(np.linalg.norm(a[0][-1] - b[0][0]), .3)


class Extremos(unittest.TestCase):
    """El motor da por inválido el último tramo de una vía si es mucho más corto que el anterior."""

    def test_sin_punto_pegado_al_extremo(self):
        from mapgen.export import cabos
        for x in ([0, 8, 16, 24, 26], [0, 2, 10, 18], [0, 1.7, 10, 18, 20], [0, 1, 2, 10, 20], [0, 2.4, 4.7]):
            P = np.c_[x, np.zeros(len(x)), np.zeros(len(x))]; Q = cabos(P); d = np.linalg.norm(np.diff(Q[:, :2], axis=0), axis=1)
            self.assertTrue((Q[0] == P[0]).all() and (Q[-1] == P[-1]).all(), "el extremo no se mueve"); self.assertGreaterEqual(min(d[0], d[-1]), 3.6)

    def test_una_via_normal_no_cambia(self):
        from mapgen.export import cabos
        P = np.c_[np.arange(0, 60, 6.), np.zeros(10), np.zeros(10)]; self.assertEqual(len(P), len(cabos(P)))


class Laminas(unittest.TestCase):
    """Un contorno de agua que se pisa a sí mismo se queda sin agua en el motor."""

    def test_contorno_que_se_pisa_se_parte(self):
        from mapgen.export import cruce, simples
        ocho = np.array([(0, 0), (20, 0), (20, 20), (40, 20), (40, 40), (20, 40), (20, 20), (0, 20)], float)      # dos tablas unidas por una esquina
        lengua = np.array([(0, 0), (20, 0), (20, 10), (40, 10), (20, 10), (20, 20), (0, 20)], float)               # una punta sin anchura
        for P, n, area in ((ocho, 2, 800), (lengua, 1, 400)):
            Q = simples(P, 48); self.assertEqual(n, len(Q)); self.assertTrue(all(cruce(q) is None for q in Q))
            self.assertAlmostEqual(area, sum(abs(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])) / 2 for q in Q), delta=1)

    def test_contorno_simple_no_cambia(self):
        from mapgen.export import simples
        P = np.array([(0, 0), (6, 0), (6, 6), (0, 6)], float); Q = simples(P, 48); self.assertEqual(1, len(Q)); self.assertTrue((Q[0] == P).all())


if __name__ == "__main__": unittest.main()
