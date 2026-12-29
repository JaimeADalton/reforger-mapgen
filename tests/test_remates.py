"""Remates: que una calle llegue hasta la otra, que la acera llegue hasta la esquina y que la tierra no quede cortada: python -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapgen import aceras, ribera
from mapgen.core import Line, resample
from mapgen.encuentros import esquinas, pisadas, recorta, visible
from mapgen.network import lazo
from mapgen.relieve import _derrama, cuesta
from mapgen.site import REAL
from mapgen.solid import foot


def via(kind, *p, firme=None):
    L = Line(kind, resample(np.array(p, float), 5)); L.cut = np.zeros(len(L.p), bool)
    if firme: L.firme = firme
    return L


def dentro(P, *q): return all(cv2.pointPolygonTest(np.asarray(P, np.float32), tuple(map(float, x)), False) >= 0 for x in q)


class Calles(unittest.TestCase):
    def test_dos_calles_adoquinadas_se_tocan(self):
        """El caso real, en Gran Valle: entre las dos quedaba un metro de tierra."""
        for g in (90, 70, 50):
            a = via("calle", (100, 200), (300, 200), firme="adoquín"); u = np.array([np.cos(np.radians(g)), np.sin(np.radians(g))]); b = via("calle", (200, 200), tuple(np.array([200, 200]) + 90 * u), firme="adoquín"); W = SimpleNamespace(roads=[a, b]); recorta(W)
            self.assertLess(abs(visible(b)[0][0][1] - 200), REAL["calle"] - 1.); self.assertEqual([], pisadas(W))

    def test_una_calle_adoquinada_se_mete_bajo_el_asfalto(self):
        a = via("asfalto", (100, 200), (300, 200)); b = via("calle", (200, 200), (200, 290), firme="adoquín"); W = SimpleNamespace(roads=[a, b]); recorta(W); y = visible(b)[0][0][1] - 200
        self.assertLess(y, REAL["asfalto"] - .6); self.assertGreater(y, REAL["asfalto"] - 1.5); self.assertEqual([], pisadas(W))

    def test_un_camino_de_tierra_muere_en_el_borde(self):
        a = via("asfalto", (100, 200), (300, 200)); b = via("tierra", (200, 200), (200, 290)); W = SimpleNamespace(roads=[a, b]); recorta(W); self.assertGreaterEqual(visible(b)[0][0][1] - 200, REAL["asfalto"] - .3); self.assertEqual([], esquinas(W))

    def test_las_dos_esquinas_van_pavimentadas(self):
        a = via("calle", (100, 200), (300, 200), firme="adoquín"); b = via("calle", (200, 200), (200, 290), firme="adoquín"); W = SimpleNamespace(roads=[a, b]); recorta(W); E = esquinas(W); self.assertEqual(1, len(E)); P, f = E[0]; h = REAL["calle"]
        self.assertEqual("=Cobblestone_01_Wave", f); self.assertTrue(dentro(P, (200, 200 + h), (200 + h + .5, 200 + h + .5), (200 - h - .5, 200 + h + .5))); self.assertFalse(dentro(P, (200 + h + 3, 200 + h + 3)))

    def test_la_prolongacion_de_una_calle_no_es_una_esquina(self):
        a = via("calle", (100, 200), (200, 200), firme="adoquín"); b = via("calle", (200, 200), (300, 210), firme="adoquín"); W = SimpleNamespace(roads=[a, b]); recorta(W); self.assertEqual([], esquinas(W))


class Aceras(unittest.TestCase):
    N = aceras.FAM["baldosa"][0][0]

    def linea(self, metros, radio=0.):
        n = int(metros / aceras.FINO) + 1; s = np.arange(n) * aceras.FINO
        return np.c_[500 + s, np.full(n, 500.)] if not radio else np.c_[500 + radio * np.sin(s / radio), 500 + radio * (1 - np.cos(s / radio))]

    def test_llega_a_las_dos_calles_mida_lo_que_mida(self):
        for m in np.arange(10., 70., 1.7):
            for r in (0., 60.):
                q = self.linea(m, r); I, _, _, F, p, e = aceras._reparte(q, 1, 0, len(q) - 1, self.N, [], True, True); self.assertLess(I[0] * aceras.FINO, .3, m); self.assertLess((len(q) - 1 - I[-1] - p) * aceras.FINO, .6, m); self.assertTrue(.81 < e < 1.21); self.assertEqual(len(I), len(F))

    def test_si_solo_da_a_una_calle_llega_a_esa(self):
        q = self.linea(43.); I, _, _, _, p, e = aceras._reparte(q, 1, 0, len(q) - 1, self.N, [], False, True); self.assertLess((len(q) - 1 - I[-1] - p) * aceras.FINO, .1); self.assertEqual(sorted(I), list(I)); self.assertTrue((np.diff(I) >= p).all())
        I, _, _, _, p, e = aceras._reparte(q, 1, 0, len(q) - 1, self.N, [], True, False); self.assertEqual(0, I[0])

    def test_la_esquina_redonda_del_remate_no_pisa_la_calzada(self):
        via_ = lambda P: 502.05 - P[:, 0] + .25 * (P[:, 1] - 500.); f = foot(self.N, 498., 500., 0.); self.assertLess(aceras._asoma(via_, f, True), -.1); self.assertGreater(aceras._asoma(via_, f, True, 1), aceras._asoma(via_, f, True))


class Tierra(unittest.TestCase):
    def test_un_corte_sin_muro_se_tiende(self):
        H = np.zeros((41, 41), np.float32); H[:, 20:] = 4.; T = np.full(H.shape, .8, np.float32); libre = np.ones(H.shape, bool); z, x = np.nonzero(np.abs(np.arange(41) - 20)[None] < 9 + np.zeros((41, 1))); self.assertGreater(cuesta(H).max(), 1.9)
        a = H.sum(); _derrama(H, T, z, x, libre, 300); self.assertLess(cuesta(H)[5:-5].max(), 1.); self.assertLess(abs(H.sum() - a) / a, .05)          # ni crea ni pierde tierra



class Curvas(unittest.TestCase):
    """La esquina cerrada: con losas rectas la acera se abría en abanico y el asfalto asomaba entre ellas."""
    def esquina(self, R, giro, g, fam):
        n = max(int(np.radians(giro) * R / aceras.FINO), 2); a = np.linspace(0, np.radians(giro), n); arco = np.c_[R * np.sin(a), R * (1 - np.cos(a))]; u, v = arco[-1] - arco[-2], np.array([1., 0.]); u = u / np.linalg.norm(u); recta = np.arange(1, 400)[:, None] * aceras.FINO
        q = np.vstack([arco[0] - recta[::-1] * v, arco, arco[-1] + recta * u]) + 500.; q = q if g < 0 else q * (1, -1) + (0, 1000.)
        return q, aceras._reparte(q, g, 0, len(q) - 1, aceras.FAM[fam][0][0], [], True, True, aceras.CURVO[fam])

    def test_la_acera_rodea_la_esquina_cerrada(self):
        for fam in ("baldosa", "asfalto"):
            for R in (7., 9., 13.):
                for g in (1, -1):
                    q, (I, P, K, F, paso, esc) = self.esquina(R, 80, g, fam); c, b = aceras.CURVA[aceras.CURVO[fam]][:2]; self.assertTrue(any(K)); self.assertFalse(K[0] or K[-1])
                    d = [q[min(i + p, len(q) - 1)] - q[i] for i, p in zip(I, P)]; d = [x / np.linalg.norm(x) for x in d]
                    for j in range(len(I) - 1):
                        x = aceras._doblez(aceras._hacia(d[j], g, 30 - b) if K[j] else d[j], aceras._hacia(d[j + 1], g, -b) if K[j + 1] else d[j + 1], g)
                        self.assertLess(x, 17., f"{fam} radio {R}: junta abierta"); self.assertLess((I[j + 1] - I[j] - P[j]) * aceras.FINO, .75, f"{fam} radio {R}: hueco entre losas")

    def test_un_vertice_vivo_se_redondea_y_la_acera_lo_rodea(self):
        for giro in (32., 44., 58.):
            for g in (1, -1):
                a = -g * np.radians(giro); s = np.arange(0, 400)[:, None] * aceras.FINO; q = np.vstack([s[::-1] * (-1., 0.), s[1:] * (np.cos(a), np.sin(a))]) + 500.; p = aceras._sin_picos(q, g); self.assertLess(np.linalg.norm(p - q, axis=1).max(), .75); self.assertTrue(np.allclose(p[:60], q[:60]))
                (I, P, K, F, paso, esc) = aceras._reparte(p, g, 0, len(p) - 1, aceras.FAM["baldosa"][0][0], [], True, True, aceras.CURVO["baldosa"]); b = aceras.CURVA[aceras.CURVO["baldosa"]][1]
                d = [p[min(i + j, len(p) - 1)] - p[i] for i, j in zip(I, P)]; d = [x / np.linalg.norm(x) for x in d]; o = [aceras._doblez(aceras._hacia(d[j], g, 30 - b) if K[j] else d[j], aceras._hacia(d[j + 1], g, -b) if K[j + 1] else d[j + 1], g) for j in range(len(I) - 1)]; self.assertLess(max(o), 19., f"{giro} {g} {np.round(o)}")

    def test_en_recta_no_entra_ninguna_pieza_curva(self):
        q, (I, P, K, F, paso, esc) = self.esquina(60., 40, 1, "asfalto"); self.assertFalse(any(K)); self.assertLess(len(q) - 1 - I[-1] - P[-1], 12)

    def test_la_huella_de_la_pieza_curva_sigue_su_cuerda(self):
        for n, (c, b, h) in aceras.CURVA.items(): f = foot(n, 10., 10., b); self.assertAlmostEqual(f[0], 10. + c / 2, places=2); self.assertAlmostEqual(f[2], 1., places=3); self.assertLess(f[4], c / 2)


class Fosos(unittest.TestCase):
    def _mundo(self, giro=0.):
        """Un muelle recto con el muro a 9 m, el agua a 6 y el fondo a 3. Con giro, el muro cruza la malla en diagonal."""
        u = np.array([np.cos(np.radians(giro)), np.sin(np.radians(giro))]); o = np.array([-u[1], u[0]]); a = np.array([30., 40.]); q = a + u * np.arange(41.)[:, None]
        B = SimpleNamespace(q=q, zw=np.full(41, 6.), seco=False, P=lambda x, t: a + u * x + o * t, dir=lambda x: o, f=lambda v, x: float(np.interp(x, np.arange(41), v)), seg=[{"k": "muelle", "a": 0., "b": 40., "h": 3., "tw_": np.zeros(41)}])
        Z, X = np.mgrid[:60, :60] * 2.; d = (np.stack([X, Z], -1) - a) @ o; H = np.where(d > 1.3, 9., np.where(d > -.2, 6.6, 3.)).astype(np.float32); W = SimpleNamespace(H=H, n=60, log={}, quays=[B], items={})
        W.add = lambda l, n, x, z, y, e=1., dy=0., pitch=0., roll=0., tag="": W.items.setdefault(l, []).append((n, x, z, y, e, dy, pitch, roll, tag)); return W, d

    def _bien(self, W): self.assertEqual(ribera.repasa_muros(W), []); self.assertLessEqual(float(W.H.max()), 9.001)

    def test_el_hueco_tras_el_muro_se_rellena(self):
        W, d = self._mundo(); W.H[21, 25] = 4.; antes = W.H.copy(); self.assertTrue(any(q[0] == "foso tras el muro" for q in ribera.repasa_muros(W)))
        self.assertEqual(ribera.rellena_fosos(W), 1); self._bien(W); self.assertLess(int((np.abs(W.H - antes) > .05).sum()), 8); self.assertFalse(W.items)

    def test_en_diagonal_ni_foso_ni_tierra_a_la_vista(self):
        for giro in (20., 37., 45., 63.): W, d = self._mundo(giro); W.H[(d > 1.3) & (d < 2.6)] = 5.; ribera.rellena_fosos(W); self._bien(W)

    def test_donde_la_malla_no_llega_llega_la_piedra(self):
        """Aunque el suelo no pueda subir, detrás del muro no queda una zanja: se llena de fábrica por debajo de su coronación."""
        W, d = self._mundo(); W.H[21, 22:28] = 4.; ribera.trasdosa(W, np.array([50., 40.])); self.assertFalse(any(q[0] == "foso tras el muro" for q in ribera.repasa_muros(W))); Q = W.items["Muelle"]; self.assertTrue(Q)
        from mapgen.core import bil
        from mapgen.solid import box
        for q in Q: self.assertLess(float(bil(W.H, np.array([q[1:3]]))[0]) + q[5] + box(q[0])[4], 9.); self.assertEqual(q[8], "sobre")


class Paseos(unittest.TestCase):
    def _hilada(self, cae, inclina):
        """Seis losas seguidas en un río que baja `cae` por metro; `inclina` dice si lo acompañan o van a nivel."""
        n = ribera.CORONA[0]; Q = [(n, 40. + i * ribera.LARGA, 60., 0., 1., -cae * i * ribera.LARGA, 0., float(np.degrees(np.arctan(cae))) if inclina else 0., "hilada") for i in range(6)]
        return SimpleNamespace(H=np.full((80, 80), 10., np.float32), n=80, items={"Muelle": Q}, log={})

    def test_un_paseo_a_nivel_junto_a_un_rio_que_baja_es_una_escalera(self):
        self.assertEqual(len(ribera.peldaños(self._hilada(.025, False))), 5); self.assertEqual(ribera.peldaños(self._hilada(.025, True)), []); self.assertEqual(ribera.peldaños(self._hilada(0., False)), [])

    def test_lo_que_se_apoya_en_una_losa_inclinada_toca_la_losa(self):
        W = self._hilada(.05, True); W.items["Parque"] = [("BinStreet_01", 41.5, 60., 0., 1., 0., 0., 0., "")]; ribera.sube(W); q = W.items["Parque"][0]; self.assertTrue(q[8].endswith(":encima")); self.assertAlmostEqual(q[5], .1 - .05 * 1.5 - .01, places=2)

    def test_dos_muelles_que_se_tocan_comparten_altura(self):
        V = [{"k": "muelle", "a": 0., "b": 20., "h": 1.35}, {"k": "mirador", "a": 20., "b": 45., "h": 1.49}, {"k": "natural", "a": 45., "b": 70., "h": 2.}, {"k": "muelle", "a": 70., "b": 90., "h": 1.7}]
        self.assertEqual([g["h"] for g in ribera.enrasa(V)], [1.49, 1.49, 2., 1.7]); V[0]["k"] = "paseo"; V[0]["h"] = 1.2; self.assertEqual([g["h"] for g in ribera.enrasa(V)][:2], [1.2, 1.2])


class Trazados(unittest.TestCase):
    def test_una_pista_que_vuelve_a_pasar_a_su_vera(self):
        a = np.linspace(0, 2 * np.pi, 40); rizo = np.c_[200 + 36 * np.sin(a), 236 - 36 * np.cos(a)]
        self.assertIsNotNone(lazo(via("pista forestal", (100, 200), (200, 200), *rizo[1:-1], (203, 201), (300, 200)))); self.assertIsNone(lazo(via("pista forestal", (100, 200), (200, 205), (300, 200)))); self.assertIsNone(lazo(via("tierra", (100, 200), (200, 200), (230, 230), (200, 262), (100, 262))))


if __name__ == "__main__": unittest.main()
