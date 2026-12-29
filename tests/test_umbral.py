"""Puertas libres, papeleras separadas, ríos que nacen y cumbres sin punta: python tests/test_umbral.py"""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapgen import cauce, entornos, lots, terrain, umbral
from mapgen.core import CELL, Config, Line, World, bil
from mapgen.site import Site
from mapgen.solid import foot, rot

CASA, GARAJE = "House_Village_E_1I03", "House_Village_E_1I05t"


class Umbral(unittest.TestCase):
    def tearDown(self): entornos.restaura()

    def _llano(self):
        c = Config(seed=5, size=256, entorno="templado", variante=entornos.ENTORNOS["templado"]["variantes"][0]["nombre"], solo_base=True); entornos.aplica(c)
        W = World(c); W.H = np.full((129, 129), 20., np.float32); W.river_d = np.full(W.H.shape, 99., np.float32); W.pois = []; W.buildings = []; W.items = {}; W.site = S = Site(W); return W, S

    def test_se_sabe_por_donde_se_entra(self):
        V = {v[0] for v in umbral.vanos(GARAJE)}; self.assertEqual(V, {"puerta", "portón"}, GARAJE); umbral.vanos("nada"); n = 0
        for k, Q in umbral._V.items():
            for c, x, z, g, w, y, p in Q: n += 1; self.assertIn(c, ("puerta", "portón")); self.assertTrue(.3 < w < 6., (k, w)); self.assertTrue(-1.5 < y < 4., (k, y))
        self.assertGreater(n, 900); self.assertGreater(len(umbral._V), 400)

    def test_nada_delante_de_la_puerta(self):
        """En los cuatro rumbos, y en cualquier punto de lo que se pisa al salir, no cabe ni un tiesto; dos pasos a un lado, sí."""
        for casa in (CASA, GARAJE):
            for y in (0., 37., 90., 215.):
                W, S = self._llano(); b = S.put(casa, 128., 128., y, "vivienda", -1); T = umbral.salidas(b); self.assertTrue(T, casa)
                for c, p, d, w, u, e in T:
                    t = np.array([d[1], -d[0]])
                    for nm in ("BenchWooden_01", "FlowerpotPelargonia_01_red", "Crate_01_ivory", "p_urtica_dioica_0s", "TrashBin_02"):
                        for m in (.7, 1.1): self.assertIsNone(S.spot("Detalle", nm, *(p + d * (m + e)), y), (casa, y, c, nm, m))
                self.assertEqual(umbral.tapadas(W), []); c, p, d, w, u, e = T[0]; q = p + d * 9.; self.assertIsNotNone(S.spot("Detalle", "FlowerpotPelargonia_01_red", *q, y), "en el patio sí")

    def test_lo_que_se_cuela_se_aparta(self):
        W, S = self._llano(); b = S.put(CASA, 128., 128., 30., "vivienda", -1); c, p, d, w, y, e = umbral.salidas(b)[0]; q = p + d * (.8 + e)
        W.items = {"Detalle": [("FlowerpotPelargonia_01_red", *map(float, q), 0., 1., 0., 0., 0., ""), ("FlowerpotPelargonia_01_red", *map(float, p + d * 12.), 0., 1., 0., 0., 0., "")], "Plantas": [("p_urtica_dioica_0s", *map(float, q), 0., 1., 0., 0., 0., "")]}
        self.assertTrue(umbral.tapadas(W)); umbral.despeja(W); self.assertEqual(umbral.tapadas(W), []); self.assertEqual((len(W.items["Detalle"]), len(W.items["Plantas"])), (1, 0)); self.assertEqual(W.log["puertas_despejadas"], 2)

    def test_el_porton_mira_al_garaje(self):
        """La cerca corre a tres metros de la fachada: el hueco de coches queda enfrente de la puerta del garaje, y a la de casa se llega por el suyo o por ese."""
        n = 0
        for x in np.linspace(118., 138., 9):
            W, S = self._llano(); b = S.put(GARAJE, float(x), 128., 0., "vivienda", -1); T = umbral.salidas(b); G = [v for v in T if v[0] == "portón"]
            c, p, d, w, y, e = G[0]; t = np.array([d[1], -d[0]]); a, z = p + d * 3. - t * 16., p + d * 3. + t * 16.; u = {"P": np.array([a, z, z - d * 26., a - d * 26.]), "builds": [b]}
            ya, _ = lots._enfrenta(u, a, z, [(5., 4.4, "G"), (25., 1.8, "p")], "p", "G", np.random.default_rng(int(x))); s = float((p - a) @ ((z - a) / np.linalg.norm(z - a)))
            H = [q for q in ya if abs(q[0] - s) < q[1] / 2]; self.assertTrue(H and H[0][1] >= 2 * w, (x, ya, s)); n += 1
            I = sorted(ya); self.assertTrue(all(q[0] - q[1] / 2 >= r[0] + r[1] / 2 for r, q in zip(I, I[1:])), "dos huecos no se pisan")
        self.assertEqual(n, 9)

    def test_dos_papeleras_no_se_arriman(self):
        W, S = self._llano(); pon = lambda n, x: S.spot("Parque", n, x, 100., 0.)
        i = pon("TrashBin_01", 60.); self.assertIsNotNone(i)
        for d in (.8, 2., 6., 12.): self.assertIsNone(pon("BinStreet_01", 60. + d), d); self.assertIsNone(pon("TrashBin_01", 60. - d), d)
        self.assertIsNone(pon("TrashBin_02", 61.5), "ni el cubo de casa pegado a ella"); self.assertIsNotNone(pon("BinStreet_01", 75.)); self.assertIsNotNone(pon("BenchStreet_01_green", 62.), "el banco, a su lado")


class Cauce(unittest.TestCase):
    def _rio(self, cuesta):
        c = Config(seed=5, size=512, entorno="templado", variante=entornos.ENTORNOS["templado"]["variantes"][0]["nombre"], solo_base=True); entornos.aplica(c); n = 257; W = World(c); z, x = np.mgrid[:n, :n] * CELL
        p = np.c_[np.arange(80., 440., 5.), 250. + 8 * np.sin(np.arange(72) / 6.)]; L = Line("río", p, None, main=True); L.y = 60. - cuesta * (p[:, 0] - 80.); L.h = L.y - .61; L.w = np.full(len(p), 3.4); L.sc = np.full(len(p), .65)
        d = np.abs(z - np.interp(x, p[:, 0], p[:, 1])); y = 60. - cuesta * (x - 80.); W.H = (y + np.interp(d, [0, 3.4, 8., 60.], [-.4, 0., 1., 12.])).astype(np.float32); W.rivers = [L]; W.geo = {}; return W, L

    def tearDown(self): entornos.restaura()

    def test_el_agua_mana_de_debajo_del_terreno(self):
        for cuesta in (.01, .05, .12, .25):
            W, L = self._rio(cuesta); antes = W.H.copy(); cauce.manantial(W); self.assertTrue(L.nace); t = L.p[0] - L.p[1]; t = t / np.linalg.norm(t); m = np.array([-t[1], t[0]])
            fin = np.array([L.p[0] + t * 4.6 + m * o for o in np.linspace(-4.2, 4.2, 9)]); self.assertGreater(float((bil(W.H, fin) - L.y[0]).min()), .05, (cuesta, "el corte de la lámina queda enterrado"))
            self.assertLess(float((bil(W.H, L.p[:-2]) - L.y[:-2]).max()), 0., (cuesta, "y el hilo de agua se ve desde el primer metro")); self.assertLess(L.w[0], .5 * L.lam[0]); self.assertTrue((np.diff(L.w) >= -1e-9).all()); self.assertLess(float(np.abs(W.H - antes).max()), 1.6)

    def test_el_que_viene_de_fuera_no_nace(self):
        W, L = self._rio(.05); L.p = L.p - [76., 0.]; h = W.H.copy(); cauce.manantial(W); self.assertFalse(getattr(L, "nace", False)); self.assertTrue((W.H == h).all())


class Cumbres(unittest.TestCase):
    def _sierra(self, s, alto):
        r = np.random.default_rng(s); n = 513; H = sum(nd.gaussian_filter(r.normal(size=(n, n)), k, mode="wrap") * k ** 1.9 for k in (8., 18., 40.)); H = H - H.min(); return (H / H.max() * alto).astype(np.float32)

    def test_ni_conos_ni_piramides(self):
        G = {"reposo": (34.5, 5.5, 25., 68.)}; k = np.linspace(0, 2 * np.pi, 24, endpoint=False); total = 0
        for s in (1, 2, 3):
            H = self._sierra(s, 460.); V = terrain.reposo(H, G, np.random.default_rng(s)); self.assertTrue((V == terrain.reposo(H, G, np.random.default_rng(s))).all(), "siempre igual"); self.assertLess(float((V - H).max()), .6, "nada crece")
            self.assertGreater(float(V.max()), .7 * float(terrain._derrumbe(H.copy(), np.full(H.shape, np.float32(np.tan(np.radians(34.5)) * CELL))).max()), "la sierra sigue siendo sierra"); g = nd.gaussian_filter(V, 1.)
            for a, b in zip(*np.nonzero((nd.maximum_filter(g, 21) == g) & (g > 60))):
                if min(a, b) < 20 or max(a, b) > 492: continue
                R = [g[a, b] - nd.map_coordinates(g, [a + d * np.sin(k), b + d * np.cos(k)], order=1) for d in (3, 6, 9)]; alta, baja = np.median(R[0]) / 6, np.median(R[2] - R[1]) / 6; total += 1
                if baja > .45: self.assertLess(alta, .8 * baja, (s, a, b, "la cuesta afloja al llegar arriba"))
        self.assertGreater(total, 10)

    def test_el_derrumbe_es_redondo(self):
        """Un pilar que se viene abajo deja un cono de base circular, no un octógono."""
        H = np.zeros((201, 201), np.float32); H[100, 100] = 400.; H[90:111, 90:111] = 400.; V = terrain._derrumbe(H.copy(), np.full(H.shape, 1.4, np.float32)); g = np.hypot(*np.gradient(V)); self.assertLess(float(g[V > .5].max()), 1.4 * 1.45); self.assertTrue((V <= H).all())
        z = np.full((201, 201), 300., np.float32); z[100, 100] = 0.; V = terrain._derrumbe(z, np.full(H.shape, 1., np.float32)); a = np.linspace(0, 2 * np.pi, 90); c = nd.map_coordinates(V, [100 + 60 * np.sin(a), 100 + 60 * np.cos(a)], order=1); self.assertLess(float(np.ptp(c)) / 60., .05)

    def test_el_llano_no_se_toca(self):
        H = self._sierra(4, 14.); self.assertTrue((terrain.reposo(H, {"reposo": (34.5, 5.5, 25., 68.)}, np.random.default_rng(1)) == H).all())


if __name__ == "__main__":
    unittest.main()
