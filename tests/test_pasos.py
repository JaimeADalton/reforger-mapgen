"""Pasos de agua, curvas y rampas: lo que obligaba a repetir un mapa entero y ahora se resuelve en su sitio.

Uso:  python -m unittest tests.test_pasos
Un brazo de mar estrecho da sitios de puente, también si una orilla es un risco; una vía que lo cierra con un terraplén se denuncia; una horquilla más
cerrada que la calzada se abre sin mover sus cabos; y la calle que trepa más de lo que se rueda se rebaja. El estribo sigue la rasante de su vía; el tramo que
no admite ninguna rasante y sobra, se quita; el banco que sigue una fila de la malla se reparte; y la pared que no se puede tender se sujeta con un muro.
Los hilos de la luz se apoyan donde toca: ni salvan un brazo de mar ni rozan una loma.
También se cruza un estrecho pegado al borde o de playas bajas, el puente mide el agua que de verdad hay, la isla fortificada es suya entera y el ramal que se queda corto llega."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapgen import aceras, cruces, detail, electrica, encuentros, export, jerarquia, militar, network, niveles, relieve, ribera, terrain
from mapgen.core import CELL, Config, Line, _racha, abre, bil, desalinea, radio, resample
from mapgen.solid import Solids

N = 513


def mundo(H, roads=()):
    return SimpleNamespace(H=H.astype(np.float32), nat=H.astype(np.float32).copy(), n=N, rivers=[], roads=list(roads), sites=[], log={}, cfg=SimpleNamespace(size=(N - 1) * CELL), river_d=np.full((N, N), 1e3, np.float32), agua_d=np.full((N, N), 1e3, np.float32), nuclei=[], pois=[], via=None, masas=np.ones((N, N), int))


def canal(ancho, alta=3., fondo=-3.):
    """Un canal norte-sur en medio del mapa: a la izquierda la orilla sube a 3 m; a la derecha, a «alta»."""
    x = np.arange(N) * CELL - (N - 1) * CELL / 2; h = np.where(np.abs(x) < ancho / 2, fondo, np.where(x < 0, 3., alta)); k = np.abs(np.abs(x) - ancho / 2) < 3.; h = np.where(k, .4, h); return np.tile(h, (N, 1))


def via(p, kind="tierra"):
    L = Line(kind, resample(np.asarray(p, float), 5.), None, False, "camino"); L.h = np.zeros(len(L.p)); L.bridge = np.zeros(len(L.p), bool); L.x = []; return L


class Tendido(unittest.TestCase):
    """Un hilo eléctrico se apoya donde toca: ni salva un kilómetro de mar ni roza la loma."""
    poste = "PowerLine_EHV_01_pole"

    def linea(self, H, a, b, no=lambda x, z: False):
        W = mundo(H); S = SimpleNamespace(ok=lambda n, x, z, g, **k: None if no(x, z) else (0., 0.)); return W, electrica._postes(W, S, self.poste, np.array([a, b], float), np.random.default_rng(1))

    def test_no_hay_hilo_sobre_un_brazo_de_mar(self):
        z = N * CELL / 2; W, T = self.linea(canal(620.), (40., z), ((N - 1) * CELL - 40., z)); self.assertFalse(electrica._entera(W, self.poste, T))
        W, T = self.linea(canal(150.), (40., z), ((N - 1) * CELL - 40., z)); self.assertTrue(electrica._entera(W, self.poste, T))
        W.hilos = []; W.hilos.append((np.array([100., z]), np.array([900., z]), [(np.zeros(2), 13., np.zeros(2), 13.)], "alta")); self.assertEqual([0], [i for i, *_ in electrica.sin_poste(W)]); electrica.recoge(W); self.assertFalse(W.hilos)

    def test_la_loma_lleva_su_poste(self):
        x = np.arange(N) * CELL; m = (N - 1) * CELL / 2; loma = lambda c: np.tile(5. + 26. * np.exp(-((x - c) / 26.) ** 2), (N, 1)); z = m
        W, T = self.linea(loma(m + 60.), (m - 60., z), (m + 196., z)); self.assertTrue(all(electrica._luz(W, self.poste, a[0], b[0])[0] >= electrica.LUZ - .01 for a, b in zip(T, T[1:])))

    def test_si_en_la_recta_no_cabe_se_aparta(self):
        z = (N - 1) * CELL / 2; W, T = self.linea(np.full((N, N), 5.), (60., z), (960., z), lambda x, y: 300. < x < 720. and abs(y - z) < 5.); d = [float(np.linalg.norm(b[0] - a[0])) for a, b in zip(T, T[1:])]
        self.assertLess(max(d), 128. * 1.6); self.assertTrue(any(abs(p[1] - z) > 5. for p, _ in T))


class Pasos(unittest.TestCase):
    def test_un_brazo_de_mar_tiene_donde_tender_un_puente(self):
        for ancho in (16., 40., 90.):
            W = mundo(canal(ancho)); S = cruces.brazos(W); self.assertTrue(S, f"canal de {ancho} m sin ningún sitio de puente")
            for s in S: self.assertAlmostEqual(2 * s["w"], ancho, delta=8.); self.assertGreater(abs(s["n"][0]), .97); self.assertFalse(s.get("risco"))
            c = np.array([[S[0]["c"][0], S[0]["c"][1]]]); self.assertLess(float(cruces.agua(W, c)[0]), 5.6, "el brazo tiene que contar como agua para las vías")

    def test_el_mar_abierto_no_es_un_brazo(self): self.assertEqual([], cruces.brazos(mundo(canal(300.))))

    def test_con_un_risco_enfrente_el_tablero_va_a_la_orilla_baja(self):
        W = mundo(canal(60., alta=14.)); S = cruces.brazos(W); self.assertTrue(S); self.assertTrue(all(s.get("risco") for s in S)); self.assertLess(cruces.prevista(W, S[0]), 5.); self.assertLess(cruces.deck(W, S[0], "asfalto"), 5.)

    def test_un_terraplen_de_orilla_a_orilla_se_denuncia(self):
        m = (N - 1) * CELL / 2; L = via([(m - 120, m), (m + 120, m)]); W = mundo(canal(100.), [L]); self.assertFalse(cruces.diques(W, [])); z = np.arange(N) * CELL; W.H[np.abs(z - m) < 6.] = np.maximum(W.H[np.abs(z - m) < 6.], 1.6); d = cruces.diques(W, []); self.assertEqual(1, len(d), d); self.assertEqual("dique de lado a lado", d[0][0])
        W.H[z >= m + 6.] = np.maximum(W.H[z >= m + 6.], 1.); self.assertFalse(cruces.diques(W, []), "si detrás ya no hay agua, no se ha cerrado nada")

    def test_la_pasarela_del_sendero_no_salva_un_estrecho(self):
        W = mundo(canal(90.)); W.sites = cruces.brazos(W); m = (N - 1) * CELL / 2; c = W.sites[0]["c"]; self.assertIsNone(cruces.straighten(W, W.sites, resample(np.array([[m - 150, c[1]], [m + 150, c[1]]], float), 5.), "sendero"))


class Horquillas(unittest.TestCase):
    def test_se_abre_sin_mover_los_cabos(self):
        t = np.linspace(-np.pi / 2, np.pi / 2, 9); u = np.c_[200 + 3.6 * np.cos(t), 100 + 3.6 * np.sin(t)]; p = resample(np.vstack([[[60, 96.4]], u, [[60, 103.6]]]), 5.); W = mundo(np.full((N, N), 5.)); L = via(p, "asfalto"); L.p = p; L.h = np.full(len(p), 5.); F = export.pliegues(W, L); self.assertTrue(F, "la horquilla de prueba tenía que plegarse")
        k = int(np.linalg.norm(p - F[0][1], axis=1).argmin()); q = abre(p, network.HORQUILLA["asfalto"], [k]); L.p = q; L.h = np.full(len(q), 5.); self.assertFalse(export.pliegues(W, L)); self.assertLess(np.abs(q[[0, -1]] - p[[0, -1]]).max(), .1); self.assertGreater(float(np.min(radio(q)[2:-2])), 4.5)

    def test_una_curva_normal_se_deja_como_esta(self):
        t = np.linspace(0, np.pi, 40); W = mundo(np.full((N, N), 5.)); L = via(np.c_[300 + 60 * np.cos(t), 300 + 60 * np.sin(t)], "asfalto"); L.h = np.full(len(L.p), 5.); self.assertFalse(export.pliegues(W, L))


class EnSuSitio(unittest.TestCase):
    """Cada fallo se arregla donde está: ni se tira el mapa ni se toca lo de alrededor."""
    def test_dos_bahias_unidas_por_una_garganta_corta_tienen_puente(self):
        x = np.arange(N) * CELL - (N - 1) * CELL / 2; X, Z = np.meshgrid(x, x); H = np.where(np.abs(X) < 14. + 1.6 * np.maximum(np.abs(Z) - 14., 0.), -3., 3.); S = cruces.brazos(mundo(H))
        self.assertTrue(any(np.linalg.norm(s["c"] - (N - 1) * CELL / 2) < 40. for s in S), "la garganta se quedó sin sitio de puente")

    def test_el_estribo_sigue_la_rasante_de_su_via(self):
        m = (N - 1) * CELL / 2; L = via([(m - 160, m), (m + 160, m)]); u = np.abs(L.p[:, 0] - m); L.h = 5. + .3 * np.maximum(u - 14., 0.); L.x = [0]; x = np.abs(np.arange(N) * CELL - m); W = mundo(np.tile(np.where(x < 3., 1., 5. + .3 * np.maximum(x - 14., 0.)), (N, 1)), [L]); W.river_d = W.agua_d = np.tile(np.maximum(x - 3., 0.), (N, 1)).astype(np.float32); W.sites = [{"c": np.array([m, m]), "n": np.array([1., 0.]), "w": 3., "pieza": ("p", 10., 2., 1)}]
        v = np.array([1., 0.]); [detail.ramp(W, W.sites[0]["c"] + v * g * 7.5, v, 5., 0) for g in (-1, 1)]; k = (u > 6) & (u < 60); h = bil(W.H, L.p[k]); self.assertLess(np.abs(h - L.h[k]).max(), .12); self.assertLess((np.abs(np.diff(bil(W.H, np.c_[np.arange(m + 8, m + 70), np.full(62, m)])))).max(), .34, "el estribo no puede empinar la vía")

    def test_el_tramo_que_no_se_puede_rasar_sobra_solo_si_hay_otro_camino(self):
        a = via([(200, 200), (500, 200)]); b = via([(330, 200), (330, 230), (370, 230), (370, 200)]); W = mundo(np.full((N, N), 5.), [a, b]); E = jerarquia.grafo(W); q = np.array([350., 230.]); s = jerarquia.sobrantes(W, E, [q]); self.assertEqual(1, len(s)); self.assertLess(np.linalg.norm(W.roads[E[s[0]]["r"]].p[E[s[0]]["a"]:E[s[0]]["b"] + 1] - q, axis=1).min(), 6.)
        c = via([(300, 200), (300, 300)]); W = mundo(np.full((N, N), 5.), [a, c]); self.assertEqual([], jerarquia.sobrantes(W, jerarquia.grafo(W), [np.array([300., 260.])]), "sin otro camino no se quita nada")

    def test_el_banco_que_sigue_la_malla_se_reparte_y_el_cantil_no(self):
        H = np.full((201, 201), 10., np.float32) + (np.arange(201) * .1)[:, None].astype(np.float32); B = H.copy(); B[100:, 60:120] += 1.2; Q, n = desalinea(B); self.assertGreater(n, 0); self.assertLess(_racha(np.ascontiguousarray(Q), .7)[0] * CELL, 70.); self.assertLess(np.abs(Q - B)[:80].max(), 1e-5, "lejos del banco no cambia nada")
        C = H.copy(); C[100:, 60:120] += 8.; self.assertEqual(0, desalinea(C)[1]); self.assertEqual(0, desalinea(H)[1])

    def test_la_via_que_roza_a_otra_se_retira_lo_justo(self):
        a = via([(100, 200), (400, 200)], "asfalto"); b = via([(250, 201.5), (250, 320)]); W = mundo(np.full((N, N), 5.), [a, b]); [setattr(L, "fin", [0., 0.]) for L in (a, b)]; antes = encuentros.pisadas(W); encuentros._aparta(W); self.assertFalse(encuentros.pisadas(W)); self.assertLess(max(b.fin), 9.); self.assertEqual([0., 0.], a.fin); self.assertTrue(antes)

    def test_la_pared_que_no_se_puede_tender_lleva_muro(self):
        m = (N - 1) * CELL / 2; x = np.arange(N) * CELL - m; crudo = np.full((N, N), 7.); f = np.clip((60. - np.abs(x)) / 40., 0, 1) * np.clip((70. - np.abs(x)) / 40., 0, 1)[:, None]; H = crudo + np.where(x > 0, 2., -2.) * f          # una repisa de cuatro metros que muere hacia los lados
        W = mundo(H); W.crudo = crudo.astype(np.float32); W.items = {}
        vars(W.cfg).update(seed=7, traza=0, entorno="templado", variante="vega"); W.add = lambda l, n, px, pz, yaw, sc=1., **k: W.items.setdefault(l, []).append((n, px, pz, yaw, sc, k)); W.site = SimpleNamespace(W=W, sol=Solids(), edge=np.full((N, N), 20., np.float32)); self.assertTrue(relieve.cortados(W)); self.assertEqual(1, relieve.sujeta(W)); C = W.items["Contención"]
        self.assertGreaterEqual(len(C), 8); self.assertLess(max(abs(p[1] - m) for p in C), 4.); self.assertFalse(relieve.cortados(W))

    def test_un_estrecho_junto_al_borde_y_otro_de_playas_bajas_tambien_se_cruzan(self):
        x = np.arange(N) * CELL; X, Z = np.meshgrid(x, x); m = x[-1] / 2; agua = (np.abs(X - m) < 22.) & (Z < 60.) | (np.abs(X - m) > 90.) & (np.abs(X - m) < 200.) & (Z < 60.) | (np.abs(X - m) < 200.) & (Z < 14.); S = cruces.brazos(mundo(np.where(agua, -3., 3.)))
        self.assertTrue(any(abs(s["c"][0] - m) < 30. and s["c"][1] < 60. for s in S), "el estrecho del borde se quedó sin puente"); self.assertTrue(cruces.brazos(mundo(canal(40., alta=.25))), "una playa baja también es orilla")

    def test_donde_el_rio_sale_del_lago_el_puente_mide_el_agua_que_hay(self):
        m = (N - 1) * CELL / 2; x = np.arange(N) * CELL; X, Z = np.meshgrid(x, x); W = mundo(np.full((N, N), 3.)); p = np.c_[np.full(150, m), 100. + 5. * np.arange(150)]; W.rivers = [SimpleNamespace(p=p, w=np.full(150, 3.4), y=np.full(150, 1.5))]
        semi = 3.4 + 7. * np.exp(-((Z - 400.) / 60.) ** 2); W.river_d = (5. + np.abs(X - m) - semi).astype(np.float32); W.H = np.where(np.abs(X - m) < semi, .5, 3.).astype(np.float32); S = cruces.sites(W); self.assertTrue(S)
        for s in S: self.assertGreater(s["w"], 3.4 + 7. * np.exp(-((s["c"][1] - 400.) / 60.) ** 2) - 3.7)          # menos de eso ya lo salva el puente más corto
        self.assertTrue(all(s["w"] > 8.5 for s in S if abs(s["c"][1] - 400.) < 25.))

    def test_la_isla_fortificada_es_suya_entera(self):
        x = np.arange(N) * CELL - (N - 1) * CELL / 2; X, Z = np.meshgrid(x, x); H = np.where(np.hypot(X, Z) < 110., 6., np.where(np.abs(X) > 260., 5., -3.)); m = (N - 1) * CELL / 2; W = mundo(H); W.pois = []
        F = {"kind": "isla fortificada", "mundo": np.array([[40., 0.], [80., 0.], [80., 40.], [40., 40.]]) + m, "todo": np.array([[40., 0.], [80., 0.], [80., 40.], [40., 40.]]) + m}; W.reservas = [F]; militar.veta(W); hay = lambda M, x, z: bool(M[int((z + m) / CELL), int((x + m) / CELL)])
        self.assertTrue(hay(W.recinto, -80., 0.), "la otra punta de la isla quedó abierta a los caminos"); self.assertTrue(hay(W.veto, -120., 0.)); self.assertFalse(hay(W.recinto, 290., 0.), "tierra firme no es de la isla"); W.H[:] = 5.; self.assertFalse(militar.suelo_propio(W, F).any())

    def test_el_ramal_que_se_queda_corto_llega_a_la_via(self):
        a = via([(100, 200), (400, 200)], "asfalto"); b = via([(250, 204.5), (250, 320)]); c = via([(350, 120), (350, 205)]); W = mundo(np.full((N, N), 5.), [a, b, c]); net = SimpleNamespace(wet=lambda p, k="": False, tablero=lambda L: setattr(L, "bridge", np.zeros(len(L.p), bool)))
        self.assertEqual(1, network.llegan(W, net)); self.assertAlmostEqual(200., float(b.p[0][1]), delta=.2); self.assertEqual(len(b.p), len(b.h)); self.assertAlmostEqual(205., float(c.p[-1][1]), delta=.1, msg="la que ya la ha cruzado no se dobla sobre sí misma")

    def test_dos_pistas_que_se_siguen_cruzan_el_sendero_sin_quiebro(self):
        s = via([(100, 200), (400, 200)], "sendero"); a = via([(252.5, 80), (252.5, 200)]); b = via([(247.5, 200), (247.5, 320)]); W = mundo(np.full((N, N), 5.), [s, a, b]); net = SimpleNamespace(wet=lambda p, k="": False, tablero=lambda L: setattr(L, "bridge", np.zeros(len(L.p), bool)))
        self.assertEqual(1, network.llegan(W, net)); np.testing.assert_allclose(a.p[-1], [250., 200.], atol=.1); np.testing.assert_allclose(b.p[0], [250., 200.], atol=.1); self.assertFalse(encuentros.montadas(W.roads, lambda K: network.SPEC[K.kind][1]))

    def test_un_repecho_que_se_salva_con_poca_tierra_no_cierra_el_paso(self):
        x = np.arange(N) * CELL; X, _ = np.meshgrid(x, x); H = 5. + .33 * np.clip(X - 240., 0, 26.); L = via([(200, 200), (300, 200)], "pista forestal"); L.h = bil(H.astype(np.float32), L.p); W = mundo(H, [L]); E = jerarquia.grafo(W); self.assertGreater(max(e["g"] for e in E), .3)
        self.assertGreater(jerarquia._allana(W, E, 2), 0); self.assertLess(max(e["g"] for e in E), .3); H = 5. + .4 * np.clip(X - 210., 0, 80.); L.h = bil(H.astype(np.float32), L.p); W = mundo(H, [L]); self.assertEqual(0, jerarquia._allana(W, jerarquia.grafo(W), 2), "una ladera seguida sí lo cierra")

    def test_dos_calzadas_pegadas_van_a_la_misma_cota_salvo_en_plena_ladera(self):
        y = np.full(4, 90.); z = np.array([88.2, 89.6, 86.4, 85.]); lim = np.array([0., .5, 1.6, 0.]); np.testing.assert_allclose(network.arrima(z, y, lim), [90., 89.6, 88.4, 85.], atol=.01)

    def test_por_mar_abierto_no_se_tiende_una_carretera(self):
        m = (N - 1) * CELL / 2; p = via([(m - 200, m), (m + 200, m)]).p; f = lambda ancho: network.Net.vado(SimpleNamespace(W=mundo(canal(ancho))), p)
        self.assertGreater(f(160.), 50.); self.assertLess(f(30.), 50.); self.assertEqual(0., f(0.))

    def test_las_salidas_estan_donde_se_llega_desde_los_pueblos(self):
        m = (N - 1) * CELL / 2; W = mundo(canal(160.) * 2.); W.cfg.size = m * 2; vars(W.cfg).update(seed=7, traza=0, entorno="templado", variante="vega"); W.river_d = np.full((N, N), 99., np.float32); W.nuclei = [{"p": np.array([m - 180., m])}]; T = W.H[::4, ::4]; net = SimpleNamespace(h=T.astype(float), extra=np.where(T < 1.2, 400., 0.), k=4, c=4. * CELL)
        E = network.exits(W, net); self.assertTrue(E); self.assertTrue(all(e[0] < m - 70. for e in E), E)

    def test_el_ramal_a_plomo_llega_a_la_via_de_arriba_por_otro_sitio(self):
        x = np.arange(N) * CELL; X, Z = np.meshgrid(x, x); H = 5. + .45 * np.clip(Z - 250., 0, 60.) - .06 * np.abs(X - 300.) * np.clip((Z - 250.) / 60., 0, 1); a = via([(60, 330), (540, 330)]); b = via([(300, 130), (300, 330)]); W = mundo(H, [a, b]); W.nat = W.H.copy(); W.pois = []; [setattr(L, "h", bil(W.H, L.p)) for L in (a, b)]
        V = network.desliza(W, SimpleNamespace(wet=lambda p, k="": False), np.array([300., 290.])); self.assertTrue(V, "no encontró otra llegada"); cuesta = lambda p, h: abs(h[-1] - h[0]) / float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
        for L, q in V: self.assertIs(L, b); self.assertLess(np.linalg.norm(q[0] - b.p[0]), 1.); self.assertLess(abs(q[-1][1] - 330.), 1.); self.assertGreater(abs(q[-1][0] - 300.), 12.); k = q[:, 1] > 249.; self.assertLess(cuesta(q[k], bil(W.H, q[k])), .3)

    def test_ningun_control_se_pone_en_un_puente(self):
        m = (N - 1) * CELL / 2; W = mundo(canal(40.)); W.sites = cruces.brazos(W); s = W.sites[0]; s["used"] = True; self.assertTrue(militar.en_puente(W, s["c"])); self.assertTrue(militar.en_puente(W, s["c"] + s["n"] * (s["w"] + 20.))); self.assertFalse(militar.en_puente(W, s["c"] + s["n"] * (s["w"] + 90.)))

    def test_el_desnivel_entre_dos_brazos_del_rio_se_reparte_en_cuesta(self):
        x = np.arange(161) * CELL; X, _ = np.meshgrid(x, x); D = np.minimum(np.abs(X - 135.), np.abs(X - 185.)).astype(np.float32); Z = np.where(X < 160., 10., 16.).astype(np.float32); S = np.full(X.shape, 3., np.float32); H = Z + .5; H[:, 0] = 10.5; antes = np.full(X.shape, 40.)
        Q = H.copy(); self.assertEqual(1, terrain.tiende_saltos(Q, antes, D, Z, S)); self.assertLess(np.abs(np.diff(Q, axis=1)).max(), 1.7); k = D < 15.; np.testing.assert_allclose(Q[k], H[k], atol=.01)
        Q = H.copy(); self.assertEqual(0, terrain.tiende_saltos(Q, H.copy(), D, Z, S), "la montaña que el río no ha tallado conserva sus escarpes")

    def test_al_repartir_el_desnivel_no_se_rompe_la_mota(self):
        x = np.arange(161) * CELL; X, _ = np.meshgrid(x, x); D = np.minimum(np.abs(X - 135.), np.abs(X - 185.)).astype(np.float32); Z = np.where(X < 160., 10., 16.).astype(np.float32); S = np.full(X.shape, 3., np.float32); H = Z + .5; antes = np.full(X.shape, 40.); dique = np.where((X > 160.) & (D < 24.), 16.3, -1e9)
        Q = H.copy(); terrain.tiende_saltos(Q, antes, D, Z, S, dique); self.assertGreater(Q[(X > 161.) & (D < 23.)].min(), 16.25); self.assertGreater(Q[80, 78], H[80, 78] + .5)

    def test_el_valle_al_pie_de_una_montana_enorme_no_acaba_en_un_paredon(self):
        for alto in (150., 320., 420.):
            W = mundo(np.zeros((N, N))); W.cfg = Config(seed=3, size=(N - 1) * CELL); H = np.full((N, N), 100. + alto, np.float32); L = via([[512., 20.], [512., 1000.]]); L.h = np.full(len(L.p), 100.); L.sc = np.full(len(L.p), 1.5); W.rivers = [L]
            D, Z, S = np.full(H.shape, 1e9, np.float32), np.zeros(H.shape, np.float32), np.ones(H.shape, np.float32); terrain.stamp(D, Z, S, L.p, L.h, L.sc, 16 * 1.5 + terrain.ALCANCE / .75); H, m = terrain.talla(W, H, D, Z, S, np.array([0., 4., 8., 24.]), np.array([-1., 0., 1., 2.])); g = np.abs(np.diff(H[100:400], axis=1)).max()
            self.assertLess(W.saltos.max(), .5, f"{alto} m"); self.assertLess(g, 14., f"un corte de {g:.1f} m en una casilla con {alto} m de montaña")

    def test_la_senda_que_no_mueve_tierra_no_es_una_zanja(self):
        W = mundo(np.full((N, N), 20.)); W.nat = W.H + 18.; L = via([[300., 500.], [500., 500.]], "sendero"); L.h = bil(W.H, L.p); self.assertEqual(["zanja o dique"], [q[0] for q in network.rasante(W, L)]); L.encima = True; self.assertEqual([], network.rasante(W, L))
        W.H += (np.arange(N) * CELL * .9).astype(np.float32)[None]; L.h = bil(W.H, L.p); self.assertEqual(["rampa impracticable"], [q[0] for q in network.rasante(W, L)])

    def test_el_acceso_a_una_base_cuenta_el_escalon_de_su_entronque(self):
        K, M = via([[200., 100.], [200., 900.]], "asfalto"), via([[205., 500.], [305., 500.]]); K.h[:] = 114.; g = np.array([305., 500.]); W = mundo(np.zeros((N, N)), [K, M]); W.llanos = [(g, 20.)]
        M.h = np.minimum(127.5 + np.arange(len(M.p)) * 1.6, 146.6); une, m, h = militar.subida(W, M, g, 146.6); self.assertLess(une, 9.); self.assertGreater(m, .36, "sale 13 m por encima de la carretera y se da por bueno"); self.assertAlmostEqual(h, 146.6, places=3)
        M.h = np.linspace(114.4, 127., len(M.p)); self.assertLess(militar.subida(W, M, g, 127.)[1], .14)

    def test_una_via_que_se_vuelve_a_trazar_llega_a_la_puerta(self):
        L = via([[100., 500.], [900., 500.]], "asfalto"); L.tag = "fob"; otra = via([[100., 300.], [100., 700.]]); W = mundo(np.zeros((N, N)), [L, otra]); W.pois = [{"kind": "base militar", "p": np.array([900., 500.]), "road": L}]
        corta, larga = via([[100., 500.], [760., 500.]], "asfalto"), via([[100., 500.], [500., 560.], [900., 500.]], "asfalto"); peor = [.9]
        def suma(Ls): W.roads = W.roads + [Ls]; return [Ls]
        net = SimpleNamespace(lock=np.zeros((N, N), bool), relleno=None, add=suma, route=lambda *a: net.traza)
        with mock.patch.multiple(network, huellas=lambda *a: [L], asienta=lambda *a: None, sueltas=lambda W: 0, rasante=lambda W, M, h=1.: ["mal"] if M is L and peor[0] > h else []):
            net.traza = corta; network.repasa(W, net); self.assertTrue(any(M is L for M in W.roads), "se cambió por una traza que no llega a la base"); self.assertIs(W.pois[0]["road"], L)
            net.traza = larga; network.repasa(W, net); self.assertFalse(any(M is L for M in W.roads)); self.assertIs(W.pois[0]["road"], larga)

    def test_la_ladera_no_rebosa_la_muralla(self):
        m = (N - 1) * CELL / 2; E = np.array([[-30., -30.], [30., -30.], [30., 30.], [-30., 30.]]) + m; x = np.arange(N) * CELL - m; X, Z = np.meshgrid(x, x); W = mundo(np.where((np.abs(X) < 30) & (np.abs(Z) < 30), 5., np.where(X >= 30, 5.6 + .1 * (X - 30), 3.))); v = {"E": E, "P": E, "c": 5., "y": 5., "abre": []}
        p = np.c_[np.full(20, m + 31.), np.linspace(m - 20, m + 20, 20)]; self.assertGreater(bil(W.H, p).max(), 5.3); self.assertGreater(niveles.rebaja(W, [v], v), 0); self.assertLess(bil(W.H, p).max(), 5.3); self.assertAlmostEqual(3., float(bil(W.H, np.array([[m - 40., m]]))[0]), places=3)

    def test_una_junta_abierta_se_ve_aunque_falte_una_losa_en_medio(self):
        q = np.vstack([np.c_[np.linspace(0, 20, 401), np.zeros(401)], np.c_[np.full(400, 20.), np.linspace(.05, 20, 400)]]); I, P, K = [160, 240, 430, 510], [80] * 4, [False] * 4
        for g in (1, -1): self.assertFalse(aceras._abiertas(q, g, I, P, K, None, 22.))
        self.assertEqual([[], [430]], sorted(aceras._abiertas(q, g, I, P, K, None, 22., 6.) for g in (1, -1)))

    def test_un_paseo_muy_corto_tambien_se_viste(self):
        r = np.random.default_rng(3); self.assertEqual(5., ribera.entre(r, 6., 4.)); self.assertTrue(all(3. <= ribera.entre(r, 3., 9.) <= 9. for _ in range(50)))


if __name__ == "__main__": unittest.main()
