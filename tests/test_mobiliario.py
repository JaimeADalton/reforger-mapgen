"""Regresiones de composición. Se ejecutan sin Workbench y sin mapas externos."""

from collections import Counter
import copy
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapgen import audit, mobiliario as mob
from mapgen.alineacion import apoyar, desvio, giro
from mapgen.core import Line
from mapgen.solid import CERCA, Solids, foot, rot

BANCO = "BenchStreet_01_yellow_red"
PAPELERA = "TrashBin_01"
JARDINERA = "FlowerpotStreet_01_rect_long_begonia_white"
ACERA = "AsphaltPavement_01_Narrow_4m_A"


def pieza(n, x, z, y=0., *, tag="", roll=0.):
    return n, float(x), float(z), float(y), 1., 0., 0., float(roll), tag


def llano(**capas):
    h = np.full((129, 129), 22., np.float32)
    return SimpleNamespace(
        cfg=SimpleNamespace(size=256), H=h, roads=[], river_d=np.full_like(h, 50.),
        rail_d=None, mil_d=None, site=SimpleNamespace(paso=Solids(), cam=Solids()),
        buildings=[], bridges=[], items=capas, log={}, escenas_urbanas=[])


def plan(w):
    return mob.Plan(w, audit.table(w))


def escena(w, capa, nombre, indices, rumbo):
    w.escenas_urbanas.append((capa, nombre, rumbo, tuple(w.items[capa][i][1:3] for i in indices)))


def aplicar(w):
    p = plan(w)
    antes = p.incidencias()
    p.resuelve(antes)
    p.aplicar()
    return p, [c.motivo for c in antes]


def paseo():
    # Fragmento de Ciudad del Río. Traslación rígida de las coordenadas
    # de la captura. El banco delantero pertenece a otra intervención.
    w = llano(Muelle=[pieza(BANCO, 101.291, 101.689, 11.462),
                      pieza(BANCO, 100., 100.68, 15.961),
                      pieza(JARDINERA, 101.988, 100.074, 16.524),
                      pieza(JARDINERA, 98.010, 101.189, 14.563),
                      pieza(PAPELERA, 103.134, 99.676, 14.971)],
              Aceras=[pieza(ACERA, 98.869, 98.397, 3.341), pieza(ACERA, 102.911, 98.162, 1.588)])
    escena(w, "Muelle", "bancos de calle", [1, 2, 3, 4], math.degrees(math.atan2(1.115, 3.978)))
    return w


class Mobiliario(unittest.TestCase):
    def test_paseo_del_rio(self):
        w = paseo()
        original = copy.deepcopy(w.items)
        p, motivos = aplicar(w)
        self.assertIn("banco delante", motivos)
        self.assertIn("asiento repetido", motivos)
        self.assertEqual(p.incidencias(), [])
        a, b, j, k, t = w.items["Muelle"]
        self.assertGreater(math.dist(a[1:3], b[1:3]), 4.)
        self.assertLess(math.dist(b[1:3], original["Muelle"][1][1:3]), 1.)
        for q in (b, j, k, t):
            self.assertAlmostEqual(q[3], 3.341)
        self.assertAlmostEqual(math.degrees(math.atan2(k[2]-j[2], j[1]-k[1])), 3.341)
        self.assertEqual(w.items["Aceras"], original["Aceras"])
        self.assertEqual(Counter(q[0] for q in w.items["Muelle"]),
                         Counter(q[0] for q in original["Muelle"]))

    def test_banco_solo_y_giro_inverso(self):
        w = llano(Calle=[pieza(BANCO, 102, 102.2, 190.)], Aceras=[pieza(ACERA, 100, 100)])
        _, motivos = aplicar(w)
        self.assertEqual(motivos, ["alineación"])
        self.assertEqual(w.items["Calle"][0][3], 180.)
        self.assertAlmostEqual(desvio(179., 1.), 2.)
        self.assertAlmostEqual(giro(359., 1.), 2.)

    def test_mide_la_tangente_local_y_no_la_media_del_paseo(self):
        w = llano(Muelle=[])
        w.ejes_paseo = {}
        for x, y in ((50., 16.), (78., 42.)):
            delta = rot(y)[:, 0]*1.8
            w.items["Muelle"].extend([pieza(BANCO, x, 80., y), pieza(PAPELERA, x+delta[0], 80.+delta[1], -36.813)])
            escena(w, "Muelle", "paseo", [-2, -1], y)
            for q in w.items["Muelle"][-2:]:
                w.ejes_paseo[q[1:3]] = y
        p, antes = aplicar(w)
        self.assertEqual(antes.count("papelera girada"), 2)
        self.assertEqual(p.incidencias(), [])
        self.assertEqual([round(q[3]) for q in w.items["Muelle"]], [16, 16, 42, 42])

    def test_arcen_y_cruce(self):
        w = llano(Calle=[pieza(BANCO, 90, 106, 8.)])
        w.roads = [Line("calle", np.array([[60., 100.], [120., 100.]]))]
        p = plan(w)
        self.assertEqual(p.referencia(0).fuente, "arcén")
        self.assertAlmostEqual(p.objetivo(0), 0.)
        w.items["Aceras"] = [pieza(ACERA, 88, 104, 7.), pieza(ACERA, 100, 103, 90.)]
        self.assertAlmostEqual(plan(w).objetivo(0), 7.)

    def test_ningun_giro_inventado_en_un_claro(self):
        w = llano(Parque=[pieza(BANCO, 90, 106, 47.)])
        self.assertIsNone(plan(w).referencia(0))
        self.assertEqual(aplicar(w)[1], [])

    def test_asiento_delante_de_una_parada(self):
        w = llano(Calle=[pieza(BANCO, 75, 110)], Detalle=[pieza(BANCO, 75.4, 111.05)])
        p, a = aplicar(w)
        self.assertIn("banco delante", a)
        self.assertEqual(w.items["Calle"][0], pieza(BANCO, 75, 110))
        self.assertGreater(math.dist(w.items["Detalle"][0][1:3], (75., 110.)), 2.45)
        self.assertEqual(p.incidencias(), [])

    def test_frente_entre_capas_y_jardinera(self):
        for nombre in (JARDINERA, PAPELERA, "TrashBin_02", "HydrantStreet_01"):
            with self.subTest(nombre=nombre):
                w = llano(Detalle=[pieza(BANCO, 84, 100)], Calle=[pieza(nombre, 84, 100.84)])
                p, a = aplicar(w)
                self.assertIn("frente ocupado", a)
                self.assertEqual(w.items["Detalle"][0], pieza(BANCO, 84, 100))
                self.assertEqual(p.incidencias(), [])

    def test_residuos_a_distancia_incluso_entre_capas(self):
        w = llano(Calle=[pieza(PAPELERA, 80, 100)], Parque=[pieza("BinStreet_01", 81.76, 100)],
                  Detalle=[pieza("TrashBin_02", 80, 101)])
        p, a = aplicar(w)
        self.assertIn("servicio repetido", a)
        self.assertGreaterEqual(math.dist(p.q[0][1:3], p.q[1][1:3]), 14.)
        self.assertEqual(p.incidencias(), [])

    def test_comedor_y_reunion_intencionados(self):
        w = llano(Militar=[pieza("TrashBin_02", 70+k*.8, 83, tag="m0:") for k in range(3)],
                  Parque=[pieza(BANCO, 90, 90), pieza(BANCO, 90, 91, 180)])
        escena(w, "Parque", "fuego", [0, 1], 0.)
        original = copy.deepcopy(w.items)
        self.assertEqual(aplicar(w)[1], [])
        self.assertEqual(w.items, original)

    def test_conserva_filas_laterales_y_asientos_enfrentados(self):
        for x, z, y in ((83, 80, 0), (80, 82.4, 180)):
            w = llano(Calle=[pieza(BANCO, 80, 80), pieza(BANCO, x, z, y)])
            self.assertEqual(plan(w).incidencias(), [])

    def test_invariante_al_rotar_y_desplazar_el_paseo(self):
        for semilla in range(24):
            with self.subTest(semilla=semilla):
                rng = np.random.default_rng(semilla)
                rumbo = rng.uniform(-180, 180)
                origen = rng.uniform(55, 190, 2)
                eje = rot(rumbo)
                w = paseo()
                for capa, qs in w.items.items():
                    for i, q in enumerate(qs):
                        punto = origen+eje @ (np.array(q[1:3])-100)
                        qs[i] = (q[0], *punto, q[3]+rumbo, *q[4:])
                beta = w.escenas_urbanas.pop()[2]
                escena(w, "Muelle", "bancos de calle", [1, 2, 3, 4], beta+rumbo)
                p, motivos = aplicar(w)
                self.assertIn("banco delante", motivos)
                self.assertFalse(p.incidencias())
                self.assertEqual(len(w.items["Muelle"]), 5)
                for q in w.items["Muelle"][1:]:
                    self.assertAlmostEqual(giro(q[3], 3.341+rumbo), 0.)

    def test_banco_fijo_no_inmuniza_la_papelera(self):
        for giro_bin, distancia, motivo in ((90., 1.65, "papelera girada"),
                                          (0., 1.04, "recipiente pegado")):
            banco = pieza("BenchWooden_01", 100, 100, tag="m0:menudo")
            cubo = pieza(PAPELERA, 100+distancia, 100, giro_bin, tag="m0:menudo")
            w = llano(Militar=[banco, cubo])
            p, avisos = aplicar(w)
            self.assertIn(motivo, avisos)
            self.assertFalse(p.incidencias())
            self.assertEqual(w.items["Militar"][0], banco)
            self.assertEqual(w.items["Militar"][1][8], cubo[8])

    def test_cubo_de_otra_escena_junto_a_la_hoguera(self):
        banco = pieza("BenchWooden_03", 80, 80)
        w = llano(Detalle=[banco, pieza("TrashBin_02", 81.07, 80)])
        escena(w, "Detalle", "fuego", [0], 0.)
        p, motivos = aplicar(w)
        self.assertIn("recipiente pegado", motivos)
        self.assertEqual(w.items["Detalle"][0], banco)
        self.assertFalse(p.incidencias())

    def test_un_traslado_no_genera_otra_diagonal_ni_un_contacto_de_esquinas(self):
        w = llano(Parque=[pieza("BenchWooden_03", 90, 90), pieza("BenchWooden_01", 100, 100)])
        p = plan(w)
        for x, z, y in ((101.8, 101.24, 0.), (100., 100.97, 90.)):
            self.assertIsNone(p._probar(0, (0,), np.array([x, z]), y, "asiento repetido"))
        self.assertIsNotNone(p._probar(0, (0,), np.array([104., 100.]), 0., "asiento repetido"))

    def test_sin_salida_no_se_gira_el_asiento_contra_la_pared(self):
        from unittest.mock import patch

        w = llano(Detalle=[pieza(BANCO, 90, 90, tag="pared")])
        p = plan(w)
        with patch.object(p, "_contra_pared", return_value=True):
            self.assertIsNone(p._probar(0, (0,), np.array([90., 90.]), 180., "frente ocupado"))
            self.assertIsNotNone(p._probar(0, (0,), np.array([94., 90.]), 0., "frente ocupado"))

    def test_hojas_altas_en_la_salida_de_una_reubicacion(self):
        w = llano(Calle=[pieza(BANCO, 90, 90)], Plantas=[pieza("p_arctium_lappa_0s", 95, 90.84)])
        p = plan(w)
        self.assertIsNone(p._probar(0, (0,), np.array([95., 90.]), 0., "frente ocupado"))
        self.assertIsNotNone(p._probar(0, (0,), np.array([99., 90.]), 0., "frente ocupado"))

    def test_bateria_de_contenedores_de_patio(self):
        w = llano(Detalle=[pieza("GarbageContainer_01", 90, 90, -4.),
                           pieza("GarbageContainer_01", 91.75, 90, 7.5)])
        escena(w, "Detalle", "contenedor", [0, 1], 0.)
        p, motivos = aplicar(w)
        self.assertIn("alineación", motivos)
        self.assertEqual(p.incidencias(), [])
        self.assertEqual([round(q[3]) % 360 for q in w.items["Detalle"]], [0, 0])


    def test_respeta_paso_cerramiento_y_cauce(self):
        w = llano(Calle=[pieza(BANCO, 90, 90)], Cercados=[pieza("BrickWallOld_01_white_8m_A", 88, 93.)])
        p = plan(w)
        w.site.paso.add(foot(BANCO, 97, 90, 0., 1.), CERCA)
        self.assertTrue(p._cruza(0, np.array([90., 98.])))
        self.assertIsNone(p._probar(0, (0,), np.array([97., 90.]), 0., "inclinación"))
        w.river_d[:] = 0.
        self.assertIsNone(p._probar(0, (0,), np.array([84., 86.]), 0., "inclinación"))

    def test_acceso_de_solar_incluso_sin_porton(self):
        w = llano(Detalle=[pieza("BenchWooden_01", 70, 80)])
        w.site.units = [{"pasos": [([74, 80], 1., [1, 0])]}]
        p = plan(w)
        self.assertIsNone(p._probar(0, (0,), np.array([74., 80.]), 0., "inclinación"))
        self.assertIsNotNone(p._probar(0, (0,), np.array([72., 80.]), 0., "inclinación"))

    def test_sin_espacio_conserva_y_avisa(self):
        w = llano(Calle=[pieza(BANCO, 75, 110), pieza(BANCO, 75, 111)])
        w.rail_d = np.zeros_like(w.H)
        original = copy.deepcopy(w.items)
        p, a = aplicar(w)
        self.assertTrue(a)
        self.assertTrue(p.incidencias())
        self.assertEqual(w.items, original)

    def test_apoyo_en_talud_y_pendiente_suave(self):
        q = pieza(BANCO, 100, 100)
        w = llano(Calle=[q])
        w.H[:, :] += np.arange(129)*.8
        self.assertIsNone(apoyar(w, q, 8.5))
        w.H[:, :] = 20 + np.arange(129)*.1
        nueva = apoyar(w, q, 8.5)
        self.assertAlmostEqual(nueva[7], -math.degrees(math.atan(.05)), places=3)
        self.assertLess(abs(nueva[5]), .01)

    def test_un_banco_con_carga_no_se_separa(self):
        w = llano(Detalle=[pieza(BANCO, 82, 81, roll=12),
                           pieza("CardboardBox_02", 82, 81, tag="sobre")])
        original = copy.deepcopy(w.items)
        p, a = aplicar(w)
        self.assertIn("inclinación", a)
        self.assertEqual(w.items, original)
        self.assertFalse(p.ocupados)

    def test_recupera_una_papelera_que_antes_se_descartaba(self):
        w = llano(Calle=[pieza(PAPELERA, 100, 100)])
        w.pendientes_urbanos = [("Calle", pieza(PAPELERA, 100, 101))]
        p, _ = aplicar(w)
        self.assertEqual(len(w.items["Calle"]), 2)
        self.assertGreaterEqual(math.dist(p.q[0][1:3], p.q[1][1:3]), 14.)

    def test_una_pared_no_es_opcional_durante_el_ajuste(self):
        w = llano(Detalle=[pieza(BANCO, 100, 100, tag="pared")])
        p = plan(w)
        self.assertIsNone(p._probar(0, (0,), np.array([100., 100.]), 3., "alineación"))

    def test_revierte_solo_el_grupo_invalido(self):
        w = paseo()
        w.items["Calle"] = [pieza(BANCO, 62, 66, roll=18)]
        original = copy.deepcopy(w.items)
        llamadas = []

        def comprobar(w, cache):
            llamadas.append(1)
            if len(llamadas) == 1:
                return dict(fallos=1, detalle={"puerta tapada": 1}, faltas=[("puerta tapada", 1, None)])
            return dict(fallos=0, faltas=[])

        a = mob.finaliza(w, dict(fallos=0), {"tabla_urbana": audit.table(w)}, comprobar)
        self.assertEqual(a["fallos"], 0)
        self.assertEqual(len(llamadas), 2)
        self.assertEqual(w.items["Muelle"][1:], original["Muelle"][1:])
        self.assertNotEqual(w.items["Calle"], original["Calle"])
        self.assertIn("descartes", w.log["mobiliario"])

    def test_restaura_si_falla_la_auditoria(self):
        w = paseo()
        copia = copy.deepcopy(w.items)

        def comprobar(w, cache):
            raise RuntimeError("prueba")

        with self.assertRaisesRegex(RuntimeError, "prueba"):
            mob.finaliza(w, {}, {"tabla_urbana": audit.table(w)}, comprobar)
        self.assertEqual(w.items, copia)

    def test_determinismo(self):
        a, b = paseo(), paseo()
        aplicar(a)
        aplicar(b)
        self.assertEqual(a.items, b.items)
        self.assertTrue(np.array_equal(a.H, b.H))


if __name__ == "__main__":
    unittest.main()
