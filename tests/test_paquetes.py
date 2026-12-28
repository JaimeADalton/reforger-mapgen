"""Paquetes: con el juego base no entra ninguna pieza ajena, y un trasto no obliga a una descarga: python -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapgen import core, entornos, paquetes
from mapgen.core import Config

BICI, CASA = "old_bike", "House_C_12_EP1"


def mundo(items, casas=()): return SimpleNamespace(items=items, buildings=[{"pf": n, "f": (0., 0.)} for n in casas], log={})
def pieza(n, x=0.): return (n, x, 0., 0., 1., 0., 0., 0., "")


class Paquetes(unittest.TestCase):
    def setUp(self): core.SOLO_BASE[0] = True; core.MAPA[0] = None
    def tearDown(self): core.SOLO_BASE[0] = False; core.MAPA[0] = None

    def test_la_puerta_no_deja_pasar_piezas_ajenas(self):
        W = SimpleNamespace(items={}); alta = lambda n: core.World.add(W, "Parque", n, 0., 0.)
        alta(BICI); self.assertFalse(W.items.get("Parque")); core.SOLO_BASE[0] = False; alta(BICI); self.assertEqual(1, len(W.items["Parque"]))

    def test_la_revision_la_ve_aunque_haya_entrado(self):
        W = mundo({"Parque": [pieza(BICI)]}, [CASA]); self.assertEqual(2, len(paquetes.fuera(W))); core.SOLO_BASE[0] = False; self.assertEqual([], paquetes.fuera(W))

    def test_una_bicicleta_no_trae_un_paquete(self):
        core.SOLO_BASE[0] = False; W = mundo({"Parque": [pieza(BICI), pieza("Stool_02", 5.)]}); self.assertEqual([paquetes.de(BICI)], paquetes.aligera(W)); self.assertEqual({}, paquetes.usados(W)); self.assertIn(pieza("Stool_02", 5.), W.items["Parque"])

    def test_donde_el_paquete_ya_hace_falta_se_queda(self):
        core.SOLO_BASE[0] = False; W = mundo({"Parque": [pieza(BICI)]}, [CASA]); self.assertEqual([], paquetes.aligera(W)); self.assertEqual(1, len(W.items["Parque"]))

    def test_un_taller_corriente_se_cambia_por_otro_del_juego(self):
        core.SOLO_BASE[0] = False; from mapgen.solid import foot, quad
        for y in (0., 37., 242.):
            W = mundo({}); f = foot("Repair Center", 100., 200., y); W.buildings = [{"pf": "Repair Center", "x": 100., "z": 200., "yaw": y, "f": f}]; paquetes.aligera(W); b = W.buildings[0]; self.assertIsNone(paquetes.de(b["pf"]))
            d = quad(b["f"]) - np.array(f[:2]); u = np.array(f[2:4]); v = np.array([-f[3], f[2]]); self.assertLess(np.abs(d @ u).max(), f[4] + .25); self.assertLess(np.abs(d @ v).max(), f[5] + .25)

    def test_cada_paisaje_lleva_solo_lo_suyo(self):
        """Ni el ártico, ni la costa, ni el Mediterráneo, ni el bocage o la media montaña piden paquetes, salvo el del ferrocarril si tienen vía."""
        libres = {("templado", "bocage costero"), ("templado", "media montaña")} | {(e, v["nombre"]) for e in ("artico", "costero", "mediterraneo") for v in entornos.ENTORNOS[e]["variantes"]}
        for e, E in entornos.ENTORNOS.items():
            for v in E["variantes"]:
                for s in (3, 4, 5, 6):
                    c = Config(seed=s, size=2048, entorno=e, variante=v["nombre"]); entornos.aplica(c); si = core.permitidos(c)
                    if (e, v["nombre"]) in libres: self.assertLessEqual(si, {"RailEnfusionRedux"}, f"{e} {v['nombre']}")
                    self.assertEqual("ArmaTerrainCore" not in si, core.vetada(BICI), f"{e} {v['nombre']}")

    def test_solo_base_no_activa_ninguno_en_ninguna_variante(self):
        for e, E in entornos.ENTORNOS.items():
            for v in E["variantes"]: entornos.aplica(Config(seed=5, size=2048, entorno=e, variante=v["nombre"], solo_base=True)); self.assertEqual((set(), True), (set(core.ACTIVOS), core.SOLO_BASE[0]), f"{e} {v['nombre']}")
        entornos.restaura(); self.assertFalse(core.SOLO_BASE[0])


if __name__ == "__main__": unittest.main()
