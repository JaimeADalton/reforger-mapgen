"""Cada portón, de la familia de su cercado: python tests/test_portones.py"""
import re
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapgen import acento, entornos, industria, lots, patio
from mapgen.core import Config, World, has, pf
from mapgen.site import Site

MADERA, OBRA, METAL = r"(DoorSet_|Door_)?Wooden(Fence|Wall)", r"Brick(Gate|Wall)_0|DoorSet_MetalGate_0[12]_", r"DoorSet_MetalGate_0[12]_"
HECHURA = {"madera": MADERA, "tabla": MADERA, "estacas": MADERA, "rústica": MADERA, "piedra": MADERA, "palos": MADERA, "travesaños": MADERA, "tapia": OBRA, "ladrillo": OBRA, "hormigón": METAL, "malla azul": "DoorSet_NetFence_01.*_blue$", "malla parda": "DoorSet_NetFence_01.*_brown$", "malla verde": "DoorSet_NetFence_01.*_green$",
           "malla": r"(DoorSet_)?NetFence_02_Gate", "industrial": r"(DoorSet_)?NetFence_02_Gate", "pilares": "DoorSet_NetFence_01.*_brown$", "chapa clara": r"DoorSet_TinWall_01_Gate(_Small)?$", "chapa pintada": r"DoorSet_MetalGate_02_", "chapa": r"DoorSet_TinWall_01_Gate(_Small)?_rusty$", "adobe": OBRA, "tapial": OBRA, "caña": MADERA, "estera": MADERA}
ABIERTO = {"seto", "contención", "piedra caída", "forja", "forja blanca", "muro militar", "muro militar camuflado", "alambrada militar"}          # un seto o un pretil de medio metro se cruzan por un claro


def hechura(estilo): return next(HECHURA[k] for k in sorted(HECHURA, key=len, reverse=True) if estilo.startswith(k))


class Portones(unittest.TestCase):
    def tearDown(self): entornos.restaura()

    def _tabla(self, donde):
        for k in lots.STYLE:
            if k in ABIERTO: self.assertFalse(any(g or s for g, s, _ in lots.PUERTAS.get(k, ())), k); continue
            self.assertIn(k, lots.PUERTAS, (donde, k))
            for grande, chico, peso in lots.PUERTAS[k]:
                self.assertGreater(peso, 0); self.assertTrue(chico, (donde, k, "sin portillo"))
                for n in (*grande, chico):
                    self.assertTrue(has(n), n); self.assertRegex(n, "^(" + hechura(k) + ")", (donde, k)); b = pf(n)["bb"]; self.assertGreater(b[3] - b[0], 1.2, (n, "sin la hoja en la medida"))
                    self.assertTrue(lots.PORTÓN.search(n)); self.assertTrue(lots.cierra(n)); self.assertFalse(lots.ajeno(n, lots.STYLE[k][:1]), (donde, k, n))
                self.assertEqual(sorted(grande, key=lambda n: pf(n)["bb"][0] - pf(n)["bb"][3]), list(grande), "el suplente es el estrecho")

    def test_cada_cercado_con_los_suyos_en_todos_los_paisajes(self):
        n = 0
        for e, E in entornos.ENTORNOS.items():
            for v in E["variantes"]:
                for base in (False, True):
                    try: entornos.aplica(Config(seed=5, size=2048, entorno=e, variante=v["nombre"], solo_base=base))
                    except ValueError: continue          # hay paisajes que no existen sin paquetes
                    n += 1; self._tabla((e, v["nombre"], base))
                    for T in (acento.HABLA, acento.LINDE):
                        for d in T.values(): self.assertTrue(set(d) <= set(lots.STYLE) | set(lots.PUERTAS), d)
        self.assertGreater(n, 30)

    def test_se_reconoce_el_que_no_pega(self):
        for n, muro in (("DoorSet_MetalGate_03_Small_Brown", "StoneWall_03_4m"), ("BrickGate_01", "BrickWall_02_weathered_4m"), ("DoorSet_MetalGate_03_Small_Green", "NetFence_01_4m_blue"), ("DoorSet_TinWall_01_Gate_Small", "TinWall_01_6m_A_rusty"), ("DoorSet_WoodenWall_02_Gate", "WoodenWall_02_4m_A_green")): self.assertTrue(lots.ajeno(n, [muro]), (n, muro))
        self.assertFalse(lots.ajeno("StoneWall_03_4m", ["StoneWall_03_4m"])); self.assertFalse(lots.ajeno("BarGate_01", []))

    def test_la_misma_casa_siempre_la_misma_puerta(self):
        W = type("W", (), {"cfg": Config(seed=9)}); S = set()
        for k in range(60):
            p = np.array([k * 31., 700. - k * 9]); a = lots.entrada(W, "tapia", p); self.assertEqual(a, lots.entrada(W, "tapia", p)); S.add(a)
        self.assertEqual(len(S), len(lots.PUERTAS["tapia"])); self.assertEqual(lots.entrada(W, None, p), (None, None)); self.assertEqual(lots.entrada(W, "forja", p), (None, None))

    def test_el_muro_llega_al_marco(self):
        """Una cerca de treinta metros en un llano, con su portón o su puerta en medio: la hoja sale y no queda luz a los lados."""
        n = 0
        for e, base in ((e, b) for e in entornos.ENTORNOS for b in (False, True)):
            c = Config(seed=5, size=256, entorno=e, variante=entornos.ENTORNOS[e]["variantes"][0]["nombre"], solo_base=base); entornos.aplica(c)
            W = World(c); W.H = np.full((129, 129), 20., np.float32); W.river_d = np.full(W.H.shape, 99., np.float32); W.pois = []; S = Site(W)
            for k, V in lots.PUERTAS.items():
                if k not in lots.STYLE or not lots.STYLE[k]: continue
                for grande, chico, _ in V:
                    for ancho, nombre in ((4.4, grande), (1.8, chico)):
                        if not nombre: continue
                        W.items = {}; S.sol = type(S.sol)(); lots.chain(S, (100., 100.), (130., 100.), k, [(15., ancho, nombre)]); Q = W.items["Cercados"]; I = lots.tramos(Q)[2]
                        self.assertTrue(any(lots.PORTÓN.search(q[0]) for q in Q), (e, k, nombre, "sin hoja")); self.assertTrue(any(not lots.PORTÓN.search(q[0]) for q in Q), (e, k, "sin muro")); fin = I[0][1]
                        for x, y, *_ in I[1:]: self.assertLess(x - fin, .3, (e, base, k, nombre, "queda luz junto al portón")); fin = max(fin, y)
                        n += 1
        self.assertGreater(n, 150)

    def test_corrales_y_fabricas(self):
        for k, n in patio.PORTILLO.items(): b = pf(n)["bb"]; self.assertGreater(b[3] - b[0], 1.2, n); self.assertRegex(n, "NetFence_05" if k.startswith("tela") else "Wooden")
        for v in industria.HOJAS.values():
            for n, largo, _ in v: b = pf(n)["bb"]; self.assertLess(abs(b[3] - b[0] - largo), .4, n)


if __name__ == "__main__": unittest.main()
