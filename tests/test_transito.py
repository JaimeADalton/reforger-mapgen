"""Pruebas rápidas de la auditoría y del banco. No requieren el juego instalado."""
from pathlib import Path
import json
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapgen import banco, malla, navegacion, transito
from mapgen.__main__ import opciones


def tesela(x, alto=0, z0=0, z1=24, nivel=0, version=11, vecino=0, portal=True):
    # Rectángulo con portales al este y al oeste.
    d = bytearray(92)
    struct.pack_into("<4s8I", d, 0, b"VAND", version, x, 0, nivel, 0, 1, 4, 4)
    struct.pack_into("<6f", d, 64, x*24, 0, 0, x*24+24, 100, 24)
    for i, destino in enumerate([vecino, 32768 if portal else 0, 0, 32772 if portal else 0]):
        d.extend(struct.pack("<HH", i, destino))
    for u, v in [(0, z0), (1, z0), (1, z1), (0, z1)]:
        d.extend(struct.pack("<3H", u*65535, round(alto*65535/100), round(v*65535/24)))
    return d + struct.pack("<IIHBB", 0, 0, 2, 4, 6)


def escribe(carpeta, *datos):
    pos = 0
    indices = bytearray()
    for d in datos:
        indices.extend(struct.pack("<6I", len(d)+400, 0, 0, 0, pos, 0))
        pos += len(d)
    f = carpeta / "navData_0.ntile"
    body = (b"NAVDTIHE"+struct.pack(">I", len(indices))+indices+
            b"DATA"+struct.pack(">I", pos)+b"".join(datos))
    f.write_bytes(b"FORM"+struct.pack(">I", len(body))+body)
    return f


class Temporal(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ruta = Path(tmp.name)


class Superficie(Temporal):
    def test_portales_y_altura(self):
        for a, b, paso in [(tesela(0), tesela(1), True),
                           (tesela(0), tesela(1, alto=5), False),
                           (tesela(0, z1=12), tesela(1, z0=12), False),
                           (tesela(0), tesela(1, portal=False), False)]:
            f = escribe(self.ruta, a, b)
            datos = f.read_bytes()
            r = navegacion.Red(self.ruta, [[2, 0, 6, 1], [27, 0, 18, 6], [8, 4, 6, 1]])
            self.assertTrue((r.pol[:2] >= 0).all())
            self.assertEqual(paso, r.zona[0] == r.zona[1])
            self.assertEqual(-1, r.pol[2])
            self.assertEqual(datos, f.read_bytes())

    def test_datos_truncados_version_desconocida_o_repetida(self):
        for a in ((tesela(0)[:-2],), (tesela(0, version=12),), (tesela(0, nivel=1),),
                  (tesela(0), tesela(0)), (tesela(0, vecino=9),)):
            escribe(self.ruta, *a)
            with self.assertRaises(ValueError):
                navegacion.Red(self.ruta, np.empty((0, 4)))
        f = escribe(self.ruta, tesela(0))
        f.write_bytes(f.read_bytes()[:-2])
        with self.assertRaises(ValueError):
            list(navegacion.bloques(self.ruta))

    def test_corte_real_y_extremo_de_mapa(self):
        escribe(self.ruta, tesela(0), tesela(2))
        r = dict(tipo="vía", eje=np.array([[2., 0, 11], [88., 0, 11]]), ancho=2., id=1)
        muestras = transito.Muestras([r], [], [], np.zeros((45, 45)), {})
        p = transito.perfil(self.ruta, "BTRlike", muestras)
        self.assertEqual(len(p["avisos"]), 1)
        self.assertEqual(p["avisos"][0]["metros"], 24.)
        self.assertEqual(p["avisos"][0]["sin_tesela"], [(1, 0)])
        self.assertGreater(p["rutas"][0]["margen"], 0)

    def test_sendero_y_pasarela_solo_a_pie(self):
        escribe(self.ruta, tesela(0), tesela(1))
        rutas = [dict(tipo=t, id=i, eje=np.array([[15., 0, 11], [33., 0, 11]]), ancho=1.)
                 for i, t in enumerate(("senda", "pasarela"))]
        muestras = transito.Muestras(rutas, [], [], np.zeros((25, 25)), {})
        self.assertFalse(transito.perfil(self.ruta, "BTRlike", muestras)["rutas"])
        p = transito.perfil(self.ruta, "Soldiers", muestras)
        self.assertEqual(len(p["rutas"]), 2)
        self.assertTrue(p["cruces"][0]["paso"])
        self.assertFalse(p["cruces"][0]["desvio"])

    def test_puente_relativo_pilas_y_vanos(self):
        nombre = "BridgeConcrete_E_01_small"
        capa = '$grp Test : "{1}Pre/'+nombre+'.et" {\n'
        capa += ' {\n  coords 2 0 2\n  angles 0 0 0\n }\n {\n  coords 15 0 2\n  angles 0 0 0\n }\n}\n'
        capa += '$grp Test : "{2}Pre/ConcreteBridge_01_Pillar_narrow.et" {\n  coords 15 0 2\n}\n'
        puentes = list(transito.puentes(capa, np.full((20, 20), 8.), {nombre: {"rel": True}}))
        self.assertEqual(len(puentes), 1)
        np.testing.assert_allclose(puentes[0]["eje"], [[2., 8.59, 2.], [28., 8.59, 2.]])

    def test_eje_no_duplicado_y_resolucion(self):
        texto = '\n  coords 4 2 3\n    Position 0 0 0\n    Position 2 1 4\n'
        texto += '   RoadGeneratorEntity : "{0}Via/RG_Road_Dirt_01.et" {\n    coords 0 0 0\n    Position 9 2 7\n'
        rutas = list(transito.ejes(texto))
        self.assertEqual(len(rutas), 1)
        d, q = transito.muestreo(rutas[0])
        self.assertEqual(q.shape, (len(d), 9, 3))
        self.assertLessEqual(max(np.diff(d)), .250001)
        np.testing.assert_allclose(q[-1, 4], [6, 3, 7])

    def test_malla_no_verificada_no_se_certifica(self):
        ficha = dict(lado_m=256, semilla=3, variante="prueba", ejecucion="a")
        with patch.object(transito.entrega, "lee_informe", return_value=ficha), \
                patch.object(transito.entrega, "confirma", return_value=True), \
                patch.object(transito, "suelo", return_value=np.zeros((129, 129))), \
                patch.object(transito, "perfil") as lector:
            for estado in ("ausente", "anterior sin verificar", "incompleta", "obsoleta"):
                with patch.object(malla, "estado", return_value=estado):
                    d = transito.audita(self.ruta)
                    self.assertEqual(d["malla"], estado)
                    self.assertFalse(d["perfiles"])
            lector.assert_not_called()

    def test_salida_protegida_y_html(self):
        (self.ruta/"addon.gproj").touch()
        with self.assertRaises(ValueError):
            transito.carpeta_salida(self.ruta/"sub", "Informe")
        self.assertFalse((self.ruta/"sub").exists())
        html = transito.pagina({"mapa": "</script><script>1</script>"})
        self.assertNotIn("<script>1</script>", html)
        self.assertIn("\\u003c/script>", html)


class Banco(Temporal):
    def test_inventario_y_recetas(self):
        lista = banco.casos()
        self.assertEqual(len(lista), 36)
        self.assertEqual(len({(v["receta"]["entorno"], v["receta"]["variante"]) for v in lista}), 33)
        for ref in lista:
            c = ref["receta"]
            o = opciones().parse_args(banco.orden(c))
            self.assertEqual(o.nombre, c["nombre"])
            self.assertEqual(ref["mundo"]["medidas"]["auditoria"]["fallos"], 0)
            self.assertFalse(o.malla)
            self.assertGreater(ref["pico_mib"], 0)
            self.assertTrue(all(len(x) == 64 for x in ref["mundo"]["firmas"].values()))

    def test_cambio_de_distribucion_sin_perder_elementos(self):
        f = self.ruta / "Arboles.layer"
        f.write_text("  coords 1 0 1\n  coords 4 0 5\n")
        a = banco.distribucion(self.ruta, 256)["vegetacion"]
        f.write_text("  coords 129 0 1\n  coords 142 0 5\n")
        b = banco.distribucion(self.ruta, 256)["vegetacion"]
        self.assertEqual(a["total"], b["total"])
        self.assertEqual(a["p10_50_90"], b["p10_50_90"])
        self.assertNotEqual(a["firma"], b["firma"])

    def test_sonda_control_anterior_y_corregido(self):
        from copy import deepcopy
        ref = next(x for x in banco.casos() if x["receta"]["nombre"] == "Sonda")
        a = ref["nav"]
        self.assertEqual(a["BTRlike"]["controles"]["Pista forestal"], 388)
        self.assertEqual(banco.compara_nav(a, a), ([], []))
        b = deepcopy(a)
        b["BTRlike"]["controles"]["Pista forestal"] = 35
        self.assertIn("Pista forestal", banco.compara_nav(a, b)[0][0])
        b = deepcopy(a)
        b["Soldiers"]["pasos"].pop()
        b["BTRlike"]["huecos"].append([62, 960, 1580, 57])
        self.assertEqual(len(banco.compara_nav(a, b)[0]), 2)

    def test_detecta_cambio_de_contenido_y_de_medidas(self):
        a = dict(archivos=18, firmas={"capa/Detalle": "a"}, medidas={"edificios": 35})
        b = dict(archivos=18, firmas={"capa/Detalle": "b"}, medidas={"edificios": 34})
        self.assertEqual(len(banco.compara(a, b)), 2)
        self.assertFalse(banco.compara(a, a))

    def test_fallo_aislado_y_referencia_inmutable(self):
        antes = banco.REFERENCIA.read_bytes()
        o = opciones().parse_args(["banco", "--desde", str(self.ruta), "--salida", str(self.ruta),
                                    "--caso", "Sonda", "--caso", "Oasis"])
        with patch("builtins.print"):
            self.assertEqual(banco.ejecuta(o), 1)
        informe = json.loads(next(self.ruta.glob("*/resultado.json")).read_text("utf8"))
        self.assertTrue(informe["completo"])
        self.assertEqual(informe["con_fallos"], 2)
        self.assertEqual(antes, banco.REFERENCIA.read_bytes())

    def test_control_sonda_mide_los_extremos_excluyentes(self):
        r = {"id": 62, "muestras": 3000, "eje": 2647, "cubiertas": 2650, "principal": 2649,
             "sin_eje": [[2460, 2480], [2485, 2837], [2867, 2900]]}
        perfil = dict(rutas=[r], m2=10, principal_m2=9, destinos=[], cruces=[], edificios=[], avisos=[])
        d = dict(malla="verificada", motor=dict(version="1", avisos=[]),
                 perfiles={p: perfil for p in transito.PERFILES})
        controles = [dict(via=62, nombre="pista", inicio=2479, fin=2867)]
        self.assertEqual(banco.navegacion(d, controles)["BTRlike"]["controles"]["pista"], 35)
        r["sin_eje"] = [[0, 2479], [2867, 3000]]
        self.assertEqual(banco.navegacion(d, controles)["BTRlike"]["controles"]["pista"], 388)

    def test_automatismo_aisla_un_fallo_del_lector(self):
        from mapgen.__main__ import mallas
        mensajes = []
        with patch.object(malla, "genera", return_value=True), \
                patch("subprocess.run", side_effect=OSError("prueba controlada")):
            self.assertEqual(mallas([self.ruta], mensajes.append), 0)
        self.assertIn("pendiente", mensajes[-1])
        with patch.object(malla, "genera", return_value=False), \
                patch.object(malla, "automatico") as auto:
            self.assertEqual(mallas([self.ruta], mensajes.append), 0)
            auto.assert_not_called()

    def test_ventana_y_desvio_del_puente(self):
        from scipy.sparse import csr_matrix
        red = navegacion.Red.__new__(navegacion.Red)
        red.etiqueta = np.zeros(4, int)
        red.centros = np.array([[-6., 0, 0], [6., 0, 0], [-4., 0, 8], [4., 0, 8]])
        red.grafo = csr_matrix([[0,1,1,0],[1,0,0,1],[1,0,0,1],[0,1,1,0]], dtype=bool)
        args = (0, 1, np.zeros(3), np.array([1., 0, 0]), 12., 3.)
        self.assertEqual(red.paso(*args), (True, True))
        red.grafo = csr_matrix([[0,0,1,0],[0,0,0,1],[1,0,0,1],[0,1,1,0]], dtype=bool)
        self.assertEqual(red.paso(*args), (False, None))

    def test_falta_ia_no_equivale_a_exito(self):
        with self.assertRaises(ValueError):
            banco.navegacion({"malla": "ausente", "perfiles": {}}, [])
        o = opciones().parse_args(["banco", "--caso", "Espigas", "--con-malla"])
        with self.assertRaises(ValueError):
            banco.ejecuta(o)


class InspeccionDeCampo(unittest.TestCase):
    @staticmethod
    def mundo():
        from mapgen import cruces
        return SimpleNamespace(n=65, H=np.full((65, 65), 5., np.float32),
                               bridges=[(cruces.CORTO[0], 58., 64., 0., 4.41)])

    def test_contexto_lateral_sin_extrapolar_ni_medir_el_rio(self):
        h = np.indices((51, 51))[1].astype(float)
        eje = np.array([[30., 0., 25.], [30., 0., 35.]])
        self.assertEqual(transito._contexto({"tipo": "vía"}, eje, h),
                         {"borde_m": 25., "desnivel_12m": 6., "margenes_m": [-3., 3.]})
        vuelta = transito._contexto({"tipo": "vía"}, eje[::-1], h)
        self.assertEqual(vuelta["margenes_m"], [3., -3.])
        vaguada = transito._contexto({"tipo": "vía"}, eje, np.abs(h-15.))
        self.assertEqual(vaguada["desnivel_12m"], 0.)
        self.assertEqual(vaguada["margenes_m"], [3., 3.])
        self.assertEqual(transito._contexto({"tipo": "puente", "ancho": 2.3}, eje, h),
                         {"borde_m": 25., "tablero_m": 4.6})
        eje[:, 0] = .3
        self.assertEqual(transito._contexto({"tipo": "vía"}, eje, h), {"borde_m": .3})

    def test_tableros_por_eleccion(self):
        from mapgen.__main__ import fijar
        from mapgen.core import Config
        from mapgen.parametros import normaliza, Mal
        self.assertFalse(Config().limpiar_tableros)
        self.assertTrue(fijar(["limpiar_tableros=si"])["limpiar_tableros"])
        self.assertEqual(normaliza([("limpiar_tableros", "true")]), {"limpiar_tableros": True})
        for v in (False, "no", "auto"):
            self.assertEqual(normaliza([("limpiar_tableros", True), ("limpiar_tableros", v)]), {})
        with self.assertRaises(Mal):
            normaliza([("limpiar_tableros", "a veces")])

    def test_nodo_compartido_exige_el_mismo_material(self):
        from mapgen import tableros
        w = self.mundo()
        a = np.zeros((2, w.n, w.n))
        a[0] = 1.
        grupos = np.full((2, 2), 3, np.uint64)
        grupos[0, 0] = 1
        nombres = ["Grass_01", "Asphalt_01"]
        self.assertGreater(tableros.firme(w, a, grupos, nombres), 0)
        self.assertEqual(a[1, 32, 32], 0.)
        self.assertEqual(a[1, 32, 34], 1.)
        self.assertEqual(a[1, 36, 34], 0.)
        np.testing.assert_array_equal(a.sum(0), np.ones_like(w.H))
        self.assertEqual(tableros.firme(w, a, grupos, nombres), 0)
        grupos[0, 0] = 3
        tableros.firme(w, a, grupos, nombres)
        self.assertEqual(a[1, 32, 32], 1.)

    def test_vegetacion_celda_rotada_ribera_y_borde(self):
        from mapgen import tableros, cruces
        w = self.mundo()
        mascaras = tableros.hierba(w)
        self.assertEqual(set(mascaras), {(0, 0), (1, 0), (0, 1), (1, 1)})
        self.assertTrue(mascaras[0, 0][24, 24])
        self.assertFalse(mascaras[0, 0][20, 24])
        w.bridges = [(cruces.LARGO[0], 1., 12., 90., 5.)]
        self.assertEqual(set(tableros.hierba(w)), {(0, 0)})
        w.H.fill(0.)
        self.assertFalse(tableros.hierba(w))
        w.H.fill(5.)
        w.bridges = [("PierWooden_01_10m", 48., 65., 90., 4.)]
        self.assertFalse(tableros.hierba(w))

    def test_retirada_tras_desaparecer_el_primer_muro(self):
        from mapgen import repara
        capa = "Contención"
        antes = [("muro", x, 20., 0., 1., 2., 0., 0., "m") for x in (11, 22, 33)]
        despues = [(*q[:5], 2.4, *q[6:]) for q in antes[1:]]
        w = SimpleNamespace(items={capa: despues})
        causas = {(capa, 0): "ausente", (capa, 2): "choque", ("casa", 4): "esquina"}
        fuera, por = repara._reubica(w, {capa: antes}, set(causas), causas)
        self.assertEqual(fuera, {(capa, 1), ("casa", 4)})
        self.assertEqual(repara._ficha(w, (capa, 1), por[capa, 1]), ["choque", capa, "muro", 33., 20.])
        self.assertEqual(por["casa", 4], "esquina")
        self.assertEqual(w.items[capa][0][1], 22)

    def test_retirada_ambigua_se_reaudita(self):
        from mapgen import repara
        q = ("muro", 10., 20., 0., 1., 2., 0., 0., "m")
        w = SimpleNamespace(items={"Cercados": [q]})
        self.assertEqual(repara._reubica(w, {"Cercados": [q, q]}, {("Cercados", 1)}, {}), (set(), {}))

    def test_huerto_visible_desde_el_borde(self):
        cultivos = "".join(f' /CabbageCrop_01.et" {{\n  coords {x} 3 {z}\n }}\n'
                           for x in range(39, 43) for z in range(39, 43))
        capas = {"Cultivos": cultivos}
        h = np.full((51, 51), 3.)
        def busca():
            par = transito._encuadre(None, lambda k: capas.get(k, ""), "Cultivos", h)
            return None if par is None else np.array(par)
        a = busca()
        np.testing.assert_array_equal(a, busca())
        self.assertAlmostEqual(np.linalg.norm(a[1]-a[0]), 7.)
        capas["Edificios"] = ' /Shed_01.et" {\n  coords 40 3 40\n }'
        self.assertIsNone(busca())
        capas.clear()
        capas["Cultivos"] = cultivos.replace("CabbageCrop", "FlowerpotFlowers")
        self.assertIsNone(busca())

    def test_bosque_con_obstaculo_en_la_visual(self):
        q = np.array([[10., 3., 40.]])
        capas = {"Arboles": "".join(f' /arbol.et" {{\n  coords {x} 3 40\n }}\n' for x in (24, 25, 26))}
        h = np.full((51, 51), 3.)
        def busca():
            return transito._encuadre(q, lambda k: capas.get(k, ""), "Arboles", h)
        self.assertIsNotNone(busca())
        capas["Senales"] = ' /Senal.et" {\n  coords 16 3 40\n }'
        self.assertIsNone(busca())
        del capas["Senales"]
        h[:, 8] = 18.
        self.assertIsNone(busca())


if __name__ == "__main__":
    unittest.main()
