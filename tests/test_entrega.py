"""Regresiones de entrega, navegación y recetas. No usa mapas del usuario ni abre el juego."""

import copy
import json
import os
import runpy
import sys
import struct
import subprocess
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from mapgen import __main__ as cli
from mapgen import audit, entrega, entornos, interfaz, malla, plano, tapiz
from mapgen.core import Config

UTIL = runpy.run_path(str(RAIZ / "tests" / "test_malla.py"))
BASE = dict(
    entorno="templado", variante="media montaña", tamano=2048, semilla=17, malla=False
)


def escribe(mapa, nombre, valor=b"antes"):
    p = mapa / nombre
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(valor)
    return p


def simula_motor(M, *_):
    capa = malla._capa(M)
    texto, metas = malla.enlaza(capa.read_text("utf8"), M)
    capa.write_text(texto, encoding="utf8")
    cabecera = bytearray(40)
    cabecera[:4] = b"EV\x02\x00"
    struct.pack_into("<I", cabecera, 28, 101)
    datos = b"".join(struct.pack("<4I", i, 0, *divmod(i, 100)) for i in range(101))
    indice = cabecera + b"FORM" + struct.pack(">I", 12+len(datos)) + b"NAVMTFHE" + struct.pack(">I",len(datos)) + datos
    for p in malla.rutas(M).values():
        escribe(M, p, indice)
        escribe(M, p + ".meta", metas[p + ".meta"].encode())
        for i in range(2):
            escribe(M, malla.NAV / ".NavData" / Path(p).stem / f"navData_{i}.ntile",
                    b"FORM" + struct.pack(">I",16) + b"NAVDTIHE" + struct.pack(">I",4) + b"tile")
    return dict(avisos=[])


class NavegacionEnLaderas(unittest.TestCase):
    def setUp(self):
        z, x = np.mgrid[:97, :97] * 2.
        self.x, self.z = x, z
        p = np.column_stack((np.arange(20., 173., 4.), np.full(39, 96.)))
        self.via = SimpleNamespace(kind="pista forestal", p=p, h=np.full(len(p), 90.),
                                   bridge=np.zeros(len(p), bool))
        d = abs(z - 96.)
        h = 90 + np.sign(z - 96.) * np.maximum(d - 3., 0.) * 1.1
        self.w = SimpleNamespace(cfg=Config(seed=17, size=192), n=len(h), H=h, road_d=d,
                                 fields=np.zeros_like(h, dtype=int), cortes=[], roads=[self.via],
                                 items={}, log={})
        for campo in ("mil_d", "rail_d", "agua_d", "keep_d", "tree_d"):
            setattr(self.w, campo, np.full_like(h, 100.))

    def test_solo_teselas_completas_y_sin_rellano(self):
        from mapgen.detail import _laderas_desnudas
        self.assertFalse(list(_laderas_desnudas(self.x * .2)))
        h = self.x * .6
        centros = set(_laderas_desnudas(h))
        self.assertEqual(len(centros), 8 * 8)
        self.assertIn((36, 36), centros)
        # Rellano en el margen compartido por dos teselas.
        h[18:21, 24:26] = 28.
        restantes = set(_laderas_desnudas(h))
        self.assertNotIn((36, 36), restantes)
        self.assertNotIn((60, 36), restantes)
        self.assertIn((84, 36), restantes)
        self.assertEqual(len(list(_laderas_desnudas(self.x[:41, :41] * .6))), 9)

    def test_comprueba_las_cotas_que_lee_workbench(self):
        from mapgen.detail import _laderas_desnudas
        from mapgen.export import codifica_alturas, H0, HS
        h = (100 + self.x * .6).astype(np.float32)
        h[:, 0], h[:, 1] = 100.014, 100.892
        referencia = h.copy()
        guardado = codifica_alturas(h) * HS + H0
        self.assertLess(h[0, 1] - h[0, 0], 2 * np.tan(np.deg2rad(24)))
        self.assertGreater(guardado[0, 1] - guardado[0, 0], 2 * np.tan(np.deg2rad(24)))
        self.assertIn((12, 12), set(_laderas_desnudas(h)))
        np.testing.assert_array_equal(h, referencia)

    def test_pedreras_respetan_arboles_cultivos_y_agua(self):
        from mapgen.detail import pedreras
        w = self.w
        w.H = (self.x * .65 + 40).copy()
        antes = w.H.copy()
        w.road_d.fill(100.)
        w.fields[:, :24] = 1
        w.agua_d[:, 24:48] = 0.
        w.items["Árboles"] = [("tronco", x, z) for x in range(96, 144, 4) for z in range(0, 192, 4)]
        w.site = SimpleNamespace(edge=np.ones_like(w.H), sol=SimpleNamespace(
            hits=lambda f: [], add=lambda f, clase: None))
        def anota(capa, nombre, x, z, *args, **kwargs):
            w.items.setdefault(capa, []).append((nombre, x, z, *args))
        w.add = anota
        pedreras(w)
        originales = w.items["Rocas"].copy()
        self.assertTrue(originales)
        self.assertTrue(all(q[1] >= 144 for q in originales))
        pedreras(w)
        self.assertEqual(w.items["Rocas"], originales)
        np.testing.assert_array_equal(w.H, antes)

    def test_arcen_no_mueve_la_calzada(self):
        from mapgen.network import arcenes_de_monte
        w = self.w
        h, p = w.H.copy(), self.via.p.copy()
        arcenes_de_monte(w)
        cambio = np.abs(w.H - h)
        self.assertGreater(cambio.max(), 0)
        self.assertLessEqual(cambio.max(), 2.4 + 1e-5)
        self.assertFalse(cambio[(w.road_d <= 2.5) | (w.road_d >= 16.)].any())
        np.testing.assert_array_equal(p, self.via.p)
        self.assertFalse(w.cortes)

    def test_pista_con_desnivel_moderado_conserva_los_margenes(self):
        # Delta atravesaba una ladera larga pero su malla ya cubría la pista.
        from mapgen.network import arcenes_de_monte
        w = self.w
        w.H = 90 + np.sign(self.z - 96.) * np.maximum(w.road_d - 3., 0.) * .88
        h = w.H.copy()
        arcenes_de_monte(w)
        np.testing.assert_array_equal(w.H, h)

    def test_tramo_corto_y_bordes_de_cultivo(self):
        from mapgen.network import arcenes_de_monte
        w = self.w
        h = w.H.copy()
        w.H[:, (self.x[0] < 86) | (self.x[0] > 106)] = 90.
        corto = w.H.copy()
        arcenes_de_monte(w)
        np.testing.assert_array_equal(w.H, corto)
        w.H = h.copy()
        w.fields[self.x < 96] = 1
        arcenes_de_monte(w)
        np.testing.assert_array_equal(w.H[w.fields != 0], h[w.fields != 0])
        self.assertTrue((w.H[w.fields == 0] != h[w.fields == 0]).any())

    def test_no_explana_en_zonas_protegidas_o_sin_necesidad(self):
        from mapgen.network import arcenes_de_monte
        w = self.w
        h = w.H.copy()
        for campo in ("mil_d", "rail_d", "agua_d", "keep_d"):
            with self.subTest(campo=campo), patch.object(w, campo, np.zeros_like(h)):
                arcenes_de_monte(w)
                np.testing.assert_array_equal(w.H, h)
        for campo, valor in (("kind", "sendero"), ("interior", True),
                             ("bridge", np.ones(len(self.via.p), bool))):
            with self.subTest(campo=campo), patch.object(self.via, campo, valor, create=True):
                arcenes_de_monte(w)
                np.testing.assert_array_equal(w.H, h)
        w.roads.append(SimpleNamespace(kind="asfalto", p=self.via.p + [0., 12.]))
        arcenes_de_monte(w)
        np.testing.assert_array_equal(w.H, h)
        w.roads.pop()
        w.H = np.maximum(90., h)
        arcenes_de_monte(w)
        np.testing.assert_array_equal(w.H, np.maximum(90., h))


class Casos(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.addCleanup(entornos.restaura)

    def test_publicacion_interrumpida_o_repetida(self):
        mundo = self.root / "Sonda"
        escribe(mundo, "Puentes.layer")
        previo = UTIL["huella"](mundo)
        with (
            self.assertRaises(OSError),
            entrega.proyecto(self.root, "Sonda") as (tmp, _),
        ):
            escribe(tmp, "archivo")
            raise OSError("no queda espacio")
        self.assertEqual(list(self.root.iterdir()), [mundo])
        with entrega.proyecto(self.root, "Sonda") as (tmp, nuevo):
            escribe(tmp, "Arena.layer")
            self.assertFalse(nuevo.exists())
        self.assertEqual(nuevo.name, "Sonda_2")
        self.assertEqual([x.name for x in nuevo.iterdir()], ["Arena.layer"])
        self.assertEqual(UTIL["huella"](mundo), previo)

    def test_reservas_concurrentes(self):
        def genera(n):
            with entrega.proyecto(self.root, n) as (tmp, destino):
                escribe(tmp, "uno")
            return destino.name.casefold()

        with ThreadPoolExecutor(4) as pool:
            destinos = list(pool.map(genera, ["Ávila", "avila", "AVILA", "Ávila"]))
        self.assertEqual(len(set(destinos)), 4)
        self.assertEqual(list(cli.semillas("2,2,1-2")), [2, 1])
        self.assertEqual(entrega.nombre("a" * 59 + " b"), "a" * 59)
        for nombre in ["...", "aux", "con", "com1", "LPT9", "___"]:
            with self.assertRaises(ValueError):
                entrega.nombre(nombre)

    def test_malla_previa_no_se_pierde(self):
        if os.name != "nt":
            self.skipTest("Conector de Workbench para Windows")
        M = UTIL["mapa"](self.root)
        p = malla.rutas(M)["Soldiers"]
        escribe(M, p)
        escribe(M, p + ".meta")
        escribe(M, malla.NAV / ".NavData" / Path(p).stem / "1.ntile")
        escribe(M, "resourceDatabase.rdb")
        anterior = UTIL["huella"](M)
        with (
            patch.object(
                malla, "workbench", return_value=(Path(sys.executable), self.root)
            ),
            patch.object(malla, "abiertos", return_value=False),
            patch.object(malla, "paquetes", return_value={}),
            patch.object(
                malla.subprocess, "Popen", side_effect=OSError("fallo simulado")
            ) as abrir,
            self.assertRaises(malla.SinMalla),
        ):
            malla.genera(M, lambda _: None)
        self.assertTrue(abrir.called)
        self.assertEqual(UTIL["huella"](M), anterior)

    def test_malla_previa_cancelada_o_sin_espacio(self):
        M = UTIL["mapa"](self.root)
        escribe(M, malla.NAV / "parcial.nmn")
        escribe(M, "resourceDatabase.rdb")
        anterior = UTIL["huella"](M)
        for error in (
            malla.SinMalla("Cancelada"),
            malla.SinMalla("Tiempo agotado"),
            OSError("Disco lleno"),
        ):

            def falla(copia, *args):
                self.assertNotEqual(copia, M)
                escribe(copia, malla.NAV / "nueva.nmn")
                malla._capa(copia).write_bytes(b"modificada")
                raise error

            with (
                self.subTest(error=str(error)),
                patch.object(malla, "falta", return_value=""),
                patch.object(malla, "abiertos", return_value=False),
                patch.object(malla, "_calcula", side_effect=falla),
                self.assertRaises(malla.SinMalla),
            ):
                malla.genera(M, lambda _: None)
            self.assertEqual(UTIL["huella"](M), anterior)

        copia = UTIL["mapa"](self.root / "otra")
        escribe(copia, malla.NAV / "nueva.nmn")
        capa = malla._capa(M)
        with (
            patch.object(Path, "replace", side_effect=OSError("Disco lleno")),
            self.assertRaises(OSError),
        ):
            malla._instala(M, copia, capa, capa.read_bytes(), lambda _: None)
        self.assertEqual(UTIL["huella"](M), anterior)

    def test_diagnosticos_por_pasada(self):
        datos = malla.diagnostico(
            """
Creating game instance version 1.9.0.42
Navmesh Init 'LowRes'
PATHFINDING(E): Unable to open navmesh file "A_Soldiers.nmn"!
PATHFINDING(E): Failed to load Navmesh from file! Will initialize empty navmesh world
Generation finished! Total time: 0 hours 02 minutes and 22 seconds.
Navmesh Init 'LowRes'
PATHFINDING(E): Navmesh build: Could not prepare erode.
Generation finished!
Generation finished!""",
            145,
        )
        self.assertEqual(datos["indices_al_iniciar"], {"Soldiers": 1})
        self.assertEqual(datos["segundos_por_capa"], {"Soldiers": 142})
        self.assertEqual([a["capa"] for a in datos["avisos"]], ["BTRlike"])

    def test_manifiesto_y_recibo(self):
        M = UTIL["mapa"](self.root)
        escribe(M, "Worlds/Prueba_1/Prueba_1.ent", b"")
        for ruta in (
            "Worlds/Prueba_1/Prueba_1.ent.meta",
            "Worlds/Prueba_1/Terreno/Terreno.terr",
            "Worlds/Prueba_1/Prueba_1_Layers/default.layer",
            "Missions/GM_Prueba_1.conf",
            "plano.jpg",
        ):
            escribe(M, ruta)
        informe = dict(
            ejecucion="correcta",
            nombre=M.name,
            publicacion=dict(version=1, archivos=entrega.manifiesto(M)),
        )
        self.assertTrue(entrega.confirma(M, informe, "correcta"))
        self.assertFalse(entrega.confirma(M, informe, "ajena"))
        escribe(M, "Missions/GM_Prueba_1.conf", b"otra")
        self.assertFalse(entrega.confirma(M, informe, "correcta"))

    def test_teselas_capa_geometria_e_indices(self):
        M = UTIL["mapa"](self.root)
        capa = malla._capa(M)
        antes = capa.read_bytes()
        simula_motor(M)
        texto = capa.read_text("utf8")
        tile = next((M / malla.NAV).rglob("*.ntile"))
        contenido = tile.read_bytes()
        self.assertEqual(malla.estado(M), "anterior sin verificar")
        archivos, cantidades = malla._contenido(M)
        entrega.guarda_json(
            M / malla.NAV / malla.FICHA,
            dict(
                version=1,
                archivos=archivos,
                teselas=cantidades,
                capa=texto,
                geometria=entrega.inventario(M),
            ),
        )
        self.assertFalse(malla.tiene(M))  # v1 omitía el padre y mundos GameMaster
        ficha = M / malla.NAV / malla.FICHA
        entrega.guarda_json(ficha, {**json.loads(ficha.read_text("utf8")), "version": 2})
        self.assertTrue(malla.tiene(M))
        tile.unlink()
        self.assertEqual(malla.estado(M), "incompleta")
        tile.write_bytes(b"otras")
        self.assertFalse(malla.tiene(M))
        tile.write_bytes(contenido)
        capa.write_bytes(antes)
        self.assertEqual(malla.estado(M), "sin enlazar")
        capa.write_text(texto, encoding="utf8")
        escribe(M, "Worlds/Prueba_1/nueva.layer")
        self.assertEqual(malla.estado(M), "obsoleta")

    def test_orden_y_factores(self):
        p = interfaz.pide(
            {**BASE, "fijar": {"forest": "x1.2", "silueta": "dos valles"}}
        )
        o = cli.opciones().parse_args(["nuevo", *interfaz.orden(p), "--sin-malla"])
        r, cmd = cli.receta(o, "Sonda", cli.fijar(o.fijar), 4, o.variante)
        self.assertIn("'silueta=dos valles'", cmd)
        otra = cli.opciones().parse_args(r["argv"])
        self.assertEqual(otra.traza, 4)
        self.assertFalse(otra.malla)
        self.assertEqual(otra.nombre, "Sonda")
        self.assertEqual(cli.fijar(otra.fijar), p["fijar"])
        self.assertIn("--traza", interfaz.orden(interfaz.pide({**BASE, "traza": 4})))

    def test_quinto_intento(self):
        elegidos = []

        def intento(cfg, log, k, exige):
            e = entornos.aplica(cfg)
            elegidos.append((cfg.seed, e["variante"], k, cfg.relief))
            cfg.traza = k
            return SimpleNamespace(
                cfg=cfg,
                ent=e,
                buildings=[],
                bridges=[],
                roads=[],
                log={"estación": {"nombre": "otoño"}},
            )

        def revisa(w, log):
            return dict(
                piezas=0,
                parejas=0,
                fallos=int(w.cfg.traza < 4),
                detalle={},
                ejemplos={},
            )

        o = cli.opciones().parse_args(
            ["nuevo", "--semilla", "17", "--intentos", "5", "--sin-malla"]
        )
        with ExitStack() as pila:
            for mod, fn in [
                ("mapgen.generate", intento),
                ("mapgen.repara.repara", revisa),
                ("mapgen.vivo.vuelve", None),
                ("mapgen.vivo.fase", None),
                ("mapgen.vivo.acaba", None),
                ("mapgen.export.escribe", None),
                ("mapgen.plano.guarda", None),
                ("mapgen.militar.inventario", None),
                ("mapgen.orografia.recuento", None),
                ("mapgen.audit.richness", None),
            ]:
                pila.enter_context(patch(mod, side_effect=fn))
            info = cli._genera(o, self.root, {}, lambda _: None)
        self.assertEqual([x[2] for x in elegidos], list(range(5)))
        self.assertEqual(len({(seed, v, relief) for seed, v, _, relief in elegidos}), 1)
        self.assertEqual(info["receta"]["traza"], 4)
        self.assertEqual([q["traza"] for q in info["intentos"] if q["elegido"]], [4])

    def test_archivo_parcial(self):
        d = self.root / "mis_mapas"
        bueno = {
            "entorno": "Europa templada",
            "variante": "media montaña",
            "lado_m": 2048,
            "semilla": 17,
        }
        escribe(d, "Uno/informe.json", json.dumps(bueno).encode())
        escribe(d, "Dos/informe.json", b"{")
        escribe(d, "Tres/informe.json", b"[]")
        with patch.object(interfaz, "RAIZ", self.root):
            a = interfaz.Archivo()
            self.assertEqual(len(a.ficha()), 1)
            self.assertEqual(len(a.avisos), 2)
            plano.registro(d)
            self.assertIn("Uno", (d / "registro.csv").read_text("utf-8-sig"))
            entrega.guarda_json(d / "Dos" / "informe.json", bueno)
            self.assertEqual(len(a.ficha()), 2)

    def test_pedido(self):
        r = interfaz.resumen(
            dict(
                fijado=dict(
                    puertos="ambos", industria="3", puerto_naval="base", rios="0"
                ),
                instalaciones=[
                    {"tipo": "puerto deportivo"},
                    {"tipo": "industria"},
                    {"tipo": "puerto", "planta": "apostadero"},
                ],
                orografia={"rios": 1},
            )
        )
        self.assertEqual([p["hecho"] for p in r["pedido"]], [False] * 4)
        self.assertEqual(r["pedido"][0]["estado"], "parcial")

    def test_validacion(self):
        for dato in (
            "crags=-1",
            "forest=nan",
            "lagos=20",
            "remate_recto=errata",
            "rios=-2",
            "biggest=32.5",
        ):
            with self.assertRaises(SystemExit):
                cli.fijar([dato])
        with patch("subprocess.Popen") as popen, self.assertRaises(SystemExit):
            cli.lote(cli.opciones().parse_args(["lote", "--tamano", "2300"]))
        popen.assert_not_called()
        with patch("subprocess.Popen") as popen, self.assertRaises(SystemExit):
            cli.lote(
                cli.opciones().parse_args(
                    [
                        "lote",
                        "--entornos",
                        "tropical",
                        "--variantes",
                        "delta",
                        "--fijar",
                        "silueta=valle",
                    ]
                )
            )
        popen.assert_not_called()

    def test_cola_visible_y_fallo_de_temporal(self):
        with (
            patch.object(interfaz, "RAIZ", self.root),
            patch.object(interfaz.Cola, "gira", return_value=None),
            patch.object(
                interfaz.shutil, "disk_usage", return_value=SimpleNamespace(free=10**12)
            ),
        ):
            q = interfaz.Cola(interfaz.Archivo())
            p = interfaz.pide(BASE)
            primero = q.pon(p)
            for _ in range(60):
                q.quita(q.pon(p))
            self.assertTrue(q.activa())
            self.assertIn(primero, [j["id"] for j in q.ve()])
            q.cierra()
        with (
            patch.object(interfaz, "RAIZ", self.root),
            patch.object(interfaz.Cola, "traba", return_value=False),
            patch.object(
                interfaz.tempfile, "mkstemp", side_effect=OSError("disco lleno")
            ),
        ):
            q = interfaz.Cola(interfaz.Archivo())
            try:
                q.pon(p)
                q.pon(p)
                for _ in range(100):
                    if not q.activa():
                        break
                    time.sleep(0.02)
                self.assertEqual([j["estado"] for j in q.ve()], ["fallo", "fallo"])
            finally:
                q.cierra()

    def test_cache_espacial_equivalente(self):
        rng = np.random.default_rng(42)
        R = rng.random((300, 6)) * 25
        K = rng.choice([audit.EDIFICIO, audit.OBJETO, audit.SUELO], size=len(R))
        T = np.full(len(R), "", object)
        rad = rng.random(len(R)) * 7
        cache = {}
        for i in (0, 1, 7, 22):
            R[i, :2] += 1
            rad[i] += 0.2
            esperado = audit._candidatos(R, K, T, rad, True, {})[2]
            visto = audit._candidatos(R, K, T, rad, True, cache)[2]
            np.testing.assert_array_equal(esperado, visto)

    def test_limite_local(self):
        S = np.zeros((11, 11), np.int64)
        S[5, 5] = 3
        S[0, 0] = 1
        with patch(
            "mapgen.suelos.modelos",
            side_effect=lambda n: frozenset(range(31)) if n == "A" else frozenset([32]),
        ):
            quitar, antes, despues = tapiz.limita_matas(S, ["A", "B"])
        self.assertEqual(antes.max(), 32)
        self.assertLessEqual(despues.max(), 31)
        self.assertEqual(quitar[0, 0], 0)

    def test_publicacion_y_concurrencia(self):
        M = UTIL["mapa"](self.root)
        manual = escribe(M, malla.NAV / "manual.nmn")
        with patch.object(malla, "falta", return_value=""), patch.object(malla, "abiertos", return_value=False):
            def parcial(copia, *args):
                simula_motor(copia)
                next((copia / malla.NAV).rglob("*.ntile")).unlink()
                return dict(avisos=[])

            def edicion(copia, *args):
                simula_motor(copia)
                manual.write_bytes(b"cambio")
                return dict(avisos=[])

            for efecto in (parcial, edicion):
                with patch.object(malla, "_calcula", side_effect=efecto), self.assertRaises(malla.SinMalla):
                    malla.genera(M, lambda _: None)
                self.assertFalse(malla.tiene(M))
            with patch.object(malla, "_calcula", side_effect=simula_motor):
                malla.genera(M, lambda _: None)
            self.assertTrue(malla.tiene(M))
            self.assertEqual(manual.read_bytes(), b"cambio")
            (M / "Worlds/GameMaster/GM_Prueba_1.ent").write_bytes(b"otro padre")
            self.assertEqual(malla.estado(M), "obsoleta")

    def test_nombre_game_master(self):
        M = self.root / "GameMaster"
        terreno = escribe(M, "Worlds/GameMaster/Terreno/Terreno.terr")
        escribe(M, "Worlds/GameMaster/GM_GameMaster.ent")
        escribe(M, "Worlds/GameMaster/GM_GameMaster_Layers/default.layer")
        self.assertEqual(len(entrega.inventario(M)), 2)
        firma = entrega.inventario(M)
        terreno.write_bytes(b"otro terreno")
        self.assertNotEqual(entrega.inventario(M), firma)

    def test_interrupciones(self):
        M = UTIL["mapa"](self.root)
        escribe(M, malla.NAV / "previa.nmn")
        previa = UTIL["huella"](M)
        programa = """
from mapgen import malla, entrega
from pathlib import Path
import os,sys,shutil
M=Path(sys.argv[1])
copia=M.parent / sys.argv[2] / M.name
shutil.copytree(M, copia)
(copia / malla.NAV / 'nuevo').write_bytes(b'prueba')
malla._capa(copia).write_bytes(b'capa nueva')
ren, rep = Path.rename, Path.replace
def mueve(p,d):
    r=ren(p,d)
    if (sys.argv[2]=='1' and p==M/malla.NAV) or (sys.argv[2]=='2' and d==M/malla.NAV): os._exit(79)
    return r
def cambia(p,d):
    r=rep(p,d)
    if d==malla._capa(M): os._exit(79)
    return r
Path.rename,Path.replace=mueve,cambia
with entrega.bloqueo(M.parent / '.mapgen-registro.lock'), malla._reserva(M):
    capa=malla._capa(M)
    malla._instala(M,copia,capa,capa.read_bytes(),print)
"""
        for paso in "123":
            r = subprocess.run([sys.executable, "-c", programa, str(M), paso], cwd=RAIZ)
            self.assertEqual(r.returncode, 79)
            self.assertEqual(malla.estado(M), "instalación pendiente")
            with entrega.bloqueo(M.parent / ".mapgen-registro.lock"):
                with self.assertRaises(BlockingIOError), entrega.bloqueo(M.parent / ".mapgen-registro.lock"):
                    pass
            self.assertTrue(malla.recupera(M, lambda _: None))
            self.assertEqual(UTIL["huella"](M), previa)
            self.assertFalse(malla.recupera(M))

    def test_opciones_compartidas(self):
        for k in ("solo_base", "malla"):
            for v in ("false", "0", "no", 0, 1, None, []):
                with self.assertRaises(interfaz.Mal):
                    interfaz.pide({**BASE, k:v})
        self.assertEqual(cli.fijar(["sea_side=e", "sea_side=auto", "forest=auto"]), {})
        self.assertEqual(interfaz.pide(dict(BASE, fijar={"sea_side":"auto"}))["fijar"], {})
        with self.assertRaises(SystemExit):
            cli.fijar(["militar=0", "atalayas=3"])
        for k in interfaz.CUENTA:
            with self.assertRaises(interfaz.Mal):
                interfaz.pide(dict(BASE, fijar={"militar":0, k:"1"}))
        for van, opcion in ((0,"no"),(5,"si"),(0,"si"),(1,"no")):
            r = interfaz.evaluacion({"orografia":{"lagos":van}}, "lagos", opcion)
            self.assertEqual(r["van"],van)
            self.assertEqual(r["hecho"],bool(van)==(opcion=="si"))

    def test_intervalos_sin_materializar(self):
        from itertools import islice
        self.assertEqual(list(islice(cli.semillas("5-8,3-6,1-2147483647"),10)),[5,6,7,8,3,4,1,2,9,10])
        self.assertEqual(sum(map(len,cli.intervalos("4-5,0-2147483647"))),2**31)
        with self.assertRaises(SystemExit): cli.semillas("3-8,8-3")

    def test_configuracion_reutilizada(self):
        cfg = Config(seed=12, entorno="montana", variante="gran valle", size=2048)
        entornos.aplica(cfg)
        estado = copy.deepcopy(vars(cfg))
        entornos.aplica(Config(seed=13))
        entornos.aplica(cfg)
        self.assertEqual(vars(cfg), estado)
        cfg.seed = 7
        entornos.aplica(cfg)
        nueva = Config(seed=7, entorno="montana", variante="gran valle", size=2048)
        entornos.aplica(nueva)
        self.assertEqual(vars(cfg), vars(nueva))


if __name__ == "__main__":
    unittest.main()
