"""Bilingual surface and backwards compatibility. Run with python tests/test_i18n.py."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mapgen import banco, cli, entrega, i18n, interfaz, plano, transito
from mapgen.__main__ import fijar, opciones, nombre, receta
from mapgen.entornos import ENTORNOS
from mapgen.parametros import AJUSTES, EXACTO, FINOS, Mal
from mapgen.caracter import CARACTER


class Languages(unittest.TestCase):
    def parse(self, *args):
        return opciones().parse_args(args)

    def test_regions_and_landscapes(self):
        self.assertEqual(set(i18n.REGIONS), set(ENTORNOS))
        for key, region in ENTORNOS.items():
            self.assertIn(region["nombre"], i18n.catalogue())
            for landscape in region["variantes"]:
                name = landscape["nombre"]
                self.assertIn(name, i18n.catalogue())
                en = self.parse("new", "--region", i18n.REGIONS[key], "--landscape", i18n.tr(name, "en"))
                es = self.parse("nuevo", "--entorno", key, "--variante", name)
                self.assertEqual((en.entorno, en.variante), (es.entorno, es.variante))
                self.assertEqual(entrega.nombre(nombre(en)), nombre(en))

    def test_all_recipes_round_trip(self):
        for case in banco.casos():
            args = banco.orden(case["receta"])
            a, b = self.parse(*args), self.parse(*cli.display_args(args))
            for attr in ("entorno", "variante", "semilla", "traza", "nombre", "solo_base", "tamano", "malla"):
                self.assertEqual(getattr(a, attr), getattr(b, attr))
            self.assertEqual(fijar(a.fijar), fijar(b.fijar))
            self.assertEqual(receta(a, a.nombre, fijar(a.fijar), a.traza, a.variante)[0],
                             receta(b, b.nombre, fijar(b.fijar), b.traza, b.variante)[0])

    def test_every_setting(self):
        for k, values in {**AJUSTES, "caracter": CARACTER}.items():
            for value in values:
                arg = f"{k}={value}"
                self.assertEqual(cli.setting(cli.setting(arg, "en"), "es"), arg)
        for k in set(EXACTO) | set(FINOS):
            self.assertEqual(cli.setting(cli.setting(k+"=1", "en"), "es"), k+"=1")

    def test_names_and_language_are_independent(self):
        a = self.parse("new", "--region", "urban", "--landscape", "river city", "--seed", "0")
        self.assertEqual((a.salida, nombre(a)), ("output", "Urban_RiverCity_0"))
        b = self.parse("--lang", "en", "nuevo", "--idioma-archivos", "es", "--entorno", "urbano",
                       "--variante", "ciudad del río", "--semilla", "0")
        self.assertEqual((b.lang, b.salida, entrega.nombre(nombre(b))), ("en", "salida", "Urbano_CiudadDelRio_0"))
        c = self.parse("new", "--name", "Bosque", "--output", "salida")
        self.assertEqual((c.salida, nombre(c)), ("salida", "Bosque"))
        x = self.parse("batch", "--regions", "urban,arctic", "--landscapes", "river city,fjord")
        self.assertEqual((x.entornos, x.variantes), ("urbano,artico", "ciudad del río,fiordo"))

    def test_previews_and_job_ids(self):
        d = dict(entorno="costero", variante="archipiélago", semilla=21, tamano=2048, malla=False)
        with self.assertRaises(Mal):
            interfaz.pide(dict(d, idioma="xx"))
        es, en = interfaz.pide(d), interfaz.pide(dict(d, idioma="en"))
        self.assertEqual(interfaz.orden(es), interfaz.orden(en))
        self.assertEqual(interfaz.prevision(es), interfaz.prevision(en))
        with tempfile.TemporaryDirectory() as work, patch.object(interfaz, "RAIZ", Path(work)), patch.object(interfaz, "libre", return_value=0):
            q = interfaz.Cola(interfaz.Archivo())
            try:
                for p in (en, es, en):
                    q.pon(p)
                self.assertEqual([(j["salida"], j["mapa"]) for j in q.ve()], [
                    ("my_maps", "Coastal_Archipelago_21"), ("mis_mapas", "Costero_Archipielago_21"),
                    ("my_maps", "Coastal_Archipelago_21_2")])
            finally:
                q.cierra()

    def test_read_old_and_new_projects(self):
        with tempfile.TemporaryDirectory() as work, patch.object(interfaz, "RAIZ", Path(work)):
            base = Path(work) / "my_maps"
            for lang in ("es", "en"):
                project = base / lang
                project.mkdir(parents=True)
                info = dict(entorno="Europa templada", variante="valle fluvial", semilla=0, lado_m=2048)
                entrega.guarda_json(project / i18n.filename("informe.json", lang), info)
                (project / i18n.filename("plano.jpg", lang)).write_bytes(lang.encode())
                (project / i18n.filename("obra.json.gz", lang)).write_bytes(b"replay")
            archive = interfaz.Archivo()
            self.assertEqual(set(archive.lee()), {"my_maps/es", "my_maps/en"})
            self.assertTrue(all(m["obra"] for m in archive.ficha()))
            for lang in ("es", "en"):
                self.assertEqual(archive.plano("my_maps/"+lang), lang.encode())
                plano.registro(base, lamina=False, idioma=lang)
                data = (base / i18n.filename("registro.csv", lang)).read_text("utf-8-sig")
                self.assertEqual(len(data.splitlines()), 3)
                self.assertIn("river valley" if lang == "en" else "valle fluvial", data)
            self.assertFalse((base / "es" / "report.json").exists())
            self.assertFalse((base / "en" / "informe.json").exists())

    def test_missing_labels(self):
        cat = i18n.catalogue()
        for name in ("app.js", "transito.js"):
            code = (i18n.ASSETS / name).read_text("utf8")
            for key in re.findall(r'\btr\(("(?:[^"\\]|\\.)*")\)', code):
                self.assertIn(json.loads(key), cat)
        for name in ("index.html", "transito.html"):
            template = (i18n.ASSETS / name).read_text("utf8")
            for key in re.findall(r'data-i18n>([^<>]+)<|(?:aria-label|placeholder)="([^"]+)"', template):
                self.assertIn("".join(key), cat)
        for source, target in cat.items():
            slots = r"\{\d+\}"
            self.assertEqual(sorted(re.findall(slots, source)), sorted(re.findall(slots, target)), source)
        self.assertEqual(i18n.message("Corrigiendo, pasada 2", "en"), "Repairs · pass 2")

    def test_command_help(self):
        for command, flag, heading, option in (
            ("new", "--help", "usage: mapgen new", "--region REGION"),
            ("nuevo", "--ayuda", "uso: mapgen nuevo", "--entorno ENTORNO"),
        ):
            with redirect_stdout(StringIO()) as out, self.assertRaises(SystemExit) as result:
                self.parse(command, flag)
            self.assertEqual(result.exception.code, 0)
            self.assertIn(heading, out.getvalue())
            self.assertIn(option, out.getvalue())

    def test_message_arguments(self):
        self.assertTrue(i18n.SETTING_SLOT.keys() <= i18n.catalogue().keys())
        self.assertEqual(i18n.message("«valles» no vale para «valles»", "en"),
                         "“valles” is not valid for “valleys”")
        self.assertEqual(i18n.message("«guerra» va de 0 a 1", "en"),
                         "“war_damage” must be between 0 and 1")
        self.assertEqual(i18n.log_line("Río: sin malla de la IA. Esa carpeta no es un mapa del generador.", "en"),
                         "Río: no AI navmesh. This folder does not contain a generated map.")

    def test_standalone(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            transito.guarda({"mapa": "test"}, folder, "en")
            html = (folder / "traversability.html").read_text("utf8")
            self.assertIn('data-language="en"', html)
            self.assertNotIn("<script src=", html)
            self.assertIn('id="language"', html)
            self.assertIn('window.MapgenLocale', html)
            self.assertTrue((folder / "traversability.json").is_file())


if __name__ == "__main__":
    unittest.main()
