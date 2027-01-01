"""CLI aliases. The parser normalises arguments before validation and generation."""
import argparse
import sys
from pathlib import Path

from . import i18n

COMMANDS = dict(entornos="regions", interfaz="ui", registro="index", transitabilidad="traversability",
                banco="regression", nuevo="new", malla="navmesh", lote="batch")
FLAGS = {
    "entorno": "region", "variante": "landscape", "semilla": "seed", "nombre": "name",
    "tamano": "size", "salida": "output", "solo-base": "base-only", "fijar": "set",
    "malla": "navmesh", "sin-malla": "no-navmesh", "intentos": "attempts", "traza": "layout",
    "puerto": "port", "sin-navegador": "no-browser", "entornos": "regions",
    "variantes": "landscapes", "semillas": "seeds", "a-la-vez": "jobs", "caso": "case",
    "listar": "list", "desde": "from", "con-malla": "with-navmesh",
}
KEYS = i18n.KEYS
VALUES = {
    "si": "yes", "primavera": "spring", "verano": "summer", "otoño": "autumn", "invierno": "winter",
    "pista": "airstrip", "aeródromo": "airfield", "escalonado": "terraced", "deportivo": "marina",
    "ambos": "both", "apostadero": "patrol", "pequeña": "small", "mediana": "medium", "grande": "large",
    "URSS": "USSR", "colinas": "hills", "llanura": "plain", "valle": "valley", "dos valles": "two_valleys",
    "cerros": "isolated_hills", "piedemonte": "foothills", "calle": "main_street", "malla": "grid",
    "apiñado": "compact", "canal": "canal", "recintos": "compounds", "aldea": "village",
    "disperso": "scattered", "muro": "wall", "seto": "hedge", "arboles": "trees", "mixto": "mixed",
    "nada": "open", "pocos": "few", "bastantes": "several", "muchos": "many",
    "juntos": "merge", "sueltos": "separate", "ninguna": "none", "poca": "light",
    "media": "moderate", "mucha": "heavy", "amanecer": "dawn", "mañana": "morning",
    "mediodía": "noon", "tarde": "afternoon", "ocaso": "dusk", "noche": "night",
    "interior": "inland", "n": "north", "s": "south", "e": "east", "o": "west", "isla": "island",
    "equilibrada": "balanced", "ciudad": "city", "villas": "market_towns", "frondosa": "wooded",
    "caseríos": "farmsteads", "huerta": "market_gardens", "obrera": "industrial",
    "solitaria": "remote", "silenciosa": "quiet", "aldeas": "hamlets", "densísima": "high_density",
    "frente": "front_line",
}


def reverse(table, value):
    return next((k for k, v in table.items() if v.casefold() == value.casefold()), value)


def setting(raw, lang):
    k, sep, v = raw.partition("=")
    if lang == "en":
        return KEYS.get(k, k) + sep + VALUES.get(v, v)
    key = reverse(KEYS, k)
    # "industrial" is both a port type and the English name of a character.
    value = v if key == "puertos" and v == "industrial" else reverse(VALUES, v)
    return key + sep + value


def landscape(name):
    if not name:
        return ""
    from .entornos import ENTORNOS
    names = {v["nombre"]: i18n.tr(v["nombre"], "en") for e in ENTORNOS.values() for v in e["variantes"]}
    return reverse(names, name.replace("_", " "))


def display_args(args):
    """Render a canonical recipe as a runnable English command."""
    result = [COMMANDS[args[0]]]
    opt = None
    for part in args[1:]:
        if part.startswith("--"):
            opt = part[2:]
            part = "--" + FLAGS.get(opt, opt)
        elif opt == "entorno":
            part = i18n.REGIONS[part]
        elif opt == "variante":
            part = i18n.tr(part, "en")
        elif opt == "fijar":
            part = setting(part, "en")
        result.append(part)
    return result


def languages(argv):
    # The scanner only removes explicit language options before command parsing.
    hint = "en" if any(a in COMMANDS.values() or a in ("--lang", "--file-language") for a in argv) else "es"
    scan = LocalParser(language=hint, allow_abbrev=False, prog="mapgen", scan=True)
    add_languages(scan)
    opts, rest = scan.parse_known_args(argv)
    english = bool(rest and rest[0] in COMMANDS.values())
    lang = opts.lang or ("en" if english else "es")
    return lang, opts.idioma or lang, rest


def add_languages(parser):
    english = getattr(parser, "language", "es") == "en"
    def switch(es, en, dest, help_es, help_en):
        names = [en, es] if english else [es, en]
        parser.add_argument(*names, dest=dest, choices=i18n.LANGUAGES,
                            help=help_en if english else help_es)
    switch("--idioma", "--lang", "lang", "Idioma de consola e interfaz", "Console and UI language")
    switch("--idioma-archivos", "--file-language", "idioma", "Idioma de archivos nuevos", "Language for new files")


class LocalParser(argparse.ArgumentParser):
    """Keep argparse's built-in headings in the same language as the command."""
    def __init__(self, *args, language="es", scan=False, **kwargs):
        self.language = language
        super().__init__(*args, add_help=False, **kwargs)
        if scan:
            return
        self.add_argument("-h", "--help", "--ayuda", action="help",
                          help="Show this help and exit" if language == "en" else "Muestra esta ayuda y termina")

    def headings(self, text):
        if self.language == "en":
            return text
        if text.startswith("usage: "):
            text = "uso: " + text.removeprefix("usage: ")
        return text.replace("\noptions:", "\nopciones:").replace("\npositional arguments:", "\nargumentos:")

    def format_help(self):
        return self.headings(super().format_help())

    def format_usage(self):
        return self.headings(super().format_usage())

    def error(self, message):
        if self.language == "es":
            for original, translated in (
                ("the following arguments are required:", "faltan los siguientes argumentos:"),
                ("unrecognized arguments:", "argumentos desconocidos:"),
                ("invalid int value:", "se esperaba un entero, se recibió"),
                ("invalid choice:", "opción no válida:"),
                ("choose from", "elige entre"),
                ("expected one argument", "se esperaba un valor"),
                ("not allowed with argument", "incompatible con"),
                ("argument ", "argumento "),
            ):
                message = message.replace(original, translated)
        super().error(message)


class Parser(LocalParser):
    def parse_args(self, args=None, namespace=None):
        lang, files, raw = languages(sys.argv[1:] if args is None else args)
        if self.language != lang:
            return options(lang).parse_args(args, namespace)
        o = super().parse_args(raw, namespace)
        o.lang, o.idioma = lang, files
        if hasattr(o, "salida") and o.salida is None:
            if o.orden in ("banco", "transitabilidad"):
                o.salida = Path(i18n.filename("diagnosticos", files))
            else:
                o.salida = i18n.filename("salida", files)
        if o.orden == "nuevo":
            o.entorno = reverse(i18n.REGIONS, o.entorno)
            o.variante = landscape(o.variante)
        if o.orden == "lote":
            o.entornos = "todos" if o.entornos == "all" else ",".join(
                reverse(i18n.REGIONS, part.strip()) for part in o.entornos.split(","))
            o.variantes = "todas" if o.variantes == "all" else ",".join(
                landscape(part.strip()) for part in o.variantes.split(","))
        if hasattr(o, "fijar"):
            o.fijar = [setting(item, "es") for item in o.fijar]
        return o


def options(lang="es"):
    def text(es, en):
        return en if lang == "en" else es
    parser = Parser(prog="mapgen", language=lang, description=text(
        "Genera mapas para Arma Reforger. Abre la interfaz con python -m mapgen interfaz.",
        "Build maps for Arma Reforger. Start the app with python -m mapgen ui."))
    add_languages(parser)
    commands = parser.add_subparsers(required=True, parser_class=LocalParser)

    def command(key, es, en):
        name, other = (COMMANDS[key], key) if lang == "en" else (key, COMMANDS[key])
        p = commands.add_parser(name, aliases=[other], language=lang, help=text(es, en), description=text(es, en))
        p.set_defaults(orden=key)
        add_languages(p)
        return p

    def flag(p, key, es="", en="", **kw):
        aliases = ["--" + key, "--" + FLAGS[key]]
        if lang == "en":
            aliases.reverse()
        if "dest" not in kw:
            kw["dest"] = key.replace("-", "_")
        if "metavar" not in kw and kw.get("action") not in ("store_true", "store_false") and not kw.get("choices"):
            kw["metavar"] = aliases[0][2:].upper()
        p.add_argument(*aliases, help=text(es, en), **kw)

    command("entornos", "Lista los entornos y sus paisajes", "List regions and landscapes")
    ui = command("interfaz", "Abre la aplicación local", "Open the local web app")
    flag(ui, "puerto", type=int, default=8471)
    flag(ui, "sin-navegador", action="store_true")
    flag(command("registro", "Actualiza el índice y la lámina", "Refresh the index and overview"), "salida")
    path = text("MAPA", "MAP")
    nav = command("malla", "Calcula la malla de navegación con Workbench", "Build AI navmeshes using Workbench")
    nav.add_argument("mapa", nargs="+", metavar=path)
    inspect = command("transitabilidad", "Inspecciona un mapa sin modificarlo", "Inspect an exported map in read-only mode")
    inspect.add_argument("mapa", type=Path, metavar=path)
    flag(inspect, "salida", type=Path)
    bench = command("banco", "Compara escenarios de referencia", "Run regression scenarios")
    flag(bench, "caso", "Repetible", "Repeat to include multiple cases", action="append")
    flag(bench, "listar", action="store_true")
    flag(bench, "desde", "Usa mapas ya publicados", "Read existing exports", type=Path)
    flag(bench, "salida", type=Path)
    flag(bench, "a-la-vez", type=int, default=1, choices=range(1, 7))
    flag(bench, "con-malla", action="store_true")
    new = command("nuevo", "Genera un mapa", "Generate a map")
    flag(new, "entorno", default="templado")
    flag(new, "variante", "Por defecto la elige la semilla", "Defaults to seed selection", default="")
    flag(new, "semilla", type=int, default=1)
    flag(new, "nombre", default="")
    flag(new, "traza", type=int, default=0)
    batch = command("lote", "Genera varios mapas", "Generate multiple maps")
    flag(batch, "entornos", "Separados por comas o todos", "Comma-separated list or all", default="todos")
    flag(batch, "variantes", "Separadas por comas o todas", "Comma-separated list or all", default="")
    flag(batch, "semillas", "Ejemplo 1-4 o 2,5,9", "For example 1-4 or 2,5,9", default="1")
    flag(batch, "a-la-vez", type=int, default=3)
    for p in (new, batch):
        flag(p, "tamano", "Lado en metros, múltiplo de 256", "Side length in metres, a multiple of 256", type=int, default=4096)
        flag(p, "salida")
        flag(p, "solo-base", "Sin paquetes de Workshop", "Base game only", action="store_true")
        flag(p, "fijar", nargs="*", default=[], metavar=text("AJUSTE=VALOR", "KEY=VALUE"))
        group = p.add_mutually_exclusive_group()
        flag(group, "malla", "Exige una malla válida", "Require a successful navmesh build", action="store_true", default=None)
        flag(group, "sin-malla", "Omite la malla", "Skip the navmesh build", dest="malla", action="store_false")
        flag(p, "intentos", "Trazados que se probarán si hay fallos", "Layouts to try if checks fail", type=int, default=1)
    return parser
