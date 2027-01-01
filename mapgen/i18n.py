"""Languages at the UI, CLI and filesystem boundaries. Recipes use stable IDs."""

from functools import lru_cache
import json
from pathlib import Path
import re

ASSETS = Path(__file__).parent / "data" / "interfaz"
LANGUAGES = ("es", "en")
FILES = {
    "informe.json": "report.json",
    "plano.jpg": "map.jpg",
    "obra.json.gz": "replay.json.gz",
    "registro.csv": "index.csv",
    "lamina.jpg": "overview.jpg",
    "diagnosticos": "diagnostics",
    "transitabilidad.json": "traversability.json",
    "transitabilidad.html": "traversability.html",
    "resultado.json": "results.json",
    "banco": "regression",
    "salida": "output",
    "mis_mapas": "my_maps",
}
KEYS = dict(estacion="season", presa="dam", limpiar_tableros="clear_bridge_decks", castillo="castle",
            aeropuerto="airfield", puertos="ports", puerto_naval="naval_port", isla_fortificada="fortified_island",
            industria="industry", mercancias="freight", electricidad="substation", bando="faction",
            silueta="landform", trazado="streets", lindes="boundaries", controles="checkpoints",
            campamentos="camps", atalayas="lookouts", lagos="lakes", valles="valleys", montanas="mountains",
            acantilados="cliffs", rios="rivers", encuentro="confluence", brazos="branches", nieve="snow",
            hora="time", caracter="character", playas="beaches", separacion="spacing", plazas="squares",
            arbolado="street_trees", granjas="farms", ruinas="ruins", cabanas="cabins", ermitas="chapels",
            miradores="viewpoints", canteras="quarries", guerra="war_damage", militar="military",
            suelos="surfaces", remate_recto="straight_end")
# Only translate a setting ID in its own slot. A value, path or project
# called "valles" must be left alone, even inside the same message.
SETTING_SLOT = {
    "«{0}» requiere un booleano JSON": 0,
    "«{0}» no vale para «{1}»": 1,
    "«{0}» va de {1} a {2}": 0,
    "«{0}» debe ser un entero": 0,
    "Tipo incorrecto para «{0}»": 0,
    "El factor de «{0}» va de 0,2 a 3": 0,
}
REGIONS = dict(templado="temperate", arido="arid", montana="mountain",
               tropical="tropical", sabana="savanna", mediterraneo="mediterranean",
               artico="arctic", costero="coastal", urbano="urban")


def filename(original, lang="es"):
    return FILES[original] if lang == "en" else original


def find(folder, original):
    """Read both generations. Honour legacy names even on an English machine."""
    folder = Path(folder)
    path = folder / original
    other = folder / FILES[original]
    return other if not path.is_file() and other.is_file() else path


def reports(folder):
    root = Path(folder)
    yield from root.glob("*/informe.json")
    for path in root.glob("*/report.json"):
        if not (path.parent / "informe.json").is_file():
            yield path


@lru_cache(maxsize=1)
def catalogue():
    return json.loads((ASSETS / "en.json").read_text("utf8"))


def script():
    # The standalone diagnostic has to work from file:// without fetching data.
    data = json.dumps(catalogue(), ensure_ascii=False).replace("<", "\\u003c")
    source = (ASSETS / "i18n.js").read_text("utf8")
    fields = json.dumps({"keys": KEYS, "slots": SETTING_SLOT}, ensure_ascii=False)
    return source.replace("/* SETTINGS */ {}", fields).replace("/* ENGLISH */ {}", data)


def tr(text, lang):
    return catalogue().get(text, text) if lang == "en" else text


@lru_cache(maxsize=1)
def _patterns():
    return [(re.compile("(.+?)".join(re.escape(p) for p in re.split(r"\{\d+\}", key))), value, SETTING_SLOT.get(key))
            for key, value in catalogue().items() if "{0}" in key]


def message(text, lang):
    if lang != "en":
        return text
    if text in catalogue():
        return tr(text, lang)
    for pattern, target, slot in _patterns():
        m = pattern.fullmatch(text)
        if m:
            values = list(m.groups())
            if slot is not None:
                values[slot] = KEYS.get(values[slot], values[slot])
            return target.format(*values)
    return text


def log_line(text, lang):
    """The job queue reads original phase IDs, independently of the visible log."""
    if lang != "en":
        return text
    stamp = re.fullmatch(r"(\[ *\d+ s\] )(.*)", text)
    line = stamp[2] if stamp else text
    project, sep, reason = line.partition(": sin malla de la IA. ")
    if sep:
        line = f"{project}: no AI navmesh. {message(reason, lang)}"
    if line.startswith("error del programa:\n"):
        line = "Application error\n" + line.split("\n", 1)[1]
    if line.startswith(("reparación ", "auditoría:")):
        line = re.sub(r"'([^']+)':", lambda m: repr(tr(m[1], lang)) + ":", line)
    return (stamp[1] if stamp else "") + message(line, lang)


def project_name(region, variant, seed, lang, random=False):
    if lang == "en":
        region, variant = REGIONS.get(region, region), tr(variant, lang)
    landscape = "".join(word.capitalize() for word in variant.split())
    if not landscape and random:
        landscape = "Surprise" if lang == "en" else "Sorpresa"
    return "_".join(part for part in (region.capitalize(), landscape, str(seed)) if part)
