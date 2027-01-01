"""Generador procedural de mapas para Arma Reforger basado en reglas medidas (docs/REGLAS.md)."""


def generate(cfg, say=lambda *a: None, traza=0, exige=False):
    from . import entornos
    try:
        return _generate(cfg, say, traza, exige)
    except BaseException:
        entornos.restaura()
        raise


def _generate(cfg, say, traza, exige):
    """Del relieve a la última piedra. Cada fase parte de lo que dejó la anterior. Otra traza es el mismo relieve con otros caminos y otros pueblos. Si se exige, los pueblos se reparten de otra manera hasta que lo pedido encuentre sitio."""
    cfg.traza = 0
    from . import acento, atalaya, castillo, costa, cover, cultivos, encuentros, entornos, estacion, lots, militar, network, relieve, ribera, terrain, towns, umbral, vivo
    from .core import escuadra
    ent = entornos.aplica(cfg); vivo.empieza(cfg, ent, traza); W = terrain.build(cfg); W.ent = ent; vivo.mira(W); terrain.hydrology(W); costa.esteros(W); relieve.crags(W); escuadra(W); vivo.fase("terreno"); say("terreno"); cfg.traza = traza; W.exige = exige; network.build(W, say); cultivos.nieve(W); vivo.fase("red"); say("red"); towns.build(W); vivo.fase("pueblos"); say("pueblos"); cover.build(W); atalaya.despeja(W); militar.aparta(W); militar.posa(W); castillo.posa(W); lots.umbrales(W); ribera.sube(W); acento.viste(W); encuentros.ventila(W); estacion.viste(W); umbral.despeja(W); vivo.fase("campo"); say("campo"); return W
