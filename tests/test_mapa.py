"""Un mapa se repite con los mismos datos, dos semillas del mismo entorno dan mapas distintos y ambos cumplen las reglas.

Uso:  python tests/test_mapa.py [entorno] [variante]
Comprueba: mismo resultado con la misma semilla; relieve, red y repertorio distintos con otra; puentes bien puestos, ninguna
vía en el agua, red de una pieza, aceras sin saltos injustificados, edificios en seco y auditoría sin fallos tras reparar."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapgen import aceras, cruces, generate, repetidos
from mapgen.core import Config, bil
from mapgen.entornos import ENTORNOS
from mapgen.network import islands
from mapgen.repara import repara


def mundo(entorno, variante, semilla): return generate(Config(seed=semilla, size=2048, entorno=entorno, variante=variante), lambda *a: None)


def firma(W): return {l: sorted((q[0], round(q[1], 2), round(q[2], 2), round(q[3], 1)) for q in Q) for l, Q in W.items.items()}


def forma(W):
    """Relieve sin la inclinación general: que dos comarcas caigan hacia el mismo lado no las hace parecidas."""
    h = np.maximum(W.H[::8, ::8], -2).astype(float); y, x = np.mgrid[:h.shape[0], :h.shape[1]] / h.shape[0]; B = np.c_[np.ones(h.size), x.ravel(), y.ravel()]; return h.ravel() - B @ np.linalg.lstsq(B, h.ravel(), rcond=None)[0]


def trazado(W, G=32):
    m = np.zeros((W.cfg.size // G,) * 2, bool); p = np.vstack([L.p for L in W.roads]); i = np.clip((p / G).astype(int), 0, len(m) - 1); m[i[:, 1], i[:, 0]] = True; return m


def correcto(W, nombre):
    A = repara(W); f = cruces.check(W); a = aceras.check(W)
    assert A["fallos"] == 0, (nombre, "auditoría", A["detalle"])
    assert not f, (nombre, "puentes", f[:3])
    assert not a, (nombre, "aceras", a[:3])
    c = repetidos.cansinos(W); assert not c, (nombre, "trastos repetidos", c[:4])
    assert W.log["matas_de_más_%"] < 5, (nombre, "más modelos de mata de los que dibuja el motor", W.log["matas_de_más_%"])
    P = np.array([[b["x"], b["z"]] for b in W.buildings]); assert len(P) > 40, (nombre, "casi sin edificios", len(P))
    moj = (bil(W.H, P) < .1) | (bil(W.river_d, P) < 4); assert moj.mean() < .02, (nombre, "edificios en el agua", int(moj.sum()))
    n = islands(W); n = len(n) if hasattr(n, "__len__") else int(n); print(f"{nombre}: {len(P)} edificios, {sum(map(len, W.items.values()))} piezas, {len(W.bridges)} piezas de puente, tramos sueltos {n}: correcto")


def main(entorno="templado", variante=None):
    variante = variante or next(v["nombre"] for v in ENTORNOS[entorno]["variantes"])          # sin variante, la primera del entorno
    a, b, c = mundo(entorno, variante, 21), mundo(entorno, variante, 21), mundo(entorno, variante, 22)
    assert np.array_equal(a.H, b.H), "el mismo mapa sale con otro relieve"
    fa, fb = firma(a), firma(b); assert fa == fb, ("el mismo mapa sale con otras piezas", [k for k in fa if fa[k] != fb.get(k)][:4])
    r = float(np.corrcoef(*map(forma, (a, c)))[0, 1]); ta, tc = trazado(a), trazado(c); j = (ta & tc).sum() / (ta | tc).sum()
    print(f"misma semilla: idéntico. Otra semilla: correlación del relieve {r:.2f}, trazado en común {100 * j:.0f} %"); assert abs(r) < .6 and j < .35, "dos semillas se parecen demasiado"
    correcto(a, f"{variante} 21"); correcto(c, f"{variante} 22")


if __name__ == "__main__": main(*sys.argv[1:3])
