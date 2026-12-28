"""Los extremos lo son de verdad y el embalse no se sale.

Uso:  python tests/test_variedad.py
Comprueba: los extremos salen, pero no mandan; una comarca solitaria se queda en uno o dos pueblos y la de aldeas en muchos y pequeños; el agua del embalse
la sujetan el dique y las laderas, y por ningún otro lado se escapa; los ríos no cruzan la lámina; ningún lago lleva más puntos de los que el motor pinta;
la ciudad densísima tiene más casas en el mismo sitio que la ciudad corriente, y cada paisaje mezclado tiene lo que promete su nombre."""
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapgen import caracter, costa, entornos, export, generate, network, relieve, terrain
from mapgen.core import Config, bil, escuadra, near


def red(k):
    """Terreno y vías, sin casas: lo que cuesta poco."""
    cfg = Config(size=2560, **k); ent = entornos.aplica(cfg); W = terrain.build(cfg); W.ent = ent; terrain.hydrology(W); costa.esteros(W); relieve.crags(W); escuadra(W); network.build(W); return W


def pueblos(a):
    e, s, c = a; W = red({"seed": s, "entorno": e, "caracter": c, "fijos": ("caracter",)}); return a, sorted((int(n["size"]) for n in W.nuclei), reverse=True)


def embalse(a):
    e, v, s = a; cfg = Config(seed=s, entorno=e, variante=v, size=2560, presa="si"); ent = entornos.aplica(cfg); W = terrain.build(cfg); W.ent = ent; terrain.hydrology(W); P = W.presa
    if not P: return a, None, []
    L = next(q for q in W.lakes if q.get("clase") == "lago" and abs(q["y"] - P["y"]) < 1e-6); M = np.zeros(W.H.shape, bool); x, z = L["o"]; h, w = L["m"].shape; M[z: z + h, x: x + w] = L["m"]; mal = []
    borde = nd.binary_dilation(M, np.ones((3, 3), bool)) & ~M
    if W.H[borde].min() < P["y"] - .05: mal.append(f"se escapa: {W.H[borde].min() - P['y']:.2f} m")
    if min(np.nonzero(M)[0].min(), np.nonzero(M)[1].min()) < 5: mal.append("llega al borde del mapa")
    u = np.arange(P["u"][0], P["u"][1], 2.); cor = bil(W.H, P["p"] + P["n"] * u[:, None])
    if cor.min() < P["z"] - .3: mal.append(f"coronación hundida: {cor.min() - P['z']:.2f} m")
    for i, R in enumerate(W.rivers):
        if (near(M.astype(np.uint8), R.p) > 0).sum() > 6: mal.append(f"el río {i} cruza la lámina")
        if (np.diff(R.y) > .02).any(): mal.append(f"el río {i} sube")
    class Ids:
        def new(self): return "0" * 16
    for b in export.lakes(W, Ids())[0].split("\n {\n")[1:]:
        if b.count("ShapePoint") > export.PUNTOS_LAGO: mal.append(f"lámina de {b.count('ShapePoint')} puntos: el motor la dejaría seca")
    return a, P["ha"], mal


def casas(c):
    W = generate(Config(seed=7, size=2048, entorno="templado", variante="llanura cerealista", caracter=c, fijos=("caracter",)), lambda *x: None); k = int(np.argmax([n["size"] for n in W.nuclei])); B = np.array([b["f"][:2] for b in W.buildings if b["nuc"] == k and b["type"] != "anexo"])
    return c, len(B), max(int((np.linalg.norm(B - q, axis=1) < 100).sum()) for q in B)


def paisaje(a):
    e, v, s = a; cfg = Config(seed=s, entorno=e, variante=v, size=2560); entornos.aplica(cfg); W = terrain.build(cfg); return a, float((W.H <= 0).mean()), float(W.H.max())


def main():
    for e in entornos.ENTORNOS:
        n = Counter(entornos.aplica(Config(seed=s, entorno=e))["carácter"]["nombre"] for s in range(300)); x = sum(k for c, k in n.items() if caracter.CARACTER[c].get("extremo")); assert 45 < x < 135, (e, "extremos de 300", x)
    with ProcessPoolExecutor(4) as p:
        A = p.map(pueblos, [("templado", 5, "solitaria"), ("costero", 5, "solitaria"), ("montana", 9, "silenciosa"), ("templado", 6, "aldeas"), ("templado", 4, "densísima")]); B = p.map(embalse, [("templado", "media montaña", 1), ("tropical", "selva de valles", 3), ("montana", "gran valle", 3), ("artico", "taiga nevada", 2)]); C = p.map(paisaje, [("montana", "sierra al mar", 3), ("arido", "desierto costero", 2), ("tropical", "ciudad de la selva", 6)]); D = p.map(casas, ["densísima", "ciudad"]); A, B, C, D = list(A), list(B), list(C), list(D)
    for (e, s, c), n in A:
        print(f"{c} ({e} {s}): {n}"); assert n, (c, "sin pueblos")
        assert {"solitaria": len(n) <= 2, "silenciosa": len(n) <= 4 and n[0] < 70, "aldeas": len(n) >= 5 and n[0] < 60, "densísima": n[0] > 120}[c], (e, s, c, n)
    for a, ha, mal in B: print("embalse", *a, ha, "ha", mal); assert not mal, (a, mal)
    assert sum(ha is not None for _, ha, _ in B) >= 2, "casi ninguna comarca con valles admite un embalse"
    for a, mar, alto in C: print("paisaje", *a, f"mar {mar:.0%}, cumbre {alto:.0f} m")
    assert C[0][1] > .08 and C[0][2] > 110 and C[1][1] > .08, "los paisajes mezclados no tienen mar o no tienen sierra"
    for c, n, m in D: print(f"{c}: {n} casas, {m} en 100 m")
    assert D[0][1] > 1.25 * D[1][1] and D[0][2] >= D[1][2], ("la densísima no lo es", D)
    print("variedad: correcta")


if __name__ == "__main__": main()
