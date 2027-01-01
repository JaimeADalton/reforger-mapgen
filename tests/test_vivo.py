"""La obra en directo solo mira: el mapa sale igual, fichero a fichero, se esté viendo o no, y lo que se cuenta lleva hasta el mapa terminado."""
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def huella(d):
    h = hashlib.sha256()
    for f in sorted(d.rglob("*")):
        if f.is_file() and f.name not in ("informe.json", "obra.json.gz"): h.update(f.relative_to(d).as_posix().encode()); h.update(f.read_bytes())
    return h.hexdigest()


def variaciones():
    """Si se prueban varias variaciones y se vuelve a una anterior, se guarda el relato de cuando se levantó, entero y con su final."""
    sys.path.insert(0, str(RAIZ)); from mapgen import vivo
    m = lambda s, *K, z=0: b"".join(json.dumps(q, separators=(",", ":")).encode() + b"\n" for q in ({"k": "mapa", "t": 0, "semilla": s, "traza": z}, *({"k": k, "t": i + 1, **({"mas": [i] * 90} if k in ("casas", "vias", "reparo", "arboles") else {})} for i, k in enumerate(K)))); r = lambda t: [json.loads(x)["k"] for x in vivo.guardada(t).splitlines()]
    assert r(m(1, "casas", "fin")) == ["mapa", "casas", "fin"]; assert r(m(1, "casas") + m(2, "vias", "fin")) == ["mapa", "vias", "fin"]; assert r(m(1, "casas", "reparo") + m(2, "vias") + m(1, "relieve", "fase", "fin")) == ["mapa", "casas", "reparo", "fase", "fin"]
    assert r(m(1, "vias") + m(1, "vias", "casas", "reparo", "fin")) == ["mapa", "vias", "casas", "reparo", "fin"], "un trazado dejado a medias no es la obra"; assert r(m(1, "vias") + m(1, "vias", "casas", "reparo") + m(2, "vias") + m(1, "relieve", "fin")) == ["mapa", "vias", "casas", "reparo", "fase", "fin"]
    assert r(m(1, "casas", "reparo") + m(1, "vias", "fin", z=1)) == ["mapa", "vias", "fin"], "otra traza de la misma semilla es otro mapa"; assert r(m(1, "casas") + m(1, "vias", "reparo", z=1) + m(1, "arboles", z=2) + m(1, "fin", z=1)) == ["mapa", "vias", "reparo", "fase", "fin"]


def picos():
    """Con el desnivel al máximo, lo que se enseña a medio tallar nunca promete cumbres ni paredes que el mapa acabado no tenga."""
    import base64

    import numpy as np
    from mapgen import entornos, terrain, vivo
    from mapgen.core import Config
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as T:
        f = Path(T) / "o.jsonl"; F = {"relief": 1200., "montanas": "8"}; c = Config(seed=7, size=2048, entorno="montana", variante="alpino", fijos=tuple(F), **F); vivo.abre(str(f)); vivo.empieza(c, entornos.aplica(c)); H = terrain.build(c).H
        E = [q for q in map(json.loads, f.read_text("utf8").splitlines()) if q["k"] == "erosion"]; assert len(E) > 5; alto = float(H.max()); C = [q["max"] for q in E]; assert C[0] < .2 * alto and all(b >= a - .1 for a, b in zip(C, C[1:])) and .8 * alto < C[-1] <= alto, (alto, C)
        for q in E:
            h = np.frombuffer(base64.b64decode(q["h"]), np.uint16).reshape(q["n"], -1) * (q["max"] - q["min"]) / 65535; g = np.hypot(*np.gradient(h, 2048 / (q["n"] - 1))); assert np.degrees(np.arctan(np.percentile(g, 99))) < 50, q["paso"]
        vivo._O.f.close(); vivo._O = None


def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as T:
        T = Path(T); P = []
        for n, vivo in (("a", None), ("b", str(T / "obra.jsonl"))):
            e = {**os.environ, "PYTHONPATH": str(RAIZ), "PYTHONIOENCODING": "utf8", "NUMBA_NUM_THREADS": "8"}; e.pop("MAPGEN_VIVO", None)
            if vivo: e["MAPGEN_VIVO"] = vivo
            P.append(subprocess.Popen([sys.executable, "-m", "mapgen", "nuevo", "--entorno", "costero", "--variante", "archipiélago", "--semilla", "4", "--tamano", "2048", "--sin-malla", "--nombre", "M", "--salida", str(T / n)], cwd=RAIZ, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf8"))
        S = [p.communicate()[0] for p in P]; assert all((T / n / "M" / "informe.json").exists() for n in "ab"), S[0][-600:] + S[1][-600:]
        assert huella(T / "a" / "M") == huella(T / "b" / "M"), "mirar la obra ha cambiado el mapa"; assert not (T / "a" / "M" / "obra.json.gz").exists()
        L = [json.loads(x) for x in gzip.open(T / "b" / "M" / "obra.json.gz", "rt", encoding="utf8")]; K = [q["k"] for q in L]; I = json.loads((T / "b" / "M" / "informe.json").read_text("utf8"))
        assert K[0] == "mapa" and K.count("mapa") == 1 and K[-1] == "fin" and "tropiezo" not in K, (K[:3], K[-3:], [q for q in L if q["k"] == "tropiezo"][:2])
        assert [q["n"] for q in L if q["k"] == "fase"] == ["terreno", "red", "pueblos", "campo", "escribe"]; assert all(k in K for k in ("erosion", "relieve", "aguas", "pueblos", "vias", "casas", "arboles", "cuenta")), set(K)
        V, C = {}, {}
        for q in L:
            if q["k"] == "vias":
                for i in q["menos"]: del V[i]                       # nunca se borra una vía que no se haya dibujado
                for v in q["mas"]: V[v["i"]] = (v, q["tanteo"])
            if q["k"] == "casas":
                for c in q["menos"]: del C[tuple(c)]
                for c in q["mas"]: C[tuple(c[:2])] = c
        assert V and not any(t for _, t in V.values()), "queda un trazo a lápiz en la red definitiva"; n = [q for q in L if q["k"] == "cuenta"][-1]; assert n["casas"] == I["edificios"] and len(C) >= n["casas"], (n, len(C), I["edificios"])
    print("vivo: correcto")


if __name__ == "__main__": variaciones(); picos(); main()
