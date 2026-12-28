"""La misma semilla con otro carácter da otra comarca, y ninguna se llena de trastos repetidos.

Uso:  python tests/test_comarca.py [entorno] [semilla]
Comprueba: el sorteo saca todos los caracteres que admite cada entorno y respeta lo que se fija; los pueblos apretados lo están más que los
caseríos y los frondosos tienen más árboles; hay plazas, parques y mercados; ninguna familia de trastos pasa de su cuota."""
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapgen import caracter, entornos, generate, repetidos
from mapgen.core import Config


def mundo(a):
    e, s, c = a; W = generate(Config(seed=s, size=2560, entorno=e, caracter=c, fijos=("caracter",)), lambda *x: None); return c, caracter.mide(W), W.log["espacios"], repetidos.cansinos(W)


def sorteo():
    for e in entornos.ENTORNOS:
        n = Counter(entornos.aplica(Config(seed=s, entorno=e))["carácter"]["nombre"] for s in range(150)); debe = {c for c in caracter.CARACTER if caracter.ENTORNO.get(e, {}).get(c, 1.) >= .4}
        assert debe <= set(n), (e, "no salen nunca", debe - set(n)); assert n.most_common(1)[0][1] < 90, (e, "sale siempre lo mismo", n)
    k = Config(seed=3, entorno="templado", caracter="ciudad", biggest=33, fijos=("caracter", "biggest")); entornos.aplica(k); assert k.biggest == 33, "el carácter pisa un parámetro fijado"


def main(entorno="templado", semilla=11):
    sorteo(); C = ("ciudad", "villas", "frondosa", "caseríos")
    with ProcessPoolExecutor(4) as p: R = {c: q for c, *q in p.map(mundo, [(entorno, int(semilla), c) for c in C])}
    for c, (m, esp, rep) in R.items(): print(f"{c}: {m}; {len(esp)} sitios públicos"); assert not rep, (c, "trastos repetidos", rep[:4])
    m = {c: q[0] for c, q in R.items()}
    assert m["villas"]["vecina_m"] < .85 * m["caseríos"].get("vecina_m", 99.), "las villas no salen más apretadas que los caseríos"
    assert m["frondosa"]["árboles_ha"] > 1.4 * m["ciudad"]["árboles_ha"], "la comarca frondosa no tiene más árboles que la ciudad"
    assert len(R["ciudad"][1]) >= 5 and any("mercado" in x for x in R["ciudad"][1]) and any("parque" in x for x in R["ciudad"][1]), ("la ciudad se queda sin plazas, parques o mercados", R["ciudad"][1]); print("comarcas: correcto")


if __name__ == "__main__": main(*sys.argv[1:3])
