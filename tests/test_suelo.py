"""El suelo pintado: python tests/test_suelo.py"""
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapgen import export, suelos, tapiz
from mapgen.core import CELL, Config, noise

NOMBRES = ["Grass_01", "Grass_02", "Grass_03", "MountainGrass_01", "ForestConiferous_01_Base", "ForestDeciduous_01_Base", "Dirt_01", "Dirt_03", "Pebbles_01", "Debris_Rock_01", "Rock_01", "Crop_Field_01", "Asphalt_01"]
CALLE = NOMBRES.index("Asphalt_01")


def mundo(suelos, semilla=3, m=8):
    """Un campo de trece suelos revueltos, con una calle que lo cruza en diagonal: mucho más de lo que cabe en un bloque."""
    N = m * 32 + 1; g = lambda ola, k: noise((N, N), CELL, ola, np.random.default_rng([semilla, k]), 1.8, 4); H = 40 + 14 * g(260, 99); A = np.stack([np.exp(3.2 * g(90, k)) for k in range(len(NOMBRES))]).astype(np.float32); A[CALLE] = 0; A = A ** 2; A /= A.sum(0)
    z, x = np.mgrid[:N, :N] * CELL; d = np.abs(x - z - 30) / 2 ** .5; f = np.clip((5 - d) / 2, 0, 1); A *= 1 - f; A[CALLE] = f; W = SimpleNamespace(cfg=Config(seed=semilla, size=(N - 1) * 2, suelos=suelos), n=N, H=H.astype(np.float32), road_d=d, road_w=np.full((N, N), 4.), log={}, mats={}); pide = A.copy()
    Q = np.stack([a[:-1, :-1].reshape(m, 32, m, 32).mean((1, 3)) for a in A]); F = np.stack([tapiz.franjas(a, m) for a in A], 1); a, dif, _ = tapiz.parentesco(NOMBRES); Q[CALLE] *= 10; S = tapiz.elige(Q.astype(np.float32), F.astype(np.float32), dif, suelos); W.roto = tapiz.reparte(A, S, NOMBRES, W)[1]
    W.surf = {k: (A[i] * 255 + .5).astype(np.uint8) for i, k in enumerate(NOMBRES)}; W.surf_keep = {k: tapiz.bits(S, i) for i, k in enumerate(NOMBRES)}; return W, pide


def trozos(r):
    p = 12; o = {}
    while p + 8 <= len(r): t = r[p:p + 4]; n, = struct.unpack_from(">I", r, p + 4); o[t] = r[p + 8:p + 8 + n]; p += 8 + n
    return o


def lee(d, T, K):
    """Los pesos tal como quedan en los ficheros: (suelo, téxel z, téxel x), y cuántos suelos lleva cada bloque."""
    P = np.zeros((K, T * 256, T * 256), np.float32); C = np.zeros((T * 4, T * 4), int)
    for i in range(T * T):
        r = (d / f".Data/S_{i}_layer.edds").read_bytes(); L = trozos((d / f".Data/S_{i}.ttile").read_bytes())[b"LRS2"]; p = 0; tz, tx = divmod(i, T)
        if r[84:88] == b"DX10": u = np.frombuffer(r[-256 * 256 * 4:], "<u4").reshape(256, 256); v = np.stack([u >> 5 * k & 31 for k in range(6)]) / 31; assert struct.unpack_from("<I", r, 128)[0] == 42
        else: v = np.frombuffer(r[-256 * 256 * 4:], np.uint8).reshape(256, 256, 4).transpose(2, 0, 1) / 255
        while p < len(L):
            g, n = struct.unpack_from("<IH", L, p); ids = np.frombuffer(L, "<u2", n, p + 6).astype(int) - 1; p += 6 + 2 * n; z, x = divmod(g, T * 4); C[z, x] = n; a = (slice(z % 4 * 64, z % 4 * 64 + 64), slice(x % 4 * 64, x % 4 * 64 + 64)); w = (slice(z * 64, z * 64 + 64), slice(x * 64, x * 64 + 64)); q = v[(slice(0, n - 1), *a)]; P[(ids[0], *w)] = 1 - q.sum(0)
            for k, j in enumerate(ids[1:]): P[(j, *w)] = q[k]
    return P, C


class Suelo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = tempfile.TemporaryDirectory(); cls.M = {}
        for n in (5, 7): W, p = mundo(n); d = Path(cls.t.name) / str(n); export.terrain(W, d, "S", lambda s: None); cls.M[n] = (W, p, d, *lee(d, 2, len(NOMBRES)))

    @classmethod
    def tearDownClass(cls): cls.t.cleanup()

    def test_ningun_corte_recto(self):
        for n, (W, *_) in self.M.items(): self.assertEqual([], tapiz.costuras(W), n); self.assertLess(W.roto, .5, n)

    def test_toda_esquina_tiene_un_suelo_comun(self):
        """Donde se juntan cuatro bloques no hay por dónde deshacer nada: hace falta un suelo de los cuatro, también con pocos por bloque."""
        for n in range(3, 8):
            for semilla in (3, 4): S = sum(k.astype(np.int64) << i for i, k in enumerate(mundo(n, semilla)[0].surf_keep.values())); self.assertEqual(0, int((S[:-1, :-1] & S[:-1, 1:] & S[1:, :-1] & S[1:, 1:] == 0).sum()), (n, semilla)); self.assertLessEqual(max(int(v).bit_count() for v in S.ravel()), n)

    def test_no_se_apunta_un_suelo_que_no_se_ve(self):
        for n, (W, p, d, P, C) in self.M.items(): self.assertTrue(np.array_equal(C, (P.reshape(len(P), 8, 64, 8, 64).max((2, 4)) > 1e-6).sum(0)), n)

    def test_las_matas_caben_en_lo_que_dibuja_el_motor(self):
        """Los bosques mezclados con hierba de otoño juntaban hasta 38 modelos de mata; el motor dibuja 32 a la vez."""
        otoño = ["Grass_01_aut", "Grass_02_aut", "ForestDeciduous_01_Base_aut", "ForestConiferous_01_Base_aut", "ForestPine_01_Base_aut", "ForestConiferous_02_aut", "Debris_Rock_01", "Dirt_01", "Pebbles_02"]
        self.assertEqual("Forest_Hojarasca", suelos.hojarasca({"Grass_01", "Grass_03"})); self.assertEqual("Forest_Hojarasca_aut", suelos.hojarasca(set(otoño))); self.assertEqual("Forest_Hojarasca_aut", suelos.hojarasca({"Grass_Seca"}))
        cuenta = lambda hoja: tapiz.matas(np.full((6, 6), (1 << len(otoño) + 1) - 1, np.int64), otoño + [hoja]); self.assertGreater(cuenta("Forest_Hojarasca").min(), 32); self.assertLessEqual(cuenta(suelos.hojarasca(set(otoño))).max(), 32)
        S = np.zeros((9, 9), np.int64); S[4, 4] = 1; m = tapiz.matas(S, ["Grass_01"]); self.assertEqual(25, int((m == len(suelos.modelos("Grass_01"))).sum()))          # dos bloques a cada lado

    def test_la_auditoria_ve_un_corte(self):
        """Quitarle a un bloque el suelo que más lleva, sin deshacerlo en el vecino, es justo el defecto de antes."""
        W, _ = mundo(7); q = max(W.surf, key=lambda k: W.surf[k][64:96, 96].astype(int).sum()); W.surf_keep[q][2, 2] = False; self.assertTrue(tapiz.costuras(W))

    def test_los_dos_lados_del_borde_guardan_lo_mismo(self):
        for n, (*_, P, C) in self.M.items():
            j = np.arange(64, P.shape[1], 64); d = np.concatenate([np.abs(P[:, j] - P[:, j - 1]).max(0).ravel(), np.abs(P[:, :, j] - P[:, :, j - 1]).max(0).ravel()]); self.assertLess((d > .1).mean(), 1e-3, n); self.assertLess(d.max(), .3, n)

    def test_caben_en_su_formato(self):
        for n, (_, _, d, P, C) in self.M.items():
            self.assertLessEqual(C.max(), n); self.assertGreaterEqual(C.min(), 1); self.assertEqual({5: 8, 7: 5}[n], struct.unpack_from("<H", trozos((d / "S.terr").read_bytes())[b"MATS"])[0]); self.assertGreaterEqual(P.min(), -1e-3); np.testing.assert_allclose(P.sum(0), 1, atol=1e-3)

    def test_el_pavimento_sale_intacto(self):
        for n, (W, _, _, P, _) in self.M.items():
            u = np.concatenate([32 * b + np.arange(64) * 32 / 63 for b in range(8)]) * CELL; z, x = np.meshgrid(u, u, indexing="ij"); d = np.abs(x - z - 30) / 2 ** .5; self.assertGreater(P[CALLE][d < 2].mean(), .97, n); self.assertEqual(0, (P[CALLE][d > 12] > .06).sum(), n)

    def test_lo_pintado_es_lo_pedido(self):
        """Deshacer los bordes cuesta poco más que lo que de todos modos no cabe, y con siete suelos se pierde menos que con cinco. Aquí hay trece revueltos en cada bloque, muchos más que en un mapa."""
        E = {}
        for n, (W, p, *_) in self.M.items():
            E[n] = float(np.abs(np.stack([W.surf[k] for k in NOMBRES]) / 255. - p).sum(0).mean() / 2); q = np.sort(np.stack([a[:-1, :-1].reshape(8, 32, 8, 32).mean((1, 3)) for a in p]), 0)[::-1]; self.assertLess(E[n], float(q[n:].sum(0).mean()) + .1, n)
        self.assertLess(E[7], .8 * E[5])

    def test_la_frontera_es_dibujo_y_no_degradado(self):
        """El dibujo no toca lo que ya era de un solo suelo, reparte lo demás a manchas y no se nota dónde empieza cada tesela."""
        W, _ = mundo(7); f = tapiz.detalle(NOMBRES, W.cfg); a = np.zeros((len(NOMBRES), 256, 256), np.float32); u = np.linspace(0, 1, 256, dtype=np.float32); a[0], a[8] = 1 - u, u; o = np.zeros((256, 256), np.float32); uno = o + 1; b = f(a, 0, 0, o, o, uno); np.testing.assert_allclose(b.sum(0), 1, atol=1e-5)
        np.testing.assert_allclose(b[:, :, :8], a[:, :, :8], atol=1e-5); self.assertGreater(((b[0] > .9) | (b[8] > .9)).mean(), 1.6 * ((a[0] > .9) | (a[8] > .9)).mean()); self.assertAlmostEqual(float(b[0].mean()), .5, delta=.08)
        m = np.full_like(a, 0); m[0], m[8] = .5, .5; i, d = f(m, 0, 0, o, o, uno), f(m, 1, 0, o, o, uno); np.testing.assert_allclose(i[:, :, -1], d[:, :, 0], atol=1e-3); np.testing.assert_allclose(f(m, 0, 0, o, o, o), m, atol=1e-6)

    def test_en_cuesta_se_estira_ladera_abajo(self):
        W, _ = mundo(7); f = tapiz.detalle(NOMBRES, W.cfg); m = np.zeros((len(NOMBRES), 256, 256), np.float32); m[0], m[9] = .5, .5; o = np.zeros((256, 256), np.float32); b = f(m, 0, 0, o, o + .8, o + 1)[9]; self.assertGreater(np.abs(np.diff(b, axis=1)).mean(), 1.5 * np.abs(np.diff(b, axis=0)).mean())

    def test_meter_un_suelo_en_un_bloque_lleno(self):
        """El remiendo de una acera entra sin dejar un corte, ni en su bloque ni en los de alrededor."""
        for n in (5, 7):
            W, _ = mundo(n); V = np.stack([W.surf_keep[k] for k in NOMBRES]); z, x = next((z, x) for z in range(1, 7) for x in range(1, 7) if not V[CALLE, z, x] and V[:, z, x].sum() == n); w = (slice(z * 32 + 10, z * 32 + 14), slice(x * 32 + 10, x * 32 + 14))
            otro = next(k for i, k in enumerate(NOMBRES) if not V[i, z, x] and i != CALLE); w2 = (slice(z * 32 + 18, z * 32 + 22), w[1])
            for k in NOMBRES: W.surf[k][w] = 255 if k == NOMBRES[CALLE] else 0; W.surf[k][w2] = 255 if k == otro else 0
            tapiz.recose(W, {(z, x): {NOMBRES[CALLE], otro}})
            for k, q in ((NOMBRES[CALLE], w), (otro, w2)): self.assertTrue(W.surf_keep[k][z, x]); self.assertGreater(W.surf[k][q].min(), 250)
            self.assertLess(max(abs(int(v) - 255) for v in np.unique(sum(W.surf[k].astype(int) for k in NOMBRES))), 8); self.assertLessEqual(sum(W.surf_keep[k][z, x] for k in NOMBRES), n); self.assertEqual([], tapiz.costuras(W))

    def test_misma_semilla_mismo_suelo(self):
        a, b = mundo(7)[0], mundo(7)[0]
        for k in NOMBRES: self.assertTrue(np.array_equal(a.surf[k], b.surf[k]))


if __name__ == "__main__": unittest.main()
