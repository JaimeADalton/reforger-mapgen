"""Texturas del terreno en el contenedor .edds de Enfusion: capas RGBA, normales BC7 (modo 5) y superTextura BC7 (modo 6). Todo vectorizado."""
import struct

import numpy as np

_DX10 = lambda fmt: (b"DDS " + struct.pack("<7I", 124, 0x000A1007, 256, 256, 0x10000, 0, 9) + b"\0\0\0\0ENF1" + b"\0" * 36 + struct.pack("<2I4s5I", 32, 4, b"DX10", 0, 0, 0, 0, 0) + struct.pack("<5I", 0x00401008, 0, 0, 0, 0) + struct.pack("<5I", fmt, 3, 0, 1, 0))
_RGBA = b"DDS " + struct.pack("<7I", 124, 0x0002100F, 256, 256, 1024, 0, 1) + b"\0\0\0\0ENF1" + b"\0" * 36 + struct.pack("<8I", 32, 0x41, 0, 32, 0xFF0000, 0xFF00, 0xFF, 0xFF000000) + struct.pack("<5I", 0x1000, 0, 0, 0, 0)


def rgba(img):
    b = np.ascontiguousarray(img, np.uint8).tobytes(); return _RGBA + b"COPY" + struct.pack("<I", len(b)) + b


def capas(v):
    """Hasta seis pesos por téxel, de 0 a 31, en cinco bits cada uno: el formato de los bloques con seis o siete suelos."""
    u = np.zeros(v.shape[:2], "<u4")
    for i in range(v.shape[2]): u |= v[..., i].astype("<u4") << np.uint32(5 * i)
    b = u.tobytes(); return b"DDS " + struct.pack("<7I", 124, 0x00021007, *v.shape[:2], 0, 0, 1) + b"\0\0\0\0ENF1" + b"\0" * 36 + struct.pack("<2I4s5I", 32, 4, b"DX10", 0, 0, 0, 0, 0) + struct.pack("<5I", 0x1000, 0, 0, 0, 0) + struct.pack("<5I", 42, 3, 0, 1, 0) + b"COPY" + struct.pack("<I", len(b)) + b


def mips(img):
    """Cadena de nueve niveles, de 256 a 1 píxeles."""
    out = [img.astype(np.float32)]
    while out[-1].shape[0] > 1: a = out[-1]; out.append((a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) / 4)
    return out


def blocks(a):
    """(n,n,c) → (bloques,16,c); los niveles menores de 4 píxeles se repiten hasta llenar un bloque."""
    n = a.shape[0]
    if n < 4: a = np.repeat(np.repeat(a, 4 // n, 0), 4 // n, 1); n = 4
    c = a.shape[2]; return a.reshape(n // 4, 4, n // 4, 4, c).transpose(0, 2, 1, 3, 4).reshape(-1, 16, c)


def chain(img, enc, fmt):
    M = [enc(blocks(m)) for m in mips(img)][::-1]; return _DX10(fmt) + b"".join(b"COPY" + struct.pack("<I", len(m)) for m in M) + b"".join(M)


def normal(B):
    """BC7 modo 5 para las normales: x en alfa y z en verde, cada una con sus propios extremos y cuatro niveles.
    El azul lleva la vellosidad de la hierba del bloque. B: (bloques,16,3) en 0..255."""
    n = len(B); U = np.uint64; W2 = np.array([0, 21, 43, 64]) / 64.; V = []
    for c, k in ((1, 7), (0, 8)):
        v = B[..., c].astype(np.float64); top = (1 << k) - 1; wide = (lambda e: (e << 1) | (e >> 6)) if k == 7 else (lambda e: e); q0 = np.rint(v.min(1) / 255 * top).clip(0, top).astype(np.int64); q1 = np.rint(v.max(1) / 255 * top).clip(0, top).astype(np.int64)
        P = wide(q0)[:, None] + (wide(q1) - wide(q0))[:, None] * W2[None]; ix = np.abs(v[:, :, None] - P[:, None, :]).argmin(2); sw = ix[:, 0] >= 2; ix[sw] = 3 - ix[sw]; q0[sw], q1[sw] = q1[sw].copy(), q0[sw].copy(); V.append((q0.astype(U), q1.astype(U), ix.astype(U)))
    (g0, g1, gi), (a0, a1, ai) = V; z = np.rint(B[..., 2].mean(1) / 255 * 127).clip(0, 127).astype(U); lo = np.full(n, 1 << 5, U) | (g0 << U(22)) | (g1 << U(29)) | (z << U(36)) | (z << U(43)) | (a0 << U(50)) | ((a1 & U(63)) << U(58)); hi = a1 >> U(6); sh = 2
    for ix in (gi, ai):                                        # el primer índice de cada tabla lleva un bit implícito a cero
        hi |= ix[:, 0] << U(sh); sh += 1
        for t in range(1, 16): hi |= ix[:, t] << U(sh); sh += 2
    return np.c_[lo, hi].astype("<u8").tobytes()


W4 = np.array([0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64])


def bc7(B):
    """Modo 6: un solo par de extremos RGBA de 7 bits más uno compartido y 16 niveles. B: (bloques,16,3) en 0..255."""
    n = len(B); m = B.mean(1, keepdims=True); d = B - m; C = np.einsum("nij,nik->njk", d, d); v = np.ones((n, 3)) / 3 ** .5
    for _ in range(6): v = np.einsum("njk,nk->nj", C, v); v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    s = np.einsum("nij,nj->ni", d, v); e0, e1 = (m[:, 0] + v * s.min(1, keepdims=True)).clip(0, 255), (m[:, 0] + v * s.max(1, keepdims=True)).clip(0, 255)
    q = lambda e: ((np.rint((np.c_[e, np.full(n, 255.)] - 1) / 2)).clip(0, 127).astype(np.uint64), 1); (a, p0), (b, p1) = q(e0), q(e1); f = lambda x: (x.astype(np.float64) * 2 + 1)[:, :3]; E0, E1 = f(a), f(b); w = E1 - E0; t = (np.einsum("nij,nj->ni", B - E0[:, None], w) / np.maximum((w ** 2).sum(1), 1e-6)[:, None]).clip(0, 1) * 64; ix = np.abs(t[..., None] - W4).argmin(-1).astype(np.uint64)
    sw = ix[:, 0] >= 8; ix[sw] = 15 - ix[sw]; a[sw], b[sw] = b[sw].copy(), a[sw].copy()          # el primer índice lleva un bit implícito a cero
    lo = np.full(n, 1 << 6, np.uint64); sh = 7
    for c in range(4):
        for e in (a, b): lo |= (e[:, c] << np.uint64(sh)) if sh < 64 else 0; sh += 7
    lo |= np.uint64(1) << np.uint64(63); hi = np.full(n, 1, np.uint64); hi |= ix[:, 0] << np.uint64(1); k = 4
    for i in range(1, 16): hi |= ix[:, i] << np.uint64(k); k += 4
    return np.c_[lo, hi].astype("<u8").tobytes()
