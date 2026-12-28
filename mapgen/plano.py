"""Plano general del mapa: relieve sombreado, suelos, agua, arbolado, edificios, vías y ferrocarril, con norte y escala."""
import csv
import json
import re
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as nd

from . import militar, suelos
from .core import CELL
from .solid import quad

VIA = {"asfalto": ((250, 214, 120), 7.5, 2), "tierra": ((236, 224, 200), 4.6, 1), "calle": ((240, 236, 226), 5., 1), "pista forestal": ((214, 196, 164), 4., 0), "sendero": ((196, 176, 146), 2.2, 0)}
CASA = {"vivienda": (150, 66, 48), "industrial": (84, 90, 112), "servicios": (176, 60, 92), "agrícola": (122, 78, 50), "anexo": (112, 92, 78)}

BANDO = {"US": (46, 84, 150), "URSS": (164, 40, 36), "FIA": (44, 112, 62), "civil": (128, 88, 44)}

OFICIAL = (("Conifer", (58, 60, 40)), ("Pine", (72, 62, 42)), ("Forest", (66, 62, 38)), ("Asphalt|Tarmac", (92, 92, 94)), ("Concrete|Cobble|Tile", (108, 106, 100)), ("Pebble|Gravel|Debris|Rock|Cliff", (98, 92, 82)), ("Sand|Beach", (128, 114, 84)), ("Snow", (180, 184, 190)), ("Wheat|Straw", (118, 100, 54)), ("Crop|Field|Dirt|Mud|Soil", (90, 72, 50)), ("Mountain|_aut|dry", (92, 86, 50)), ("", (70, 78, 40)))


def tinte(s):
    """Color medio del suelo visto desde el aire."""
    c = suelos.color(s) if s in suelos.PROPIOS else None; return c if c is not None else next(c for a, c in OFICIAL if re.search(a, s, re.I))


def rotula(I, Q, k, n):
    """Un rótulo por instalación militar, del color de su bando, sin que uno tape a otro."""
    f = cv2.FONT_HERSHEY_SIMPLEX; R = [(0, n - 90, 330, n), (n - 100, 0, n, 110)]
    for q in Q:
        s = q["tipo"].upper(); (w, h), _ = cv2.getTextSize(s, f, .5, 1); x, y = q["x"] * k, n - q["z"] * k; sitio = [(x - w / 2 - 6 + a, y + b) for b in (-44, 24, -68, 48, -92) for a in (0, -50, 50)]
        L = [(float(np.clip(a, 2, n - w - 14)), float(np.clip(b, 2, n - h - 12))) for a, b in sitio]; a, b = next((p for p in L if not any(p[0] < c[2] and p[0] + w + 12 > c[0] and p[1] < c[3] and p[1] + h + 10 > c[1] for c in R)), L[0]); R.append((a, b, a + w + 12, b + h + 10))
        cv2.rectangle(I, (int(a), int(b)), (int(a + w + 12), int(b + h + 10)), BANDO[q["bando"]], -1); cv2.rectangle(I, (int(a), int(b)), (int(a + w + 12), int(b + h + 10)), (250, 248, 240), 1); cv2.putText(I, s, (int(a + 6), int(b + h + 5)), f, .5, (255, 255, 255), 1, cv2.LINE_AA)
    B = list(dict.fromkeys(q["bando"] for q in Q)); x = 14
    for b in B: (w, _), _ = cv2.getTextSize(b, f, .56, 2); cv2.rectangle(I, (x, n - 108), (x + w + 16, n - 80), BANDO[b], -1); cv2.putText(I, b, (x + 8, n - 88), f, .56, (255, 255, 255), 2, cv2.LINE_AA); x += w + 24


def dibuja(W, n=2048):
    m = W.cfg.size; k = n / m; g = lambda A, o=cv2.INTER_LINEAR: cv2.warpAffine(np.asarray(A, np.float32), np.float32([[1 / (k * CELL), 0, 0], [0, 1 / (k * CELL), 0]]), (n, n), flags=o | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE); I = np.zeros((n, n, 3), np.float32); P = lambda p: np.rint(np.asarray(p, float) * k * 16).astype(np.int32); H = g(W.H)
    for s, A in W.surf.items():
        a = g(A)
        if a.max() > 1:
            c = np.array(tinte(s), np.float32); c = c.mean() + (c - c.mean()) * 1.25; I += a[..., None] / 255 * np.clip(c * 1.15 + 74, 0, 235)
    gz, gx = np.gradient(nd.gaussian_filter(H, .8), 1 / k); s = np.clip(1 - .85 * (gx + gz) / np.sqrt(1 + gx ** 2 + gz ** 2), .5, 1.4); I *= s[..., None]
    T = np.array([(q[1], q[2]) for q in W.items.get("Árboles", [])]); D = np.zeros((n, n), np.float32)
    if len(T): i = np.clip((T * k).astype(int), 0, n - 1); np.add.at(D, (i[:, 1], i[:, 0]), 1.); D = np.clip(cv2.GaussianBlur(D, (0, 0), 1.3) * 3.4, 0, .72); I = I * (1 - D[..., None]) + np.array([52, 74, 44], np.float32) * s[..., None] * D[..., None]
    a = np.clip(-H / 1.2 + .5, 0, 1)[..., None]; p = np.clip(-H / 26, 0, 1)[..., None]; I = I * (1 - a) + (np.array([112, 160, 184]) * (1 - p) + np.array([44, 88, 128]) * p) * a; w = (g(getattr(W, "agua_d", W.river_d)) < 5.) & (H > -.6); I[w] = (98, 148, 176); I = np.ascontiguousarray(np.clip(I, 0, 255).astype(np.uint8))
    cur = nd.gaussian_filter(H, 1.6); paso = 10 if cur.max() < 160 else 20; q = np.floor(cur / paso); e = ((q != np.roll(q, 1, 0)) | (q != np.roll(q, 1, 1))) & (H > 1); e[0] = e[:, 0] = False; I[e] = (I[e] * .84).astype(np.uint8)          # curvas de nivel
    for borde in (True, False):
        for L in sorted(W.roads, key=lambda l: -list(VIA).index(l.kind) if l.kind in VIA else 0):
            c, a_, b = VIA.get(L.kind, VIA["tierra"]); t = max(1, int(round(a_ * k)))
            if borde and b: cv2.polylines(I, [P(L.p)], False, (74, 66, 58), t + 2 * b, cv2.LINE_AA, 4)
            elif not borde: cv2.polylines(I, [P(L.p)], False, c, t, cv2.LINE_AA, 4)
    if getattr(W, "via", None): J = np.asarray(W.via["J"], float); cv2.polylines(I, [P(J)], False, (40, 40, 44), 3, cv2.LINE_AA, 4); [cv2.line(I, *(tuple(int(v) for v in P(J[i] + np.array([-d[1], d[0]]) * g_)) for g_ in (-5, 5)), (40, 40, 44), 1, cv2.LINE_AA, 4) for i, d in enumerate(np.diff(J, axis=0) / np.maximum(np.linalg.norm(np.diff(J, axis=0), axis=1), .1)[:, None])]
    for b in W.buildings: cv2.fillPoly(I, [P(quad(b["f"], .4))], CASA.get(b["type"], (130, 80, 60)), cv2.LINE_AA, 4)
    for q in W.pois:
        if q["kind"] in militar.PROPIOS and "F" in q: cv2.polylines(I, [P(q["F"]["mundo"])], True, (250, 248, 240), 5, cv2.LINE_AA, 4); cv2.polylines(I, [P(q["F"]["mundo"])], True, BANDO[q["F"]["bando"]], 3, cv2.LINE_AA, 4)
    I = np.ascontiguousarray(I[::-1]); f = cv2.FONT_HERSHEY_SIMPLEX; rotula(I, militar.inventario(W), k, n); u = 500 if m <= 4096 else 1000; x, y = 28, n - 34
    cv2.rectangle(I, (14, n - 74), (int(44 + u * k), n - 14), (246, 243, 236), -1); cv2.line(I, (x, y), (int(x + u * k), y), (30, 30, 30), 3); [cv2.line(I, (int(x + v * k), y - 7), (int(x + v * k), y + 7), (30, 30, 30), 2) for v in (0, u / 2, u)]; cv2.putText(I, f"{u} m", (x, y - 14), f, .62, (30, 30, 30), 2, cv2.LINE_AA)
    c = (n - 46, 58); cv2.circle(I, c, 34, (246, 243, 236), -1, cv2.LINE_AA); cv2.fillPoly(I, [np.array([(c[0], c[1] - 27), (c[0] - 9, c[1] + 8), (c[0], c[1] + 1), (c[0] + 9, c[1] + 8)])], (30, 30, 30), cv2.LINE_AA); cv2.putText(I, "N", (c[0] - 8, c[1] + 27), f, .6, (30, 30, 30), 2, cv2.LINE_AA)
    return I


def guarda(W, ruta, n=2048):
    cv2.imencode(".jpg", dibuja(W, n)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(ruta))


def registro(salida):
    """registro.csv (qué datos dan cada mapa) y lamina.jpg (vista aérea de todos) de una carpeta de salida. Se rehacen leyendo los informes."""
    from PIL import Image, ImageDraw, ImageFont
    I = sorted(((p.parent, json.loads(p.read_text("utf8"))) for p in Path(salida).glob("*/informe.json")), key=lambda t: t[0].name)
    if not I: return
    with open(Path(salida) / "registro.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";"); w.writerow(["mapa", "entorno", "variante", "semilla", "variacion", "lado_m", "fijado", "edificios", "km_de_via", "puentes", "piezas", "fallos", "orden"])
        for d, i in I:
            fj = " ".join(f"{k}={v}" for k, v in (i.get("fijado") or {}).items()); w.writerow([d.name, i["entorno"], i["variante"], i["semilla"], i.get("variacion", 0), i["lado_m"], fj, i.get("edificios"), i.get("km_de_via"), i.get("puentes"), i.get("auditoria", {}).get("piezas"), i.get("auditoria", {}).get("fallos"), i.get("orden", "")])
    P = [(d, i) for d, i in I if (d / "plano.jpg").exists()]; n = max(1, int(np.ceil(np.sqrt(len(P) * 1.2)))); L = 560; g = 16; t = 34; A = Image.new("RGB", (n * (L + g) + g, -(-len(P) // n) * (L + t + g) + g), (246, 243, 235)); q = ImageDraw.Draw(A)
    try: fu = ImageFont.truetype("segoeui.ttf", 21)
    except OSError: fu = ImageFont.load_default()
    for k, (d, i) in enumerate(P): x, y = g + k % n * (L + g), g + k // n * (L + t + g); q.text((x, y), f"{i['entorno']} · {i['variante']} · semilla {i['semilla']}", (40, 40, 40), fu); A.paste(Image.open(d / "plano.jpg").resize((L, L), Image.LANCZOS), (x, y + t))
    A.save(Path(salida) / "lamina.jpg", quality=90)
