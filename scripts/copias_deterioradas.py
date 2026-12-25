"""Copias deterioradas al azar de cada foto (como saldrían de un celular), para entrenar más robusto.

Se deterioran tanto los platos como lo ajeno: si no, el modelo asociaría "borroso" con una de las dos cosas.
Usa la GPU con el motor original (el comprimido de la app da casi lo mismo: coseno 0,9997).

Uso: python scripts/copias_deterioradas.py      -> dataset_ampliado/copias.npz
"""
import io
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from caracteristicas import RAIZ, fotos, preparar
from exportar_siglip2 import Motor

COPIAS = 3
SALIDA = RAIZ / "dataset_ampliado" / "copias.npz"


def deteriorar(i, r):
    i = ImageOps.contain(i, (640, 640))
    for paso in r.permutation(6)[:r.integers(1, 4)]:
        if paso == 0:
            i = ImageOps.contain(i, (400, 400)).filter(ImageFilter.GaussianBlur(r.uniform(1, 6)))
        elif paso == 1:
            i = ImageEnhance.Brightness(i).enhance(r.uniform(0.3, 1.9))
        elif paso == 2:
            i = i.rotate(int(r.choice([90, 180, 270])), expand=True) if r.random() < 0.4 \
                else i.rotate(r.uniform(-30, 30), resample=Image.BILINEAR)
        elif paso == 3:
            s = r.uniform(0.5, 0.9)
            x, y = r.uniform(0, 1 - s, 2)
            i = i.crop((int(x * i.width), int(y * i.height), int((x + s) * i.width), int((y + s) * i.height)))
        elif paso == 4:
            b = io.BytesIO()
            lado = int(r.integers(120, 320))
            ImageOps.contain(i, (lado, lado)).save(b, "JPEG", quality=int(r.integers(15, 60)))
            i = Image.open(b).convert("RGB")
        else:
            g = r.uniform([0.8, 0.85, 0.55], [1.3, 1.1, 1.2])
            i = Image.fromarray((np.asarray(i) * g).clip(0, 255).astype(np.uint8))
    if r.random() < 0.2:  # plato visto de lejos sobre una mesa
        s = r.uniform(1.3, 2)
        fondo = Image.new("RGB", (int(i.width * s), int(i.height * s)), tuple(int(v) for v in r.integers(30, 220, 3)))
        fondo.paste(i, (int(i.width * (s - 1) * r.random()), int(i.height * (s - 1) * r.random())))
        i = fondo
    return i


def una(ruta):
    clave = ruta.relative_to(RAIZ).as_posix()
    r = np.random.default_rng(zlib.crc32(clave.encode()))
    i = Image.open(ruta)
    i.draft("RGB", (1280, 1280))
    i = i.convert("RGB")
    return clave, np.concatenate([preparar(deteriorar(i, r)) for _ in range(COPIAS)]).astype(np.uint8)


def main():
    motor = Motor().eval().cuda()
    claves, partes = [], []
    if SALIDA.exists():  # solo se calculan las fotos nuevas
        z = np.load(SALIDA)
        claves, partes = z["rutas"].tolist(), [z["f"]]
    hechas = set(claves)
    rutas = [r for r, _, t in fotos() if t != "wikimedia" and r.relative_to(RAIZ).as_posix() not in hechas]
    with ThreadPoolExecutor(10) as ex, torch.inference_mode():
        for k in range(0, len(rutas), 200):
            lote = list(ex.map(una, rutas[k:k + 200]))
            x = np.concatenate([x for _, x in lote])
            f = [motor(torch.from_numpy(x[j:j + 100]).cuda().float()).cpu().numpy() for j in range(0, len(x), 100)]
            claves += [c for c, _ in lote]
            partes.append(np.concatenate(f).reshape(len(lote), COPIAS, -1))
            print(k + len(lote), "/", len(rutas), flush=True)
    np.savez(SALIDA, rutas=np.array(claves), f=np.concatenate(partes))


if __name__ == "__main__":
    main()
