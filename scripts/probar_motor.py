"""Pruebas de solidez del motor.

  python scripts/probar_motor.py divisiones   repite entrenamiento y prueba con 5 divisiones distintas
  python scripts/probar_motor.py celular      deteriora fotos apartadas: oscuras, movidas, giradas, etc.
"""
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

import entrenar_motor as E
from caracteristicas import RAIZ, de_imagen


def recorte(i, lado):
    w, h = i.size
    return i.crop((int(w * (1 - lado) / 2), int(h * (1 - lado) / 2), int(w * (1 + lado) / 2), int(h * (1 + lado) / 2)))


def jpeg(i, q):
    b = io.BytesIO()
    i.save(b, "JPEG", quality=q)
    return Image.open(b).convert("RGB")


def lejos(i):
    fondo = Image.new("RGB", (int(i.width * 1.8), int(i.height * 1.8)), (120, 95, 75))
    fondo.paste(i, (int(i.width * .4), int(i.height * .4)))
    return fondo


def calida(i):
    r, g, b = i.split()
    return Image.merge("RGB", (r.point(lambda v: min(255, int(v * 1.25))), g, b.point(lambda v: int(v * .6))))


DETERIOROS = {
    "original": lambda i: i,
    "oscura": lambda i: ImageEnhance.Brightness(i).enhance(0.35),
    "sobreexpuesta": lambda i: ImageEnhance.Brightness(i).enhance(1.8),
    "movida": lambda i: ImageOps.contain(i, (400, 400)).filter(ImageFilter.GaussianBlur(5)),
    "girada 25°": lambda i: i.rotate(25, resample=Image.BILINEAR),
    "girada 90°": lambda i: i.rotate(90, expand=True),
    "muy de cerca": lambda i: recorte(i, 0.5),
    "de lejos": lejos,
    "luz cálida": calida,
    "comprimida y chica": lambda i: jpeg(ImageOps.contain(i, (160, 160)), 25),
}


def divisiones():
    _, f, copias, y, nombre, tipo, grupo, clases = E.cargar()
    n, filas = len(clases), []

    def una(semilla):
        prueba = E.separar(y, nombre, tipo, grupo, semilla)
        d = ~prueba
        p, _ = E.fuera_de_pliegue(f[d], copias[d], y[d], grupo[d])
        u = E.umbrales(p, y[d])
        return E.resumen(E.entrenar(f[d], copias[d], y[d]).predict_proba(f[prueba]), y[prueba], u)
    filas = [una(s) for s in range(5)]
    return {k: [round(float(np.mean([r[k] for r in filas])), 4), round(float(min(r[k] for r in filas)), 4),
                round(float(max(r[k] for r in filas)), 4)] for k in filas[0]}


def celular(cuantas=130):
    rutas, f, copias, y, nombre, tipo, grupo, clases = E.cargar()
    n = len(clases)
    prueba = E.separar(y, nombre, tipo, grupo)
    d = ~prueba
    p, _ = E.fuera_de_pliegue(f[d], copias[d], y[d], grupo[d])
    u, m = E.umbrales(p, y[d]), E.entrenar(f[d], copias[d], y[d])
    ids = np.random.default_rng(0).permutation(np.where(prueba & (y < n))[0])[:cuantas]
    imagenes = [Image.open(rutas[i]).convert("RGB") for i in ids]
    salida = {}
    with ThreadPoolExecutor(5) as ex:
        for k, g in DETERIOROS.items():
            r = E.resumen(m.predict_proba(np.stack(list(ex.map(lambda i: de_imagen(g(i)), imagenes)))), y[ids], u) \
                if k != "original" else E.resumen(m.predict_proba(f[ids]), y[ids], u)
            salida[k] = {c: round(float(r[c]), 3) for c in
                         ("accuracy", "top3", "platos_segura", "platos_rechazados", "segura_y_equivocada")}
            print(k, salida[k], flush=True)
    return salida


if __name__ == "__main__":
    r = {"divisiones": divisiones, "celular": celular}[sys.argv[1]]()
    if sys.argv[1] == "divisiones":
        for k, v in r.items():
            print(k, "promedio/mín/máx", v)
    (RAIZ / "scripts" / f"prueba_{sys.argv[1]}.json").write_text(
        json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
