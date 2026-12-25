"""Descarga de Wikimedia Commons fotos que NO son de los 8 platos, para probar el rechazo.

Uso: python scripts/bajar_fotos_ajenas.py [carpeta] [fotos_por_tema]
Se puede repetir: salta los temas que ya están completos.
"""
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DESTINO = Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ / "pruebas_ood"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 6
TEMAS = {
    "no_comida": ["dog portrait", "cat", "mountain landscape", "city street", "car", "bicycle",
                  "laptop computer", "person portrait", "flower garden", "beach", "building facade",
                  "bird", "horse", "football match", "book cover", "chair furniture"],
    "otra_comida": ["pizza", "sushi", "hamburger", "ramen", "paella", "tacos", "salad bowl",
                    "pancakes", "chocolate cake", "spaghetti", "fried rice", "croissant", "ceviche",
                    "fruit bowl", "steak", "ice cream"],
}
CABECERAS = {"User-Agent": "ood-test-script/1.0 (educational)"}


def pedir(url):
    for intento in range(4):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=CABECERAS), timeout=30).read()
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(int(e.headers.get("Retry-After") or 10 * (intento + 1)))
    raise RuntimeError("demasiadas solicitudes")


for grupo, temas in TEMAS.items():
    carpeta = DESTINO / grupo
    carpeta.mkdir(parents=True, exist_ok=True)
    for tema in temas:
        base = tema.replace(" ", "_")
        k = len(list(carpeta.glob(f"{base}_*.jpg")))
        if k >= N:
            continue
        k = 0
        try:
            url = ("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode({
                "action": "query", "format": "json", "generator": "search", "gsrnamespace": 6,
                "gsrsearch": f"{tema} filetype:bitmap", "gsrlimit": N * 2, "prop": "imageinfo",
                "iiprop": "url|mime", "iiurlwidth": 500}))
            for espera in (5, 15, 30, 60):
                datos = json.loads(pedir(url))
                if "query" in datos:
                    break
                # Wikimedia avisa a veces del límite con un HTTP 200 y un error en el cuerpo.
                print("espera", tema, str(datos)[:120], flush=True)
                time.sleep(espera)
            paginas = sorted(datos.get("query", {}).get("pages", {}).values(), key=lambda p: p["index"])
            for p in paginas:
                info = p.get("imageinfo", [{}])[0]
                if k >= N or info.get("mime") not in ("image/jpeg", "image/png") or "thumburl" not in info:
                    continue
                (carpeta / f"{base}_{k}.jpg").write_bytes(pedir(info["thumburl"]))
                k += 1
                time.sleep(1)
        except Exception as e:
            print("fallo:", tema, e, flush=True)
        print(grupo, tema, k, flush=True)
