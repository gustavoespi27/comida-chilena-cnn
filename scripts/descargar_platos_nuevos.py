"""Descarga fotos de los platos nuevos y de comidas ajenas a dataset_ampliado/ (no se publica).

Mismo proceso que descargar_dataset.py, por clase y en paralelo. Las clases ya descargadas se saltan.

dataset_ampliado/platos/<clase>/*.jpg    platos chilenos nuevos
dataset_ampliado/ajenas/<tema>/*.jpg     comidas y cosas que la app debe rechazar
Cada carpeta lleva un fuentes.csv con el origen de cada foto.

Uso: python scripts/descargar_platos_nuevos.py [clase ...]
"""
import csv
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imagehash
import requests
from ddgs import DDGS
from PIL import Image

RAIZ = Path(__file__).resolve().parent.parent / "dataset_ampliado"
POR_PLATO, POR_AJENA, MIN_LADO, MAX_LADO = 90, 20, 200, 1024

PLATOS = {
    "alfajores": ["alfajores chilenos", "alfajor chileno manjar", "alfajores caseros chile", "alfajores de manjar chocolate chile"],
    "anticuchos": ["anticuchos chilenos", "anticucho chileno parrilla", "anticuchos fiestas patrias chile", "anticuchos de carne longaniza cebolla"],
    "arrollado_huaso": ["arrollado huaso", "arrollado huaso chileno", "arrollado de chancho chileno", "arrollado huaso con papas"],
    "barros_luco": ["barros luco sandwich", "barros luco chileno", "sanguche barros luco queso derretido", "chilean barros luco"],
    "calzones_rotos": ["calzones rotos chilenos", "calzones rotos receta", "calzones rotos azucar flor", "chilean calzones rotos"],
    "caldillo_de_congrio": ["caldillo de congrio", "caldillo de congrio chileno", "caldillo de congrio receta", "chilean conger eel soup"],
    "carbonada": ["carbonada chilena", "carbonada chilena receta", "carbonada chilena sopa plato", "chilean carbonada soup"],
    "ceviche": ["ceviche chileno", "ceviche de reineta chile", "ceviche chileno receta", "ceviche de salmon chileno"],
    "charquican": ["charquican chileno", "charquican con huevo frito", "charquican receta", "chilean charquican"],
    "choripan": ["choripan chileno", "choripan chileno pebre", "choripan longaniza marraqueta", "choripanes fiestas patrias chile"],
    "chorrillana": ["chorrillana chilena", "chorrillana valparaiso", "chorrillana papas fritas huevo carne", "chilean chorrillana"],
    "curanto": ["curanto chilote plato", "curanto en olla", "curanto chiloe", "pulmay chilote"],
    "empanada_de_queso": ["empanadas de queso fritas chilenas", "empanada frita de queso chile", "empanaditas de queso fritas chile", "empanada queso camaron frita chile"],
    "kuchen": ["kuchen chileno", "kuchen de nuez chile", "kuchen de frambuesa sur de chile", "kuchen de manzana chileno"],
    "leche_asada": ["leche asada chilena", "leche asada postre", "leche asada receta chile", "chilean leche asada"],
    "lomito": ["lomito italiano sandwich chileno", "sandwich lomito palta mayo tomate chile", "lomito completo chileno", "lomito fuente alemana chile"],
    "machas_a_la_parmesana": ["machas a la parmesana", "machas a la parmesana chilenas", "machas parmesana receta", "chilean razor clams parmesan"],
    "milcao": ["milcao chilote", "milcaos chiloe", "milcao de papa chicharron", "milcaos fritos chilotes"],
    "paila_marina": ["paila marina chilena", "paila marina greda", "paila marina receta", "chilean paila marina"],
    "pastel_de_jaiba": ["pastel de jaiba", "pastel de jaiba chileno", "chupe de jaiba chileno", "chilean crab pie pastel de jaiba"],
    "pebre": ["pebre chileno", "pebre chileno cilantro tomate", "pebre receta chile", "chilean pebre sauce"],
    "pisco_sour": ["pisco sour chileno", "pisco sour copa", "chilean pisco sour", "pisco sour limon de pica"],
    "porotos_con_riendas": ["porotos con riendas", "porotos con riendas chilenos", "porotos con riendas longaniza", "porotos con tallarines chile"],
    "porotos_granados": ["porotos granados", "porotos granados con mazamorra", "porotos granados chilenos receta", "porotos granados pilco"],
    "terremoto": ["terremoto trago chileno", "terremoto trago pipeño helado de piña", "terremoto chileno la piojera", "chilean terremoto drink"],
    "tomatican": ["tomatican chileno", "tomatican receta chile", "tomatican con choclo", "tomatican con huevo carne chile"],
}
AJENAS = {t.replace(" ", "_"): [t] for t in [
    "hamburguesa", "cheeseburger", "new york hot dog mustard", "corn dog", "pizza", "calzone pizza", "sushi", "ramen",
    "pho soup", "tacos mexicanos", "burrito", "quesadilla", "tamales mexicanos", "arepa venezolana", "pupusas",
    "spaghetti bolognese", "lasagna", "risotto", "paella", "tortilla española", "croissant", "pancakes", "waffles",
    "donuts", "chocolate cake", "cheesecake", "apple pie", "ice cream", "macarons", "fruit salad", "caesar salad",
    "greek salad", "fried rice", "pad thai", "curry", "samosa", "dumplings", "spring rolls", "falafel", "kebab",
    "shawarma", "fish and chips", "fried chicken", "french fries", "grilled steak", "roast chicken", "club sandwich",
    "grilled cheese sandwich", "bagel", "omelette", "scrambled eggs", "oatmeal bowl", "guacamole", "hummus",
    "mac and cheese", "shepherd's pie", "beef stew", "goulash", "minestrone soup", "tomato soup", "feijoada",
    "lomo saltado", "aji de gallina", "bandeja paisa", "flan", "creme brulee", "tiramisu", "margarita cocktail",
    "mojito", "glass of beer", "cup of coffee", "oysters", "grilled salmon", "lobster",
    "dog", "cat", "selfie face", "city street", "car", "living room", "forest", "beach", "laptop desk", "shoes",
    "text document page", "empty plate", "raw vegetables market", "supermarket shelf", "restaurant interior"]}
CABECERAS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36"}


def bajar(item):
    try:
        r = requests.get(item[0], headers=CABECERAS, timeout=8)
        r.raise_for_status()
        img = Image.open(io.BytesIO(r.content)).convert("RGB")
        if min(img.size) < MIN_LADO:
            return None
        img.thumbnail((MAX_LADO, MAX_LADO))
        return item, img, imagehash.phash(img)
    except Exception:
        return None


def clase(tipo, nombre, consultas, objetivo):
    carpeta = RAIZ / tipo / nombre
    if (carpeta / "fuentes.csv").exists():
        return
    urls = {}
    for c in consultas:
        for intento in range(4):
            try:
                for r in DDGS().images(c, max_results=100):
                    urls.setdefault(r["image"], r.get("url", ""))
                break
            except Exception:
                time.sleep(4 * (intento + 1))
    if not urls:
        print("SIN RESULTADOS", nombre, flush=True)
        return
    carpeta.mkdir(parents=True, exist_ok=True)
    vistos, filas = [], []
    with ThreadPoolExecutor(8) as ex:
        for r in ex.map(bajar, list(urls.items())[:objetivo * 2]):
            if r is None or len(filas) >= objetivo or any(r[2] - h <= 6 for h in vistos):
                continue
            vistos.append(r[2])
            archivo = f"{nombre}_{len(filas) + 1:04d}.jpg"
            r[1].save(carpeta / archivo, quality=90)
            filas.append([archivo, *r[0]])
    with open(carpeta / "fuentes.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["archivo", "url_imagen", "pagina_origen"], *filas])
    print(f"{tipo}/{nombre}: {len(urls)} URLs, {len(filas)} fotos", flush=True)


if __name__ == "__main__":
    pedidas = set(sys.argv[1:])
    tareas = [("platos", n, q, POR_PLATO) for n, q in PLATOS.items()] + \
             [("ajenas", n, q, POR_AJENA) for n, q in AJENAS.items()]
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(lambda t: clase(*t), [t for t in tareas if not pedidas or t[1] in pedidas]))
