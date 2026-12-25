"""Características de cada foto con el motor de la app (app/motor_siglip2.onnx), con caché en disco.

Se usa el mismo motor comprimido y el mismo preprocesamiento que la app, para que lo que se
mide aquí sea lo que se obtiene en producción.
"""
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "app"))
from clasificador import preparar  # noqa: E402

MOTOR = RAIZ / "app" / "motor_siglip2.onnx"
CACHE = RAIZ / "dataset_ampliado" / "caracteristicas.npz"
_sesion = None


def sesion():
    global _sesion
    if _sesion is None:
        o = ort.SessionOptions()
        o.intra_op_num_threads = 2
        _sesion = ort.InferenceSession(str(MOTOR), o, providers=["CPUExecutionProvider"])
    return _sesion


def de_imagen(imagen):
    return sesion().run(None, {"imagen": preparar(imagen)})[0][0]


def de_rutas(rutas):
    version = hashlib.md5(MOTOR.read_bytes()).hexdigest()
    guardadas = {}
    if CACHE.exists():
        z = np.load(CACHE)
        if str(z["motor"]) == version:
            guardadas = dict(zip(z["rutas"].tolist(), z["f"]))
    claves = [Path(r).relative_to(RAIZ).as_posix() for r in rutas]
    faltan = [(c, r) for c, r in zip(claves, rutas) if c not in guardadas]
    if faltan:
        with ThreadPoolExecutor(5) as ex:
            nuevas = ex.map(lambda x: de_imagen(Image.open(x[1])), faltan)
            guardadas |= {c: f for (c, _), f in zip(faltan, nuevas)}
        np.savez(CACHE, motor=version, rutas=np.array(list(guardadas)), f=np.stack(list(guardadas.values())))
    return np.stack([guardadas[c] for c in claves])


def fotos():
    """(ruta, clase, tipo) de los platos y de las fotos ajenas, sin los descartes manuales.

    Los sánguches y completos se etiquetaron a mano, uno por uno, en etiquetas_sandwiches.json:
    lo que no está ahí se descarta. "completo_?" es un completo de tipo indefinido (tipo "familia").
    """
    a_mano = json.loads((RAIZ / "scripts" / "etiquetas_sandwiches.json").read_text())
    carpetas = {"completo", "chacarero", "lomito", "barros_luco"}
    descartes = json.loads((RAIZ / "scripts" / "descartes_platos_nuevos.json").read_text())
    salida = [(r, r.parent.name, "plato") for r in sorted((RAIZ / "dataset_comida_chilena").glob("*/*.jpg"))
              if r.parent.name not in carpetas]
    salida += [(r, r.parent.name, "plato") for r in sorted((RAIZ / "dataset_ampliado/platos").glob("*/*.jpg"))
               if int(r.stem[-4:]) not in descartes[r.parent.name] and r.parent.name not in carpetas]
    for ruta, clase in a_mano.items():
        if clase == "ajena":
            salida.append((RAIZ / ruta, "sandwich_ajeno", "ajena"))
        else:
            salida.append((RAIZ / ruta, clase.removesuffix("_?"), "familia" if clase.endswith("_?") else "plato"))
    salida += [(r, r.parent.name, "ajena") for r in sorted((RAIZ / "dataset_ampliado/ajenas").glob("*/*.jpg"))]
    salida += [(r, "wm_" + r.stem.rsplit("_", 1)[0], "wikimedia")
               for r in sorted((RAIZ / "pruebas_ood").glob("*/*.jpg"))]
    return salida


if __name__ == "__main__":
    lista = fotos()
    print(len(lista), de_rutas([r for r, _, _ in lista]).shape)
