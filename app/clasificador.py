"""Inferencia y detección de fotos ajenas al menú, sin depender de Streamlit.

El motor (SigLIP 2, congelado) resume la foto en 768 números. Encima, un clasificador
lineal entrenado con scripts/entrenar_motor.py reparte la probabilidad entre los platos
y una clase extra, "ajena" (otras comidas y cosas que no son comida).
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
LADO = 224


@dataclass
class Resultado:
    estado: str              # "segura", "dudosa" o "ajena"
    indice: int              # plato con mayor probabilidad
    confianza: float         # probabilidad de ese plato
    probabilidades: np.ndarray  # una por plato; suman 1 menos la probabilidad de ser ajena
    ajena: float             # probabilidad de no ser ningún plato del menú
    similitud: float         # coseno con la foto de entrenamiento más parecida
    vecino: str              # "clase/archivo.jpg" de esa foto
    clase_vecino: int


def preparar(imagen):
    # RGB -> 224 x 224 (bilineal) -> float32 de 0 a 255; el motor normaliza por dentro.
    imagen = ImageOps.exif_transpose(imagen)
    if imagen.mode in ("RGBA", "LA", "P"):  # la transparencia se ve blanca, no negra
        imagen = imagen.convert("RGBA")
        fondo = Image.new("RGBA", imagen.size, "white")
        imagen = Image.alpha_composite(fondo, imagen)
    imagen = imagen.convert("RGB").resize((LADO, LADO), Image.BILINEAR)
    return np.asarray(imagen, dtype=np.float32)[None, ...]


class Clasificador:
    def __init__(self, base=BASE_DIR):
        base = Path(base)
        self.clases = json.loads((base / "class_names.json").read_text(encoding="utf-8"))
        self.info = json.loads((base / "evaluacion.json").read_text(encoding="utf-8"))
        self.umbrales = self.info["umbrales"]

        opciones = ort.SessionOptions()
        opciones.enable_cpu_mem_arena = False  # menos memoria, para servidores chicos
        self.sesion = ort.InferenceSession(str(base / "motor_siglip2.onnx"), opciones,
                                           providers=["CPUExecutionProvider"])
        z = np.load(base / "clasificador_platos.npz")
        self.pesos, self.sesgo = z["pesos"], z["sesgo"]
        self.referencia = z["referencia"].astype(np.float32)
        self.etiquetas = z["etiquetas"].astype(int)
        self.archivos = [str(a) for a in z["archivos"]]
        if self.pesos.shape != (len(self.clases) + 1, self.referencia.shape[1]):
            raise ValueError("class_names.json y clasificador_platos.npz no coinciden: "
                             "ejecuta scripts/entrenar_motor.py.")

    def analizar(self, imagen):
        f = self.sesion.run(None, {"imagen": preparar(imagen)})[0][0]
        return self.decidir(f)

    def decidir(self, f):
        z = self.pesos @ f + self.sesgo
        p = np.exp(z - z.max())
        p /= p.sum()
        platos, ajena = p[:-1], float(p[-1])
        indice = int(platos.argmax())
        confianza = float(platos[indice])
        if ajena >= self.umbrales["ajena"]:
            estado = "ajena"
        elif confianza >= self.umbrales["segura"]:
            estado = "segura"
        else:
            estado = "dudosa"
        similitudes = self.referencia @ f
        j = int(similitudes.argmax())
        return Resultado(estado, indice, confianza, platos, ajena, float(similitudes[j]),
                         self.archivos[j], int(self.etiquetas[j]))
