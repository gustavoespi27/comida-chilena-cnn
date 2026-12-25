"""Exporta la parte visual de SigLIP 2 a ONNX, comprimida a 8 bits, para la app.

Se ejecuta una sola vez: el motor queda congelado y no cambia al agregar platos
(eso lo hace scripts/entrenar_motor.py). El modelo es de Google, con licencia Apache 2.0.

Uso: python scripts/exportar_siglip2.py      (requiere torch, transformers, onnx y onnxscript)
"""
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from PIL import Image
from transformers import AutoModel

MODELO = "google/siglip2-base-patch16-224"
RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "app" / "motor_siglip2.onnx"


class Motor(torch.nn.Module):
    """Mismo contrato de entrada que el NB07: [lote, 224, 224, 3], float32 de 0 a 255."""

    def __init__(self):
        super().__init__()
        self.vision = AutoModel.from_pretrained(MODELO, attn_implementation="eager").vision_model

    def forward(self, imagen):
        x = (imagen / 127.5 - 1.0).permute(0, 3, 1, 2)
        f = self.vision(pixel_values=x).pooler_output
        return f / f.norm(dim=-1, keepdim=True)


def guardar(modelo):
    """Guarda en 16 bits los pesos grandes que quedaron en 32, para no pasar los 100 MB de GitHub."""
    grafo, conversiones = modelo.graph, []
    for t in grafo.initializer:
        if t.data_type == onnx.TensorProto.FLOAT and np.prod(t.dims) > 100_000:
            nombre, corto = t.name, t.name + "_f16"
            t.CopyFrom(onnx.numpy_helper.from_array(onnx.numpy_helper.to_array(t).astype(np.float16), corto))
            conversiones.append(onnx.helper.make_node("Cast", [corto], [nombre], to=onnx.TensorProto.FLOAT))
    nodos = conversiones + list(grafo.node)
    del grafo.node[:]
    grafo.node.extend(nodos)
    onnx.save(modelo, str(SALIDA))


def main():
    motor = Motor().eval()
    ejemplo = torch.rand(1, 224, 224, 3) * 255
    with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
        completo = str(Path(tmp) / "completo.onnx")
        torch.onnx.export(motor, (ejemplo,), completo, input_names=["imagen"],
                          output_names=["caracteristicas"], dynamo=True, external_data=False,
                          opset_version=18)
        # Solo se comprimen los pesos. La cuantización dinámica (que también redondea las
        # activaciones) pesaba lo mismo y se alejaba más del original.
        q = MatMulNBitsQuantizer(completo, bits=8, block_size=64, is_symmetric=True, accuracy_level=4)
        q.process()
        guardar(q.model.model)
        foto = next((RAIZ / "dataset_comida_chilena" / "cazuela").glob("*.jpg"))
        imagen = Image.open(foto).convert("RGB").resize((224, 224), Image.BILINEAR)
        ejemplo = torch.from_numpy(np.asarray(imagen, dtype=np.float32)[None].copy())
        original = motor(ejemplo).numpy()
        for nombre, ruta in (("completo", completo), ("8 bits", str(SALIDA))):
            sesion = ort.InferenceSession(ruta, providers=["CPUExecutionProvider"])
            f = sesion.run(None, {"imagen": ejemplo.numpy()})[0]
            print(f"{nombre}: {Path(ruta).stat().st_size / 1e6:.0f} MB, "
                  f"coseno con PyTorch {np.sum(f * original):.4f}")
            del sesion


if __name__ == "__main__":
    main()
