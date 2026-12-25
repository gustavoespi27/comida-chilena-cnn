"""Pruebas de la app: python -m pytest tests -q"""
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent / "app"
sys.path.insert(0, str(APP))
from clasificador import FAMILIAS, Clasificador, preparar  # noqa: E402
from platos import FAMILIAS as TEXTOS_FAMILIA, PLATOS  # noqa: E402

EJEMPLOS = sorted((APP / "ejemplos").glob("*.jpg"))


@pytest.fixture(scope="session")
def modelo():
    return Clasificador()


def test_cada_plato_tiene_ficha(modelo):
    assert modelo.clases == sorted(modelo.clases)
    assert set(modelo.clases) == set(PLATOS)
    assert all({"nombre", "emoji", "descripcion", "frases", "dato"} <= set(p) for p in PLATOS.values())


@pytest.mark.parametrize("ruta", EJEMPLOS, ids=lambda r: r.stem)
def test_reconoce_los_ejemplos(modelo, ruta):
    r = modelo.analizar(Image.open(ruta))
    assert (modelo.clases[r.indice], r.estado) == (ruta.stem, "segura")


def test_cada_familia_tiene_textos_y_platos(modelo):
    assert set(FAMILIAS) == set(TEXTOS_FAMILIA)
    platos = [c for f in FAMILIAS.values() for c in f]
    assert len(platos) == len(set(platos)) and set(platos) <= set(modelo.clases)


@pytest.mark.parametrize("familia", FAMILIAS)
def test_responde_la_familia_si_no_distingue_el_tipo(modelo, familia):
    """Justo a medio camino entre dos tipos: debe decir la familia, no adivinar uno."""
    a, b = (modelo.clases.index(c) for c in FAMILIAS[familia][:2])
    z = np.full(len(modelo.clases) + 1, -20.0)
    z[[a, b]] = 5
    f = np.linalg.lstsq(modelo.pesos.astype(float), z - modelo.sesgo, rcond=1e-4)[0]
    r = modelo.decidir(f.astype(np.float32))
    assert (r.estado, r.familia) == ("familia", familia)


def test_la_regla_de_la_app_es_la_del_entrenamiento(modelo):
    """decidir() de la app y decidir() del entrenamiento deben dar lo mismo en las mismas fotos."""
    sys.path.insert(0, str(APP.parent / "scripts"))
    import entrenar_motor as E
    n = len(modelo.clases)
    E.PERMITIDAS[:] = [[i] for i in range(n + 1)] + [[modelo.clases.index(c) for c in v] for v in FAMILIAS.values()]
    rng = np.random.default_rng(0)
    f = modelo.referencia[rng.choice(len(modelo.referencia), 400, replace=False)] + rng.normal(0, .02, (400, 768))
    f = f.astype(np.float32)
    rs = [modelo.decidir(x) for x in f]
    p = np.stack([np.append(r.probabilidades, r.ajena) for r in rs])
    assert [r.estado for r in rs] == E.decidir(p, modelo.umbrales).tolist()
    assert len({r.estado for r in rs}) >= 3


def test_las_probabilidades_suman_uno(modelo):
    r = modelo.analizar(Image.open(EJEMPLOS[0]))
    assert r.probabilidades.sum() + r.ajena == pytest.approx(1, abs=1e-5)


@pytest.mark.parametrize("modo", ["L", "LA", "RGBA", "P", "CMYK", "1", "I;16", "F", "YCbCr"])
def test_acepta_cualquier_modo_de_color(modelo, modo):
    base = Image.open(EJEMPLOS[0]).convert("RGB").resize((300, 200))
    if modo in ("I;16", "F"):
        imagen = Image.fromarray(np.asarray(base.convert("L")).astype("uint16" if modo == "I;16" else "float32"))
    else:
        imagen = base.convert(modo)
    assert modelo.analizar(imagen).estado in ("segura", "dudosa", "ajena")


@pytest.mark.parametrize("medida", [(1, 1), (5000, 20), (20, 5000), (6000, 4500)])
def test_acepta_cualquier_medida(modelo, medida):
    assert np.isfinite(modelo.analizar(Image.new("RGB", medida, "gray")).probabilidades).all()


@pytest.mark.parametrize("color", ["black", "white", "red", "green", "gray"])
def test_un_color_liso_no_es_un_plato(modelo, color):
    assert modelo.analizar(Image.new("RGB", (500, 500), color)).estado == "ajena"


def test_el_ruido_no_es_un_plato(modelo):
    ruido = np.random.default_rng(0).integers(0, 256, (400, 400, 3), dtype=np.uint8)
    assert modelo.analizar(Image.fromarray(ruido)).estado == "ajena"


def test_respeta_la_rotacion_del_celular():
    imagen = Image.open(EJEMPLOS[0]).convert("RGB")
    exif = Image.Exif()
    exif[0x0112] = 6
    b = io.BytesIO()
    imagen.rotate(90, expand=True).save(b, "JPEG", exif=exif, quality=95)
    assert np.abs(preparar(Image.open(b)) - preparar(imagen)).mean() < 5


def test_es_repetible(modelo):
    a, b = (modelo.analizar(Image.open(EJEMPLOS[1])).probabilidades for _ in range(2))
    assert np.array_equal(a, b)


def abrir():
    at = AppTest.from_file(str(APP / "app.py"), default_timeout=60).run()
    assert not at.exception and not at.error
    return at


def test_portada_y_ejemplos():
    at = abrir()
    at.segmented_control[0].set_value("🍽️ Un ejemplo").run()
    for plato in [r.stem for r in EJEMPLOS]:
        at.pills[0].set_value(plato).run()
        assert not at.exception and not at.error
        assert PLATOS[plato]["nombre"] in " ".join(str(h.proto) for h in at.get("html")[-3:])


def subir(contenido, nombre):
    at = abrir()
    return at.file_uploader[0].upload(nombre, contenido, "image/jpeg").run()


def test_foto_ajena_no_sugiere_plato():
    b = io.BytesIO()
    Image.new("RGB", (400, 400), "blue").save(b, "JPEG")
    at = subir(b.getvalue(), "azul.jpg")
    assert not at.exception
    textos = " ".join(str(h.proto) for h in at.get("html"))
    assert "Esto no es de mi recetario" in textos and "Lo que creo" not in " ".join(m.value for m in at.markdown)


@pytest.mark.parametrize("familia", FAMILIAS)
def test_pantalla_de_familia(monkeypatch, familia):
    original = Clasificador.decidir

    def decidir(self, f):
        r = original(self, f)
        r.estado, r.familia = "familia", familia
        return r
    monkeypatch.setattr(Clasificador, "decidir", decidir)
    at = subir(EJEMPLOS[0].read_bytes(), "foto.jpg")
    assert not at.exception and not at.error
    assert TEXTOS_FAMILIA[familia]["titulo"] in " ".join(str(h.proto) for h in at.get("html"))


@pytest.mark.parametrize("contenido", [b"", b"no soy una foto", EJEMPLOS[0].read_bytes()[:3000]],
                         ids=["vacio", "texto", "cortada"])
def test_archivo_malo_da_mensaje_y_no_se_cae(contenido):
    at = subir(contenido, "mala.jpg")
    assert not at.exception and at.error
