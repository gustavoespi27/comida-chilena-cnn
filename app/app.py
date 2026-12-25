import base64
from html import escape
from io import BytesIO

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from clasificador import (BASE_DIR, CONFIANZA_MINIMA, CONFIANZA_RESCATE, SIMILITUD_RESCATE,
                          Clasificador)
from platos import PLATOS

try:  # Fotos HEIC/HEIF de iPhone
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

# Cualquier formato que Pillow sepa abrir (JFIF es JPG con otra extensión).
FORMATOS = ["jpg", "jpeg", "jfif", "jpe", "pjpeg", "pjp", "png", "webp", "bmp",
            "gif", "tif", "tiff", "heic", "heif"]

st.set_page_config(page_title="Pebre · catador de comida chilena", page_icon="🌶️",
                   layout="wide", initial_sidebar_state="auto")

st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,800&display=swap');
h1, h2, h3, .pebre-titulo { font-family: 'Fraunces', Georgia, serif !important; }
.pebre-hero { padding: 1.2rem 1.5rem; border-radius: 18px; margin-bottom: 1rem;
  background: linear-gradient(120deg, #C8102E 0%, #E0592A 55%, #F2B705 100%); color: #FFF8EC; }
.pebre-hero h1 { color: #FFF8EC !important; margin: 0; font-size: 2.4rem; }
.pebre-hero p { margin: .3rem 0 0; font-size: 1.05rem; opacity: .95; }
.veredicto { border-radius: 16px; padding: 1.1rem 1.3rem; margin-bottom: .8rem; }
.veredicto .grande { font-family: 'Fraunces', Georgia, serif; font-size: 2rem; font-weight: 800; line-height: 1.1; }
.veredicto .frase { font-size: 1.1rem; margin-top: .35rem; }
.v-segura { background: #E8F4E4; border-left: 8px solid #2E7D32; }
.v-dudosa { background: #FFF3D6; border-left: 8px solid #E0A200; }
.v-ajena  { background: #FDE5E5; border-left: 8px solid #C8102E; }
.barra { display: flex; align-items: center; gap: .6rem; margin: .25rem 0; }
.barra .nom { width: 9.5rem; font-size: .95rem; }
.barra .fondo { flex: 1; background: #F1E4CC; border-radius: 99px; height: 14px; overflow: hidden; }
.barra .relleno { height: 100%; border-radius: 99px; background: #C8102E; }
.barra .val { width: 3.6rem; text-align: right; font-variant-numeric: tabular-nums; }
.medidor { position: relative; height: 18px; border-radius: 99px; margin: .4rem 0 .2rem; }
.medidor .marca { position: absolute; top: -5px; width: 4px; height: 28px; background: #2B1B12; border-radius: 2px; }
.medidor-leyenda { display: flex; justify-content: space-between; gap: .4rem; font-size: .8rem; opacity: .75; }
.galeria { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: .7rem; margin-top: .5rem; }
.galeria figure { margin: 0; background: #F6E7CF; border-radius: 14px; overflow: hidden; }
.galeria img { width: 100%; aspect-ratio: 4 / 3; object-fit: cover; display: block; }
.galeria figcaption { padding: .35rem .5rem; font-size: .9rem; font-weight: 600; }
[data-testid="stMain"] [data-testid="stImage"] img { max-height: 420px; object-fit: contain; }
/* Celular: todo en una columna, textos y márgenes más compactos */
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding: 1rem .8rem 3rem; }
  .pebre-hero { padding: .9rem 1rem; border-radius: 14px; }
  .pebre-hero h1 { font-size: 1.55rem; }
  .pebre-hero p { font-size: .92rem; }
  .veredicto { padding: .9rem 1rem; }
  .veredicto .grande { font-size: 1.55rem; }
  .veredicto .frase { font-size: 1rem; }
  .barra .nom { width: 7.6rem; font-size: .85rem; }
  .medidor-leyenda { font-size: .7rem; }
  .galeria { grid-template-columns: repeat(2, 1fr); gap: .5rem; }
  [data-testid="stMain"] [data-testid="stImage"] img { max-height: 240px; }
  /* El veredicto va antes que la foto: es lo primero que se quiere ver */
  .st-key-resultado [data-testid="stHorizontalBlock"] { flex-direction: column-reverse; }
}
</style>
""")


# Subir VERSION_MODELO cada vez que cambie clasificador.py: invalida la caché de Streamlit,
# que si no sigue usando el objeto creado con el código anterior.
VERSION_MODELO = 3


@st.cache_resource
def cargar_clasificador(version):
    return Clasificador()


try:
    modelo = cargar_clasificador(VERSION_MODELO)
except Exception as exc:
    st.error(f"No se pudo cargar el modelo o sus archivos: {exc}")
    st.stop()

clases = modelo.clases


def ficha(indice):
    return PLATOS[clases[indice]]


def miniatura(nombre):
    ruta = BASE_DIR / "miniaturas" / nombre
    return str(ruta) if ruta.exists() else None


@st.cache_data
def miniatura_base64(ruta, lado=320):
    imagen = Image.open(ruta).convert("RGB")
    imagen.thumbnail((lado, lado))
    buffer = BytesIO()
    imagen.save(buffer, format="JPEG", quality=80)
    return base64.b64encode(buffer.getvalue()).decode()


def galeria():
    tarjetas = "".join(
        f'<figure><img alt="{escape(PLATOS[c]["nombre"])}" '
        f'src="data:image/jpeg;base64,{miniatura_base64(str(BASE_DIR / "ejemplos" / f"{c}.jpg"))}">'
        f'<figcaption>{PLATOS[c]["emoji"]} {escape(PLATOS[c]["nombre"])}</figcaption></figure>'
        for c in clases)
    st.html(f'<div class="galeria">{tarjetas}</div>')


def barras(probabilidades, cuantas=3):
    orden = probabilidades.argsort()[::-1][:cuantas]
    filas = "".join(
        f'<div class="barra"><span class="nom">{ficha(i)["emoji"]} {escape(ficha(i)["nombre"])}</span>'
        f'<span class="fondo"><span class="relleno" style="width:{probabilidades[i]*100:.1f}%;display:block"></span></span>'
        f'<span class="val">{probabilidades[i]:.0%}</span></div>'
        for i in orden)
    st.html(filas)


def medidor(r):
    # La escala parte en 40 %: bajo eso casi nada se parece y la zona de duda se vería muy angosta.
    minimo = 0.40

    def pos(s):
        return min(max((s - minimo) / (1 - minimo), 0), 1) * 100

    rescate, rechazo = pos(SIMILITUD_RESCATE), pos(modelo.sim_rechazo)
    segura, valor = pos(modelo.sim_segura), pos(r.similitud)
    # Zona de rescate (60 % al umbral de rechazo), en naranja suave dentro del mismo degradado:
    # ahí la foto solo se acepta como dudosa si el modelo está muy seguro y la foto más
    # parecida es del mismo plato.
    st.html(f"""
    <div class="medidor" style="background: linear-gradient(90deg,
        #F4B6B6 0%, #F4B6B6 {rescate:.1f}%, #F8CC9C {rescate:.1f}%, #F8CC9C {rechazo:.1f}%,
        #FFE19A {rechazo:.1f}%, #FFE19A {segura:.1f}%, #B9DFB0 {segura:.1f}%, #B9DFB0 100%);">
      <span class="marca" style="left: calc({valor:.1f}% - 2px)"></span>
    </div>
    <div class="medidor-leyenda"><span>❌ no la conozco (bajo {modelo.sim_rechazo:.0%})</span>
      <span>🤔 dudo</span><span>✅ la conozco (sobre {modelo.sim_segura:.0%})</span></div>
    """)
    # Se calcula aquí (no con r.rescatada) para no depender de la versión cacheada del clasificador.
    rescatada = r.estado != "ajena" and r.similitud < modelo.sim_rechazo
    if rescatada:
        st.caption(f"🟧 Zona naranja ({SIMILITUD_RESCATE:.0%} a {modelo.sim_rechazo:.0%}): por parecido "
                   f"la descartaría, pero estoy {r.confianza:.0%} seguro y la foto más parecida "
                   f"también es {ficha(r.indice)['nombre'].lower()}, así que la doy como dudosa.")


def veredicto(r):
    plato = ficha(r.indice)
    if r.estado == "ajena":
        titulo = "Esto no es de mi recetario"
        frase = ("Esta foto no corresponde a mi dataset: no es ninguno de los 8 platos que conozco.")
    elif r.estado == "dudosa":
        titulo = f"¿{plato['emoji']} {escape(plato['nombre'])}?"
        motivo = ("no se parece mucho a las fotos con las que aprendí"
                  if r.similitud < modelo.sim_segura else "dudo entre varios platos")
        frase = f"Diría que es {escape(plato['nombre'].lower())}, pero {motivo}. Tómalo con pinzas."
    else:
        titulo = f"{plato['emoji']} {escape(plato['nombre'])}"
        frase = escape(plato["frases"][int(r.similitud * 1e6) % len(plato["frases"])])
    st.html(f'<div class="veredicto v-{r.estado}"><div class="grande">{titulo}</div>'
            f'<div class="frase">{frase}</div></div>')


# ---------- Barra lateral: lo que el catador conoce ----------
with st.sidebar:
    st.markdown("### 🌶️ Hola, soy Pebre")
    st.write("Probé **1.074 fotos** de comida chilena y aprendí a reconocer 8 platos. "
             "Si me muestras otra cosa, te lo voy a decir.")
    st.markdown("#### Los 8 platos que conozco")
    for clase in clases:
        p = PLATOS[clase]
        with st.expander(f"{p['emoji']} {p['nombre']}"):
            st.image(str(BASE_DIR / "ejemplos" / f"{clase}.jpg"), width="stretch")
            st.write(p["descripcion"])
            st.caption(f"Dato: {p['dato']}")
    st.markdown("#### Sobre el modelo")
    st.caption(f"MobileNetV2 con *fine-tuning* (NB05, sección 24), exportada a ONNX. "
               f"Accuracy en validación: {modelo.ood['accuracy_validacion']:.1%} (214 fotos). "
               f"Para detectar fotos ajenas comparo cada foto con las "
               f"{modelo.ood['referencias']} fotos de entrenamiento.")

# ---------- Encabezado ----------
st.html("""<div class="pebre-hero"><h1>🌶️ Pebre, catador de comida chilena</h1>
<p>Muéstrame un plato y te digo cuál es. Conozco 8: cazuela, chacarero, completo, empanada,
humitas, mote con huesillo, pastel de choclo y sopaipilla.</p></div>""")

origen = st.segmented_control("¿De dónde viene la foto?",
                              ["📁 Subir foto", "📷 Cámara", "🍽️ Un ejemplo"],
                              default="📁 Subir foto")
imagen = None
if origen == "📁 Subir foto":
    archivo = st.file_uploader("Foto del plato (JPG, PNG, JFIF, WEBP, HEIC…)", type=FORMATOS,
                               help="En el celular, este botón también deja sacar la foto con la cámara trasera.")
    if archivo is not None:
        try:
            imagen = Image.open(archivo)
            imagen.load()
        except (UnidentifiedImageError, OSError, ValueError):
            st.error("Eso no es una imagen que pueda abrir. Prueba con un JPG, PNG o WEBP.")
elif origen == "📷 Cámara":
    foto = st.camera_input("Saca una foto al plato")
    if foto is not None:
        imagen = Image.open(foto)
elif origen == "🍽️ Un ejemplo":
    st.caption("Fotos de validación: el modelo no las vio al entrenar.")
    elegido = st.pills("Elige un plato", clases, default=clases[0],
                       format_func=lambda c: f"{PLATOS[c]['emoji']} {PLATOS[c]['nombre']}")
    if elegido:
        imagen = Image.open(BASE_DIR / "ejemplos" / f"{elegido}.jpg")

if imagen is None:
    st.info("Sube una foto, saca una con la cámara o elige un ejemplo para empezar.")
    st.markdown("#### Los 8 platos que conozco")
    galeria()
    st.stop()

resultado = modelo.analizar(imagen)

bloque = st.container(key="resultado")
col_foto, col_resultado = bloque.columns([1, 1.2], gap="large")
with col_foto:
    st.image(imagen, caption="Tu foto", width="stretch")

with col_resultado:
    veredicto(resultado)

    if resultado.estado != "ajena":
        st.markdown("**Lo que creo, en probabilidades**")
        barras(resultado.probabilidades)
        if resultado.confianza < CONFIANZA_MINIMA:
            st.caption(f"Mi plato favorito no llega al {CONFIANZA_MINIMA:.0%}: estoy dividido.")
        p = ficha(resultado.indice)
        st.caption(f"**{p['nombre']}:** {p['descripcion']} {p['dato']}")

    st.markdown("**¿Se parece a lo que conozco?**")
    medidor(resultado)
    st.caption(f"Parecido con la foto de entrenamiento más cercana: {resultado.similitud:.0%}.")

EXPLICACION = (
    "Hago dos cosas con la misma red (MobileNetV2 del NB05):\n\n"
    "1. **Clasifico:** la capa final reparte la probabilidad entre los 8 platos. "
    "Esa probabilidad siempre suma 100 %, aunque la foto sea de un perro: por eso no basta.\n"
    "2. **Comparo:** antes de la capa final, la red resume la foto en 1.280 números. "
    "Busco la foto de entrenamiento con el resumen más parecido (similitud coseno, "
    "como un kNN con k = 1). Si ni la más parecida se acerca, la foto no es de mi dataset.\n\n"
    f"Los límites salen de las 214 fotos de validación: el {modelo.ood['cobertura_validacion']:.0%} "
    f"de ellas supera el {modelo.sim_rechazo:.0%} de parecido, y el "
    f"{modelo.ood['cobertura_segura']:.0%} supera el {modelo.sim_segura:.0%}. "
    f"Si una foto queda bajo el límite pero estoy al menos {CONFIANZA_RESCATE:.0%} seguro y la foto "
    f"más parecida es del mismo plato (con al menos {SIMILITUD_RESCATE:.0%} de parecido), "
    "la doy como dudosa en vez de descartarla: así no rechazo platos caseros reales.")

if resultado.estado == "ajena":
    # Sin pistas de plato: si no la conoce, no sugiere ninguno.
    with st.expander("🔎 ¿Por qué no la reconozco?"):
        st.markdown(EXPLICACION)
else:
    with st.expander("🔎 ¿Por qué lo creo?"):
        c1, c2 = st.columns([1, 2])
        with c1:
            ruta = miniatura(resultado.vecino)
            if ruta:
                st.image(ruta, caption=f"Foto de entrenamiento más parecida "
                                       f"({PLATOS[clases[resultado.clase_vecino]]['nombre']})",
                         width="stretch")
        with c2:
            st.markdown(EXPLICACION)
            tabla = pd.DataFrame({"Plato": [PLATOS[c]["nombre"] for c in clases],
                                  "Probabilidad": resultado.probabilidades})
            st.dataframe(tabla.sort_values("Probabilidad", ascending=False), hide_index=True,
                         width="stretch",
                         column_config={"Probabilidad": st.column_config.ProgressColumn(
                             format="percent", min_value=0.0, max_value=1.0)})

st.caption("Pebre se equivoca: aprendió de fotos de internet, con buena luz y buen emplatado. "
           "Con otras comidas parecidas (una hamburguesa, un ramen) a veces cree reconocer un "
           "plato chileno. Proyecto del curso Machine Learning 2026, INACAP.")
