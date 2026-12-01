import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub


# Para que cargue el modelo 1 sola vez al entrar usamos st.cache_resource y optimizamos velocidad de conversion
@st.cache_resource
def load_model():
    return hub.load(
        "https://kaggle.com/models/google/arbitrary-image-stylization-v1/frameworks/TensorFlow1/variations/256/versions/1"
    )


styles = [
    {"title": "Anime", "file": "images/anime.webp"},
    {"title": "Barroco", "file": "images/baroque.webp"},
    {"title": "Sketch", "file": "images/charcoal-sketch.webp"},
    {"title": "Ilustración", "file": "images/illustration-1-result.webp"},
    {"title": "Line-Art", "file": "images/line-art.webp"},
    {"title": "Óleo", "file": "images/oil-painting.webp"},
    {"title": "Pop-Art", "file": "images/pop-art.webp"},
]

st.header("TRANSFORMA EL ESTILO DE TU IMAGEN")


image = st.file_uploader("Insertar imagen:", type=["jpg", "png", "webp"])
if image:
    st.image(image)  # Muestro la imagen cargada
    image_uploaded = Image.open(
        image
    )  # Abro la imagen cargada para procesarla con PIL y creo un objeto imagen


list_style = st.selectbox(
    "¿Qué estilos deseas aplicarle?",
    ["Anime", "Barroco", "Sketch", "Ilustración", "Line-Art", "Óleo", "Pop-Art"],
)
cols = st.columns(7)
for cols, style in zip(cols, styles):
    with cols:
        st.image(style["file"], caption=style["title"])


click = st.button("Convertir")

if click:
    st.text("Procesando...")

    for style in styles:
        if list_style == style["title"]:
            style_selected = Image.open(style["file"])

    # Convertimos las imagenes PIL en array de numeros porque es lo que entiende el modelo
    image_uploaded = np.array(image_uploaded)
    style_selected = np.array(style_selected)

    # Convertimos esos num a decimales, añadimos la dimension del batch y normalizamos valores a 0-1 (Rango RGB)
    image_uploaded = image_uploaded.astype(np.float32)[np.newaxis, ...] / 255
    style_selected = style_selected.astype(np.float32)[np.newaxis, ...] / 255

    # Redimensionamos la imagen 256x256

    style_selected = tf.image.resize(style_selected, (256, 256))

    # Cargamos el modelo
    hub_module = load_model()

    # Aplicamos estilo a la imagen y convertimos el tensor en un array numpy (.numpy())
    outputs = hub_module(tf.constant(image_uploaded), tf.constant(style_selected))
    stylized_image = outputs[
        0
    ].numpy()  # cogemos el primero (y unico) de la lista y covertimos el tensor en numpy

    # Mostramos la imagen con el nuevo estilo aplicado
    st.image(stylized_image)
