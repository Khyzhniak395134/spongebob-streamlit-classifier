from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError

# Налаштування моделі з лабораторної роботи NN-HW-04-2026-Khyzhniak
MODEL_PATH = Path(__file__).parent / "characters_model.keras"
IMAGE_SIZE = (160, 160)
MAX_FILE_SIZE_MB = 10

CLASS_NAMES = [
    "mr_krabs",
    "patrick",
    "sandy",
    "spongebob",
    "squidward",
]
UKRAINIAN_NAMES = {
    "mr_krabs": "Містер Крабс",
    "patrick": "Патрік",
    "sandy": "Сенді",
    "spongebob": "Губка Боб",
    "squidward": "Сквідвард",
}

st.set_page_config(
    page_title="SpongeBob AI Classifier",
    page_icon="",
    layout="centered",
)


@st.cache_resource(show_spinner="Завантажується навчена модель...")
def load_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def prepare_image(image: Image.Image) -> np.ndarray:
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = ImageOps.fit(
        image,
        IMAGE_SIZE,
        method=Image.Resampling.BILINEAR,
        centering=(0.5, 0.5),
    )
    array = np.asarray(image, dtype=np.float32)
    return np.expand_dims(array, axis=0)  # Пікселі залишаються в діапазоні 0–255.


st.title("Розпізнавання персонажів SpongeBob")
st.caption("Власна донавчена модель TensorFlow / Keras 5 класів")

if not MODEL_PATH.exists():
    st.error(
        "File not found `characters_model.keras`. ")
    st.stop()

try:
    model = load_model()
except Exception as exc:
    st.error("Error.")
    with st.expander("Технічні подробиці"):
        st.code(str(exc))
    st.stop()

if model.output_shape[-1] != len(CLASS_NAMES):
    st.error(
        f"Модель повертає {model.output_shape[-1]} класів, "
        f"але в застосунку налаштовано {len(CLASS_NAMES)}. Перевір порядок класів."
    )
    st.stop()

uploaded_file = st.file_uploader(
    "Завантажте зображення персонажа",
    type=["jpg", "jpeg", "png", "webp"],
    help="Підтримуються JPG, JPEG, PNG та WEBP. Максимальний розмір — 10 МБ.",
)

col1, col2 = st.columns(2)
with col1:
    top_k = st.selectbox("Кількість результатів Top-K", [1, 2, 3, 4, 5], index=2)
with col2:
    confidence_threshold = st.slider(
        "Поріг упевненості", min_value=0, max_value=100, value=45, step=5
    ) / 100

if uploaded_file is not None:
    if uploaded_file.size > MAX_FILE_SIZE_MB * 1024 * 1024:
        st.error(f"Файл завеликий. Максимальний розмір — {MAX_FILE_SIZE_MB} МБ.")
        st.stop()

    try:
        original_image = Image.open(uploaded_file)
        original_image.verify()
        uploaded_file.seek(0)
        original_image = Image.open(uploaded_file)
        original_image = ImageOps.exif_transpose(original_image).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        st.error("Файл не є коректним зображенням або пошкоджений. Завантажте інший файл.")
        st.stop()

    st.image(original_image, caption="Завантажене зображення", use_container_width=True)

    try:
        batch = prepare_image(original_image)
        probabilities = model.predict(batch, verbose=0)[0]
        probabilities = np.asarray(probabilities, dtype=float)

        if probabilities.shape[0] != len(CLASS_NAMES) or not np.all(np.isfinite(probabilities)):
            st.error("Модель повернула некоректний результат.")
            st.stop()

        probabilities = np.clip(probabilities, 0, 1)
        total = probabilities.sum()
        if total <= 0:
            st.error("Не вдалося отримати коректні ймовірності.")
            st.stop()
        probabilities = probabilities / total

        ranked_indices = np.argsort(probabilities)[::-1]
        best_index = int(ranked_indices[0])
        best_probability = float(probabilities[best_index])
        best_class = CLASS_NAMES[best_index]
        best_name_uk = UKRAINIAN_NAMES[best_class]

        st.subheader("Результат розпізнавання")
        if best_probability >= confidence_threshold:
            st.success(f"Найімовірніше, це: **{best_name_uk}**")
        else:
            st.warning(
                f"Модель не впевнена у відповіді. Найкращий варіант — **{best_name_uk}**, "
                f"але його ймовірність нижча за встановлений поріг."
            )

        st.metric("Упевненість моделі", f"{best_probability * 100:.1f}%")
        st.subheader(f"Топ-{top_k} передбачень")
        for index in ranked_indices[:top_k]:
            class_name = CLASS_NAMES[int(index)]
            probability = float(probabilities[int(index)])
            st.write(f"**{UKRAINIAN_NAMES[class_name]}** — {probability * 100:.1f}%")
            st.progress(probability)

    except Exception as exc:
        st.error("Під час аналізу зображення сталася помилка.")
        with st.expander("Технічні подробиці"):
            st.code(str(exc))

st.divider()
st.caption("Навчальна робота · NN-HW-04-2026-Khyzhniak · TensorFlow / Keras + Streamlit")
