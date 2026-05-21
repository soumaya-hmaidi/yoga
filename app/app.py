import streamlit as st
import numpy as np
import json
from pathlib import Path
from PIL import Image

st.set_page_config(page_title="Yoga Pose Classifier", page_icon="🧘", layout="centered")

MODEL_DIR = Path(__file__).parent.parent / "model"
MODEL_PATH = MODEL_DIR / "yoga_model.h5"
META_PATH  = MODEL_DIR / "metadata.json"

@st.cache_resource
def load_model_and_meta():
    import tensorflow as tf
    if not MODEL_PATH.exists():
        return None, None
    model = tf.keras.models.load_model(str(MODEL_PATH))
    with open(META_PATH) as f:
        meta = json.load(f)
    return model, meta

def preprocess_image(img, img_size=(224, 224)):
    img = img.convert("RGB").resize(img_size)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

st.title("🧘 Yoga Pose Classifier")
model, meta = load_model_and_meta()

if model is None:
    st.error("Modèle introuvable. Placez yoga_model.h5 dans le dossier model/")
    st.stop()

idx_to_class = meta["idx_to_class"]
img_size = tuple(meta["img_size"])

uploaded = st.file_uploader("Choisissez une image (JPG / PNG)", type=["jpg","jpeg","png"])

if uploaded:
    img = Image.open(uploaded)
    st.image(img, caption="Image uploadée", use_column_width=True)
    with st.spinner("Analyse en cours..."):
        x = preprocess_image(img, img_size)
        preds = model.predict(x, verbose=0)[0]
    top_idx = int(np.argmax(preds))
    top_class = idx_to_class[str(top_idx)]
    top_conf = float(preds[top_idx])
    st.subheader("Résultat")
    col1, col2 = st.columns(2)
    col1.metric("Pose détectée", top_class.upper())
    col2.metric("Confiance", f"{top_conf*100:.1f} %")
    for i, prob in enumerate(preds):
        label = idx_to_class[str(i)]
        st.progress(float(prob), text=f"{label}: {prob*100:.1f}%")
