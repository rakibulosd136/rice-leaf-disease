"""[Person B] Streamlit app: rice leaf photo upload -> rog er naam + confidence + Grad-CAM.

Chalate:  streamlit run app/app.py --server.address 0.0.0.0
Phone theke: PC ar phone ek WiFi e rekhe  http://<PC-er-IP>:8501  e jao.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import pandas as pd
import streamlit as st
from PIL import Image

from src.config import CONF_THRESHOLD, EFFNET_MODEL_FILE, MODELS_DIR
from src.gradcam import gradcam_heatmap, overlay_heatmap
from src.predict import load_model_and_classes, predict_top_k, preprocess

try:
    from disease_info import get_info
except ImportError:  # Person A er branch merge hoyni
    def get_info(_name):
        return None

st.set_page_config(page_title="Rice Leaf Disease Detector", page_icon="🌾")
st.title("🌾 Rice Leaf Disease Detector")
st.caption("ধান পাতার রোগ নির্ণয় | Upload a photo of a rice leaf to check for disease.")


@st.cache_resource
def get_model():
    return load_model_and_classes()


if not (MODELS_DIR / EFFNET_MODEL_FILE).exists():
    st.error(f"Model file not found: models/{EFFNET_MODEL_FILE}. "
             "Colab e train kore `models/` folder e rakho (README dekho).")
    st.stop()

model, class_names = get_model()

st.write("Tip: take a clear, close photo of **one leaf** in good light.")
uploaded = st.file_uploader("Upload leaf photo (on a phone you can choose 'Take Photo')",
                            type=["jpg", "jpeg", "png"])

if uploaded is not None:
    pil_img = Image.open(uploaded)
    arr = preprocess(pil_img)
    preds = predict_top_k(model, class_names, arr, k=3)
    top_name, top_p = preds[0]
    info = get_info(top_name)
    display_name = info["display_name"] if info else top_name

    st.image(pil_img, caption="Your photo", use_container_width=True)

    if top_p < CONF_THRESHOLD:
        st.warning(f"Not sure ({top_p * 100:.0f}% confidence). Closest match: **{display_name}**. "
                   "Please take a clearer photo of a single rice leaf and try again. "
                   "If this is not a rice leaf, the result is meaningless.")
    elif info and info["is_healthy"]:
        st.success(f"Looks healthy ({top_p * 100:.0f}% confidence).")
    else:
        st.error(f"Detected: **{display_name}** ({top_p * 100:.0f}% confidence)")

    if info and not info["is_healthy"] and top_p >= CONF_THRESHOLD:
        st.subheader(display_name)
        if info["bangla_name"]:
            st.write(f"বাংলা নাম: {info['bangla_name']}")
        st.write(f"**Type:** {info['type']}")
        if info["pathogen"]:
            st.write(f"**Cause:** {info['pathogen']}")
        if info["symptoms"]:
            st.write(f"**Symptoms:** {info['symptoms']}")
        st.write(f"**What to do:** {info['management']}")
        if info["source"]:
            st.caption(f"Source: {info['source']}")

    st.subheader("Top predictions")
    df = pd.DataFrame({"Class": [p[0] for p in preds],
                       "Probability (%)": [round(p[1] * 100, 1) for p in preds]}).set_index("Class")
    st.bar_chart(df)

    with st.expander("Why did the model say this? (Grad-CAM)"):
        cam, _ = gradcam_heatmap(model, arr, class_index=class_names.index(top_name))
        st.image(overlay_heatmap(arr, cam), caption="Red/yellow = area the model focused on",
                 use_container_width=True)

st.divider()
st.caption("This is a student project. The result is a guide, not a final diagnosis. "
           "Confirm with an agriculture officer before using any pesticide.")
