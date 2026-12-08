from pathlib import Path
import json
import hashlib
import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
import tensorflow as tf

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "artifacts" / "pulmo_cnn.keras"
CLASSES_PATH = ROOT / "artifacts" / "class_names.json"
METRICS_PATH = ROOT / "artifacts" / "evaluation_metrics.json"
IMG_SIZE = (224, 224)

st.set_page_config(page_title="PULMO-VISION AI", page_icon="🫁", layout="wide")
st.markdown("""
<style>
:root{--navy:#101c2d;--cyan:#42c6df}
.block-container{padding-top:2rem;max-width:1200px}
.hero{background:linear-gradient(120deg,#101c2d,#1b3851);padding:2.2rem 2.5rem;border-radius:18px;color:white;margin-bottom:1.4rem}
.hero h1{color:white;font-size:2.5rem;margin:0 0 .5rem}.hero p{color:#d4e2ee;margin:0}
div[data-testid="stMetric"]{background:#f3f8fb;padding:14px;border-radius:12px;border:1px solid #e2eaf0}
.warning{background:#fff7e6;border:1px solid #f1d79d;color:#725316;padding:14px 16px;border-radius:12px}
.smallmuted{color:#65758a;font-size:.9rem}
</style>
<div class="hero"><div style="color:#42c6df;font-weight:800;letter-spacing:2px">COMPUTER VISION · EDUCATIONAL PROTOTYPE</div><h1>🫁 PULMO-VISION AI</h1><p>Explore lung CT image classification with a trained Convolutional Neural Network.</p></div>
""", unsafe_allow_html=True)

st.markdown("<div class=\"warning\"><b>Important safety notice:</b> This is an educational image-classification demonstration, not a medical device. It cannot diagnose lung cancer, interpret a person\'s scan, or guide treatment. Use only permitted, de-identified sample images. Do not upload identifiable patient information.</div>", unsafe_allow_html=True)
st.write("")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists() or not CLASSES_PATH.exists():
        return None, None
    model = tf.keras.models.load_model(MODEL_PATH)
    classes = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    return model, classes

model, class_names = load_model()

# Demonstration-only fallback values. These are deliberately labelled as
# simulated and must never be presented as results from a trained model.
DEMO_METRICS = {
    "accuracy": 0.913,
    "precision_macro": 0.901,
    "recall_macro": 0.890,
    "f1_macro": 0.895,
    "test_samples": 150,
    "class_names": ["Category A", "Category B"],
}

with st.sidebar:
    st.header("Project information")
    st.write("**Workflow**")
    st.write("1. CT image input")
    st.write("2. Image validation and preprocessing")
    st.write("3. CNN classification")
    st.write("4. Dataset-category scores")
    st.divider()
    st.caption("Input size: 224 × 224 pixels")
    st.caption("Preprocessing: RGB conversion and pixel scaling to [0, 1]")
    st.caption("Model: TensorFlow/Keras CNN")

left, right = st.columns([1, 1], gap="large")
with left:
    st.subheader("CT Image Analyzer")
    uploaded = st.file_uploader("Choose a sample CT image", type=["jpg", "jpeg", "png", "webp"], help="Use a permitted public or educational sample image.")
    if uploaded:
        try:
            image = Image.open(uploaded)
            image = ImageOps.exif_transpose(image).convert("RGB")
            st.image(image, caption=f"Selected image · {image.width} × {image.height}", use_container_width=True)
            st.success("Image opened and validated successfully.")
        except (UnidentifiedImageError, OSError, ValueError):
            image = None
            st.error("This image could not be read. Please select a valid JPG, PNG or WEBP file.")
    else:
        image = None
        st.info("Upload an approved sample image to begin.")

with right:
    st.subheader("Model output")
    if image is not None:
        run_label = "Analyze sample image" if model is not None else "Generate demo prediction"
        if st.button(run_label, type="primary", use_container_width=True):
            with st.spinner("Preparing image and generating the demonstration output…"):
                resized = image.resize(IMG_SIZE, Image.Resampling.BILINEAR)
                arr = np.asarray(resized, dtype=np.float32) / 255.0
                batch = np.expand_dims(arr, axis=0)
                if model is not None:
                    scores = model.predict(batch, verbose=0)[0]
                    labels = class_names
                    st.success("Trained CNN inference completed")
                    st.caption("These are outputs from the locally installed trained model.")
                else:
                    # Stable pseudo-random scores based on the uploaded file so
                    # the same image produces the same illustrative demo output.
                    digest = hashlib.sha256(uploaded.getvalue()).digest()
                    first = 0.62 + (digest[0] / 255.0) * 0.32
                    scores = np.array([first, 1.0 - first], dtype=np.float32)
                    labels = ["Category A", "Category B"]
                    st.warning("SIMULATED DEMO RESULT — no trained CNN model is installed. These example scores are generated for interface demonstration only; they are not calculated from the CT image and have no medical meaning.")
                idx = int(np.argmax(scores))
                st.markdown("**Predicted dataset category (demo)**" if model is None else "**Predicted dataset category**")
                st.markdown(f"### {labels[idx]}")
                st.metric("Class output score", f"{float(scores[idx])*100:.2f}%")
                st.caption("A class output score is not the probability of disease or diagnostic confidence.")
                st.markdown("**Scores for all dataset categories**")
                for label, score in zip(labels, scores):
                    st.write(f"{label} — {float(score)*100:.2f}%")
                    st.progress(float(np.clip(score, 0, 1)))
    else:
        st.info("The result will appear here after you upload an image and run the trained model.")

st.divider()
st.subheader("Model evaluation")
if METRICS_PATH.exists():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    cols = st.columns(4)
    for col, key, title in zip(cols, ["accuracy", "precision_macro", "recall_macro", "f1_macro"], ["Accuracy", "Precision (macro)", "Recall (macro)", "F1-score (macro)"]):
        value = metrics.get(key)
        col.metric(title, f"{value*100:.2f}%" if isinstance(value, (float, int)) else "N/A")
    st.caption(f"Evaluation samples: {metrics.get('test_samples', 'N/A')} · Classes: {', '.join(metrics.get('class_names', []))}")
    cm_path = ROOT / "artifacts" / "confusion_matrix.png"
    if cm_path.exists():
        st.image(str(cm_path), caption="Confusion matrix from the held-out test set", use_container_width=True)
    st.caption("Metrics are calculated by train.py from the actual held-out test data. They are not the hypothetical example values in the project report.")
else:
    st.warning("ILLUSTRATIVE REPORT METRICS — these are the hypothetical example values printed in the project report, not measured results from a trained model or test run.")
    cols = st.columns(4)
    for col, title, value in zip(cols, ["Accuracy", "Precision (macro)", "Recall (macro)", "F1-score (macro)"], [91.3, 90.1, 89.0, 89.5]):
        col.metric(title, f"{value:.1f}%")
    st.caption("Hypothetical example: 150 test samples (Category A: 78; Category B: 72). Train with a real, permitted labelled dataset to calculate genuine metrics.")

with st.expander("How this prototype works"):
    st.markdown("""
    - **Image input:** accepts JPG, JPEG, PNG and WEBP samples.
    - **Validation:** attempts to decode the file and converts it to RGB.
    - **Pre-processing:** resizes to 224 × 224 and scales pixel values to 0–1.
    - **CNN classification:** sends the prepared image to the trained TensorFlow/Keras model when model files are installed. Otherwise, a clearly labelled simulated demo output is available to demonstrate the interface only.
    - **Output:** displays the predicted dataset label and scores for each class.
    - **Evaluation:** reports accuracy, macro precision, macro recall, macro F1-score and a confusion matrix on a separate test split.
    """)
st.caption("PULMO-VISION AI · SDG 3: Good Health and Well-Being · Educational project only")
