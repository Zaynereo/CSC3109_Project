"""
Streamlit inference app for aerial scene recognition.

Follows the CSC3109 deployment guide: train CNN -> Streamlit app -> Docker.
Run locally:   python -m streamlit run app/app.py
In Docker:     exposed on port 8501

The model is selectable in the UI; each is lazy-loaded and cached. No internet
is needed at runtime (models built with pretrained=False, own checkpoint loaded).
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import streamlit as st

# Make src/ importable (models.py lives there).
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from models import (  # noqa: E402
    CustomCNN, ResNet18Model, MobileNetV3Model, SwinTinyModel, EnsembleModel,
)

CLASSES = ["baseball_field", "basketball_court", "football_field", "tennis_court"]
NUM_CLASSES = 4
MODEL_NAMES = ["custom_cnn", "resnet18", "mobilenetv3", "swin_tiny", "ensemble"]
MODEL_DIR = ROOT / "model"
SAMPLES_DIR = ROOT / "app" / "samples"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

AVAILABLE = [n for n in MODEL_NAMES if (MODEL_DIR / f"{n}_best.pt").exists()]


def build_model(name):
    if name == "custom_cnn":
        return CustomCNN(NUM_CLASSES)
    if name == "resnet18":
        return ResNet18Model(NUM_CLASSES, pretrained=False)
    if name == "mobilenetv3":
        return MobileNetV3Model(NUM_CLASSES, pretrained=False)
    if name == "swin_tiny":
        return SwinTinyModel(NUM_CLASSES, pretrained=False)
    if name == "ensemble":
        return EnsembleModel(NUM_CLASSES, pretrained=False)
    raise ValueError(f"Unknown model: {name}")


def build_transforms(name):
    if name == "custom_cnn":
        return T.Compose([
            T.Resize(256), T.CenterCrop(256), T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
    return T.Compose([
        T.Resize(256), T.CenterCrop(224), T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


@st.cache_resource(show_spinner=False)
def load_model(name):
    model = build_model(name)
    model.load_state_dict(torch.load(MODEL_DIR / f"{name}_best.pt", map_location=DEVICE))
    return model.to(DEVICE).eval(), build_transforms(name)


def predict(image, name):
    model, tf = load_model(name)
    x = tf(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = F.softmax(model(x), dim=1).squeeze(0).cpu().tolist()
    return dict(sorted(zip(CLASSES, probs), key=lambda kv: kv[1], reverse=True))


st.set_page_config(page_title="Aerial Scene Classifier", page_icon="🛰️")
st.title("🛰️ Aerial Scene Classifier")
st.caption("Classify aerial images: baseball field / basketball court / football field / tennis court")

if not AVAILABLE:
    st.error(f"No model checkpoints found in {MODEL_DIR}. Train the models first.")
    st.stop()

model_name = st.selectbox(
    "Model", AVAILABLE,
    index=AVAILABLE.index("resnet18") if "resnet18" in AVAILABLE else 0,
)

if "image" not in st.session_state:
    st.session_state.image = None

upload = st.file_uploader("Upload an aerial image", type=["jpg", "jpeg", "png"])
if upload is not None:
    st.session_state.image = Image.open(upload).convert("RGB")

# Bundled samples so the demo works without the dataset.
if SAMPLES_DIR.is_dir():
    samples = sorted(SAMPLES_DIR.glob("*.jpg"))
    if samples:
        st.write("...or pick a bundled sample:")
        for col, sp in zip(st.columns(len(samples)), samples):
            with col:
                st.image(str(sp), use_container_width=True)
                if st.button(sp.stem, key=sp.name):
                    st.session_state.image = Image.open(sp).convert("RGB")

# Run prediction on the current image.
if st.session_state.image is not None:
    st.image(st.session_state.image, caption="Input image", use_container_width=True)
    with st.spinner("Classifying..."):
        probs = predict(st.session_state.image, model_name)
    top_class = next(iter(probs))
    st.subheader(f"Prediction: {top_class}  —  {probs[top_class] * 100:.2f}%")
    st.caption(f"Model: {model_name}")
    for cls, p in probs.items():
        st.progress(p, text=f"{cls}: {p * 100:.2f}%")
