"""Streamlit app: upload a leaf photo -> predicted plant disease.

Put the trained model (cnn.pth or resnet18.pth from the Colab notebook) in this folder.
Run locally:  streamlit run app.py
"""
import glob
import torch
import torch.nn as nn
import streamlit as st
from PIL import Image
from torchvision import transforms, models

st.set_page_config(page_title="Plant Leaf Disease Detector", page_icon="🌿")


def conv_block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))


@st.cache_resource
def load_model(path_or_file):
    saved = torch.load(path_or_file, map_location="cpu")
    classes = saved["classes"]
    if saved["model"] == "cnn":
        model = nn.Sequential(
            conv_block(3, 16), conv_block(16, 32), conv_block(32, 64),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, len(classes)))
    else:
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(saved["weights"])
    model.eval()
    return model, classes, saved["size"]


def predict(model, classes, size, image):
    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    with torch.no_grad():
        probs = torch.softmax(model(transform(image).unsqueeze(0)), dim=1)[0]
    top = probs.topk(min(3, len(classes)))
    return [(classes[i], p.item() * 100) for p, i in zip(top.values, top.indices)]


st.title("🌿 Plant Leaf Disease Detector")

# Step 1: find the trained model
files = glob.glob("*.pth")
if files:
    model_source = files[0]
else:
    model_source = st.file_uploader("Upload your trained model (.pth)", type=["pth"])
    if model_source is None:
        st.info("Add `cnn.pth` or `resnet18.pth` to this folder, or upload it above.")
        st.stop()
model, classes, size = load_model(model_source)

# Step 2: upload a leaf photo
photo = st.file_uploader("Upload a leaf photo", type=["jpg", "jpeg", "png"])
if photo:
    image = Image.open(photo).convert("RGB")
    st.image(image, width=300)
    results = predict(model, classes, size, image)
    name, conf = results[0]
    st.success(f"Prediction: **{name.replace('_', ' ').strip()}** ({conf:.1f}% confident)")
    st.write("Top predictions")
    for n, c in results:
        st.progress(int(c), text=f"{n}: {c:.1f}%")
