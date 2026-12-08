"""PlantCare AI — Plant leaf disease detection, history and model evaluation.

Keep this file beside the trained cnn.pth or resnet18.pth checkpoint.
The checkpoint format expected by this app is the format used by the original
project: {"model": "cnn" | "resnet18", "classes": [...], "size": N,
"weights": state_dict}.
Run: streamlit run app.py
"""
from __future__ import annotations

import glob
import os
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models, transforms

st.set_page_config(
    page_title="PlantCare AI | Leaf Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- Styling -------------------------------------
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
      html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
      .stApp { background: #f6f9f5; }
      [data-testid="stHeader"] { background: rgba(246,249,245,.92); }
      .block-container { max-width: 1180px; padding-top: 1.7rem; padding-bottom: 3rem; }
      h1, h2, h3 { font-family: 'Manrope', sans-serif !important; color: #173b2b; }
      .hero { padding: 1.7rem 1.9rem; border-radius: 22px; color: white;
        background: linear-gradient(120deg,#123d2b 0%,#1d6844 60%,#5b9560 100%);
        margin-bottom: 1.35rem; box-shadow: 0 12px 35px rgba(20,70,43,.13); }
      .hero h1 { color: white !important; font-size: 2.25rem; margin: 0 0 .35rem 0; }
      .hero p { color: #e1f1e5; margin: 0; font-size: 1rem; }
      .eyebrow { color:#bce2c5; font-weight:700; text-transform:uppercase; letter-spacing:.12em; font-size:.72rem; }
      .metric-card { background:white; border:1px solid #e5eee5; border-radius:16px;
        padding:1rem 1.1rem; min-height:105px; box-shadow:0 3px 12px rgba(20,60,35,.035); }
      .metric-label { color:#647568; font-size:.82rem; margin-bottom:.35rem; }
      .metric-value { color:#17452f; font-family:'Manrope',sans-serif; font-size:1.55rem; font-weight:800; }
      .result-card { background:#e8f5eb; border:1px solid #cce8d2; padding:1.1rem 1.25rem;
        border-radius:16px; color:#17452f; }
      .muted { color:#647568; font-size:.9rem; }
      div.stButton > button[kind="primary"] { background:#236b43; border-color:#236b43; }
      div[data-testid="stFileUploader"] { background:white; border-radius:14px; }
      [data-testid="stSidebar"] { background:#edf4ed; }

      /* High-contrast text: fix pale Streamlit theme defaults on light surfaces. */
      :root { --text-color:#24352c; --secondary-text-color:#52645a; }
      .stApp, [data-testid="stAppViewContainer"],
      [data-testid="stMain"], [data-testid="stSidebar"] {
        color:#24352c !important;
      }
      [data-testid="stSidebar"] p,
      [data-testid="stSidebar"] label,
      [data-testid="stSidebar"] span,
      [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color:#34483c !important;
      }
      [data-testid="stMain"] p,
      [data-testid="stMain"] label,
      [data-testid="stMain"] [data-testid="stCaptionContainer"],
      [data-testid="stMain"] [data-testid="stMarkdownContainer"],
      [data-testid="stMain"] [data-testid="stRadio"] label,
      [data-testid="stMain"] [data-testid="stWidgetLabel"] {
        color:#34483c;
      }
      [data-testid="stMain"] h1,
      [data-testid="stMain"] h2,
      [data-testid="stMain"] h3,
      [data-testid="stSidebar"] h1,
      [data-testid="stSidebar"] h2,
      [data-testid="stSidebar"] h3 {
        color:#173b2b !important;
      }
      [data-testid="stCaptionContainer"] p,
      [data-testid="stImage"] p { color:#52645a !important; }
      [data-testid="stFileUploader"] section,
      [data-testid="stFileUploader"] small,
      [data-testid="stFileUploader"] label { color:#34483c !important; }
      input, textarea, [data-baseweb="select"] * { color:#24352c !important; }
      .stProgress [data-testid="stMarkdownContainer"] p { color:#34483c !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------- Model ---------------------------------------
def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


@st.cache_resource(show_spinner="Loading the trained model…")
def load_model(model_path: str):
    # weights_only=False is needed for checkpoints containing metadata; only load
    # a checkpoint you trust (for example, your own trained model).
    try:
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    except TypeError:  # compatibility with older PyTorch versions
        checkpoint = torch.load(model_path, map_location="cpu")

    classes = checkpoint["classes"]
    model_type = checkpoint["model"]
    if model_type == "cnn":
        model = nn.Sequential(
            conv_block(3, 16),
            conv_block(16, 32),
            conv_block(32, 64),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, len(classes)),
        )
    else:
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(classes))

    model.load_state_dict(checkpoint["weights"])
    model.eval()
    return model, list(classes), int(checkpoint["size"]), model_type


def image_transform(size: int):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def predict(model, classes, size: int, image: Image.Image):
    tensor = image_transform(size)(image.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
    values, indices = probabilities.topk(min(3, len(classes)))
    return [(classes[int(i)], float(v) * 100.0) for v, i in zip(values, indices)]


# ------------------------- Disease reference guide -------------------------
# Practical, general educational guidance. Always follow local agricultural
# extension advice and the product label for any approved plant-protection input.
DISEASE_GUIDE = {
    "tomato___target_spot": {
        "summary": "A fungal leaf disease that can cause brown, target-like spots and premature leaf drop.",
        "symptoms": "Small brown-to-dark lesions, sometimes with concentric rings; older leaves may yellow and drop.",
        "care": ["Remove badly affected leaves and dispose of them away from the crop.", "Avoid overhead irrigation and keep foliage dry where possible.", "Improve spacing and airflow; rotate away from tomato and related crops.", "If disease pressure is high, ask a local agricultural extension officer about locally registered fungicides and follow the label."],
    },
    "tomato___early_blight": {
        "summary": "A common fungal disease that typically starts on older leaves.",
        "symptoms": "Brown spots with concentric, target-like rings, often surrounded by yellowing tissue.",
        "care": ["Remove infected lower leaves and crop debris.", "Water at soil level and avoid working among wet plants.", "Use mulch and rotate crops where practical.", "Seek local guidance on registered fungicide options if symptoms continue to spread."],
    },
    "tomato___late_blight": {
        "summary": "A rapidly spreading disease favoured by cool, wet conditions; it can affect leaves, stems and fruit.",
        "symptoms": "Irregular water-soaked or dark lesions; white growth may appear on leaf undersides in humid conditions.",
        "care": ["Isolate/remove severely affected plant material promptly and do not compost diseased material.", "Avoid overhead watering and reduce prolonged leaf wetness.", "Check nearby plants because spread can be rapid.", "Contact local agricultural extension services promptly for diagnosis and approved control options."],
    },
    "tomato___bacterial_spot": {
        "summary": "A bacterial disease that produces dark lesions on leaves and may affect stems and fruit.",
        "symptoms": "Small dark, sometimes water-soaked spots; lesions may merge and leaves can become ragged.",
        "care": ["Avoid handling plants when wet and sanitize tools between plants.", "Remove badly affected plant debris and avoid saving seed from affected plants.", "Use clean seed/transplants and rotate crops.", "Ask an extension specialist about locally approved management; chemical control of bacterial diseases can be limited."],
    },
    "tomato___leaf_mold": {
        "summary": "A fungal disease commonly associated with high humidity and poor air circulation.",
        "symptoms": "Pale yellow patches on upper leaf surfaces with olive-green or grey mould underneath.",
        "care": ["Increase spacing and ventilation around plants.", "Reduce humidity and avoid wetting leaves during irrigation.", "Remove affected leaves and crop residues.", "Use resistant varieties where available and seek local advice if the disease persists."],
    },
    "tomato___septoria_leaf_spot": {
        "summary": "A fungal leaf-spot disease that often begins on lower leaves after warm, wet weather.",
        "symptoms": "Numerous small circular spots with pale centres and dark margins; tiny dark specks may be visible in lesions.",
        "care": ["Remove infected lower leaves and plant debris.", "Mulch soil to reduce soil splash and water at the base of plants.", "Rotate crops and avoid overcrowding.", "Ask local extension services about approved fungicide options when needed."],
    },
    "tomato___spider_mites_two_spotted_spider_mite": {
        "summary": "Spider mites are tiny pests that feed on leaf cells, often becoming worse in hot, dry conditions.",
        "symptoms": "Fine pale stippling, bronzing or webbing, commonly on leaf undersides.",
        "care": ["Inspect leaf undersides carefully to confirm mites.", "Reduce plant water stress and remove heavily infested leaves.", "Encourage beneficial predatory insects and avoid unnecessary broad-spectrum sprays.", "Ask a local specialist about suitable registered miticides if infestation is severe."],
    },
    "tomato___healthy": {
        "summary": "The model classified this image as a healthy tomato leaf.",
        "symptoms": "No disease pattern was identified by the model in this image.",
        "care": ["Continue regular monitoring, appropriate watering and balanced nutrition.", "Maintain good spacing and airflow.", "Inspect both sides of leaves regularly for early signs of pests or disease."],
    },
    "potato___early_blight": {
        "summary": "A fungal disease that commonly causes target-like lesions on older potato leaves.",
        "symptoms": "Dark brown spots with concentric rings and yellowing around lesions.",
        "care": ["Remove heavily affected foliage and crop debris.", "Avoid overhead irrigation and reduce leaf wetness.", "Rotate crops and maintain plant vigour.", "Seek local advice on registered fungicides if disease is spreading."],
    },
    "potato___late_blight": {
        "summary": "A destructive disease favoured by cool, humid conditions and capable of spreading quickly.",
        "symptoms": "Dark, water-soaked leaf lesions; pale growth may develop on the underside in humid weather.",
        "care": ["Remove and safely dispose of infected plant material.", "Avoid overhead irrigation and monitor nearby plants.", "Do not retain infected tubers for seed.", "Contact local agricultural extension services promptly for region-specific management."],
    },
    "potato___healthy": {
        "summary": "The model classified this image as a healthy potato leaf.",
        "symptoms": "No disease pattern was identified by the model in this image.",
        "care": ["Continue regular crop scouting and balanced crop care.", "Maintain good airflow and avoid prolonged leaf wetness.", "Use healthy seed tubers and monitor the crop throughout the season."],
    },
    "pepper,_bell___bacterial_spot": {
        "summary": "A bacterial disease that can affect pepper leaves, stems and fruit.",
        "symptoms": "Small dark or water-soaked leaf spots that may enlarge and cause leaf drop.",
        "care": ["Use clean transplants and avoid handling wet plants.", "Remove infected debris and sanitize tools.", "Rotate crops and avoid overhead irrigation.", "Ask local extension services about locally registered management options."],
    },
    "pepper,_bell___healthy": {
        "summary": "The model classified this image as a healthy bell pepper leaf.",
        "symptoms": "No disease pattern was identified by the model in this image.",
        "care": ["Continue regular monitoring and appropriate watering.", "Maintain airflow and inspect leaf undersides for pests.", "Remove crop debris at the end of the growing cycle."],
    },
}


def disease_info(class_name: str) -> dict[str, Any]:
    key = class_name.strip().lower().replace(" ", "_")
    if key in DISEASE_GUIDE:
        return DISEASE_GUIDE[key]
    # Avoid inventing a diagnosis-specific treatment for classes without a
    # reviewed entry. Show cautious general guidance instead.
    readable = class_name.replace("___", " — ").replace("_", " ").replace(",", "").strip()
    return {
        "summary": f"The model's class label is {readable}. This app does not have a reviewed, class-specific care guide for this label yet.",
        "symptoms": "Compare the leaf with a trusted local plant-disease reference. Similar symptoms can have different causes.",
        "care": ["Inspect several leaves and the whole plant before deciding on treatment.", "Remove fallen or clearly diseased plant debris where appropriate.", "Avoid overhead watering and improve airflow when possible.", "Confirm the diagnosis with a local agricultural extension officer before applying any pesticide or treatment."],
    }


# ----------------------------- Evaluation ----------------------------------
def safe_extract_test_zip(uploaded_zip, destination: str):
    """Extract image files only, rejecting paths that could escape destination."""
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    root = Path(destination).resolve()
    extracted = []
    with zipfile.ZipFile(uploaded_zip) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            posix = PurePosixPath(member.filename)
            if posix.is_absolute() or ".." in posix.parts:
                continue
            if Path(posix.name).suffix.lower() not in image_extensions:
                continue
            target = (root / Path(*posix.parts)).resolve()
            if root not in target.parents:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, open(target, "wb") as dst:
                dst.write(src.read())
            extracted.append(target)
    return extracted


def find_test_root(extracted_files: list[Path], temp_dir: str):
    """Find a directory whose immediate subdirectories are class folders."""
    candidates = [Path(temp_dir)]
    candidates += [p for p in Path(temp_dir).rglob("*") if p.is_dir()]
    for candidate in candidates:
        class_dirs = [p for p in candidate.iterdir() if p.is_dir()]
        matching = [p for p in class_dirs if p.name in st.session_state.get("model_classes", [])]
        if matching:
            return candidate
    return None


def calculate_metrics(model, classes, size: int, image_paths: list[Path], root: Path):
    class_to_idx = {name: i for i, name in enumerate(classes)}
    y_true, y_pred = [], []
    transform = image_transform(size)
    skipped = 0
    for path in image_paths:
        try:
            relative = path.relative_to(root)
            # Support root/class_name/image.jpg and root/test/class_name/image.jpg
            class_folder = relative.parts[-2] if len(relative.parts) >= 2 else ""
            if class_folder not in class_to_idx:
                skipped += 1
                continue
            with Image.open(path) as im:
                tensor = transform(ImageOps.exif_transpose(im).convert("RGB")).unsqueeze(0)
            with torch.inference_mode():
                pred = int(model(tensor).argmax(dim=1).item())
            y_true.append(class_to_idx[class_folder])
            y_pred.append(pred)
        except (OSError, UnidentifiedImageError, ValueError):
            skipped += 1
    if not y_true:
        return None

    n = len(classes)
    matrix = [[0 for _ in range(n)] for _ in range(n)]
    for actual, predicted in zip(y_true, y_pred):
        matrix[actual][predicted] += 1
    total = len(y_true)
    accuracy = sum(matrix[i][i] for i in range(n)) / total
    per_class = []
    for i, name in enumerate(classes):
        tp = matrix[i][i]
        fp = sum(matrix[row][i] for row in range(n) if row != i)
        fn = sum(matrix[i][col] for col in range(n) if col != i)
        support = sum(matrix[i])
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append((name, precision, recall, f1, support))
    macro_p = sum(x[1] for x in per_class) / n if n else 0.0
    macro_r = sum(x[2] for x in per_class) / n if n else 0.0
    macro_f = sum(x[3] for x in per_class) / n if n else 0.0
    weighted_p = sum(x[1] * x[4] for x in per_class) / total
    weighted_r = sum(x[2] * x[4] for x in per_class) / total
    weighted_f = sum(x[3] * x[4] for x in per_class) / total
    return {
        "accuracy": accuracy, "macro_precision": macro_p, "macro_recall": macro_r,
        "macro_f1": macro_f, "weighted_precision": weighted_p,
        "weighted_recall": weighted_r, "weighted_f1": weighted_f,
        "matrix": matrix, "per_class": per_class, "count": total, "skipped": skipped,
    }


# ----------------------------- Sidebar/model -------------------------------
st.sidebar.markdown("## 🌱 PlantCare AI")
st.sidebar.caption("Plant disease detection and model insights")
model_files = sorted(glob.glob("*.pth"))
selected_model = None
if model_files:
    selected_model = st.sidebar.selectbox("Trained model", model_files)
    st.sidebar.caption("Model checkpoint found in the app directory.")
else:
    uploaded_model = st.sidebar.file_uploader("Upload trained model (.pth)", type=["pth"], key="model_upload")
    if uploaded_model is not None:
        selected_model = uploaded_model
    else:
        st.sidebar.warning("Add cnn.pth or resnet18.pth beside app.py, or upload it here.")

if selected_model is None:
    st.markdown('<div class="hero"><div class="eyebrow">Smart crop health assistant</div><h1>PlantCare AI</h1><p>Upload a leaf image to explore a model-powered prediction.</p></div>', unsafe_allow_html=True)
    st.info("A trained .pth checkpoint is required to use the detector.")
    st.stop()

model, classes, image_size, model_type = load_model(selected_model)
st.session_state["model_classes"] = classes
st.sidebar.success(f"Loaded {model_type.upper()} · {len(classes)} classes")
st.sidebar.caption(f"Input size: {image_size} × {image_size}")

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# ----------------------------- Main header ---------------------------------
st.markdown(
    '<div class="hero"><div class="eyebrow">Smart crop health assistant</div>'
    '<h1>🌿 PlantCare AI</h1><p>Detect possible leaf diseases, understand the result, and track predictions.</p></div>',
    unsafe_allow_html=True,
)

page = st.radio(
    "Navigation",
    ["🔍 Disease detector", "📚 Disease guide", "🕘 Prediction history", "📊 Model evaluation"],
    horizontal=True,
    label_visibility="collapsed",
)
st.divider()

# ----------------------------- Detector ------------------------------------
if page == "🔍 Disease detector":
    left, right = st.columns([1.05, 0.95], gap="large")
    with left:
        st.subheader("Upload a leaf photo")
        photo = st.file_uploader("Choose a JPG or PNG image", type=["jpg", "jpeg", "png", "webp"], key="leaf_photo")
        st.caption("For best results, use a clear, well-lit image showing one leaf.")
        if photo is not None:
            try:
                image = ImageOps.exif_transpose(Image.open(photo)).convert("RGB")
                st.image(image, caption=photo.name, use_container_width=True)
            except (OSError, UnidentifiedImageError):
                st.error("This image could not be opened. Please upload a valid JPG or PNG.")
                image = None
        else:
            image = None

    with right:
        st.subheader("Diagnosis")
        if image is None:
            st.markdown('<div class="result-card"><b>Ready when you are</b><br><span class="muted">Your prediction and top-three results will appear here after you upload a leaf image.</span></div>', unsafe_allow_html=True)
        else:
            with st.spinner("Analyzing leaf image…"):
                results = predict(model, classes, image_size, image)
            predicted_name, confidence = results[0]
            readable_name = predicted_name.replace("___", " — ").replace("_", " ").replace(",", "").strip()
            st.markdown(
                f'<div class="result-card"><div class="muted">Most likely model class</div>'
                f'<h2 style="margin:.25rem 0;color:#17452f">{readable_name}</h2>'
                f'<div style="font-size:1.5rem;font-weight:800;color:#236b43">{confidence:.1f}% confidence</div></div>',
                unsafe_allow_html=True,
            )
            st.write("**Top predictions**")
            for label, score in results:
                st.progress(min(100, max(0, int(round(score)))), text=f"{label.replace('___', ' — ').replace('_', ' ')} · {score:.2f}%")

            # Avoid duplicate history rows on Streamlit reruns for the same file.
            history_key = f"{photo.name}:{photo.size}:{predicted_name}:{confidence:.5f}"
            if st.session_state.get("last_history_key") != history_key:
                st.session_state.prediction_history.insert(0, {
                    "image": photo.name,
                    "prediction": predicted_name,
                    "confidence": confidence,
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "top3": results,
                })
                st.session_state.last_history_key = history_key

            st.write("")
            st.subheader("What does this result mean?")
            info = disease_info(predicted_name)
            st.write(info["summary"])
            with st.expander("Symptoms to look for", expanded=True):
                st.write(info["symptoms"])
            with st.expander("Care, prevention and next steps", expanded=True):
                for item in info["care"]:
                    st.markdown(f"- {item}")
            st.caption("AI screening only — confidence is not a measure of overall model accuracy. Confirm important diagnoses with a qualified local agricultural expert before treatment.")

# ----------------------------- Disease guide -------------------------------
elif page == "📚 Disease guide":
    st.subheader("Disease reference guide")
    st.write("Choose a class known to this model. Guidance is educational and may not replace local diagnosis.")
    selected_class = st.selectbox("Disease class", classes, format_func=lambda x: x.replace("___", " — ").replace("_", " ").replace(",", ""))
    info = disease_info(selected_class)
    st.markdown(f"### {selected_class.replace('___', ' — ').replace('_', ' ').replace(',', '')}")
    st.write(info["summary"])
    st.markdown("**Common symptoms**")
    st.write(info["symptoms"])
    st.markdown("**Management and prevention**")
    for item in info["care"]:
        st.markdown(f"- {item}")
    st.info("Treatment depends on crop variety, region, weather and confirmed cause. Follow local agricultural extension guidance and all product-label instructions.")

# ----------------------------- History --------------------------------------
elif page == "🕘 Prediction history":
    st.subheader("Prediction history")
    history = st.session_state.prediction_history
    if not history:
        st.info("No predictions in this session yet. Upload a leaf photo in Disease detector to create your first record.")
    else:
        h1, h2 = st.columns([3, 1])
        h1.caption(f"{len(history)} prediction(s) in this browser session")
        if h2.button("Clear history", use_container_width=True):
            st.session_state.prediction_history = []
            st.session_state.pop("last_history_key", None)
            st.rerun()
        for item in history:
            with st.container(border=True):
                c1, c2 = st.columns([3, 1])
                c1.markdown(f"**{item['image']}**")
                c1.write(item["prediction"].replace("___", " — ").replace("_", " ").replace(",", ""))
                c1.caption(item["timestamp"])
                c2.metric("Confidence", f"{item['confidence']:.1f}%")
                with st.expander("View top predictions"):
                    for label, score in item["top3"]:
                        st.write(f"{label}: {score:.2f}%")
        st.caption("History is stored in Streamlit session state and may reset when the session ends or the app restarts. It is not a permanent database.")

# ----------------------------- Evaluation -----------------------------------
elif page == "📊 Model evaluation":
    st.subheader("Evaluate the trained model")
    st.write("Upload a ZIP of your held-out test set. The ZIP must contain one folder per class, with folder names matching the class names stored in the model checkpoint.")
    st.code("test_data.zip\n  Tomato___Early_blight/\n    image_001.jpg\n    image_002.jpg\n  Tomato___healthy/\n    image_003.jpg", language="text")
    st.caption("A wrapper folder is also fine. The app searches for matching class folders. Do not upload training images as the test set.")
    test_zip = st.file_uploader("Upload held-out test dataset (.zip)", type=["zip"], key="test_dataset")
    if test_zip is not None:
        run_eval = st.button("Run evaluation", type="primary")
        if run_eval:
            with st.spinner("Evaluating test images…"):
                try:
                    with tempfile.TemporaryDirectory() as temp_dir:
                        extracted = safe_extract_test_zip(test_zip, temp_dir)
                        root = find_test_root(extracted, temp_dir)
                        if root is None:
                            st.error("Could not find class folders matching this model's labels. Check the ZIP folder names.")
                        else:
                            metrics = calculate_metrics(model, classes, image_size, extracted, root)
                            if metrics is None:
                                st.error("No valid labelled images were found. Ensure images are inside class-named folders.")
                            else:
                                st.session_state["latest_evaluation"] = metrics
                except zipfile.BadZipFile:
                    st.error("The uploaded file is not a valid ZIP archive.")
                except Exception as exc:
                    st.error(f"Evaluation failed: {exc}")

    metrics = st.session_state.get("latest_evaluation")
    if metrics:
        st.success(f"Evaluation completed on {metrics['count']:,} labelled test images.")
        if metrics["skipped"]:
            st.warning(f"Skipped {metrics['skipped']} file(s) that were unsupported or outside matching class folders.")
        st.markdown("#### Overall performance")
        a, b, c, d = st.columns(4)
        a.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        b.metric("Macro precision", f"{metrics['macro_precision'] * 100:.2f}%")
        c.metric("Macro recall", f"{metrics['macro_recall'] * 100:.2f}%")
        d.metric("Macro F1-score", f"{metrics['macro_f1'] * 100:.2f}%")
        st.caption("Macro averages give each class equal weight. Weighted averages account for each class's number of test samples.")
        st.markdown("#### Weighted performance")
        w1, w2, w3 = st.columns(3)
        w1.metric("Weighted precision", f"{metrics['weighted_precision'] * 100:.2f}%")
        w2.metric("Weighted recall", f"{metrics['weighted_recall'] * 100:.2f}%")
        w3.metric("Weighted F1-score", f"{metrics['weighted_f1'] * 100:.2f}%")

        st.markdown("#### Per-class report")
        report_rows = []
        for name, precision, recall, f1, support in metrics["per_class"]:
            report_rows.append({
                "Class": name.replace("___", " — ").replace("_", " "),
                "Precision": round(precision * 100, 2),
                "Recall": round(recall * 100, 2),
                "F1-score": round(f1 * 100, 2),
                "Support": support,
            })
        st.dataframe(report_rows, use_container_width=True, hide_index=True)

        st.markdown("#### Confusion matrix")
        import pandas as pd
        matrix_df = pd.DataFrame(
            metrics["matrix"],
            index=[c.replace("___", " — ").replace("_", " ") for c in classes],
            columns=[c.replace("___", " — ").replace("_", " ") for c in classes],
        )
        st.dataframe(matrix_df, use_container_width=True)
        st.download_button(
            "Download per-class report (CSV)",
            data=pd.DataFrame(report_rows).to_csv(index=False).encode("utf-8"),
            file_name="plantcare_model_evaluation.csv",
            mime="text/csv",
        )
    else:
        st.info("Evaluation metrics will appear here after you upload and evaluate a labelled, held-out test dataset.")

st.markdown("---")
st.caption("PlantCare AI · Educational decision-support tool · Always verify suspected disease before treatment.")
