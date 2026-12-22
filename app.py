
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="Lab 4: U-Net Pedestrian Segmentation", layout="wide")

MODEL_PATH = Path("https://github.com/PumpkinEsc0bar/dl_lab4/releases/download/1.0/unet_pedestrian_best.keras")
SAMPLES_DIR = Path("sample_test_images")
METRICS_PATH = Path("artifacts/test_metrics.json")

def dice_coef(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(tf.cast(y_pred > 0.5, tf.float32), [-1])
    inter = tf.reduce_sum(y_true_f * y_pred_f)
    return (2.0 * inter + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)

def iou_coef(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(tf.cast(y_pred > 0.5, tf.float32), [-1])
    inter = tf.reduce_sum(y_true_f * y_pred_f)
    union = tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) - inter
    return (inter + smooth) / (union + smooth)

def bce_dice_loss(y_true, y_pred, smooth=1e-6):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    inter = tf.reduce_sum(y_true_f * y_pred_f)
    dice = (2.0 * inter + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)
    return tf.reduce_mean(bce) + (1.0 - dice)

@st.cache_resource
def load_segmentation_model():
    if not MODEL_PATH.exists():
        return None
    return tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            "bce_dice_loss": bce_dice_loss,
            "dice_coef": dice_coef,
            "iou_coef": iou_coef,
        },
        compile=False,
    )

def make_overlay(rgb_img: Image.Image, binary_mask: np.ndarray, alpha: float = 0.45) -> Image.Image:
    base = np.asarray(rgb_img.convert("RGB"), dtype=np.float32)
    color_mask = np.zeros_like(base)
    color_mask[:, :, 0] = 255.0  # Red highlight for pedestrians
    m = binary_mask[..., None].astype(np.float32)
    blended = np.where(m > 0, (1 - alpha) * base + alpha * color_mask, base)
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))

def compute_np_metrics(gt_bin: np.ndarray, pred_bin: np.ndarray):
    inter = np.logical_and(gt_bin, pred_bin).sum()
    union = np.logical_or(gt_bin, pred_bin).sum()
    dice = (2.0 * inter) / (gt_bin.sum() + pred_bin.sum() + 1e-6)
    iou = inter / (union + 1e-6)
    return float(dice), float(iou)

def to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

st.title("Lab 4: U-Net Binary Semantic Segmentation (Pedestrian vs. Background)")
st.caption("Encoder–decoder U-Net with skip connections trained on Penn-Fudan Pedestrian masks.")

if METRICS_PATH.exists():
    saved_metrics = json.loads(METRICS_PATH.read_text())
    c1, c2, c3 = st.columns(3)
    c1.metric("Held-out Test Dice", f"{saved_metrics.get('test_dice', 0):.4f}")
    c2.metric("Held-out Test IoU", f"{saved_metrics.get('test_iou', 0):.4f}")
    c3.metric("Input Resolution", f"{saved_metrics.get('img_size', [128, 128])}")

model = load_segmentation_model()
if model is None:
    st.error("Model checkpoint not found at `models/unet_pedestrian_best.keras`. Add it to the repo before deploying.")
    st.stop()

input_h, input_w = model.input_shape[1], model.input_shape[2]

with st.sidebar:
    st.header("Inference Settings")
    threshold = st.slider("Foreground Threshold", 0.10, 0.90, 0.50, 0.05)
    alpha = st.slider("Overlay Opacity", 0.10, 0.85, 0.45, 0.05)

    sample_files = sorted(
        [p for p in SAMPLES_DIR.glob("*.png") if not p.name.endswith("_gt.png")]
    ) if SAMPLES_DIR.exists() else []

    source_mode = st.radio("Image Source", ["Sample Test Images", "Upload Image"])
    gt_file = None
    selected_sample = None
    uploaded_file = None

    if source_mode == "Sample Test Images" and sample_files:
        selected_sample = st.selectbox("Choose a bundled test image", sample_files, format_func=lambda p: p.name)
    else:
        uploaded_file = st.file_uploader("Upload RGB image", type=["png", "jpg", "jpeg"])
        gt_file = st.file_uploader("Optional: Upload ground-truth mask", type=["png", "jpg", "jpeg"])

orig_img = None
gt_img = None

if source_mode == "Sample Test Images" and selected_sample is not None:
    orig_img = Image.open(selected_sample).convert("RGB")
    gt_candidate = selected_sample.with_name(selected_sample.stem + "_gt.png")
    if gt_candidate.exists():
        gt_img = Image.open(gt_candidate).convert("L")
elif uploaded_file is not None:
    orig_img = Image.open(uploaded_file).convert("RGB")
    if gt_file is not None:
        gt_img = Image.open(gt_file).convert("L")

if orig_img is None:
    st.info("Select a sample test image from the sidebar or upload your own RGB image to run segmentation.")
    st.stop()

orig_w, orig_h = orig_img.size
resized = orig_img.resize((input_w, input_h), Image.Resampling.BILINEAR)
x = np.asarray(resized, dtype=np.float32)[None, ...] / 255.0

prob_mask = model.predict(x, verbose=0)[0, ..., 0]
pred_bin_small = prob_mask >= threshold

pred_mask_img = Image.fromarray((pred_bin_small.astype(np.uint8) * 255)).resize(
    (orig_w, orig_h), Image.Resampling.NEAREST
)
pred_bin = np.asarray(pred_mask_img) > 127
overlay_img = make_overlay(orig_img, pred_bin, alpha=alpha)

col1, col2, col3 = st.columns(3)
col1.image(orig_img, caption="Original Image", use_container_width=True)
col2.image(pred_mask_img, caption=f"Predicted Mask (thr={threshold:.2f})", use_container_width=True)
col3.image(overlay_img, caption="Overlay (Pedestrian in Red)", use_container_width=True)

fg_pct = 100.0 * pred_bin.mean()
st.write(f"**Predicted Foreground Coverage:** {fg_pct:.2f}% of pixels")

if gt_img is not None:
    gt_bin = np.asarray(gt_img.resize((orig_w, orig_h), Image.Resampling.NEAREST)) > 127
    dice, iou = compute_np_metrics(gt_bin, pred_bin)
    m1, m2 = st.columns(2)
    m1.metric("Image Dice Score", f"{dice:.4f}")
    m2.metric("Image IoU", f"{iou:.4f}")

d1, d2 = st.columns(2)
d1.download_button("Download Binary Mask (PNG)", to_png_bytes(pred_mask_img), "pred_mask.png", "image/png")
d2.download_button("Download Overlay (PNG)", to_png_bytes(overlay_img), "pred_overlay.png", "image/png")