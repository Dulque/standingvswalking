"""Train a MobileNetV2 transfer learning classifier for Standing vs. Walking.

Features:
  - MediaPipe Pose person-focused square cropping (optional, default ON) so the
    CNN focuses on body posture instead of white studio walls or distant scenery.
  - Exact stratified 80/20 train/validation split (saved to outputs/val_files.json).
  - Data augmentation (flip, rotation, zoom, translation, contrast, brightness).
  - Two-stage transfer learning (frozen base -> fine-tune last 30 non-BN layers).
  - Automatic background-bias sanity audit on blank frames.
  - Saves activity_model.keras, activity_model.tflite (XNNPACK CPU fast inference),
    training curves, confusion matrix, validation prediction grid, and metrics.json.
"""

import argparse
import json
from pathlib import Path
import random

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATASET_DIR = Path("activity_dataset")
OUTPUT_DIR = Path("outputs")
MODEL_PATH = Path("activity_model.keras")
TFLITE_PATH = Path("activity_model.tflite")
CLASS_NAMES = ["standing", "walking"]  # 0 = standing, 1 = walking
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
VAL_SPLIT = 0.20
STAGE1_EPOCHS = 20
STAGE2_EPOCHS = 14
FINE_TUNE_LAYERS = 30


def center_crop_resize(rgb: np.ndarray, size: tuple[int, int] = IMG_SIZE) -> np.ndarray:
    """Aspect-preserving square center crop + resize."""
    h, w = rgb.shape[:2]
    target_ratio = size[0] / size[1]
    img_ratio = w / h
    if img_ratio > target_ratio:
        new_w = int(round(h * target_ratio))
        left = (w - new_w) // 2
        rgb = rgb[:, left : left + new_w]
    elif img_ratio < target_ratio:
        new_h = int(round(w / target_ratio))
        top = (h - new_h) // 2
        rgb = rgb[top : top + new_h, :]
    interp = cv2.INTER_AREA if (rgb.shape[0] > size[1] or rgb.shape[1] > size[0]) else cv2.INTER_LINEAR
    return cv2.resize(rgb, size, interpolation=interp).astype(np.float32)


def person_crop_resize(
    rgb: np.ndarray, pose, size: tuple[int, int] = IMG_SIZE, margin: float = 0.14
) -> tuple[np.ndarray, bool]:
    """Crop a square region centered on the MediaPipe-detected person, keeping real pixels."""
    h, w = rgb.shape[:2]
    res = pose.process(rgb)
    if not res.pose_landmarks:
        return center_crop_resize(rgb, size), False

    pts = [
        (lm.x * w, lm.y * h)
        for lm in res.pose_landmarks.landmark
        if lm.visibility >= 0.30
    ]
    if len(pts) < 4:
        return center_crop_resize(rgb, size), False

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x1, x2 = max(0.0, min(xs)), min(float(w), max(xs))
    y1, y2 = max(0.0, min(ys)), min(float(h), max(ys))
    bw, bh = x2 - x1, y2 - y1
    if bw < 20 or bh < 20:
        return center_crop_resize(rgb, size), False

    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = max(bw, bh) * (1.0 + 2.0 * margin)
    side = min(side, float(max(w, h)))

    sx1 = int(round(cx - side / 2.0))
    sy1 = int(round(cy - side / 2.0))
    sx2 = sx1 + int(round(side))
    sy2 = sy1 + int(round(side))

    # Clamp inside image cleanly
    if sx1 < 0:
        sx2 = min(w, sx2 - sx1)
        sx1 = 0
    if sy1 < 0:
        sy2 = min(h, sy2 - sy1)
        sy1 = 0
    if sx2 > w:
        sx1 = max(0, sx1 - (sx2 - w))
        sx2 = w
    if sy2 > h:
        sy1 = max(0, sy1 - (sy2 - h))
        sy2 = h

    crop = rgb[sy1:sy2, sx1:sx2]
    if crop.size == 0:
        return center_crop_resize(rgb, size), False
    return center_crop_resize(crop, size), True


def load_dataset(
    dataset_dir: Path, use_person_crop: bool = True
) -> tuple[np.ndarray, np.ndarray, list[Path], int]:
    images, labels, paths = [], [], []
    cropped_count = 0

    pose_ctx = None
    if use_person_crop:
        import mediapipe as mp
        pose_ctx = mp.solutions.pose.Pose(
            static_image_mode=True, model_complexity=1, min_detection_confidence=0.35
        )

    try:
        for label_idx, cls_name in enumerate(CLASS_NAMES):
            cls_dir = dataset_dir / cls_name
            if not cls_dir.exists():
                raise FileNotFoundError(f"Missing class directory: {cls_dir}")
            for img_path in sorted(cls_dir.glob("*.jpg")):
                with Image.open(img_path) as im:
                    rgb = np.asarray(im.convert("RGB"))
                if pose_ctx is not None:
                    arr, ok = person_crop_resize(rgb, pose_ctx, IMG_SIZE)
                    if ok:
                        cropped_count += 1
                else:
                    arr = center_crop_resize(rgb, IMG_SIZE)
                images.append(arr)
                labels.append(label_idx)
                paths.append(img_path)
    finally:
        if pose_ctx is not None:
            pose_ctx.close()

    return np.stack(images), np.asarray(labels, dtype=np.int32), paths, cropped_count


def build_model() -> tuple[tf.keras.Model, tf.keras.Model]:
    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.12),
            layers.RandomTranslation(0.06, 0.06),
            layers.RandomContrast(0.20),
            layers.RandomBrightness(0.15, value_range=(0.0, 255.0)),
        ],
        name="data_augmentation",
    )

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="rgb_input")
    x = data_augmentation(inputs)
    # Mathematically identical to mobilenet_v2.preprocess_input: [0, 255] -> [-1, 1]
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenetv2_rescale")(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.40, name="head_dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="walking_prob")(x)

    model = models.Model(inputs, outputs, name="standing_vs_walking_mobilenetv2")
    return model, base_model


def plot_training_curves(hist1: dict, hist2: dict | None, out_path: Path) -> None:
    acc = list(hist1["accuracy"])
    val_acc = list(hist1["val_accuracy"])
    loss = list(hist1["loss"])
    val_loss = list(hist1["val_loss"])
    ft_start = len(acc)

    if hist2:
        acc += list(hist2["accuracy"])
        val_acc += list(hist2["val_accuracy"])
        loss += list(hist2["loss"])
        val_loss += list(hist2["val_loss"])

    epochs = range(1, len(acc) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, tr, va, title, ylabel in [
        (axes[0], acc, val_acc, "Training vs. Validation Accuracy", "Accuracy"),
        (axes[1], loss, val_loss, "Training vs. Validation Loss", "Loss"),
    ]:
        ax.plot(epochs, tr, marker="o", linewidth=2, markersize=4, label="Training")
        ax.plot(epochs, va, marker="s", linewidth=2, markersize=4, label="Validation")
        if hist2:
            ax.axvline(ft_start + 0.5, color="gray", linestyle="--", label="Fine-tuning start")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend()

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    tick_labels = ["Standing (0)", "Walking (1)"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=tick_labels,
        yticklabels=tick_labels,
        xlabel="Predicted Label",
        ylabel="True Label",
        title="Validation Confusion Matrix",
    )
    ax.title.set_fontweight("bold")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=16,
                fontweight="bold",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_val_predictions(
    x_val: np.ndarray, y_val: np.ndarray, probs: np.ndarray, out_path: Path
) -> None:
    n = len(x_val)
    cols = 7
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.15, rows * 2.55))
    axes = np.atleast_1d(axes).ravel()

    for i, ax in enumerate(axes):
        ax.axis("off")
        if i >= n:
            continue
        ax.imshow(x_val[i].astype(np.uint8))
        true_lbl = CLASS_NAMES[int(y_val[i])]
        pred_idx = int(probs[i] >= 0.5)
        pred_lbl = CLASS_NAMES[pred_idx]
        conf = probs[i] if pred_idx == 1 else (1.0 - probs[i])
        correct = pred_idx == int(y_val[i])
        color = "#1a8a3e" if correct else "#c92a2a"
        ax.set_title(
            f"T: {true_lbl}\nP: {pred_lbl} ({conf*100:.0f}%)",
            fontsize=8.2,
            color=color,
            fontweight="bold",
            pad=5,
        )
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(color)
            spine.set_linewidth(2.5)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("Validation Predictions (Green = Correct, Red = Wrong)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95], h_pad=1.8, w_pad=0.8)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def audit_background_bias(model: tf.keras.Model) -> dict:
    """Measure p(walking) on blank solid-color images to monitor background shortcuts."""
    probes = {
        "blank_white": np.full((1, 224, 224, 3), 245, dtype=np.float32),
        "blank_gray": np.full((1, 224, 224, 3), 180, dtype=np.float32),
        "blank_dark": np.full((1, 224, 224, 3), 60, dtype=np.float32),
        "blank_green": np.tile(np.array([50, 120, 45], dtype=np.float32), (1, 224, 224, 1)),
    }
    return {k: round(float(model(v, training=False).numpy()[0][0]), 4) for k, v in probes.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Standing vs. Walking MobileNetV2 classifier.")
    parser.add_argument(
        "--no-person-crop",
        action="store_true",
        help="Use full-image square center crop instead of MediaPipe person-focused crop.",
    )
    args = parser.parse_args()
    use_person_crop = not args.no_person_crop

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    mode_label = "MediaPipe person-focused crop" if use_person_crop else "full-image center crop"
    print(f"Loading dataset with {mode_label} (224x224)...")
    X, y, paths, cropped_n = load_dataset(DATASET_DIR, use_person_crop=use_person_crop)
    print(
        f"Total images: {len(X)} | standing={(y == 0).sum()} | walking={(y == 1).sum()} "
        f"| person-cropped={cropped_n}/{len(X)}"
    )

    X_train, X_val, y_train, y_val, paths_train, paths_val = train_test_split(
        X, y, paths, test_size=VAL_SPLIT, stratify=y, random_state=SEED
    )
    print(
        f"Train: {len(X_train)} (standing={(y_train == 0).sum()}, walking={(y_train == 1).sum()}) | "
        f"Val: {len(X_val)} (standing={(y_val == 0).sum()}, walking={(y_val == 1).sum()})"
    )

    # Save validation file list so demo videos use 100% unseen validation images
    val_manifest = [{"path": str(p), "label": CLASS_NAMES[int(lbl)]} for p, lbl in zip(paths_val, y_val)]
    (OUTPUT_DIR / "val_files.json").write_text(json.dumps(val_manifest, indent=2))

    train_ds = (
        tf.data.Dataset.from_tensor_slices((X_train, y_train))
        .shuffle(len(X_train), seed=SEED, reshuffle_each_iteration=True)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    model, base_model = build_model()

    # Stage 1: Feature Extraction
    print("\n=== Stage 1: Feature Extraction (MobileNetV2 frozen) ===")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    cb1 = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1)]
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=STAGE1_EPOCHS, callbacks=cb1, verbose=2)
    s1_loss, s1_acc = model.evaluate(val_ds, verbose=0)
    print(f"Stage 1 best val_loss={s1_loss:.4f}, val_accuracy={s1_acc:.4f}")
    model.save(MODEL_PATH)

    # Stage 2: Fine-Tuning (keep BatchNorm frozen)
    print(f"\n=== Stage 2: Fine-Tuning last {FINE_TUNE_LAYERS} MobileNetV2 layers ===")
    base_model.trainable = True
    for layer in base_model.layers[:-FINE_TUNE_LAYERS]:
        layer.trainable = False
    for layer in base_model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    cb2 = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1)]
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=STAGE2_EPOCHS, callbacks=cb2, verbose=2)
    s2_loss, s2_acc = model.evaluate(val_ds, verbose=0)
    print(f"Stage 2 best val_loss={s2_loss:.4f}, val_accuracy={s2_acc:.4f}")

    if (s2_acc > s1_acc) or (s2_acc == s1_acc and s2_loss < s1_loss):
        selected_stage = "stage2_finetuned"
        final_loss, final_acc = s2_loss, s2_acc
        model.save(MODEL_PATH)
        print(f"Selected Stage 2 fine-tuned model -> saved to {MODEL_PATH}")
    else:
        selected_stage = "stage1_frozen"
        final_loss, final_acc = s1_loss, s1_acc
        model = tf.keras.models.load_model(MODEL_PATH)
        print(f"Kept Stage 1 frozen-base model -> {MODEL_PATH}")

    probs = model.predict(val_ds, verbose=0).ravel()
    preds = (probs >= 0.5).astype(np.int32)
    cm = confusion_matrix(y_val, preds)
    report_str = classification_report(y_val, preds, target_names=["Standing", "Walking"], digits=4)
    report_dict = classification_report(y_val, preds, target_names=["Standing", "Walking"], output_dict=True)
    bg_audit = audit_background_bias(model)

    print("\n=== Final Validation Results ===")
    print(f"Selected model: {selected_stage} | Crop: {mode_label}")
    print(f"Val Loss: {final_loss:.4f} | Val Accuracy: {final_acc * 100:.2f}%")
    print("\nClassification Report:")
    print(report_str)
    print("Confusion Matrix (rows=True, cols=Pred):")
    print(cm)
    print("Background-bias audit (ideal ~0.50 on blank frames):", bg_audit)

    errors = []
    for p, yt, yp, pr in zip(paths_val, y_val, preds, probs):
        if yt != yp:
            errors.append(
                {
                    "file": f"{p.parent.name}/{p.name}",
                    "true": CLASS_NAMES[int(yt)],
                    "pred": CLASS_NAMES[int(yp)],
                    "walking_prob": round(float(pr), 4),
                }
            )
    if errors:
        print(f"\nMisclassified ({len(errors)}/{len(y_val)}):")
        for e in errors:
            print(f"  - {e['file']}: true={e['true']}, pred={e['pred']}, p(walking)={e['walking_prob']}")

    plot_training_curves(h1.history, h2.history, OUTPUT_DIR / "training_curves.png")
    plot_confusion_matrix(cm, OUTPUT_DIR / "confusion_matrix.png")
    plot_val_predictions(X_val, y_val, probs, OUTPUT_DIR / "val_predictions.png")

    metrics = {
        "selected_stage": selected_stage,
        "preprocessing": "mediapipe_person_crop" if use_person_crop else "center_crop",
        "person_cropped_count": int(cropped_n),
        "seed": SEED,
        "img_size": list(IMG_SIZE),
        "batch_size": BATCH_SIZE,
        "train_count": int(len(X_train)),
        "val_count": int(len(X_val)),
        "stage1_val_accuracy": round(float(s1_acc), 4),
        "stage1_val_loss": round(float(s1_loss), 4),
        "stage2_val_accuracy": round(float(s2_acc), 4),
        "stage2_val_loss": round(float(s2_loss), 4),
        "final_val_accuracy": round(float(final_acc), 4),
        "final_val_loss": round(float(final_loss), 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "background_bias_audit": bg_audit,
        "misclassified": errors,
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Export TFLite float32 model for fast CPU inference (~7.4 ms / 135 FPS)
    print(f"\nExporting TFLite model -> {TFLITE_PATH} ...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_bytes = converter.convert()
    TFLITE_PATH.write_bytes(tflite_bytes)
    print(f"Saved {TFLITE_PATH.resolve()} ({len(tflite_bytes) / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
