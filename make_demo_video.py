"""Generate an annotated validation demo video (outputs/val_cnn_demo.mp4).

Runs the trained MobileNetV2 TFLite model (with MediaPipe person-focused crop)
on the held-out validation set listed in outputs/val_files.json — zero train leakage.
"""

import json
from pathlib import Path
import time

import cv2
import mediapipe as mp
import numpy as np

from predict_video import ActivityPredictor
from train import person_crop_resize

VAL_MANIFEST = Path("outputs/val_files.json")
OUT_VIDEO = Path("outputs/val_cnn_demo.mp4")
MODEL_PATH = Path("activity_model.tflite")
CANVAS_W, CANVAS_H = 800, 600
FPS = 10
HOLD_FRAMES = 15  # 1.5 seconds per validation image


def render_card(
    img_bgr: np.ndarray,
    true_label: str,
    prob_walking: float,
    ms: float,
    idx: int,
    total: int,
) -> np.ndarray:
    canvas = np.full((CANVAS_H, CANVAS_W, 3), (24, 24, 28), dtype=np.uint8)
    pred_walking = prob_walking >= 0.5
    pred_label = "WALKING" if pred_walking else "STANDING"
    conf = prob_walking if pred_walking else (1.0 - prob_walking)
    correct = pred_label.lower() == true_label.lower()

    status_color = (65, 210, 95) if correct else (70, 80, 235)
    pred_color = (65, 210, 95) if pred_walking else (240, 175, 50)

    # Top header banner
    cv2.rectangle(canvas, (0, 0), (CANVAS_W, 108), (16, 16, 20), -1)
    cv2.putText(
        canvas,
        f"PRED: {pred_label}  ({conf * 100:.1f}%)",
        (24, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.05,
        pred_color,
        2,
        cv2.LINE_AA,
    )
    badge = "CORRECT" if correct else "WRONG"
    (bw, _), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
    cv2.rectangle(canvas, (CANVAS_W - bw - 48, 16), (CANVAS_W - 24, 52), status_color, -1)
    cv2.putText(
        canvas,
        badge,
        (CANVAS_W - bw - 36, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (15, 15, 15),
        2,
        cv2.LINE_AA,
    )

    # Probability bar
    bx1, bx2, by1, by2 = 24, CANVAS_W - 24, 62, 82
    cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (65, 65, 72), -1)
    fill_x = bx1 + int((bx2 - bx1) * np.clip(prob_walking, 0.0, 1.0))
    cv2.rectangle(canvas, (bx1, by1), (fill_x, by2), pred_color, -1)
    tx = bx1 + int((bx2 - bx1) * 0.5)
    cv2.line(canvas, (tx, by1 - 3), (tx, by2 + 3), (255, 255, 255), 2)

    meta = f"TRUE: {true_label.upper()}   |   Image {idx + 1}/{total}   |   TFLite: {ms:.1f} ms ({1000.0/max(1.0, ms):.0f} FPS)"
    cv2.putText(canvas, meta, (24, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (215, 215, 220), 1, cv2.LINE_AA)

    # Fit image nicely in main area
    area_w, area_h = CANVAS_W - 48, CANVAS_H - 140
    ih, iw = img_bgr.shape[:2]
    scale = min(area_w / iw, area_h / ih)
    nw, nh = int(iw * scale), int(ih * scale)
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    ox = (CANVAS_W - nw) // 2
    oy = 124 + (area_h - nh) // 2
    cv2.rectangle(canvas, (ox - 3, oy - 3), (ox + nw + 3, oy + nh + 3), status_color, 3)
    canvas[oy : oy + nh, ox : ox + nw] = resized

    return canvas


def main() -> None:
    if not VAL_MANIFEST.exists():
        raise SystemExit("ERROR: outputs/val_files.json not found. Run train.py first.")

    val_items = json.loads(VAL_MANIFEST.read_text())
    predictor = ActivityPredictor(MODEL_PATH, backend="tflite", num_threads=4)
    writer = cv2.VideoWriter(str(OUT_VIDEO), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (CANVAS_W, CANVAS_H))

    correct_n = 0
    with mp.solutions.pose.Pose(
        static_image_mode=True, model_complexity=1, min_detection_confidence=0.35
    ) as pose:
        for i, item in enumerate(val_items):
            p = Path(item["path"])
            true_label = item["label"]
            img_bgr = cv2.imread(str(p))
            if img_bgr is None:
                continue
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            crop_rgb, _ = person_crop_resize(rgb, pose, (224, 224))
            inp = np.expand_dims(crop_rgb.astype(np.float32), axis=0)

            t0 = time.perf_counter()
            prob = predictor.predict(inp)
            ms = (time.perf_counter() - t0) * 1000.0
            if (prob >= 0.5) == (true_label == "walking"):
                correct_n += 1

            card = render_card(img_bgr, true_label, prob, ms, i, len(val_items))
            for _ in range(HOLD_FRAMES):
                writer.write(card)

    writer.release()
    print(f"Saved validation demo video -> {OUT_VIDEO.resolve()}")
    print(f"Validation accuracy in video: {correct_n}/{len(val_items)} ({correct_n/len(val_items)*100:.2f}%)")


if __name__ == "__main__":
    main()
