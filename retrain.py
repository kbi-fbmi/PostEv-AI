import os
from pathlib import Path
import random

import cv2
import numpy as np
import keras

from utils import load_pose_json, read_file_name_last_char
from pose_tools import get_spine_points
from constants import SUPPORTED_IMAGE_FORMATS

# -----------------------
# Config
# -----------------------
INPUT_ROOT = Path("./input")
RNG_SEED = 42
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 1e-3
MODEL_OUT = Path("./corrector.keras")

# Pose-specific targets we will correct (in this fixed order, 3 points => 6 outputs)
POSE_TARGETS = {
    "F": ["Midpoint feet", "Symphysis", "Jugulum"],
    "B": ["C1", "L5", "MA"],
    "L": ["LM", "L5", "C7"],
    "R": ["LM", "L5", "C7"],
}

# Map GT labels to keys produced by SpinePose/your keypoint dict
# Note: LM depends on pose side (L=>lankle, R=>rankle)
GT_TO_SPINE = {
    "Midpoint feet": "middle_toes",
    "Symphysis": "symphysis",
    "Jugulum": "jugulum",
    "C1": "c7",   # app uses "C1", your dict uses "c7"
    "L5": "l5",
    "MA": "middle_ankles",
    "C7": "c7",
    # "LM" handled per-pose
}

# Inputs: choose a stable subset of informative SpinePose points
INPUT_KEYS = [
    "c7", "l5",
    "lankle", "rankle",
    "lshoulder", "rshoulder",
    "lhip", "rhip",
    "ltoe", "rtoe",
    "middle_ankles", "middle_toes",
    "symphysis", "jugulum",
]

POSE_ONEHOT = {"F": [1, 0, 0, 0], "B": [0, 1, 0, 0], "L": [0, 0, 1, 0], "R": [0, 0, 0, 1]}


def _collect_image_paths(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED_IMAGE_FORMATS]


def _normalize_xy(xy: np.ndarray, w: int, h: int) -> np.ndarray:
    # xy shape (..., 2)
    out = xy.astype(np.float32).copy()
    out[..., 0] /= float(w)
    out[..., 1] /= float(h)
    return out


def _build_sample(img_path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Returns:
        X: (n_features,) float32
        Y: (6,) float32 residuals [dx1, dy1, dx2, dy2, dx3, dy3] for the 3 pose-specific targets
    """
    pose_code = read_file_name_last_char(img_path.name)  # 'F','B','L','R'
    if pose_code not in POSE_TARGETS:
        return None

    # Load GT for this image
    gt_path = img_path.with_suffix(".json")
    if not gt_path.exists():
        return None
    gt_points, _ = load_pose_json(gt_path)

    # Load image (size only)
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    h, w = img.shape[:2]

    # Run SpinePose
    spine_points = get_spine_points(img)  # dict[str, Keypoint]

    # Build input vector from SpinePose points
    xs = []
    for k in INPUT_KEYS:
        if k not in spine_points:
            return None
        xs.append(spine_points[k].coords())
    xs = np.stack(xs, axis=0)  # (K, 2)
    xs = _normalize_xy(xs, w, h).reshape(-1)  # (2K,)

    # Add one-hot pose encoding
    pose_ohe = np.array(POSE_ONEHOT[pose_code], dtype=np.float32)
    X = np.concatenate([xs, pose_ohe], axis=0)  # final input

    # Build residual targets for this pose (3 points)
    tgt_labels = POSE_TARGETS[pose_code]
    base_xy = []
    gt_xy = []
    for lbl in tgt_labels:
        # select base key from SpinePose dict
        if lbl == "LM":
            base_key = "lankle" if pose_code == "L" else "rankle"
        else:
            base_key = GT_TO_SPINE.get(lbl, None)

        if base_key is None or base_key not in spine_points:
            return None

        # SpinePose base
        bxy = spine_points[base_key].coords()
        # GT: label is directly in gt_points using the app naming
        if lbl not in gt_points:
            return None
        gxy = np.array([gt_points[lbl].x, gt_points[lbl].y], dtype=np.float32)

        base_xy.append(bxy)
        gt_xy.append(gxy)

    base_xy = _normalize_xy(np.stack(base_xy, axis=0), w, h)  # (3,2)
    gt_xy = _normalize_xy(np.stack(gt_xy, axis=0), w, h)      # (3,2)

    residuals = (gt_xy - base_xy).reshape(-1).astype(np.float32)  # (6,)

    return X.astype(np.float32), residuals


def build_dataset(input_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    paths = _collect_image_paths(input_root)
    random.Random(RNG_SEED).shuffle(paths)

    Xs, Ys = [], []
    for p in paths:
        sample = _build_sample(p)
        if sample is None:
            continue
        X, Y = sample
        Xs.append(X)
        Ys.append(Y)

    if not Xs:
        raise RuntimeError("No valid samples found under input/. Ensure JSONs and images align.")

    X = np.stack(Xs, axis=0)
    Y = np.stack(Ys, axis=0)

    # Simple split
    n = len(X)
    n_train = int(0.8 * n)
    return X[:n_train], Y[:n_train], X[n_train:], Y[n_train:]


def build_model(input_dim: int, output_dim: int = 6) -> keras.Model:
    inputs = keras.Input(shape=(input_dim,), name="features")
    x = keras.layers.Dense(256, activation="relu")(inputs)
    x = keras.layers.Dropout(0.2)(x)
    x = keras.layers.Dense(256, activation="relu")(x)
    x = keras.layers.Dropout(0.2)(x)
    x = keras.layers.Dense(128, activation="relu")(x)
    outputs = keras.layers.Dense(output_dim, activation="linear", name="residuals")(x)
    model = keras.Model(inputs, outputs, name="spinepose_correction_mlp")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=keras.losses.Huber(),
        metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
    )
    return model


def main():
    random.seed(RNG_SEED)
    np.random.seed(RNG_SEED)
    keras.utils.set_random_seed(RNG_SEED)  # for Keras/TF reproducibility

    # Ensure output dir exists
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)

    Xtr, Ytr, Xva, Yva = build_dataset(INPUT_ROOT)
    print(f"Train: {Xtr.shape} -> {Ytr.shape}, Val: {Xva.shape} -> {Yva.shape}")

    model = build_model(input_dim=Xtr.shape[1], output_dim=Ytr.shape[1])

    # Option 1: keep a single best model at MODEL_OUT
    ckpt_cb = keras.callbacks.ModelCheckpoint(
        str(MODEL_OUT),
        save_best_only=True,
        monitor="val_mae",
        mode="min",
    )
    # Option 2: keep multiple checkpoints with score in filename
    # ckpt_cb = keras.callbacks.ModelCheckpoint(
    #     str(MODEL_OUT.parent / "corrector_{epoch:03d}_{val_mae:.4f}.keras"),
    #     save_best_only=True, monitor="val_mae", mode="min"
    # )

    early_cb = keras.callbacks.EarlyStopping(
        monitor="val_mae",
        patience=10,
        min_delta=1e-4,
        restore_best_weights=True
    )

    reduce_lr_cb = keras.callbacks.ReduceLROnPlateau(
        monitor="val_mae", factor=0.5, patience=5, min_lr=1e-6, verbose=1
    )

    csv_logger = keras.callbacks.CSVLogger(str(MODEL_OUT.parent / "train_log.csv"))
    tb_logger = keras.callbacks.TensorBoard(log_dir=str(MODEL_OUT.parent / "tb_logs"))

    model.fit(
        Xtr, Ytr,
        validation_data=(Xva, Yva),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[ckpt_cb, early_cb, reduce_lr_cb, csv_logger, tb_logger],
        verbose=1,
    )
    # Final save
    model.save(str(MODEL_OUT))
    print(f"Saved model to {MODEL_OUT.resolve()}")


if __name__ == "__main__":
    main()
