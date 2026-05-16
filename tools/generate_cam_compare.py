#!/usr/bin/env python3
"""Generate YOLOv8 heatmap comparison figures for the solar-cell project.

The script uses Eigen-CAM style visualisation on a selected feature layer. It
does not need gradients, so it is usually more stable for object-detection
models than vanilla Grad-CAM.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from ultralytics import YOLO


RUNS_DIR = ROOT / "相关文件"
DEFAULT_SOURCE_MOSAIC = RUNS_DIR / "v8n_总" / "val_batch0_labels.jpg"
DEFAULT_OUT_DIR = ROOT / "outputs" / "cam_compare"

MODELS = [
    ("Baseline", RUNS_DIR / "v8n" / "weights" / "best.pt"),
    ("FPN", RUNS_DIR / "v8-fpn" / "weights" / "best.pt"),
    ("Slim", RUNS_DIR / "v8n_slim" / "weights" / "best.pt"),
    ("Ours", RUNS_DIR / "v8n_总" / "weights" / "best.pt"),
]

# The repository does not include the original dataset images. These crops are
# picked from the saved validation mosaic so the figure can be reproduced from
# files that are present in this project.
DEFAULT_SAMPLES = [
    ("crack", 0, 0),
    ("finger", 0, 1),
    ("thick_line", 2, 3),
]

DEFAULT_RAW_SAMPLES = {
    "crack": "img000008.jpg",
    "finger": "img000012.jpg",
    "thick_line": "img000189.jpg",
    "horizontal_dislocation": "img021056.jpg",
}


def letterbox(image: np.ndarray, size: int = 640) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize and pad an image to a square tensor input."""
    h, w = image.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas, scale, (left, top)


def crop_default_samples(source_mosaic: Path, out_dir: Path) -> list[tuple[str, Path]]:
    """Crop three representative cells from a 4x4 Ultralytics validation mosaic."""
    out_dir.mkdir(parents=True, exist_ok=True)
    image = Image.open(source_mosaic).convert("RGB")
    width, height = image.size
    cell_w, cell_h = width // 4, height // 4
    samples: list[tuple[str, Path]] = []
    for name, row, col in DEFAULT_SAMPLES:
        left, top = col * cell_w, row * cell_h
        crop = image.crop((left, top, left + cell_w, top + cell_h))
        crop = Image.fromarray(clean_mosaic_crop(np.array(crop)))
        path = out_dir / f"{name}.jpg"
        crop.save(path, quality=95)
        samples.append((name, path))
    return samples


def parse_sample_specs(sample_specs: list[str]) -> list[tuple[str, Path]]:
    """Parse label=path CLI arguments into figure rows."""
    rows: list[tuple[str, Path]] = []
    for spec in sample_specs:
        if "=" not in spec:
            raise ValueError(f"Sample must use label=path format: {spec}")
        label, path = spec.split("=", 1)
        label = label.strip()
        image_path = Path(path).expanduser()
        if not label:
            raise ValueError(f"Sample label is empty: {spec}")
        if not image_path.exists():
            raise FileNotFoundError(image_path)
        rows.append((label, image_path))
    return rows


def load_raw_samples(sample_dir: Path, sample_names: list[str] | None = None) -> list[tuple[str, Path]]:
    """Load representative raw dataset images from a directory."""
    names = sample_names or list(DEFAULT_RAW_SAMPLES)
    rows: list[tuple[str, Path]] = []
    for name in names:
        filename = DEFAULT_RAW_SAMPLES.get(name, name)
        image_path = sample_dir / filename
        if not image_path.exists():
            raise FileNotFoundError(image_path)
        label = Path(name).stem if name not in DEFAULT_RAW_SAMPLES else name
        rows.append((label, image_path))
    return rows


def clean_mosaic_crop(rgb: np.ndarray) -> np.ndarray:
    """Remove colored annotation overlays from an Ultralytics mosaic crop.

    This is only a fallback because the original dataset images are not included
    in the local project. The best paper figure should use real raw test images.
    """
    # Drop the filename band at the top of each mosaic cell.
    rgb = rgb[44:, :, :].copy()

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    color_mask = ((saturation > 70) & (value > 70)).astype(np.uint8) * 255

    # Some white filename pixels remain after the top crop on a few samples.
    top_band = np.zeros_like(color_mask)
    band_h = min(16, top_band.shape[0])
    top_band[:band_h] = ((value[:band_h] > 170) & (saturation[:band_h] < 45)).astype(np.uint8) * 255

    mask = cv2.bitwise_or(color_mask, top_band)
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=2)
    cleaned = cv2.inpaint(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), mask, 3, cv2.INPAINT_TELEA)
    return cv2.cvtColor(cleaned, cv2.COLOR_BGR2RGB)


class ActivationHook:
    def __init__(self, module: torch.nn.Module):
        self.activation: torch.Tensor | None = None
        self.handle = module.register_forward_hook(self._hook)

    def _hook(self, _module, _inputs, output):
        if isinstance(output, (tuple, list)):
            output = output[0]
        self.activation = output.detach()

    def close(self):
        self.handle.remove()


def eigen_cam(activation: torch.Tensor, out_size: tuple[int, int]) -> np.ndarray:
    """Convert one activation tensor BCHW to a normalized HxW CAM."""
    act = activation[0].float().cpu()
    if act.ndim != 3:
        raise ValueError(f"Expected CHW activation, got shape {tuple(act.shape)}")

    c, h, w = act.shape
    features = act.reshape(c, h * w)
    features = features - features.mean(dim=1, keepdim=True)

    try:
        _, _, vh = torch.linalg.svd(features, full_matrices=False)
        cam = vh[0].reshape(h, w)
        if cam.sum() < 0:
            cam = -cam
        cam = torch.relu(cam)
    except RuntimeError:
        cam = act.abs().mean(dim=0)

    cam_np = cam.numpy()
    cam_np = cv2.resize(cam_np, out_size, interpolation=cv2.INTER_CUBIC)
    cam_np -= cam_np.min()
    denom = cam_np.max() + 1e-8
    return cam_np / denom


def overlay_cam(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.46) -> np.ndarray:
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    mixed = (rgb.astype(np.float32) * (1 - alpha) + heat.astype(np.float32) * alpha)
    return np.clip(mixed, 0, 255).astype(np.uint8)


def draw_dashed_rect(
    image: np.ndarray,
    xyxy: np.ndarray,
    color: tuple[int, int, int] = (255, 230, 0),
    thickness: int = 2,
    dash: int = 9,
):
    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(image.shape[1] - 1, x2), min(image.shape[0] - 1, y2)
    for x in range(x1, x2, dash * 2):
        cv2.line(image, (x, y1), (min(x + dash, x2), y1), color, thickness)
        cv2.line(image, (x, y2), (min(x + dash, x2), y2), color, thickness)
    for y in range(y1, y2, dash * 2):
        cv2.line(image, (x1, y), (x1, min(y + dash, y2)), color, thickness)
        cv2.line(image, (x2, y), (x2, min(y + dash, y2)), color, thickness)


def predict_boxes(yolo: YOLO, rgb: np.ndarray, imgsz: int, conf: float, device: str) -> np.ndarray:
    result = yolo.predict(rgb, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
    if result.boxes is None or len(result.boxes) == 0:
        return np.empty((0, 4), dtype=np.float32)
    return result.boxes.xyxy.cpu().numpy()


def generate_one_cam(
    yolo: YOLO,
    image_path: Path,
    layer_index: int,
    imgsz: int,
    device: str,
    alpha: float,
    draw_boxes: bool,
    conf: float,
) -> tuple[np.ndarray, np.ndarray]:
    rgb = np.array(Image.open(image_path).convert("RGB"))
    resized, _scale, _pad = letterbox(rgb, imgsz)
    tensor = torch.from_numpy(resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    tensor = tensor.to(device)

    module = yolo.model.model[layer_index]
    hook = ActivationHook(module)
    yolo.model.to(device).eval()
    with torch.no_grad():
        _ = yolo.model(tensor)
    if hook.activation is None:
        hook.close()
        raise RuntimeError(f"No activation captured for layer {layer_index}")

    cam = eigen_cam(hook.activation, (imgsz, imgsz))
    hook.close()

    left = (imgsz - int(round(rgb.shape[1] * min(imgsz / rgb.shape[0], imgsz / rgb.shape[1])))) // 2
    top = (imgsz - int(round(rgb.shape[0] * min(imgsz / rgb.shape[0], imgsz / rgb.shape[1])))) // 2
    scale = min(imgsz / rgb.shape[0], imgsz / rgb.shape[1])
    new_w, new_h = int(round(rgb.shape[1] * scale)), int(round(rgb.shape[0] * scale))
    cam = cam[top : top + new_h, left : left + new_w]
    cam = cv2.resize(cam, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_CUBIC)
    cam = np.clip(cam, 0, 1)

    overlay = overlay_cam(rgb, cam, alpha=alpha)
    if draw_boxes:
        for box in predict_boxes(yolo, rgb, imgsz, conf, device):
            draw_dashed_rect(overlay, box)
    return rgb, overlay


def build_figure(
    rows: list[tuple[str, Path]],
    heatmaps: dict[tuple[str, str], np.ndarray],
    originals: dict[str, np.ndarray],
    out_path: Path,
):
    columns = ["Original"] + [name for name, _ in MODELS]
    fig, axes = plt.subplots(
        len(rows),
        len(columns),
        figsize=(2.5 * len(columns), 2.35 * len(rows)),
        constrained_layout=False,
    )
    if len(rows) == 1:
        axes = np.expand_dims(axes, 0)

    for row_idx, (sample_name, _path) in enumerate(rows):
        for col_idx, column in enumerate(columns):
            ax = axes[row_idx, col_idx]
            ax.axis("off")
            if row_idx == 0:
                ax.set_title(column, fontsize=12, pad=8)
            if col_idx == 0:
                ax.imshow(originals[sample_name])
                ax.text(
                    -0.08,
                    0.5,
                    sample_name,
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=11,
                    fontweight="bold",
                )
            else:
                ax.imshow(heatmaps[(sample_name, column)])

    sm = plt.cm.ScalarMappable(cmap="jet", norm=plt.Normalize(vmin=0, vmax=1))
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), fraction=0.025, pad=0.012)
    cbar.set_ticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label("Activation", fontsize=9)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--source-mosaic", type=Path, default=DEFAULT_SOURCE_MOSAIC)
    parser.add_argument(
        "--sample-dir",
        type=Path,
        help="Directory of raw images. When set, CAMs are generated from original images instead of validation mosaics.",
    )
    parser.add_argument(
        "--sample-names",
        nargs="+",
        help=(
            "Sample names or filenames used with --sample-dir. Known names: "
            + ", ".join(DEFAULT_RAW_SAMPLES)
        ),
    )
    parser.add_argument(
        "--samples",
        nargs="+",
        help="Explicit samples in label=/absolute/path/to/image.jpg format. Overrides --sample-dir.",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--layer", type=int, default=-2, help="YOLO model.model layer index used for CAM.")
    parser.add_argument("--device", default="cpu", help="Use 'cpu', 'mps', or CUDA device like '0'.")
    parser.add_argument("--alpha", type=float, default=0.48)
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--draw-boxes", action="store_true", help="Draw predicted dashed boxes on heatmaps.")
    return parser.parse_args()


def main():
    args = parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sample_dir = args.out_dir / "samples"
    if args.samples:
        rows = parse_sample_specs(args.samples)
    elif args.sample_dir:
        rows = load_raw_samples(args.sample_dir, args.sample_names)
    else:
        rows = crop_default_samples(args.source_mosaic, sample_dir)

    originals: dict[str, np.ndarray] = {}
    heatmaps: dict[tuple[str, str], np.ndarray] = {}

    for model_name, weight_path in MODELS:
        if not weight_path.exists():
            raise FileNotFoundError(weight_path)
        print(f"Loading {model_name}: {weight_path}")
        yolo = YOLO(str(weight_path))
        for sample_name, sample_path in rows:
            print(f"  CAM {sample_name}")
            original, overlay = generate_one_cam(
                yolo=yolo,
                image_path=sample_path,
                layer_index=args.layer,
                imgsz=args.imgsz,
                device=args.device,
                alpha=args.alpha,
                draw_boxes=args.draw_boxes,
                conf=args.conf,
            )
            originals.setdefault(sample_name, original)
            heatmaps[(sample_name, model_name)] = overlay
            Image.fromarray(overlay).save(args.out_dir / f"{sample_name}_{model_name}.jpg", quality=95)

    out_path = args.out_dir / "cam_comparison.png"
    build_figure(rows, heatmaps, originals, out_path)
    print(f"Saved: {out_path}")
    print(f"Sample crops: {sample_dir}")


if __name__ == "__main__":
    main()
