#!/usr/bin/env python3
"""Generate class-targeted Grad-CAM figures for YOLO detection models.

This script uses gradients of a selected class score with respect to a target
feature layer. It also ranks candidate test images by how much CAM energy falls
inside the ground-truth boxes of that class, then builds a compact paper figure.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from ultralytics import YOLO


DEFAULT_IMAGE_DIR = Path("/Users/hufangyu/Desktop/rtdetr_pytorch/dataset/pv_defect/images/test")
DEFAULT_ANN = Path("/Users/hufangyu/Desktop/rtdetr_pytorch/dataset/pv_defect/annotations/val.json")
DEFAULT_OUT_DIR = ROOT / "outputs" / "gradcam_strict"
MODELS = [
    ("YOLOv8n", ROOT / "相关文件" / "v8n" / "weights" / "best.pt"),
    ("PFDNet", ROOT / "相关文件" / "v8n_总" / "weights" / "best.pt"),
]


@dataclass
class CamResult:
    cam: np.ndarray
    overlay: np.ndarray
    target_score: float
    inside_ratio: float
    peak_inside: bool


class GradHook:
    def __init__(self, module: torch.nn.Module):
        self.activation: torch.Tensor | None = None
        self.gradient: torch.Tensor | None = None
        self.handle = module.register_forward_hook(self._forward_hook)

    def _forward_hook(self, _module, _inputs, output):
        if isinstance(output, (tuple, list)):
            output = output[0]
        self.activation = output
        output.register_hook(self._gradient_hook)

    def _gradient_hook(self, grad):
        self.gradient = grad

    def close(self):
        self.handle.remove()


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[int, int], tuple[int, int]]:
    h, w = image.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas, scale, (left, top), (nw, nh)


def load_annotations(path: Path):
    data = json.loads(path.read_text())
    categories = {c["name"]: int(c["id"]) for c in data["categories"]}
    images = {int(im["id"]): im for im in data["images"]}
    by_file: dict[str, dict[int, list[list[float]]]] = {}
    for ann in data["annotations"]:
        im = images[int(ann["image_id"])]
        file_name = im["file_name"]
        cat = int(ann["category_id"])
        x, y, w, h = [float(v) for v in ann["bbox"]]
        by_file.setdefault(file_name, {}).setdefault(cat, []).append([x, y, x + w, y + h])
    return categories, by_file


def cam_inside_score(cam: np.ndarray, boxes: list[list[float]]) -> tuple[float, bool]:
    if not boxes:
        return 0.0, False
    mask = np.zeros(cam.shape, dtype=np.uint8)
    h, w = cam.shape
    for box in boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        x1, x2 = max(0, x1), min(w - 1, x2)
        y1, y2 = max(0, y1), min(h - 1, y2)
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 1
    total = float(cam.sum()) + 1e-8
    inside = float((cam * mask).sum()) / total
    py, px = np.unravel_index(int(cam.argmax()), cam.shape)
    return inside, bool(mask[py, px])


def overlay_cam(rgb: np.ndarray, cam: np.ndarray, alpha: float) -> np.ndarray:
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    mixed = rgb.astype(np.float32) * (1 - alpha) + heat.astype(np.float32) * alpha
    return np.clip(mixed, 0, 255).astype(np.uint8)


def draw_boxes(image: np.ndarray, boxes: list[list[float]], color=(255, 230, 0)):
    for box in boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)


def gradcam_for_image(
    yolo: YOLO,
    image_path: Path,
    class_id: int,
    gt_boxes: list[list[float]],
    layer_index: int,
    imgsz: int,
    alpha: float,
    device: str,
    draw_gt: bool,
) -> CamResult:
    rgb = np.array(Image.open(image_path).convert("RGB"))
    boxed, scale, (pad_x, pad_y), (new_w, new_h) = letterbox(rgb, imgsz)
    tensor = torch.from_numpy(boxed).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    tensor = tensor.to(device)
    tensor.requires_grad_(True)

    yolo.model.to(device).eval()
    yolo.model.zero_grad(set_to_none=True)
    hook = GradHook(yolo.model.model[layer_index])
    output = yolo.model(tensor)
    pred = output[0] if isinstance(output, (tuple, list)) else output
    target = pred[0, 4 + class_id, :].max()
    target.backward()

    if hook.activation is None or hook.gradient is None:
        hook.close()
        raise RuntimeError(f"Failed to capture Grad-CAM tensors at layer {layer_index}")
    act = hook.activation[0]
    grad = hook.gradient[0]
    hook.close()

    weights = grad.mean(dim=(1, 2), keepdim=True)
    cam_t = torch.relu((weights * act).sum(dim=0))
    cam = cam_t.detach().cpu().numpy()
    cam = cv2.resize(cam, (imgsz, imgsz), interpolation=cv2.INTER_CUBIC)
    cam = cam[pad_y : pad_y + new_h, pad_x : pad_x + new_w]
    cam = cv2.resize(cam, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_CUBIC)
    cam = np.maximum(cam, 0)
    cam -= cam.min()
    cam /= cam.max() + 1e-8

    inside_ratio, peak_inside = cam_inside_score(cam, gt_boxes)
    overlay = overlay_cam(rgb, cam, alpha)
    if draw_gt:
        draw_boxes(overlay, gt_boxes)
    return CamResult(
        cam=cam,
        overlay=overlay,
        target_score=float(target.detach().cpu()),
        inside_ratio=inside_ratio,
        peak_inside=peak_inside,
    )


def candidate_files(by_file: dict[str, dict[int, list[list[float]]]], class_id: int, max_candidates: int) -> list[str]:
    files = [file for file, cats in by_file.items() if class_id in cats]
    files.sort()
    return files[:max_candidates]


def choose_best_rows(
    models: dict[str, YOLO],
    classes: list[str],
    categories: dict[str, int],
    by_file: dict[str, dict[int, list[list[float]]]],
    image_dir: Path,
    layer_indices: list[int],
    imgsz: int,
    alpha: float,
    device: str,
    max_candidates: int,
):
    selected = []
    for class_name in classes:
        class_id = categories[class_name]
        best = None
        for file_name in candidate_files(by_file, class_id, max_candidates):
            image_path = image_dir / file_name
            if not image_path.exists():
                continue
            gt_boxes = by_file[file_name][class_id]
            for layer_index in layer_indices:
                try:
                    results = {
                        model_name: gradcam_for_image(
                            yolo,
                            image_path,
                            class_id,
                            gt_boxes,
                            layer_index,
                            imgsz,
                            alpha,
                            device,
                            draw_gt=False,
                        )
                        for model_name, yolo in models.items()
                    }
                except Exception as exc:
                    print(f"skip {class_name} {file_name} layer {layer_index}: {exc}")
                    continue
                localization = sum(r.inside_ratio for r in results.values()) / len(results)
                peak_bonus = sum(0.15 for r in results.values() if r.peak_inside)
                score_bonus = min(sum(r.target_score for r in results.values()) / len(results), 1.0) * 0.05
                score = localization + peak_bonus + score_bonus
                if best is None or score > best[0]:
                    best = (score, file_name, layer_index, results)
        if best is None:
            raise RuntimeError(f"No valid Grad-CAM sample found for {class_name}")
        selected.append((class_name, categories[class_name], best[1], best[2], best[3]))
        print(
            f"selected {class_name}: {best[1]} layer={best[2]} "
            f"score={best[0]:.3f} "
            + " ".join(f"{k}:inside={v.inside_ratio:.3f},target={v.target_score:.3f}" for k, v in best[3].items())
        )
    return selected


def save_figure(selected, image_dir: Path, out_path: Path, draw_gt: bool, by_file):
    cols = ["Original"] + [name for name, _ in MODELS]
    cell_w, cell_h = 410, 410
    left_label_w = 430
    top_h = 84
    gap_x, gap_y = 38, 28
    margin_r, margin_b = 50, 50
    width = left_label_w + len(cols) * cell_w + (len(cols) - 1) * gap_x + margin_r
    height = top_h + len(selected) * cell_h + (len(selected) - 1) * gap_y + margin_b
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    font_candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    font_path = next((p for p in font_candidates if Path(p).exists()), None)
    title_font = ImageFont.truetype(font_path, 34) if font_path else ImageFont.load_default()
    row_font = ImageFont.truetype(font_path, 26) if font_path else ImageFont.load_default()

    for j, col in enumerate(cols):
        x = left_label_w + j * (cell_w + gap_x)
        bbox = draw.textbbox((0, 0), col, font=title_font)
        draw.text((x + (cell_w - (bbox[2] - bbox[0])) / 2, 26), col, fill="black", font=title_font)

    for i, (class_name, class_id, file_name, _layer_index, results) in enumerate(selected):
        y = top_h + i * (cell_h + gap_y)
        label = class_name.replace("_", "-")
        bbox = draw.textbbox((0, 0), label, font=row_font)
        draw.text(
            (left_label_w - (bbox[2] - bbox[0]) - 34, y + (cell_h - (bbox[3] - bbox[1])) / 2 - 4),
            label,
            fill="black",
            font=row_font,
        )
        original = np.array(Image.open(image_dir / file_name).convert("RGB"))
        images = [original] + [results[name].overlay for name, _ in MODELS]
        if draw_gt:
            draw_boxes(images[0], by_file[file_name][class_id])
        for j, arr in enumerate(images):
            im = Image.fromarray(arr)
            im.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)
            tile = Image.new("RGB", (cell_w, cell_h), "white")
            tile.paste(im, ((cell_w - im.width) // 2, (cell_h - im.height) // 2))
            x = left_label_w + j * (cell_w + gap_x)
            canvas.paste(tile, (x, y))

    canvas.save(out_path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--ann", type=Path, default=DEFAULT_ANN)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--classes",
        nargs="+",
        default=["crack", "finger", "thick_line", "horizontal_dislocation"],
    )
    parser.add_argument("--layers", nargs="+", type=int, default=[15, 18, 21])
    parser.add_argument("--max-candidates", type=int, default=45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--alpha", type=float, default=0.46)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--draw-gt", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    categories, by_file = load_annotations(args.ann)
    unknown = [name for name in args.classes if name not in categories]
    if unknown:
        raise ValueError(f"Unknown class names: {unknown}; available={list(categories)}")

    models = {name: YOLO(str(path)) for name, path in MODELS}
    selected = choose_best_rows(
        models=models,
        classes=args.classes,
        categories=categories,
        by_file=by_file,
        image_dir=args.image_dir,
        layer_indices=args.layers,
        imgsz=args.imgsz,
        alpha=args.alpha,
        device=args.device,
        max_candidates=args.max_candidates,
    )

    # Recompute selected overlays with optional GT boxes for final output.
    final_selected = []
    for class_name, class_id, file_name, layer_index, _results in selected:
        image_path = args.image_dir / file_name
        gt_boxes = by_file[file_name][class_id]
        results = {}
        for model_name, yolo in models.items():
            result = gradcam_for_image(
                yolo,
                image_path,
                class_id,
                gt_boxes,
                layer_index,
                args.imgsz,
                args.alpha,
                args.device,
                draw_gt=args.draw_gt,
            )
            results[model_name] = result
            Image.fromarray(result.overlay).save(args.out_dir / f"{class_name}_{model_name}_gradcam.jpg", quality=95)
        final_selected.append((class_name, class_id, file_name, layer_index, results))

    out_path = args.out_dir / "gradcam_yolov8n_pfdnet_strict.png"
    save_figure(final_selected, args.image_dir, out_path, args.draw_gt, by_file)
    (args.out_dir / "selected_samples.txt").write_text(
        "\n".join(
            f"{class_name}\t{file_name}\tlayer={layer_index}\t"
            + "\t".join(
                f"{name}:inside={res.inside_ratio:.4f},target={res.target_score:.4f},peak_inside={res.peak_inside}"
                for name, res in results.items()
            )
            for class_name, _class_id, file_name, layer_index, results in final_selected
        )
        + "\n"
    )
    print(f"Saved: {out_path}")
    print(f"Selection log: {args.out_dir / 'selected_samples.txt'}")


if __name__ == "__main__":
    main()
