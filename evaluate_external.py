r"""
External Single-Pass Evaluation Script for AgroVision Line 04
=============================================================
Evaluates an external folder of tomato images ONCE each (no repetition,
no random flipping/rotation) against `best_tomato_cls_v2.onnx` and `classes.json`.

Folder structure expected:
    test_external/
      ├── Ripe/
      ├── Unripe/
      ├── Old/
      └── Damaged/

Usage:
    .\.venv\Scripts\python.exe evaluate_external.py
    .\.venv\Scripts\python.exe evaluate_external.py --data-dir "C:\path\to\my_test_images"
    .\.venv\Scripts\python.exe evaluate_external.py --mode conveyor
    .\.venv\Scripts\python.exe evaluate_external.py --mode direct --output-dir evaluation_reports
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageOps

# Ensure safe UTF-8 console output on Windows for Arabic/Unicode paths and labels
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_DIR / "test_external"
DEFAULT_MODEL_PATH = PROJECT_DIR / "best_tomato_cls_v2.onnx"
DEFAULT_CLASSES_PATH = PROJECT_DIR / "classes.json"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "evaluation_reports"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
CONVEYOR_BG_RGB = (12, 18, 32)  # #0c1220 matching index.html


def load_classes(classes_path: Path) -> Dict[int, str]:
    """Loads integer-indexed class mapping from classes.json."""
    if not classes_path.exists():
        raise FileNotFoundError(f"ملف الفئات غير موجود: {classes_path}")
    with open(classes_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {int(k): str(v) for k, v in raw.items()}


def load_onnx_session(model_path: Path) -> Tuple[ort.InferenceSession, str, int]:
    """Loads the ONNX classification model and returns (session, input_name, img_size)."""
    if not model_path.exists():
        raise FileNotFoundError(f"ملف النموذج غير موجود: {model_path}")
    available = ort.get_available_providers()
    providers = [p for p in ["CUDAExecutionProvider", "CPUExecutionProvider"] if p in available]
    if not providers:
        providers = ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(model_path), providers=providers)
    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    input_shape = input_meta.shape
    img_size = 224
    if len(input_shape) >= 4 and isinstance(input_shape[2], int):
        img_size = int(input_shape[2])
    return session, input_name, img_size


def discover_images(data_dir: Path, canonical_classes: List[str]) -> List[Tuple[Path, str, str]]:
    """
    Finds all images inside the 4 class folders (matched case-insensitively)
    in deterministic sorted order. Returns list of (path, true_class, rel_path).
    """
    lookup = {c.lower(): c for c in canonical_classes}
    items: List[Tuple[Path, str, str]] = []

    if not data_dir.exists():
        return items

    # Map existing subfolders case-insensitively
    subdirs = sorted([p for p in data_dir.iterdir() if p.is_dir()], key=lambda p: p.name.lower())
    for sub in subdirs:
        canon = lookup.get(sub.name.lower())
        if canon is None:
            continue
        files = sorted(
            [p for p in sub.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
            key=lambda p: p.name.lower(),
        )
        for fp in files:
            rel = f"{sub.name}/{fp.name}"
            items.append((fp, canon, rel))

    # Sort deterministically by class order then relative path
    class_rank = {c: i for i, c in enumerate(canonical_classes)}
    items.sort(key=lambda t: (class_rank.get(t[1], 999), t[2].lower()))
    return items


def ensure_empty_folders_and_exit(data_dir: Path, class_names: List[str]) -> None:
    """Creates the 4 class subfolders when missing/empty and prints clear instructions."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for cls in class_names:
        (data_dir / cls).mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("📁 لم يتم العثور على صور للاختبار بعد — تم تجهيز المجلدات تلقائياً!")
    print("=" * 68)
    print(f"المسار: {data_dir}")
    print("\nضع صورك الخارجية (40 صورة أو أكثر لكل صنف) داخل المجلدات التالية:")
    for cls in ["Ripe", "Unripe", "Old", "Damaged"]:
        if cls in class_names:
            print(f"  - {data_dir / cls}")
    print("\nالصيغ المدعومة: PNG, JPG, JPEG, WEBP, BMP, TIF")
    print("\nبعد وضع الصور، أعد تشغيل السكربت:")
    print(r"  .\.venv\Scripts\python.exe evaluate_external.py")
    print(r'  أو لمجلد مخصص: .\.venv\Scripts\python.exe evaluate_external.py --data-dir "مسار_مجلدك"')
    print("=" * 68)


def open_image_rgba(path: Path) -> Image.Image:
    """
    Opens image safely with Unicode/Arabic Windows paths via PIL,
    applying EXIF orientation if present.
    """
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        return img.convert("RGBA")


def preprocess_direct(pil_rgba: Image.Image, img_size: int) -> np.ndarray:
    """
    Direct preprocessing matching TomatoClassifierONNX.preprocess in vision_server.py:
    - Transparent images are composited over dark conveyor color #0c1220.
    - Opaque images keep their RGB pixels as-is.
    - Resize to (img_size, img_size) with cv2.INTER_LINEAR.
    - Normalize [0..1] and convert to NCHW float32.
    """
    alpha = pil_rgba.getchannel("A")
    min_alpha, _ = alpha.getextrema()
    if min_alpha < 255:
        bg = Image.new("RGBA", pil_rgba.size, CONVEYOR_BG_RGB + (255,))
        rgb_img = Image.alpha_composite(bg, pil_rgba).convert("RGB")
    else:
        rgb_img = pil_rgba.convert("RGB")

    rgb_np = np.asarray(rgb_img, dtype=np.uint8)
    resized = cv2.resize(rgb_np, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    tensor = resized.transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.expand_dims(tensor, axis=0)


def render_conveyor_roi(pil_rgba: Image.Image, size: int = 224) -> np.ndarray:
    """
    Renders the image identically to index.html captureCameraROIBase64() + TomatoItem.draw():
    - 224x224 #0c1220 background.
    - Vertical belt slats every 36px starting at x=20 in rgba(148, 163, 184, 0.14).
    - Soft contact shadow ellipse at offset (r*0.1, r*0.14), radii (r*1.02, r*0.98),
      color rgba(2, 6, 23, 0.55).
    - Tomato centered at (size/2, size/2) with radius round(size * 0.34), circular clip,
      cover scale preserving RGBA alpha transparency for transparent PNGs.
    - Subtle dark rim stroke rgba(0, 0, 0, 0.35), width max(1, round(r * 0.04)).
    """
    canvas = Image.new("RGBA", (size, size), CONVEYOR_BG_RGB + (255,))

    # Belt slats overlay: rgba(148, 163, 184, 0.14) -> alpha ~ 36
    slat_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    slat_draw = ImageDraw.Draw(slat_layer)
    for x in range(20, size, 36):
        slat_draw.line([(x, 0), (x, size)], fill=(148, 163, 184, 36), width=2)
    canvas = Image.alpha_composite(canvas, slat_layer)

    cx = size / 2.0
    cy = size / 2.0
    r = float(round(size * 0.34))  # 76px for 224

    # Soft contact shadow: rgba(2, 6, 23, 0.55) -> alpha ~ 140
    shadow_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow_layer)
    scx = cx + r * 0.10
    scy = cy + r * 0.14
    srx = r * 1.02
    sry = r * 0.98
    shadow_draw.ellipse([scx - srx, scy - sry, scx + srx, scy + sry], fill=(2, 6, 23, 140))
    canvas = Image.alpha_composite(canvas, shadow_layer)

    # Cover-scale sprite to fill diameter = 2*r
    iw, ih = pil_rgba.size
    diameter = r * 2.0
    cover_scale = max(diameter / max(iw, 1), diameter / max(ih, 1))
    dw = max(1, int(round(iw * cover_scale)))
    dh = max(1, int(round(ih * cover_scale)))
    scaled = pil_rgba.resize((dw, dh), Image.Resampling.LANCZOS)

    # Paste centered onto a transparent layer matching canvas size
    sprite_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    px = int(round(cx - dw / 2.0))
    py = int(round(cy - dh / 2.0))
    sprite_layer.paste(scaled, (px, py), scaled)

    # Apply antialiased circular clip mask (using 4x supersampling)
    ss = 4
    mask_hi = Image.new("L", (size * ss, size * ss), 0)
    mask_draw = ImageDraw.Draw(mask_hi)
    mask_draw.ellipse(
        [(cx - r) * ss, (cy - r) * ss, (cx + r) * ss, (cy + r) * ss],
        fill=255,
    )
    circ_mask = mask_hi.resize((size, size), Image.Resampling.LANCZOS)

    sprite_alpha = sprite_layer.getchannel("A")
    combined_alpha = np.minimum(
        np.asarray(sprite_alpha, dtype=np.uint8),
        np.asarray(circ_mask, dtype=np.uint8),
    )
    sprite_layer.putalpha(Image.fromarray(combined_alpha, mode="L"))
    canvas = Image.alpha_composite(canvas, sprite_layer)

    # Subtle dark rim stroke: rgba(0, 0, 0, 0.35) -> alpha ~ 89
    rim_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    rim_draw = ImageDraw.Draw(rim_layer)
    rim_w = max(1, int(round(r * 0.04)))
    rim_draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(0, 0, 0, 89), width=rim_w)
    canvas = Image.alpha_composite(canvas, rim_layer)

    return np.asarray(canvas.convert("RGB"), dtype=np.uint8)


def preprocess_conveyor(pil_rgba: Image.Image, img_size: int) -> np.ndarray:
    """Renders conveyor ROI (224x224) and converts to NCHW float32 tensor."""
    roi_rgb = render_conveyor_roi(pil_rgba, size=img_size)
    tensor = roi_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.expand_dims(tensor, axis=0)


def softmax_if_needed(raw_out: np.ndarray) -> np.ndarray:
    probs = np.asarray(raw_out, dtype=np.float32)
    if probs.min() < 0.0 or abs(float(probs.sum()) - 1.0) > 0.05:
        exp_p = np.exp(probs - np.max(probs))
        probs = exp_p / np.sum(exp_p)
    return probs


def evaluate_mode(
    mode: str,
    images: List[Tuple[Path, str, str]],
    session: ort.InferenceSession,
    input_name: str,
    img_size: int,
    classes_map: Dict[int, str],
    output_dir: Path,
) -> Dict:
    """Runs single-pass evaluation for one preprocessing mode and saves CSV report."""
    canonical_classes = [classes_map[i] for i in sorted(classes_map.keys())]
    name_to_idx = {c: i for i, c in enumerate(canonical_classes)}
    n_cls = len(canonical_classes)
    cm = np.zeros((n_cls, n_cls), dtype=int)

    # Warm up ONNX session (3 dummy runs) before timing
    dummy = np.zeros((1, 3, img_size, img_size), dtype=np.float32)
    for _ in range(3):
        session.run(None, {input_name: dummy})

    rows: List[Dict] = []
    misclassified: List[Dict] = []
    latencies: List[float] = []
    skipped = 0

    for fp, true_cls, rel_path in images:
        try:
            pil_rgba = open_image_rgba(fp)
            if mode == "conveyor":
                tensor = preprocess_conveyor(pil_rgba, img_size)
            else:
                tensor = preprocess_direct(pil_rgba, img_size)
        except Exception as exc:
            skipped += 1
            print(f"  [تخطي صورة تالفة] {rel_path}: {exc}")
            continue

        t0 = time.perf_counter()
        raw_out = session.run(None, {input_name: tensor})[0][0]
        inf_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(inf_ms)

        probs = softmax_if_needed(raw_out)
        pred_idx = int(np.argmax(probs))
        pred_cls = classes_map.get(pred_idx, str(pred_idx))
        conf_pct = float(probs[pred_idx]) * 100.0
        is_correct = pred_cls == true_cls

        cm[name_to_idx[true_cls], name_to_idx[pred_cls]] += 1

        prob_dict = {
            classes_map[i]: float(probs[i]) * 100.0
            for i in sorted(classes_map.keys())
        }

        row = {
            "Mode": mode,
            "File": rel_path,
            "True_Class": true_cls,
            "Predicted_Class": pred_cls,
            "Correct": is_correct,
            "Confidence_Pct": round(conf_pct, 2),
            "Inference_ms": round(inf_ms, 2),
            "Prob_Damaged": round(prob_dict.get("Damaged", 0.0), 2),
            "Prob_Old": round(prob_dict.get("Old", 0.0), 2),
            "Prob_Ripe": round(prob_dict.get("Ripe", 0.0), 2),
            "Prob_Unripe": round(prob_dict.get("Unripe", 0.0), 2),
        }
        rows.append(row)
        if not is_correct:
            misclassified.append(row)

    total = int(cm.sum())
    correct = int(np.trace(cm))
    wrong = total - correct
    overall_acc = (correct / total * 100.0) if total > 0 else 0.0
    avg_ms = float(np.mean(latencies)) if latencies else 0.0

    per_class = []
    f1_list = []
    for i, cls in enumerate(canonical_classes):
        cls_total = int(cm[i, :].sum())
        tp = int(cm[i, i])
        fn = cls_total - tp
        fp = int(cm[:, i].sum()) - tp
        prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
        rec = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if cls_total > 0:
            f1_list.append(f1)
        per_class.append({
            "class": cls,
            "total": cls_total,
            "correct": tp,
            "wrong": fn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        })

    macro_f1 = float(np.mean(f1_list)) if f1_list else 0.0

    # Save CSV with UTF-8 BOM for clean Excel display
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"external_eval_{mode}.csv"
    fieldnames = [
        "Mode",
        "File",
        "True_Class",
        "Predicted_Class",
        "Correct",
        "Confidence_Pct",
        "Inference_ms",
        "Prob_Damaged",
        "Prob_Old",
        "Prob_Ripe",
        "Prob_Unripe",
    ]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return {
        "mode": mode,
        "total": total,
        "skipped": skipped,
        "correct": correct,
        "wrong": wrong,
        "accuracy": overall_acc,
        "macro_f1": macro_f1,
        "avg_ms": avg_ms,
        "classes": canonical_classes,
        "per_class": per_class,
        "cm": cm,
        "misclassified": misclassified,
        "csv_path": csv_path,
    }


def format_report(res: Dict) -> str:
    """Formats a human-readable report for console and summary text file."""
    mode_label = (
        "CONVEYOR ROI (مطابق لكاميرا المحاكاة 224×224 #0c1220)"
        if res["mode"] == "conveyor"
        else "DIRECT (مباشر مطابق لخادم vision_server.py)"
    )
    lines = [
        "=" * 74,
        f"📊 تقرير الاختبار الخارجي | الوضع: {mode_label}",
        "=" * 74,
        f"إجمالي الصور المختبرة : {res['total']} (تم تخطي: {res['skipped']})",
        f"الصحيحة (Correct)     : {res['correct']}",
        f"الخاطئة (Wrong)       : {res['wrong']}",
        f"الدقة الكلية (Acc)    : {res['accuracy']:.2f}%",
        f"مقياس Macro-F1        : {res['macro_f1']:.2f}%",
        f"متوسط زمن الاستدلال   : {res['avg_ms']:.2f} ms",
        "",
        "تفصيل الأداء لكل فئة:",
        f"{'Class':<10} | {'Total':>5} | {'Correct':>7} | {'Wrong':>5} | {'Precision':>9} | {'Recall':>8} | {'F1-Score':>8}",
        "-" * 74,
    ]
    for pc in res["per_class"]:
        lines.append(
            f"{pc['class']:<10} | {pc['total']:>5} | {pc['correct']:>7} | {pc['wrong']:>5} | "
            f"{pc['precision']:>8.2f}% | {pc['recall']:>7.2f}% | {pc['f1']:>7.2f}%"
        )

    # Confusion Matrix
    cls_names = res["classes"]
    cm = res["cm"]
    lines.append("")
    lines.append("مصفوفة الارتباك (True \\ Pred):")
    cm_label = "True \\ Pred"
    header = f"{cm_label:<12}" + "".join(f"{c:>10}" for c in cls_names)
    lines.append(header)
    lines.append("-" * len(header))
    for i, cls in enumerate(cls_names):
        row_str = f"{cls:<12}" + "".join(f"{int(cm[i, j]):>10}" for j in range(len(cls_names)))
        lines.append(row_str)

    # Misclassified list
    lines.append("")
    if res["misclassified"]:
        lines.append(f"❌ الصور التي أخطأ فيها النموذج ({len(res['misclassified'])}):")
        for m in res["misclassified"]:
            lines.append(
                f"  - {m['File']} | True: {m['True_Class']} -> Pred: {m['Predicted_Class']} "
                f"({m['Confidence_Pct']:.1f}%) | "
                f"[Ripe: {m['Prob_Ripe']:.1f}%, Unripe: {m['Prob_Unripe']:.1f}%, "
                f"Old: {m['Prob_Old']:.1f}%, Damaged: {m['Prob_Damaged']:.1f}%]"
            )
    else:
        lines.append("✅ لا توجد أي صور خاطئة في هذا الوضع!")

    lines.append("")
    lines.append(f"💾 تم حفظ ملف CSV: {res['csv_path']}")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single-pass external evaluation script for best_tomato_cls_v2.onnx"
    )
    parser.add_argument(
        "data_dir_pos",
        nargs="?",
        default=None,
        help="Optional path to root folder containing Ripe/Unripe/Old/Damaged subfolders.",
    )
    parser.add_argument(
        "--data-dir",
        dest="data_dir_opt",
        default=None,
        help="Path to root folder containing Ripe/Unripe/Old/Damaged subfolders (default: ./test_external).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to ONNX model (default: ./best_tomato_cls_v2.onnx).",
    )
    parser.add_argument(
        "--classes",
        type=Path,
        default=DEFAULT_CLASSES_PATH,
        help="Path to classes.json (default: ./classes.json).",
    )
    parser.add_argument(
        "--mode",
        choices=["both", "direct", "conveyor"],
        default="both",
        help="Evaluation preprocessing mode: both (default), direct, or conveyor.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save CSV and summary reports (default: ./evaluation_reports).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir_opt or args.data_dir_pos or DEFAULT_DATA_DIR).resolve()
    model_path = args.model.resolve()
    classes_path = args.classes.resolve()
    output_dir = args.output_dir.resolve()

    classes_map = load_classes(classes_path)
    canonical_classes = [classes_map[i] for i in sorted(classes_map.keys())]

    images = discover_images(data_dir, canonical_classes)
    if not images:
        ensure_empty_folders_and_exit(data_dir, canonical_classes)
        return

    session, input_name, img_size = load_onnx_session(model_path)
    provider = session.get_providers()[0]

    print("=" * 74)
    print("🧪 AgroVision Line 04 — تقييم خارجي دقيق (مرة واحدة لكل صورة بدون تكرار)")
    print("=" * 74)
    print(f"النموذج     : {model_path.name} ({provider}) | المقاس: {img_size}x{img_size}")
    print(f"الفئات      : {classes_map}")
    print(f"مجلد الصور  : {data_dir}")
    print(f"عدد الصور   : {len(images)}")
    print(f"الوضع       : {args.mode}")
    print()

    modes = ["direct", "conveyor"] if args.mode == "both" else [args.mode]
    all_results: List[Dict] = []
    report_blocks: List[str] = []

    for m in modes:
        res = evaluate_mode(
            mode=m,
            images=images,
            session=session,
            input_name=input_name,
            img_size=img_size,
            classes_map=classes_map,
            output_dir=output_dir,
        )
        all_results.append(res)
        block = format_report(res)
        report_blocks.append(block)
        print(block)
        print()

    if len(all_results) == 2:
        d_res, c_res = all_results[0], all_results[1]
        comp_lines = [
            "=" * 74,
            "⚖️ مقارنة سريعة بين الوضعين (Direct vs Conveyor ROI)",
            "=" * 74,
            f"  - Direct   : {d_res['correct']}/{d_res['total']} ({d_res['accuracy']:.2f}%) | Macro-F1: {d_res['macro_f1']:.2f}% | Avg: {d_res['avg_ms']:.2f} ms",
            f"  - Conveyor : {c_res['correct']}/{c_res['total']} ({c_res['accuracy']:.2f}%) | Macro-F1: {c_res['macro_f1']:.2f}% | Avg: {c_res['avg_ms']:.2f} ms",
            "=" * 74,
        ]
        comp_block = "\n".join(comp_lines)
        report_blocks.append(comp_block)
        print(comp_block)

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "external_eval_summary.txt"
    header = (
        f"AgroVision Line 04 - External Evaluation Summary\n"
        f"Model: {model_path.name} ({provider})\n"
        f"Data Dir: {data_dir}\n"
        f"Total Discovered Images: {len(images)}\n\n"
    )
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(header + "\n\n".join(report_blocks) + "\n")

    print(f"\n📄 تم حفظ الملخص النصي الكامل في: {summary_path}")


if __name__ == "__main__":
    main()
