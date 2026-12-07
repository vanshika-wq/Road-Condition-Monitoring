"""End-to-end Kaggle training & test-set evaluation script for RDD2022 ablation.

Prepares the 4-class RDD2022 dataset (excluding Norway and lane-line blur),
patches Ultralytics idempotently, trains a chosen variant with identical
hyperparameters, evaluates on the TEST split, benchmarks T4 FPS, and exports
a standardized JSON file into `results/<variant>.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

# Old RDD2022 YOLO class IDs -> 4-class mapping (drops class 3: lane-line blur)
CLASS_REMAP = {0: 0, 1: 1, 2: 2, 4: 3}
CLASS_NAMES = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}

VARIANTS = {
    "baseline": {
        "display_name": "YOLOv8n (Baseline)",
        "config": "configs/yolov8-baseline.yaml",
        "dat": False,
        "slim_neck": False,
        "mpdiou": False,
    },
    "dat": {
        "display_name": "+DAT (C2f_DAttn)",
        "config": "configs/yolov8-dat.yaml",
        "dat": True,
        "slim_neck": False,
        "mpdiou": False,
    },
    "slim": {
        "display_name": "+Slim-neck (GSConv+VoVGSCSP)",
        "config": "configs/yolov8-slim.yaml",
        "dat": False,
        "slim_neck": True,
        "mpdiou": False,
    },
    "mpdiou": {
        "display_name": "+MPDIoU",
        "config": "configs/yolov8-baseline.yaml",
        "dat": False,
        "slim_neck": False,
        "mpdiou": True,
    },
    "dat_slim": {
        "display_name": "+DAT +Slim-neck",
        "config": "configs/yolov8-dat-slim.yaml",
        "dat": True,
        "slim_neck": True,
        "mpdiou": False,
    },
    "final": {
        "display_name": "Final (+DAT +Slim-neck +MPDIoU)",
        "config": "configs/yolov8-dat-slim.yaml",
        "dat": True,
        "slim_neck": True,
        "mpdiou": True,
    },
}


def find_rdd_split(explicit_root: str | None = None) -> Path:
    """Locate RDD_SPLIT directory under Kaggle inputs or a user-provided path."""
    if explicit_root:
        p = Path(explicit_root)
        if (p / "train" / "images").exists():
            return p
        if (p / "RDD_SPLIT" / "train" / "images").exists():
            return p / "RDD_SPLIT"
        raise FileNotFoundError(f"Could not find train/images under {explicit_root}")

    candidates = [
        Path("/kaggle/input/rdd-2022/RDD_SPLIT"),
        Path("/kaggle/input/rdd2022/RDD_SPLIT"),
    ]
    for cand in candidates:
        if (cand / "train" / "images").exists():
            return cand

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for match in kaggle_input.rglob("RDD_SPLIT"):
            if (match / "train" / "images").exists():
                return match

    raise FileNotFoundError("Could not locate RDD_SPLIT. Pass --data-root explicitly.")


def remap_label_file(src_lbl: Path, dst_lbl: Path) -> int:
    """Remap YOLO label IDs {0:0, 1:1, 2:2, 4:3} and drop class 3."""
    if not src_lbl.exists():
        dst_lbl.write_text("", encoding="utf-8")
        return 0

    kept_lines: list[str] = []
    for raw in src_lbl.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        old_id = int(float(parts[0]))
        if old_id not in CLASS_REMAP:
            continue
        new_id = CLASS_REMAP[old_id]
        kept_lines.append(f"{new_id} " + " ".join(parts[1:5]))

    dst_lbl.write_text("\n".join(kept_lines) + ("\n" if kept_lines else ""), encoding="utf-8")
    return len(kept_lines)


def prepare_rdd4(src_split_dir: Path, dst_dir: Path) -> Path:
    """Copy images (excluding Norway) and remap labels into dst_dir/{train,val,test}."""
    yaml_path = dst_dir / "data.yaml"
    marker = dst_dir / ".prepared_ok"
    if marker.exists() and yaml_path.exists():
        print(f"[dataset] Reusing existing prepared dataset at {dst_dir}")
        return yaml_path

    counts: dict[str, int] = {}
    for split in ("train", "val", "test"):
        src_imgs = src_split_dir / split / "images"
        src_lbls = src_split_dir / split / "labels"
        dst_imgs = dst_dir / split / "images"
        dst_lbls = dst_dir / split / "labels"
        dst_imgs.mkdir(parents=True, exist_ok=True)
        dst_lbls.mkdir(parents=True, exist_ok=True)

        copied = 0
        for img_path in sorted(src_imgs.iterdir()):
            if not img_path.is_file():
                continue
            if img_path.name.lower().startswith("norway"):
                continue
            target_img = dst_imgs / img_path.name
            if not target_img.exists():
                shutil.copy2(img_path, target_img)
            remap_label_file(src_lbls / f"{img_path.stem}.txt", dst_lbls / f"{img_path.stem}.txt")
            copied += 1
        counts[split] = copied
        print(f"[dataset] {split}: {copied} images prepared")

    data_cfg = {
        "path": str(dst_dir),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 4,
        "names": CLASS_NAMES,
    }
    yaml_path.write_text(yaml.safe_dump(data_cfg, sort_keys=False), encoding="utf-8")
    marker.write_text(json.dumps(counts), encoding="utf-8")
    return yaml_path


def benchmark_fps(model_nn: torch.nn.Module, imgsz: int, device: str, warmup: int = 20, runs: int = 100) -> float:
    """Measure pure model forward-pass FPS on the target device."""
    dev = torch.device("cuda:0" if device != "cpu" and torch.cuda.is_available() else "cpu")
    model_nn = model_nn.to(dev).eval()
    dummy = torch.randn(1, 3, imgsz, imgsz, device=dev)

    with torch.no_grad():
        for _ in range(warmup):
            _ = model_nn(dummy)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model_nn(dummy)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
    return round(runs / max(elapsed, 1e-9), 2)


def run_training(args: argparse.Namespace) -> Path:
    spec = VARIANTS[args.variant]

    # 1. Patch Ultralytics before importing YOLO
    patch_script = REPO_ROOT / "tools" / "patch_ultralytics.py"
    subprocess.run([sys.executable, str(patch_script)], check=True)
    subprocess.run([sys.executable, str(patch_script), "--check"], check=True)

    # 2. Configure MPDIoU toggle via env var
    os.environ["RCM_USE_MPDIOU"] = "1" if spec["mpdiou"] else "0"
    print(f"[config] variant={args.variant} | RCM_USE_MPDIOU={os.environ['RCM_USE_MPDIOU']}")

    from ultralytics import YOLO

    # 3. Prepare dataset unless skipped
    if args.data_yaml:
        data_yaml = Path(args.data_yaml)
    else:
        src_split = find_rdd_split(args.data_root)
        data_yaml = prepare_rdd4(src_split, Path(args.work_dir) / "rdd4")

    project_dir = Path(args.work_dir) / "runs"
    run_name = f"rdd4_{args.variant}"
    last_ckpt = project_dir / run_name / "weights" / "last.pt"

    epochs = 2 if args.smoke_test else args.epochs
    fraction = 0.1 if args.smoke_test else 1.0
    device = args.device or ("0" if torch.cuda.is_available() else "cpu")

    # 4. Build or resume model
    if args.resume and last_ckpt.exists():
        print(f"[train] Resuming from {last_ckpt}")
        model = YOLO(str(last_ckpt))
        model.train(resume=True)
    else:
        cfg_path = REPO_ROOT / spec["config"]
        model = YOLO(str(cfg_path))
        if not args.no_pretrained:
            pretrained_weights = REPO_ROOT / "yolov8n.pt"
            ckpt_arg = str(pretrained_weights) if pretrained_weights.exists() else "yolov8n.pt"
            try:
                model.load(ckpt_arg)
                print(f"[train] Loaded matching pretrained weights from {ckpt_arg}")
            except Exception as exc:
                print(f"[warn] Pretrained transfer skipped ({exc}); training from scratch.")

        model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            optimizer="SGD",
            lr0=args.lr0,
            cos_lr=True,
            seed=args.seed,
            patience=args.patience,
            deterministic=True,
            fraction=fraction,
            device=device,
            workers=args.workers,
            project=str(project_dir),
            name=run_name,
            exist_ok=True,
        )

    best_pt = project_dir / run_name / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Expected best weights at {best_pt}, but file was not created.")

    # 5. Evaluate on TEST split
    eval_model = YOLO(str(best_pt))
    test_metrics = eval_model.val(
        data=str(data_yaml),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        plots=True,
    )

    ap50_list = [float(x) for x in test_metrics.box.ap50]
    ap50_per_class = {CLASS_NAMES[i]: round(ap50_list[i], 4) for i in range(min(4, len(ap50_list)))}
    n_params = sum(p.numel() for p in eval_model.model.parameters())
    weights_mb = round(best_pt.stat().st_size / 1_000_000, 2)
    fps = benchmark_fps(eval_model.model, args.imgsz, device)

    payload = {
        "variant": args.variant,
        "display_name": spec["display_name"],
        "config": spec["config"],
        "dat": spec["dat"],
        "slim_neck": spec["slim_neck"],
        "mpdiou": spec["mpdiou"],
        "epochs": epochs,
        "smoke_test": bool(args.smoke_test),
        "imgsz": args.imgsz,
        "batch": args.batch,
        "optimizer": "SGD",
        "lr0": args.lr0,
        "cos_lr": True,
        "seed": args.seed,
        "split": "test",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "metrics": {
            "precision": round(float(test_metrics.box.mp), 4),
            "recall": round(float(test_metrics.box.mr), 4),
            "mAP50": round(float(test_metrics.box.map50), 4),
            "mAP50_95": round(float(test_metrics.box.map), 4),
            "ap50_per_class": ap50_per_class,
        },
        "efficiency": {
            "fps_t4": fps,
            "params_m": round(n_params / 1e6, 3),
            "weights_mb": weights_mb,
        },
    }

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"{args.variant}.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Copy best.pt and result JSON alongside work_dir/saved_weights for easy Kaggle download
    saved_dir = Path(args.work_dir) / "saved_weights"
    saved_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, saved_dir / f"{args.variant}_best.pt")
    shutil.copy2(out_json, saved_dir / f"{args.variant}.json")

    print(f"[done] Saved test results to {out_json}")
    print(json.dumps(payload, indent=2))
    return out_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train & evaluate RDD2022 YOLOv8 ablation variants on Kaggle.")
    parser.add_argument("--variant", required=True, choices=list(VARIANTS.keys()), help="Ablation variant to train.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--data-root", type=str, default=None, help="Path to RDD_SPLIT folder.")
    parser.add_argument("--data-yaml", type=str, default=None, help="Optional prebuilt data.yaml (skips prep).")
    parser.add_argument("--work-dir", type=str, default="/kaggle/working")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt if available.")
    parser.add_argument("--smoke-test", action="store_true", help="Quick check: epochs=2, fraction=0.1.")
    parser.add_argument("--no-pretrained", action="store_true", help="Do not load yolov8n.pt weights.")
    return parser.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
