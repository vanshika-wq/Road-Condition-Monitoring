"""Idempotent patcher for Ultralytics custom modules (DAT, Slim-neck) and MPDIoU loss.

Usage:
    python tools/patch_ultralytics.py           # Apply/upgrade patches in installed ultralytics
    python tools/patch_ultralytics.py --check   # Verify patches without modifying files
    python tools/patch_ultralytics.py --ultralytics-dir /path/to/ultralytics
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import sys
from pathlib import Path

CONV_MARKER = ("# >>> RCM_PATCH_START GSCONV >>>", "# <<< RCM_PATCH_END GSCONV <<<")
BLOCK_MARKER = ("# >>> RCM_PATCH_START BLOCKS >>>", "# <<< RCM_PATCH_END BLOCKS <<<")
INIT_IMPORT_MARKER = ("# >>> RCM_PATCH_START INIT_IMPORTS >>>", "# <<< RCM_PATCH_END INIT_IMPORTS <<<")
INIT_ALL_MARKER = ("# >>> RCM_PATCH_START INIT_ALL >>>", "# <<< RCM_PATCH_END INIT_ALL <<<")
TASKS_IMPORT_MARKER = ("# >>> RCM_PATCH_START TASKS_IMPORTS >>>", "# <<< RCM_PATCH_END TASKS_IMPORTS <<<")
MPDIOU_FN_MARKER = ("# >>> RCM_PATCH_START MPDIOU >>>", "# <<< RCM_PATCH_END MPDIOU <<<")
MPDIOU_FWD_MARKER = ("# >>> RCM_PATCH_START BBOX_LOSS_MPDIOU >>>", "# <<< RCM_PATCH_END BBOX_LOSS_MPDIOU <<<")

GSCONV_CODE = f"""{CONV_MARKER[0]}
class GSConv(nn.Module):
    \"\"\"Ghost-Shuffle Convolution (GSConv) used in Slim-neck.\"\"\"

    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1, p: int | None = None, g: int = 1, act: bool = True):
        super().__init__()
        c_ = c2 // 2
        self.cv1 = Conv(c1, c_, k, s, p, g, act=act)
        self.cv2 = Conv(c_, c_, 5, 1, None, c_, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.cv1(x)
        x2 = torch.cat((x1, self.cv2(x1)), 1)
        b, n, h, w = x2.size()
        # Channel shuffle across the dense conv and depthwise conv halves
        return x2.view(b, 2, n // 2, h, w).transpose(1, 2).contiguous().view(b, n, h, w)
{CONV_MARKER[1]}"""

BLOCKS_CODE = f"""{BLOCK_MARKER[0]}
class GSBottleneck(nn.Module):
    \"\"\"GSBottleneck module used inside VoVGSCSP for Slim-neck.\"\"\"

    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 1, e: float = 0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.conv_lighting = nn.Sequential(
            GSConv(c1, c_, 1, 1),
            GSConv(c_, c2, k, s, act=False),
        )
        self.shortcut = Conv(c1, c2, 1, 1, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_lighting(x) + self.shortcut(x)


class VoVGSCSP(nn.Module):
    \"\"\"VoVGSCSP cross-stage partial module replacing C2f in Slim-neck.\"\"\"

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.gsb = nn.Sequential(*(GSBottleneck(c_, c_, e=1.0) for _ in range(n)))
        self.cv3 = Conv(2 * c_, c2, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(torch.cat((self.gsb(self.cv1(x)), self.cv2(x)), 1))


class DeformableAttention(nn.Module):
    \"\"\"Deformable attention with learned 2D sampling offsets (AMP-safe).\"\"\"

    def __init__(self, dim: int, n_heads: int = 4, n_points: int = 4):
        super().__init__()
        if dim % n_heads != 0:
            n_heads = 1
        self.n_heads = n_heads
        self.n_points = n_points
        self.head_dim = dim // n_heads

        self.offset_proj = nn.Conv2d(dim, n_heads * n_points * 2, kernel_size=3, padding=1)
        self.value_proj = nn.Conv2d(dim, dim, kernel_size=1)
        self.output_proj = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        value = self.value_proj(x)
        offsets = self.offset_proj(x)

        ys, xs = torch.meshgrid(
            torch.linspace(-1, 1, H, device=x.device, dtype=value.dtype),
            torch.linspace(-1, 1, W, device=x.device, dtype=value.dtype),
            indexing="ij",
        )
        base_grid = torch.stack([xs, ys], dim=-1)  # (H, W, 2)

        # Vectorized sampling over all heads and points in one grid_sample call
        offsets = offsets.view(B, self.n_heads, self.n_points, 2, H, W)
        offsets = offsets.permute(0, 1, 2, 4, 5, 3).to(value.dtype) * 0.1
        grid = (base_grid.view(1, 1, 1, H, W, 2) + offsets).clamp(-1, 1)
        grid = grid.reshape(B * self.n_heads * self.n_points, H, W, 2)

        val_heads = value.view(B, self.n_heads, self.head_dim, H, W)
        val_rep = val_heads.unsqueeze(2).expand(-1, -1, self.n_points, -1, -1, -1)
        val_rep = val_rep.reshape(B * self.n_heads * self.n_points, self.head_dim, H, W)

        sampled = F.grid_sample(val_rep, grid, align_corners=True, mode="bilinear")
        out = sampled.view(B, self.n_heads, self.n_points, self.head_dim, H, W).mean(dim=2)
        out = out.reshape(B, C, H, W)
        return self.output_proj(out)


class BottleneckDA(nn.Module):
    \"\"\"Conv -> DeformableAttention -> Conv with optional residual connection.\"\"\"

    def __init__(self, c1: int, c2: int, shortcut: bool = True):
        super().__init__()
        self.cv1 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)
        self.attn = DeformableAttention(c2)
        self.cv2 = nn.Conv2d(c2, c2, kernel_size=3, padding=1)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.attn(self.cv1(x)))
        return x + y if self.add else y


class C2f_DAttn(nn.Module):
    \"\"\"C2f block whose bottlenecks use Deformable Attention (BottleneckDA).\"\"\"

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True):
        super().__init__()
        self.c = c2 // 2
        self.cv1 = nn.Conv2d(c1, 2 * self.c, kernel_size=1)
        self.cv2 = nn.Conv2d((2 + n) * self.c, c2, kernel_size=1)
        self.m = nn.ModuleList(BottleneckDA(self.c, self.c, shortcut) for _ in range(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, 1))
        for m in self.m:
            y.append(m(y[-1]))
        return self.cv2(torch.cat(y, 1))
{BLOCK_MARKER[1]}"""

MPDIOU_FN_CODE = f"""{MPDIOU_FN_MARKER[0]}
def bbox_mpdiou(
    box1: torch.Tensor,
    box2: torch.Tensor,
    xywh: bool = False,
    img_wh: tuple[float, float] | tuple[torch.Tensor, torch.Tensor] | None = None,
    eps: float = 1e-7,
) -> torch.Tensor:
    \"\"\"Compute Minimum Point Distance IoU (MPDIoU) between box1 and box2.

    MPDIoU = IoU - d1^2 / (w^2 + h^2) - d2^2 / (w^2 + h^2)
    where d1, d2 are Euclidean distances between top-left and bottom-right corners.
    \"\"\"
    if xywh:
        x1, y1, w1, h1 = box1.chunk(4, -1)
        x2, y2, w2, h2 = box2.chunk(4, -1)
        b1_x1, b1_y1, b1_x2, b1_y2 = x1 - w1 / 2, y1 - h1 / 2, x1 + w1 / 2, y1 + h1 / 2
        b2_x1, b2_y1, b2_x2, b2_y2 = x2 - w2 / 2, y2 - h2 / 2, x2 + w2 / 2, y2 + h2 / 2
    else:
        b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, -1)
        b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, -1)

    inter = (torch.minimum(b1_x2, b2_x2) - torch.maximum(b1_x1, b2_x1)).clamp_(0) * (
        torch.minimum(b1_y2, b2_y2) - torch.maximum(b1_y1, b2_y1)
    ).clamp_(0)

    area1 = (b1_x2 - b1_x1).clamp(min=0) * (b1_y2 - b1_y1).clamp(min=0)
    area2 = (b2_x2 - b2_x1).clamp(min=0) * (b2_y2 - b2_y1).clamp(min=0)
    union = area1 + area2 - inter + eps
    iou = inter / union

    d1_sq = (b1_x1 - b2_x1).pow(2) + (b1_y1 - b2_y1).pow(2)
    d2_sq = (b1_x2 - b2_x2).pow(2) + (b1_y2 - b2_y2).pow(2)

    if img_wh is not None:
        w_ref, h_ref = img_wh[0], img_wh[1]
        denom = w_ref * w_ref + h_ref * h_ref + eps
    else:
        cw = torch.maximum(b1_x2, b2_x2) - torch.minimum(b1_x1, b2_x1)
        ch = torch.maximum(b1_y2, b2_y2) - torch.minimum(b1_y1, b2_y1)
        denom = cw.pow(2) + ch.pow(2) + eps

    return iou - (d1_sq + d2_sq) / denom
{MPDIOU_FN_MARKER[1]}"""

MPDIOU_FWD_CODE = f"""        {MPDIOU_FWD_MARKER[0]}
        use_mpdiou = getattr(self, "use_mpdiou", False) or os.environ.get("RCM_USE_MPDIOU", "0").lower() in {{
            "1",
            "true",
            "yes",
        }}
        if use_mpdiou:
            stride_fg = stride.expand(pred_bboxes.shape[0], -1, -1)[fg_mask]
            iou = bbox_mpdiou(
                pred_bboxes[fg_mask] * stride_fg,
                target_bboxes[fg_mask] * stride_fg,
                xywh=False,
                img_wh=(imgsz[1], imgsz[0]),
            )
        else:
            iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)
        {MPDIOU_FWD_MARKER[1]}"""


def find_ultralytics_dir(explicit_dir: str | None = None) -> Path:
    """Locate the installed ultralytics package directory without importing settings."""
    if explicit_dir:
        pkg = Path(explicit_dir).resolve()
        if not (pkg / "nn" / "tasks.py").exists():
            raise FileNotFoundError(f"Not a valid ultralytics package directory: {pkg}")
        return pkg

    spec = importlib.util.find_spec("ultralytics")
    if spec is None or spec.origin is None:
        raise RuntimeError("ultralytics package is not installed in this Python environment.")
    return Path(spec.origin).resolve().parent


def _replace_marker_block(text: str, marker: tuple[str, str], replacement: str) -> tuple[str, bool]:
    """Replace an existing marker-delimited block if present."""
    start, end = marker
    pattern = re.compile(rf"[ \t]*{re.escape(start)}.*?{re.escape(end)}", re.DOTALL)
    if pattern.search(text):
        return pattern.sub(replacement, text, count=1), True
    return text, False


def _strip_top_level_class_or_def(text: str, kind: str, name: str) -> str:
    """Remove an un-marked top-level class or def block by indentation."""
    pattern = re.compile(rf"^{kind} {re.escape(name)}\b.*?(?=\n(?:class |def |if __name__)|\Z)", re.MULTILINE | re.DOTALL)
    return pattern.sub("", text).rstrip() + "\n"


def _ensure_in_tuple(text: str, tuple_name: str, items: list[str]) -> str:
    """Ensure all items appear in a module-level __all__ = (...) tuple."""
    pattern = re.compile(rf"({re.escape(tuple_name)}\s*=\s*\()(.*?)(\n\))", re.DOTALL)
    m = pattern.search(text)
    if not m:
        return text
    body = m.group(2)
    for item in items:
        if f'"{item}"' not in body and f"'{item}'" not in body:
            body += f'\n    "{item}",'
    return text[: m.start()] + m.group(1) + body + m.group(3) + text[m.end() :]


def _ensure_in_set(text: str, set_name: str, items: list[str]) -> str:
    """Ensure all bare identifiers appear inside a frozenset({...}) block."""
    pattern = re.compile(
        rf"({re.escape(set_name)}\s*=\s*frozenset\(\s*(?:#[^\n]*\n\s*)?\{{)(.*?)(\n\s*\}}\s*\))",
        re.DOTALL,
    )
    m = pattern.search(text)
    if not m:
        return text
    body = m.group(2)
    for item in items:
        if not re.search(rf"\b{re.escape(item)}\b", body):
            body += f"\n            {item},"
    return text[: m.start()] + m.group(1) + body + m.group(3) + text[m.end() :]


def patch_conv(pkg_dir: Path) -> str:
    path = pkg_dir / "nn" / "modules" / "conv.py"
    text = path.read_text(encoding="utf-8")

    text, replaced = _replace_marker_block(text, CONV_MARKER, GSCONV_CODE)
    if not replaced:
        text = _strip_top_level_class_or_def(text, "class", "GSConv")
        text = text.rstrip() + "\n\n\n" + GSCONV_CODE + "\n"

    text = _ensure_in_tuple(text, "__all__", ["GSConv"])
    return text


def patch_block(pkg_dir: Path) -> str:
    path = pkg_dir / "nn" / "modules" / "block.py"
    text = path.read_text(encoding="utf-8")

    # Ensure GSConv is imported from .conv
    conv_import_re = re.compile(r"(from \.conv import )([^\n]+)")
    m = conv_import_re.search(text)
    if m and "GSConv" not in m.group(2):
        text = text[: m.start(2)] + m.group(2).rstrip() + ", GSConv" + text[m.end(2) :]

    text, replaced = _replace_marker_block(text, BLOCK_MARKER, BLOCKS_CODE)
    if not replaced:
        for cls_name in ("GSBottleneck", "VoVGSCSP", "DeformableAttention", "BottleneckDA", "C2f_DAttn"):
            text = _strip_top_level_class_or_def(text, "class", cls_name)
        text = text.rstrip() + "\n\n\n" + BLOCKS_CODE + "\n"

    text = _ensure_in_tuple(text, "__all__", ["GSBottleneck", "VoVGSCSP", "DeformableAttention", "BottleneckDA", "C2f_DAttn"])
    return text


def patch_modules_init(pkg_dir: Path) -> str:
    path = pkg_dir / "nn" / "modules" / "__init__.py"
    text = path.read_text(encoding="utf-8")

    import_snippet = (
        f"{INIT_IMPORT_MARKER[0]}\n"
        "from .block import BottleneckDA, C2f_DAttn, DeformableAttention, GSBottleneck, VoVGSCSP\n"
        "from .conv import GSConv\n"
        f"{INIT_IMPORT_MARKER[1]}"
    )
    text, replaced = _replace_marker_block(text, INIT_IMPORT_MARKER, import_snippet)
    if not replaced:
        text = text.rstrip() + "\n\n" + import_snippet + "\n"

    all_snippet = (
        f"{INIT_ALL_MARKER[0]}\n"
        '__all__ = tuple(dict.fromkeys((*__all__, "GSConv", "GSBottleneck", "VoVGSCSP", "DeformableAttention", "BottleneckDA", "C2f_DAttn")))\n'
        f"{INIT_ALL_MARKER[1]}"
    )
    text, replaced_all = _replace_marker_block(text, INIT_ALL_MARKER, all_snippet)
    if not replaced_all:
        text = text.rstrip() + "\n\n" + all_snippet + "\n"
    return text


def patch_tasks(pkg_dir: Path) -> str:
    path = pkg_dir / "nn" / "tasks.py"
    text = path.read_text(encoding="utf-8")

    import_snippet = (
        f"{TASKS_IMPORT_MARKER[0]}\n"
        "from ultralytics.nn.modules import C2f_DAttn, GSBottleneck, GSConv, VoVGSCSP\n"
        f"{TASKS_IMPORT_MARKER[1]}"
    )
    text, replaced = _replace_marker_block(text, TASKS_IMPORT_MARKER, import_snippet)
    if not replaced:
        anchor = "from ultralytics.utils import ("
        if anchor not in text:
            raise RuntimeError("Could not find import anchor in ultralytics/nn/tasks.py")
        text = text.replace(anchor, import_snippet + "\n" + anchor, 1)

    # Remove any legacy manual elif branch that skipped width scaling
    legacy_branch = re.compile(
        r"\n[ \t]*elif m in \{GSConv, GSBottleneck, VoVGSCSP\}:\s*\n[ \t]*c1 = ch\[f\]\s*\n[ \t]*c2 = args\[0\]\s*\n[ \t]*args = \[c1, c2, \*args\[1:\]\]",
        re.MULTILINE,
    )
    text = legacy_branch.sub("", text)

    text = _ensure_in_set(text, "base_modules", ["C2f_DAttn", "GSConv", "GSBottleneck", "VoVGSCSP"])
    text = _ensure_in_set(text, "repeat_modules", ["C2f_DAttn", "VoVGSCSP"])
    return text


def patch_loss(pkg_dir: Path) -> str:
    path = pkg_dir / "utils" / "loss.py"
    text = path.read_text(encoding="utf-8")

    if not re.search(r"^import os\b", text, re.MULTILINE):
        text = text.replace("import math\n", "import math\nimport os\n", 1)

    text, replaced_fn = _replace_marker_block(text, MPDIOU_FN_MARKER, MPDIOU_FN_CODE)
    if not replaced_fn:
        text = _strip_top_level_class_or_def(text, "def", "bbox_mpdiou")
        anchor = "class BboxLoss(nn.Module):"
        if anchor not in text:
            raise RuntimeError("Could not find BboxLoss in ultralytics/utils/loss.py")
        text = text.replace(anchor, MPDIOU_FN_CODE + "\n\n\n" + anchor, 1)

    text, replaced_fwd = _replace_marker_block(text, MPDIOU_FWD_MARKER, MPDIOU_FWD_CODE)
    if not replaced_fwd:
        old_ciou = re.compile(
            r"^[ \t]*iou = bbox_(?:iou|mpdiou)\([^\n]+\)\s*$",
            re.MULTILINE,
        )
        if not old_ciou.search(text):
            raise RuntimeError("Could not find BboxLoss iou computation line in ultralytics/utils/loss.py")
        text = old_ciou.sub(MPDIOU_FWD_CODE, text, count=1)

    return text


def apply_patches(pkg_dir: Path) -> dict[Path, bool]:
    """Apply all patches idempotently and return a map of file -> changed."""
    targets = [
        (pkg_dir / "nn" / "modules" / "conv.py", patch_conv(pkg_dir)),
        (pkg_dir / "nn" / "modules" / "block.py", patch_block(pkg_dir)),
        (pkg_dir / "nn" / "modules" / "__init__.py", patch_modules_init(pkg_dir)),
        (pkg_dir / "nn" / "tasks.py", patch_tasks(pkg_dir)),
        (pkg_dir / "utils" / "loss.py", patch_loss(pkg_dir)),
    ]
    changed: dict[Path, bool] = {}
    for path, new_text in targets:
        old_text = path.read_text(encoding="utf-8")
        if old_text != new_text:
            path.write_text(new_text, encoding="utf-8")
            changed[path] = True
        else:
            changed[path] = False
    return changed


def check_patches(pkg_dir: Path) -> tuple[bool, list[str]]:
    """Verify all patches are present and active without modifying files."""
    errors: list[str] = []
    checks = [
        (pkg_dir / "nn" / "modules" / "conv.py", [CONV_MARKER[0], "class GSConv"]),
        (pkg_dir / "nn" / "modules" / "block.py", [BLOCK_MARKER[0], "class GSBottleneck", "class VoVGSCSP", "class C2f_DAttn"]),
        (pkg_dir / "nn" / "modules" / "__init__.py", [INIT_IMPORT_MARKER[0], INIT_ALL_MARKER[0]]),
        (pkg_dir / "nn" / "tasks.py", [TASKS_IMPORT_MARKER[0]]),
        (pkg_dir / "utils" / "loss.py", [MPDIOU_FN_MARKER[0], MPDIOU_FWD_MARKER[0], "RCM_USE_MPDIOU"]),
    ]
    for path, tokens in checks:
        text = path.read_text(encoding="utf-8")
        for tok in tokens:
            if tok not in text:
                errors.append(f"Missing '{tok}' in {path}")

    tasks_text = (pkg_dir / "nn" / "tasks.py").read_text(encoding="utf-8")
    if "elif m in {GSConv, GSBottleneck, VoVGSCSP}:" in tasks_text:
        errors.append(f"Legacy unscaled GSConv/VoVGSCSP branch still present in {pkg_dir / 'nn' / 'tasks.py'}")

    for mod_name in ("C2f_DAttn", "GSConv", "GSBottleneck", "VoVGSCSP"):
        m_base = re.search(
            r"base_modules\s*=\s*frozenset\(\s*(?:#[^\n]*\n\s*)?\{(.*?)\}\s*\)",
            tasks_text,
            re.DOTALL,
        )
        if not m_base or not re.search(rf"\b{re.escape(mod_name)}\b", m_base.group(1)):
            errors.append(f"{mod_name} missing from base_modules in tasks.py")
    for mod_name in ("C2f_DAttn", "VoVGSCSP"):
        m_rep = re.search(
            r"repeat_modules\s*=\s*frozenset\(\s*(?:#[^\n]*\n\s*)?\{(.*?)\}\s*\)",
            tasks_text,
            re.DOTALL,
        )
        if not m_rep or not re.search(rf"\b{re.escape(mod_name)}\b", m_rep.group(1)):
            errors.append(f"{mod_name} missing from repeat_modules in tasks.py")

    # Verify runtime imports against the target package if not overridden
    try:
        if "YOLO_CONFIG_DIR" not in os.environ:
            os.environ["YOLO_CONFIG_DIR"] = os.path.join(os.path.expanduser("~"), ".config")
        sys.path.insert(0, str(pkg_dir.parent))
        import importlib
        mods = importlib.import_module("ultralytics.nn.modules")
        loss_mod = importlib.import_module("ultralytics.utils.loss")
        for sym in ("GSConv", "GSBottleneck", "VoVGSCSP", "DeformableAttention", "BottleneckDA", "C2f_DAttn"):
            if not hasattr(mods, sym):
                errors.append(f"ultralytics.nn.modules missing symbol: {sym}")
        if not hasattr(loss_mod, "bbox_mpdiou"):
            errors.append("ultralytics.utils.loss missing symbol: bbox_mpdiou")
    except Exception as exc:
        errors.append(f"Runtime import verification failed: {exc}")

    return len(errors) == 0, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Patch Ultralytics with DAT, Slim-neck, and MPDIoU.")
    parser.add_argument("--check", action="store_true", help="Only verify patches without editing files.")
    parser.add_argument("--ultralytics-dir", type=str, default=None, help="Explicit path to ultralytics package.")
    args = parser.parse_args()

    pkg_dir = find_ultralytics_dir(args.ultralytics_dir)
    if args.check:
        ok, errors = check_patches(pkg_dir)
        if ok:
            print(f"[OK] Ultralytics at {pkg_dir} passes all patch checks.")
            return 0
        print(f"[FAIL] Ultralytics at {pkg_dir} failed patch checks:")
        for err in errors:
            print(f"  - {err}")
        return 1

    changed = apply_patches(pkg_dir)
    for path, did_change in changed.items():
        status = "updated" if did_change else "unchanged"
        print(f"[{status}] {path}")

    ok, errors = check_patches(pkg_dir)
    if not ok:
        print("[FAIL] Verification after patching failed:")
        for err in errors:
            print(f"  - {err}")
        return 1

    print(f"[OK] Successfully patched and verified {pkg_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
