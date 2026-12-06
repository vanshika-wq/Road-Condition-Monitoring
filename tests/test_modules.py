"""Unit tests for custom DAT and Slim-neck modules and YAML model builds."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from ultralytics import YOLO
from ultralytics.nn.modules import BottleneckDA, C2f_DAttn, DeformableAttention, GSBottleneck, GSConv, VoVGSCSP

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_deformable_attention_shape_and_grad():
    mod = DeformableAttention(dim=64, n_heads=4, n_points=4)
    x = torch.randn(2, 64, 16, 16, requires_grad=True)
    y = mod(x)
    assert y.shape == (2, 64, 16, 16)
    y.sum().backward()
    assert x.grad is not None


def test_bottleneck_da_and_c2f_dattn_shapes():
    b = BottleneckDA(64, 64, shortcut=True)
    x = torch.randn(1, 64, 20, 20)
    assert b(x).shape == (1, 64, 20, 20)

    c2f = C2f_DAttn(128, 128, n=2, shortcut=True)
    x2 = torch.randn(1, 128, 20, 20)
    assert c2f(x2).shape == (1, 128, 20, 20)


def test_slim_neck_module_shapes():
    x = torch.randn(2, 64, 32, 32)
    assert GSConv(64, 128, k=3, s=2)(x).shape == (2, 128, 16, 16)
    assert GSBottleneck(64, 64)(x).shape == (2, 64, 32, 32)
    assert VoVGSCSP(128, 64, n=1)(torch.randn(2, 128, 32, 32)).shape == (2, 64, 32, 32)


@pytest.mark.parametrize(
    "cfg_name",
    [
        "configs/yolov8-baseline.yaml",
        "configs/yolov8-dat.yaml",
        "configs/yolov8-slim.yaml",
        "configs/yolov8-dat-slim.yaml",
    ],
)
def test_yaml_configs_build_and_forward(cfg_name: str):
    cfg_path = REPO_ROOT / cfg_name
    assert cfg_path.exists()
    model = YOLO(str(cfg_path))
    x = torch.randn(1, 3, 320, 320)
    with torch.no_grad():
        out = model.model(x)
    assert out is not None
