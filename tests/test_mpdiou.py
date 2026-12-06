"""Unit tests for MPDIoU computation and BboxLoss CIoU/MPDIoU switch."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from ultralytics import YOLO
from ultralytics.utils.loss import bbox_mpdiou, v8DetectionLoss


def test_mpdiou_hand_computed_example():
    # Box1: [1, 1, 5, 5] (area=16), Box2: [2, 2, 6, 6] (area=16)
    # Inter: [2, 2, 5, 5] -> 3*3 = 9; Union = 16 + 16 - 9 = 23 -> IoU = 9/23
    # d1^2 = (1-2)^2 + (1-2)^2 = 2; d2^2 = (5-6)^2 + (5-6)^2 = 2
    # Image w=10, h=10 -> w^2 + h^2 = 200
    # Expected MPDIoU = 9/23 - 4/200 = 9/23 - 0.02
    box1 = torch.tensor([[1.0, 1.0, 5.0, 5.0]])
    box2 = torch.tensor([[2.0, 2.0, 6.0, 6.0]])
    expected = (9.0 / 23.0) - (4.0 / 200.0)
    got = bbox_mpdiou(box1, box2, xywh=False, img_wh=(10.0, 10.0))
    assert float(got.item()) == pytest.approx(expected, abs=1e-5)


def test_mpdiou_identical_boxes_is_one():
    box = torch.tensor([[10.0, 20.0, 50.0, 80.0]])
    got = bbox_mpdiou(box, box, xywh=False, img_wh=(640.0, 640.0))
    assert float(got.item()) == pytest.approx(1.0, abs=1e-5)


def test_bbox_loss_toggle_changes_box_loss():
    from pathlib import Path

    cfg = Path(__file__).resolve().parent.parent / "configs" / "yolov8-baseline.yaml"
    m = YOLO(str(cfg)).model
    m.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    m.train()

    torch.manual_seed(0)
    x = torch.randn(2, 3, 320, 320)
    batch = {
        "batch_idx": torch.tensor([0.0, 1.0]),
        "cls": torch.tensor([[0.0], [3.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.3, 0.4, 0.15, 0.2]]),
    }

    with torch.no_grad():
        preds = m(x)

    os.environ["RCM_USE_MPDIOU"] = "0"
    loss_ciou, _ = v8DetectionLoss(m)(preds, batch)

    os.environ["RCM_USE_MPDIOU"] = "1"
    loss_mpdiou, _ = v8DetectionLoss(m)(preds, batch)
    os.environ["RCM_USE_MPDIOU"] = "0"

    assert float(loss_ciou[0]) != pytest.approx(float(loss_mpdiou[0]), abs=1e-6)
    assert float(loss_ciou[1]) == pytest.approx(float(loss_mpdiou[1]), abs=1e-6)
