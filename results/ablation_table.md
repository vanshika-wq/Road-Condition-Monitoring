## Ablation Study (50 Epochs, Tesla T4, 4-Class RDD2022 Test Split)

| Model | DAT | Slim-neck | MPDIoU | P | R | mAP50 | mAP50-95 | Params (M) | Weights (MB) | FPS (T4) |
|---|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n (Baseline) | - | - | - | 0.621 | 0.554 | 0.591 | 0.301 | 3.01 | 6.25 | 263.0 |
| +DAT (C2f_DAttn) | Yes | - | - | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| +Slim-neck (GSConv+VoVGSCSP) | - | Yes | - | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| +MPDIoU | - | - | Yes | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| Final (+DAT +Slim-neck +MPDIoU) | Yes | Yes | Yes | Pending | Pending | Pending | Pending | Pending | Pending | Pending |

## Per-Class AP@50 Comparison

| Model | D00 (Longitudinal) | D10 (Transverse) | D20 (Alligator) | D40 (Pothole) | mAP50 |
|---|---:|---:|---:|---:|---:|
| YOLOv8n (Baseline) | 0.650 | 0.573 | 0.674 | 0.467 | 0.591 |
| +DAT (C2f_DAttn) | Pending | Pending | Pending | Pending | Pending |
| +Slim-neck (GSConv+VoVGSCSP) | Pending | Pending | Pending | Pending | Pending |
| +MPDIoU | Pending | Pending | Pending | Pending | Pending |
| Final (+DAT +Slim-neck +MPDIoU) | Pending | Pending | Pending | Pending | Pending |
