# Robot Navigation Detection & Distance Estimation

> **Detect navigation obstacles · Estimate distance · Run efficiently on edge devices**

A complete, modular camera-perception system for robotics navigation. It detects **cones, barriers and stop signs**, estimates their distance from the camera using monocular geometry, and ships with edge-device optimization utilities (quantization, pruning, ONNX export).

---

## Table of Contents

1. [Architecture](#architecture)
2. [Quick Start](#quick-start)
3. [Object Detection](#object-detection)
4. [Distance Estimation](#distance-estimation)
5. [Training on BDD100K](#training-on-bdd100k)
6. [Inference](#inference)
7. [Edge Optimization](#edge-optimization)
8. [Extra Credit Modules](#extra-credit-modules)
9. [Configuration Reference](#configuration-reference)
10. [Repository Layout](#repository-layout)
11. [Development](#development)

---

## Architecture

```
                 ┌────────────────────────────────────────────────────┐
   Camera        │              AppConfig (default.yaml)               │
   Frame RGB     │  camera · classes · detector · distance · optim    │
      │          └────────────────────────────────────────────────────┘
      │
      ▼
 ┌─────────────┐    Detection[]    ┌─────────────────┐   DistanceEstimate[]
 │ ObjectDetector│ ──────────────▶ │ DistanceEstimator│ ──────────────────▶ Annotated frame
 │  (backend)   │                  │  pinhole/ground  │
 │              │                  │  plane / hybrid  │
 └──────┬───────┘                  └─────────────────┘
        │ backends:
        ├── TorchvisionDetector (SSDLite MobileNetV3, Faster-RCNN)
        ├── UltralyticsDetector (YOLOv8 / YOLO11, fine-tunable)
        └── TinyNavDetector     (depthwise-sep. lightweight edge model)

 Optimization pipeline (optimization/):
   baseline_fp32 → pruned_l1_30pct → quantized_int8 (CPU)
                                   → quantized_fp16 (CUDA)
                                   → export_onnx    (TensorRT / ORT)

 Extra credit (geometry/):
   epipolar.py   – Essential / Fundamental matrices, stereo triangulation
   homography.py – DLT homography, Bird's-Eye View warp
   optical_flow.py – Lucas-Kanade patch flow, cone tracking
```

---

## Quick Start

**Requirements:** Python ≥ 3.10

```bash
# 1. Clone and enter the repo
git clone <repo-url>
cd "Robot Navigation Detection"

# 2. Create a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 3. Install (vision + edge + dev extras)
pip install --upgrade pip
pip install -e ".[vision,edge,dev]"

# 4. Smoke-test – verifies the full pipeline with synthetic data
python scripts/smoke_test.py

# 5. Run all tests
pytest -v
```

---

## Object Detection

### Pretrained Backends

Three backends are available, all implementing the same `ObjectDetector` interface:

| Backend | Model | Pretrained on | Use when |
|---|---|---|---|
| `torchvision` | SSDLite MobileNetV3 *(default)* | COCO | Low-latency CPU inference |
| `torchvision` | Faster-RCNN MobileNetV3 / ResNet50 | COCO | Higher accuracy |
| `ultralytics` | YOLOv8n / YOLOv8s | COCO | Fine-tuning on BDD100K |
| `tiny` | TinyNavNet (custom depthwise-sep.) | — | Edge / no-dependency use |

Switch backend in `configs/default.yaml`:

```yaml
detector:
  backend: ultralytics
  model_name: yolov8n.pt
  confidence_threshold: 0.35
```

### Transfer Learning

**Head replacement** – the classification head of SSDLite or Faster-RCNN is swapped for a fresh head sized for 3 navigation classes (+ 1 background):

```python
from robot_nav_detection.detection.backends import TorchvisionDetector
det = TorchvisionDetector(model_name="ssdlite320_mobilenet_v3_large")
# Head now outputs 4 channels: background, cone, barrier, stop_sign
```

**Fine-tuning TinyNavNet on synthetic data:**

```python
from robot_nav_detection.data.synthetic import SyntheticNavDataset
from robot_nav_detection.detection.tiny_detector import TinyNavNet
from robot_nav_detection.detection.trainer import train_tiny_detector

dataset = SyntheticNavDataset(num_samples=1024, image_size=320)
model = TinyNavNet(num_classes=3)
history = train_tiny_detector(model, dataset, epochs=20, lr=1e-3)
```

---

## Distance Estimation

Distance is estimated **geometrically** – no depth-learning model required.

### Pinhole Similar-Triangles

$$Z = \frac{f_y \cdot H_{\text{real}}}{h_{\text{px}}}$$

Where $H_{\text{real}}$ (physical height in metres) is configured per class and $h_{\text{px}}$ is the detected bounding-box height in pixels. The Euclidean range accounts for lateral offset:

$$d = \sqrt{X^2 + Z^2}, \quad X = \frac{(u_{\text{cx}} - c_x) \cdot Z}{f_x}$$

### Ground-Plane Intersection

The bottom-centre of the bounding box is back-projected as a ray and intersected with the ground plane $Y_{\text{world}} = h_{\text{mount}}$:

$$t = \frac{h_{\text{mount}}}{\hat{r}_y}, \quad \mathbf{P} = t \cdot \hat{\mathbf{r}}$$

Useful for objects touching the ground (cones, barriers).

### Hybrid Mode *(default)*

- **Stop signs** (elevated): prefer pinhole estimate.
- **Cones / barriers** (ground-touching): weighted combination: `0.6 × pinhole + 0.4 × ground-plane`.
- Fallback cascade: pinhole → ground-plane → `max_distance_m`.

### Annotation Format

```
Cone, 1.5m
Stop Sign, 3.2m
Barrier, 7.0m
```

Configured known heights and widths (metres):

| Class | H | W |
|---|---|---|
| cone | 0.70 | 0.38 |
| barrier | 1.00 | 1.50 |
| stop_sign | 0.75 | 0.75 |

---

## Training on BDD100K

> BDD100K must be obtained through its [official distribution](https://bdd-data.berkeley.edu/). Data and weights are excluded from this repository.

### Step 1 – Convert labels to YOLO format

```bash
python -m robot_nav_detection.data.bdd100k \
  --labels  data/bdd100k_labels_images_train.json \
  --images  data/bdd100k_images \
  --output  data/bdd_yolo
```

This writes `data/bdd_yolo/data.yaml`, `images/train`, `images/val`, and `labels/{train,val}`. Unsupported BDD100K categories are silently skipped.

> **Note:** Standard BDD100K detection labels use broad traffic categories and may not label isolated cones separately. Supplement with COCO, KITTI or custom annotations for rare classes.

### Step 2 – Fine-tune YOLO

```yaml
# configs/default.yaml
detector:
  backend: ultralytics
  model_name: yolov8n.pt
```

```bash
robot-nav --config configs/default.yaml train \
  --data data/bdd_yolo/data.yaml \
  --epochs 50 --imgsz 640 --batch 16
```

Artifacts land in `runs/detect/nav_detector/`. Update `detector.weights_path` to `best.pt`.

---

## Inference

```bash
# Single image
robot-nav --config configs/default.yaml infer path/to/image.jpg \
  --output outputs/image.jpg

# Video file
robot-nav --config configs/default.yaml infer path/to/video.mp4 \
  --output outputs/video.mp4

# Live camera (index 0)
robot-nav --config configs/default.yaml infer 0 \
  --output outputs/camera.mp4
```

The output draws **labelled bounding boxes** (`Cone, 1.5m`) and an FPS counter. OpenCV is required for video I/O and annotation rendering.

---

## Edge Optimization

### Benchmark

```bash
robot-nav --config configs/default.yaml benchmark \
  --runs 100 --warmup 20 --output outputs/benchmark.md
```

Or via the helper script:

```bash
python scripts/run_benchmark.py --runs 100 --warmup 20
```

### What is benchmarked

| Variant | Description | Device |
|---|---|---|
| `baseline_fp32` | Original FP32 weights | CPU + GPU |
| `pruned_l1_30pct` | 30% L1-unstructured pruning | CPU + GPU |
| `quantized_int8` | Dynamic INT8 post-training quantization | CPU only |
| `quantized_fp16` | FP16 (half-precision) weights | CUDA only |

### Sample benchmark table format

| Variant | Device | FPS ↑ | Mean Latency (ms) ↓ | P95 Latency (ms) ↓ | Size (MB) ↓ | Sparsity (%) | Params |
|---|---|---:|---:|---:|---:|---:|---:|
| `baseline_fp32` | cpu | … | … | … | … | 0.0% | … |
| `pruned_l1_30pct` | cpu | … | … | … | … | 30.0% | … |
| `quantized_int8` | cpu | … | … | … | … | 0.0% | … |

> Actual FPS depends on hardware, batch size, input resolution, and OS load. Benchmark on the **target edge device** (Jetson Nano, Raspberry Pi CM4, etc.) for meaningful comparisons.

### ONNX Export

```python
from robot_nav_detection.optimization.quantization import export_onnx
path = export_onnx(model, (1, 3, 320, 320), "outputs/model.onnx")
```

---

## Extra Credit Modules

All three extra-credit modules are fully implemented and tested.

### Epipolar Geometry (`geometry/epipolar.py`)

Derives the disparity–depth relation for a rectified stereo camera pair:

$$Z = \frac{f_x \cdot B}{d}, \qquad d = u_L - u_R$$

Also computes Essential matrix $E = [t]_\times R$ and Fundamental matrix $F = K^{-T} E K^{-1}$:

```python
from robot_nav_detection.geometry.epipolar import StereoGeometry
stereo = StereoGeometry(fx=721.5, fy=721.5, cx=640, cy=360, baseline_m=0.12)
depth = stereo.disparity_to_depth(disparity_px=8.65)
x, y, z = stereo.triangulate_point((640, 360), (631.35, 360))
```

### Bird's-Eye View Homography (`geometry/homography.py`)

Warps the forward-facing camera image to a metric top-down view using the ground-plane homography derived directly from camera intrinsics:

```python
from robot_nav_detection.geometry.homography import BirdEyeViewTransform
bev = BirdEyeViewTransform.from_camera_model(
    camera, bev_size=(400, 400), x_range_m=(-10, 10), z_range_m=(2, 25)
)
top_down = bev.warp_image(rgb_frame)      # numpy HxWx3
bx, by   = bev.project_pixel_to_bev(u, v) # single pixel mapping
```

### Optical Flow Tracking (`geometry/optical_flow.py`)

Tracks moving cones across consecutive frames using patch-level **Lucas-Kanade** optical flow:

```python
from robot_nav_detection.geometry.optical_flow import OpticalFlowConeTracker
tracker = OpticalFlowConeTracker(target_classes=("cone",))
tracks = tracker.update(rgb_frame, detections, distances={0: 3.5})
# Each TrackedObject has: track_id, bbox, velocity_px_per_frame, distance_m
```

---

## Configuration Reference

`configs/default.yaml`:

```yaml
camera:
  fx: 721.5377        # Horizontal focal length (pixels)
  fy: 721.5377        # Vertical focal length (pixels)
  cx: 640.0           # Principal point x
  cy: 360.0           # Principal point y
  image_width: 1280
  image_height: 720
  mounting_height_m: 1.25   # Camera height above ground (metres)
  pitch_deg: 0.0            # Downward pitch of camera (degrees)
  stereo_baseline_m: 0.12   # Stereo baseline (metres)

classes:
  names: [cone, barrier, stop_sign]
  known_heights_m: {cone: 0.70, barrier: 1.00, stop_sign: 0.75}
  known_widths_m:  {cone: 0.38, barrier: 1.50, stop_sign: 0.75}

detector:
  backend: torchvision           # torchvision | ultralytics | tiny
  model_name: ssdlite320_mobilenet_v3_large
  confidence_threshold: 0.35
  iou_threshold: 0.45
  input_size: [320, 320]
  device: auto                   # auto | cpu | cuda | cuda:0
  weights_path: null             # path to fine-tuned checkpoint

distance:
  method: hybrid                 # pinhole | ground_plane | hybrid
  min_distance_m: 0.3
  max_distance_m: 80.0

optimization:
  pruning_amount: 0.30
  quantization_dtype: qint8
  benchmark_warmup: 10
  benchmark_runs: 50
```

**Calibration note:** `fx`, `fy`, `cx`, `cy` must come from actual camera calibration at the deployment resolution (e.g. using OpenCV's `calibrateCamera` with a checkerboard). Physical object heights should reflect the objects deployed in the operational environment.

---

## Repository Layout

```
Robot Navigation Detection/
├── configs/
│   └── default.yaml                   # Runtime configuration
├── scripts/
│   ├── smoke_test.py                  # Full-pipeline sanity check
│   ├── run_benchmark.py               # Edge optimization report
│   └── demo_annotate.py              # Annotated output images
├── src/
│   └── robot_nav_detection/
│       ├── __init__.py
│       ├── config.py                  # Pydantic AppConfig
│       ├── types.py                   # Domain data structures
│       ├── cli.py                     # robot-nav CLI entry point
│       ├── data/
│       │   ├── bdd100k.py             # BDD100K → YOLO converter
│       │   └── synthetic.py           # Synthetic dataset generator
│       ├── detection/
│       │   ├── base.py                # ObjectDetector ABC
│       │   ├── backends.py            # Torchvision + Ultralytics
│       │   ├── tiny_detector.py       # TinyNavNet (custom edge model)
│       │   └── trainer.py             # Fine-tuning loop
│       ├── geometry/
│       │   ├── camera.py              # Pinhole model, ray–ground intersection
│       │   ├── distance.py            # Mono distance estimation (hybrid)
│       │   ├── epipolar.py            # Stereo geometry [extra credit]
│       │   ├── homography.py          # BEV / IPM transform [extra credit]
│       │   └── optical_flow.py        # LK flow tracking [extra credit]
│       └── optimization/
│           ├── quantization.py        # INT8/FP16/ONNX
│           ├── pruning.py             # L1 unstructured + Ln structured
│           └── benchmark.py           # FPS / latency measurement
├── tests/
│   ├── test_types.py
│   ├── test_config.py
│   ├── test_camera.py
│   ├── test_distance.py
│   ├── test_detector.py
│   ├── test_optimization.py
│   ├── test_geometry_extras.py
│   ├── test_bdd100k.py
│   └── test_synthetic.py
├── notebook_demo.ipynb               # End-to-end walkthrough notebook
├── pyproject.toml
├── requirements.txt
└── .gitignore
```

---

## Development

```bash
# Lint
ruff check .

# Type-check
mypy src

# Tests (all)
pytest -v

# Tests with coverage
pytest --cov=robot_nav_detection --cov-report=term-missing

# Single module
pytest tests/test_distance.py -v
```

### Key design decisions

| Decision | Rationale |
|---|---|
| `ObjectDetector` ABC | Backends are interchangeable; callers never import backend-specific code |
| Pydantic `AppConfig` | Type-safe YAML loading; validation at startup, not at inference time |
| Frozen dataclasses | `Detection`, `DistanceEstimate`, `BoundingBox` are value objects – safe to cache |
| Zero-dependency `tiny` backend | Integration tests run on any CI runner without CUDA or model downloads |
| Cosine LR + gradient clipping | Stable training for the small TinyNavNet on few data |
| Hybrid distance method | Combines geometric signals; degrades gracefully when one estimator fails |

---

> **Safety note:** Monocular distance estimation from average object dimensions is approximate. For safety-critical navigation applications, validate estimates against measured distances and use calibrated stereo or depth cameras. Distance accuracy is bounded by bounding-box quality, object size variation, detector calibration, and camera mounting precision.
