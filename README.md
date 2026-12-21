# AgroVision Line 04 — Industrial 4-Class Optical Tomato Sorting Digital Twin & SCADA HMI

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Model](https://img.shields.io/badge/Model-YOLO11s--cls%20ONNX-00A8E8)](https://docs.ultralytics.com/)
[![Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime%20(~5--8%20ms%20CPU)-005CED)](https://onnxruntime.ai/)
[![Backend](https://img.shields.io/badge/Backend-FastAPI%20%2B%20WebSocket-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PLC](https://img.shields.io/badge/PLC-Modbus%20TCP%20Soft--PLC%20(100%20Hz)-E65100)](https://pymodbus.readthedocs.io/)
[![Docker](https://img.shields.io/badge/Docker-Ready%20(Build--on--Host)-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Sorting](https://img.shields.io/badge/Classes-4--Class%20Pure%20AI-10B981)](#system-architecture--methodology)

**AgroVision Line 04** is an end-to-end **industrial optical sorting Digital Twin** and **real-time SCADA/HMI platform** for automated 4-class tomato quality inspection. It integrates a pure deep-learning **YOLO11s-cls ONNX** vision classifier, a **FastAPI + WebSocket** industrial gateway, a **100 Hz Modbus TCP Soft-PLC** with virtual rotary-encoder FIFO tracking, and **three independent Festo MHJ pneumatic air-jet ejectors** — packaged with one-click local and Docker launchers.

> **Keywords:** Optical Sorting, Computer Vision, YOLO11, ONNX Runtime, Modbus TCP, Soft-PLC, SCADA HMI, Digital Twin, Industrial Automation, Fresh Produce Quality Control, Real-Time Defect Detection, Pneumatic Air-Jet Ejection, FastAPI WebSocket.

## Live Demo

[![Watch Demo Video](https://img.shields.io/badge/Watch%20Demo%20Video-MP4%20(13.94%20MB)-FF0000?logo=youtube&logoColor=white)](./video%20project.mp4)

Recorded end-to-end walkthrough demonstrating **Live 4-Class ONNX classification**, **Modbus TCP Soft-PLC tracking**, **3 Festo MHJ pneumatic air-jet ejectors**, **`Batch Mode (1x No Repeat)`**, and **CSV/PDF shift reporting**.

> **Download / View:** [video project.mp4](./video%20project.mp4) (`13.94 MB`)
<!-- Tip: To display an embedded inline video player on GitHub, edit README.md in GitHub's web editor and drag-and-drop "video project.mp4" directly into this section. -->

---

## Table of Contents

- [Live Demo](#live-demo)
- [Problem Statement & Solution](#problem-statement--solution)
- [System Architecture & Methodology](#system-architecture--methodology)
  - [Conveyor Sorting Layout](#4-class-conveyor-sorting-layout)
  - [Modbus TCP I/O Register Map](#modbus-tcp-io-register-map)
  - [Data Engineering & Model Training Pipeline](#data-engineering--model-training-pipeline)
- [Model Performance & Benchmarks](#model-performance--benchmarks)
- [Engineering Challenges Solved](#engineering-challenges-solved)
- [Error Analysis & Improvement Roadmap](#error-analysis--improvement-roadmap)
- [Real-World Factory Deployment & Commissioning](#real-world-factory-deployment--commissioning)
  - [Digital Twin vs. Production Line](#digital-twin-vs-real-production-line)
  - [Industrial Hardware Requirements](#industrial-hardware--commissioning-requirements)
  - [Business Value & Operational ROI](#business-value--operational-roi)
- [Repository Structure](#repository-structure)
- [Quick Start & Usage](#quick-start--usage)
- [Environment Variables](#environment-variables)
- [Tech Stack & Suggested GitHub Topics](#tech-stack--suggested-github-topics)

---

## Problem Statement & Solution

### Industrial Problem

High-throughput fresh-produce packing houses face four persistent bottlenecks:

1. **Inconsistent manual inspection:** Human sorters experience fatigue, subjective grading drift, and throughput limits — especially on fast-moving conveyor lines.
2. **Revenue loss from binary pass/reject sorting:** Legacy accept/reject lines throw away salvageable **overripe (`Old`)** tomatoes suitable for sauces/processing and **unripe (`Unripe`)** tomatoes that simply need controlled ripening rooms.
3. **Fragile color-threshold heuristics:** Manual HSV/RGB rules break under surface moisture, specular glare, shadows, and cultivar color variation, causing healthy tomatoes to be falsely rejected.
4. **High commissioning cost & risk:** Testing AI-to-PLC timing, encoder tracking, and air-jet synchronization directly on physical conveyors risks downtime, equipment damage, and wasted product.

### Our Solution

**AgroVision Line 04** implements a **decoupled True Industrial Control Loop** where every classification comes strictly from the neural network (zero color heuristics) and every actuation decision is timed exclusively by the PLC:

- **Pure 4-Class Vision Engine (`best_tomato_cls_v2.onnx`):** Classifies each tomato into `Ripe`, `Unripe`, `Old`, or `Damaged` in **4.99–7.55 ms on CPU** (~130–200 FPS).
- **100 Hz Modbus TCP Soft-PLC (`virtual_plc.py`):** Simulates a Siemens S7-1200–style controller using encoder-based distance accumulation (`d = v × dt`) and a FIFO tracking queue to trigger pneumatic pulses accurately across changing belt speeds.
- **Live-Only SCADA HMI (`index.html`):** Offline demo simulation has been completely removed so reports can never be polluted by synthetic data. Includes **`Batch Mode (1x No Repeat)`** for deterministic 1:1 evaluation and audit-ready **CSV (with `Source File` column)** and **PDF** shift reports.
- **Factory-Ready Decoupling:** Swapping the simulated camera and Soft-PLC for an industrial GigE camera and a physical PLC requires only changing the image source and setting `PLC_HOST` / `PLC_PORT` environment variables.

---

## System Architecture & Methodology

```mermaid
flowchart LR
    HMI["SCADA HMI / Camera (420 mm)"] -->|"WebSocket /ws (CAPTURE)"| VS["vision_server.py (FastAPI)"]
    VS -->|"224x224 RGB NCHW"| ONNX["best_tomato_cls_v2.onnx (YOLO11s-cls)"]
    ONNX -->|"4-Class Softmax"| VS
    VS -->|"Modbus TCP (127.0.0.1:5020)"| PLC["virtual_plc.py (100 Hz Soft-PLC)"]
    PLC -->|"Virtual Encoder d = v * dt"| FIFO["FIFO Tracking Queue"]
    FIFO -->|"Coil 1 @ 720 mm"| J1["Festo MHJ Jet 1 (Damaged)"]
    FIFO -->|"Coil 3 @ 980 mm"| J2["Festo MHJ Jet 2 (Old)"]
    FIFO -->|"Coil 2 @ 1230 mm"| J3["Festo MHJ Jet 3 (Unripe)"]
    FIFO -->|"No Actuation @ 1430 mm"| GA["Grade A Chute (Ripe)"]
    PLC -->|"PLC_OUTPUT (10 ms Poll)"| VS
    VS -->|"INSPECTION_RESULT + PLC_OUTPUT"| HMI
    HMI -->|"Export CSV / Print PDF"| RPT["Shift Quality Reports"]
```

### 4-Class Conveyor Sorting Layout

| Class Name | Class ID | Modbus Trigger (`HR 2`) | Sorting Station | Position (`mm`) | Offset from Camera (`420 mm`) | Output Coil | Target ID Register | Pulse Duration | Destination Bin |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Damaged`** | `0` | `1` | Festo MHJ Air Jet 1 | `720` | `+300 mm` | `Coil 1` | `HR 7` | `130 ms` | Reject Bin (Red) |
| **`Old`** | `1` | `4` | Festo MHJ Air Jet 2 | `980` | `+560 mm` | `Coil 3` | `HR 10` | `130 ms` | Processing Bin (Purple) |
| **`Unripe`** | `3` | `2` | Festo MHJ Air Jet 3 | `1230` | `+810 mm` | `Coil 2` | `HR 9` | `130 ms` | Ripening Bin (Amber) |
| **`Ripe`** | `2` | `3` | Pass-through Chute | `1430` | `+1010 mm` | None | — | — | Grade A Accepted (Green) |

> **Timing Compensation:** `virtual_plc.py` applies a **`15 ms` pipeline latency offset** (`initial_pos = 420 + v × 0.015`) upon item registration and a **`20 ms` pneumatic lead-time compensation** (`lead_dist = v × 0.020`) before firing each Festo MHJ solenoid valve, keeping ejection centered even at high belt speeds (verified at `0.80 m/s`).

### Modbus TCP I/O Register Map

| Type | Address | Identifier | Description |
| :--- | :---: | :--- | :--- |
| **Coil** | `0` | `COIL_CAMERA_TRIGGER` | Hardware camera strobe trigger (`70 ms` pulse on capture) |
| **Coil** | `1` | `COIL_AIR_JET` | Pneumatic Air Jet 1 — `Damaged` (`720 mm`) |
| **Coil** | `2` | `COIL_UNRIPE_GATE` | Pneumatic Air Jet 3 — `Unripe` (`1230 mm`) |
| **Coil** | `3` | `COIL_OLD_GATE` | Pneumatic Air Jet 2 — `Old` (`980 mm`) |
| **Coil** | `4` | `COIL_LINE_RUNNING` | Conveyor running status indicator |
| **Holding Reg** | `0` | `HR_BELT_SPEED_MMS` | Belt speed in `mm/s` (default `450` = `0.45 m/s`) |
| **Holding Reg** | `1` | `HR_ESTOP_STATE` | Emergency Stop state (`0` = Normal, `1` = E-STOP / Paused) |
| **Holding Reg** | `2` | `HR_VISION_TRIGGER` | AI classification trigger (`0` Idle, `1` Damaged, `2` Unripe, `3` Ripe, `4` Old) |
| **Holding Reg** | `3` | `HR_VISION_ITEM_ID` | Tracked Item ID from the vision server |
| **Holding Reg** | `4` | `HR_ENCODER_POS_MM` | Virtual rotary encoder cumulative displacement (lower 16-bit `mm`) |
| **Holding Reg** | `5` | `HR_TOTAL_INSPECTED` | Total items inspected counter |
| **Holding Reg** | `6` | `HR_TOTAL_REJECTED` | Total `Damaged` items ejected by Air Jet 1 |
| **Holding Reg** | `7` | `HR_EJECTED_ITEM_ID` | Active Item ID targeted by Coil 1 (Air Jet 1 — `Damaged`) |
| **Holding Reg** | `8` | `HR_ACTUATION_SEQ` | Monotonic actuation sequence counter for reliable edge detection |
| **Holding Reg** | `9` | `HR_UNRIPE_ITEM_ID` | Active Item ID targeted by Coil 2 (Air Jet 3 — `Unripe`) |
| **Holding Reg** | `10` | `HR_OLD_ITEM_ID` | Active Item ID targeted by Coil 3 (Air Jet 2 — `Old`) |

### Data Engineering & Model Training Pipeline

- **Source Dataset:** Kaggle [`enalis/tomatoes-dataset`](https://www.kaggle.com/datasets/enalis/tomatoes-dataset/data)
- **Deduplication:** `7,224` raw images audited → `0` corrupt files, `62` exact duplicates removed to prevent data leakage → **`7,162` unique clean images**:
  - `Old`: `2,213` | `Ripe`: `2,189` | `Unripe`: `1,739` | `Damaged`: `1,021`
- **Leak-Free Stratified Split (prior to augmentation):** `80%` Train (`5,729`) / `10%` Validation (`716`) / `10%` Test (`717`).
- **Background Removal & Domain Randomization:** Isolated tomatoes via `rembg` (`u2net`) with **Solid-Core contour hole-filling** and a foreground-area safety gate (`8%–95%`), then composited onto simulated dark conveyor slats (`#0c1220`) with realistic contact shadows, rotations, flips, and mild brightness/contrast jitter.
- **Class Balancing:** Every training class was balanced to **`3,540` images/class** (`14,160` total training images) so minority class `Damaged` received equal gradient weight.
- **Model Architecture & Export:** **`YOLO11s-cls`** (`47` fused layers, **`5,439,252` parameters**, `224×224` RGB NCHW input normalized `[0..1]`), trained for `50` epochs and exported to ONNX opset 12 as `best_tomato_cls_v2.onnx` (**`20.79 MB`**).

---

## Model Performance & Benchmarks

We report **both** in-domain Kaggle holdout accuracy and a **strict out-of-distribution (OOD) external web benchmark** so employers and engineers can evaluate real generalization honestly.

### 1. In-Domain Holdout Evaluation (Kaggle Test Splits)

| Evaluation Split | Images | Overall Accuracy | Macro-F1 | Damaged F1 | Old F1 | Ripe F1 | Unripe F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Original Background Test Set** | `717` | **99.72%** | **99.64%** | `99.02%` | `99.55%` | `100.00%` | `100.00%` |
| **Conveyor Dark BG (`#0c1220`) Test Set** | `600` | **99.50%** | **99.54%** | `99.46%` | `99.31%` | `99.39%` | `100.00%` |
| **Visually Novel Subset** (72-angle similarity `< 0.90`) | `111` | **100.00%** | `100.00%` | — | — | — | — |

> **Why we also ran an external OOD test:** A 72-angle visual similarity audit revealed that `606 / 717` images in the source dataset test split were rotated or near-duplicate variants of training samples (e.g., `.jpg` and `.png` pairs). The `111` strictly novel subset still scored `111/111 (100.00%)`, and we built `evaluate_external.py` to test on `160` completely independent images sourced from the web.

### 2. Strict Out-of-Distribution (OOD) External Benchmark (`evaluate_external.py`)

Evaluated single-pass (no repeats, no random flips/rotations) on **`160` unseen web images (`40` per class)** using `best_tomato_cls_v2.onnx` on **`CPUExecutionProvider`**:

| Evaluation Mode | Total | Correct | Wrong | Accuracy | Macro-F1 | Avg ONNX Latency | Est. Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Direct Mode`** (direct resize, matches raw server input) | `160` | `123` | `37` | **76.88%** | **77.31%** | **`4.99 ms`** | `~200 FPS` |
| **`Conveyor ROI Mode`** (`224×224` `#0c1220` matching SCADA camera) | `160` | `134` | `26` | **83.75%** | **84.09%** | **`7.55 ms`** | `~132 FPS` |

### 3. Per-Class External OOD Breakdown (`Conveyor ROI Mode`, `n = 160`)

| Class | Total | Correct | Wrong | Precision | Recall | F1-Score | Industrial Meaning |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Damaged`** | `40` | `40` | `0` | `66.67%` | **`100.00%`** | `80.00%` | **Zero defective tomatoes escaped rejection** |
| **`Old`** | `40` | `29` | `11` | `85.29%` | `72.50%` | `78.38%` | Most misses diverted conservatively to `Damaged` |
| **`Ripe`** | `40` | `34` | `6` | **`97.14%`** | `85.00%` | `90.67%` | **Grade A purity: 0 `Damaged` & 0 `Unripe` leaked** |
| **`Unripe`** | `40` | `31` | `9` | **`100.00%`** | `77.50%` | `87.32%` | Zero false positives routed to ripening rooms |

### 4. Confusion Matrix (`True \ Pred` — `Conveyor ROI Mode`, `n = 160`)

| True \ Predicted | `Damaged` | `Old` | `Ripe` | `Unripe` |
| :--- | :---: | :---: | :---: | :---: |
| **`Damaged`** (`40`) | **`40`** | `0` | `0` | `0` |
| **`Old`** (`40`) | `10` | **`29`** | `1` | `0` |
| **`Ripe`** (`40`) | `1` | `5` | **`34`** | `0` |
| **`Unripe`** (`40`) | `9` | `0` | `0` | **`31`** |

#### Direct Mode Confusion Matrix (for reference, `n = 160`)

| True \ Predicted | `Damaged` | `Old` | `Ripe` | `Unripe` |
| :--- | :---: | :---: | :---: | :---: |
| **`Damaged`** (`40`) | **`40`** | `0` | `0` | `0` |
| **`Old`** (`40`) | `20` | **`19`** | `1` | `0` |
| **`Ripe`** (`40`) | `4` | `0` | **`36`** | `0` |
| **`Unripe`** (`40`) | `12` | `0` | `0` | **`28`** |

**Key Food-Safety & Speed Takeaways:**
- **`100.00%` `Damaged` Recall** across *both* evaluation modes — zero rotten/damaged tomatoes slipped past the reject jet.
- **`97.14%` Grade A (`Ripe`) Precision** in Conveyor ROI mode — zero `Damaged` and zero `Unripe` items contaminated the premium output chute.
- **`4.99–7.55 ms` CPU inference latency** — comfortably fits inside the `10 ms` (`100 Hz`) PLC scan cycle without requiring a GPU.
- **Automated Integration Test (`test_sorting_fix.py`):** `4/4` checks passing (`ripe_pass`, `damaged_jet`, `old_gate`, `unripe_gate` = `True`) at **`6.25 ms` average ONNX latency** and **`0.80 m/s`** high-speed belt operation.

---

## Engineering Challenges Solved

| # | Challenge | Root Cause | Solution Implemented |
| :---: | :--- | :--- | :--- |
| **1** | **Unreliable 2-class detection & HSV color hacks** | Early v1 model only separated `Fresh`/`Rotten`; manual HSV rules broke on glossy red/orange/green lighting and falsely rejected healthy tomatoes. | Replaced entirely with a **4-class `YOLO11s-cls` neural network** (`Damaged`, `Old`, `Ripe`, `Unripe`) with zero manual color heuristics. |
| **2** | **Hidden dataset leakage & class imbalance** | Raw dataset had `62` exact duplicates, rotated `.jpg`/`.png` pairs across splits, and `Damaged` had less than half the samples of `Old`/`Ripe`. | Deduplicated before splitting, ran a 72-angle similarity audit, enforced strict stratified 80/10/10 splitting before augmentation, and balanced all 4 training classes to `3,540` images/class. |
| **3** | **Blank cutouts during background removal** | `rembg` (`u2net`) erased `384` `Ripe` and `492` `Unripe` motion-blurred training images into empty dark frames. | Implemented **Solid-Core contour hole-filling** plus a foreground-area safety gate (`0.08 <= fg_ratio <= 0.95`), reducing blank outputs to `0` (`Ripe`/`Old`/`Damaged`) and `1` (`Unripe`). |
| **4** | **High-speed actuation drift & missed ejections** | Browser-side timers drifted above `0.30 m/s` and failed to compensate for inference + solenoid lag. | Built a **100 Hz Modbus TCP Soft-PLC** (`virtual_plc.py`) with encoder tracking (`d = v × dt`), FIFO queue, `15 ms` pipeline offset, `20 ms` pneumatic lead-time compensation, and unified `130 ms` pulses across all 3 Festo MHJ air jets. |
| **5** | **Synthetic data contaminating quality reports** | Having an offline `Demo Mode` mixed fake generated tomatoes into CSV/PDF shift reports and random image repetition prevented accurate external audits. | Removed `Demo Mode (Offline)` completely (**Live-Only SCADA**), added **`Batch Mode (1x No Repeat)`** with `Source File` tracking in CSV exports, and built `evaluate_external.py` for single-pass benchmarking. |

---

## Error Analysis & Improvement Roadmap

All `26` misclassifications in the `Conveyor ROI` external benchmark were inspected manually. The errors were driven primarily by **web-image artifacts and domain shift** rather than model collapse:

1. **Stock-photo watermarks & heavy water droplets (`Unripe` / `Old` → `Damaged`):** Samples from stock libraries (e.g., `iStock`, `Vecteezy`, `Alamy`, `Dreamstime`) contained overlaid text/watermarks and dense droplets that the network interpreted as surface bruising or mold.
2. **Multi-tomato scenes & borderline `Old` vs. `Damaged`:** Several scraped `Old` images contained multiple stacked tomatoes or visible stem-end decay, conservatively routed to `Damaged` (the safest industrial failure mode).
3. **Excessive transparent PNG margins (`Ripe` → `Old`):** Uncropped transparent padding around some PNG cutouts shrank the tomato inside the `224×224` conveyor frame, reducing surface texture fidelity.
4. **Domain shift:** Uncalibrated web lighting, viewing angles, and tomato varieties differ from a fixed dark-belt optical hood.

### Actionable Roadmap to Reach 95%+ Real-World Accuracy

| Priority | Improvement | Expected Impact |
| :---: | :--- | :--- |
| **High** | **Alpha bounding-box auto-crop** before resizing uploaded PNGs | Eliminates margin shrinkage on transparent cutouts and recovers misclassified `Ripe` items. |
| **High** | **Site-specific fine-tuning** on `1,000–2,000` images captured inside the factory Vision Hood | Eliminates domain shift for exact belt texture, cultivar, and lighting conditions. |
| **Medium** | **Multi-angle / roller-conveyor imaging** (2–3 synchronized cameras or rotating rollers) | Detects hidden bottom-side bruises and stem-end decay invisible to a single top-down lens. |
| **Low** | **Optional GPU execution (`onnxruntime-gpu`)** & multi-lane batching | Scales throughput for multi-lane industrial sorters (single lane already runs `~5–8 ms` on CPU). |

---

## Real-World Factory Deployment & Commissioning

Because **AgroVision Line 04** uses a **decoupled industrial architecture**, moving from the Digital Twin to a live factory conveyor does **not** require rewriting the AI server, Modbus protocol, or SCADA dashboard.

### Digital Twin vs. Real Production Line

| Subsystem | Current Digital Twin (Simulation) | Real Factory Production Line |
| :--- | :--- | :--- |
| **Image Input** | Browser crops uploaded PNG at `420 mm` and sends Base64 JPEG via WebSocket | Industrial GigE / USB3 Vision camera feeds frames directly to `vision_server.py` (`pypylon` / OpenCV) |
| **Capture Timing** | Software crossing event at `420 mm` | Photoelectric sensor sends a **hardware trigger pulse** to the camera for zero-blur capture |
| **Distance Tracking** | Time-integrated virtual encoder (`d = v × dt`) | Physical **rotary incremental encoder** on the conveyor drive roller tracks exact `mm` displacement |
| **PLC & Actuators** | `virtual_plc.py` over Modbus TCP (`127.0.0.1:5020`) | Physical PLC (e.g., Siemens S7-1200, Delta, Allen-Bradley) via **same Modbus TCP protocol** driving real Festo MHJ valves |
| **SCADA HMI (`index.html`)** | Acts as both conveyor twin and operator HMI | Pure operator **monitoring & reporting HMI** (live inspection stream, KPIs, alarms, CSV/PDF shift logs) |

### Industrial Hardware & Commissioning Requirements

| Component | Recommended Specification | Purpose |
| :--- | :--- | :--- |
| **Industrial Camera** | Area-scan **Global Shutter** GigE or USB3 Vision camera (e.g., Basler ace 2, `120+ FPS`, `8 mm` C-mount lens) | Eliminates rolling-shutter distortion and motion blur on moving conveyors. |
| **Controlled Lighting (Vision Hood)** | Light-tight inspection tunnel + **flicker-free diffused Dome/Ring LED** + **cross-polarized filters** on lens & light | Blocks ambient daylight/flicker and eliminates specular glare from glossy or wet tomato skin. |
| **Trigger & Tracking Sensors** | Diffuse/retro-reflective **photoelectric sensor** + **rotary encoder** mounted on belt roller | Synchronizes single-frame capture per item and tracks true belt travel through speed ramps or slip. |
| **Industrial PLC & Pneumatics** | Modbus TCP–capable PLC (e.g., Siemens S7-1200) + 3 high-speed **Festo MHJ** solenoid air-jet banks (`6–8 bar` regulated dry air) | Executes deterministic `100 Hz+` FIFO tracking and crisp `130 ms` pneumatic diversion pulses. |
| **Edge Compute** | Industrial fanless PC (modern x86 CPU sufficient for single lane at `~5–8 ms`/frame; optional NVIDIA GPU / Jetson for multi-lane) | Runs `vision_server.py` and ONNX Runtime locally with zero cloud dependency or internet requirement. |
| **On-Site Model Calibration (Fine-Tuning)** | Collect `1,000–2,000` real images in **Shadow Mode** inside the installed Vision Hood, label per factory QA rules, fine-tune from `best.pt`, export ONNX | Adapts decision boundaries (especially `Old` vs. `Ripe`) to the factory's exact cultivar, belt color, and quality standard in minutes. |

### Business Value & Operational ROI

- **Brand & Food-Safety Protection:** `100.00%` `Damaged` recall keeps rotten or compromised produce out of retail packaging.
- **Higher Yield & Margin Recovery:** Separating `Old` (sauce/processing) and `Unripe` (controlled ripening) converts what binary sorters waste into sellable product streams.
- **24/7 Consistent Throughput:** CPU inference (`~132–200 FPS`) easily supports high-speed single-lane sorting with zero operator fatigue.
- **Audit-Ready Traceability:** Every run exports timestamped **CSV** (including `Source File`) and clean **PDF** shift reports.
- **De-Risked Engineering:** Validates AI latency, Modbus TCP register maps, and FIFO air-jet synchronization virtually *before* capital hardware purchase.

---

## Repository Structure

```text
.
├── index.html                  # Live-Only Digital Twin & SCADA HMI (Batch Mode + CSV/PDF Reports)
├── vision_server.py            # FastAPI + WebSocket server, ONNX 4-class inference, Modbus bridge
├── virtual_plc.py              # 100 Hz Modbus TCP Soft-PLC with virtual encoder & FIFO queue
├── run_system.py               # Cross-platform launcher (supports --no-browser & graceful signals)
├── evaluate_external.py        # Single-pass OOD benchmark tool (Direct & Conveyor ROI modes)
├── test_sorting_fix.py         # Automated 4-class end-to-end integration test (0.80 m/s)
├── best_tomato_cls_v2.onnx     # Trained YOLO11s-cls 4-class ONNX model (20.79 MB)
├── classes.json                # Class index mapping (0: Damaged, 1: Old, 2: Ripe, 3: Unripe)
├── assets/
│   └── sample_ripe.png         # Reference ripe tomato fixture used by test_sorting_fix.py
├── video project.mp4           # Recorded end-to-end Live SCADA + AI + Soft-PLC demo (13.94 MB)
├── requirements.txt            # Minimal pinned runtime dependencies (pymodbus>=3.12.0)
├── Dockerfile                  # python:3.11-slim container definition (builds on host)
├── docker-compose.yml          # Compose config exposing HTTP/WS (8000) & Modbus TCP (5020)
├── setup_and_run.bat           # One-click Windows venv setup, dependency install & launch
├── setup_and_run.sh            # One-click Linux/macOS venv setup, dependency install & launch
├── run.bat                     # Instant Windows launcher (auto-runs setup if .venv missing)
├── run_docker.bat              # One-click Windows Docker build & launch script
├── run_docker.sh               # One-click Linux/macOS Docker build & launch script
├── .gitignore                  # Excludes .venv, caches, external test sets & generated reports
└── .dockerignore               # Keeps Docker build context lean
```

---

## Quick Start & Usage

> **Note:** This repository ships with the lightweight source files and `best_tomato_cls_v2.onnx` (`20.79 MB`) without prebuilt virtual environments or container images. Both options below automatically set up everything on your machine on first run.

### Option A — One-Click Local Python Setup (Python 3.10+)

- **Windows:** Double-click **`setup_and_run.bat`** (or **`run.bat`**). It automatically creates `.venv`, installs dependencies from `requirements.txt` (skipping `pip install` if already installed), starts both servers, and opens the SCADA HMI. Pass `--reinstall` to force reinstalling packages.
- **Linux / macOS:**
  ```bash
  chmod +x setup_and_run.sh
  ./setup_and_run.sh
  ```

### Option B — One-Click Docker Deployment (Builds Automatically on Your Host)

Prerequisite: **Docker Desktop** (or Docker Engine + Compose) running on your machine.

- **Windows:** Double-click **`run_docker.bat`**.
- **Linux / macOS:**
  ```bash
  chmod +x run_docker.sh
  ./run_docker.sh
  ```
- **Manual CLI:**
  ```bash
  docker compose up --build -d   # Build image & start container
  docker compose logs -f         # Stream live PLC + Vision logs
  docker compose down            # Stop & remove container
  ```

### Operating the Live SCADA HMI

1. Open **`http://localhost:8000/`** (WebSocket endpoint: `ws://localhost:8000/ws`, Modbus TCP Soft-PLC: `localhost:5020`).
2. Verify the top status badge shows **Live AI / PLC Mode** and communications are online.
3. Click **Load Mixed Images** to upload transparent or dark-background tomato images (sorted deterministically by filename).
4. Keep **`Batch Mode (1x No Repeat)`** checked for an exact single-pass evaluation with automatic pause on completion and 1:1 reporting.
5. Click **Run Line** to inspect the batch and watch all 3 Festo MHJ air-jet stations fire in real time.
6. Export results with **Export CSV** (includes **`Source File`** column) or **Print Report** (clean print/PDF shift report).

### Running Verification & External OOD Evaluation

```bash
# Automated 4-class end-to-end integration test (AI + Modbus + 3 Actuators @ 0.80 m/s)
python test_sorting_fix.py

# Single-pass external evaluation against a folder with Ripe/ Unripe/ Old/ Damaged/ subfolders
python evaluate_external.py --data-dir test_external --mode both --output-dir evaluation_reports
```

---

## Environment Variables

Override defaults when connecting to a physical factory PLC or deploying inside custom networks/containers:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `PLC_HOST` | `127.0.0.1` | Target Modbus TCP IP address used by `vision_server.py` (set to your factory PLC IP in production) |
| `PLC_PORT` | `5020` | Modbus TCP port (`502` on standard industrial PLCs; `5020` on the non-privileged Soft-PLC) |
| `PLC_BIND_HOST` | `127.0.0.1` | Network interface bound by `virtual_plc.py` (`0.0.0.0` inside Docker) |
| `ONNX_MODEL_PATH` | `./best_tomato_cls_v2.onnx` | Path to the ONNX classification model file |
| `CLASSES_JSON_PATH` | `./classes.json` | Path to the class-index mapping JSON file |
| `AGROVISION_NO_BROWSER` | `0` | Set to `1` (or pass `--no-browser`) for headless/Docker launches |

---

## Tech Stack & Suggested GitHub Topics

| Layer | Technologies |
| :--- | :--- |
| **Deep Learning & Vision** | Ultralytics `YOLO11s-cls`, ONNX (`opset 12`), `onnxruntime`, OpenCV (`opencv-python-headless`), Pillow, NumPy, `rembg` (`u2net` data prep) |
| **Backend & Industrial Protocol** | Python 3.11+, FastAPI, Uvicorn, WebSockets, `pymodbus` (`>=3.12.0` Modbus TCP server & async client) |
| **Frontend SCADA / HMI** | HTML5 Canvas Digital Twin, Vanilla JavaScript, Tailwind CSS (zero build step, Live-Only loop) |
| **Deployment & Tooling** | Docker, Docker Compose, Cross-platform `.bat` / `.sh` one-click scripts |

**Suggested GitHub Repository Topics:**
`optical-sorting` `computer-vision` `yolo11` `onnx-runtime` `modbus-tcp` `soft-plc` `scada` `hmi` `digital-twin` `industrial-automation` `fastapi` `websocket` `quality-control` `smart-agriculture` `food-safety` `docker`

---

*Built as a full-stack industrial AI engineering portfolio project demonstrating leak-free computer vision training, honest OOD evaluation, real-time Modbus TCP PLC synchronization, and production deployment readiness.*
