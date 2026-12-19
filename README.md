# Small Object Detection Using YOLOv8s on VisDrone

**AI 375 – Computer Vision | Assignment 2**  
**University of Management and Technology, Lahore**

**Student Name:** Erva Farooq  
**Registration Number:** F2023376176  
**Section:** A-1

---

## Project Overview

### How many more small objects can a detector find after training on aerial images, and how many extra false alarms does it produce?

On **1,610 held-out images**, fine-tuning YOLOv8s increased small-object recall from **7.14% to 39.27%**. The model found 15,220 additional small objects. Across objects of all sizes, false positives rose from 3.47 to 9.54 per image.

![Crowded road comparison](evidence/02_crowded_paired.jpg)

*Crowded road, left to right — ground truth, COCO baseline and fine-tuned YOLOv8s. Of the 114 eligible objects, the baseline found 6 and the fine-tuned model found 21. The new model also produced 22 additional false alarms.*

**Project Sections:** Results · Visual Comparisons · Dataset · Evaluation Protocol · Training · Demos · Reproduction · Repository Guide · Limitations · References

---

## Results

The baseline used the original COCO-pretrained YOLOv8s weights. The second model started from the same checkpoint and trained on VisDrone. Both detectors used the same six evaluation groups, test images, 960 × 960 inputs and CPU.

| Test-dev metric | COCO baseline | Fine-tuned | Change |
|---|---:|---:|---:|
| Precision | 67.50% | 69.78% | +2.27 pp |
| Recall | 17.00% | 52.00% | +35.00 pp |
| mAP@0.50 | 13.19% | 44.12% | +30.93 pp |
| mAP@0.50–0.95 | 7.67% | 26.13% | +18.46 pp |
| Small-object recall | 7.14% | 39.27% | +32.13 pp |
| Crowded-scene recall | 12.17% | 39.35% | +27.18 pp |
| False positives per image | 3.47 | 9.54 | +6.08 |
| False positives per crowded image | 5.95 | 26.42 | +20.47 |
| Mean CPU prediction time | 561.12 ms | 555.94 ms | −5.18 ms |
| Throughput | 1.782 FPS | 1.799 FPS | +0.017 FPS |

Changes use unrounded values. **pp** means percentage points.

See the full comparison in `evidence/comparison.csv` and machine-readable results in `evidence/paired.json`.

![Detection metrics](evidence/01_detection.png)

### What Changed After Fine-Tuning?

- **Small objects:** The tuned model detected 18,604 of 47,373 small targets, up from 3,384. It still missed 28,769.
- **False alarms:** True positives grew from 11,593 to 35,465, faster than false positives grew from 5,581 to 15,362. This explains why precision increased despite more false alarms.
- **Crowds:** Across 148 crowded images, the tuned detector recovered more targets but averaged 26.42 false positives per image. A deployment that penalizes false alarms should select a confidence threshold on validation data.
- **Speed:** Mean CPU latency fell slightly while the 95th percentile rose from 784.02 to 790.55 ms. The measurements give little reason to prefer either model on speed alone.

### Results by Class

| Shared group | Targets | Baseline recall | Tuned recall | Baseline AP50–95 | Tuned AP50–95 |
|---|---:|---:|---:|---:|---:|
| Person | 27,382 | 9.63% | 31.85% | 7.66% | 14.18% |
| Bicycle | 1,302 | 1.54% | 16.82% | 1.74% | 6.96% |
| Car | 28,074 | 29.42% | 76.24% | 22.05% | 49.52% |
| Motorcycle | 5,845 | 2.07% | 39.25% | 1.47% | 16.51% |
| Bus | 2,940 | 8.33% | 52.18% | 6.61% | 39.19% |
| Truck | 2,659 | 11.73% | 48.59% | 6.47% | 30.40% |

Cars accounted for 13,145 of the 23,872 additional correct detections. Person recall improved, but person precision fell from 78.31% to 61.76%. The overall precision figure hides that decline.

Additional files:

- `evidence/per_class.csv`
- `evidence/04_classes.png`
- `evidence/06_confusion.png`

---

## Visual Comparisons

Five distinct test scenes were sampled using ground-truth statistics and seed 42. Each uses the same image for ground truth, baseline and fine-tuned predictions.

TP means a correct detection and FP means a false positive.

| Scene | Eligible targets | Baseline TP / FP | Fine-tuned TP / FP |
|---|---:|---:|---:|
| Small objects | 10 | 2 / 0 | 6 / 1 |
| Crowded road | 114 | 6 / 3 | 21 / 25 |
| Partial occlusion | 131 | 24 / 7 | 61 / 12 |
| Typical traffic | 33 | 11 / 3 | 21 / 4 |
| Sparse night scene | 5 | 0 / 0 | 4 / 1 |

Comparison images:

- `evidence/01_small_paired.jpg`
- `evidence/02_crowded_paired.jpg`
- `evidence/03_occlusion_paired.jpg`
- `evidence/04_typical_paired.jpg`
- `evidence/05_sparse_paired.jpg`

In the night scene, the tuned model predicted five boxes for five targets. One box was incorrect and one object went undetected. Counting boxes alone would have missed both errors.

![Detection error examples](evidence/07_error_examples.png)

Additional evidence:

- `evidence/examples.csv`
- `evidence/selection.json`
- `evidence/notes.txt`

### Precision–Recall Curves and Confidence

![Precision recall and confidence comparison](evidence/05_precision_confidence.png)

Both models detected 11,178 of the same targets. Mean confidence on this subset rose from 0.566 to 0.762. The tuned model assigned a higher score to 10,156 of these targets.

This comparison excludes misses and false positives, so it cannot establish better probability calibration.

Additional files:

- `evidence/paired_confidence.csv`
- `evidence/pr_curve.csv`

---

## Dataset

The [VisDrone2019-DET Dataset](https://github.com/VisDrone/VisDrone-Dataset) contains aerial images of pedestrians and vehicles at different scales, densities and levels of occlusion.

The experiment retained the official training, validation and labeled test-dev splits.

| Split | Images | Valid objects across 10 classes | Small objects | Purpose |
|---|---:|---:|---:|---|
| Train | 6,471 | 343,200 | 207,521 | Update weights |
| Validation | 548 | 38,759 | 26,575 | Monitor training and select checkpoints |
| Test-dev | 1,610 | 75,102 | 50,816 | Compare the frozen models |

The preparation script pairs images with annotations, clips boxes to image boundaries and converts them to normalized YOLO center coordinates, width and height.

It maps class IDs 1–10 to 0–9 and keeps ignored regions available for evaluation.

The audit removed four duplicate boxes and three invalid boxes.

Cross-split checks found no matching file IDs, SHA-256 image hashes or identical thumbnail hashes. Related views can still escape these checks.

The training archive contains only training and validation images.

Additional dataset files:

- `scripts/AI375_Phase2_VSCode.py`
- `original_run/split_counts.csv`
- `original_run/distribution.png`
- `configs/visdrone.yaml`

---

## Evaluation Protocol

### Why Six Shared Groups?

COCO and VisDrone use different label sets. The fine-tuned model learned all ten VisDrone categories. The paired test scores cover only categories that both detectors can express.

| Evaluation group | COCO label | VisDrone label |
|---|---|---|
| Person | person | pedestrian + people |
| Bicycle | bicycle | bicycle |
| Car | car | car |
| Motorcycle | motorcycle | motor |
| Bus | bus | bus |
| Truck | truck | truck |

Excluding van, tricycle and awning-tricycle removes 6,900 targets.

The shared evaluation covers **68,202 targets**, including 47,373 small objects.

A car prediction on an excluded van can still count as a false positive. These custom scores should be compared within this experiment.

### Matching and Timing

| Setting | Value |
|---|---|
| Input and batch | 960 × 960, batch 1 |
| Suppression | Class-agnostic NMS, IoU 0.70, up to 500 detections |
| Precision and recall | Confidence ≥ 0.25, matching IoU ≥ 0.50, pooled counts |
| Matching | Descending confidence, one unused ground-truth box of the same class per prediction |
| Ignored regions | Exclude unmatched predictions when ignored regions cover at least half their area |
| AP | Score floor 0.001, 101 recall levels, averaged over the six groups |
| mAP@0.50–0.95 | Ten IoU thresholds from 0.50 to 0.95 in steps of 0.05 |
| Small object | Clipped area below 1,024 square pixels in the original image |
| Crowded image | At least 85 shared targets, using the validation 75th percentile |

The CPU benchmark used 30 warm-up images per model and three paired passes over 200 predecoded images.

Each prediction time includes preprocessing, the forward pass and postprocessing. It excludes decoding and drawing.

Throughput equals 1,000 divided by mean prediction time in milliseconds.

Additional files:

- `configs/protocol.json`
- `evidence/timings.csv`
- `evidence/02_speed.png`

---

## Training

| Parameter | Recorded setting |
|---|---|
| Initialization | COCO-pretrained YOLOv8s |
| Hardware | Google Colab, NVIDIA Tesla T4 |
| Training software | Python 3.13.18, PyTorch 2.14.1+cu130, Ultralytics 8.4.243 |
| Schedule | 30 epochs, batch 4, 960 px, 3 warm-up epochs |
| Optimizer | AdamW, initial learning rate 0.001, weight decay 0.0005 |
| Augmentation | Horizontal flip 0.5, scale 0.3, mosaic 0.5 disabled for the final 5 epochs |
| Other settings | Seed 42, mixed precision, early-stopping patience 8 |

![Training and validation loss curves](evidence/03_loss.png)

### Checkpoint Recovery

Epoch 28 had the highest logged validation mAP50–95 at 28.684%.

The original best checkpoint failed to load. Six available candidates were evaluated again on the same 548 validation images.

The in-memory recovery scored 28.6185%, narrowly ahead of the final checkpoint at 28.6143%.

The release uses the recovered model as `best.pt`. The exact epoch-28 weights remain unverified.

Additional training files:

- `evidence/args.yaml`
- `evidence/results.csv`
- `evidence/checkpoint_comparison.csv`

---

## Demos

| Recording | Input | Duration | Measured processing rate |
|---|---|---:|---:|
| Live camera recording | iPhone via Camo, 640 px | 18.00 s | 3.00 processed frames/s |
| Supplementary traffic clip | Prerecorded video, 640 px | 10.07 s | 3.50 CPU predictions/s |

The live run processed 54 frames. Eleven contained detections.

At about 10.2 seconds, the model labeled a passing car correctly, then called it a bus.

The 25 FPS export holds each annotated frame until the next update.

The daylight clip had boxes in all 31 sampled frames, including overlapping and incorrect predictions.

Its rate measures prediction calls only. Neither recording has ground-truth labels. Use the test-dev results for accuracy comparisons.

---

## Reproduction

The original local evaluation used:

- Windows
- Intel Core i5-8250U
- 16 GB RAM
- Python 3.10.0
- Ultralytics 8.4.242

Use PowerShell from the repository root after obtaining the project files.

### 1. Prepare the Environment

```powershell
py -3.10 setup.py
```

### 2. Restore the Submitted Model

Download the submitted `AI375_verified.zip` archive from the provided project release or submission package.

Keep the archive intact for Phase 5.

It contains:

- Recovered weights
- Final weights
- Configuration
- Training history
- Checkpoint comparison

Verify the archive using SHA-256:

```powershell
Get-FileHash "$HOME\Downloads\AI375_verified.zip" -Algorithm SHA256
```

Compare the result with `SHA256SUMS.txt`.

The submitted `best.pt` has SHA-256 digest:

```text
f9bef3d3a024d89ae27ac789bd5686667ae8e0ba10b1b1f12de1c159689a6945
```

### 3. Reproduce Evaluation and Figures

Run:

```powershell
.\.venv\Scripts\python.exe .\scripts\AI375_Phase2_VSCode.py
.\.venv\Scripts\python.exe .\scripts\AI375_Phase3_VSCode.py
```

Inspect the nine ground-truth previews and review overlap warnings.

Confirm the prompt only if the boxes and labels are correct. Then continue in the same terminal.

```powershell
.\.venv\Scripts\python.exe .\scripts\AI375_Phase3_Full.py
.\.venv\Scripts\python.exe .\scripts\AI375_Phase5.py
.\.venv\Scripts\python.exe .\scripts\AI375_Phase6.py
```

Check that both outputs contain:

- 1,610 images
- 68,202 eligible targets

The submitted run produced 11,593 baseline and 35,465 fine-tuned true positives.

Machine speed and software versions can affect reruns.

### 4. Run a Live Camera

After Phase 5, connect your camera.

Replace `0` with its local device index if needed.

```powershell
.\.venv\Scripts\python.exe .\scripts\AI375_Phase7.py --camera 0 --imgsz 640
```

Click the preview, wait for FPS to appear and press **R** to record 18 seconds.

**Q** cancels.

The script saves the video and timing logs under `demo/`.

---

## Optional: Train a New Model in Google Colab

After Phase 3, generate the training archive and notebook.

```powershell
.\.venv\Scripts\python.exe .\scripts\AI375_Phase4.py
```

Upload `phase4/AI375_train_val.zip` to the top level of My Drive.

Open `phase4/AI375_Train.ipynb` with a Colab GPU and run the cells.

Keep sufficient Drive space for checkpoints.

The notebook runs a short pilot before the main training run.

A new run can produce different weights. Phase 5 checks the submitted checkpoint hash.

Evaluate new weights in a separate run and retain their own results and model digest.

---

## Repository Guide

| Location | Contents |
|---|---|
| `scripts/` | Dataset preparation, baseline, Colab notebook generation, paired evaluation, figures and live camera |
| `configs/` | Dataset class order and evaluation settings |
| `evidence/` | Tables, plots, timing samples, paired test scenes and training logs |
| `original_run/` | Archived scripts and outputs from the original machine, including per-image results |
| `report/` | Six-page technical report |
| `demo/` | Live camera recordings and timing logs |

---

## Limitations

1. One training seed limits the strength of generalization claims.
2. A custom six-group mapping limits direct comparison with standard COCO metrics.
3. Aerial test images and ground-level camera footage differ in viewpoint, object size and lighting.
4. The fine-tuned model produces more false positives, particularly in crowded scenes.
5. Person precision decreased despite improvements in overall precision.
6. A useful follow-up would compare several training seeds and select a confidence threshold on validation images for a fixed false-positive budget.

---

## References

1. [VisDrone Dataset and Official Split Definitions](https://github.com/VisDrone/VisDrone-Dataset)
2. Zhu et al., [Vision Meets Drones: A Challenge (2018)](https://arxiv.org/abs/1804.07437)
3. [Ultralytics VisDrone Dataset Documentation](https://docs.ultralytics.com/datasets/detect/visdrone/)
4. [Ultralytics YOLOv8 Model Documentation](https://docs.ultralytics.com/models/yolov8/)

---

## Academic Information

**Course:** AI 375 – Computer Vision  
**Assignment:** Assignment 2  
**University:** University of Management and Technology, Lahore

**Submitted By:** Erva Farooq  
**Registration Number:** F2023376176  
**Section:** A-1