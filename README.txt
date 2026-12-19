AI 375 COMPUTER VISION | ASSIGNMENT 2
Small Object Detection Using YOLOv8 – Baseline vs Fine-Tuned Model
Erva Farooq | F2023376176 | A-1| UMT Lahore

1. Experiment
The original COCO YOLOv8s and the 10-class fine-tuned YOLOv8s used the same
initial weights. Both were evaluated on the same 1,610 held-out images at
960 x 960 using the same Windows CPU and six shared categories. See evidence/
for retained original tables, all 30 logged epochs, training options, graphs,
five matched scenes, error examples, timing samples and a checkpoint ranking.
The scripts regenerate outputs separately and leave evidence/ unchanged.

2. Data
Official source https://github.com/VisDrone/VisDrone-Dataset
Mirror and dataset specification https://docs.ultralytics.com/datasets/detect/visdrone/
Use VisDrone2019-DET. The preparation script downloads the three labeled ZIPs
from Ultralytics release assets. It also accepts the original ZIPs in data/raw/.
Never include the training data in the repository.

Split       Images       Valid targets       Small targets
train        6,471             343,200             207,521
val            548              38,759              26,575
test-dev     1,610              75,102              50,816

The conversion clips boxes before normalizing the center, width and height.
It converts category IDs 1 through 10 to 0 through 9. It drops category 11,
retains score-zero and category-zero regions separately, and filters invalid
and duplicate boxes. The original audit counted 14,198 ignored rows, four
duplicates and three invalid rows. File IDs, SHA-256 and thumbnail hashes
flag possible leakage. These checks cannot exclude every related frame.
The training package contains train and validation only. Seed 42 controls
sample selection and training. The fixed test split never selects weights.

3. Environment
Windows ThinkPad, Intel Core i5-8250U, 16 GB RAM, Python 3.10.0, VS Code.
Local versions in requirements.txt follow the successful installation log.
Training used a Colab Tesla T4, Python 3.13.18, PyTorch 2.14.1+cu130 and
Ultralytics 8.4.243. The training notebook uses Colab's existing PyTorch.
Local paired evaluation used Ultralytics 8.4.242. Hardware availability and
package versions can change. Repeated runs can yield slightly different scores.

4. Reproduce the submitted evaluation
Use Windows PowerShell in a fresh repository checkout. Use the author's
AI375_verified.zip from the assignment release or submission. Save it under
Downloads. Only load trusted checkpoint files. The SHA-256 of the submitted best.pt is
listed below.
f9bef3d3a024d89ae27ac789bd5686667ae8e0ba10b1b1f12de1c159689a6945

Run these in order. Use Python 3.10 for the local setup.
python setup.py
.\.venv\Scripts\python.exe .\scripts\AI375_Phase2_VSCode.py
.\.venv\Scripts\python.exe .\scripts\AI375_Phase3_VSCode.py

Inspect the audit JPGs and confirm with YES if the labels look correct.
The brief check downloads yolov8s.pt and uses validation images only.
.\.venv\Scripts\python.exe .\scripts\AI375_Phase3_Full.py
.\.venv\Scripts\python.exe .\scripts\AI375_Phase5.py
.\.venv\Scripts\python.exe .\scripts\AI375_Phase6.py

The baseline writes results/baseline/test_cache/current.txt after scoring.
Phase 5 reads that identifier and verifies the original recovery checkpoint.
It writes paired.json, timing data and tables under results/comparison/.
Phase 6 creates a figures folder and ZIP. Its CSV column layout may differ
from the original retained exports. Verify 68,202 eligible targets, including
47,373 small targets. The submitted TP counts were 11,593 and 35,465.

5. Reproduce training separately
After Phase 3, run the following from the same project root.
.\.venv\Scripts\python.exe .\scripts\AI375_Phase4.py

The script creates phase4/AI375_Train.ipynb and AI375_train_val.zip from the
local dataset. Use an account with enough free Drive capacity for both the ZIP
and all checkpoints. Upload the ZIP to My Drive at the top level and execute
the notebook with a Colab GPU. A small independent pilot precedes full training.
Keep the generated notebook with outputs. If an unfinished checkpoint has its
optimizer state, rerunning the notebook attempts to resume it.

AdamW, initial LR 0.001, weight decay 0.0005, batch 4, 30 epochs, patience 8,
three warm-up epochs, automatic mixed precision, horizontal flip 0.5, scale
0.3 and mosaic 0.5 with mosaic disabled for the last five scheduled epochs.
See evidence/args.yaml for all settings. Its absolute paths describe the run.
The notebook generates a runtime-specific YAML. The local template under
configs/ documents the class order.

Recovery disclosure
The original best.pt could not be read at final validation. Six available
checkpoints were evaluated on the 548-image validation split with batch 4,
imgsz 960, confidence 0.001, NMS IoU 0.70 and max_det 500. The in-memory
recovery led at mAP50-95 0.286185 versus 0.286143 for last.pt. That copy
became the submitted best.pt. It is not the original epoch 28 checkpoint.
The exact recovered checkpoint is needed for the frozen comparison. A fresh
training run produces different weights and must be evaluated separately.

6. Interpretation
The comparison merges pedestrian and people, maps motor to motorcycle, keeps
car, truck, bicycle and bus, and excludes van, tricycle and awning-tricycle.
Class-agnostic NMS uses IoU 0.70 and a 500-box cap. Matching is same-class,
one-to-one at IoU 0.50 for pooled precision and recall at confidence 0.25.
Ignore unmatched predictions with at least half their own area inside the
union of ignored regions. AP uses a 0.001 score floor and 101 recall levels.
Average AP over the six categories and ten IoUs spaced by 0.05 for mAP50-95.
This is a course comparison. Official VisDrone leaderboard scores differ.
Small means area below 1,024 original square pixels. Crowded means at least
85 common targets, using the validation 75th percentile. This selected 148
test images. See evidence/notes.txt for figure definitions.

Batch-one CPU timings use 30 warm-ups and three paired passes over the same
200 predecoded test images. Prediction time includes preprocessing, forward
pass and postprocessing, excluding image decoding and rendering. FPS equals
1,000 divided by mean milliseconds. See evidence/timings.csv for forward time.

7. Live camera
After Phase 5 run the following in a permitted location with relevant objects.
.\.venv\Scripts\python.exe .\scripts\AI375_Phase7.py
Press R in the camera window to start an 18-second recording or Q to cancel.
For a second camera append --camera 1. For a faster preview append --imgsz 640
and disclose the different demo setting. Keep the test results at 960.
Output includes the MP4, frame_log.csv and demo_info.json in demo/take_*.
The encoded playback rate is separate from measured detection throughput.

Sources
https://docs.ultralytics.com/models/yolov8/
https://docs.ultralytics.com/modes/train/
https://arxiv.org/abs/1804.07437
