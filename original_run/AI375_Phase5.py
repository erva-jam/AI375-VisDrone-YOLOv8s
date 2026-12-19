import json
import csv
import time
import random
import zipfile
import hashlib
import os
import shutil
import numpy as np
import pandas as pd
import cv2
import torch
from pathlib import Path
from ultralytics import YOLO
import AI375_Phase3_Full as scorer

ROOT = Path(__file__).resolve().parents[1]

archive = Path.home() / "Downloads" / "AI375_verified.zip"

training = ROOT / "runs" / "train" / "verified"
training.mkdir(parents=True, exist_ok=True)

print("STEP 1 - Checking recovered model ZIP")

assert archive.exists(), "ZIP missing"

required = [
    "best.pt",
    "last.pt",
    "args.yaml",
    "results.csv",
    "checkpoint_comparison.csv"
]

with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None, "ZIP damaged"
    for name in required:
        assert name in z.namelist(), name
        with z.open(name) as source:
            with (training / name).open("wb") as target:
                shutil.copyfileobj(source, target)

print("PASS - ZIP verified and extracted")

history = pd.read_csv(training / "results.csv")
history.columns = history.columns.str.strip()

assert len(history) == 30, "Incomplete training history"

print("PASS - 30 training epochs verified")

selection = pd.read_csv(
    training / "checkpoint_comparison.csv"
)

print("\nRecovery checkpoint comparison:")
print(selection.to_string(index=False))

base_dir = (
    ROOT / "results" / "baseline" /
    "test_cache" / "6bab17d70038"
)

settings = json.loads(
    (base_dir / "settings.json").read_text()
)

cfg = json.loads(
    (ROOT / "configs" / "protocol.json").read_text()
)

assert cfg == settings["protocol"], "Protocol changed"

audit = (
    ROOT / "data" / "audit" /
    settings["reviewed_audit"]
)

assert scorer.digest(
    audit / "manifest.csv"
) == settings["manifest"]

with (audit / "manifest.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    all_rows = list(csv.DictReader(f))

rows = [
    r for r in all_rows
    if r["split"] == "test-dev"
]

assert len(rows) == 1610

original = ROOT / "weights" / "yolov8s.pt"
trained = training / "best.pt"

assert scorer.digest(original) == settings["sha256"]

print("\nSTEP 2 - Loading both models")

baseline = YOLO(str(original))
tuned = YOLO(str(trained))

assert len(baseline.names) == 80
assert len(tuned.names) == 10

print("PASS - Both models loaded successfully")
print("Fine-tuned classes:", tuned.names)

model_hash = scorer.digest(trained)[:12]

out = ROOT / "results" / "tuned" / model_hash
comparison = ROOT / "results" / "comparison" / model_hash

out.mkdir(parents=True, exist_ok=True)
comparison.mkdir(parents=True, exist_ok=True)

mapping = {
    0: "person",
    1: "person",
    2: "bicycle",
    3: "car",
    5: "truck",
    8: "bus",
    9: "motorcycle"
}

base_options = settings["options"].copy()

assert base_options["imgsz"] == 960
assert base_options["device"] == "cpu"

tuned_options = base_options.copy()
tuned_options["classes"] = sorted(mapping)

print("\nSTEP 3 - Evaluating 1610 test images")

start = time.perf_counter()
processed = 0

for i, row in enumerate(rows, 1):

    uid = row["id"]

    image = (
        ROOT / "data" / "yolo" /
        "images" / "test-dev" / (uid + ".jpg")
    )

    assert scorer.digest(image) == row["sha256"]

    target = out / (uid + ".json")

    if target.exists():
        continue

    result = tuned.predict(
        source=str(image),
        **tuned_options
    )[0]

    predictions = []

    for x1, y1, x2, y2, confidence, cls in (
        result.boxes.data.cpu().tolist()
    ):
        predictions.append({
            "xyxy": [x1, y1, x2, y2],
            "score": confidence,
            "visdrone_yolo": int(cls),
            "category": mapping[int(cls)]
        })

    temporary = target.with_suffix(".tmp")

    temporary.write_text(
        json.dumps({
            "id": uid,
            "predictions": predictions
        }, allow_nan=False)
    )

    temporary.replace(target)

    processed += 1

    if processed == 1 or i % 25 == 0:
        elapsed = time.perf_counter() - start
        remaining = elapsed / processed * (1610-i) / 60

        print(
            f"{i}/1610 | Remaining: "
            f"{remaining:.1f} minutes",
            flush=True
        )

print("\nSTEP 4 - Calculating accuracy metrics")

scorer.evaluate(ROOT, audit, out, rows, cfg)

b = json.loads(
    (base_dir / "metrics.json").read_text()
)

t = json.loads(
    (out / "metrics.json").read_text()
)

for m in [b, t]:
    assert m["targets"] == 68202
    assert m["images"] == 1610
    assert m["small_targets"] == 47373
    assert m["tp"] + m["fn"] == m["targets"]

print("\nSTEP 5 - Crowded scene evaluation")

val_counts = []

for r in all_rows:
    if r["split"] == "val":
        label = (
            ROOT / "data" / "yolo" / "labels" /
            "val" / (r["id"] + ".txt")
        )

        count = sum(
            int(line.split()[0]) in mapping
            for line in label.read_text().splitlines()
        )

        val_counts.append(count)

cutoff = int(np.ceil(np.percentile(val_counts, 75)))

for metric, folder in [(b, base_dir), (t, out)]:

    per_image = pd.read_csv(
        folder / "per_image_class.csv"
    )

    grouped = per_image.groupby("image")[
        ["targets", "tp", "fp"]
    ].sum()

    crowded = grouped[grouped.targets >= cutoff]

    metric["crowded_recall"] = float(
        crowded.tp.sum() / crowded.targets.sum()
    )

    metric["crowded_fp_per_image"] = float(
        crowded.fp.mean()
    )

    metric["crowded_images"] = len(crowded)

print("Crowded scene threshold:", cutoff)

print("\nSTEP 6 - Fair CPU speed benchmark")

random.seed(42)
sample = random.sample(rows, 200)

models = {
    "Baseline": (baseline, base_options),
    "FineTuned": (tuned, tuned_options)
}

def load_image(row):
    path = (
        ROOT / "data" / "yolo" / "images" /
        "test-dev" / (row["id"] + ".jpg")
    )

    frame = cv2.imread(str(path))
    assert frame is not None
    return frame

for name, (model, options) in models.items():

    print("Warming up:", name, flush=True)

    for row in sample[:30]:
        model.predict(
            source=load_image(row),
            **options
        )

records = []

for repeat in range(3):

    order = list(models.keys())

    if repeat % 2:
        order.reverse()

    for i, row in enumerate(sample, 1):

        frame = load_image(row)

        current_order = (
            order if i % 2 else order[::-1]
        )

        for name in current_order:

            model, options = models[name]

            begin = time.perf_counter()

            result = model.predict(
                source=frame,
                **options
            )[0]

            ms = (
                time.perf_counter() - begin
            ) * 1000

            records.append({
                "model": name,
                "repeat": repeat + 1,
                "image": row["id"],
                "milliseconds": ms,
                "forward_ms": result.speed["inference"]
            })

        if i % 25 == 0:
            print(
                f"Benchmark {repeat+1}/3 | {i}/200",
                flush=True
            )

timings = pd.DataFrame(records)

timings.to_csv(
    comparison / "timings.csv",
    index=False
)

for name, metric in [
    ("Baseline", b),
    ("FineTuned", t)
]:

    values = timings[timings.model == name]

    mean_ms = float(values.milliseconds.mean())

    metric["inference_ms"] = mean_ms
    metric["fps"] = 1000 / mean_ms

    metric["forward_ms"] = float(
        values.forward_ms.mean()
    )

    metric["median_ms"] = float(
        values.milliseconds.median()
    )

    metric["p95_ms"] = float(
        values.milliseconds.quantile(0.95)
    )

    metric.pop("timing", None)

print("\nSTEP 7 - Saving final results")

metrics = [
    "precision",
    "recall",
    "mAP50",
    "mAP50_95",
    "small_recall",
    "crowded_recall",
    "fp_per_image",
    "crowded_fp_per_image",
    "tp",
    "fp",
    "fn",
    "inference_ms",
    "fps",
    "forward_ms",
    "median_ms",
    "p95_ms"
]

percentage = metrics[:6]

results = []

for key in metrics:

    factor = 100 if key in percentage else 1

    x = b[key] * factor
    y = t[key] * factor

    results.append({
        "Metric": key,
        "Baseline": x,
        "FineTuned": y,
        "AbsoluteChange": y-x,
        "RelativeChangePercent": (
            (y-x)/x*100 if x else None
        )
    })

df = pd.DataFrame(results)

df.to_csv(
    comparison / "comparison.csv",
    index=False
)

with (comparison / "paired.json").open("w") as f:
    json.dump({
        "baseline": b,
        "fine_tuned": t,
        "crowd_threshold": cutoff,
        "resolution": 960,
        "device": "CPU",
        "seed": 42,
        "warmup_images": 30,
        "benchmark_images": 200,
        "repetitions": 3,
        "checkpoint_sha256": scorer.digest(trained),
        "scope": "Six shared semantic categories"
    }, f, indent=2)

print("\n" + "="*70)
print("FINAL BASELINE VS FINE-TUNED RESULTS")
print("="*70)

print(df.round(4).to_string(index=False))

print("\nPASS - PHASE 5 COMPLETED SUCCESSFULLY")
print("Results saved:", comparison)

os.startfile(str(comparison))
