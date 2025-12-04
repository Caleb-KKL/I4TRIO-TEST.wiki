# Object Detection (YOLOv11m)

This module runs **Ultralytics YOLOv11m** on a preprocessed image, applies **global + per-class confidence thresholds**, builds **ROI crops** for downstream OCR, and writes **JSON logs + an append-only JSONL DB**.

Key outputs:

* `state["yolo"]` – full detection summary, selection logic, and artifacts
* `state["roi_crops"]` – in-memory PIL crops for OCR and UI
* Optional: `state["roi_for_ocr"]` – **only the top-1 `unit_num`** (if enabled)
* Per-image logs under `outputs/yolo/logs/` and DB at `outputs/yolo/yolo_db.jsonl`

---

## Table of Contents

1. [Purpose](#purpose)
2. [Contract](#contract-inputs--outputs)
3. [Configuration (yolo_config.yaml + env)](#configuration)
4. [High-Level Flow](#high-level-flow)
5. [Detection Parsing & Thresholding](#detection-parsing--thresholding)
6. [ROI Crops & OCR Handoff](#roi-crops--ocr-handoff)
7. [Overlay Image Rendering](#overlay-image-rendering)
8. [Logging & YOLO DB](#logging--yolo-db)
9. [File & Path Layout](#file--path-layout)
10. [Examples](#examples)
11. [Edge Cases & Notes](#edge-cases--notes)
12. [Troubleshooting](#troubleshooting)
13. [Unit Test Suggestions](#unit-test-suggestions)
14. [Future Improvements](#future-improvements)

---

## Purpose

The **YOLOv11m Object Detection Module** (`yolo.py`) is responsible for:

* Running **object detection** on an input image (`parcel`, `parcel_label`, `unit_num`)
* Enforcing **global & per-class confidence** thresholds
* Expanding bounding boxes with configurable **margins per class**
* Selecting and cropping **ROIs** for downstream OCR & UI
* Applying a **unit_num vs parcel_label overlap rule** to avoid reading printed labels
* Writing **per-image logs** and an **append-only JSONL DB** for audit and analytics

This module is designed to be **config-driven** via `src/config/yolo_config.yaml` and supports **env-var overrides** for quick tweaking.

---

## Contract (Inputs / Outputs)

### Function Signature

```python
def process(state: Dict[str, Any], logger) -> Dict[str, Any]:
    ...
```

### Expected Inputs in `state`

* `state["image"]`

  * Type: `PIL.Image.Image`
  * Source: **preprocess stage** (already EXIF-fixed, validated, etc.)

* `state["meta"]` *(optional but recommended)*

  * Used for output path construction:
  * `state["meta"]["relative_path"]`: e.g. `"2025/01/01/123456_01.jpeg"`
  * `state["meta"]["filename"]`: e.g. `"123456_01.jpeg"`

* `state["timeline"]` *(optional)*

  * List of pipeline steps; this module will append its own messages.
  * If missing, it will be created.

### Outputs in `state`

* `state["yolo"]` (dict) – main detection summary:

  * `passed: bool` – whether YOLO stage itself ran ok
  * `model_path: str` – path to `.pt` weights
  * `params`:

    * `conf_min`, `conf_max`, `iou`, `per_class_conf`
  * `names: Dict[int, str]` – class id → name mapping
  * `detections: List[dict]` – all filtered detections with margins applied
  * `counts:`

    * `total: int`
    * `by_class: Dict[str, int]`
  * `selection`:

    * `selected_unit_num` – top-1 `unit_num` (or `None`)
    * `overlap_check`:

      * `threshold` – overlap fraction threshold
      * `max_fraction_unit_over_parcel_label`
      * `skip_ocr: bool`
  * `unit_num_all: List[dict]` – all `unit_num` detections (for matching layer)
  * `overlay_url` *(optional)* – URL to overlay image (if generated)
  * `artifacts`:

    * `roi_meta: List[dict]` – JSON-safe ROI metadata (no PIL images)
    * `roi_urls: List[str]` *(optional)* – URLs of saved ROI crops

* `state["roi_crops"]`

  * Type: `List[Dict[str, Any]]`
  * Each ROI:

    * `image`: `PIL.Image.Image` (cropped ROI)
    * `bbox`: `[x1, y1, x2, y2]` (expanded box)
    * `cls_id`, `cls_name`, `conf`
    * `quality` (optional):

      * `var_laplacian: float`
      * `threshold: float`
      * `passed: bool`

* `state["roi_for_ocr"]` *(optional)*

  * Present only when **`UNIT_NUM_TOP1_ONLY = True`** and the top-1 `unit_num` is valid and **not** skipped by the overlap rule.
  * Type: `List[ROI]` with exactly **1 element** (top-1 `unit_num` ROI).
  * If `UNIT_NUM_TOP1_ONLY = False`, this key is **removed** to let OCR see **all** `roi_crops`.

* `state["timeline"]`

  * Appended with messages such as:

    * `"yolo: class names = [...]"`
    * `"yolo: detections=N → next: ocr"`

---

## Configuration

Configuration is primarily controlled via:

* `src/config/yolo_config.yaml`
* Environment variables (for quick overrides)
* Internal defaults (`DEFAULT_CONFIG`) as a fallback

### YAML Path

```text
<project_root>/
  src/
    config/
      yolo_config.yaml
```

### YAML Structure (Summary)

```yaml
yolo:
  model_path: "models/object_detection_models/yolov11m-object.pt"

  # Global prediction thresholds (applied in model.predict and post-filter)
  conf_min: 0.35
  conf_max: 0.98
  iou: 0.60

  # Optional: fallback class names
  class_names:
    - parcel
    - parcel_label
    - unit_num

  # Per-class minimum confidence
  per_class_conf:
    parcel: 0.30
    parcel_label: 0.35
    unit_num: 0.50

  roi:
    target_classes:
      - parcel
      - parcel_label
      - unit_num

    margin_px: 20         # global ROI margin (pixels)
    margin_per_class:
      unit_num: 10        # per-class override for unit_num
      parcel_label: 4     # per-class override for parcel_label

    # unit_num vs parcel_label overlap rule
    unit_vs_parcel_label_overlap_frac: 0.70

    # toggles
    unit_num_top1_only: false  # true: only highest-conf unit_num goes to OCR
    export_enabled: true       # save ROI crops to outputs/rois

  overlay:
    line_width: 3

  quality:
    enabled: true
    var_laplacian_threshold: 120.0
```

### Margin Logic

For each detection, the module computes:

1. Raw YOLO box → `[x1, y1, x2, y2]`
2. Margin lookup:

   * If `margin_per_class[cls_name]` exists → use that
   * Else → use global `margin_px`
3. Expanded ROI box:

```python
margin = margin_per_class.get(cls_name, margin_px)
x1m = max(0, x1 - margin)
y1m = max(0, y1 - margin)
x2m = min(W - 1, x2 + margin)
y2m = min(H - 1, y2 + margin)
```

**Important:**

* Changing `margin_px` **does not affect** `unit_num` or `parcel_label` as long as they have explicit overrides in `margin_per_class`.
* To see global margin effects on `unit_num`, either:

  * Remove `margin_per_class.unit_num`, or
  * Change `margin_per_class.unit_num` directly.

### Environment Variable Overrides

The following env vars override YAML at runtime:

* `YOLO_MODEL_PATH` → `MODEL_PATH`
* `YOLO_CONF_MIN` → `DEFAULT_CONF_MIN`
* `YOLO_CONF_MAX` → `DEFAULT_CONF_MAX`
* `YOLO_IOU`      → `DEFAULT_IOU`
* `UNIT_OVER_PARCEL_LABEL_FRAC` → overlap fraction threshold
* `OUTPUTS_DIR`   → root for all outputs (overlays, rois, logs, db)

Example:

```bash
export YOLO_MODEL_PATH="models/object_detection_models/yolov11m-object-v2.pt"
export YOLO_CONF_MIN=0.40
export UNIT_OVER_PARCEL_LABEL_FRAC=0.80
export OUTPUTS_DIR="/tmp/i4trio_outputs"
```

---

## High-Level Flow

Within `process()`:

1. **Config Load**

   * Calls `_load_yaml_config(logger)` (only once per process)
   * Populates module-level globals from:

     * `yolo_config.yaml`
     * Env vars
     * Internal defaults

2. **Image Preparation**

   * Reads `state["image"]` (PIL)
   * Converts to NumPy RGB: `_as_np(image)`
   * Stores height/width for clipping & margins

3. **Model Load**

   * Lazy-loads Ultralytics model via `_load_model(logger)`
   * Uses `MODEL_PATH` from config/env
   * Fails fast if `.pt` is missing or `ultralytics` is not installed

4. **Prediction**

   * Calls:

     ```python
     results = model.predict(
         source=np_img,
         conf=DEFAULT_CONF_MIN,
         iou=DEFAULT_IOU,
         verbose=False
     )
     ```

5. **Detection Parsing & Thresholding**

   * For each `box` in `r0.boxes`:

     * Map `cls_id → cls_name`
     * Apply global `conf_min` / `conf_max`
     * Apply optional `per_class_conf`
     * Clip box to image bounds
     * Apply ROI margins (global or per-class)
     * Build `dets` list

6. **Unit / Parcel / Label Separation**

   * Split detections into:

     * `unit_dets` (`cls_name == "unit_num"`)
     * `parcel_label_dets` (`cls_name == "parcel_label"`)
     * `parcel_dets` (`cls_name == "parcel"`)

7. **Top-1 Unit Selection & Overlap Check**

   * Choose top-1 `unit_num` by confidence (if any)
   * Compute **overlap fraction** of that unit box **over each parcel_label box**
   * If overlap ≥ threshold (`unit_vs_parcel_label_overlap_frac`):

     * Set `skip_ocr_due_to_overlap = True`

8. **YOLO Summary Assembly**

   * Fill `state["yolo"]` with:

     * Params, names, detections, counts
     * `selection` (selected unit + overlap info)
     * `unit_num_all`

9. **Overlay Rendering** (optional)

   * Draw rectangles and labels on image
   * Save under `<OUTPUTS_DIR>/detections/...`
   * Add `overlay_url` into `state["yolo"]`

10. **ROI Building**

    * For classes in `roi.target_classes` (or matching IDs):

      * Crop expanded box from original image
      * Attach optional `quality` metric
      * Append to `roi_list`
    * Respect **overlap rule** and **top-1 only** toggle

11. **ROI Export**

    * Save each ROI to `<OUTPUTS_DIR>/rois/...`
    * Attach public URLs in `roi["url"]`
    * Store URLs under `state["yolo"]["artifacts"]["roi_urls"]`

12. **Logging & DB**

    * Build JSON-safe `log_record`
    * Write per-image log under `outputs/yolo/logs/...`
    * Append to `outputs/yolo/yolo_db.jsonl`

13. **Timeline Update**

    * Add `"yolo: detections=N → next: ocr"` to `state["timeline"]`

---

## Detection Parsing & Thresholding

### Global Gates

```python
if conf < DEFAULT_CONF_MIN or conf > DEFAULT_CONF_MAX:
    continue
```

* `DEFAULT_CONF_MIN` → from YAML `conf_min` / `YOLO_CONF_MIN`
* `DEFAULT_CONF_MAX` → from YAML `conf_max` / `YOLO_CONF_MAX`

### Per-Class Thresholds

```python
per_thr = _per_class_threshold_for(cls_id, name)
if per_thr is not None and conf < per_thr:
    continue
```

* `per_class_conf` supports both keys:

  * by name: `"unit_num": 0.50`
  * by id: `2: 0.50`

If **either** threshold is specified, detection must pass it.

### Final Detection Entry

Each detection in `state["yolo"]["detections"]` looks like:

```jsonc
{
  "cls_id": 2,
  "cls_name": "unit_num",
  "conf": 0.9234,
  "xyxy_raw": [x1, y1, x2, y2],      // raw YOLO box
  "xyxy":     [x1m, y1m, x2m, y2m]   // margin-expanded & clipped
}
```

---

## ROI Crops & OCR Handoff

### Target Classes

From YAML:

```yaml
roi:
  target_classes:
    - parcel
    - parcel_label
    - unit_num
```

Any detection whose `cls_name` is in this list (or whose `cls_id` matches via names mapping) becomes a **candidate ROI**.

### Overlap Rule (Unit vs Parcel Label)

* The logic tries to avoid OCR on a `unit_num` that is **just printed** on the parcel label region.
* For the **selected top-1 unit_num**, compute:

```python
frac = overlap_area(unit_box ∩ parcel_label_box) / area(parcel_label_box)
```

* If `frac >= unit_vs_parcel_label_overlap_frac`:

  * `skip_ocr_due_to_overlap = True`
  * **All `unit_num` ROIs are dropped for OCR** (they are not sent as `roi_for_ocr`)

Threshold is configurable via:

* YAML: `roi.unit_vs_parcel_label_overlap_frac`
* Env var: `UNIT_OVER_PARCEL_LABEL_FRAC`

### `UNIT_NUM_TOP1_ONLY` Behavior

* `UNIT_NUM_TOP1_ONLY = False`

  * Default in YAML
  * All `unit_num` detections that pass thresholds become ROIs.
  * `state["roi_for_ocr"]` is **cleared**:

    ```python
    state.pop("roi_for_ocr", None)
    ```
  * **OCR** should then use `state["roi_crops"]` directly.

* `UNIT_NUM_TOP1_ONLY = True`

  * Only **top-1 `unit_num`** (by confidence) is used for OCR, and only if:

    * It exists
    * It is **not skipped** by overlap rule

  * In this case, the module sets:

    ```python
    state["roi_for_ocr"] = [selected_roi]
    ```

  * Other unit ROIs still exist in `state["roi_crops"]` but **OCR should only consume `roi_for_ocr`**.

### ROI Quality Metric (Laplacian Variance)

When `quality.enabled = true`:

* For each ROI crop, compute:

  ```python
  vl = var_laplacian(crop)
  ```

* Attach:

  ```jsonc
  "quality": {
    "var_laplacian": 153.21,
    "threshold": 120.0,
    "passed": true
  }
  ```

Currently this is **logging only**; no gating is applied. It can be used later to drop blurry ROIs.

---

## Overlay Image Rendering

If there are any detections:

* Creates an **overlay copy** of the original image.

* Draws bounding boxes:

  * `unit_num` → `(0, 200, 255)` (bluish)
  * others (e.g. `parcel`, `parcel_label`) → `(255, 160, 0)` (orange)

* Draws a small label box above each ROI:

  ```text
  unit_num:0.93
  parcel_label:0.88
  ...
  ```

* Saves to:

  ```text
  <OUTPUTS_DIR>/detections/<relative_path>.png
  ```

* Adds URL (for UI):

  ```python
  state["yolo"]["overlay_url"] = "/outputs/detections/..."
  ```

If overlay generation fails, it logs a warning but **does not fail** the YOLO stage.

---

## Logging & YOLO DB

### Per-Image Log

Path pattern:

```text
<OUTPUTS_DIR>/yolo/logs/<relative_path>.json
```

Structure:

```jsonc
{
  "timestamp": "2025-01-01T12:34:56.789012",
  "image": {
    "relative_path": "2025/01/01/123456_01.jpeg",
    "filename": "123456_01.jpeg"
  },
  "yolo": {
    ...  // full state["yolo"]
  }
}
```

### Append-Only DB

Path:

```text
<OUTPUTS_DIR>/yolo/yolo_db.jsonl
```

Each line is the same `log_record` as above, serialized as one JSON object per line.

This DB can be used for:

* Offline analysis (per-class counts, confidence distributions)
* Auditing inference behaviour over time
* Debugging matching/OCR issues by cross-referencing detections

If writing logs/DB fails, the module logs a warning and continues.

---

## File & Path Layout

Typical layout:

```text
project_root/
  src/
    yolo.py
    config/
      yolo_config.yaml
  models/
    object_detection_models/
      yolov11m-object.pt
  outputs/
    detections/
      ... overlay images ...
    rois/
      ... roi crops ...
    yolo/
      logs/
        ... per-image logs ...
      yolo_db.jsonl
```

* `OUTPUTS_DIR` can be changed via env var.
* All paths are automatically created if missing.

---

## Examples

### Minimal `state` Before Call

```python
from PIL import Image

state = {
    "image": Image.open("tests/data/sample_parcel.jpeg"),
    "meta": {
        "relative_path": "tests/sample_parcel.jpeg",
        "filename": "sample_parcel.jpeg",
    },
    "timeline": [],
}

state = process(state, logger)
```

### Example `state["yolo"]["selection"]`

```jsonc
"selection": {
  "selected_unit_num": {
    "conf": 0.9421,
    "xyxy_raw": [510, 320, 590, 360],
    "xyxy": [500, 310, 600, 370]
  },
  "overlap_check": {
    "threshold": 0.7,
    "max_fraction_unit_over_parcel_label": 0.12,
    "skip_ocr": false
  }
}
```

### Example `state["yolo"]["unit_num_all"]`

```jsonc
"unit_num_all": [
  { "conf": 0.9421, "xyxy_raw": [...], "xyxy": [...] },
  { "conf": 0.8812, "xyxy_raw": [...], "xyxy": [...] },
  ...
]
```

These fields are important for the **matching module**, which may need to consider **all** unit candidates, not just the top-1.

---

## Edge Cases & Notes

1. **No detections**

   * `detections` = `[]`, `counts.total = 0`
   * `timeline` gets `"yolo: no detections"`
   * `state["yolo"]["passed"] = True` (stage ran fine, just nothing found)

2. **Model load failure**

   * Missing `.pt` or import error → `state["yolo"]["passed"] = False`
   * `state["yolo"]["error"]` contains the exception message
   * Timeline logs `"yolo: model load failed: ..."`

3. **Prediction failure**

   * Any error during `model.predict()` → same pattern as above with `"predict failed"`.

4. **Invalid boxes**

   * Boxes that collapse or are out of bounds are filtered out after clipping.

5. **Overlap rule corner cases**

   * If **no parcel_label** detected → overlap check is effectively skipped and `skip_ocr_due_to_overlap = False`.
   * If top-1 `unit_num` is heavily overlapping label → all `unit_num` are blocked from being passed as `roi_for_ocr` (and also from `roi_crops` when checking `cls_name == "unit_num"` inside that loop).

6. **Config hot-reload**

   * YAML is loaded once per process (flag `_CFG_LOADED`).
   * To force reload during dev, restart the process (or tweak code to reset `_CFG_LOADED`).

---

## Troubleshooting

### “YOLO model weights not found”

* Symptom: `FileNotFoundError: YOLO model weights (.pt) not found: ...`
* Checks:

  * Is `model_path` in `yolo_config.yaml` correct?
  * Does `YOLO_MODEL_PATH` env var override something invalid?
  * Is the `.pt` actually present relative to project root?

### “No detections” but object is clearly visible

* Things to try:

  * Lower `conf_min` globally (e.g. 0.30) or for specific class via `per_class_conf`.
  * Check if `class_names` in YAML matches the trained model’s class order.
  * Ensure preprocessing step (`state["image"]`) hasn’t downscaled too aggressively.

### “Unit_num gets dropped when near label”

* Check `selection.overlap_check` inside `state["yolo"]`:

  * If `skip_ocr: true`, it’s due to overlap fraction ≥ threshold.
* To be more tolerant:

  * Increase threshold (e.g. `0.85`) or
  * Temporarily disable with an extreme value (e.g. `1.01`) via YAML or env.

### “ROI crops not exported”

* Ensure:

  * `roi.export_enabled: true`
  * `OUTPUTS_DIR` is writable
* Check for warnings: `"yolo: saving ROI crops failed: ..."`

### “Client/UI can’t show overlays or ROIs”

* Verify:

  * `state["yolo"]["overlay_url"]` exists and matches static file serving path.
  * `state["yolo"]["artifacts"]["roi_urls"]` exists.
  * Your frontend maps `/outputs/...` URLs to `OUTPUTS_DIR` correctly.

---

## Unit Test Suggestions

1. **Config Parsing**

   * Given a YAML with `per_class_conf` and `margin_per_class`, assert:

     * Correct overrides are applied.
     * Env vars override YAML values.

2. **Threshold Logic**

   * Synthetic `r0.boxes` with various confidences:

     * Below global `conf_min` → filtered
     * Above `conf_min` but below `per_class_conf` → filtered
     * Between `conf_min` and `conf_max` and above per-class → kept

3. **Margin & Clipping**

   * Box at edges of the image:

     * Ensure expanded boxes never exceed image bounds.
     * Ensure `margin_per_class` overrides `margin_px`.

4. **Overlap Rule**

   * Create synthetic unit & parcel_label boxes:

     * Overlap < threshold → `skip_ocr = False`
     * Overlap ≥ threshold → `skip_ocr = True`

5. **`UNIT_NUM_TOP1_ONLY` Behaviour**

   * With multiple `unit_num` detections:

     * `unit_num_top1_only = true` → `state["roi_for_ocr"]` has exactly 1 ROI.
     * `unit_num_top1_only = false` → `roi_for_ocr` absent; all unit ROIs in `roi_crops`.

6. **Logging & DB**

   * After one call, verify:

     * `outputs/yolo/logs/<relative_path>.json` exists
     * `outputs/yolo/yolo_db.jsonl` has ≥ 1 line

---

## Future Improvements

* Introduce **quality-based gating** (e.g. skip ROIs with very low Laplacian variance).
* Add **tunable NMS / class-wise NMS** hooks if needed.
* Separate `unit_num` and `parcel_label` ROI export into distinct folders for easier inspection.

* Support **multi-model switching** (e.g. small vs medium models) via config (`model_variant` key).

---
