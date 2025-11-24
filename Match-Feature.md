# Matching Module (`match_main`)

The **Matching Module** compares **OCR-detected unit numbers** against **reference units** extracted during the **regex stage** (`unit_final`).
It generates:

* Per-image detailed logs → `/outputs/matching/logs/*.json`
* Append-only database → `matching.jsonl`
* A compact runtime summary → `state["match_main"]`

---

# Table of Contents

1. [Purpose](#purpose)
2. [Contract (Inputs/Outputs)](#contract-inputs--outputs)
3. [Configuration](#configuration)
4. [High-Level Flow](#high-level-flow)
5. [Key Functions](#key-functions)
6. [Examples](#examples)
7. [Edge Cases & Notes](#edge-cases--notes)
8. [Troubleshooting](#troubleshooting)
9. [Unit Test Suggestions](#unit-test-suggestions)
10. [File Locations](#file-locations)

---

# Purpose

The Matching Module determines whether **any OCR-detected unit number** matches the **expected unit** for that order, based on reference units produced by your regex stage.

It outputs:

* **Per-image log JSON** (full details)
* **Append-only JSONL database** (one entry per processed image)
* **A summarized, human-readable match result** in the pipeline state

Used to answer:

> **Does this image’s OCR contain a unit number that matches the regex-derived reference?**

---

# Contract (Inputs / Outputs)

## Function signature

```python
process(state: Dict[str, Any], logger) -> Dict[str, Any]
```

---

## Required `state` fields

| Key            | Description                                                                                                                               |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| **meta**       | Must include `filename`, `name`, or `image_name`. Used to extract `order_id` and `image_name`.                                            |
| **csv_df**     | Pandas DataFrame enriched by regex stage. Must contain columns: `order_id`, `unit_final`, `unit_suspicious`.                              |
| **ocr**        | OCR output. Must contain a list in `ocr[ocr_results_key]` (default: `"results"`). Each item should have `text` and optionally `cls_name`. |
| **regex_main** | (Optional) Debug info from regex stage; included in logs.                                                                                 |

---

## Output: `state["match_main"]`

| Field                     | Meaning                                                |
| ------------------------- | ------------------------------------------------------ |
| **passed**                | Whether matching module executed without exception     |
| **overall_passed**        | `True` if at least one OCR token matches any reference |
| **rows_ref**              | Number of reference units considered                   |
| **rows_ocr**              | Number of OCR tokens considered                        |
| **ocr_values_raw**        | Raw OCR texts                                          |
| **ocr_values_norm**       | Normalized OCR texts                                   |
| **regex_refs_raw**        | Raw regex unit_final values                            |
| **regex_refs_norm**       | Normalized regex reference units                       |
| **matched_pairs**         | List of structured match results                       |
| **num_matches_true**      | Count of matches where `status == True`                |
| **num_matches_na**        | Count of `status == "N/A"` (ignored classes)           |
| **first_true_match**      | First passing match, if any                            |
| **suspicious_refs_count** | Number of regex refs flagged as suspicious             |
| **log_json**              | Path to per-image log file                             |
| **db_jsonl**              | Path to JSONL append-only DB                           |

---

## Side Effects (Output Files)

```
<output_root>/
  <matching_output_dir>/
    <matching_logs_dir>/      # per-image logs
      <image_name>_<timestamp>.json
    <matching_db_file>        # append-only JSONL
```

---

## Success Criteria

* No exception occurs
* `state["match_main"]["passed"] == True`
* `overall_passed == True` when at least one match succeeds

---

# Configuration

Defined in:

```
config/match_config.yaml
```

Under:

```yaml
match:
  match_main:
    ...
```

## Default Settings

### Output paths

| Key                   | Default            |
| --------------------- | ------------------ |
| `output_root`         | `"outputs"`        |
| `matching_output_dir` | `"matching"`       |
| `matching_logs_dir`   | `"logs"`           |
| `matching_db_file`    | `"matching.jsonl"` |

---

### CSV column names

| Key                   | Default             |
| --------------------- | ------------------- |
| `order_col`           | `"order_id"`        |
| `unit_final_col`      | `"unit_final"`      |
| `unit_suspicious_col` | `"unit_suspicious"` |

---

### OCR

| Key               | Default     | Meaning                                          |
| ----------------- | ----------- | ------------------------------------------------ |
| `ocr_results_key` | `"results"` | Key inside `state["ocr"]` where OCR entries live |

---

### Matching behavior

| Key                              | Default | Meaning                                |
| -------------------------------- | ------- | -------------------------------------- |
| `allow_partial_containment`      | `true`  | `ref_norm in ocr_norm`                 |
| `ignore_parcel_label_in_scoring` | `false` | Don’t count `"parcel_label"` tokens    |
| `dedupe_by_normalized_text`      | `true`  | Avoid duplicate normalized OCR entries |

---

### Performance

| Key                  | Default | Meaning                           |
| -------------------- | ------- | --------------------------------- |
| `max_refs_per_order` | `20`    | Cap for large orders              |
| `skip_if_no_refs`    | `false` | Skip match if no regex references |

> **Note:** If you change csv_df column names upstream, update the YAML here.

---

# High-Level Flow

1. **Load config**
2. **Validate `csv_df`**
3. **Extract `order_id` + `image_name` from meta**
4. **Get reference units**
   From `state["csv_df"]` → extract `unit_final`, normalize it
5. **Get OCR entries**
   Extract `text`, normalize, read `cls_name`
6. **Match OCR to refs**

   * Normalized comparison
   * Optional substring containment
   * Skip parcel labels
   * Deduplicate identical normalized OCR values
7. **Build per-image payload**
8. **Write JSON log**
9. **Append JSONL DB**
10. **Return updated state**

---

# Key Functions

### `normalize_text(text)`

* Remove all non-alphanumeric characters
* Remove spaces
* Strip leading zeros if result is numeric

Examples:

| Input                | Output           |
| -------------------- | ---------------- |
| `"11-73"`            | `"1173"`         |
| `"#10-308 Our Home"` | `"10308OurHome"` |
| `"0012"`             | `"12"`           |

---

### `extract_order_from_meta(meta)`

* Reads `filename`, `name`, or `image_name`
* Splits at first underscore to extract `<order_id>`
  Example: `1949418_02.jpg` → `order_id = "1949418"`

---

### `get_reference_units(csv_df, order_id, ...)`

Returns:

```json
[
  {
    "unit_final": "1173",
    "unit_norm": "1173",
    "unit_suspicious": false
  }
]
```

---

### `get_ocr_entries(state, cfg, logger)`

Produces:

```json
{
  "text_raw": "11-73",
  "text_norm": "1173",
  "cls_name": "unit_num"
}
```

---

### `match_ocr_to_refs(...)`

Returns list of structured match results:

```json
{
  "unit_number_ocr_raw": "11-73",
  "unit_number_ocr_norm": "1173",
  "class_name": "unit_num",
  "unit_number_regex_norm": "1173",
  "status": true
}
```

---

### `write_match_log(payload, ...)`

Writes:

```
outputs/matching/logs/<image_stem>_<timestamp>.json
```

---

### `append_match_db(payload, ...)`

Appends JSONL entry:

```
outputs/matching/matching.jsonl
```

---

# Examples

## Minimal input state

```python
state = {
  "meta": {"filename": "1949418_02.jpg"},
  "csv_df": DataFrame([...]),
  "ocr": {
    "results": [
      {"text": "11-73", "cls_name": "unit_num"}
    ]
  },
  "regex_main": {...}
}
```

Result:

* `"11-73"` → `"1173"`
* reference `"1173"` from regex
  → `overall_passed = True`

---

## Example JSONL Entry

```json
{
  "timestamp": "2025-11-23T17:15:02",
  "order_id": "1949418",
  "image_name": "1949418_02.jpg",
  "regex_refs": [
    { "unit_final": "1173", "unit_norm": "1173", "unit_suspicious": false }
  ],
  "ocr_entries": [
    { "text_raw": "11-73", "text_norm": "1173", "cls_name": "unit_num" }
  ],
  "matches": [
    {
      "unit_number_ocr_raw": "11-73",
      "unit_number_ocr_norm": "1173",
      "class_name": "unit_num",
      "unit_number_regex_norm": "1173",
      "status": true
    }
  ],
  "overall_passed": true,
  "regex_state": { ... }
}
```

---

# Edge Cases & Notes

### **1. Mixed alphanumeric normalization**

`"#10-308 Our Home"` → `"10308OurHome"`

May produce false negatives if reference is numeric-only.

---

### **2. Leading zeros removed**

`"0012"` → `"12"`
Good for consistency; confirm if upstream references expect zero-padding.

---

### **3. Partial containment**

If enabled:

* Ref = `"112"`
* OCR = `"01 12"` → normalized `"0112"`
  Result: **Matches**

But `"1112"` also contains `"112"` → possible false positive.

---

### **4. Dedupe enabled**

Only first instance of identical `text_norm` used.

---

### **5. No references**

If `skip_if_no_refs = true` → early exit with error.

---

# Troubleshooting

| Error                               | Fix                                                         |
| ----------------------------------- | ----------------------------------------------------------- |
| `"csv_df missing or not DataFrame"` | Ensure regex stage assigns `state["csv_df"]`.               |
| `"order_id parse failed"`           | Meta must include filename in `<order>_<index>.jpg` format. |
| OCR not a list                      | Check `ocr_results_key` matches your OCR output structure.  |
| False negatives for mixed OCR       | Filter OCR tokens based on `cls_name`.                      |
| `matching.jsonl` too large          | Rotate, archive, or compress.                               |

---

# Unit Test Suggestions

### Normalization

* digits, alphas, mixed, spaces, leading zeros

### Order extraction

* filenames with/without underscores

### Reference extraction

* missing order vs present order
* suspicious flags

### OCR extraction

* missing entries
* alternative cls_name patterns

### Matching logic

* exact match
* partial match
* dedupe
* ignored `"parcel_label"`
* mixed alphanumeric

### Full pipeline test

Simulate end-to-end call with mock logger.

---

# File Locations

| File                              | Purpose              |
| --------------------------------- | -------------------- |
| `src/components/match_main.py`    | Matching module code |
| `src/config/match_config.yaml`    | Configuration        |
| `outputs/matching/logs/`          | Per-image logs       |
| `outputs/matching/matching.jsonl` | Append-only DB       |

---
