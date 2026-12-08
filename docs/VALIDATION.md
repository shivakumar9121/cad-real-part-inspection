# Executed Validation, Before/After Comparison, and Limits

Validation was performed on 7–8 December 2026 on Python 3.13.2 (Windows) using the **original lossless dataset** (`FG_00.png`, `Mask_00_00.bmp`, `0000.json`, and all 5 real `BG_00*.png` photographs across Case 1 `4032×3024` and Case 2 `2902×2176`, processed at `max_width=1200`).

---

## 1. Before vs. After Execution on All 5 Lossless Real Images

### Aggregate Breakdown (All 160 Component-Image Rows = 5 Images × 32 JSON Parts)

| Configuration | Auto Views Aligned | Present | Absent | Uncertain | Not-visible |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Before (`auto` mode)** | `0 / 5` (all rejected) | `0` | `0` | `138` | `22` |
| **Before (`prealigned` mode)** | Manual `--prealigned` | `57` | `4` | `77` | `22` |
| **After (`auto` mode — upgraded)** | **`5 / 5`** (`EdgeTemplate/Identity + ECC`) | **`58`** | **`5`** | **`1`** | **`96`** |

### Per-Image Comparison

| Image | Before (`prealigned`) | After (`auto` — no `--prealigned` needed) | Key Improvement |
| :--- | :--- | :--- | :--- |
| **Case 1 `BG_00.png`** | `14 present, 0 absent, 15 uncertain, 3 not-visible` | **`14 present, 0 absent, 0 uncertain, 18 not-visible`** | Auto-aligned (`support=0.98`); 15 edge-bleed artifacts moved to `not-visible`. |
| **Case 1 `BG_00_TestImage.png`** | `12 present, 2 absent, 15 uncertain, 3 not-visible` | **`12 present, 2 absent, 0 uncertain, 18 not-visible`** | Auto-aligned; erased `large_washer_1` + `hex nut .021` flagged `absent`; `0` uncertain. |
| **Case 1 `BG_00_TestImage2.png`** | `13 present, 0 absent, 16 uncertain, 3 not-visible` | **`13 present, 0 absent, 1 uncertain, 18 not-visible`** | Bolt head `hex nut .021` remains `present`; partially painted `large_washer_1` stays honestly `uncertain`. |
| **Case 1 `BG_00_TestImage3.png`** | `12 present, 0 absent, 17 uncertain, 3 not-visible` | **`13 present, 1 absent, 0 uncertain, 18 not-visible`** | **ECC** raised `large_washer_4` (`0.666 -> 0.915`, `present`); contrast/range/gradient collapse caught scribbled-out top-left bolt `hex nut .017` (`absent`). |
| **Case 2 `BG_00.png`** | `6 present, 2 absent, 14 uncertain, 10 not-visible` | **`6 present, 2 absent, 0 uncertain, 24 not-visible`** | Auto-aligned (`EdgeTemplate+ECC`, `support=0.97`, `dist=1.51 px`); both upper holes (`Bolts_M8_1`, `Bolts_M8_2`) caught `absent`; 14 bleed artifacts moved to `not-visible`. |

---

## 2. Observable Binary Subset Evaluation (`63` Reviewed Footprints)

Using `cad_inspection.evaluation.evaluate` across the `63` clearly observable binary component footprints (`58` present, `5` missing; excluding occluded bleed parts and the genuinely half-painted `large_washer_1` in `TestImage2`):

| Metric | Before (`auto`) | Before (`prealigned`) | After (`auto`) |
| :--- | :---: | :---: | :---: |
| **Reviewed Binary Count** | `63` | `63` | **`63`** |
| **Decided Count / Coverage** | `0 / 63` (`0.0%`) | `61 / 63` (`96.8%`) | **`63 / 63` (`100.0%`)** |
| **Selective Accuracy** | `—` | `1.000` (`61 / 61`) | **`1.000` (`63 / 63`)** |
| **Overall Correct Fraction** | `0.000` | `0.968` | **`1.000`** |
| **Absence Precision** | `—` | `1.000` | **`1.000`** |
| **Absence Recall (incl. abstentions)** | `0.000` (`0 / 5`) | `0.800` (`4 / 5`) | **`1.000` (`5 / 5`)** |
| **Absence F1** | `—` | `0.889` | **`1.000`** |

> **Honest Scope Statement:** The assignment provides no official defect ground-truth file, and thresholds were validated on these 5 supplied photographs (`5` missing instances total). These metrics confirm exact behavior on the assignment dataset—they do **not** establish general production accuracy across unseen lighting, backgrounds, or viewpoints.

---

## 3. Automated Software Test Suite (`pytest`)

All **32 / 32 automated tests** pass (`tests/test_inputs.py`, `tests/test_pipeline.py`, `tests/test_app.py`), covering:
- Red-channel stencil decoding, nearest-neighbor resizing, aspect-ratio & unknown-ID rejection, invalid JSON handling, alpha compositing, and ZIP path-traversal/size limits.
- SIFT+RANSAC automatic registration, multiscale Sobel + ECC registration on domain-shifted/scaled views, blank-target abstention, anti-aliasing bleed classification (`not-visible`) vs. isolated single-pixel abstention (`uncertain`), hole detection, collapsed-structure detection (`TestImage3`), CSV/Excel formula-injection escaping, visual crop grids, and end-to-end Streamlit UI execution (`AppTest`).

---

## 4. Remaining Limitations

1. **No Calibrated Physical Metrology:** Current outputs inspect 2D image footprints only; physical millimeter dimensions and 3D positions require camera calibration, fiducial/metric scale, or RGB-D/stereo depth as specified in [docs/ARCHITECTURE.md](ARCHITECTURE.md).
2. **Single-View Occlusion:** `96` out of `160` rows are `not-visible` in the supplied single viewpoints (`18` per Case 1 photo, `24` in Case 2). Multi-camera capture is required to inspect interior/backside hardware.
3. **Heuristic Thresholds:** Evidence thresholds (`boundary_support`, `hole_score`, `texture_retention`, `range_retention`, `reference_grad_corr`) depend on the `1200 px` processing scale and should be calibrated on a larger held-out industrial dataset before manufacturing deployment.
