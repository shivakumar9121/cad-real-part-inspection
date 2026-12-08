# CAD / Real Part Inspection

A Python and Streamlit computer vision solution that verifies whether components visible in a digital CAD rendering are **present**, **absent**, **uncertain**, or **not-visible** in real-world inspection photographs. Every decision includes geometric and structural evidence, side-by-side overlays, zoomed component crops, and downloadable CSV/JSON/HTML/Excel reports.

This repository also documents a high-level **Problem Statement 2** architecture for calibrated 2D/3D placement and dimensional metrology.

---

## Key Capabilities

1. **Strict Input & Lossless Mask Handling (`src/cad_inspection/data.py`):**
   - Validates CAD/real aspect ratios, JSON part-to-stencil mappings, alpha compositing, red-channel/grayscale stencil IDs, and ZIP extraction safety (`safe_extract`).
   - Detects and isolates **anti-aliasing boundary bleed** on occluded CAD parts (`is_anti_aliasing_bleed`) so 1-pixel edge artifacts are cleanly classified `not-visible` instead of polluting `uncertain`.
2. **Automatic Domain-Invariant Registration (`src/cad_inspection/registration.py`):**
   - Tries masked **SIFT + Lowe ratio test + RANSAC** first.
   - When SIFT cannot bridge the CAD-to-Real color/material gap, automatically runs **multiscale Sobel gradient template matching (`TM_CCORR_NORMED`)** followed by **gradient-based `ECC` homography refinement** (`cv2.findTransformECC`)—validated strictly by silhouette-to-edge distance (`boundary_support >= 0.60`, `clipped_edge_distance_px <= 4.0`).
   - Retains explicit `prealigned` mode (with ECC polish) and `align_reference` (`ORB + partial-affine RANSAC`) for optional real reference comparison.
3. **Multi-Cue Presence & Missing-Part Evidence (`src/cad_inspection/evidence.py`):**
   - Combines boundary edge support (`shape_support`), elliptical dark-hole detection (`hole_evidence`), standalone smooth-interior check (`core_edge_density`, `interior_std`), and reference-guided structural collapse (`texture_retention`, `range_retention`, `reference_grad_corr`) to catch both empty bolt holes (`TestCase2`) and painted/scribbled-out fasteners (`TestImage3`).
4. **Rich Visualizations & Reporting (`src/cad_inspection/reporting.py`, `app.py`):**
   - Exports `parts.csv`, formatted multi-sheet `report.xlsx` (`Inspectable_Summary`, `All_Components`, `Diagnostics`), `report.json`, `report.html`, `side_by_side_comparison.png`, `component_crops_grid.png`, per-status overlays, and downloadable ZIP bundles.
   - Interactive **Streamlit app** (`app.py`) with upload mode, local manifest mode, tabbed overlay/crop viewers, status filters, CSV/Excel/ZIP downloads.

---

## Quick Start

Use Python 3.12+ (tested on Python 3.13.2 on Windows):

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py --server.address 127.0.0.1
```

Reproducible synthetic smoke test and automated suite:

```powershell
.venv\Scripts\python scripts/make_demo.py --output data/demo
.venv\Scripts\python main.py --manifest data/demo/manifest.json --output results/demo
.venv\Scripts\python -m pytest -v
```

---

## Running on the Assignment Dataset

Place the original lossless files under `data/assignment/` (Case 1 `FG_00.png`, `Mask_00_00.bmp`, `BG_00*.png`, `0000.json`, and `TestCase2/` subfolder):

```powershell
.venv\Scripts\python scripts/make_manifest.py data/assignment --output data/manifest.json
.venv\Scripts\python main.py --manifest data/manifest.json --output results/assignment
```

> **Note:** Automatic registration (`registration: "auto"`) now aligns all 5 supplied real photographs without requiring `--prealigned`. Keep original lossless `.bmp` masks—never convert stencil masks to lossy `.jpg`.

---

## Verified Before vs. After Results (5 Lossless Real Images, 160 Rows)

| Evaluation Metric | Baseline (`auto`) | Baseline (`prealigned`) | Upgraded (`auto`) |
| :--- | :---: | :---: | :---: |
| **Views Registered Automatically** | `0 / 5` | Manual `--prealigned` | **`5 / 5`** (`0.97–0.98` silhouette support) |
| **Present / Absent / Uncertain / Not-visible** | `0 / 0 / 138 / 22` | `57 / 4 / 77 / 22` | **`58 / 5 / 1 / 96`** |
| **Observable Binary Subset (`63` reviewed rows)** | `0 / 63` decided | `61 / 63` decided (`96.8%`) | **`63 / 63` decided (`100%`)** |
| **Absence Recall (incl. abstentions)** | `0.000` (`0 / 5`) | `0.800` (`4 / 5`, missed `TestImage3`) | **`1.000` (`5 / 5`)** |
| **Absence Precision / F1** | `—` | `1.000 / 0.889` | **`1.000 / 1.000`** |

*(The single remaining `uncertain` row across all 160 entries is `large_washer_1` in `TestImage2`, where half of the physical washer rim was painted over while its central hex bolt remained `present`.)*

See [docs/VALIDATION.md](docs/VALIDATION.md) for the full breakdown and honest scope limits.

---

## Architecture & Documentation

![Proposed position and dimension inspection architecture](docs/architecture.svg)

- [Method and decision rules](docs/METHODOLOGY.md)
- [Problem Statement 2 architecture](docs/ARCHITECTURE.md)
- [Validation and before/after comparison](docs/VALIDATION.md)
- [Interview guide: walkthrough, 30 Q&As, 2-min & 5-min talks](docs/INTERVIEW.md)
- [Google Colab notebook](notebooks/inspection.ipynb)
- [Submission checklist](docs/SUBMISSION.md)

---

## Project Layout

```text
app.py                         Streamlit interactive UI (overlays, crops, CSV/Excel/ZIP)
main.py                        Batch inspection CLI entrypoint
pyproject.toml                 Package metadata and dependencies
requirements.txt               Direct Python dependencies
src/cad_inspection/
  data.py                      Input validation, mask decoding, anti-aliasing bleed detection
  registration.py              SIFT/RANSAC, multiscale Sobel edge matching, ECC refinement
  evidence.py                  Boundary support, dark-hole check, contrast/gradient collapse cues
  pipeline.py                  End-to-end orchestration and reproducibility diagnostics
  reporting.py                 CSV, multi-sheet Excel (.xlsx), HTML, overlays & crop grids
  evaluation.py                Abstention-aware Precision / Recall / F1 evaluation
  cli.py                       Manifest runner
scripts/                       Manifest & synthetic demo generators
notebooks/inspection.ipynb     Executable Google Colab workflow
docs/                          Methodology, PS2 architecture, validation, interview prep
tests/                         32 automated unit, integration, reporting & Streamlit tests
```
