# Method and Engineering Decisions

## Problem in Plain Language

The CAD image shows what the assembly should look like. The stencil mask maps every visible CAD pixel to a component ID in the JSON legend. A real photograph shows the physical unit under real room lighting and slight camera pose differences. Our task is to map each visible CAD component footprint onto the real photograph, determine whether the part is **present**, **absent**, **uncertain**, or **not-visible**, and output clear visual and tabular reports.

---

## Input Interpretation & Mask Denoising (`data.py`, `pipeline.py`)

- **Channel Decoding:** The lossless `Mask_00_00.bmp` files store integer `StencilValue` IDs (`1–32`) in the **Red** channel (`G=0, B=0`). Grayscale conversion would mix channels and corrupt IDs, so `read_mask` reads Red/grayscale integers directly and resizes masks strictly via `INTER_NEAREST`.
- **Anti-Aliasing Bleed Filtering (`is_anti_aliasing_bleed`):** During dataset inspection, we discovered that 14 occluded parts in `TestCase2` and 15 occluded parts in `TestCase1` had `18–4,333` raw mask pixels made solely of `1-pixel` anti-aliasing speckles along the `Box` perimeter. On the original lossless mask, these form `>= 5` disconnected fragments with `0` eroded interior pixels (`erode(3x3, cross) == 0`). Filtering them into `not-visible` eliminates false `uncertain` clutter while keeping genuine isolated small components (`n_components < 5`, e.g. single-pixel test fixtures) as `uncertain`.

---

## Registration (`registration.py`)

1. **SIFT + RANSAC (First Pass):** Extracts up to 5,000 SIFT features inside the CAD foreground mask and on the real image, applies a `0.72` Lowe ratio test, and validates RANSAC homography spread (`>= 4%`), convexity, and area ratio.
2. **Multiscale Sobel Edge Matching + Gradient ECC Refinement:** Because synthetic CAD colors (teal/magenta/yellow) differ sharply from real grey painted metal, raw SIFT often finds `0–2` matches across domains. When SIFT cannot pass the silhouette gate, the pipeline:
   - Computes CLAHE-normalized, Gaussian-smoothed **Sobel gradient magnitude** maps (`gradient_map`) for both CAD and Real.
   - Runs a coarse multiscale search (`scale` `0.85–1.20`) using `cv2.TM_CCORR_NORMED` (zero-mean-subtraction avoids small templates matching uniform interiors) and compares against `Identity`.
   - Refines the 3×3 homography using **gradient-based `cv2.findTransformECC`** (`MOTION_HOMOGRAPHY`), gated by `_valid_homography` and strict edge-correlation improvement.
3. **Silhouette Validation Gate (Mandatory):** Every candidate transform (`auto` or `prealigned`) must align at least `60%` of the CAD outer silhouette within `4.0 px` of real-image edges (`clipped_edge_distance_px <= 4.0`). Blank or unmatched images are cleanly rejected.
4. **Real Reference Alignment (`align_reference`):** Optional real-to-real comparison uses ORB + partial-affine RANSAC and median per-channel brightness compensation (`[-30, +30]`).

---

## Part Evidence & Decision Rules (`evidence.py`)

At `1200 px` processing width, each inspectable component is evaluated inside a padded local ROI using:
- **Boundary Support (`shape_support`):** Fraction of CAD part boundary pixels within `3 px` of real CLAHE+Canny edges across a `[-6, +6] px` local search.
- **Interior Surface Cues (`measure`):**
  - `interior_std`: Un-CLAHEd grayscale standard deviation inside eroded interior.
  - `core_edge_density` & `core_grad_mean`: Canny edge density and Sobel gradient magnitude inside the `distanceTransform` core.
  - `hole_evidence`: Checks for a smaller, centered, smooth dark elliptical hole inside a bolt footprint (`hole_score`).
- **Reference Comparison Cues (when reference provided):**
  - `changed_fraction`, `texture_retention` (`std_real / std_ref`), `range_retention` (`(p95-p5)_real / (p95-p5)_ref`), and `reference_grad_corr` (zero-mean NCC of Sobel gradient magnitudes).

### Decision Order (`decide`)
1. `original_pixels == 0` or `bleed_only` $\rightarrow$ **`not-visible`**.
2. Alignment rejected, `area < 60`, `largest_fraction < 0.45`, or `frame_coverage < 0.95` $\rightarrow$ **`uncertain`**.
3. `hole_score >= 0.45` and (`boundary_support < 0.80` or `core_edge_density < 0.08`) $\rightarrow$ **`absent`** (empty fastener hole). Weaker `hole_score >= 0.25` $\rightarrow$ **`uncertain`**.
4. Changed reference region (`changed_fraction >= 0.45`):
   - `boundary_support < 0.40`, `reference_support >= 0.68`, `interior_std < 8.0` $\rightarrow$ **`absent`**.
   - `reference_support >= 0.68`, `texture_retention < 0.65`, `range_retention < 0.60`, and `reference_grad_corr < 0.25` $\rightarrow$ **`absent`** (catches painted/scribbled-out bolt heads like `TestImage3` where outer contour edges survived).
   - `boundary_support >= 0.85` and `texture_retention >= 0.75` $\rightarrow$ **`present`**.
   - Otherwise **`uncertain`**.
5. Standalone smooth-surface absence: `boundary_support < 0.40`, `interior_std < 8.0`, and `core_edge_density < 0.015` $\rightarrow$ **`absent`**.
6. `boundary_support >= 0.68` $\rightarrow$ **`present`**; else **`uncertain`**.
