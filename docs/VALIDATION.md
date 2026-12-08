# Executed validation and limitations

Final validation: 8 December 2026, Python 3.13.2 on Windows. The prior source baseline is commit `25ef8df7661183d645f09d22756ef12029b2f1b9`. Both versions use the original lossless masks and photographs. No official missing-part ground truth was supplied.

## Validated changes

- Automatic registration now proposes multiscale gradient-template matches and refines suitable candidates with affine ECC. SIFT/RANSAC remains available. Independent geometry, silhouette, image-coverage and correlation gates reject unreliable fits. No automatic identity fallback is used.
- A reference-relative appearance-anomaly flag identifies substantial changes, including the edited top-left head in TestImage3. Texture loss with a surviving outline remains uncertain because paint/editing, occlusion and physical absence cannot be distinguished reliably from this view.
- Better alignment recovered the intact top-left washer in TestImage3 as present. Presence/absence thresholds were not relaxed to increase coverage.
- Excel reports contain Summary, All Parts, Review Required, Registration and Input Files sheets. Part names are literal text, including names starting with `=`. Excel downloads are available in Streamlit.
- Tiny or highly fragmented labels remain in all report tables; overlays omit unreliable locations. Zero original mask pixels still mean not-visible. Uninspectable fragments are not relabeled as proven hidden or missing.

## All five original images executed

Every final run used **automatic** registration at width 1200. All five passed independent gates using multiscale edges plus affine ECC. Foreground gradient correlations ranged from approximately 0.546 to 0.683, and silhouette support from approximately 0.963 to 0.986. These are alignment evidence, not probabilities of correct inspection.

- Case 1 reference: **14 present, 0 absent, 15 uncertain, 3 not-visible**. Counts unchanged.
- Case 1 first modified image: **12 present, 2 absent, 15 uncertain, 3 not-visible**. Both erased top-right footprints retained as absent.
- Case 1 second modified image: **13 present, 0 absent, 16 uncertain, 3 not-visible**. Head retained as present; changed washer remains uncertain.
- Case 1 third modified image: **13 present, 0 absent, 16 uncertain, 3 not-visible**. Intact washer improved from uncertain to present. Edited head remains uncertain with an appearance-anomaly explanation.
- Case 2: **6 present, 2 absent, 14 uncertain, 10 not-visible**. Both upper holes retained as absent; both lower heads remain present.

Totals changed from 57 present / 4 absent / 77 uncertain / 22 not-visible to **58 / 4 / 76 / 22**. These 160 rows include repeated components across related images; they are not 160 independent photographs or physical parts. The machine-readable [comparison](validation_summary.json) records the only changed presence decision. Per-image CSV/JSON/Excel, overlays, crops and before/after CSV are in the submission output folder.

The baseline SIFT-only automatic path rejected both original CAD/real pairs, with 0 and 2 matches. Its reported part results used an explicit checked-translation assumption. The final system aligns the supplied views automatically; this does not establish arbitrary-pose or general 3D registration capability.

## Software verification

**40 automated tests passed locally in 22.26 seconds after reconciliation.** Coverage includes mask/JSON validation, categorical interpolation, JPEG-mask rejection, alpha compositing, ZIP safety, zero/tiny/fragmented regions, registration rejection, known scale/translation recovery within four pixels, mirrored/collapsed/excessive-perspective rejection, unrelated-noise rejection, clipped-frame abstention, ECC convergence failure, hole evidence, ambiguous changes, complete reports, CSV/Excel formula safety, Excel readback, abstention-aware metrics and Streamlit initialization/manifest execution.

All five photographs were executed again after the final code changes. The editable package built successfully and dependency consistency passed. An initial restricted-network build could not fetch a build dependency; installation succeeded with network access. No algorithm or test change was required for that environment issue. The public GitHub Actions workflow runs the same suite; the final commit and run status are recorded in the delivery record.

Synthetic tests establish behavior on their fixtures, not detection accuracy on unseen industrial data. The notebook uses the same package; hosted Colab execution is not claimed.

## Review subset and limitations

The same developer-reviewed subset contains 49 binary judgments and one ambiguous edited head excluded from binary metrics. Agreement increased from 47/49 decided judgments to 48/49; one reviewed present washer remains uncertain, with no opposite-label disagreements on this selected subset. This is development agreement, **not independent or held-out accuracy**. These examples informed development, only four missing footprints are reviewed, and most uninspectable entries have no binary labels.

Absence evidence concerns an expected visible footprint. It is not proof of physical absence behind an occluder or elsewhere in the scene. There is no global displaced-part search, real-image semantic segmentation, per-part occlusion estimation, physical scale, 3D CAD geometry, calibrated camera or measurement ground truth. Position/dimension inspection remains the documented Problem Statement 2 architecture. Repeated contours, glare, blur and changed viewpoints remain risks. More confident binary output without evidence was deliberately not adopted.

Company photographs, masks and real-image reports are excluded from public GitHub. Review outputs are shared separately through authorized Drive links. Original full-resolution input copies are retained locally and excluded from the final review-output ZIP to minimize redistribution.

## Reconciliation with the concurrent repository update

Commit `045064a` was reviewed and retained in Git history. Its side-by-side figures, crop grids, tabbed viewing and expanded 2D/3D measurement explanation were preserved. Crop figures preserve aspect ratio and do not guess real locations after rejected registration. The final implementation uses the independently validated registration gates and conservative evidence rules described above. Contrast loss alone does not prove physical absence, and fragmented mask values alone do not prove occlusion. Those stronger classifications were not adopted. All five images and the full software suite were rerun after reconciliation.
