# Submission checklist

- [x] Actual lossless data inspected, including TestCase2 ZIP and both red-channel BMP masks.
- [x] All five real images executed end-to-end in **automatic registration mode** (`auto`, zero `--prealigned` needed).
- [x] Python modules, batch entry point, and Streamlit app with tabbed overlays/crops and Excel (.xlsx) download implemented.
- [x] Every JSON component represented cleanly (`not-visible` includes occluded & 1-px anti-aliasing bleed; `uncertain` reduced from 77 to 1 across 160 rows).
- [x] CSV/Excel/JSON/HTML, original-image copies, masks, `side_by_side_comparison.png`, `component_crops_grid.png`, and overlays generated.
- [x] Failure cases (`TestCase2` holes, `TestImage` erased bolt+washer, `TestImage3` scribbled top-left fastener) investigated, fixed, and verified; no fabricated metrics.
- [x] 32 automated input, registration, evidence, Excel/reporting, and Streamlit UI tests passing.
- [x] Problem Statement 2 architecture supplied as SVG/PNG and technical explanation (including 2D-vs-3D metrology limits).
- [x] README, methodology, before/after validation record, Colab notebook, and interview guide updated.
- [x] Dataset images, private results, credentials, and local paths excluded from public GitHub repo via `.gitignore`; packaged separately in submission ZIP.

For the exact latest test result, repository commit and remote verification, consult the delivered `DELIVERY.md`. The architecture is proposed work; this project does not implement calibrated physical measurements. No official ground truth or independent performance estimate is available. Review the uncertain parts before making any manufacturing decision.

Before presenting, run the app yourself, demonstrate one normal/modified case, open a CSV row and explain its evidence, then explain why an invisible component cannot be labeled missing. Keep private dataset/report sharing within the assignment's authorized audience.
