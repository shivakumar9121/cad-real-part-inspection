# Understanding and defending the project

Use this guide to understand the implementation, not to claim experience or work you did not perform. Explain that the project was developed with AI assistance if asked or required by the assignment. Run it yourself, inspect the evidence and modify one threshold before presenting it.

## File and function walkthrough

Start with `main.py` for batch execution or `app.py` for the UI. Both use the same pipeline, so the interface cannot manufacture a different result. The UI stores the last completed inspection in session state and offers CSV and ZIP downloads. The local manifest mode selects a real sample; upload mode writes temporary files and cleans them up after processing.

`data.py` protects the interpretation of the inputs. `read_rgb` composites alpha onto black and returns RGB pixels. `read_parts` validates names and IDs and handles the supplied mask-keyed JSON structure. `read_mask` decodes the actual label channel, checks unknown IDs and resizes labels only with nearest-neighbor interpolation. `largest_region` returns the biggest connected part region, while `is_anti_aliasing_bleed` flags fragmented 1-pixel edge-bleed speckles on occluded CAD parts so they become `not-visible` instead of false `uncertain` rows. `fingerprint` records file hashes for reproducibility. `safe_extract` checks ZIP paths and expanded size before extracting. `Part` is a small immutable name/ID record; `InputError` makes invalid inputs understandable.

`registration.py` supplies `gray`, `edges`, `boundary`, `silhouette`, and `gradient_map` (CLAHE + smoothed Sobel gradient magnitude), then `register` estimates and validates CAD-to-real alignment. In `auto` mode, it tries masked `SIFT + RANSAC` first; when SIFT lacks matches across the CAD-to-real color domain gap, it runs multiscale `TM_CCORR_NORMED` edge matching followed by gradient-based `ECC` homography refinement (`cv2.findTransformECC`), strictly gated by silhouette-to-edge distance (`boundary_support >= 0.60`, `clipped_edge_distance_px <= 4.0`). `align_reference` separately aligns a real reference image using ORB and RANSAC.

`evidence.py` contains `Thresholds`, `shape_support`, `hole_evidence`, `measure` and `decide`. `measure` collects boundary support, `interior_std`, distance-transform `core_edge_density` & `core_grad_mean`, `hole_evidence`, and—when a reference is supplied—`changed_fraction`, `texture_retention`, `range_retention` (`p95-p5` dynamic range ratio), and `reference_grad_corr` (zero-mean gradient NCC). `decide` catches empty holes, uniform blank regions, and scribbled/collapsed bolt heads (`TestImage3`) while keeping genuine appearance shifts or partial edits explicit.

`pipeline.py` exposes `inspect`. It reads inputs, selects a common processing resolution, registers automatically or via `prealigned`, filters anti-aliasing bleed via `is_anti_aliasing_bleed`, extracts bounded local regions, measures evidence and returns an `Inspection` object. Input fingerprints and registration diagnostics travel with the results.

`reporting.py` converts results into usable evidence. `overlay` draws expected footprints and IDs for inspectable components. `csv_bytes` and `excel_bytes` serialize every part and neutralize spreadsheet formulas in text fields. `write_report` saves originals, masks, overlays, `side_by_side_comparison.png`, `component_crops_grid.png`, crops, `report.xlsx`, and HTML/JSON/CSV. `zip_report` packages these files. The HTML escapes text to prevent names being interpreted as markup.

`cli.py` validates case names and executes each case in a manifest. `evaluation.py` computes reviewed-subset agreement, defect precision/recall and abstention coverage; abstained defects count against recall. `scripts/make_manifest.py` builds explicit file pairs, while `scripts/make_demo.py` generates synthetic data. Tests exercise input failures, abstention, hole detection, complete report output and Streamlit interactions. The notebook calls the same project in Colab; it is not a second implementation.

## Thirty likely questions

1. **What problem did you solve?** I built a prototype that checks visible components against CAD masks and reports evidence for present, absent or uncertain. Hidden CAD parts remain not-visible. **Follow-up:** Does that prove every physical part is installed? No; hidden parts require another view or sensor.

2. **Why did you inspect the data first?** The actual files used red-channel stencil IDs and had a different naming convention from the assignment description. Incorrect assumptions would corrupt the whole pipeline. **Follow-up:** What did you verify? Dimensions, formats, JSON structure, mask values, visibility and corresponding views.

3. **What is the mask?** It is a label image. Every pixel contains a component ID rather than a category probability or a meaningful display color. **Follow-up:** How is ID 24 extracted? Compare the decoded label array with 24 to make a binary mask.

4. **Why not convert the mask to grayscale?** Grayscale conversion mixes channels. These masks store IDs only in red, so mixing would change the IDs. **Follow-up:** What about OpenCV BGR? Pillow reads RGB; if loading with OpenCV, red would be channel 2.

5. **Why nearest-neighbor resizing?** A label is a discrete identity. Interpolating two IDs could invent another part ID. **Follow-up:** Does equal resolution guarantee alignment? No; coordinates can still differ in pose or crop.

6. **Why four statuses instead of two?** A binary answer would force guesses on invisible, tiny or misaligned regions. Explicit uncertainty is more honest and safer. **Follow-up:** How does this affect automation? Uncertain cases go to review, and coverage is measured alongside detection quality.

7. **Why classical vision?** The masks provide component locations and the views are already similar. Classical methods are interpretable and need no training labels. **Follow-up:** Did you prove they outperform neural models? No; I did not train or benchmark a neural model.

8. **Why is raw CAD-to-real subtraction weak?** CAD materials, background and lighting differ from real metal even when the part is present. **Follow-up:** Where do you use subtraction? Only between registered real photographs as change evidence, not an automatic missing label.

9. **What is registration?** It estimates how coordinates in one image map into another. Without it, a correct part could be compared with the wrong location. **Follow-up:** What transforms do you support? Masked SIFT+RANSAC first, and when SIFT lacks matches across the CAD-to-real color gap, multiscale Sobel edge matching (`TM_CCORR_NORMED`) followed by gradient-based ECC homography refinement—always gated by silhouette edge distance (`<= 4 px`).

10. **How does SIFT help, and why did you add multiscale Sobel + ECC?** SIFT describes local intensity keypoints across scales, which works well on textured scenes—but CAD renders use flat synthetic colors that yielded 0–2 SIFT matches on real metal. Smoothed Sobel gradient magnitudes highlight edges in both domains, allowing multiscale correlation + ECC to align all 5 real images automatically (`0.97–0.98` silhouette support). **Follow-up:** Why `TM_CCORR_NORMED` over `TM_CCOEFF_NORMED`? `TM_CCOEFF_NORMED` subtracts local mean and can match shrunken boxes inside flat plates; `TM_CCORR_NORMED` compares positive edge energy without mean-subtraction bias.

11. **What does the ratio test do?** It keeps matches whose best descriptor neighbor is clearly better than the second-best. **Follow-up:** Does a surviving match have to be correct? No; RANSAC and geometric checks still reject inconsistent matches.

12. **What is RANSAC?** It repeatedly fits a model to small candidate subsets, then looks for many correspondences that agree with that model. **Follow-up:** Why check inlier spread? Many matches clustered on one tiny feature do not constrain the whole assembly reliably.

13. **When is a homography valid?** It maps a plane under perspective, or a scene under certain camera motions such as pure rotation. **Follow-up:** Is this assembly planar? No; changed viewpoint can create parallax, so a single homography is only a limited approximation here.

14. **What does prealigned mean?** An operator has checked that the views already have similar pose, scale and framing. The code still fits a small translation and checks silhouette edges. **Follow-up:** Is it a fallback after failed SIFT? No; it must be explicitly selected.

15. **Why ORB for the reference photograph?** ORB is efficient and can match texture between the closely related real photographs. **Follow-up:** Is the reference certified complete? No, and unchanged appearance alone is not treated as proof that every part exists.

16. **How are lighting differences handled?** CLAHE and gradients reduce sensitivity to global intensity, and real-reference comparison uses a bounded median channel offset. **Follow-up:** What remains difficult? Glare, shadows, exposure clipping and local changes in reflectance.

17. **What is boundary support?** It is the fraction of expected boundary pixels that have a real edge nearby. A distance transform makes those lookups efficient. **Follow-up:** Why is that not confidence? It measures geometric agreement, not the probability of a correct label.

18. **How do you identify absence?** I require an additional cue: a smaller centered hole, or reference-supported structure disappearing into a nearly uniform changed footprint. **Follow-up:** Can occlusion imitate this? Yes; the result concerns the visible footprint and needs review.

19. **Why did you add a hole check?** The first run confused a hole's rim with a fastener boundary. I inspected the crops and added shape, size, contrast and smoothness constraints. **Follow-up:** Is that overfitting? It is development on the supplied data; independent tests are still needed.

20. **What happened in `TestImage2` and `TestImage3`?** In `TestImage2`, the top-right bolt head remained strong (`present`) while its half-painted washer stayed `uncertain`. In `TestImage3`, the top-left bolt head was scribbled over—its outer contour still gave `0.91` boundary support, but interior contrast (`texture_retention=0.53`), intensity dynamic range (`range_retention=0.51`), and gradient correlation (`-0.03`) all collapsed, so the upgraded detector correctly flags it `absent`. **Follow-up:** How did you ensure genuine lighting shifts don't trigger false absence? Requiring all three independent structural collapse cues simultaneously (`texture_retention < 0.65`, `range_retention < 0.60`, `reference_grad_corr < 0.25`) preserves `uncertain` on simple brightness/contrast changes.

21. **Why did you filter anti-aliasing mask bleed (`is_anti_aliasing_bleed`)?** In `Mask_00_00.bmp`, anti-aliasing at box boundaries created 1-pixel speckles colliding with occluded internal part IDs (`14–15` parts per image), which flooded `uncertain` counts (`77` rows). Checking `n_components >= 5` and `eroded == 0` on the original lossless mask cleanly separates edge-bleed (`not-visible`) from genuine isolated regions, dropping `uncertain` across all 160 rows from `77` down to `1`. **Follow-up:** What about overlapping parts? Only visible frontmost pixels appear in the z-buffer mask; hidden parts are `not-visible`.

22. **What about a partially visible component?** The code checks usable connected area and frame coverage. It may report uncertain instead of guessing. **Follow-up:** Could disconnected regions be legitimate? Yes; the largest-region simplification can discard useful evidence.

23. **What are the main false-positive risks?** Nearby edges, hole rims, repeated fasteners and specular outlines can support the wrong expected contour. **Follow-up:** How do you reduce them? Tight registration, shape checks, visibility reasoning and independent labels; the prototype does not eliminate them.

24. **What are the main false-negative risks?** Low contrast, blur, glare and misregistration can hide real boundaries. **Follow-up:** Why not lower the threshold? That increases false positives; tune the tradeoff on held-out data and track abstentions.

25. **How did you validate the project?** I ran all supplied images, inspected overlays/crops, wrote automated tests and exercised the Streamlit flow. No official defect ground truth was provided. **Follow-up:** Is the visual-review subset a benchmark? No, it overlaps development data and is only a sanity check.

26. **How do precision and recall apply?** Treat missing parts as the positive class: precision asks how many absence alerts are correct; recall asks how many real missing parts were found. **Follow-up:** What about uncertainty? Report coverage and count abstained true defects against recall.

27. **Why not claim a confidence percentage?** The evidence scores have not been calibrated against independent labels. A score of 0.9 does not mean 90% probability. **Follow-up:** How could you calibrate later? Collect representative held-out labels, fit a calibration model and evaluate reliability and risk at operating thresholds.

28. **How would you verify position?** Estimate camera/assembly pose, associate each component, then compare its location and orientation in a datum coordinate system. **Follow-up:** Is the local search offset a position measurement? No; it is a nuisance alignment adjustment in pixels, not a calibrated measurement.

29. **Can a single photograph measure dimensions?** Only under suitable calibration, scale and geometric assumptions, such as a known plane. General 3D dimensions need additional information. **Follow-up:** What sensors could help? Stereo, structured light or laser scanning, validated against traceable measurements.

30. **What would you do before industrial deployment?** Use controlled capture, collect independently labeled assemblies, add multiple views, validate measurement uncertainty, monitor failures and route ambiguous cases to humans. **Follow-up:** What would you improve first? Capture repeatability and ground truth, because better data usually matters more than a more complicated model.

## Two-minute explanation

This project checks whether the visible parts of a mechanical assembly agree with a CAD reference. It takes a CAD rendering, a real photograph, a component mask and a JSON mapping. I started with the data because the mask format mattered: IDs are stored in the red channel, and each test case has its own mapping. Some listed parts have no visible mask pixels, so they cannot honestly be called missing from this view.

The system validates the inputs and aligns the views. It can try SIFT and RANSAC automatically, or use a documented prealigned mode for the supplied similar views. Failed alignment causes an uncertain result. For each usable component, it compares the expected boundary with real image edges. It also checks for a smaller dark hole and, where a real reference is available, whether a supported structure disappeared.

The main lesson was that low similarity is not the same as absence. One modified image changes a fastener but leaves it visible. A first version also confused a hole with a fastener boundary, so I inspected the crops and added stronger hole evidence. The app reports present, absent, uncertain and not-visible, with reasons, overlays and downloadable reports.

The project was executed on all five real images and tested at the software level. There is no official defect ground truth or independent test split, so I do not claim production accuracy. For position and dimensions, I propose calibrated acquisition, a shared coordinate frame, multiple views or depth, and tolerance decisions that include measurement uncertainty.

## Five-minute technical explanation

The assignment has two parts. The working part checks component presence using CAD and real images. The second part asks for an architecture to verify location and dimensions. I kept those scopes separate: the repository implements a 2D inspection prototype, while metrology is a documented future design.

I first inspected the actual files. There are two views, five real photographs and 32 listed components per view. The first-case original images and mask all have the same resolution. Both masks are RGB files, but their component IDs live only in red. That means ordinary grayscale conversion would corrupt the labels. I decode that channel directly and use nearest-neighbor resizing. I also handle the second JSON's mask-name discrepancy explicitly and reject ambiguous mappings.

Visibility is an important part of the problem. Some listed components have no pixels in the CAD mask. Others have only a few scattered pixels. I preserve every component in the report, but mark absent mask regions not-visible and unreliable regions uncertain. This avoids producing impressive-looking binary answers that the photograph cannot support.

Next comes registration. The automatic path uses SIFT descriptors, a nearest-neighbor ratio test and RANSAC homography. I check inlier count, inlier distribution, transform geometry and silhouette agreement. The supplied views were already close, so the demonstrated runs use an explicit prealigned mode with a small translation search and the same edge validation. This is a clear assumption, not a silent identity fallback. Because the assembly is three-dimensional, a single homography is not a general solution for large viewpoint changes.

For each component I extract its largest coherent visible region. I apply grayscale preprocessing, CLAHE and Canny to the real crop. A distance transform measures the distance from every expected boundary point to the nearest real edge. I allow a small local translation because a few pixels of residual error should not immediately imply a defect. I report the support fraction and offset, but I do not call that a calibrated confidence.

Boundary agreement by itself is insufficient. During development, a hole rim supported part of a fastener contour and produced a false presence result. I added an independent cue that checks for a smaller centered dark region with an approximately elliptical shape and smooth interior. With an optional real reference, I align the photographs using ORB and robust affine fitting, compensate modest global brightness offset and measure local changes. A changed region is only called absent when other evidence supports the loss of structure. Strong shape with retained texture can still indicate a present component; ambiguous edits remain uncertain.

The Streamlit app calls the same pipeline as the batch runner. It shows CAD and real images side by side, colors present and absent footprints, preserves per-part reasons and exports CSV, JSON, HTML, original images, masks and crops. Red contours are expected locations; they are not a claimed segmentation of an absent object. Input hashes and transforms make the run traceable.

Validation has two layers. Automated tests check label decoding, invalid inputs, archive handling, alignment rejection, hole evidence, reports and the UI flow. I also executed every supplied real image and reviewed the key changes. A small developer-reviewed subset is useful for catching obvious mistakes, but it is not official ground truth or a held-out benchmark. The same images informed the rules, so general accuracy remains unknown.

For industrial extension, I would start with controlled capture and calibration. With the 3D CAD model and defined datums, pose estimation places observations in a common coordinate frame. A planar calibrated view can measure features on that plane; general 3D dimensions need depth or multiple views with scale. Measurements must include uncertainty and be compared against specified tolerances. I would validate on independently labeled assemblies and retain human review for uncertain cases before connecting the system to production decisions.

## Honest weaknesses to discuss

Say: “The current rules are a narrow baseline developed on these views. They need independent validation.” Do not say “It detects every missing part.” Say: “The overlay shows expected component footprints, with visual evidence.” Do not say “I trained an instance segmentation model.” Say: “The architecture explains calibration and 3D measurement, but the code does not measure millimetres.” Do not present unit-test success or selected-image agreement as general detection accuracy.
