# Method and engineering decisions

## Problem in plain language

The CAD image tells us what the assembly should look like. The mask tells us which visible pixels belong to each named part. A real photograph tells us what is currently visible. The task is to transfer expected component regions into that photograph and assess evidence. A missing visible silhouette is different from a part that is hidden or too small to inspect.

## Input interpretation

Pillow supplies RGB arrays. A mask pixel `(24, 0, 0)` means ID 24, not a dark red appearance to match against metal. `read_mask` explicitly accepts red-channel stencils, integer grayscale labels and equal-channel grayscale; it rejects arbitrary colored palettes with no mapping. RGB-to-grayscale conversion would mix and collapse IDs. Background is zero. Masks are categorical, so only nearest-neighbor resizing is valid. Equal aspect ratio alone does not prove matching coordinates; registration handles that separately.

The JSON may use a simple name-to-integer map or a mask-keyed list of `Name`/`StencilValue` objects. A sole nonmatching mask key is accepted with a visible warning, which handles TestCase2's filename discrepancy. Ambiguous multi-mask mappings are rejected. Duplicate IDs/names, malformed entries and unknown mask IDs are errors.

Original-pixel counts establish whether a part is visible at all. At processing resolution, the largest connected region must have at least 60 pixels and represent at least 45% of that label's area. These are inspectability gates, not proof of presence. Small regions remain in the output as uncertain. Disconnected components can be legitimate under occlusion; using the largest region is a conservative simplification, not general occlusion reasoning.

## Registration

Automatic mode extracts up to 5000 SIFT features in the CAD foreground and real image. It applies a 0.72 nearest-neighbor ratio test and RANSAC homography with a 3-pixel reprojection threshold. Acceptance requires at least 12 inliers, 40% inlier ratio, a source inlier hull covering at least 4% of the frame, a convex transformed frame, and a plausible area ratio. A final silhouette edge check rejects geometrically plausible but unsupported mappings.

When distinctive SIFT correspondences are unavailable, automatic mode searches a gradient template at 25 scales between 0.70 and 1.30 and arbitrary image translations. It keeps three initializations and optionally refines each with affine ECC on smoothed gradients. The input mask is projected into real-image coordinates as required by OpenCV. Refinement is retained only if gradient correlation improves by more than 0.005 and clipped silhouette distance degrades by no more than one processing pixel. A successful optimizer alone never validates a transform.

All automatic candidates must preserve orientation and convexity, avoid extreme scale/perspective, retain at least 95% of silhouette samples in frame, achieve at least 60% silhouette support within four pixels, mean clipped distance at most four pixels, and foreground gradient correlation at least 0.18. Selection among passing candidates balances correlation and distance. No identity candidate is inserted automatically. Candidate transforms and measured scores are recorded in JSON and Excel. Synthetic transform-recovery tests check actual coordinate errors; unrelated noise and clipped images must be rejected.

For the supplied approximately matched views, prealigned mode records the operator's same-view assumption and searches translations from -12 to +12 processing pixels in steps of 2. It minimizes silhouette distance to real edges, clipped at 12 pixels so a few unmatched structures do not dominate. At least 60% of boundary points must be within 4 pixels and mean clipped distance must be at most 4 pixels. Identity is not silently substituted if automatic registration fails. This gate can still be fooled by edge-rich backgrounds; it is not a universal pose estimator.

An optional real reference is aligned with ORB and partial-affine RANSAC. It needs distributed inliers and a plausible scale. A robust per-channel median offset, limited to 30 intensity levels, handles modest global brightness shifts. This does not correct local glare, complex lighting, or parallax. The reference is supporting evidence, not an assumption that every listed part is present.

## Part evidence

Images are processed at width at most 1200 pixels by default. Grayscale conversion, light Gaussian smoothing, CLAHE and Canny yield structural edges. A distance transform lets us ask how many expected boundary pixels lie within 3 pixels of any real edge. A local search of up to 6 pixels accounts for residual displacement. The maximum support fraction is reported, with its offset. This is contour support, not semantic identity or a calibrated confidence.

The hole cue checks an approximately elliptical dark region centered in the expected part. Candidate regions come from Canny contours and local intensity segmentation. The candidate must be smaller than the expected component footprint, have an area ratio between 0.22 and 0.78, a plausible ellipse fit, limited eccentricity and center displacement, lower intensity than its rim, and low interior variation. The heuristic score combines contrast, ellipse fit and center displacement. A hollow washer can resemble a hole; this cue is therefore gated by expected-boundary support and remains a dataset-specific limitation.

With a registered reference, the pipeline measures the fraction of mask pixels whose maximum RGB change exceeds 25 levels, reference boundary support, and interior standard-deviation retention. These quantities explain what changed; none is a defect probability. A change fraction of at least 45% also sets appearance_anomaly=true. If the outer boundary remains but texture retention falls below 75%, the explanation identifies appearance loss and the presence decision remains uncertain. Editing, paint, occlusion and physical removal are not reliably separable from that cue.

## Decision order

1. Zero original mask pixels: **not-visible**.
2. Rejected alignment, too little coherent area, or clipping: **uncertain**.
3. Strong smaller-hole evidence with boundary support below 0.80: **absent** at the expected footprint. Weaker conflicting hole evidence: **uncertain**.
4. For a changed reference region (at least 45% changed): absent requires support below 0.40, reference support at least 0.68, and interior standard deviation below 8. Strong boundary support (at least 0.85) plus retained texture (at least 75%) can support present. Otherwise uncertain.
5. Without conflicting change/hole evidence, boundary support at least 0.68 supports **present**; otherwise uncertain.

The thresholds and image hashes are recorded. Some secondary geometry constants live in `evidence.py` and registration gates in `registration.py`; the code version must therefore also be retained. Thresholds are development choices, not statistically calibrated operating points. The default width matters because tolerances are in processing pixels.

## Why these algorithms

Mask segmentation uses the strongest available annotation without training. Edge distances reduce dependence on CAD colors; raw RGB comparison between rendered blue/yellow surfaces and real metal is unsuitable. Real-to-real comparison is useful only after registration and with explicit limitations. Standard template correlation and SSIM are appearance-sensitive and cannot turn low similarity into missing-part evidence. ECC refinement uses gradients and coarse edge-template initialization, with explicit rejection gates because local minima and the CAD/real domain gap remain concerns. SIFT is an attempted general registration route, while ORB is fast and useful for the closely related real photographs. No neural model was trained or evaluated. Five real images and no official defect annotations are insufficient justification for a trained detector.

## Honest scope

The pipeline does not assign identities by name substrings or hardcoded defect IDs. It uses every dataset's own mapping. It does not perform instance segmentation of the real image, global searches for displaced parts, 3D reasoning, or physical measurements. It highlights projected CAD footprints. Shape evidence can be a false positive; absence evidence can result from occlusion or editing. All final decisions need human review before a manufacturing action.

## References and implementation independence

The multiscale search and gating code were implemented specifically for this package. The alternative archive was reviewed for ideas and failure modes; its binary decisions, unconditional identity candidate and lossy mask handling were not adopted. OpenCV documents the [ECC transform direction and input mask](https://docs.opencv.org/4.x/dc/d6b/group__video__track.html). Excel export uses [openpyxl workbook creation and readback](https://openpyxl.readthedocs.io/en/stable/tutorial.html).
