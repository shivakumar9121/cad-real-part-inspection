# Executed validation and limits

Validation was performed on 7 December 2026 using Python 3.13.2 on Windows. Direct package versions are pinned in `requirements.txt`; the complete development environment is recorded in `requirements-lock.txt`.

## Actual dataset execution

The original downloaded PNG/BMP/JSON files and the extracted TestCase2 ZIP were inspected directly. All five real photographs were processed at a maximum width of 1200 pixels. The supplied same-view framing was visually checked, and the demonstrated runs use explicit `prealigned` mode with silhouette validation. Original dimensions and SHA-256 fingerprints are in the private reports.

Automatic SIFT registration was also executed on the two original CAD/real view pairs. It found 0 and 2 ratio-test matches respectively, so both were correctly rejected before inspection. The reported dataset results therefore depend on the explicitly checked prealigned views; they are not evidence of general automatic CAD-to-real registration.

- Case 1 reference: 14 present, 0 absent, 15 uncertain, 3 not-visible.
- Case 1 first modified image: 12 present, 2 absent, 15 uncertain, 3 not-visible.
- Case 1 second modified image: 13 present, 0 absent, 16 uncertain, 3 not-visible.
- Case 1 third modified image: 12 present, 0 absent, 17 uncertain, 3 not-visible.
- Case 2 real image: 6 present, 2 absent, 14 uncertain, 10 not-visible.

There are 160 component-image rows, not 160 independent physical parts or photographs: 57 present, 4 absent, 77 uncertain and 22 not-visible. A component repeated across four related photographs is counted four times.

The first modified image's erased top-right washer and head are absent according to the image evidence. In the second modified image, the head remains present while its changed washer is uncertain. The third modified image's edited top-left head is uncertain; its remaining washer also falls slightly below the shape threshold. Case 2's two upper holes are classified absent and the two lower heads present. These observations concern image footprints, not proof about occluded physical objects.

## Visual review and ground truth

The assignment JSON files identify parts; they are **not defect ground truth**. There are no supplied official missing-part annotations. During development, a selected clearly observable subset was visually reviewed by the developer with AI assistance. It contains 49 binary judgments and one ambiguous edited head. The latter is excluded from binary metrics. This subset includes the prominent front parts and main structures; it does not label all tiny/internal components.

The final algorithm agrees on 43 reviewed present decisions and 4 reviewed absent decisions, and abstains on 2 reviewed present washers. That is 47 decided cases out of 49 reviewed binary cases, with no disagreements among those 47. On this selected development subset, absence precision, recall and F1 are all 1.0, and decision coverage is 47/49. **These numbers are not held-out accuracy, are not independent validation, and must not be presented as 100% detection performance.** There are only four reviewed missing component footprints, rules were revised using the same images, and many predictions remain unreviewed. The detailed annotations and agreement JSON stay in the private report bundle.

## Development failures and fixes

The initial boundary-only logic incorrectly supported one upper hole as a present fastener. The hole rim supplied nearby edges. A separate smaller dark elliptical-region check corrected that case. Broken weak-contrast Canny rims also required a local intensity-region candidate, with contrast, smoothness and geometric gates.

The initial changed-region rule supported an edited head because its outer boundary survived. Texture-retention evidence now routes that ambiguous region to uncertain. This is a correction informed by the development examples, not a claim of general robustness.

The first automated test run had two test failures: Streamlit's default three-second cold-start timeout was too short, and a test incorrectly assumed the simple synthetic scene could not yield SIFT correspondences. The timeout was increased to 30 seconds and the rejection test now uses a genuinely featureless target; accepted transforms must expose measured inliers. The subsequent complete test suite passed.

## What the tests establish

Automated tests cover red-channel decoding, label-preserving resize, aspect-ratio mismatch, unknown IDs, invalid/duplicate JSON, alpha compositing, ZIP traversal/size rejection, invisible/tiny parts, blank-target abstention, automatic-registration behavior, hole evidence, ambiguous changes, report generation, CSV escaping, abstention-aware evaluation and Streamlit initialization/manifest execution.

Synthetic fixtures exercise software behavior; they do not estimate accuracy on unseen manufacturing images. The synthetic demo and actual assignment runs are kept separate. The exact latest test count and publication check are recorded in the delivery record.

The final local suite passed all 28 tests. The README's dependency-installation, synthetic-demo generation, batch execution and test commands were executed. The live Streamlit server was opened in Chrome and completed TestCase2 with 6 present, 2 absent, 14 uncertain and 10 not-visible, matching the batch output. The first restricted-process server could not be reached by Chrome; rerunning locally with the appropriate process access resolved the connectivity issue without changing the app.

## Remaining validation gaps

There is no independent test split, certified complete reference, calibrated camera, 3D geometry, measurement ground truth or production capture variation. The current implementation does not estimate per-part occlusion, perform a global search for moved parts or solve arbitrary 3D pose. Automatic SIFT registration is available but not a guaranteed route across the CAD/real appearance gap. Local shape support can be fooled by clutter and repeated parts. Threshold sensitivity and generalization need systematic held-out experiments. Hosted Colab execution is not claimed; its notebook invokes the same locally tested code.

Original data, component mappings and real-image overlays are deliberately excluded from GitHub. They are supplied separately in the submission report package. The public repository contains code, synthetic-data generation, tests, documentation and the proposed architecture.
