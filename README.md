# CAD / Real Part Inspection

A Python and Streamlit prototype that compares a CAD rendering, a component-ID mask, and a real photograph. Every part in the JSON mapping receives a result: **present**, **absent**, **uncertain**, or **not-visible**. Reports include the evidence used for each decision rather than invented confidence percentages.

The intended use is an AI Developer Intern assignment and a reproducible classical computer vision baseline. It is not a certified inspection system. Position and dimension verification are a documented future architecture, not implemented measurements.

## Run locally

Use Python 3.13 (tested on Windows; Python 3.12+ is required). A CPU is sufficient. Allow about 2 GB free RAM for the supplied images and additional disk space for reports. From this directory:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py --server.address 127.0.0.1
```

On Linux/macOS, use `python3 -m venv .venv` and `.venv/bin/python` in place of the Windows interpreter path. The app accepts four individual uploads and an optional real reference photograph. It also reads a local batch manifest.

For a quick reproducible demonstration without private data:

```powershell
.venv\Scripts\python scripts/make_demo.py --output data/demo
.venv\Scripts\python main.py --manifest data/demo/manifest.json --output results/demo
.venv\Scripts\python -m pytest -q
```

The demo is explicitly synthetic and is not an assignment result. Open `results/demo/synthetic_demo/report.html`, or select **Local manifest** in the app and enter `data/demo/manifest.json`.

![Synthetic software demonstration; not assignment data](docs/synthetic-demo.png)

## Use the assignment dataset

Keep the original PNG images, BMP mask and JSON together for each case. Extract TestCase2 into its own subfolder; its mask and JSON have the same filenames but different meanings. Never convert a stencil mask to JPEG. Conversion destroys label values.

The verified local data has two CAD images, five real images, two masks and two JSON mappings. Each JSON lists 32 components. First-case originals are 4032 × 3024; second-case originals are 2902 × 2176. The RGB masks encode IDs in **red**, with zero green and blue. Case 1 has 29 labels with pixels and case 2 has 22; listed but invisible parts are retained as not-visible. Some remaining labels have only a few fragmented pixels. The original files have matching dimensions; the earlier resized upload previews should not be substituted silently.

Place authorized data under `data/assignment/`, with `TestCase2/` beneath it. Then:

```powershell
.venv\Scripts\python scripts/make_manifest.py data/assignment --output data/manifest.json
.venv\Scripts\python main.py --manifest data/manifest.json --output results/assignment
```

`--prealigned` is an explicit assertion that you have visually checked the viewpoint, scale and framing. This was checked for the supplied views. A small translation and silhouette validation are still required. Automatic mode is the default: SIFT/RANSAC and multiscale edge matching propose transforms; affine ECC can refine edge candidates. Geometry, silhouette coverage and gradient correlation must pass before part inspection. A single homography cannot generally align all surfaces of a 3D object under a changed camera pose.

The manifest uses paths relative to its own location. It specifies `cad_path`, `real_path`, `mask_path`, `mapping_path`, optional `reference_path`, and `registration` (`auto` or `prealigned`). The UI's upload mode supports arbitrary filenames. The manifest generator targets the actual supplied naming convention: `FG_00.png`, `BG_00*.png`, `Mask_00_00.bmp`, `0000.json`.

## What is implemented

1. Validate input images, alpha channels, JSON IDs, mask encoding, aspect ratios and unexpected labels.
2. Decode stencil IDs without grayscale conversion; use nearest-neighbor interpolation for labels.
3. Measure visible area and fragmentation. Keep all JSON rows, including uninspectable components.
4. Register views with SIFT/RANSAC or multiscale edge templates with affine ECC refinement and independent validation. Explicit prealigned translation mode is also retained. Optionally align real reference photographs using ORB and robust affine fitting.
5. Compare mask boundaries with real edges using CLAHE, Canny, a distance transform and a bounded local translation search.
6. Look for independent missing-part cues: a smaller centered dark smooth hole, or a changed, nearly uniform footprint where a reference-supported boundary disappeared.
7. Treat conflicting evidence, texture loss, tiny regions and registration failures conservatively.
8. Export per-part CSV/JSON, a five-sheet Excel workbook, an HTML report, original CAD/real files, a labeled component mask, component crops, and combined/present/absent overlays.

Green outlines indicate supported presence. Red outlines mark the **expected footprint** of a missing component. They do not segment an object that is absent. Amber means review is needed. No real-image positions are drawn if registration fails.

## Results and validation

All five supplied real images were processed with validated automatic edge/ECC registration. Compared with the prior checked-translation run, one unnecessary uncertain washer became present; all four supported absence detections were retained. The final totals are 58 present, 4 absent, 76 uncertain and 22 not-visible across 160 component-image rows. All 40 automated tests passed locally. The final run identified the erased top-right washer and fastener in the first modified image and both upper missing fasteners in TestCase2. The altered fastener in the second modified image remained present; its washer stayed uncertain. The edited top-left head in the third modified image is explicitly flagged as an appearance anomaly and remains uncertain; its intact washer is now present after improved alignment. Many hidden, tiny, or fragmented entries remain uninspectable.

See [validation](docs/VALIDATION.md) for the actual executed checks, aggregate results, development failures and limits. No official defect ground truth was supplied. A visual-review subset is a development sanity check, not a held-out benchmark; there is no supported claim of production accuracy. Original dataset images, private results and local paths are excluded from this public project. Run the commands above on authorized local data to reproduce overlays.

## Architecture and documentation

![Proposed position and dimension inspection architecture](docs/architecture.svg)

- [Method and decision rules](docs/METHODOLOGY.md)
- [Position and dimension architecture](docs/ARCHITECTURE.md)
- [Validation and limitations](docs/VALIDATION.md)
- [Interview guide: walkthrough, 30 questions, two talks](docs/INTERVIEW.md)
- [Colab notebook](notebooks/inspection.ipynb)
- [Submission checklist](docs/SUBMISSION.md)

## Project layout

```text
app.py                         Streamlit application
main.py                        Batch command entry point
pyproject.toml                 Package metadata and dependencies
requirements.txt               Tested direct dependencies
requirements-lock.txt          Exact locally installed environment
src/cad_inspection/
  data.py                      Validation and component masks
  registration.py              Alignment and rejection gates
  edge_registration.py         Multiscale edges and bounded affine ECC
  evidence.py                  Evidence extraction and decisions
  pipeline.py                  Complete inspection orchestration
  reporting.py                 CSV/JSON/HTML, images, ZIP downloads
  evaluation.py                Review-subset metrics with abstention
  excel.py                     Styled Excel workbook with literal text
  cli.py                       Explicit manifest batch runner
scripts/                       Manifest and synthetic-demo creation
notebooks/                     Colab workflow
docs/                          Method, architecture, validation, interview
tests/                         Input, algorithm, report and app tests
```

## Limitations and next steps

The system inspects visible image footprints; it cannot prove physical absence behind occlusion or recognize every displaced component elsewhere. Bright rims, specular highlights, paint, shadows and nearby edges can confuse heuristics. A large plate can have a supported boundary while hidden damage remains unnoticed. The supplied reference photograph is not certified defect-free. Thresholds were developed using these same images and depend on the default 1200-pixel processing width. The implementation does not infer true size, torque, material, internal geometry or assembly correctness from appearance.

Next steps are controlled capture, calibration, additional views, independent annotations and held-out tests. Real production requires per-surface pose models, uncertainty estimates, calibrated tolerances, and human review for abstentions. Train a detector only when enough representative labels justify it.

## References

The registration implementation follows the general feature-match/RANSAC geometry described in [OpenCV's homography tutorial](https://docs.opencv.org/4.x/d1/de0/tutorial_py_feature_homography.html). UI tests use [Streamlit AppTest](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest). These sources describe the tools; they do not validate this project's detection performance.
