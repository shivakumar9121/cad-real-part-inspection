# Future position and dimension verification

This is a proposed architecture for Problem Statement 2. Only the 2D presence-inspection baseline is implemented. The supplied dataset has rendered images, not calibrated cameras, physical scales, 3D CAD geometry or tolerance specifications.

![System architecture](architecture.svg)

```mermaid
flowchart TD
    A[Controlled image or depth acquisition] --> B[Undistortion, lighting and quality checks]
    C[3D CAD, BOM, datums and tolerances] --> D[Render views, visible masks and reference features]
    B --> E[Pose estimation and coordinate registration]
    D --> E
    E --> F[Part segmentation, association and visibility]
    F --> G[Presence and assembly checks]
    F --> H[Position and orientation error]
    F --> I[Calibrated 2D or 3D measurements]
    G --> J[Uncertainty and tolerance decisions]
    H --> J
    I --> J
    J --> K[Overlay, traceable report and human review]
```

## Modules and technologies

**Acquisition.** Use a repeatable fixture, stable focus, controlled diffuse illumination and calibrated camera intrinsics. Capture multiple views for hidden surfaces; use stereo, structured light or laser profilometry when the measurement requires depth. Record camera, exposure, calibration version, part/assembly identifier and timestamps. Reject blur, saturation, incomplete framing and inadequate depth coverage before inspection.

**CAD preparation.** Obtain the actual 3D model and bill of materials with stable instance IDs. Define assembly datums, dimensions, allowable tolerances and critical features. Render multiple candidate poses with depth buffers and instance masks to predict visibility. OpenCASCADE can handle CAD geometry; a renderer can supply masks and depth. Unit conversion and coordinate conventions must be explicit.

**Preprocessing and registration.** Correct lens distortion using OpenCV calibration. Use fiducials, fixture datums, or our Problem Statement 1 multiscale Sobel gradient + ECC alignment (`registration.py`) for coarse-to-fine initialization. Use planar homographies only for planar inspection surfaces. With known 3D-to-2D correspondences, estimate camera pose with PnP and validate reprojection error. For measured point clouds, use coarse alignment followed by robust ICP in Open3D. Estimate registration uncertainty and reject out-of-distribution poses; never force a transform merely because an optimizer converged.

**Segmentation and association.** Project visible CAD parts into calibrated images. Associate detected regions to expected instances using geometry, descriptors, dimensions, relative arrangement and one-to-one constraints. Where a learned detector is justified, train it on representative real images and validate independently. A depth buffer and multi-view consistency distinguish occlusion from missingness. Keep unmatched detections as possible extra/misplaced parts rather than silently discarding them.

**Position and orientation.** Measure part centers, axes, hole centers or mating surfaces in the assembly datum frame. Report signed X/Y/Z deviation and angular deviation, not only a pixel distance. Compare observed and expected transforms; matching the nearest CAD region is not enough when identical fasteners repeat. Reject association ambiguity.

**Dimensions in 2D vs. True 3D Dimensional Verification.** A single uncalibrated 2D photograph **cannot** reliably measure physical dimensions in millimeters because of scale–depth ambiguity ($x = f \cdot X / Z$), perspective foreshortening on tilted walls, and lens distortion. A calibrated 2D image can measure features on a *known plane* only after lens undistortion, homography rectification, and metric scale recovery from a co-planar fiducial (`px/mm`). Subpixel edge fitting, line/circle fits, and uncertainty propagation improve repeatability. General 3D dimensions (protrusion height, non-coplanar brackets, stepped surfaces) require calibrated stereo, structured-light RGB-D, or multi-view 3D reconstruction aligned to the 3D CAD nominal mesh via ICP, validated against traceable reference instruments (calipers/CMM).

**Defect classification.** Distinguish missing, misplaced, wrong size, wrong orientation, extra part and uncertain. Compare measurements against specified tolerances with an uncertainty guard band. For example, if deviation is `d`, tolerance is `T`, and expanded uncertainty is `U`, an illustrative policy is pass when `abs(d)+U <= T`, fail when `abs(d)-U > T`, and review otherwise. The factory must approve the actual acceptance policy.

**Reports and operations.** Save original captures, calibration and model versions, transform matrices, measurement units, uncertainty, defect evidence and review outcomes. Python/OpenCV/Open3D can implement the processing services; Streamlit is suitable for a prototype reviewer. A production service can expose an API and store inspection records in a database/object store, with access controls and retention. Human decisions should be separate from algorithm predictions.

## Validation plan

Collect complete and defective assemblies under varied lighting and viewpoints. Independently label missing/occluded/misplaced parts; measure dimensions with trusted instruments. Split by physical assembly/capture session, not random crops from the same photograph. Measure defect precision/recall, abstention coverage, localization error, dimensional bias and repeatability. Track performance by part type, visibility and defect severity. Recalibrate when optics, fixture, lighting or sensor configuration changes.
