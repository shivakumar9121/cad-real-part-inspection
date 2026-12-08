"""Conservative image-level decisions; no learned or calibrated confidence."""
from dataclasses import dataclass, asdict
import cv2
import numpy as np
from .registration import edges, gray, boundary


@dataclass(frozen=True)
class Thresholds:
    min_area: int = 60
    min_largest_fraction: float = 0.45
    present_support: float = 0.68
    absent_support: float = 0.40
    change_fraction: float = 0.45
    smooth_std: float = 8.0
    edge_tolerance_px: float = 3.0

    def __post_init__(self):
        if self.min_area < 1 or self.smooth_std <= 0 or self.edge_tolerance_px <= 0:
            raise ValueError('Area, smoothness, and edge tolerance must be positive.')
        if not 0 <= self.absent_support < self.present_support <= 1:
            raise ValueError('Require 0 <= absent_support < present_support <= 1.')
        if not 0 < self.min_largest_fraction <= 1 or not 0 < self.change_fraction <= 1:
            raise ValueError('Fractions must lie in (0,1].')

    def to_dict(self):
        return asdict(self)


def shape_support(region, distance, tolerance=3, search=6):
    yy, xx = np.where(boundary(region))
    h, w = region.shape
    best = (0.0, 0, 0)
    for dy in range(-search, search + 1, 2):
        for dx in range(-search, search + 1, 2):
            x, y = xx + dx, yy + dy
            good = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            support = float(np.sum(distance[y[good], x[good]] <= tolerance) / max(1, len(xx)))
            if support > best[0] or (support == best[0] and dx * dx + dy * dy < best[1] ** 2 + best[2] ** 2):
                best = (support, dx, dy)
    return best


def hole_evidence(region, image, edge):
    """Find a smaller, centered, dark, approximately elliptical closed rim.

    Only used with weak expected-component boundary evidence. This is a
    view-specific missing-fastener cue, not universal semantic recognition.
    """
    area = int(region.sum())
    yy, xx = np.where(region)
    if area == 0 or area > 20000:
        return {'hole_score': 0.0}
    cx, cy = float(xx.mean()), float(yy.mean())
    radius = np.sqrt(area / np.pi)
    x0, x1 = max(0, int(xx.min()) - 8), min(region.shape[1], int(xx.max()) + 9)
    y0, y1 = max(0, int(yy.min()) - 8), min(region.shape[0], int(yy.max()) + 9)
    contours, _ = cv2.findContours(edge[y0:y1, x0:x1], cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    contours = list(contours)
    g = gray(image)
    best = {'hole_score': 0.0}
    gy, gx = np.indices(g.shape)
    radial = np.hypot(gx - cx, gy - cy) / max(radius, 1)
    center = radial < 0.30
    annulus = (radial > 0.90) & (radial < 1.25)
    if center.any() and annulus.any():
        inside = float(np.median(g[center]))
        outside = float(np.median(g[annulus]))
        if outside - inside >= 8:
            dark = (g[y0:y1, x0:x1] < (inside + outside) / 2).astype(np.uint8) * 255
            extra, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            contours += list(extra)
    for c in contours:
        if len(c) < 12:
            continue
        c = c.copy()
        c[:, :, 0] += x0
        c[:, :, 1] += y0
        a = cv2.contourArea(c)
        ratio = a / area
        if not 0.22 < ratio < 0.78:
            continue
        (ex, ey), (ax, ay), _ = cv2.fitEllipse(c)
        if min(ax, ay) < 5 or max(ax, ay) / min(ax, ay) > 1.7:
            continue
        offset = np.hypot(ex - cx, ey - cy) / max(radius, 1)
        if offset > 0.35:
            continue
        ellipse_area = np.pi * ax * ay / 4
        fit = abs(a / ellipse_area - 1)
        if fit > 0.18:
            continue
        filled = np.zeros(region.shape, np.uint8)
        cv2.drawContours(filled, [c], -1, 1, -1)
        inner = cv2.erode(filled, np.ones((5, 5), np.uint8)) > 0
        ring = (cv2.dilate(filled, np.ones((7, 7), np.uint8)) - filled) > 0
        if inner.sum() < 10 or ring.sum() < 10:
            continue
        contrast = float(np.median(g[ring]) - np.median(g[inner]))
        if contrast < 5 or float(g[inner].std()) > 8:
            continue
        score = float(min(1, contrast / 15) * (1 - fit) * (1 - offset))
        if score > best['hole_score']:
            best = {
                'hole_score': score,
                'hole_area_ratio': ratio,
                'hole_contrast': contrast,
                'hole_center_offset': offset,
                'hole_ellipse_error': fit,
            }
    return best


def decide(e, t):
    # Physical absence cannot be proved from an occluded or poorly registered image.
    if e['original_pixels'] == 0 or e.get('bleed_only', False):
        return 'not-visible', (
            'Only anti-aliased boundary bleed pixels present; component is occluded in CAD view.'
            if e.get('bleed_only', False)
            else 'No CAD mask pixels; this view cannot inspect the component.'
        )
    if not e['alignment_accepted']:
        return 'uncertain', 'Registration rejected; expected location is unreliable.'
    if e['area'] < t.min_area or e['largest_fraction'] < t.min_largest_fraction:
        return 'uncertain', 'Too little coherent visible mask area.'
    if e.get('frame_coverage', 1) < 0.95:
        return 'uncertain', 'Expected region is clipped by the image frame.'

    support = e['boundary_support']
    changed = e.get('changed_fraction')

    if e.get('hole_score', 0) >= 0.45 and (support < 0.80 or e.get('core_edge_density', 1.0) < 0.08):
        return 'absent', 'Smaller centered dark, smooth hole detected instead of the expected head footprint.'
    if e.get('hole_score', 0) >= 0.25:
        return 'uncertain', 'Possible hole conflicts with component-boundary evidence.'

    if changed is not None and changed >= t.change_fraction:
        if support < t.absent_support and e.get('reference_support', 0) >= t.present_support and e['interior_std'] < t.smooth_std:
            return 'absent', 'Reference-supported boundary disappeared; changed footprint is nearly uniform.'
        if (
            e.get('reference_support', 0) >= t.present_support
            and e.get('texture_retention', 1.0) < 0.65
            and e.get('range_retention') is not None
            and e['range_retention'] < 0.60
            and e.get('reference_grad_corr', 1.0) < 0.25
        ):
            return 'absent', 'Changed footprint lost reference interior contrast, dynamic range, and gradient structure.'
        if support >= 0.85 and e.get('texture_retention', 0) >= 0.75:
            return 'present', 'Strong shape support despite changed appearance; inspect placement separately.'
        return 'uncertain', 'Appearance changed, but change alone does not establish absence.'

    if support < t.absent_support and e['interior_std'] < t.smooth_std and e.get('core_edge_density', 1.0) < 0.015:
        return 'absent', 'Expected boundary vanished and footprint interior is smooth with negligible internal edges.'

    if support >= t.present_support:
        return 'present', 'Expected visible boundary is supported by real-image edges.'
    return 'uncertain', 'Insufficient independent evidence for presence or absence.'


def measure(region, real, reference, thresholds):
    edge = edges(real)
    distance = cv2.distanceTransform((edge == 0).astype(np.uint8), cv2.DIST_L2, 3)
    score, dx, dy = shape_support(region, distance, thresholds.edge_tolerance_px)
    inner = cv2.erode(region, np.ones((5, 5), np.uint8)) > 0
    if inner.sum() < 10:
        inner = region > 0

    g = gray(real).astype(np.float32)
    g_eq = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray(real))
    e_clahe = cv2.Canny(g_eq, max(20, int(0.5 * np.median(g_eq))), min(220, int(1.5 * np.median(g_eq))))
    gmag_real = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, 3), cv2.Sobel(g, cv2.CV_32F, 0, 1, 3))

    dt = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 3)
    core = (dt >= min(8.0, 0.35 * float(dt.max()))) & (region > 0)
    if core.sum() < 15:
        core = inner

    result = {
        'boundary_support': score,
        'local_dx': dx,
        'local_dy': dy,
        'interior_std': float(g[inner].std()) if inner.any() else 0.0,
        'core_edge_density': float((e_clahe[core] > 0).mean()) if core.any() else 0.0,
        'core_grad_mean': float(gmag_real[core].mean()) if core.any() else 0.0,
    }
    result.update(hole_evidence(region, real, edge))

    if reference is not None:
        re = edges(reference)
        rd = cv2.distanceTransform((re == 0).astype(np.uint8), cv2.DIST_L2, 3)
        result['reference_support'] = shape_support(region, rd, thresholds.edge_tolerance_px)[0]
        g_ref = gray(reference).astype(np.float32)
        reference_std = float(g_ref[inner].std()) if inner.any() else 0.0
        result['reference_interior_std'] = reference_std
        result['texture_retention'] = result['interior_std'] / max(1.0, reference_std)

        if inner.any():
            p5_r, p95_r = np.percentile(g[inner], [5, 95])
            p5_f, p95_f = np.percentile(g_ref[inner], [5, 95])
            result['range_retention'] = float((p95_r - p5_r) / max(1.0, p95_f - p5_f))

            gmag_ref = cv2.magnitude(
                cv2.Sobel(g_ref, cv2.CV_32F, 1, 0, 3),
                cv2.Sobel(g_ref, cv2.CV_32F, 0, 1, 3),
            )
            a = gmag_real[inner] - gmag_real[inner].mean()
            b = gmag_ref[inner] - gmag_ref[inner].mean()
            denom = float(np.linalg.norm(a) * np.linalg.norm(b))
            result['reference_grad_corr'] = float(np.dot(a, b) / denom) if denom > 1e-6 else 0.0
        else:
            result['range_retention'] = 1.0
            result['reference_grad_corr'] = 0.0

        diff = np.max(np.abs(real.astype(np.int16) - reference.astype(np.int16)), axis=2)
        result['changed_fraction'] = float(np.mean(diff[region > 0] > 25))
        result['mean_abs_change'] = float(np.mean(diff[region > 0]))

    return result
