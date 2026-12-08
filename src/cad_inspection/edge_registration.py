"""Bounded edge-template search and affine ECC proposals, with explicit gates.

These functions propose transforms. The caller must still validate silhouette
support, image coverage and correlation; optimization success is not acceptance.
"""
import cv2
import numpy as np


def gradient(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.2).astype(np.float32) / 255
    x = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    y = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    energy = cv2.GaussianBlur(cv2.magnitude(x, y), (5, 5), 1.2)
    scale = float(np.percentile(energy, 99.5))
    return np.clip(energy / max(scale, 1e-6), 0, 1)


def plausible(H, shape):
    """Reject flips, folds, collapse, large perspective and excessive scaling."""
    h, w = shape
    if H is None or H.shape != (3, 3) or not np.isfinite(H).all() or abs(H[2, 2]) < 1e-8:
        return False
    H = H / H[2, 2]
    points = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    denominators = points @ H[2, :2] + 1
    if np.min(denominators) < .5 or np.max(denominators) > 1.5:
        return False
    warped = cv2.perspectiveTransform(points[None], H)[0]
    if not cv2.isContourConvex(warped) or cv2.contourArea(warped, oriented=True) <= 0:
        return False
    area = cv2.contourArea(warped) / (w*h)
    sx = np.linalg.norm(warped[1]-warped[0]) / w
    sy = np.linalg.norm(warped[3]-warped[0]) / h
    return bool(.45 < area < 2.3 and .65 < sx < 1.5 and .65 < sy < 1.5
                and .7 < sx/max(sy, 1e-6) < 1.4)


def correlation(cad_gradient, real_gradient, foreground, H):
    h, w = real_gradient.shape
    template = cv2.warpPerspective(cad_gradient, H, (w, h))
    region = cv2.warpPerspective(foreground, H, (w, h), flags=cv2.INTER_NEAREST) > 0
    if region.sum() < 100:
        return 0.
    a, b = template[region].astype(float), real_gradient[region].astype(float)
    a -= a.mean()
    b -= b.mean()
    return float(np.dot(a, b) / max(np.linalg.norm(a)*np.linalg.norm(b), 1e-9))


def template_proposals(cad_gradient, real_gradient, foreground):
    """Search translation at 25 scales; rotation/3D pose are outside this fallback."""
    h, w = real_gradient.shape
    factor = min(1., 600/max(h, w))
    size = (round(w*factor), round(h*factor))
    a = cv2.resize(cad_gradient, size, interpolation=cv2.INTER_AREA)
    b = cv2.resize(real_gradient, size, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(foreground, size, interpolation=cv2.INTER_NEAREST)
    y, x = np.where(mask)
    if len(x) < 100 or float(b.std()) < 1e-5:
        return []
    x0, y0 = max(0, int(x.min())-4), max(0, int(y.min())-4)
    x1, y1 = min(size[0], int(x.max())+5), min(size[1], int(y.max())+5)
    patch = a[y0:y1, x0:x1]
    proposals = []
    for scale in np.linspace(.7, 1.3, 25):
        tw, th = round(patch.shape[1]*scale), round(patch.shape[0]*scale)
        if min(tw, th) < 16 or tw > size[0] or th > size[1]:
            continue
        template = cv2.resize(patch, (tw, th), interpolation=cv2.INTER_AREA)
        scores = cv2.matchTemplate(b, template, cv2.TM_CCORR_NORMED)
        _, score, _, (px, py) = cv2.minMaxLoc(scores)
        H = np.array([[scale, 0, (px-scale*x0)/factor],
                      [0, scale, (py-scale*y0)/factor], [0, 0, 1]], float)
        if np.isfinite(score):
            proposals.append((float(score), H))
    # Distinct scales provide independent initializations; final selection uses
    # held-aside geometric checks, not the template score alone.
    proposals.sort(key=lambda item: item[0], reverse=True)
    return proposals[:3]


def refine_affine(cad_gradient, real_gradient, foreground, H):
    """ECC maps template(CAD) coordinates to input(real); use a real-space mask."""
    h, w = real_gradient.shape
    factor = min(1., 800/max(h, w))
    size = (round(w*factor), round(h*factor))
    S = np.diag([factor, factor, 1.])
    invS = np.linalg.inv(S)
    initial = S @ H @ invS
    # Affine refinement only; do not discard a SIFT perspective row.
    if not np.allclose(initial[2], [0, 0, 1], atol=1e-6):
        return None
    a = cv2.resize(cad_gradient, size, interpolation=cv2.INTER_AREA)
    b = cv2.resize(real_gradient, size, interpolation=cv2.INTER_AREA)
    real_mask = cv2.warpPerspective(foreground, H, (w, h), flags=cv2.INTER_NEAREST)
    real_mask = cv2.dilate(real_mask, np.ones((21, 21), np.uint8))
    real_mask = cv2.resize(real_mask, size, interpolation=cv2.INTER_NEAREST)
    try:
        _, affine = cv2.findTransformECC(a, b, initial[:2].astype(np.float32).copy(),
            cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-5),
            inputMask=real_mask, gaussFiltSize=5)
    except cv2.error:
        return None
    refined = invS @ np.vstack([affine, [0, 0, 1]]) @ S
    return refined if plausible(refined, (h, w)) else None
