"""CAD-to-real registration: SIFT/RANSAC, multiscale Sobel edge matching, and ECC refinement."""
import cv2
import numpy as np
from .data import largest_region


def gray(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def edges(image):
    g = cv2.GaussianBlur(gray(image), (3, 3), 0)
    g = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8)).apply(g)
    return cv2.Canny(g, 45, 110)


def boundary(region):
    return (region - cv2.erode(region, np.ones((3, 3), np.uint8))) > 0


def silhouette(labels):
    region, _ = largest_region(labels > 0)
    cs, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros(region.shape, np.uint8)
    if cs:
        cv2.drawContours(out, [max(cs, key=cv2.contourArea)], -1, 1, 1)
    return out > 0


def gradient_map(image, blur_sigma=2.0):
    """Normalized smoothed Sobel gradient magnitude [0, 1] float32 after CLAHE."""
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    norm = clahe.apply(gray(image)).astype(np.float32) / 255.0
    gx = cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    if blur_sigma > 0:
        k = int(max(3, round(blur_sigma * 4) | 1))
        mag = cv2.GaussianBlur(mag, (k, k), blur_sigma)
    p99 = float(np.percentile(mag, 99.5))
    if p99 > 1e-6:
        mag = np.clip(mag / p99, 0.0, 1.0)
    return mag.astype(np.float32)


def _valid_homography(H, bbox, shape):
    """Check geometric sanity: finite, convex, bounded scale and perspective."""
    if H is None or H.shape != (3, 3) or not np.isfinite(H).all():
        return False
    if abs(H[2, 0]) > 2e-3 or abs(H[2, 1]) > 2e-3:
        return False
    x1, y1, x2, y2 = bbox
    corners = np.float32([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]])
    warped = cv2.perspectiveTransform(corners, H)[0]
    if not cv2.isContourConvex(warped) or cv2.contourArea(warped) <= 0:
        return False
    top_w = np.linalg.norm(warped[1] - warped[0])
    bot_w = np.linalg.norm(warped[2] - warped[3])
    left_h = np.linalg.norm(warped[3] - warped[0])
    right_h = np.linalg.norm(warped[2] - warped[1])
    sx = 0.5 * (top_w + bot_w) / max(1.0, x2 - x1)
    sy = 0.5 * (left_h + right_h) / max(1.0, y2 - y1)
    if not (0.55 <= sx <= 1.85 and 0.55 <= sy <= 1.85):
        return False
    if max(sx / sy, sy / sx) > 1.45:
        return False
    h, w = shape
    cx, cy = warped.mean(axis=0)
    return (-0.15 * w <= cx <= 1.15 * w) and (-0.15 * h <= cy <= 1.15 * h)


def _edge_corr(grad_cad, grad_real, fg_mask, H):
    h, w = grad_real.shape
    w_cad = cv2.warpPerspective(grad_cad, H, (w, h), flags=cv2.INTER_LINEAR)
    w_mask = cv2.warpPerspective(fg_mask, H, (w, h), flags=cv2.INTER_NEAREST) > 0
    if int(w_mask.sum()) < 100:
        return 0.0
    a, b = w_cad[w_mask], grad_real[w_mask]
    a_c, b_c = a - a.mean(), b - b.mean()
    denom = float(np.linalg.norm(a_c) * np.linalg.norm(b_c))
    return float(np.dot(a_c, b_c) / denom) if denom > 1e-6 else 0.0


def _silhouette_score(points, dist, shape, H):
    h, w = shape
    p = cv2.perspectiveTransform(points, H)[0]
    px, py = np.rint(p[:, 0]).astype(int), np.rint(p[:, 1]).astype(int)
    valid = (px >= 0) & (py >= 0) & (px < w) & (py < h)
    distances = np.full(len(px), 30.0, float)
    distances[valid] = dist[py[valid], px[valid]]
    support = float(np.mean(distances <= 4)) if len(px) else 0.0
    cost = float(np.minimum(distances, 12).mean()) if len(px) else 12.0
    return cost, support


def _multiscale_edge_search(grad_cad, grad_real, bbox):
    """Coarse scale + translation alignment using TM_CCORR_NORMED on Sobel gradients."""
    h, w = grad_real.shape
    scale = min(1.0, 640.0 / float(max(h, w)))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    g_cad_w = cv2.resize(grad_cad, (nw, nh), interpolation=cv2.INTER_AREA)
    g_real_w = cv2.resize(grad_real, (nw, nh), interpolation=cv2.INTER_AREA)
    x1, y1, x2, y2 = [int(round(v * scale)) for v in bbox]
    x2, y2 = max(x1 + 8, x2), max(y1 + 8, y2)
    tmpl = g_cad_w[y1:y2, x1:x2]
    best_score, best_H = -1.0, np.eye(3, dtype=np.float64)
    for s in np.linspace(0.85, 1.20, 15):
        tw, th = max(16, int(round((x2 - x1) * s))), max(16, int(round((y2 - y1) * s)))
        if tw >= nw or th >= nh:
            continue
        resized = cv2.resize(tmpl, (tw, th), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(g_real_w, resized, cv2.TM_CCORR_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        score = float(max_val) - 0.08 * abs(float(s) - 1.0)
        if score > best_score:
            tx = (max_loc[0] - x1 * s) / scale
            ty = (max_loc[1] - y1 * s) / scale
            best_score = score
            best_H = np.array([[s, 0.0, tx], [0.0, s, ty], [0.0, 0.0, 1.0]], dtype=np.float64)
    return best_H


def _refine_ecc(grad_cad, grad_real, fg_mask, H_init, bbox, max_work_dim=900):
    """Fine-tune homography via ECC on smoothed gradient magnitudes."""
    h, w = grad_real.shape
    scale = min(1.0, max_work_dim / float(max(h, w)))
    if scale < 1.0:
        nw, nh = int(round(w * scale)), int(round(h * scale))
        gc = cv2.resize(grad_cad, (nw, nh), interpolation=cv2.INTER_AREA)
        gr = cv2.resize(grad_real, (nw, nh), interpolation=cv2.INTER_AREA)
        mk = cv2.resize(fg_mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
        S = np.diag([scale, scale, 1.0])
        S_inv = np.diag([1.0 / scale, 1.0 / scale, 1.0])
        H_w = S @ H_init @ S_inv
    else:
        gc, gr, mk = grad_cad, grad_real, fg_mask
        H_w = H_init.copy()

    base_corr = _edge_corr(grad_cad, grad_real, fg_mask, H_init)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 120, 1e-5)
    try:
        warp_init = (H_w / H_w[2, 2]).astype(np.float32)
        _, warp_out = cv2.findTransformECC(
            templateImage=gc,
            inputImage=gr,
            warpMatrix=warp_init,
            motionType=cv2.MOTION_HOMOGRAPHY,
            criteria=criteria,
            inputMask=mk,
            gaussFiltSize=5,
        )
        H_cand = warp_out.astype(np.float64)
        if scale < 1.0:
            H_cand = S_inv @ H_cand @ S
        H_cand /= H_cand[2, 2]
        if _valid_homography(H_cand, bbox, (h, w)):
            if _edge_corr(grad_cad, grad_real, fg_mask, H_cand) > base_corr:
                return H_cand, True
    except cv2.error:
        pass
    return H_init, False


def register(cad, real, labels, mode='auto'):
    h, w = cad.shape[:2]
    real_edges = edges(real)
    dist = cv2.distanceTransform((real_edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    diag = {'mode': mode, 'accepted': False, 'matches': 0, 'inliers': 0, 'method': mode}
    if not np.any(labels > 0):
        diag['reason'] = 'No visible component pixels in the mask; no transform can be validated.'
        return None, diag

    # Reject completely blank / featureless target images before attempting alignment
    if not real_edges.any():
        diag['reason'] = 'Real image contains no structural edges; alignment abstained.'
        return None, diag

    fg_raw = (labels > 0).astype(np.uint8) * 255
    ys, xs = np.where(fg_raw > 0)
    cad_bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    dil_px = max(9, int(round(0.012 * max(h, w))) | 1)
    fg_dil = cv2.dilate(fg_raw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_px, dil_px)))

    border = silhouette(labels)
    by, bx = np.where(border)
    points = np.float32(np.c_[bx, by])[None]

    grad_cad = gradient_map(cad, blur_sigma=2.0)
    grad_real = gradient_map(real, blur_sigma=2.0)

    named_candidates = []
    if mode == 'prealigned':
        # Documented operator assertion: search small translation + optional ECC polish
        best_trans = None
        for dy in range(-12, 13, 2):
            for dx in range(-12, 13, 2):
                H_t = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], dtype=float)
                cost_t, supp_t = _silhouette_score(points, dist, (h, w), H_t)
                if best_trans is None or cost_t < best_trans[0]:
                    best_trans = (cost_t, supp_t, H_t)
        if best_trans is not None:
            named_candidates.append(('prealigned', best_trans[2], 0, 0, 0.0))
            H_ecc, ecc_ok = _refine_ecc(grad_cad, grad_real, fg_dil, best_trans[2], cad_bbox)
            if ecc_ok:
                named_candidates.append(('prealigned+ECC', H_ecc, 0, 0, 0.0))
    elif mode == 'auto':
        cv2.setRNGSeed(17)
        sift = cv2.SIFT_create(nfeatures=5000)
        a, da = sift.detectAndCompute(gray(cad), fg_raw)
        b, db = sift.detectAndCompute(gray(real), None)
        if da is not None and db is not None and len(db) >= 2:
            pairs = cv2.BFMatcher().knnMatch(da, db, k=2)
            good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < 0.72 * pair[1].distance]
            diag['matches'] = len(good)
            if len(good) >= 12:
                src = np.float32([a[m.queryIdx].pt for m in good])
                dst = np.float32([b[m.trainIdx].pt for m in good])
                H_sift, ok = cv2.findHomography(src, dst, cv2.RANSAC, 3)
                if H_sift is not None and ok is not None and np.isfinite(H_sift).all():
                    ii = ok.ravel().astype(bool)
                    spread = cv2.contourArea(cv2.convexHull(src[ii])) / (h * w)
                    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
                    warped = cv2.perspectiveTransform(corners[None], H_sift)[0]
                    area_ratio = abs(cv2.contourArea(warped)) / (h * w)
                    if ii.sum() >= 12 and ii.mean() >= 0.4 and spread >= 0.04 and 0.3 < area_ratio < 3 and cv2.isContourConvex(warped):
                        named_candidates.append(('SIFT-RANSAC', H_sift, int(ii.sum()), len(good), float(spread)))

        # Use Multiscale Sobel EdgeTemplate + ECC when SIFT cannot establish a valid silhouette transform
        sift_passed = any(
            _silhouette_score(points, dist, (h, w), item[1])[1] >= 0.60
            and _silhouette_score(points, dist, (h, w), item[1])[0] <= 4.0
            for item in named_candidates
        )
        if not sift_passed:
            H_id = np.eye(3, dtype=np.float64)
            H_tmpl = _multiscale_edge_search(grad_cad, grad_real, cad_bbox)
            coarse_pool = [('Identity', H_id)]
            if _valid_homography(H_tmpl, cad_bbox, (h, w)):
                coarse_pool.append(('EdgeTemplate', H_tmpl))
            coarse_pool.sort(key=lambda item: _edge_corr(grad_cad, grad_real, fg_dil, item[1]), reverse=True)
            coarse_name, H_coarse = coarse_pool[0]
            H_ecc, ecc_ok = _refine_ecc(grad_cad, grad_real, fg_dil, H_coarse, cad_bbox)
            if ecc_ok:
                named_candidates.append((f'{coarse_name}+ECC', H_ecc, diag['inliers'], diag['matches'], 0.0))
            elif coarse_name == 'EdgeTemplate':
                named_candidates.append(('EdgeTemplate', H_coarse, diag['inliers'], diag['matches'], 0.0))
    else:
        raise ValueError('registration must be auto or prealigned')

    best = None
    for m_name, H, inl, mat, spr in named_candidates:
        cost, support = _silhouette_score(points, dist, (h, w), H)
        if best is None or (support >= 0.60 and cost < best[0]) or (best[1] < 0.60 and cost < best[0]):
            best = (cost, support, H, m_name, inl, mat, spr)

    if best is None:
        diag['reason'] = 'Insufficient distributed feature correspondences; no safe transform.'
        return None, diag

    cost, support, H, m_name, inl, mat, spr = best
    edge_before = _edge_corr(grad_cad, grad_real, fg_dil, np.eye(3, dtype=np.float64))
    edge_after = _edge_corr(grad_cad, grad_real, fg_dil, H)
    diag.update(
        method=m_name,
        inliers=inl if inl else diag['inliers'],
        matches=mat if mat else diag['matches'],
        boundary_support=support,
        clipped_edge_distance_px=cost,
        edge_corr_before=edge_before,
        edge_corr_after=edge_after,
        matrix=H.tolist(),
    )
    if spr > 0:
        diag['inlier_spread'] = spr
    diag['accepted'] = support >= 0.60 and cost <= 4.0
    diag['reason'] = (
        f'Silhouette alignment passed ({m_name}).'
        if diag['accepted']
        else f'Silhouette alignment failed ({m_name}); abstain.'
    )
    return (H if diag['accepted'] else None), diag


def align_reference(reference, real, labels):
    """Reference-to-target affine RANSAC on real texture; no gold-standard assumption."""
    cv2.setRNGSeed(17)
    orb = cv2.ORB_create(nfeatures=4000)
    a, da = orb.detectAndCompute(gray(reference), (labels > 0).astype(np.uint8) * 255)
    b, db = orb.detectAndCompute(gray(real), None)
    if da is None or db is None or len(db) < 2:
        return None, {'accepted': False, 'reason': 'No reference features.'}
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.7 * p[1].distance]
    if len(good) < 16:
        return None, {'accepted': False, 'reason': 'Too few reference matches.'}
    src = np.float32([a[m.queryIdx].pt for m in good])
    dst = np.float32([b[m.trainIdx].pt for m in good])
    M, ok = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2)
    if M is None or ok is None:
        return None, {'accepted': False, 'reason': 'Reference transform failed.'}
    ok = ok.ravel().astype(bool)
    h, w = real.shape[:2]
    spread = cv2.contourArea(cv2.convexHull(src[ok])) / (h * w)
    scale = float(np.linalg.norm(M[:, 0]))
    accepted = int(ok.sum()) >= 16 and ok.mean() >= 0.5 and spread > 0.04 and 0.8 < scale < 1.2
    diag = {
        'accepted': bool(accepted),
        'matches': len(good),
        'inliers': int(ok.sum()),
        'inlier_spread': spread,
        'matrix': M.tolist(),
    }
    return (cv2.warpAffine(reference, M, (w, h)) if accepted else None), diag
