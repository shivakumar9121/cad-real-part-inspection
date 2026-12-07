"""Explicit prealigned-view validation or SIFT + RANSAC registration."""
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


def register(cad, real, labels, mode='auto'):
    h, w = cad.shape[:2]
    real_edges = edges(real)
    dist = cv2.distanceTransform((real_edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    candidates = []
    diag = {'mode': mode, 'accepted': False, 'matches': 0, 'inliers': 0}
    if not np.any(labels > 0):
        diag['reason'] = 'No visible component pixels in the mask; no transform can be validated.'
        return None, diag
    if mode == 'prealigned':
        # A documented operator assertion, never an automatic identity fallback.
        for dy in range(-12, 13, 2):
            for dx in range(-12, 13, 2):
                candidates.append(np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], dtype=float))
    elif mode == 'auto':
        cv2.setRNGSeed(17)
        sift = cv2.SIFT_create(nfeatures=5000)
        a, da = sift.detectAndCompute(gray(cad), (labels > 0).astype(np.uint8) * 255)
        b, db = sift.detectAndCompute(gray(real), None)
        if da is not None and db is not None and len(db) >= 2:
            pairs = cv2.BFMatcher().knnMatch(da, db, k=2)
            good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < .72 * pair[1].distance]
            diag['matches'] = len(good)
            if len(good) >= 12:
                src = np.float32([a[m.queryIdx].pt for m in good])
                dst = np.float32([b[m.trainIdx].pt for m in good])
                H, ok = cv2.findHomography(src, dst, cv2.RANSAC, 3)
                if H is not None and ok is not None and np.isfinite(H).all():
                    ii = ok.ravel().astype(bool)
                    diag['inliers'] = int(ii.sum())
                    hull = cv2.convexHull(src[ii])
                    spread = cv2.contourArea(hull) / (h * w)
                    diag['inlier_spread'] = spread
                    corners = np.float32([[0,0],[w,0],[w,h],[0,h]])
                    warped = cv2.perspectiveTransform(corners[None], H)[0]
                    area_ratio = abs(cv2.contourArea(warped)) / (h*w)
                    if ii.sum() >= 12 and ii.mean() >= .4 and spread >= .04 and .3 < area_ratio < 3 and cv2.isContourConvex(warped):
                        candidates.append(H)
    else:
        raise ValueError('registration must be auto or prealigned')
    border = silhouette(labels)
    yy, xx = np.where(border)
    points = np.float32(np.c_[xx, yy])[None]
    best = None
    for H in candidates:
        p = cv2.perspectiveTransform(points, H)[0]
        px, py = np.rint(p[:,0]).astype(int), np.rint(p[:,1]).astype(int)
        valid = (px>=0)&(py>=0)&(px<w)&(py<h)
        distances = np.full(len(px), 30., float)
        distances[valid] = dist[py[valid], px[valid]]
        support = float(np.mean(distances <= 4)) if len(px) else 0.
        cost = float(np.minimum(distances, 12).mean()) if len(px) else 12.
        if best is None or cost < best[0]:
            best = (cost, support, H)
    if best is None:
        diag['reason'] = 'Insufficient distributed feature correspondences; no safe transform.'
        return None, diag
    cost, support, H = best
    diag.update(boundary_support=support, clipped_edge_distance_px=cost, matrix=H.tolist())
    diag['accepted'] = support >= .60 and cost <= 4
    diag['reason'] = 'Silhouette alignment passed.' if diag['accepted'] else 'Silhouette alignment failed; abstain.'
    return (H if diag['accepted'] else None), diag


def align_reference(reference, real, labels):
    """Reference-to-target affine RANSAC on real texture; no gold-standard assumption."""
    cv2.setRNGSeed(17)
    orb = cv2.ORB_create(nfeatures=4000)
    a, da = orb.detectAndCompute(gray(reference), (labels > 0).astype(np.uint8)*255)
    b, db = orb.detectAndCompute(gray(real), None)
    if da is None or db is None or len(db) < 2:
        return None, {'accepted': False, 'reason': 'No reference features.'}
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [p[0] for p in pairs if len(p)==2 and p[0].distance < .7*p[1].distance]
    if len(good) < 16:
        return None, {'accepted': False, 'reason': 'Too few reference matches.'}
    src = np.float32([a[m.queryIdx].pt for m in good])
    dst = np.float32([b[m.trainIdx].pt for m in good])
    M, ok = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2)
    if M is None or ok is None:
        return None, {'accepted': False, 'reason': 'Reference transform failed.'}
    ok = ok.ravel().astype(bool)
    h,w = real.shape[:2]
    spread = cv2.contourArea(cv2.convexHull(src[ok]))/(h*w)
    scale = float(np.linalg.norm(M[:,0]))
    accepted = int(ok.sum()) >= 16 and ok.mean() >= .5 and spread > .04 and .8 < scale < 1.2
    diag={'accepted': bool(accepted), 'matches':len(good), 'inliers':int(ok.sum()), 'inlier_spread':spread, 'matrix':M.tolist()}
    return (cv2.warpAffine(reference,M,(w,h)) if accepted else None), diag
