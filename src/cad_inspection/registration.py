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
    from .edge_registration import gradient, plausible, correlation, template_proposals, refine_affine
    if mode not in ('auto', 'prealigned'):
        raise ValueError('registration must be auto or prealigned')
    h, w = cad.shape[:2]
    diag = {'mode': mode, 'accepted': False, 'matches': 0, 'inliers': 0}
    if not np.any(labels > 0):
        diag['reason'] = 'No visible component pixels in the mask; no transform can be validated.'
        return None, diag
    real_edges = edges(real)
    dist = cv2.distanceTransform((real_edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    yy, xx = np.where(silhouette(labels))
    points = np.float32(np.c_[xx, yy])[None]
    foreground, _ = largest_region(labels > 0)
    foreground = cv2.dilate(foreground, np.ones((15, 15), np.uint8))
    cg, rg = gradient(cad), gradient(real)

    def assess(H, method):
        if not plausible(H, (h, w)):
            return None
        p = cv2.perspectiveTransform(points, H)[0]
        px, py = np.rint(p[:, 0]).astype(int), np.rint(p[:, 1]).astype(int)
        valid = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        distances = np.full(len(px), 30., float)
        distances[valid] = dist[py[valid], px[valid]]
        return {'method': method, 'matrix': H.tolist(),
                'boundary_support': float(np.mean(distances <= 4)),
                'clipped_edge_distance_px': float(np.minimum(distances, 12).mean()),
                'silhouette_in_frame': float(valid.mean()),
                'gradient_correlation': correlation(cg, rg, foreground, H)}

    candidates = []
    if mode == 'prealigned':
        # Explicit same-view assertion, preserving the documented translation fit.
        for dy in range(-12, 13, 2):
            for dx in range(-12, 13, 2):
                H = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], float)
                # Avoid expensive full-image correlation for all 169 translations.
                p = points[0] + [dx, dy]
                px, py = p[:, 0].astype(int), p[:, 1].astype(int)
                valid = (px >= 0) & (px < w) & (py >= 0) & (py < h)
                ds = np.full(len(px), 30., float)
                ds[valid] = dist[py[valid], px[valid]]
                candidates.append((float(np.minimum(ds, 12).mean()), H))
        H = min(candidates, key=lambda item: item[0])[1]
        measured = [assess(H, 'checked-translation')]
    else:
        cv2.setRNGSeed(17)
        sift = cv2.SIFT_create(nfeatures=5000)
        a, da = sift.detectAndCompute(gray(cad), (labels > 0).astype(np.uint8)*255)
        b, db = sift.detectAndCompute(gray(real), None)
        if da is not None and db is not None and len(db) >= 2:
            pairs = cv2.BFMatcher().knnMatch(da, db, k=2)
            good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < .72*pair[1].distance]
            diag['matches'] = len(good)
            if len(good) >= 12:
                src = np.float32([a[m.queryIdx].pt for m in good])
                dst = np.float32([b[m.trainIdx].pt for m in good])
                H, ok = cv2.findHomography(src, dst, cv2.RANSAC, 3)
                if H is not None and ok is not None:
                    ii = ok.ravel().astype(bool)
                    spread = cv2.contourArea(cv2.convexHull(src[ii]))/(h*w)
                    diag.update(inliers=int(ii.sum()), inlier_fraction=float(ii.mean()), inlier_spread=float(spread))
                    if ii.sum() >= 12 and ii.mean() >= .4 and spread >= .04:
                        candidates.append(('SIFT-RANSAC', H))
        for score, H in template_proposals(cg, rg, foreground):
            candidates.append(('multiscale-edges', H))
        measured = []
        for method, H in candidates:
            coarse = assess(H, method)
            if coarse is None:
                continue
            measured.append(coarse)
            refined = refine_affine(cg, rg, foreground, H)
            if refined is not None:
                fit = assess(refined, method+'+ECC')
                if (fit is not None and fit['gradient_correlation'] > coarse['gradient_correlation']+.005
                        and fit['clipped_edge_distance_px'] <= coarse['clipped_edge_distance_px']+1):
                    measured.append(fit)
    measured = [m for m in measured if m is not None]
    diag['candidates'] = measured
    accepted = [m for m in measured if m['boundary_support'] >= .60
                and m['clipped_edge_distance_px'] <= 4 and m['silhouette_in_frame'] >= .95
                and (mode == 'prealigned' or m['gradient_correlation'] >= .18)]
    if not accepted:
        diag['reason'] = 'No candidate passed geometry, coverage, silhouette and appearance checks; abstain.'
        return None, diag
    best = max(accepted, key=lambda m: m['gradient_correlation']-.03*m['clipped_edge_distance_px'])
    diag.update(best)
    diag.update(accepted=True, reason='Transform passed geometric and edge-evidence checks.')
    return np.array(best['matrix'], float), diag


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
