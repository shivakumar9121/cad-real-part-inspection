"""Conservative image-level decisions; no learned or calibrated confidence."""
from dataclasses import dataclass, asdict
import cv2
import numpy as np
from .registration import edges, gray, boundary


@dataclass(frozen=True)
class Thresholds:
    min_area: int = 60
    min_largest_fraction: float = .45
    present_support: float = .68
    absent_support: float = .40
    change_fraction: float = .45
    smooth_std: float = 8.
    edge_tolerance_px: float = 3.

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
    h,w=region.shape
    best=(0.,0,0)
    for dy in range(-search,search+1,2):
        for dx in range(-search,search+1,2):
            x,y=xx+dx,yy+dy
            good=(x>=0)&(x<w)&(y>=0)&(y<h)
            support=float(np.sum(distance[y[good],x[good]] <= tolerance)/max(1,len(xx)))
            if support > best[0] or (support==best[0] and dx*dx+dy*dy<best[1]**2+best[2]**2):
                best=(support,dx,dy)
    return best


def hole_evidence(region, image, edge):
    """Find a smaller, centered, dark, approximately elliptical closed rim.

    Only used with weak expected-component boundary evidence. This is a
    view-specific missing-fastener cue, not universal semantic recognition.
    """
    area=int(region.sum())
    yy,xx=np.where(region)
    if area==0 or area>20000:
        return {'hole_score':0.}
    cx,cy=float(xx.mean()),float(yy.mean())
    radius=np.sqrt(area/np.pi)
    x0,x1=max(0,int(xx.min())-8),min(region.shape[1],int(xx.max())+9)
    y0,y1=max(0,int(yy.min())-8),min(region.shape[0],int(yy.max())+9)
    contours,_=cv2.findContours(edge[y0:y1,x0:x1],cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    contours=list(contours)
    g=gray(image); best={'hole_score':0.}
    # Weak illumination can break Canny rims. Also examine a dark connected
    # region relative to the surrounding surface, with independent shape gates.
    gy,gx=np.indices(g.shape); radial=np.hypot(gx-cx,gy-cy)/max(radius,1)
    center=radial<.30; annulus=(radial>.90)&(radial<1.25)
    if center.any() and annulus.any():
        inside=float(np.median(g[center])); outside=float(np.median(g[annulus]))
        if outside-inside>=8:
            dark=(g[y0:y1,x0:x1]<(inside+outside)/2).astype(np.uint8)*255
            extra,_=cv2.findContours(dark,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
            contours+=list(extra)
    for c in contours:
        if len(c)<12:continue
        c=c.copy(); c[:,:,0]+=x0;c[:,:,1]+=y0
        a=cv2.contourArea(c); ratio=a/area
        if not .22<ratio<.78:continue
        (ex,ey),(ax,ay),angle=cv2.fitEllipse(c)
        if min(ax,ay)<5 or max(ax,ay)/min(ax,ay)>1.7:continue
        offset=np.hypot(ex-cx,ey-cy)/max(radius,1)
        if offset>.35:continue
        ellipse_area=np.pi*ax*ay/4
        fit=abs(a/ellipse_area-1)
        if fit>.18:continue
        filled=np.zeros(region.shape,np.uint8)
        cv2.drawContours(filled,[c],-1,1,-1)
        inner=cv2.erode(filled,np.ones((5,5),np.uint8))>0
        ring=(cv2.dilate(filled,np.ones((7,7),np.uint8))-filled)>0
        if inner.sum()<10 or ring.sum()<10:continue
        contrast=float(np.median(g[ring])-np.median(g[inner]))
        if contrast<5 or float(g[inner].std())>8:continue
        score=float(min(1,contrast/15)*(1-fit)*(1-offset))
        if score>best['hole_score']:
            best={'hole_score':score,'hole_area_ratio':ratio,'hole_contrast':contrast,'hole_center_offset':offset,'hole_ellipse_error':fit}
    return best


def decide(e, t):
    # Physical absence cannot be proved from an occluded or poorly registered image.
    if e['original_pixels']==0:
        return 'not-visible','No CAD mask pixels; this view cannot inspect the component.'
    if not e['alignment_accepted']:
        return 'uncertain','Registration rejected; expected location is unreliable.'
    if e['area']<t.min_area or e['largest_fraction']<t.min_largest_fraction:
        return 'uncertain','Too little coherent visible mask area.'
    if e.get('frame_coverage',1)<.95:
        return 'uncertain','Expected region is clipped by the image frame.'
    support=e['boundary_support']
    changed=e.get('changed_fraction')
    if support < .80 and e.get('hole_score',0) >= .45:
        return 'absent','Smaller centered dark, smooth hole detected instead of the expected head footprint.'
    if e.get('hole_score',0) >= .25:
        return 'uncertain','Possible hole conflicts with component-boundary evidence.'
    if changed is not None and changed>=t.change_fraction:
        if support<t.absent_support and e.get('reference_support',0)>=t.present_support and e['interior_std']<t.smooth_std:
            return 'absent','Reference-supported boundary disappeared; changed footprint is nearly uniform.'
        if support>=.85 and e.get('texture_retention',0)>=.75:
            return 'present','Strong shape support despite changed appearance; inspect placement separately.'
        if support>=t.present_support and e.get('texture_retention',1)<.75:
            return 'uncertain','Appearance anomaly: boundary remains but interior texture was lost; editing, occlusion and absence are not separable from this view.'
        return 'uncertain','Appearance changed, but change alone does not establish absence.'
    if support>=t.present_support:
        return 'present','Expected visible boundary is supported by real-image edges.'
    return 'uncertain','Insufficient independent evidence for presence or absence.'


def measure(region, real, reference, thresholds):
    edge=edges(real)
    distance=cv2.distanceTransform((edge==0).astype(np.uint8),cv2.DIST_L2,3)
    score,dx,dy=shape_support(region,distance,thresholds.edge_tolerance_px)
    inner=cv2.erode(region,np.ones((5,5),np.uint8))>0
    if inner.sum()<10:inner=region>0
    g=gray(real)
    result={'boundary_support':score,'local_dx':dx,'local_dy':dy,'interior_std':float(g[inner].std()) if inner.any() else 0.}
    result.update(hole_evidence(region,real,edge))
    if reference is not None:
        re=edges(reference)
        rd=cv2.distanceTransform((re==0).astype(np.uint8),cv2.DIST_L2,3)
        result['reference_support']=shape_support(region,rd,thresholds.edge_tolerance_px)[0]
        reference_std=float(gray(reference)[inner].std()) if inner.any() else 0.
        result['reference_interior_std']=reference_std
        result['texture_retention']=result['interior_std']/max(1.,reference_std)
        diff=np.max(np.abs(real.astype(np.int16)-reference.astype(np.int16)),axis=2)
        result['changed_fraction']=float(np.mean(diff[region>0]>25))
        result['mean_abs_change']=float(np.mean(diff[region>0]))
        result['appearance_anomaly']=bool(result['changed_fraction']>=thresholds.change_fraction)
    return result
