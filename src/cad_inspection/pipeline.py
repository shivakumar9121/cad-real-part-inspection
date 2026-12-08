"""End-to-end reproducible inspection, keeping uncertain cases explicit."""
from pathlib import Path
from dataclasses import dataclass
import time
import cv2
import numpy as np
from .data import read_rgb, read_parts, read_mask, largest_region, is_anti_aliasing_bleed, fingerprint, InputError
from .registration import register, align_reference
from .evidence import Thresholds, measure, decide


@dataclass
class Inspection:
    rows: list
    diagnostics: dict
    cad: np.ndarray
    real: np.ndarray
    labels: np.ndarray
    projected: np.ndarray | None
    input_paths: dict


def inspect(cad_path, real_path, mask_path, mapping_path, *, reference_path=None,
            registration='auto', max_width=1200, thresholds=None):
    start=time.perf_counter()
    t=thresholds or Thresholds()
    cad,real=read_rgb(cad_path),read_rgb(real_path)
    h,w=cad.shape[:2]
    if max_width<300 or max_width>2400:
        raise InputError('max_width must be between 300 and 2400.')
    if abs((real.shape[1]/real.shape[0])/(w/h)-1)>.005:
        raise InputError('CAD and real image aspect ratios differ. Supply a documented coordinate transform/crop first.')
    parts,warnings=read_parts(mapping_path,Path(mask_path).name)
    labels,original,encoding,ws=read_mask(mask_path,parts,(h,w)); warnings+=ws
    scale=min(1,max_width/w); size=(round(w*scale),round(h*scale))
    cad=cv2.resize(cad,size,interpolation=cv2.INTER_AREA)
    real=cv2.resize(real,size,interpolation=cv2.INTER_AREA)
    labels=cv2.resize(labels,size,interpolation=cv2.INTER_NEAREST)
    H,reg=register(cad,real,labels,registration)
    projected=cv2.warpPerspective(labels,H,size,flags=cv2.INTER_NEAREST) if H is not None else None
    reference=None; ref_diag=None
    if reference_path:
        ref=read_rgb(reference_path)
        if abs((ref.shape[1]/ref.shape[0])/(w/h)-1)>.005:
            raise InputError('Reference aspect ratio differs.')
        ref=cv2.resize(ref,size,interpolation=cv2.INTER_AREA)
        reference,ref_diag=align_reference(ref,real,labels)
        if reference is None:warnings.append('Real reference registration failed; reference evidence disabled.')
        else:
            # Robust global channel offset; local edits survive normalization.
            roi=(projected>0) if projected is not None else (labels>0)
            offset=np.median(real[roi].astype(float)-reference[roi].astype(float),axis=0) if roi.any() else np.zeros(3)
            offset=np.clip(offset,-30,30)
            reference=np.clip(reference.astype(float)+offset,0,255).astype(np.uint8)
            ref_diag['photometric_offset']=offset.tolist()
    rows=[]
    struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    for p in parts:
        orig_mask = original == p.value
        orig_px = int(orig_mask.sum())
        source = (labels == p.value).astype(np.uint8)
        source_eroded = int(cv2.erode(source, struct4, iterations=1).sum()) if source.any() else 0
        bleed_only = bool(orig_px > 0 and is_anti_aliasing_bleed(orig_mask) and source_eroded == 0)
        source_largest, source_area = largest_region(source)
        all_area = int(source.sum())
        region, area = largest_region(projected == p.value) if projected is not None else (source_largest, source_area)
        e = {
            'original_pixels': orig_px,
            'cad_pixels': all_area,
            'area': area,
            'largest_fraction': source_area / max(1, all_area),
            'alignment_accepted': bool(reg['accepted']),
            'bleed_only': bleed_only,
        }
        if not bleed_only and projected is not None and source_area:
            # Sample all source-region pixels, including those outside destination.
            sy, sx = np.where(source_largest)
            pts = cv2.perspectiveTransform(np.float32(np.c_[sx, sy])[None], H)[0]
            e['frame_coverage'] = float(np.mean((pts[:, 0] >= 0) & (pts[:, 0] < size[0]) & (pts[:, 1] >= 0) & (pts[:, 1] < size[1])))
        if not bleed_only and reg['accepted'] and area >= t.min_area and e['largest_fraction'] >= t.min_largest_fraction:
            # Work on a bounded ROI to avoid recomputing full-image features per part.
            y, x = np.where(region)
            pad = 20
            x0, x1 = max(0, int(x.min()) - pad), min(size[0], int(x.max()) + pad + 1)
            y0, y1 = max(0, int(y.min()) - pad), min(size[1], int(y.max()) + pad + 1)
            roi = np.s_[y0:y1, x0:x1]
            e.update(measure(region[roi], real[roi], reference[roi] if reference is not None else None, t))
        status, reason = decide(e, t)
        rows.append({
            'part_id': p.value,
            'part_name': p.name,
            'cad_listed': True,
            'cad_visible': orig_px > 0 and not bleed_only,
            'real_presence': {'present': 'supported', 'absent': 'absence_evidence', 'uncertain': 'unknown', 'not-visible': 'not_assessable'}[status],
            'status': status,
            'reason': reason,
            **e,
        })
    paths={'cad':cad_path,'real':real_path,'mask':mask_path,'mapping':mapping_path}
    if reference_path:paths['reference']=reference_path
    diag={'schema_version':1,'inputs':{k:fingerprint(v) for k,v in paths.items()},
          'original_cad_size':[w,h],'processing_size':list(size),'mask_encoding':encoding,
          'registration':reg,'reference_registration':ref_diag,'thresholds':t.to_dict(),'warnings':warnings,
          'score_notice':'Boundary support and hole scores are heuristic evidence, not calibrated confidence or probability.',
          'scope':'Absence refers to the expected visible footprint, not proof of physical absence behind occlusion or elsewhere.',
          'elapsed_seconds':time.perf_counter()-start}
    return Inspection(rows,diag,cad,real,labels,projected,paths)
