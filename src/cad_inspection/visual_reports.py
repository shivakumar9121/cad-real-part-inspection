"""Comparison figures retained from the repository presentation update."""
import textwrap
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from .data import largest_region
from .reporting import COLORS

def _square_padded_crop(image, region, pad_ratio=0.50, target_size=(220, 220)):
    """Extract a balanced square crop around a binary region mask."""
    h, w = image.shape[:2]
    y, x = np.where(region > 0)
    if len(y) == 0:
        return Image.fromarray(image).resize(target_size, Image.Resampling.BILINEAR)
    x0, y0, x1, y1 = int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    half_side = max(70, int(round(0.5 * max(x1 - x0, y1 - y0) * (1.0 + 2.0 * pad_ratio))))
    half_side = min(half_side, max(h, w) // 2)
    cx0 = max(0, int(round(cx - half_side)))
    cy0 = max(0, int(round(cy - half_side)))
    cx1 = min(w, int(round(cx + half_side)))
    cy1 = min(h, int(round(cy + half_side)))
    crop = Image.fromarray(image[cy0:cy1, cx0:cx1])
    return ImageOps.pad(crop, target_size, method=Image.Resampling.BILINEAR, color=(24,28,36))


def build_side_by_side(cad_ov, real_ov, counts, reg):
    """Create a side-by-side comparison figure of CAD and aligned Real overlays."""
    gap = 16
    w_tot = cad_ov.width + real_ov.width + gap
    h_tot = max(cad_ov.height, real_ov.height) + 46
    canvas = Image.new('RGB', (w_tot, h_tot), (16, 20, 27))
    d = ImageDraw.Draw(canvas)
    method = reg.get('method', reg.get('mode', 'auto'))
    supp = reg.get('boundary_support')
    supp_txt = f" | silhouette support={supp:.2f}" if supp is not None else ''
    summary = (
        f"Present: {counts.get('present', 0)}  |  Absent: {counts.get('absent', 0)}  |  "
        f"Uncertain: {counts.get('uncertain', 0)}  |  Not-visible: {counts.get('not-visible', 0)}  "
        f"(Alignment: {method}{supp_txt})"
    )
    d.text((16, 14), summary, fill=(240, 244, 248))
    canvas.paste(cad_ov, (0, 46))
    canvas.paste(real_ov, (cad_ov.width + gap, 46))
    return canvas


def build_component_grid(cad, real, labels, projected, rows):
    """Create a component-wise zoomed CAD vs Real verification grid."""
    inspectable = [r for r in rows if r['status'] != 'not-visible' and r.get('largest_fraction',1) >= .45 and int((labels == r['part_id']).sum()) >= 60]
    if not inspectable:
        img = Image.new('RGB', (680, 90), (24, 28, 36))
        ImageDraw.Draw(img).text((20, 35), 'No visible CAD components available for crop grid.', fill='white')
        return img

    cell_w, cell_h = 220, 220
    row_h = cell_h + 44
    cols = 2
    pad = 16
    grid_w = cols * cell_w + (cols + 1) * pad + 260
    grid_h = len(inspectable) * row_h + 56
    canvas = Image.new('RGB', (grid_w, grid_h), (245, 247, 250))
    d = ImageDraw.Draw(canvas)
    d.rectangle((0, 0, grid_w, 42), fill=(20, 25, 33))
    d.text((16, 13), 'Component-Wise Verification Grid (Left: CAD Reference | Right: Aligned Real Region)', fill='white')

    for idx, r in enumerate(inspectable):
        y_top = 52 + idx * row_h
        pid = r['part_id']
        status = r['status']
        color = COLORS[status]
        cad_reg, _ = largest_region(labels == pid)
        cad_crop = _square_padded_crop(cad, cad_reg, target_size=(cell_w, cell_h))
        if projected is not None and np.any(projected == pid):
            real_reg, _ = largest_region(projected == pid)
            real_crop = _square_padded_crop(real, real_reg, target_size=(cell_w, cell_h))
        else:
            real_crop = Image.new('RGB', (cell_w,cell_h), (24,28,36))
            ImageDraw.Draw(real_crop).text((12,90), 'No validated real location', fill='white')

        x_cad = pad
        x_real = pad * 2 + cell_w
        canvas.paste(cad_crop, (x_cad, y_top + 22))
        canvas.paste(real_crop, (x_real, y_top + 22))

        # Status border on Real crop
        for b in range(4):
            d.rectangle((x_real - b, y_top + 22 - b, x_real + cell_w + b - 1, y_top + 22 + cell_h + b - 1), outline=color)

        d.text((x_cad, y_top + 4), f"CAD ID {pid}: {r['part_name'][:28]}", fill=(30, 36, 44))
        supp = r.get('boundary_support')
        supp_s = f" | b_supp={supp:.2f}" if isinstance(supp, (int, float)) else ''
        d.text((x_real, y_top + 4), f"Real: {status.upper()}{supp_s}", fill=color)

        # Right-hand metadata column
        tx = x_real + cell_w + 18
        d.text((tx, y_top + 36), f"Part: {r['part_name'][:34]}", fill=(25, 30, 38))
        d.text((tx, y_top + 58), f"Stencil ID: {pid}  |  Status: {status.upper()}", fill=color)
        d.text((tx, y_top + 80), f"CAD Area: {r.get('original_pixels', 0)} px", fill=(65, 72, 82))
        if isinstance(supp, (int, float)):
            d.text((tx, y_top + 102), f"Boundary Support: {supp:.3f}", fill=(65, 72, 82))
        if isinstance(r.get('interior_std'), (int, float)):
            d.text((tx, y_top + 124), f"Interior Std: {r['interior_std']:.2f}", fill=(65, 72, 82))
        for idx_line, line in enumerate(textwrap.wrap(str(r.get('reason', '')), width=40)[:3]):
            d.text((tx, y_top + 148 + idx_line * 18), line, fill=(80, 88, 98))

    return canvas
