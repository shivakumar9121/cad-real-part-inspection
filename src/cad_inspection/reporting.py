"""Reports use expected-region outlines, never invented missing-object pixels."""
from pathlib import Path
import csv
import io
import json
import textwrap
import zipfile
import shutil
from html import escape
from collections import Counter
import cv2
import numpy as np
import pandas as pd
from openpyxl.styles import Font, PatternFill, Alignment
from PIL import Image, ImageDraw
from .data import largest_region

COLORS = {
    'present': (25, 185, 100),
    'absent': (230, 65, 65),
    'uncertain': (235, 170, 35),
    'not-visible': (140, 140, 150),
}


def overlay(image, labels, rows, title):
    canvas = image.copy()
    if labels is not None:
        for r in rows:
            if r['status'] == 'not-visible':
                continue
            region, area = largest_region(labels == r['part_id'])
            if area < 10:
                continue
            contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            color = COLORS[r['status']]
            if r['status'] == 'present':
                active = region > 0
                canvas[active] = (0.84 * canvas[active] + 0.16 * np.array(color)).astype(np.uint8)
            cv2.drawContours(canvas, contours, -1, color, 2)
            y, x = np.where(region)
            cx, cy = int(x.mean()), int(y.mean())
            label = str(r['part_id'])
            cv2.putText(canvas, label, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
            cv2.putText(canvas, label, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
    out = Image.new('RGB', (canvas.shape[1], canvas.shape[0] + 70), (20, 25, 33))
    out.paste(Image.fromarray(canvas), (0, 70))
    d = ImageDraw.Draw(out)
    d.text((14, 10), title, fill='white')
    x = 14
    for status, color in COLORS.items():
        d.rectangle((x, 35, x + 10, 45), fill=color)
        d.text((x + 16, 33), status, fill='white')
        x += 140
    return out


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
    return crop.resize(target_size, Image.Resampling.BILINEAR)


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
    inspectable = [r for r in rows if r['status'] != 'not-visible' and int((labels == r['part_id']).sum()) >= 60]
    if not inspectable:
        inspectable = [r for r in rows if r['cad_visible']]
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
        else:
            real_reg = cad_reg
        real_crop = _square_padded_crop(real, real_reg, target_size=(cell_w, cell_h))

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


def safe_csv_value(value):
    if isinstance(value, str) and value.startswith(('=', '+', '-', '@', '\t', '\r')):
        return "'" + value
    return value


def csv_bytes(rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=keys)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: safe_csv_value(v) for k, v in row.items()})
    return stream.getvalue().encode('utf-8-sig')


def excel_bytes(rows, diagnostics=None):
    """Build a formatted, formula-safe multi-sheet Excel workbook (.xlsx)."""
    safe_rows = [{k: safe_csv_value(v) for k, v in r.items()} for r in rows]
    df_all = pd.DataFrame(safe_rows)
    preferred_cols = [
        'part_id', 'part_name', 'cad_listed', 'cad_visible', 'real_presence',
        'status', 'boundary_support', 'interior_std', 'core_edge_density',
        'hole_score', 'changed_fraction', 'texture_retention', 'range_retention',
        'reference_grad_corr', 'original_pixels', 'area', 'reason',
    ]
    summary_cols = [c for c in preferred_cols if c in df_all.columns]
    df_vis = df_all[df_all['status'] != 'not-visible'][summary_cols] if not df_all.empty else df_all

    diag_rows = []
    if diagnostics:
        reg = diagnostics.get('registration', {})
        diag_rows = [
            {'Metric': 'Real Image', 'Value': safe_csv_value(diagnostics.get('inputs', {}).get('real', {}).get('name', ''))},
            {'Metric': 'CAD Image', 'Value': safe_csv_value(diagnostics.get('inputs', {}).get('cad', {}).get('name', ''))},
            {'Metric': 'Original CAD Size', 'Value': str(diagnostics.get('original_cad_size', ''))},
            {'Metric': 'Processing Size', 'Value': str(diagnostics.get('processing_size', ''))},
            {'Metric': 'Mask Encoding', 'Value': safe_csv_value(diagnostics.get('mask_encoding', ''))},
            {'Metric': 'Registration Mode', 'Value': safe_csv_value(reg.get('mode', ''))},
            {'Metric': 'Registration Method', 'Value': safe_csv_value(reg.get('method', ''))},
            {'Metric': 'Registration Accepted', 'Value': str(reg.get('accepted', ''))},
            {'Metric': 'Silhouette Boundary Support', 'Value': reg.get('boundary_support', '')},
            {'Metric': 'Clipped Edge Distance (px)', 'Value': reg.get('clipped_edge_distance_px', '')},
            {'Metric': 'Elapsed Seconds', 'Value': round(float(diagnostics.get('elapsed_seconds', 0.0)), 3)},
            {'Metric': 'Score Notice', 'Value': safe_csv_value(diagnostics.get('score_notice', ''))},
        ]
    df_diag = pd.DataFrame(diag_rows)

    stream = io.BytesIO()
    with pd.ExcelWriter(stream, engine='openpyxl') as writer:
        df_vis.to_excel(writer, sheet_name='Inspectable_Summary', index=False)
        df_all.to_excel(writer, sheet_name='All_Components', index=False)
        df_diag.to_excel(writer, sheet_name='Diagnostics', index=False)

        header_fill = PatternFill(start_color='1E293B', end_color='1E293B', fill_type='solid')
        header_font = Font(color='FFFFFF', bold=True)
        for ws in writer.book.worksheets:
            for cell in ws[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal='left', vertical='center')
            for col in ws.columns:
                max_len = max((len(str(c.value or '')) for c in col), default=10)
                ws.column_dimensions[col[0].column_letter].width = min(48, max(12, max_len + 3))
            ws.freeze_panes = 'A2'

    return stream.getvalue()


def write_report(result, output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'parts.csv').write_bytes(csv_bytes(result.rows))
    (out / 'report.xlsx').write_bytes(excel_bytes(result.rows, result.diagnostics))

    counts = dict(Counter(r['status'] for r in result.rows))
    (out / 'report.json').write_text(
        json.dumps({'summary': counts, 'diagnostics': result.diagnostics, 'parts': result.rows}, indent=2),
        encoding='utf-8',
    )

    cad_ov = overlay(result.cad, result.labels, result.rows, 'CAD: expected component regions; numbers = stencil IDs')
    cad_ov.save(out / 'cad_overlay.png')

    title = 'Real: red outlines mark expected missing locations; not a detected silhouette'
    if result.projected is None:
        title = 'Real: alignment rejected; no component locations asserted'
    real_ov = overlay(result.real, result.projected, result.rows, title)
    real_ov.save(out / 'real_overlay.png')

    build_side_by_side(cad_ov, real_ov, counts, result.diagnostics.get('registration', {})).save(
        out / 'side_by_side_comparison.png'
    )
    build_component_grid(result.cad, result.real, result.labels, result.projected, result.rows).save(
        out / 'component_crops_grid.png'
    )

    # Original files and all derivatives stay in the local/private report.
    for key in ['cad', 'real']:
        source = Path(result.input_paths[key])
        target = out / f'original_{key}{source.suffix.lower()}'
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)

    Image.fromarray(result.labels).save(out / 'mask_labels.png')
    palette = np.zeros((*result.labels.shape, 3), np.uint8)
    for row in result.rows:
        value = row['part_id']
        palette[result.labels == value] = ((value * 67) % 200 + 40, (value * 31) % 200 + 40, (value * 97) % 200 + 40)
    Image.fromarray(palette).save(out / 'cad_component_mask.png')

    for status in ['present', 'absent']:
        subset = [r for r in result.rows if r['status'] == status]
        overlay(result.real, result.projected, subset, f'{status.title()} evidence only; {len(subset)} components').save(
            out / f'{status}_overlay.png'
        )

    crop_dir = out / 'components'
    crop_dir.mkdir(exist_ok=True)
    for r in result.rows:
        region, area = largest_region(result.labels == r['part_id'])
        if area < 60:
            continue
        y, x = np.where(region)
        x0, x1 = max(0, int(x.min()) - 12), min(result.cad.shape[1], int(x.max()) + 13)
        y0, y1 = max(0, int(y.min()) - 12), min(result.cad.shape[0], int(y.max()) + 13)
        Image.fromarray(result.cad[y0:y1, x0:x1]).save(crop_dir / f"{r['part_id']:03d}_cad.png")
        if result.projected is not None:
            reg, sz = largest_region(result.projected == r['part_id'])
            if sz:
                y, x = np.where(reg)
                x0, x1 = max(0, int(x.min()) - 12), min(result.real.shape[1], int(x.max()) + 13)
                y0, y1 = max(0, int(y.min()) - 12), min(result.real.shape[0], int(y.max()) + 13)
                Image.fromarray(result.real[y0:y1, x0:x1]).save(crop_dir / f"{r['part_id']:03d}_real.png")

    html_rows = ''.join(
        '<tr>' + ''.join(f'<td>{escape(str(r.get(k, "")))}</td>' for k in ('part_id', 'part_name', 'status', 'boundary_support', 'reason')) + '</tr>'
        for r in result.rows
    )
    page_title = escape(result.diagnostics['inputs']['real']['name'])
    html = f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Inspection: {page_title}</title>
<style>body{{font:16px system-ui;max-width:1250px;margin:35px auto;padding:0 20px;background:#f5f6f8;color:#18212c}}img{{max-width:100%;margin:8px 0}}table{{border-collapse:collapse;background:white;width:100%}}td,th{{text-align:left;border-bottom:1px solid #ddd;padding:10px}}code{{white-space:pre-wrap}}</style>
<h1>CAD-guided inspection: {page_title}</h1><p>{escape(str(counts))}</p>
<p>Proof of concept. Evidence scores are heuristic metrics, not calibrated probabilities. Uncertain and not-visible parts require review.</p>
<img src="side_by_side_comparison.png" alt="Side-by-side CAD and Real inspection">
<h2>Component-wise verification crops</h2>
<img src="component_crops_grid.png" alt="Component-wise CAD vs Real crops">
<h2>Detailed part table</h2>
<table><thead><tr><th>ID</th><th>Part</th><th>Status</th><th>Boundary support</th><th>Reason</th></tr></thead><tbody>{html_rows}</tbody></table>
<h2>Reproducibility and alignment</h2><pre>{escape(json.dumps(result.diagnostics, indent=2))}</pre></html>'''
    (out / 'report.html').write_text(html, encoding='utf-8')
    return counts


def zip_report(output):
    stream = io.BytesIO()
    root = Path(output)
    with zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file():
                z.write(p, p.relative_to(root))
    return stream.getvalue()
