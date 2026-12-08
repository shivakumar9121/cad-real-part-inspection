"""Reports use expected-region outlines, never invented missing-object pixels."""
from pathlib import Path
import csv
import io
import json
import zipfile
import shutil
from html import escape
from collections import Counter
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .data import largest_region

COLORS={'present':(25,185,100),'absent':(230,65,65),'uncertain':(235,170,35),'not-visible':(140,140,150)}


def overlay(image, labels, rows, title):
    canvas=image.copy()
    if labels is not None:
        for r in rows:
            region,area=largest_region(labels==r['part_id'])
            # Tiny/fragmented labels remain in the table without asserting a
            # misleading image location from a handful of boundary pixels.
            if area<60 or r.get('largest_fraction',1)<.45:continue
            contours,_=cv2.findContours(region,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            color=COLORS[r['status']]
            if r['status']=='present':
                active=region>0
                canvas[active]=(.84*canvas[active]+.16*np.array(color)).astype(np.uint8)
            cv2.drawContours(canvas,contours,-1,color,2)
            y,x=np.where(region)
            cx,cy=int(x.mean()),int(y.mean())
            label=str(r['part_id'])
            cv2.putText(canvas,label,(cx,cy),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),4)
            cv2.putText(canvas,label,(cx,cy),cv2.FONT_HERSHEY_SIMPLEX,.55,color,1)
    out=Image.new('RGB',(canvas.shape[1],canvas.shape[0]+70),(20,25,33))
    out.paste(Image.fromarray(canvas),(0,70));d=ImageDraw.Draw(out)
    d.text((14,10),title,fill='white')
    x=14
    for status,color in COLORS.items():
        d.rectangle((x,35,x+10,45),fill=color);d.text((x+16,33),status,fill='white');x+=140
    return out


def safe_csv_value(value):
    if isinstance(value,str) and value.startswith(('=','+','-','@','\t','\r')):
        return "'"+value
    return value


def csv_bytes(rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader()
    for row in rows:writer.writerow({k:safe_csv_value(v) for k,v in row.items()})
    return stream.getvalue().encode('utf-8-sig')


def write_report(result,output):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    (out/'parts.csv').write_bytes(csv_bytes(result.rows))
    counts=dict(Counter(r['status'] for r in result.rows))
    (out/'report.json').write_text(json.dumps({'summary':counts,'diagnostics':result.diagnostics,'parts':result.rows},indent=2),encoding='utf-8')
    overlay(result.cad,result.labels,result.rows,'CAD: expected component regions; numbers = stencil IDs').save(out/'cad_overlay.png')
    title='Real: red outlines mark expected missing locations; not a detected silhouette'
    if result.projected is None:title='Real: alignment rejected; no component locations asserted'
    overlay(result.real,result.projected,result.rows,title).save(out/'real_overlay.png')
    from .visual_reports import build_side_by_side, build_component_grid
    build_side_by_side(Image.open(out/'cad_overlay.png'), Image.open(out/'real_overlay.png'), counts, result.diagnostics['registration']).save(out/'side_by_side_comparison.png')
    build_component_grid(result.cad, result.real, result.labels, result.projected, result.rows).save(out/'component_crops_grid.png')
    # Original files and all derivatives stay in the local/private report.
    for key in ['cad','real']:
        source=Path(result.input_paths[key])
        target=out/f'original_{key}{source.suffix.lower()}'
        if source.resolve()!=target.resolve():shutil.copyfile(source,target)
    Image.fromarray(result.labels).save(out/'mask_labels.png')
    palette=np.zeros((*result.labels.shape,3),np.uint8)
    for row in result.rows:
        value=row['part_id'];palette[result.labels==value]=((value*67)%200+40,(value*31)%200+40,(value*97)%200+40)
    Image.fromarray(palette).save(out/'cad_component_mask.png')
    for status in ['present','absent']:
        subset=[r for r in result.rows if r['status']==status]
        overlay(result.real,result.projected,subset,f'{status.title()} evidence only; {len(subset)} components').save(out/f'{status}_overlay.png')
    crop_dir=out/'components';crop_dir.mkdir(exist_ok=True)
    # Every listed part remains in CSV, but only usable visible regions get crops.
    for r in result.rows:
        region,area=largest_region(result.labels==r['part_id'])
        if area<60:continue
        y,x=np.where(region);x0,x1=max(0,int(x.min())-12),min(result.cad.shape[1],int(x.max())+13)
        y0,y1=max(0,int(y.min())-12),min(result.cad.shape[0],int(y.max())+13)
        Image.fromarray(result.cad[y0:y1,x0:x1]).save(crop_dir/f"{r['part_id']:03d}_cad.png")
        if result.projected is not None:
            reg,sz=largest_region(result.projected==r['part_id'])
            if sz:
                y,x=np.where(reg); x0,x1=max(0,int(x.min())-12),min(result.real.shape[1],int(x.max())+13)
                y0,y1=max(0,int(y.min())-12),min(result.real.shape[0],int(y.max())+13)
                Image.fromarray(result.real[y0:y1,x0:x1]).save(crop_dir/f"{r['part_id']:03d}_real.png")
    rows=''.join('<tr>'+''.join(f'<td>{escape(str(r.get(k,"")))}</td>' for k in ('part_id','part_name','status','boundary_support','reason'))+'</tr>' for r in result.rows)
    title=escape(result.diagnostics['inputs']['real']['name'])
    html=f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Inspection: {title}</title>
<style>body{{font:16px system-ui;max-width:1250px;margin:35px auto;padding:0 20px;background:#f5f6f8;color:#18212c}}img{{max-width:49%}}table{{border-collapse:collapse;background:white}}td,th{{text-align:left;border-bottom:1px solid #ddd;padding:10px}}code{{white-space:pre-wrap}}</style>
<h1>CAD-guided inspection: {title}</h1><p>{escape(str(counts))}</p>
<p>Proof of concept. Scores are uncalibrated evidence. Uncertain and not-visible parts require review. No official ground truth was supplied.</p>
<img src="cad_overlay.png" alt="CAD expected regions"><img src="real_overlay.png" alt="Real image expected region outlines">
<table><thead><tr><th>ID</th><th>Part</th><th>Status</th><th>Boundary support</th><th>Reason</th></tr></thead><tbody>{rows}</tbody></table>
<h2>Reproducibility and alignment</h2><pre>{escape(json.dumps(result.diagnostics,indent=2))}</pre></html>'''
    (out/'report.html').write_text(html,encoding='utf-8')
    from .excel import write_excel
    write_excel(result, out/'inspection_report.xlsx')
    return counts


def zip_report(output):
    stream=io.BytesIO();root=Path(output)
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(root))
    return stream.getvalue()
