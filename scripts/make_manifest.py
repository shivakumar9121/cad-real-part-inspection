"""Create an explicit manifest for the supplied naming convention; inspect it before use."""
import argparse,json
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('dataset',type=Path)
    p.add_argument('--output',type=Path,default=Path('data/manifest.json'))
    p.add_argument('--prealigned',action='store_true',help='Only after visually checking scale, framing, and viewpoint.')
    a=p.parse_args();root=a.dataset.resolve();out=a.output.resolve()
    cases=[]
    for folder in sorted({p.parent for p in root.rglob('0000.json')}):
        for key in ['FG_00.png','Mask_00_00.bmp']:
            if not (folder/key).is_file():raise SystemExit(f'Missing {folder/key}')
        for real in sorted(folder.glob('BG_00*.png')):
            def rel(file):
                import os
                return os.path.relpath(file,out.parent).replace('\\','/')
            case={'name':f'case{len(cases)+1}_{real.stem}','cad_path':rel(folder/'FG_00.png'),
                  'real_path':rel(real),'mask_path':rel(folder/'Mask_00_00.bmp'),
                  'mapping_path':rel(folder/'0000.json'),'registration':'prealigned' if a.prealigned else 'auto'}
            if real.name!='BG_00.png' and (folder/'BG_00.png').exists():case['reference_path']=rel(folder/'BG_00.png')
            cases.append(case)
    if not cases:raise SystemExit('No complete cases found. Expected FG_00.png, BG_00*.png, Mask_00_00.bmp and 0000.json.')
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps({'cases':cases},indent=2),encoding='utf-8')
    print(f'Wrote {len(cases)} image cases to {out}')


if __name__=='__main__':main()
