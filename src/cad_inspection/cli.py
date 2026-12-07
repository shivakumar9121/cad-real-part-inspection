import argparse
import json
from pathlib import Path
from .data import InputError
from .pipeline import inspect
from .reporting import write_report


def run_manifest(manifest,output):
    p=Path(manifest).resolve()
    data=json.loads(p.read_text(encoding='utf-8-sig'))
    if not isinstance(data.get('cases'),list) or not data['cases']:
        raise InputError('Manifest requires a nonempty cases list.')
    seen=set();summary={}
    for case in data['cases']:
        name=case['name']
        if not isinstance(name,str) or not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in name) or name.casefold() in seen:
            raise InputError('Case names must be unique safe letters, numbers, underscores or hyphens.')
        seen.add(name.casefold())
        args={k:p.parent/case[k] for k in ['cad_path','real_path','mask_path','mapping_path']}
        if case.get('reference_path'):args['reference_path']=p.parent/case['reference_path']
        result=inspect(**args,registration=case.get('registration','auto'),max_width=case.get('max_width',1200))
        summary[name]=write_report(result,Path(output)/name)
    Path(output,'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary


def main():
    parser=argparse.ArgumentParser(description='Evidence-based CAD-real image inspection')
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--output',default='results')
    a=parser.parse_args()
    try:print(json.dumps(run_manifest(a.manifest,a.output),indent=2))
    except (InputError,OSError,KeyError,ValueError) as e:parser.exit(2,f'Input error: {e}\n')


if __name__=='__main__':main()
