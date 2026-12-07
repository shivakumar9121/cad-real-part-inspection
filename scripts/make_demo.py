"""Generate entirely synthetic data, clearly separated from assignment results."""
from pathlib import Path
import json
import numpy as np
import cv2
from PIL import Image


def make_demo(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    label=np.zeros((600,800),np.uint8)
    cv2.rectangle(label,(120,90),(680,510),1,-1)
    for value,(x,y) in enumerate([(280,240),(520,240),(280,400),(520,400)],2):
        angles=np.arange(6)*np.pi/3
        poly=np.int32(np.c_[x+36*np.cos(angles),y+36*np.sin(angles)])
        cv2.fillPoly(label,[poly],value)
    cad=np.zeros((600,800,3),np.uint8);cad[label==1]=(100,125,140);cad[label>1]=(210,210,210)
    real=cad.copy();real[label==3]=(100,125,140);cv2.circle(real,(520,240),20,(45,55,65),-1)
    rgb=np.zeros_like(cad);rgb[:,:,0]=label
    for name,a in [('cad.png',cad),('real.png',real),('mask.png',rgb)]:Image.fromarray(a).save(root/name)
    (root/'map.json').write_text(json.dumps({'mask.png':[{'Name':'plate' if i==1 else f'fastener_{i}','StencilValue':i} for i in range(1,6)]+[{'Name':'hidden_part','StencilValue':6}]}))
    (root/'manifest.json').write_text(json.dumps({'cases':[{'name':'synthetic_demo','cad_path':'cad.png','real_path':'real.png','mask_path':'mask.png','mapping_path':'map.json','registration':'prealigned'}]},indent=2))
    print('Synthetic demonstration created; not assignment data.')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',default='data/demo');make_demo(p.parse_args().output)
