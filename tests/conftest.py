import json
import numpy as np
import cv2
import pytest
from PIL import Image


@pytest.fixture
def scene(tmp_path):
    h,w=450,600
    labels=np.zeros((h,w),np.uint8)
    cv2.rectangle(labels,(100,70),(500,380),1,-1)
    cv2.circle(labels,(230,200),30,2,-1)
    cad=np.zeros((h,w,3),np.uint8);cad[labels==1]=(70,100,130);cad[labels==2]=(210,210,210)
    real=cad.copy()
    mask=np.zeros_like(cad);mask[:,:,0]=labels
    for name,a in [('cad.png',cad),('real.png',real),('mask.png',mask)]:Image.fromarray(a).save(tmp_path/name)
    (tmp_path/'map.json').write_text(json.dumps({'mask.png':[{'Name':'plate','StencilValue':1},{'Name':'head','StencilValue':2},{'Name':'hidden','StencilValue':3}]}))
    return {'cad_path':tmp_path/'cad.png','real_path':tmp_path/'real.png','mask_path':tmp_path/'mask.png','mapping_path':tmp_path/'map.json'}
