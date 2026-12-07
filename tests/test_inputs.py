import json,zipfile
import numpy as np
import pytest
from PIL import Image
from cad_inspection.data import read_mask,read_parts,read_rgb,Part,InputError,safe_extract


def test_red_channel_is_not_grayscale(scene):
    parts,_=read_parts(scene['mapping_path'],'mask.png')
    mask,_,encoding,_=read_mask(scene['mask_path'],parts,(450,600))
    assert set(np.unique(mask))=={0,1,2}
    assert mask[200,230]==2 and 'red-channel' in encoding


def test_resize_preserves_ids(scene):
    mask,_,_,warnings=read_mask(scene['mask_path'],[Part('plate',1),Part('head',2)],(225,300))
    assert set(np.unique(mask))=={0,1,2} and warnings


def test_mask_aspect_ratio_rejected(scene):
    with pytest.raises(InputError,match='aspect'):
        read_mask(scene['mask_path'],[Part('plate',1),Part('head',2)],(300,300))


def test_unknown_ids_rejected(scene):
    with pytest.raises(InputError,match='Unexpected'):
        read_mask(scene['mask_path'],[Part('plate',1)],(450,600))


@pytest.mark.parametrize('mapping',[{'a':1,'b':1},{'a':0},{'a':True},{'mask.png':[{'Name':'','StencilValue':1}]}])
def test_invalid_mappings(tmp_path,mapping):
    p=tmp_path/'map.json';p.write_text(json.dumps(mapping))
    with pytest.raises(InputError):read_parts(p,'mask.png')


def test_single_filename_mismatch_is_reported(scene):
    parts,warnings=read_parts(scene['mapping_path'],'different.bmp')
    assert len(parts)==3 and len(warnings)==1


def test_multicolor_mask_rejected(tmp_path):
    p=tmp_path/'mask.png';Image.fromarray(np.full((10,10,3),(1,2,3),np.uint8)).save(p)
    with pytest.raises(InputError,match='multicolor'):read_mask(p,[Part('a',1)],(10,10))


def test_alpha_is_composited(tmp_path):
    p=tmp_path/'a.png';Image.new('RGBA',(2,2),(255,0,0,0)).save(p)
    assert not read_rgb(p).any()


@pytest.mark.parametrize('name',['../escape.txt','..\\escape.txt','C:/escape.txt'])
def test_archive_traversal(tmp_path,name):
    p=tmp_path/'a.zip'
    with zipfile.ZipFile(p,'w') as z:z.writestr(name,'do not extract')
    with pytest.raises(InputError):safe_extract(p,tmp_path/'extracted')
    assert not (tmp_path/'escape.txt').exists()


def test_archive_size_limit(tmp_path):
    p=tmp_path/'a.zip'
    with zipfile.ZipFile(p,'w') as z:z.writestr('file','0123456789')
    with pytest.raises(InputError):safe_extract(p,tmp_path/'extracted',max_bytes=5)
