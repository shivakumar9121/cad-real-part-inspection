import json
from openpyxl import load_workbook
from PIL import Image
import pytest
from cad_inspection.pipeline import inspect
from cad_inspection.reporting import write_report
from cad_inspection.data import InputError, read_mask, Part


def test_excel_has_all_parts_evidence_and_literal_names(scene,tmp_path):
    mapping=json.loads(scene['mapping_path'].read_text())
    mapping['mask.png'][0]['Name']='=HYPERLINK("https://example.invalid")'
    scene['mapping_path'].write_text(json.dumps(mapping))
    result=inspect(**scene,registration='prealigned')
    write_report(result,tmp_path/'out')
    book=load_workbook(tmp_path/'out/inspection_report.xlsx')
    assert book.sheetnames==['Summary','All Parts','Review Required','Registration','Input Files']
    parts=book['All Parts']
    assert parts.max_row==4
    assert parts['B2'].data_type=='s' and parts['B2'].value.startswith('=HYPERLINK')
    assert parts.freeze_panes=='A2'
    assert book['Input Files'].max_row==5
    assert book['Review Required'].max_row==2


def test_lossy_mask_is_explicitly_rejected(tmp_path):
    path=tmp_path/'mask.jpg'
    Image.new('L',(60,40),1).save(path)
    with pytest.raises(InputError,match='JPEG'):
        read_mask(path,[Part('part',1)],(40,60))
