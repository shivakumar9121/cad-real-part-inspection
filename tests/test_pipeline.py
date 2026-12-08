import json,io,zipfile
import numpy as np
import cv2
from PIL import Image
from cad_inspection.pipeline import inspect
from cad_inspection.reporting import write_report,zip_report,csv_bytes,excel_bytes
from cad_inspection.evidence import Thresholds,measure,decide
from cad_inspection.evaluation import evaluate


def test_same_view_scene_and_hidden_part(scene):
    result=inspect(**scene,registration='prealigned')
    assert result.diagnostics['registration']['accepted']
    assert {r['part_id']:r['status'] for r in result.rows}=={1:'present',2:'present',3:'not-visible'}


def test_blank_target_abstains(scene):
    Image.new('RGB',(600,450),'black').save(scene['real_path'])
    result=inspect(**scene,registration='prealigned')
    assert not result.diagnostics['registration']['accepted']
    assert [r['status'] for r in result.rows]==['uncertain','uncertain','not-visible']
    assert result.projected is None


def test_empty_mask_retains_all_parts_as_not_visible(scene):
    Image.new('RGB', (600, 450), 'black').save(scene['mask_path'])
    result = inspect(**scene, registration='prealigned')
    assert [row['status'] for row in result.rows] == ['not-visible'] * 3
    assert result.projected is None
    assert not result.diagnostics['registration']['accepted']


def test_auto_registration_does_not_assume_identity(scene):
    Image.new('RGB',(600,450),(80,80,80)).save(scene['real_path'])
    result=inspect(**scene,registration='auto')
    assert not result.diagnostics['registration']['accepted']
    assert result.rows[0]['status']=='uncertain'


def test_auto_registration_has_measured_inliers_when_accepted(scene):
    result=inspect(**scene,registration='auto')
    if result.diagnostics['registration']['accepted']:
        assert result.diagnostics['registration']['inliers']>=12
        assert result.diagnostics['registration']['inlier_spread']>=.04


def test_fragmented_and_tiny_parts_are_not_absent(scene):
    m=np.array(Image.open(scene['mask_path']));m[m[:,:,0]==2]=0
    m[200,200,0]=2;Image.fromarray(m).save(scene['mask_path'])
    result=inspect(**scene,registration='prealigned')
    assert result.rows[1]['status']=='uncertain'


def test_reports_are_complete_and_readable(scene,tmp_path):
    result=inspect(**scene,registration='prealigned')
    out=tmp_path/'report';write_report(result,out)
    j=json.loads((out/'report.json').read_text())
    assert len(j['parts'])==3 and len(j['diagnostics']['inputs']['real']['sha256'])==64
    with zipfile.ZipFile(io.BytesIO(zip_report(out))) as z:
        assert {'parts.csv','report.json','report.html','real_overlay.png','cad_overlay.png'}<=set(z.namelist())
    assert Image.open(out/'real_overlay.png').size==(600,520)


def test_csv_formula_injection_is_escaped():
    assert "'=HYPERLINK" in csv_bytes([{'part_name':'=HYPERLINK(1)'}]).decode('utf-8-sig')


def test_dark_hole_is_distinguished_from_full_head():
    region=np.zeros((140,140),np.uint8)
    angles=np.arange(6)*np.pi/3
    poly=np.int32(np.c_[70+35*np.cos(angles),70+35*np.sin(angles)])
    cv2.fillPoly(region,[poly],1)
    image=np.full((140,140,3),130,np.uint8);cv2.circle(image,(70,70),20,(65,65,65),-1)
    e=measure(region,image,None,Thresholds())
    e.update(original_pixels=int(region.sum()),alignment_accepted=True,area=int(region.sum()),largest_fraction=1)
    assert e['hole_score']>=.45
    assert decide(e,Thresholds())[0]=='absent'


def test_appearance_change_with_texture_loss_abstains():
    e=dict(original_pixels=500,alignment_accepted=True,area=500,largest_fraction=1,
           boundary_support=.95,changed_fraction=.7,reference_support=.95,interior_std=15,texture_retention=.5)
    assert decide(e,Thresholds())[0]=='uncertain'


def test_abstentions_count_against_defect_recall():
    rows=[{'part_id':1,'status':'absent'},{'part_id':2,'status':'uncertain'},{'part_id':3,'status':'present'}]
    labels=[{'part_id':1,'status':'absent'},{'part_id':2,'status':'absent'},{'part_id':3,'status':'present'}]
    metrics=evaluate(rows,labels)
    assert metrics['coverage']==2/3
    assert metrics['absence_recall_including_abstentions']==.5
    assert metrics['selective_accuracy']==1


def test_multiscale_edge_and_ecc_aligns_shifted_domain_pair(scene):
    cad=np.array(Image.open(scene['cad_path']))
    h,w=cad.shape[:2]
    # Shift, slightly scale, and swap intensity domain so appearance differs strongly from CAD
    real_base=np.full_like(cad,(195,195,195))
    labels=np.array(Image.open(scene['mask_path']))[:,:,0]
    real_base[labels==1]=(110,115,120)
    real_base[labels==2]=(55,55,55)
    M=np.float32([[1.03,0,8],[0,1.03,-6]])
    shifted=cv2.warpAffine(real_base,M,(w,h),borderValue=(210,210,210))
    Image.fromarray(shifted).save(scene['real_path'])
    result=inspect(**scene,registration='auto')
    assert result.diagnostics['registration']['accepted']
    assert {r['part_id']:r['status'] for r in result.rows}=={1:'present',2:'present',3:'not-visible'}


def test_anti_aliasing_bleed_is_marked_not_visible(scene):
    m=np.array(Image.open(scene['mask_path']))
    for i in range(8):
        m[70,110+i*15,0]=3
    Image.fromarray(m).save(scene['mask_path'])
    result=inspect(**scene,registration='prealigned')
    assert result.rows[2]['status']=='not-visible'
    assert result.rows[2]['bleed_only'] is True


def test_collapsed_structure_with_reference_is_absent():
    e=dict(original_pixels=500,alignment_accepted=True,area=500,largest_fraction=1,
           boundary_support=.91,changed_fraction=.50,reference_support=.98,
           interior_std=13.5,texture_retention=.52,range_retention=.50,reference_grad_corr=-.03)
    status,_=decide(e,Thresholds())
    assert status=='absent'


def test_excel_report_and_grids_generated_and_safe(scene,tmp_path):
    import openpyxl
    result=inspect(**scene,registration='prealigned')
    result.rows[0]['part_name']='=SUM(A1:A2)'
    out=tmp_path/'report';write_report(result,out)
    assert (out/'report.xlsx').is_file()
    assert (out/'side_by_side_comparison.png').is_file()
    assert (out/'component_crops_grid.png').is_file()
    wb=openpyxl.load_workbook(io.BytesIO(excel_bytes(result.rows,result.diagnostics)))
    assert {'Inspectable_Summary','All_Components','Diagnostics'}<=set(wb.sheetnames)
    assert str(wb['All_Components']['B2'].value).startswith("'=SUM")
    with zipfile.ZipFile(io.BytesIO(zip_report(out))) as z:
        assert {'report.xlsx','side_by_side_comparison.png','component_crops_grid.png'}<=set(z.namelist())
