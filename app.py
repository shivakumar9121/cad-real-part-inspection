"""Run with: python -m streamlit run app.py"""
from pathlib import Path
import io
import json
import sys
import tempfile
import zipfile
import pandas as pd
import streamlit as st

sys.path.insert(0,str(Path(__file__).parent/'src'))
from cad_inspection.data import InputError
from cad_inspection.pipeline import inspect
from cad_inspection.reporting import write_report, zip_report

st.set_page_config(page_title='CAD / Real Inspection',layout='wide')
st.title('CAD / Real Inspection')
st.caption('A classical computer vision prototype with explicit uncertainty. Evidence scores are not probabilities.')
with st.expander('What the four statuses mean'):
    st.write('Present: visible shape evidence supports the expected component. Absent: additional evidence supports a missing component at its expected footprint. Uncertain: evidence is insufficient or conflicting. Not-visible: the CAD mask has no pixels for this component.')
    st.write('This app does not measure physical dimensions. An occluded component or one moved elsewhere cannot be declared physically absent from a single view.')
source=st.radio('Input method',['Upload images','Local manifest'],horizontal=True)
if source=='Local manifest':
    manifest=st.text_input('Manifest path',placeholder='data/manifest.json')
    case=None
    if manifest:
        try:
            p=Path(manifest).resolve(); cases=json.loads(p.read_text(encoding='utf-8-sig'))['cases']
            selected=st.selectbox('Image to inspect',list(range(len(cases))),format_func=lambda i:cases[i]['name'])
            case=cases[selected]
            st.caption('The manifest specifies image files and whether the views have been checked as prealigned.')
        except (OSError,KeyError,ValueError,TypeError) as e:st.error(f'Cannot read manifest: {e}')
    run=st.button('Run inspection',disabled=case is None,type='primary')
    if run:
        try:
            with st.spinner('Checking alignment and part evidence…'):
                args={k:p.parent/case[k] for k in ['cad_path','real_path','mask_path','mapping_path']}
                if case.get('reference_path'):args['reference_path']=p.parent/case['reference_path']
                result=inspect(**args,registration=case.get('registration','auto'),max_width=case.get('max_width',1200))
                with tempfile.TemporaryDirectory() as tmp:
                    write_report(result,tmp);st.session_state['report_zip']=zip_report(tmp)
            st.session_state['result']=result
        except (InputError,OSError,ValueError,KeyError) as e:st.error(str(e))
else:
    cols=st.columns(2)
    cad=cols[0].file_uploader('CAD image',type=['png','jpg','jpeg','webp'],key='cad')
    real=cols[1].file_uploader('Real photograph',type=['png','jpg','jpeg','webp'],key='real')
    mask=cols[0].file_uploader('Stencil mask',type=['bmp','png'],key='mask')
    mapping=cols[1].file_uploader('Part mapping JSON',type=['json'],key='mapping')
    reference=st.file_uploader('Optional real reference photograph',type=['png','jpg','jpeg','webp'],key='reference')
    aligned=st.checkbox('I verified that CAD and real images show the same view, scale and framing')
    st.caption('Unchecked: automatic feature or multiscale edge alignment must pass validation; ECC may refine the fit. Checked: a small translation is fitted and silhouette alignment must still pass.')
    run=st.button('Run inspection',disabled=not all(x is not None for x in [cad,real,mask,mapping]),type='primary')
    if run:
        try:
            with tempfile.TemporaryDirectory() as tmp,st.spinner('Checking alignment and part evidence…'):
                args={}
                for key,obj in [('cad_path',cad),('real_path',real),('mask_path',mask),('mapping_path',mapping),('reference_path',reference)]:
                    if obj is None:continue
                    folder=Path(tmp)/key;folder.mkdir()
                    path=folder/Path(obj.name.replace('\\','/')).name
                    path.write_bytes(obj.getvalue());args[key]=path
                result=inspect(**args,registration='prealigned' if aligned else 'auto')
                output=Path(tmp)/'result';write_report(result,output)
                st.session_state['report_zip']=zip_report(output);st.session_state['result']=result
        except (InputError,OSError,ValueError) as e:st.error(str(e))

if 'result' in st.session_state:
    result=st.session_state['result']
    st.subheader('Last completed inspection')
    st.caption(result.diagnostics['inputs']['real']['name'])
    frame=pd.DataFrame(result.rows)
    cols=st.columns(4)
    for col,status in zip(cols,['present','absent','uncertain','not-visible']):col.metric(status.title(),int((frame.status==status).sum()))
    if not result.diagnostics['registration']['accepted']:st.warning('Alignment failed. No real-image component positions are asserted.')
    for warning in result.diagnostics['warnings']:st.warning(warning)
    anomalies=[r['part_name'] for r in result.rows if r.get('appearance_anomaly')]
    if anomalies:st.info('Appearance changes detected: '+', '.join(anomalies)+'. Check the evidence and component crops before deciding physical absence.')
    with zipfile.ZipFile(io.BytesIO(st.session_state['report_zip'])) as z:
        overlays, breakdown, crops = st.tabs(['CAD and Real', 'Present / Absent', 'Component Crops'])
        with overlays:
            a,b=st.columns(2)
            a.image(z.read('cad_overlay.png'),caption='Expected CAD component regions')
            b.image(z.read('real_overlay.png'),caption='Real image: expected footprints, with stencil IDs')
        with breakdown:
            a,b=st.columns(2)
            a.image(z.read('present_overlay.png'),caption='Supported presence')
            b.image(z.read('absent_overlay.png'),caption='Expected locations with absence evidence')
        with crops:
            st.image(z.read('component_crops_grid.png'),caption='CAD and real crops; no real location is shown when registration fails')
        st.download_button('Download part CSV',z.read('parts.csv'),'parts.csv','text/csv')
        st.download_button('Download Excel report',z.read('inspection_report.xlsx'),'inspection_report.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
    status_filter=st.multiselect('Filter statuses',list(frame.status.unique()),default=list(frame.status.unique()))
    st.dataframe(frame[frame.status.isin(status_filter)][['part_id','part_name','status','reason']],hide_index=True,width='stretch')
    st.download_button('Download full report and overlays',st.session_state['report_zip'],'inspection-report.zip','application/zip')
    with st.expander('Evidence and reproducibility'):
        st.dataframe(frame,hide_index=True)
        st.json(result.diagnostics)
