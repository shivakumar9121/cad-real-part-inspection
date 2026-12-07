from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_app_initial_state():
    app=AppTest.from_file(str(Path(__file__).parents[1]/'app.py'),default_timeout=30).run()
    assert not app.exception
    assert app.title[0].value=='CAD / Real Inspection'
    assert app.button[0].disabled


def test_app_runs_manifest(scene,tmp_path):
    import json
    manifest=tmp_path/'manifest.json'
    manifest.write_text(json.dumps({'cases':[{'name':'synthetic',**{k:str(v) for k,v in scene.items()},'registration':'prealigned'}]}))
    app=AppTest.from_file(str(Path(__file__).parents[1]/'app.py'),default_timeout=30).run()
    app.radio[0].set_value('Local manifest').run()
    app.text_input[0].set_value(str(manifest)).run()
    app.button[0].click().run()
    assert not app.exception
    assert len(app.metric)==4
    assert app.metric[0].value=='2'
    assert app.metric[3].value=='1'
