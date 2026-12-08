import cv2
import numpy as np
import pytest
from PIL import Image
from cad_inspection.data import read_rgb
from cad_inspection.pipeline import inspect
from cad_inspection.edge_registration import plausible


@pytest.mark.parametrize('scale,dx,dy', [(1., 32., -18.), (.84, 62., 40.), (1.08, -23., -20.)])
def test_auto_recovers_known_transform(scene, scale, dx, dy):
    real = read_rgb(scene['real_path'])
    known = np.array([[scale, 0, dx], [0, scale, dy], [0, 0, 1]], float)
    Image.fromarray(cv2.warpPerspective(real, known, (600, 450))).save(scene['real_path'])
    result = inspect(**scene, registration='auto')
    reg = result.diagnostics['registration']
    assert reg['accepted'], reg
    points = np.float32([[[100,70],[500,380],[230,200]]])
    expected = cv2.perspectiveTransform(points, known)
    actual = cv2.perspectiveTransform(points, np.array(reg['matrix']))
    assert np.max(np.linalg.norm(actual-expected, axis=2)) < 4
    assert result.rows[1]['status']=='present'


def test_unrelated_noise_is_rejected(scene):
    rng=np.random.default_rng(21)
    Image.fromarray(rng.integers(0,256,(450,600,3),dtype=np.uint8)).save(scene['real_path'])
    result=inspect(**scene,registration='auto')
    assert not result.diagnostics['registration']['accepted']
    assert result.projected is None
    assert all(r['status']!='absent' for r in result.rows)


def test_ecc_failure_does_not_create_a_transform(scene, monkeypatch):
    def fail(*args, **kwargs):
        raise cv2.error('synthetic convergence failure')
    monkeypatch.setattr(cv2,'findTransformECC',fail)
    result=inspect(**scene,registration='auto')
    assert result.diagnostics['registration']['accepted']
    assert 'ECC' not in result.diagnostics['registration']['method']


@pytest.mark.parametrize('H', [np.array([[-1,0,600],[0,1,0],[0,0,1.]]),
    np.diag([.01,.01,1]), np.array([[1,0,0],[0,1,0],[.01,0,1.]]), np.full((3,3),np.nan)])
def test_implausible_warps_are_rejected(H):
    assert not plausible(H,(450,600))


def test_frame_clipping_never_proves_absence(scene):
    real=read_rgb(scene['real_path'])
    H=np.array([[1.,0,350],[0,1.,0],[0,0,1]])
    Image.fromarray(cv2.warpPerspective(real,H,(600,450))).save(scene['real_path'])
    result=inspect(**scene,registration='auto')
    assert not result.diagnostics['registration']['accepted']
    assert all(r['status']!='absent' for r in result.rows)
