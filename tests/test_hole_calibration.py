import numpy as np
from src.hole_calibration import detect,fit,HoleBank
import pytest


def test_blind_centers():
    y,x=np.indices((240,240))
    a=np.full(y.shape,13.)
    centers=[(47.3,78.4),(170.1,136.8)]
    for i,j in centers:
        a+=400*np.exp(-((y-i)**2+(x-j)**2)/12)
    peaks=sorted(detect(a))
    assert len(peaks)==2
    for p,q in zip(peaks,centers):
        i,j,k=fit(a,*p,.53)
        assert np.allclose([i,j],q,atol=.001)
        assert np.isclose(k.sum(),1)
    with pytest.raises(ValueError):
        HoleBank(a)


def test_interpolated_phase_and_rotation():
    model=HoleBank.__new__(HoleBank)
    model.radii=np.array([0.,100.])
    model.kernels=np.zeros((2,59,59))
    model.kernels[0,29,29]=model.kernels[1,32,29]=1
    k=model.kernel(0,50)
    assert np.allclose(k[29,[29,32]],.5)
    assert np.isclose(k.sum(),1)



def test_uniform_rings_from_image():
    # A single sampled ray suffices to test grouping independent of layout files.
    frame=np.zeros((81,5681),'f')
    frame[40,2840::70]=100
    bank=HoleBank(frame,expected_rings=41)
    assert bank.counts==[1]*41
    np.testing.assert_allclose(bank.radii,np.arange(41)*70,atol=1e-4)


