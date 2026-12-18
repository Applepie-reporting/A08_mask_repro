"""Independent simulated captures, never called by the calibration estimator."""
from pathlib import Path
import sys
import numpy as np
import tifffile
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'quality_validation/scripts')]
from common import Forward, IndependentPSF, N,C,P,RMAX,mask

OUT=ROOT/'reports/mask_a08'
OUT.mkdir(parents=True,exist_ok=True)
ANGLES={'X':90,'Y':0,'D45':45,'D135':135}

def sites():
    for y in range(256,N,320):
        for x in range(256,N,320):
            if np.hypot(y-C,x-C)*P<RMAX-140*P:
                yield y,x

def scene(name):
    if name=='grid':
        line=(np.arange(N)+2)%16<4
        return np.where(line[:,None]|line,.1,.9).astype('f')
    frame=np.full((N,N),.1,'f')
    t=np.deg2rad(ANGLES[name]+5)
    y,x=np.mgrid[-96:96,-96:96]
    patch=np.where(y*np.cos(t)+x*np.sin(t)>.23,.9,.1)
    for i,j in sites():
        frame[i-96:i+96,j-96:j+96]=patch
    return frame

def save(name,frame,valid,out=OUT):
    frame[~valid]=np.nan
    tifffile.imwrite(out/(name+'.tif'),frame)

if __name__=='__main__':
    psf=IndependentPSF()
    with np.load(ROOT/'data/zemax/huygens.npz') as z:
        idx=np.argsort(z['object_y_mm'])
        psf.radius=np.linalg.norm(z['centroid_xy_mm'][idx],axis=1)
        psf.values=z['intensity'][idx].astype('f')
        psf.offsets=(z['centroid_xy_mm']-z['center_xy_mm'])[idx]*1000
        psf.xmin,psf.ymin=z['x_um'][0],z['y_um'][0]
        psf.delta=z['delta_um'].item()
    model=Forward(psf)
    valid=mask(0)
    rng=np.random.default_rng(1729)
    for name in ['grid',*ANGLES]:
        a=scene(name)
        b=model(a)
        for i in range(0,N,128):
            v=b[i:i+128]
            v[:]=np.round(np.clip((rng.poisson(v.clip(0)*30000)+rng.normal(0,3,v.shape))/30000,0,1)*4095)/4095
        save(name+'_truth',a,valid)
        save(name+'_blur',b,valid)
        print(name,flush=True)

