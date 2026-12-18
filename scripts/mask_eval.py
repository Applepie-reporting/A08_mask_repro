from mask_scene import *
BASE=OUT
from scripts.fps_edge_experiment import measure,F
from common import scores
from scipy.spatial import cKDTree
from src.hole_calibration import HoleBank
import csv

def write(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def read(name):
    path=BASE if name.endswith(('_truth','_blur')) else OUT
    return tifffile.memmap(path/(name+'.tif'),mode='r')

def evaluate(rings=12):
    bank=HoleBank(read('bright'),expected_rings=rings)
    table=np.loadtxt(OUT/'layout.csv',delimiter=',',skiprows=1)
    d,i=cKDTree(table[:,4:]).query(bank.xy)
    assert len(set(i))==len(table)==len(d) and max(d)<1
    np.savetxt(OUT/'centers.csv',np.c_[bank.xy,i,d],delimiter=',',header='row,col,layout_index,error_px',comments='')
    z=np.load(ROOT/'data/calibration/radial_psf.npz')
    rows=[]
    curves=[]
    axis=np.arange(-29,30)
    for h,r,original,k in zip(z['object_y_mm'],z['image_radius_mm'],z['original'],z['kernels']):
        pred=bank.kernel(r/P,0)
        for angle in ANGLES:
            t=np.deg2rad(ANGLES[angle])
            pos=axis[:,None]*np.cos(t)+axis*np.sin(t)
            D=np.exp(-2j*np.pi*P*F[:,None]*pos.ravel())
            ref,est=np.abs(D@np.stack([k.ravel(),pred.ravel()]).T).T
            rows.append(dict(h=h,r=r,original=int(original),direction=angle,
                             mae=np.mean(abs(est-ref)),rmse=np.mean((est-ref)**2)**.5,
                             maxerr=max(abs(est-ref)),ref50=ref[80],est50=est[80]))
            curves.append([ref,est])
    write('mtf',rows)
    np.savez(OUT/'mtf.npz',frequency=F,curves=curves)
    valid=mask(48)
    rows=[]
    for stage in ['blur','a08']:
        a,b=np.nan_to_num(read('grid_truth')),np.nan_to_num(read('grid_'+stage))
        for lo,hi in [(0,18),(0,5.12),(5.12,10),(10,14),(14,18)]:
            rad=np.hypot(np.arange(N,dtype='f')[:,None]-C,np.arange(N,dtype='f')-C)*P
            area=valid&(rad>=lo)&(rad<hi)
            rows.append(dict(stage=stage,lo=lo,hi=hi,**scores(a,b,area,True),
                             contrast=(b[area&(a>.5)].mean()-b[area&(a<.5)].mean())/.8,
                             outside=np.mean((b[area]>1)|(b[area]<0))))
    write('grid',rows)
    print(rows[0],rows[5],flush=True)
    rows=[]
    curves=[]
    for name,angle in ANGLES.items():
        frames=[read(name+'_'+s) for s in ('blur','a08')]
        for y,x in sites():
            for stage,im in zip(['blur','a08'],frames):
                metrics,(_,_,sfr,_,_)=measure(im[y-43:y+44,x-43:x+44],np.deg2rad(angle+5))
                rows.append(dict(direction=name,y=y,x=x,r=np.hypot(y-C,x-C)*P,stage=stage,**metrics))
                curves.append(sfr)
        print(name,len(rows),flush=True)
    write('edges',rows)
    np.savez_compressed(OUT/'edges.npz',frequency=F,curves=curves)

if __name__=='__main__':evaluate()

