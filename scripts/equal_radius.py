"""Uniform object-space mask study using the separate 44-field Huygens export."""
from mask_scene import ROOT,OUT,np,P
from scipy.ndimage import shift
from mask_holes import simulate

DEST=OUT/'uniform'

def angles(h,radius):
    if h==0:return [0.]
    # Nested azimuth grids keep every existing spoke on the following rings.
    count=max(n for n in (8,16,32,64,128) if 2*radius*np.sin(np.pi/n)>=90)
    return np.arange(count)*360/count

def sources():
    z=np.load(ROOT/'quality_validation/raw_results/psf/zemax/huygens.npz')
    assert z['model_sha256']==np.load(ROOT/'data/zemax/huygens.npz')['model_sha256']
    heights=z['object_y_mm']
    fields=np.arange(41)*.5
    delta=z['delta_um'].item()
    offset=(z['centroid_xy_mm']-z['center_xy_mm'])*1000
    centered=[]
    for a,(x,y) in zip(z['intensity'],offset):
        raw=a.astype('f')
        centered.append(shift(raw/raw.sum(),(-y/delta,-x/delta),order=3))
    def blend(h):
        j=np.searchsorted(heights,h).clip(1,len(heights)-1)
        w=float((h-heights[j-1])/(heights[j]-heights[j-1]))
        return (1-w)*centered[j-1]+w*centered[j]
    xy=np.column_stack([np.interp(fields,heights,v) for v in z['centroid_xy_mm'].T])
    return dict(object_y_mm=fields,original=np.ones(len(fields),bool),delta_um=delta,
                intensity=np.stack([blend(h) for h in fields]),x_um=z['x_um'],y_um=z['y_um'],
                center_xy_mm=xy,centroid_xy_mm=xy)

if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    simulate(sources(),DEST,angles)

