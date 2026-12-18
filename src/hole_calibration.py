"""Image-only estimator for a concentric bright-field mask. Coordinates in pixels."""
import numpy as np
from scipy import fft,ndimage as nd
from scipy.special import j1


def detect(image):
    bg=np.median(image[::8,::8])
    level=bg+.035*(image.max()-bg)
    labels,count=nd.label(image>level)
    peaks=[]
    for box in nd.find_objects(labels):
        block=image[box]
        y,x=np.unravel_index(block.argmax(),block.shape)
        peaks.append((block[y,x],box[0].start+y,box[1].start+x))
    found=[]
    for _,y,x in sorted(peaks,reverse=True):
        if min(y,x,image.shape[0]-1-y,image.shape[1]-1-x)<36:continue
        if all((y-i)**2+(x-j)**2>64**2 for i,j in found):
            found.append((y,x))
    return found


def fit(image,y,x,diameter_px):
    patch=image[y-35:y+36,x-35:x+36].astype(float)
    yy,xx=np.mgrid[-35:36,-35:36]
    r=np.hypot(yy,xx)
    patch-=patch[r>32].mean()
    patch[r>31]=0
    dy,dx=nd.center_of_mass(patch)
    dy-=35
    dx-=35
    f=fft.fftfreq(71)
    z=np.pi*diameter_px*np.hypot(f[:,None],f)
    aperture=2*j1(z)/np.where(z==0,1,z)
    aperture[0,0]=1
    if aperture.min()<.3:raise ValueError('Hole too large for stable inversion')
    otf=nd.fourier_shift(fft.fft2(patch),(-dy,-dx))/aperture
    kernel=fft.ifft2(otf).real[6:-6,6:-6]
    return y+dy,x+dx,(kernel/kernel.sum()).astype('f')


class HoleBank:
    def __init__(self,image,diameter_px=1.7/3.2,expected_rings=12):
        center=(np.array(image.shape)-1)/2
        samples=[fit(image,y,x,diameter_px) for y,x in detect(image)]
        self.xy=np.array([(y,x) for y,x,_ in samples])
        if not samples:raise ValueError('No holes')
        y,x=(self.xy-center).T
        radii=np.hypot(y,x)
        theta=np.degrees(np.arctan2(x,y))
        order=radii.argsort()
        rings=np.split(order,np.flatnonzero(np.diff(radii[order])>60)+1)
        if len(rings)!=expected_rings:raise ValueError(f'Expected {expected_rings} rings including axis, found {len(rings)}')
        self.radii=np.array([radii[g].mean() for g in rings])
        self.counts=[len(g) for g in rings]
        self.kernels=[]
        for g in rings:
            aligned=[nd.rotate(samples[i][2],-theta[i] if radii[i]>2 else 0,
                               reshape=False,order=3) for i in g]
            k=np.mean(aligned,axis=0)
            self.kernels.append(k/k.sum())
        self.kernels=np.stack(self.kernels)

    def kernel(self,y,x):
        r=np.clip(np.hypot(y,x),*self.radii[[0,-1]])
        hi=np.searchsorted(self.radii,r).clip(1,len(self.radii)-1)
        w=(r-self.radii[hi-1])/(self.radii[hi]-self.radii[hi-1])
        k=(1-w)*self.kernels[hi-1]+w*self.kernels[hi]
        rotated=nd.rotate(k,np.degrees(np.arctan2(x,y)),reshape=False,order=3)
        return rotated/rotated.sum()

