"""Shared, reproducible fixed-operator and independent forward model."""
import csv
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy import fft
from scipy.ndimage import map_coordinates, uniform_filter
from scipy.signal import fftconvolve
import tifffile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.operators import RadialPSF, inverse, transfer, make_tiles
from src.cuda_runtime import configure_cuda
from src.gpu_tiles import BatchedTiles

BASE = ROOT / "quality_validation"
RAW = BASE / "raw_results"
CFG = json.loads((BASE/"configs/fixed.json").read_text())
N, P = CFG["size"], CFG["pitch_mm"]
C = (N-1)/2
CAL = ROOT/"data/calibration/radial_psf.npz"
RMAX=float(np.load(CAL)["image_radius_mm"].max())
AX=(np.arange(N,dtype=np.float32)-C)*P
class IndependentPSF:
    """Rotate the 0.4 µm raw grid at query coordinates, then integrate pixels."""
    def __init__(self, quadrature=4):
        path = RAW/"psf/zemax/huygens.npz"
        with np.load(path) as z:
            self.field = z["object_y_mm"]
            self.radius = np.linalg.norm(z["centroid_xy_mm"], axis=1)
            self.values = z["intensity"].astype(np.float32)
            self.offsets = (z["centroid_xy_mm"]-z["center_xy_mm"])*1000
            self.xmin, self.ymin = z["x_um"][0], z["y_um"][0]
            self.delta = z["delta_um"].item()
        assert np.all(np.diff(self.radius)>0)
        s = quadrature
        pitch = P*1000
        axis = np.arange(-29, 30)*pitch
        fine = (axis[:, None] + ((np.arange(s)+.5)/s-.5)*pitch).ravel()
        self.xx, self.yy = np.meshgrid(fine, fine)
        self.integrate = (59, s, 59, s)

    def kernel(self, y, x):
        radius = np.hypot(y,x)*P
        upper = np.searchsorted(self.radius, radius, side="right").clip(1,len(self.radius)-1)
        lower = upper-1
        frac = np.clip((radius-self.radius[lower])/(self.radius[upper]-self.radius[lower]),0,1)
        theta = np.arctan2(x,y)
        sn, cs = np.sin(theta), np.cos(theta)
        col = self.xx*cs-self.yy*sn
        row = -(self.xx*sn+self.yy*cs)
        result = np.zeros((59,59), np.float32)
        for i, weight in ((lower,1-frac),(upper,frac)):
            if weight < 1e-7:
                continue
            dx,dy = self.offsets[i]
            p = map_coordinates(self.values[i], ((row+dy-self.ymin)/self.delta,
                                                (col+dx-self.xmin)/self.delta), order=1,
                                prefilter=False).reshape(self.integrate).sum(axis=(1,3))
            result += p*(weight/p.sum())
        return result

def mask(guard=48):
    keep = np.hypot(AX[:,None],AX) <= RMAX-guard*P
    if guard:
        keep[:guard]=keep[-guard:]=False
        keep[:,:guard]=keep[:,-guard:]=False
    return keep

class Forward:
    """Source-interpolated overlap-add with independent, finer Zemax data."""
    def __init__(self, psf, stride=112):
        self.psf, self.stride = psf, stride

    @lru_cache(maxsize=6000)
    def kernel(self,y,x):
        return self.psf.kernel(y-C,x-C)

    def __call__(self, image):
        background = np.float32(image[0,0])
        image = np.asarray(image, np.float32)
        # Constant continuation avoids introducing a boundary against blank canvas.
        output = np.full_like(image,background)
        n,s,r = N,self.stride,29
        for y in range(0,n+s-1,s):
            y0,y1=max(0,y-s+1),min(n,y+s)
            wy=(1-abs(np.arange(y0,y1,dtype=np.float32)-y)/s)
            for x in range(0,n+s-1,s):
                x0,x1=max(0,x-s+1),min(n,x+s)
                source = image[y0:y1,x0:x1]-background
                if not np.any(source):
                    continue
                wx=(1-abs(np.arange(x0,x1,dtype=np.float32)-x)/s)
                pixel = fftconvolve(source*wy[:,None]*wx,self.kernel(y,x))
                ya,yb=max(0,y0-r),min(n,y1+r)
                xa,xb=max(0,x0-r),min(n,x1+r)
                output[ya:yb,xa:xb] += pixel[ya-y0+r:yb-y0+r,xa-x0+r:xb-x0+r]
        return output

def ssim_map(a,b):
    ma,mb=uniform_filter(a,11),uniform_filter(b,11)
    va=np.maximum(uniform_filter(a*a,11)-ma*ma,0)
    vb=np.maximum(uniform_filter(b*b,11)-mb*mb,0)
    cov=uniform_filter(a*b,11)-ma*mb
    return ((2*ma*mb+.0001)*(2*cov+.0009))/((ma*ma+mb*mb+.0001)*(va+vb+.0009))

def scores(a,b,valid,ssim=False,window_support=None):
    v = valid & np.isfinite(b)
    err=(b[v]-a[v]).astype(np.float64)
    rmse=np.sqrt(np.mean(err*err))
    row=dict(pixels=len(err),rmse=rmse,psnr_db=-20*np.log10(max(rmse,1e-15)),
             mae=np.mean(abs(err)),bias=np.mean(err))
    if ssim:
        summary, count = 0.,0
        support = v if window_support is None else window_support & np.isfinite(b)
        for y in range(0,len(a),256):
            y0,y1=max(0,y-5),min(len(a),y+261)
            crop=slice(y-y0,min(y+256,len(a))-y0)
            votes=(uniform_filter(support[y0:y1].astype(np.float32),11)[crop]>.9999)&v[y0:y1][crop]
            vals=ssim_map(a[y0:y1],np.where(support[y0:y1],b[y0:y1],0))[crop][votes]
            summary+=vals.sum(dtype=np.float64)
            count+=len(vals)
        row["ssim"]=summary/count if count else np.nan
    return row
