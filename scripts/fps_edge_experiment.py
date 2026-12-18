"""Slanted edge routines extracted from the project benchmark and optics.py."""
import numpy as np
from scipy import fft
from scipy.ndimage import map_coordinates
from common import P
ROI=43
F=np.linspace(0,156.25,251)
def crossing(f,response,level):
    below=np.flatnonzero(response<level)
    if not len(below):
        return np.nan
    j=below[0]
    if j==0:
        return float(f[0])
    return np.interp(level,[response[j],response[j-1]],[f[j],f[j-1]])
def robust_angle(im,nominal):
    normal=np.array([np.cos(nominal),np.sin(nominal)])
    tang=np.array([-normal[1],normal[0]])
    points=[]
    d=np.arange(-16,16.01,.25)
    for a in range(-30,31,2):
        loc=ROI+tang[:,None]*a+normal[:,None]*d
        values=map_coordinates(im,loc,order=1,mode='nearest')
        low=np.median(values[:10]);high=np.median(values[-10:]);half=(low+high)/2
        if high-low<.06:continue
        hit=np.flatnonzero((values[1:]>=half)&(values[:-1]<half))
        if not len(hit):continue
        j=hit[np.argmin(abs(d[hit]-.23))]
        offset=d[j]+.25*(half-values[j])/(values[j+1]-values[j])
        points.append((a,offset))
    if len(points)<14:raise ValueError('edge fit: too few valid half-height crossings')
    a,distance=np.array(points).T;keep=np.ones(len(a),bool)
    for _ in range(3):
        slope,offset=np.polyfit(a[keep],distance[keep],1)
        residual=distance-(slope*a+offset)
        scale=1.4826*np.median(abs(residual[keep]-np.median(residual[keep])))
        revised=abs(residual)<max(.35,3*scale)
        if np.count_nonzero(revised)<14:break
        keep=revised
    fit=nominal-np.arctan(slope)
    if abs(slope)>.22 or abs(offset)>10:raise ValueError('edge fit departs from nominal search neighborhood')
    return fit,offset/np.hypot(slope,1),len(a[keep])

def measure(im,nominal):
    angle,offset,nfit=robust_angle(im,nominal)
    coords=np.arange(-ROI,ROI+1)
    y,x=np.meshgrid(coords,coords,indexing='ij')
    normal=y*np.cos(angle)+x*np.sin(angle)-offset
    across=-y*np.sin(angle)+x*np.cos(angle)
    keep=(abs(normal)<=29+1e-8)&(abs(across)<29)
    binid=np.rint(normal[keep]*4).astype(int)+116
    counts=np.bincount(binid,minlength=233)
    sample=np.bincount(binid,weights=im[keep],minlength=233)
    good=np.flatnonzero(counts)
    if len(good)<155:raise ValueError('ESF bins have insufficient phase coverage')
    esf=np.interp(np.arange(233),good,sample[good]/counts[good]);axis=(np.arange(233)-116)*.25
    lsf=np.diff(esf); axis_l=(axis[:-1]+axis[1:])/2
    shape=np.linspace(-1,1,len(lsf));w=np.where(abs(shape)<.65,1,.5+.5*np.cos(np.pi*(abs(shape)-.65)/.35))
    spec=fft.rfft(lsf*w,2048); fg=fft.rfftfreq(2048,.25*P)
    if spec[0].real<.06:raise ValueError('windowed LSF has insufficient positive DC')
    val=np.interp(F,fg,spec.real)+1j*np.interp(F,fg,spec.imag)
    sfr=abs(val/spec[0])/np.sinc(F*.25*P)
    low,high=np.median(esf[8:32]),np.median(esf[-32:-8]);delta=high-low
    if delta<.06:raise ValueError('measured plateau contrast is too low')
    e=(esf-low)/delta
    def first(level):
        valid=np.flatnonzero((axis[1:]>-19)&(axis[:-1]<19)&(e[:-1]<level)&(e[1:]>=level))
        if not len(valid):return None
        j=valid[np.argmin(abs(axis[valid]))]
        return axis[j]+.25*(level-e[j])/(e[j+1]-e[j])
    a,b=first(.1),first(.9)
    # Plateau texture/noise uses residual after subtracting the measured ESF from original pixels.
    plateau=keep&(abs(normal)>18)&(abs(normal)<25)
    residue=im[plateau]-np.interp(normal[plateau],axis,esf)
    parts=[F<15.625,(F>=15.625)&(F<=78.125),F>78.125]
    out=dict(MTF50=crossing(F,sfr,.5),MTF10=crossing(F,sfr,.1),
             Edge_Rise_10_90=(b-a)*P*1000 if a is not None and b is not None and b>=a else None,
             Overshoot=100*max(0.,float(e.max())-1),Undershoot=100*max(0.,-float(e.min())),
             edge_local_residual_std=float(np.std(residue)),normal_deg=np.degrees(angle),fit_offset_px=offset,
             valid_fit_lines=nfit,plateau_contrast=delta,esf_populated_bins=len(good),
             high_at_100=np.interp(100,F,sfr),high_at_140=np.interp(140,F,sfr),at_50=np.interp(50,F,sfr),
             crossings50=np.count_nonzero(np.diff(sfr>=.5)),crossings10=np.count_nonzero(np.diff(sfr>=.1)))
    for label,index in zip(('Low','Mid','High'),parts):
        out[f'{label}_Band_MTF']=np.mean(sfr[index]);out[f'{label}_Band_Min']=np.min(sfr[index])
    return out,(esf,lsf,sfr,axis,axis_l)
