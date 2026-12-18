"""Incoherent bright-field mask with 2 um object holes and finite detector pixels."""
from mask_scene import *
from scipy.ndimage import map_coordinates

def simulate(z=None,out=OUT,angle_grid=None):
    if z is None:z=np.load(ROOT/'data/zemax/huygens.npz')
    rng=np.random.default_rng(2026)
    image=np.zeros((N,N),'f')
    table=[]
    fine=(np.arange(-29,30)[:,None]+(np.arange(4)+.5)/4-.5).ravel()*3.2
    xx,yy=np.meshgrid(fine,fine)
    for i in np.flatnonzero(z['original']):
        h=z['object_y_mm'][i]
        radius=np.linalg.norm(z['centroid_xy_mm'][i])/P
        dx,dy=(z['centroid_xy_mm'][i]-z['center_xy_mm'][i])*1000
        raw=z['intensity'][i].astype('f')
        # Equal area polar quadrature on the projected disk.
        disk=0
        for k in range(24):
            a=k*2.399963
            r=.85*np.sqrt((k+.5)/24)/z['delta_um']
            from scipy.ndimage import shift
            disk=disk+shift(raw,(r*np.sin(a),r*np.cos(a)),order=1)/24
        for deg in (angle_grid(h,radius) if angle_grid else (np.arange(144)*2.5 if h else [0])):
            sn,cs=np.sin(np.deg2rad(deg)),np.cos(np.deg2rad(deg))
            y,x=C+radius*np.array([cs,sn])
            if min(x,y,N-1-x,N-1-y)<50:continue
            j,l=round(y),round(x)
            u,v=xx+(l-x)*3.2,yy+(j-y)*3.2
            col=(u*cs-v*sn+dx-z['x_um'][0])/z['delta_um']
            row=(-u*sn-v*cs+dy-z['y_um'][0])/z['delta_um']
            b=map_coordinates(disk,(row,col),order=1).reshape(59,4,59,4).sum((1,3))
            image[j-29:j+30,l-29:l+30]=b/b.sum()*90000
            table.append([h,deg,-h*sn,h*cs,y,x])
    np.savetxt(out/'layout.csv',table,delimiter=',',header='height_mm,angle_deg,obj_x_mm,obj_y_mm,row_px,col_px',comments='')
    for i in range(0,N,128):
        a=image[i:i+128]
        acc=np.zeros_like(a)
        for k in range(8):
            val=rng.poisson(a+20)+rng.normal(0,3,a.shape)
            acc+=np.round(np.clip(val/30000,0,1)*4095)*(30000/4095/8)
        a[:]=acc
    tifffile.imwrite(out/'bright.tif',image)
    print(len(table),image.max())

if __name__=='__main__':
    simulate()

