"""Export open areas in object mm, with radial pre-distortion from original fields."""
from mask_scene import *
import csv


def export():
    z=np.load(ROOT/'data/calibration/radial_psf.npz')
    keep=z['original']
    r=z['image_radius_mm'][keep]
    h=z['object_y_mm'][keep]
    for name,angle in ANGLES.items():
        t=np.deg2rad(angle+5)
        n=np.array([np.cos(t),np.sin(t)])
        square=np.array([[-96,-96],[-96,96],[96,96],[96,-96]],float)-.5
        vertices=[]
        for a,b in zip(square,np.roll(square,-1,axis=0)):
            u,v=a@n-.23,b@n-.23
            if u>0:vertices.append(a)
            if u*v<0:vertices.append(a+u/(u-v)*(b-a))
        points=np.concatenate([np.linspace(a,b,32,endpoint=False)
                               for a,b in zip(vertices,np.roll(vertices,-1,axis=0))])
        with (OUT/(name+'_mask.csv')).open('w',newline='') as file:
            w=csv.writer(file)
            w.writerow(['id','row_px','col_px','vertex','obj_x_mm','obj_y_mm'])
            for i,(y,x) in enumerate(sites()):
                dy,dx=(points+[y-C,x-C]).T
                radius=np.hypot(dy,dx)
                assert max(radius)*P<r.max()
                scale=np.interp(radius*P,r,h)/radius
                w.writerows((i,y,x,j,-dx[j]*s,dy[j]*s) for j,s in enumerate(scale))

if __name__=='__main__':export()
