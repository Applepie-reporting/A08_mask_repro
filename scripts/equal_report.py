"""Verify uniform spacing, export geometry, and compare against the archived mask."""
from equal_radius import DEST,OUT,np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def load(p,name):
    return np.genfromtxt(p/(name+'.csv'),delimiter=',',names=True,dtype=None,encoding='utf8')

def verify():
    a=load(DEST,'layout')
    x,y=a['obj_x_mm'],a['obj_y_mm']
    h=a['height_mm']
    assert np.allclose(np.hypot(x,y),h)
    assert np.array_equal(np.unique(h),np.arange(41)/2)
    for angle in np.unique(a['angle_deg']):
        r=h[a['angle_deg']==angle]
        assert np.allclose(np.diff(r),.5)
    xy=np.c_[a['row_px'],a['col_px']]
    assert cKDTree(xy).query(xy,k=2)[0][:,1].min()>90
    b=np.load(DEST/'bank.npz')
    assert np.array_equal(b['counts'],np.unique(h,return_counts=True)[1])
    np.savetxt(DEST/'rings.csv',np.c_[np.unique(h),b['counts'],b['radii']],delimiter=',',
               header='height_mm,holes,measured_radius_px',comments='')
    with (DEST/'mask.svg').open('w') as f:
        f.write('<svg xmlns="http://www.w3.org/2000/svg" width="44mm" height="44mm" viewBox="-22 -22 44 44">\n')
        f.write('<rect x="-22" y="-22" width="44" height="44" fill="black"/>\n')
        for u,v in zip(x,y):
            f.write(f'<circle cx="{u:.9f}" cy="{-v:.9f}" r="0.001" fill="white"/>\n')
        f.write('</svg>')
    print('errors',np.percentile(load(DEST,'centers')['error_px'],[50,95,100]))
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
    fig,ax=plt.subplots(2,2,figsize=(10,8),layout='constrained')
    for panel,p,title,color in zip(ax[0],[OUT,DEST],['原板','等距板'],['#bc5529','#007572']):
        tab=load(p,'layout')
        panel.scatter(tab['obj_x_mm'],tab['obj_y_mm'],s=3,color=color)
        panel.set(xlim=(-6.5,6.5),ylim=(-6.5,6.5),aspect='equal',title=title+' · 近轴孔位 (mm)')
        panel.grid(alpha=.18)
        m=load(p,'mtf')
        m=m[m['original']==0]
        mae=m['mae'].reshape(-1,4).mean(1)
        print(title,mae,mae.mean())
        ax[1,0].plot(m['h'][::4],mae,'o-',label=title,color=color)
        g=load(p,'grid')[5:]
        print(g[['psnr_db','ssim','outside']])
        e=load(p,'edges')[1::2]
        print('P95/max',np.percentile(e['Overshoot'],[95,100]))
        for key in np.unique(e['direction']):
            print(key,np.nanmedian(e['MTF50'][e['direction']==key]))
        inner=e[e['r']<5.12]
        print('inner',np.percentile(inner['Overshoot'],[50,95]))
        ax[1,1].scatter(inner['r'],inner['Overshoot'],s=9,alpha=.6,color=color,label=title)
    ax[1,0].set(title='11 个留出场 · 四方向 MTF 平均绝对误差',xlabel='物高 (mm)',ylim=(0,None))
    ax[1,1].set(title='近轴四向刃边过冲 (%)',xlabel='像高 (mm)')
    for a in ax[1]:
        a.grid(alpha=.18)
        a.legend()
    fig.savefig(DEST/'compare.png',dpi=130)

if __name__=='__main__':verify()
