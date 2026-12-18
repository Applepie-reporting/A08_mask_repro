from mask_eval import OUT, read, F, np, ANGLES
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False})
colors=['#ac4c24','#007673']

def finish(fig,name):
    fig.tight_layout()
    fig.savefig(OUT/(name+'.png'),dpi=150)
    plt.close(fig)

def load(name):
    return np.genfromtxt(OUT/(name+'.csv'),names=True,delimiter=',',dtype=None,encoding='utf8')

c=load('centers')
b=read('bright')
print('center',np.percentile(c['error_px'],[50,95,100]),np.mean(c['error_px']**2)**.5)
fig,ax=plt.subplots(1,3,figsize=(11,3.8))
overview=b.reshape(1024,8,1024,8).max((1,3))
ax[0].imshow(np.log1p(overview),cmap='inferno',vmin=4,vmax=8)
ax[0].scatter(c['col']/8,c['row']/8,s=2,color='#ffaa55',linewidths=0)
ax[0].set_title('全幅明场 · 8×8 峰值缩图')
for a,i in zip(ax[1:],[0,len(c)-1]):
    p=c[c['layout_index']==i][0]
    y,x=round(p['row']),round(p['col'])
    a.imshow(np.log1p(b[y-29:y+30,x-29:x+30]),cmap='inferno',vmin=3,vmax=9)
    a.scatter(29+p['col']-x,29+p['row']-y,marker='+',color='cyan',s=95)
    a.set_title(('轴上' if not i else '最外圈')+' · 59×59 像素')
for a in ax:a.axis('off')
finish(fig,'holes')

m=load('mtf')
cur=np.load(OUT/'mtf.npz')['curves']
for g in [1,0]:
    v=m['original']==g
    print('MTF',g,m['mae'][v].mean(),np.mean(m['rmse'][v]**2)**.5,m['maxerr'][v].max(),m['mae'][v].reshape(-1,4).mean(1))
fig,axes=plt.subplots(3,4,figsize=(12,8))
for ix,a in enumerate(axes.flat[:-1]):
    j=48+ix*4
    for k in range(2):
        for l in range(2):
            a.plot(F,cur[j+k,l],color=colors[k],ls=['-','--'][l],label=['X','Y'][k]+[' Zemax',' 插值'][l])
    a.set_title(f"物高 {m['h'][j]:.3f} mm")
    a.set_ylim(0,1)
    a.grid(alpha=.18)
axes[-1,-1].axis('off')
axes[-1,-1].legend(*axes[0,0].get_legend_handles_labels(),loc='center')
fig.supxlabel('像面空间频率 (lp/mm)')
fig.supylabel('归一化 MTF')
finish(fig,'holdout')

grid=load('grid')
for g in grid:print(g['lo'],round(g['psnr_db'],2),round(g['ssim'],3))
fig,axes=plt.subplots(3,3,figsize=(8,8))
for a,s in zip(axes.T,['truth','blur','a08']):
    frame=read('grid_'+s)
    for i,p in enumerate([4096,4660,7600]):
        a[i].imshow(frame[p-48:p+48,p-48:p+48],cmap='gray',vmin=0,vmax=1,interpolation='nearest')
        a[i].set_xticks([])
        a[i].set_yticks([])
for a,t in zip(axes[0],['真值','成像','孔像标定 A08']):a.set_title(t)
for a,t in zip(axes[:,0],['轴上','像高 2.55 mm','像高 15.86 mm']):a.set_ylabel(t)
finish(fig,'grid')

e=load('edges')
sfr=np.load(OUT/'edges.npz')['curves']
fig,axes=plt.subplots(4,3,figsize=(10,12))
fig2,ax=plt.subplots(4,3,figsize=(8,9))
for row,group,key in zip(axes,ax,ANGLES):
    v=e['direction']==key
    sub=e[v]
    pair=sub['MTF50'].reshape(-1,2)
    print(key,len(pair),np.isfinite(pair).sum(0),(pair[:,1]>pair[:,0]).sum())
    for field in ['MTF50','at_50','Overshoot','Undershoot','edge_local_residual_std']:
        print(field,np.nanmedian(sub[field].reshape(-1,2),axis=0))
    for i,a in enumerate(row[:2]):
        t=sub[i::2]
        y=a.scatter(t['x'],t['y'],c=t['MTF50'],s=10,vmin=0,vmax=125,cmap='viridis',marker='s')
        a.set_aspect('equal')
        a.invert_yaxis()
        a.set_title(key+['  成像','  A08'][i])
        fig.colorbar(y,ax=a,shrink=.8)
        row[2].plot(F,np.median(sfr[v][i::2],axis=0),color=colors[i],label=['成像','A08'][i])
    row[2].set_title('全场 SFR 中位数')
    row[2].legend()
    row[2].grid(alpha=.2)
    row[2].set_xlabel('lp/mm')
    for a,s,title in zip(group,['truth','blur','a08'],['掩膜投影','成像','A08']):
        frame=read(key+'_'+s)
        a.imshow(frame[7248:7344,7248:7344],cmap='gray',vmin=0,vmax=1)
        a.set_title(key+'  '+title)
        a.axis('off')
finish(fig,'edges')
finish(fig2,'patches')
print('worst',np.nanmax(e['Overshoot']),np.nanmax(e['Undershoot']),np.sum(e['crossings50']>1))


