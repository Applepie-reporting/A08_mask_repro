from time import perf_counter as clock
import json
from mask_scene import OUT,N,ANGLES,mask,save,tifffile,np
from src.hole_calibration import HoleBank
from src.operators import make_tiles
from src.cuda_runtime import configure_cuda
from src.gpu_tiles import BatchedTiles


def run(out=OUT,rings=12):
    t=clock()
    bank=HoleBank(tifffile.imread(out/'bright.tif'),expected_rings=rings)
    stats=dict(fit_s=clock()-t)
    np.savez(out/'bank.npz',xy=bank.xy,radii=bank.radii,kernels=bank.kernels,counts=bank.counts)
    t=clock()
    tiles,gain=make_tiles(N,256,16,bank,.01,'fir')
    stats['build_s']=clock()-t
    np.savez(out/'operators.npz',tiles=tiles,gain=gain)
    t=clock()
    configure_cuda()
    import cupy as cp
    from cupyx.scipy import fft
    sync=cp.cuda.Stream.null.synchronize
    op=BatchedTiles(cp,fft,tiles,cp.asarray(gain,blocking=True),256,16,32,N,True)
    gpu=cp.zeros((N,N),'f')
    op(gpu)
    sync()
    stats['init_s']=clock()-t
    for name in ['grid',*ANGLES]:
        a=np.nan_to_num(tifffile.imread(OUT/(name+'_blur.tif')))
        gpu.set(a)
        result=cp.asnumpy(op(gpu))
        save(name+'_a08',result,mask(16),out)
    a=tifffile.imread(OUT/'grid_blur.tif')
    np.nan_to_num(a,copy=False)
    e,f=cp.cuda.Event(),cp.cuda.Event()
    def trial():
        t=clock()
        gpu.set(a)
        sync()
        u=clock()
        e.record()
        b=op(gpu)
        f.record()
        f.synchronize()
        v=clock()
        b.get(out=result)
        end=clock()
        return [(u-t)*1000,cp.cuda.get_elapsed_time(e,f),(end-v)*1000,(end-t)*1000]
    trials=np.array([trial() for _ in range(31)])
    np.savetxt(out/'timing.csv',trials,delimiter=',',header='up_ms,event_ms,down_ms,total_ms',comments='')
    stats['median_ms']=np.median(trials,axis=0).tolist()
    for mode in ['resident','host']:
        sync()
        t=clock()
        n=0
        while clock()-t<10:
            if mode=='host':gpu.set(a)
            b=op(gpu)
            if mode=='host':b.get(out=result)
            n+=1
            if n%32==0:sync()
        sync()
        duration=clock()-t
        stats[mode]=[n,duration,n/duration]
    (out/'time.json').write_text(json.dumps(stats,indent=2))
    print(stats)

if __name__=='__main__':run()
