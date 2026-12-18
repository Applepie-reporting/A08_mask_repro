"""Build fixed A08 gains from a linear, dark/flat corrected mask TIFF only."""
import argparse
from pathlib import Path
import sys
import numpy as np
import tifffile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.hole_calibration import HoleBank
from src.operators import make_tiles

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('image',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--diameter-px',type=float,default=1.7/3.2)
    cli.add_argument('--rings',type=int,choices=(12,41),default=12)
    args=cli.parse_args()
    a=tifffile.imread(args.image).astype('f')
    if a.shape!=(8192,8192) or not np.isfinite(a).all() or args.diameter_px<=0:
        cli.error('Expected finite 8K grayscale and positive projected diameter')
    bank=HoleBank(a,args.diameter_px,args.rings)
    print(bank.counts,bank.radii)
    tiles,gain=make_tiles(len(a),256,16,bank,.01,'fir')
    np.savez(args.output,tiles=tiles,gain=gain,xy=bank.xy,radii=bank.radii,kernels=bank.kernels)
