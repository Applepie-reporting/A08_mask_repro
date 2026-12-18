"""Apply a precomputed local-filter database to a centroid-registered TIFF."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy import fft
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.operators import restore_tiles


def apply(args):
    image = tifffile.imread(args.image)
    if image.shape != (args.size, args.size) or not np.isfinite(image).all():
        raise ValueError("Expected one finite, square grayscale frame matching the operator size")
    image = np.asarray(image, dtype=np.float32)
    if args.gpu:
        from src.cuda_runtime import configure_cuda
        configure_cuda()
        import cupy as cp
        from cupyx.scipy import fft as cufft
        from src.gpu_tiles import BatchedTiles
    with np.load(args.operators) as data:
        tiles, gain = data["tiles"], data["gain"]
    if gain.shape != (len(tiles), args.block, args.block // 2 + 1):
        raise ValueError("FFT block does not match the fixed operator database")
    step = args.block - 2 * args.halo
    if step <= 0:
        raise ValueError("Halo leaves no valid output")
    expected = np.array([(y, x, min(step, args.size-y), min(step, args.size-x))
                         for y in range(0, args.size, step) for x in range(0, args.size, step)])
    if not np.array_equal(expected, tiles):
        raise ValueError("Image dimensions or halo do not match the fixed operator tile layout")
    if args.gpu:
        operator = BatchedTiles(cp, cufft, tiles, cp.asarray(gain), args.block,
                                args.halo, args.batch, args.size, direct_boundary=True)
        frame = cp.asnumpy(operator(cp.asarray(image)))
    else:
        frame = restore_tiles(image, tiles, gain, args.block, args.halo, args.batch, np, fft)
    with np.load("data/calibration/radial_psf.npz") as calibration:
        pitch = calibration["pitch_um"].item() / 1000
        radius = calibration["image_radius_mm"].max()
    axis = (np.arange(args.size, dtype=np.float32) - (args.size - 1) / 2) * pitch
    for y, row in enumerate(frame):
        row[np.hypot(axis[y], axis) > radius - args.halo * pitch] = np.nan
    frame[:args.halo] = frame[-args.halo:] = np.nan
    frame[:, :args.halo] = frame[:, -args.halo:] = np.nan
    tifffile.imwrite(args.output, frame, photometric="minisblack")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("image", type=Path)
    cli.add_argument("operators", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--size", type=int, required=True)
    cli.add_argument("--block", type=int, default=512)
    cli.add_argument("--halo", type=int, default=48)
    cli.add_argument("--batch", type=int, default=8)
    cli.add_argument("--gpu", action="store_true")
    apply(cli.parse_args())

